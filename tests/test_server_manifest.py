"""Манифест v1 и группы со стабильными id (docs/SERVER.md, раздел 7; приёмка Ф1: «манифест
прошёл схему»): JSON Schema, итог решений системы и пользователя, разница по ревизии,
removed, CSV, gzip, ETag, файлы клиента по устройствам, стабильность id серий."""

import csv
import gzip
import io
import json
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from photoranker.domain.decisions import Choice, Decision
from photoranker.domain.findings import FEATURE_TEXT, FINDING_TEXT, Finding, FindingCode
from photoranker.domain.photo import PhotoId, ShootId
from photoranker.domain.ranking import (
    Contribution,
    Outcome,
    PhotoVerdict,
    SeriesRanking,
    ShootRanking,
)
from photoranker.domain.sharpness import FocusReport
from photoranker.domain.subjects import TargetLevel
from photoranker.ingest import ingest_directory
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.models import ModelRuntime
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import FOCUS, Role
from photoranker.pipeline.runner import Runner
from photoranker.pipeline.stage import PhotoContext, PhotoStage
from photoranker.server import groups as G
from photoranker.server import manifest as mf
from photoranker.server.api.manifest import SCHEMA_FILE
from photoranker.server.services import Services
from photoranker.stages.embedding import EmbeddingStage
from photoranker.stages.exposure import ExposureStage
from photoranker.stages.focus import FocusStage
from photoranker.stages.ranking import RankingStage
from photoranker.stages.series import SeriesStage
from photoranker.stages.subjects import SubjectsStage
from photoranker.storage.catalog import Catalog
from tests.conftest import real_rgb, write_jpeg
from tests.server_env import NETWORK_URL, H, server

SCHEMA = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))


def check(manifest: dict[str, Any]) -> dict[str, Any]:
    errors = list(Draft202012Validator(SCHEMA).iter_errors(manifest))
    assert not errors, [f"{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in errors[:5]]
    return manifest


@dataclass(frozen=True)
class GrayFrameFocus(PhotoStage[FocusReport]):
    """Подделка резкости: чем темнее кадр, тем мягче и цель, и кадр целиком. Объектов нет —
    оценка идёт по резкости кадра."""

    implementation: ClassVar[str] = "focus.gray-frame"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = FOCUS

    def run(self, ctx: PhotoContext) -> FocusReport:
        from tests.test_findings import report, ts

        sigma = 1.0 + (255.0 - float(ctx.rgb().mean())) / 100.0
        return report(ts(TargetLevel.FACE, sigma), frame_sigma=sigma)


def stages() -> tuple[Pipeline, Pipeline]:
    from tests.test_series_stage import FakeEmbedding, NoSubjects

    analysis = Pipeline(
        (
            FakeEmbedding(),
            NoSubjects(),
            GrayFrameFocus(),
            ExposureStage(),
            SeriesStage(),
            RankingStage(),
        )
    )
    fakes = {
        EmbeddingStage: FakeEmbedding(),
        SubjectsStage: NoSubjects(),
        FocusStage: GrayFrameFocus(),
    }
    display = Pipeline(tuple(fakes.get(type(s), s) for s in default_pipeline().stages))
    return analysis, display


class Env:
    def __init__(self, root: Path, services: Services, client: TestClient, shoot: str) -> None:
        self.root, self.services, self.client, self.shoot = root, services, client, shoot
        self.analysis, _ = stages()

    def manifest(self, **params: Any) -> dict[str, Any]:
        r = self.client.get(f"/api/v1/shoots/{self.shoot}/manifest", params=params)
        assert r.status_code == 200, r.text
        return check(r.json())

    def by_path(self, m: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {p["client"]["files"][0]["path"]: p for p in m["photos"]}

    def analyze(self, force: bool = False) -> None:
        catalog = self.services.db.catalog()
        shoot = catalog.shoot_by_id(ShootId(self.shoot))
        assert shoot is not None
        runtime = ModelRuntime(python=Path(sys.executable), models_dir=self.root / "models")
        report = Runner(catalog, self.analysis, workers=0, models=runtime).run(shoot, force=force)
        assert report.failed == 0


@pytest.fixture
def env(tmp_path: Path, photo_factory: Callable[..., Path]) -> Iterator[Env]:
    darker = (real_rgb("astronaut") * 0.3).astype(np.uint8)  # мягче по подделке, та же серия
    photo_factory("a/1.jpg", "astronaut", taken=datetime(2026, 10, 7, 12, 0, 0))
    write_jpeg(tmp_path / "shoot" / "a/2.jpg", darker, taken=datetime(2026, 10, 7, 12, 0, 1))
    photo_factory("b/3.jpg", "coffee", taken=datetime(2026, 10, 7, 12, 0, 40))
    photo_factory("b/4.jpg", "chelsea", taken=datetime(2026, 10, 7, 12, 0, 41))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Съёмка")
    _, display = stages()
    with server(tmp_path, catalog=path, display=display, strict=True) as (services, client):
        e = Env(tmp_path, services, client, shoot.id)
        e.analyze()
        yield e


def test_manifest_passes_schema_and_tells_the_answer(env: Env) -> None:
    m = env.manifest()
    assert m["schema"] == "photoranker.manifest/1" and m["base_revision"] is None
    assert m["summary"] == {
        "photos": 4, "analyzed": 0, "series": 3, "best": 3, "keep": 1, "review": 0,
        "reject": 0, "duplicates": 0, "errors": 0,
    }  # fmt: skip
    p = env.by_path(m)
    one, two = p["a/1.jpg"], p["a/2.jpg"]
    assert one["decision"]["value"] == "best" and one["decision"]["source"] == "system"
    assert one["decision"]["rating"] == 4 and one["decision"]["user"] is None
    assert one["decision"]["system"]["reason"] == "Лучший в серии из 2"
    assert two["decision"]["value"] == "keep" and two["decision"]["rating"] == 2
    # тот же снимок на 3,8 ступени темнее соседа по серии — главная причина в экспозиции
    assert two["decision"]["system"]["reason"] == "2-й из 2, слабее лучшего: провалены тени"
    assert (two["decision"]["system"]["rank"], two["decision"]["system"]["of"]) == (2, 2)
    assert p["b/3.jpg"]["decision"]["system"]["reason"] == "Одиночный кадр без брака"
    # серия — группа со стабильным id; состав — в photos[].groups
    assert one["series"]["id"] == two["series"]["id"] and one["series"]["id"] in one["groups"]
    kinds = {g["id"]: g["kind"] for g in m["groups"]}
    # серия в событии; решение — тоже группа
    assert sorted(kinds[g] for g in one["groups"]) == ["decision", "event", "series"]
    assert (one["series"]["position"], two["series"]["position"]) == (1, 2)
    assert one["series"]["best"] == [one["photo_id"]]
    (group,) = [g for g in m["groups"] if g["id"] == one["series"]["id"]]
    assert group["name"] == "12:00 · 2 кадра" and group["name_source"] == "auto"
    assert group["cover"] == one["photo_id"] and group["stats"] == {
        "best": 1, "keep": 1, "review": 0, "reject": 0, "duplicate": 0,
    }  # fmt: skip
    assert group["time"] == {"first": "2026-10-07T12:00:00", "last": "2026-10-07T12:00:01"}
    # данные кадра
    assert one["image"] == {"format": "jpeg", "source": "file", "width": 512, "height": 512}
    assert one["capture"]["time"] == "2026-10-07T12:00:00" and one["capture"]["time_zone"] is None
    assert one["capture"]["time_source"] == "exif"
    assert one["contributions"][0]["text"] == FEATURE_TEXT[one["contributions"][0]["code"]]
    assert one["analysis"]["status"] == "partial" and "faces" in one["analysis"]["missing"]
    # объектов нет (подделка): главное — кадр, оценка — по его резкости
    assert one["main"]["kind"] == "scene" and one["main"]["target"] == "frame"
    assert one["main"]["sharpness"]["sigma"] > 0
    assert one["exposure"]["clipped_high"] >= 0 and one["subjects"] == []
    assert one["ui_path"] == f"/#/s/{env.shoot}/p/{one['photo_id']}"
    # папка на диске сервера: файлы клиента — у этого компьютера, пути от папки съёмки
    assert one["client"]["files"][0]["role"] == "primary" and m["device"]["id"] == "local"
    assert m["server"]["name"] == "Тест-ПК" and len(m["server"]["pipeline"]) == 16


def test_user_best_replaces_system_best_and_diff_by_revision(env: Env) -> None:
    before = env.manifest()
    p = env.by_path(before)
    one, two, three, four = (p[k]["photo_id"] for k in ("a/1.jpg", "a/2.jpg", "b/3.jpg", "b/4.jpg"))
    url = f"/api/v1/shoots/{env.shoot}/decisions"
    items = [
        {"photo_id": two, "choice": "best"},
        {"photo_id": three, "rating": 5, "color": "green"},
        {"photo_id": four, "choice": "reject"},
    ]
    env.client.put(url, json={"items": items}, headers=H).raise_for_status()
    diff = env.manifest(since=before["revision"])
    assert diff["base_revision"] == before["revision"] and diff["revision"] > before["revision"]
    got = {x["photo_id"]: x for x in diff["photos"]}
    # решение одного кадра меняет итог соседа по серии — сосед тоже в разнице
    assert set(got) == {one, two, three, four}
    assert got[two]["decision"]["value"] == "best" and got[two]["decision"]["source"] == "user"
    assert (
        got[one]["decision"]["value"] == "keep"
        and got[one]["decision"]["system"]["value"] == "best"
    )
    assert got[three]["decision"] == got[three]["decision"] | {
        "value": "best", "rating": 5, "color": "green", "source": "user",
    }  # fmt: skip
    assert got[three]["decision"]["user"]["value"] is None and got[three]["decision"]["user"]["at"]
    assert got[four]["decision"]["value"] == "reject" and got[four]["decision"]["rating"] == -1
    series = got[two]["series"]
    assert series["best"] == [two]
    (group,) = [g for g in diff["groups"] if g["id"] == series["id"]]
    assert group["cover"] == two and group["stats"]["best"] == 1 and group["stats"]["keep"] == 1
    assert diff["summary"]["reject"] == 1  # сводка — всегда по всей съёмке
    # ничего не менялось — пустая разница
    again = env.manifest(since=diff["revision"])
    assert again["photos"] == [] and again["groups"] == [] and again["removed"] == {
        "photos": [], "groups": [],
    }  # fmt: skip
    # since из будущего (каталог восстановлен из копии) — целиком
    assert env.manifest(since=diff["revision"] + 100)["base_revision"] is None


def test_series_ids_survive_recompute_and_user_names_stay(env: Env) -> None:
    first = env.manifest()
    ids = sorted(g["id"] for g in first["groups"])
    pair = env.by_path(first)["a/1.jpg"]["series"]["id"]
    env.analyze(force=True)  # тот же состав — те же id
    assert sorted(g["id"] for g in env.manifest()["groups"]) == ids
    r = env.client.patch(f"/api/v1/groups/{pair}", json={"name": "Первый танец"}, headers=H)
    assert r.status_code == 200 and r.json()["group"]["name_source"] == "user"
    env.analyze(force=True)
    (g,) = [g for g in env.manifest()["groups"] if g["id"] == pair]
    assert (g["name"], g["name_source"]) == ("Первый танец", "user")
    r = env.client.patch(f"/api/v1/groups/{pair}", json={"name": ""}, headers=H)
    (g,) = [g for g in env.manifest()["groups"] if g["id"] == pair]
    assert (g["name"], g["name_source"]) == ("12:00 · 2 кадра", "auto")
    assert (
        env.client.patch("/api/v1/groups/ser_nope", json={"name": "x"}, headers=H).status_code
        == 404
    )


def test_removed_photos_and_groups(env: Env) -> None:
    before = env.manifest()
    p = env.by_path(before)
    gone = p["b/4.jpg"]
    (env.root / "shoot" / "b" / "4.jpg").unlink()
    ingest_directory(env.services.db.catalog(), env.root / "shoot", "Съёмка")
    env.analyze()
    diff = env.manifest(since=before["revision"])
    assert diff["removed"]["photos"] == [gone["photo_id"]]
    assert diff["removed"]["groups"] == [gone["series"]["id"]]
    assert diff["summary"]["photos"] == 3


@pytest.mark.parametrize("keep_copy", [False, True])
def test_replacement_delta_matches_full_manifest(env: Env, keep_copy: bool) -> None:
    root = env.root / "shoot"
    original = root / "b/4.jpg"
    if keep_copy:
        (root / "kept.jpg").write_bytes(original.read_bytes())
        ingest_directory(env.services.db.catalog(), root, "Съёмка")
    before = env.manifest()
    original.write_bytes((root / "a/1.jpg").read_bytes())
    ingest_directory(env.services.db.catalog(), root, "Съёмка")
    delta = env.manifest(since=before["revision"])
    merged = {p["photo_id"]: p for p in before["photos"]}
    for pid in delta["removed"]["photos"]:
        del merged[pid]
    merged.update((p["photo_id"], p) for p in delta["photos"])
    assert merged == {p["photo_id"]: p for p in env.manifest()["photos"]}


def test_csv_gzip_etag_and_schema_route(env: Env) -> None:
    url = f"/api/v1/shoots/{env.shoot}/manifest"
    r = env.client.get(url, params={"format": "csv"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert r.content.startswith(b"\xef\xbb\xbf")  # BOM: Excel откроет как UTF-8
    rows = list(csv.DictReader(io.StringIO(r.content.decode("utf-8-sig"))))
    assert list(rows[0]) == list(mf.CSV_COLUMNS) and len(rows) == 4
    one = next(x for x in rows if x["client_path"] == "a/1.jpg")
    assert (one["decision"], one["decision_source"], one["rating"], one["rank"]) == (
        "best", "system", "4", "1",
    )  # fmt: skip
    assert one["series"] == "12:00 · 2 кадра" and one["reason"] == "Лучший в серии из 2"
    packed = env.client.get(url, headers={"Accept-Encoding": "gzip"})
    assert packed.headers.get("content-encoding") == "gzip"  # httpx распаковывает сам
    raw = env.client.get(url, headers={"Accept-Encoding": "identity"})
    assert "content-encoding" not in raw.headers
    assert json.loads(gzip.decompress(gzip.compress(raw.content))) == packed.json()
    etag = raw.headers["etag"]
    assert env.client.get(url, headers={"If-None-Match": etag}).status_code == 304
    env.client.put(
        f"/api/v1/shoots/{env.shoot}/decisions",
        json={"items": [{"photo_id": one["photo_id"], "rating": 3}]},
        headers=H,
    )
    assert env.client.get(url, headers={"If-None-Match": etag}).status_code == 200
    assert env.client.get("/api/v1/schemas/manifest-v1.json").json()["$id"] == SCHEMA["$id"]
    assert env.client.get("/api/v1/shoots/nope/manifest").status_code == 404


# ---- без сервера: правила решений, сопоставление групп, тексты --------------------------


def verdict(
    pid: str, rank: int, score: float, *, rejected: bool = False, **kw: Any
) -> PhotoVerdict:
    found = kw.pop("findings", ())
    contrib = (Contribution("focus.visible", score, -1.0),)
    return PhotoVerdict(PhotoId(pid), rank, score, rejected, found, contrib, None, None, **kw)


def closed(severity: float) -> Finding:
    return Finding(FindingCode.EYES_CLOSED, severity, 0.9, None, None, {})


def test_system_votes_and_final_values() -> None:
    ranking = ShootRanking(
        "rules-v0",
        (
            # спорная серия: второй равноценен лучшему — на проверку
            SeriesRanking(
                0,
                (
                    verdict("a", 1, 1.0, outcome=Outcome.BEST),
                    verdict("b", 2, 0.98, outcome=Outcome.EQUAL),
                    verdict("c", 3, 0.5, outcome=Outcome.SPARE),
                ),
                True,
            ),
            # брак у всех: наименьший — на проверку, остальные — брак
            SeriesRanking(
                1,
                (
                    verdict("d", 1, 0.2, rejected=True, findings=(closed(0.8),)),
                    verdict("e", 2, 0.1, rejected=True, findings=(closed(0.9),)),
                ),
                False,
            ),
            # одиночный без анализа — на проверку
            SeriesRanking(2, (verdict("f", 1, 0.0, analyzed=False),), False),
        ),
    )
    votes = {p: v for p, (v, _) in mf.system_votes(ranking, {}).items()}
    assert {p: v.value for p, v in votes.items()} == {
        "a": "best", "b": "review", "c": "keep", "d": "review", "e": "reject", "f": "review",
    }  # fmt: skip
    assert votes["a"].reason == "Лучший в серии из 3; равноценных ему — 1: выбор за вами"
    assert votes["b"].reason == "Равноценен лучшему: различия только при 100 %"
    assert votes["d"].reason == "Брак у всех кадров серии; этот — наименьший: закрыты глаза"
    assert votes["e"].reason == "Брак: закрыты глаза" and votes["f"].rank is None
    mates = {PhotoId(p): (PhotoId("a"), PhotoId("b"), PhotoId("c")) for p in "abc"}
    user = {PhotoId("c"): Decision(Choice.BEST)}
    final = mf.final_values(votes, user, mates)  # type: ignore[arg-type]
    assert final[PhotoId("c")] == "best" and final[PhotoId("a")] == "keep"  # best пользователя
    assert final[PhotoId("b")] == "review" and final[PhotoId("e")] == "reject"


def test_effects_and_texts(monkeypatch: pytest.MonkeyPatch) -> None:
    v = verdict("x", 1, 0.0, rejected=True, findings=(closed(0.8),))
    assert mf.effect(closed(0.8), v) == "reject"
    assert mf.effect(closed(0.5), v) == "warn"  # слабее порога брака — только снижает балл
    clipped = Finding(FindingCode.HIGHLIGHTS_CLIPPED, 0.5, 1, None, None, {})
    assert mf.effect(clipped, v) == "warn"  # выбиты света у сцены — тоже снижают балл
    monkeypatch.setattr(mf, "_WEIGHT", {})
    assert mf.effect(clipped, v) == "info"  # находка без веса — только пометка
    who = Finding(FindingCode.EYES_CLOSED, 0.8, 0.9, 2, None, {})
    assert mf.finding_text(who, None) == "закрыты глаза у объекта №3"
    assert mf._zone(datetime.fromisoformat("2026-10-07T12:00:00+03:00")) == "+03:00"
    assert mf._zone(datetime.fromisoformat("2026-10-07T12:00:00-09:30")) == "-09:30"


def test_page_and_manifest_use_the_same_words() -> None:
    """Тексты находок и признаков страницы (core.js) и манифеста (domain/findings.py)
    совпадают."""
    import re

    core = Path(mf.__file__).parents[1] / "web" / "static" / "ui" / "core.js"
    block = core.read_text(encoding="utf-8").split("export const FINDING_TEXT = {", 1)[1]
    pairs = dict(re.findall(r"'([a-z_.]+)': '([^']+)'", block.split("};", 1)[0]))
    assert pairs == {code.value: text for code, text in FINDING_TEXT.items()}
    features = core.read_text(encoding="utf-8").split("export const FEATURE_TEXT = {", 1)[1]
    own = dict(re.findall(r"'([a-z_.]+)': '([^']+)'", features.split("};", 1)[0]))
    assert own | pairs == dict(FEATURE_TEXT)  # признаки ранжирования — те же слова


def test_jaccard_matching() -> None:
    old = {"ser_a": frozenset("abcd"), "ser_b": frozenset("efgh"), "ser_c": frozenset("xy")}
    new = [frozenset("abcde"), frozenset("fgh"), frozenset("zw"), frozenset("ab")]
    pairs = G.match(old, new)
    # abcde ↔ abcd (0,8); fgh ↔ efgh (0,75); ab ↔ abcd было бы 0,5, но abcd уже занята
    assert pairs == {0: "ser_a", 1: "ser_b"}
    assert G.match({"ser_a": frozenset("abcd")}, [frozenset("ab"), frozenset("cd")]) == {0: "ser_a"}
    assert G.match({"ser_a": frozenset("abcd")}, [frozenset("abx")]) == {}  # 2/5 < 0,5
    # приёмка Ф2: состав сдвинут на треть — id тот же (4/8), на две трети — новая группа (2/10)
    assert G.match({"evt_a": frozenset("abcdef")}, [frozenset("abcdxy")]) == {0: "evt_a"}
    assert G.match({"evt_a": frozenset("abcdef")}, [frozenset("abwxyz")]) == {}
    assert G.series_name([], many_days=False, number=3) == "Серия 3 · 0 кадров"


# ---- загруженная съёмка: файлы клиента по устройствам ----------------------------------


def test_uploaded_shoot_files_by_device(tmp_path: Path) -> None:
    from tests.test_server_upload import SHARPNESS_ONLY, file, h, jpeg

    one, raw_preview = jpeg(tmp_path, "1.jpg"), jpeg(tmp_path, "p.jpg", "coffee")
    raw = b"II*\x00" + bytes(range(256)) * 40  # RAW со встроенным превью: грузится превью
    with server(tmp_path, lambda: SHARPNESS_ONLY, network=True, strict=True) as (_, client):
        tokens = []
        for name in ("Телефон", "Ноутбук"):
            code = client.post("/api/v1/pairings", headers=H).json()["code"]
            r = client.post(
                f"{NETWORK_URL}/api/v1/pair", json={"code": code, "name": name, "kind": "app"}
            )
            tokens.append({"Authorization": f"Bearer {r.json()['token']}"})
        files = [
            file("DCIM/IMG_1.JPG", one, mtime="2026-10-07T12:00:00+03:00"),
            file("DCIM/IMG_1.CR2", b"II*\x00raw", role="raw", photo=h(one)),
            file("Копия/IMG_1.JPG", one, role="copy"),
            {
                **file("DCIM/IMG_2.CR3", raw),
                "preview": {"blake2b": h(raw_preview), "size": len(raw_preview)},
            },
        ]
        batch = client.post(
            f"{NETWORK_URL}/api/v1/batches",
            json={"shoot": {"name": "Телефон"}, "files": files},
            headers=tokens[0],
        ).json()["batch"]
        for data in (one, raw_preview):
            client.put(
                f"{NETWORK_URL}/api/v1/objects/{h(data)}",
                content=data,
                headers={**tokens[0], "Content-Range": f"bytes 0-{len(data) - 1}/{len(data)}"},
            ).raise_for_status()
        client.post(f"{NETWORK_URL}/api/v1/batches/{batch['id']}/commit", headers=tokens[0])
        url = f"{NETWORK_URL}/api/v1/shoots/{batch['shoot_id']}/manifest"
        mine = check(client.get(url, headers=tokens[0]).json())
        assert mine["device"]["name"] == "Телефон" and mine["shoot"]["kind"] == "upload"
        got = {p["photo_id"]: p for p in mine["photos"]}
        assert [(f["path"], f["role"]) for f in got[h(one)]["client"]["files"]] == [
            ("DCIM/IMG_1.JPG", "primary"),
            ("Копия/IMG_1.JPG", "copy"),
            ("DCIM/IMG_1.CR2", "raw"),
        ]
        assert got[h(one)]["image"]["source"] == "file"
        assert got[h(raw)]["image"]["source"] == "raw_preview"  # кадр — хэш RAW, объект — превью
        assert got[h(raw)]["image"]["format"] == "jpeg"
        assert got[h(one)]["capture"]["time"] is not None
        theirs = check(client.get(url, headers=tokens[1]).json())
        assert all(p["client"] is None for p in theirs["photos"])  # кадры пришли не с него
        table = client.get(url, params={"format": "csv"}, headers=tokens[0]).content
        rows = list(csv.DictReader(io.StringIO(table.decode("utf-8-sig"))))
        row = next(r for r in rows if r["photo_id"] == h(one))
        assert (row["client_path"], row["raw_path"]) == ("DCIM/IMG_1.JPG", "DCIM/IMG_1.CR2")


def test_decision_and_finding_groups_and_albums(env: Env) -> None:
    m = env.manifest()
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for g in m["groups"]:
        by_kind.setdefault(g["kind"], []).append(g)
    assert len(by_kind["decision"]) == 5 and len(by_kind["finding"]) == 12  # набор постоянный
    best = next(g for g in by_kind["decision"] if g["name"] == "Лучшие")
    assert best["size"] == m["summary"]["best"] == 3
    assert next(g for g in by_kind["decision"] if g["name"] == "Брак")["size"] == 0
    assert (
        best["id"]
        == env.manifest()["groups"][[g["id"] for g in m["groups"]].index(best["id"])]["id"]
    )
    p = env.by_path(m)
    assert best["id"] in p["a/1.jpg"]["groups"] and best["id"] not in p["a/2.jpg"]["groups"]

    # умный альбом: лучшие кадры этой съёмки — и он меняется вместе с решениями
    bad = env.client.post(
        "/api/v1/groups", json={"kind": "album", "name": "Альбом", "rule": "человек:"}, headers=H
    )
    assert bad.status_code == 400 and "запрос" in bad.json()["error"]
    r = env.client.post(
        "/api/v1/groups",
        json={"kind": "album", "name": "Лучшие кадры", "rule": "решение:лучший и съёмка:Съёмка"},
        headers=H,
    )
    assert r.status_code == 200
    album_id = r.json()["group"]["id"]
    assert album_id.startswith("alb_")
    m = env.manifest()
    (album,) = [g for g in m["groups"] if g["kind"] == "album"]
    assert album["rule"] == "решение:лучший и съёмка:Съёмка" and album["size"] == 3
    assert "library_size" not in album
    full = env.client.get(f"/api/v1/groups/{album_id}").json()["group"]
    assert full["size"] == 3 and sorted(full["photos"]) == sorted(
        x["photo_id"] for x in m["photos"] if x["decision"]["value"] == "best"
    )
    env.client.put(
        f"/api/v1/shoots/{env.shoot}/decisions",
        json={"items": [{"photo_id": p["b/3.jpg"]["photo_id"], "choice": "reject"}]},
        headers=H,
    )
    (album,) = [g for g in env.manifest()["groups"] if g["kind"] == "album"]
    assert album["size"] == 2
    # состав по всей библиотеке — из кэша фактов по ревизии: решение изменилось — и он
    assert env.client.get(f"/api/v1/groups/{album_id}").json()["group"]["size"] == 2
    r = env.client.patch(f"/api/v1/groups/{album_id}", json={"rule": "решение:брак"}, headers=H)
    assert r.status_code == 200
    (album,) = [g for g in env.manifest()["groups"] if g["kind"] == "album"]
    assert album["size"] == 1 and album["rule"] == "решение:брак"
    # переименование и удаление альбома видны в манифесте каждой съёмки и в разнице
    rev = env.manifest()["revision"]
    assert (
        env.client.patch(f"/api/v1/groups/{album_id}", json={"name": "Брак"}, headers=H).status_code
        == 200
    )
    diff = env.manifest(since=rev)
    assert [g["name"] for g in diff["groups"] if g["id"] == album_id] == ["Брак"]
    empty = env.client.patch(f"/api/v1/groups/{album_id}", json={"name": " "}, headers=H)
    assert empty.status_code == 400 and "нужно имя" in empty.json()["error"]
    rev = env.manifest()["revision"]
    assert env.client.delete(f"/api/v1/groups/{album_id}", headers=H).status_code == 200
    assert album_id in env.manifest(since=rev)["removed"]["groups"]
    assert album_id not in {g["id"] for g in env.manifest()["groups"]}
    # проверка запроса
    q = env.client.get("/api/v1/query", params={"q": "рейтинг>=4 и не решение:брак"}).json()
    assert q["ok"] and q["count"] == 2
    q = env.client.get("/api/v1/query", params={"q": "рейтинг>=4 и"}).json()
    assert not q["ok"] and "оборван" in q["error"] and q["position"] == 12
