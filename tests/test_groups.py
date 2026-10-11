"""Группы Ф2 (docs/GROUPS.md): правки пользователя поверх автоматики, их применение к
новому разбиению, стабильные id при пересчёте новой версией конвейера, ручные коллекции,
животные."""

import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from fastapi.testclient import TestClient

from photoranker.domain.edits import Edit, EditOp, apply_edits
from photoranker.domain.geometry import Box
from photoranker.domain.photo import ShootId
from photoranker.domain.subjects import Subject, SubjectCategory, Subjects
from photoranker.ingest import ingest_directory
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.models import ModelRuntime
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import SUBJECTS, Role
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.pipeline.stage import PhotoContext, PhotoStage
from photoranker.server import jobs
from photoranker.server.services import Services
from photoranker.stages.embedding import EmbeddingStage
from photoranker.stages.exposure import ExposureStage
from photoranker.stages.focus import FocusStage
from photoranker.stages.ranking import RankingStage
from photoranker.stages.series import SeriesStage
from photoranker.stages.subjects import SubjectsStage
from photoranker.storage.catalog import Catalog
from tests.conftest import real_rgb, write_jpeg
from tests.server_env import H, server
from tests.test_server_manifest import GrayFrameFocus, check


def e(op: str, unit: str, anchor: str, at: str) -> Edit:
    return Edit(EditOp(op), unit, anchor, at)


def test_apply_edits_rules() -> None:
    auto = [["a", "b", "c"], ["d", "e"], ["f"]]
    # перенос: c — к d
    assert apply_edits(auto, [e("together", "c", "d", "1")]) == [["a", "b"], ["d", "e", "c"], ["f"]]
    # убрать: b — отдельно от a
    assert apply_edits(auto, [e("apart", "b", "a", "1")]) == [["a", "c"], ["d", "e"], ["f"], ["b"]]
    # объединить группу f с группой a
    assert apply_edits(auto, [e("merge", "f", "a", "1")]) == [["a", "b", "c", "f"], ["d", "e"]]
    # порядок — по времени, более поздняя побеждает
    later = [e("together", "c", "f", "2"), e("together", "c", "d", "1")]
    assert apply_edits(auto, later) == [["a", "b"], ["d", "e"], ["f", "c"]]
    # единицы, которых нет (кадр убран), — правка пропускается; «вместе с собой» — тоже
    assert apply_edits(auto, [e("together", "x", "a", "1"), e("together", "a", "a", "2")]) == auto
    # уже вместе / уже порознь — ничего не меняется
    assert apply_edits(auto, [e("together", "b", "a", "1"), e("apart", "d", "a", "2")]) == auto


@dataclass(frozen=True)
class CatOnCoffee(PhotoStage[Subjects]):
    """Подделка объектов: на кадре кофе «кошка», на остальных никого."""

    implementation: ClassVar[str] = "subjects.cat-on-coffee"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = SUBJECTS

    def run(self, ctx: PhotoContext) -> Subjects:
        rgb = ctx.rgb()
        if rgb.shape[:2] != (400, 600):  # кофе — 400 × 600
            return Subjects(())
        cat = Subject(
            0,
            SubjectCategory.ANIMAL,
            "cat",
            Box(100, 100, 300, 300),
            0.9,
            None,
            None,
            None,
            (),
            0.5,
        )
        return Subjects((cat,))


@dataclass(frozen=True)
class SeriesV99(SeriesStage):
    """Новая версия стадии серий: тот же алгоритм, другой отпечаток (пересчёт всего)."""

    version: ClassVar[int] = 99


def pipelines(series: SeriesStage) -> tuple[Pipeline, Pipeline]:
    from tests.test_series_stage import FakeEmbedding

    analysis = Pipeline(
        (FakeEmbedding(), CatOnCoffee(), GrayFrameFocus(), ExposureStage(), series, RankingStage())
    )
    fakes = {
        EmbeddingStage: FakeEmbedding(),
        SubjectsStage: CatOnCoffee(),
        FocusStage: GrayFrameFocus(),
        SeriesStage: series,
    }
    display = Pipeline(tuple(fakes.get(type(s), s) for s in default_pipeline().stages))
    return analysis, display


class Env:
    def __init__(self, root: Path, services: Services, client: TestClient, shoot: str) -> None:
        self.root, self.services, self.client, self.shoot = root, services, client, shoot

    def wait(self) -> None:
        deadline = time.monotonic() + 60
        while any(
            j.state.value in ("queued", "running") for j in jobs.recent(self.services.db.catalog())
        ):
            assert time.monotonic() < deadline
            time.sleep(0.05)

    def manifest(self, **params: Any) -> dict[str, Any]:
        r = self.client.get(f"/api/v1/shoots/{self.shoot}/manifest", params=params)
        assert r.status_code == 200, r.text
        return check(r.json())

    def ids(self) -> dict[str, str]:
        return {p["client"]["files"][0]["path"]: p["photo_id"] for p in self.manifest()["photos"]}

    def series_of(self) -> dict[str, list[str]]:
        """Путь кадра → пути кадров его серии."""
        m = self.manifest()
        path = {p["photo_id"]: p["client"]["files"][0]["path"] for p in m["photos"]}
        groups = {
            g["id"]: sorted(path[p["photo_id"]] for p in m["photos"] if g["id"] in p["groups"])
            for g in m["groups"]
            if g["kind"] == "series"
        }
        return {path[p["photo_id"]]: groups[p["series"]["id"]] for p in m["photos"]}

    def series_id(self, rel: str) -> str:
        m = self.manifest()
        return next(
            p["series"]["id"] for p in m["photos"] if p["client"]["files"][0]["path"] == rel
        )


@pytest.fixture
def env(tmp_path: Path, photo_factory: Callable[..., Path]) -> Iterator[Env]:
    darker = (real_rgb("astronaut") * 0.3).astype(np.uint8)
    photo_factory("a/1.jpg", "astronaut", taken=datetime(2026, 10, 7, 12, 0, 0))
    write_jpeg(tmp_path / "shoot" / "a/2.jpg", darker, taken=datetime(2026, 10, 7, 12, 0, 1))
    photo_factory("b/3.jpg", "coffee", taken=datetime(2026, 10, 7, 12, 0, 40))
    photo_factory("b/4.jpg", "chelsea", taken=datetime(2026, 10, 7, 12, 0, 41))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Съёмка")
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    current: dict[str, SeriesStage] = {"series": SeriesStage()}

    def setup() -> AnalysisSetup:
        return AnalysisSetup(pipelines(current["series"])[0], runtime, ())

    _, display = pipelines(SeriesStage())
    with server(tmp_path, setup, catalog=path, display=display, strict=True) as (services, client):
        env = Env(tmp_path, services, client, shoot.id)
        env.current = current  # type: ignore[attr-defined]
        client.post(f"/api/v1/shoots/{shoot.id}/analyze", json={}, headers=H)
        env.wait()
        yield env


def test_series_edits_change_ranking_and_survive_recompute(env: Env) -> None:
    assert env.series_of()["a/1.jpg"] == ["a/1.jpg", "a/2.jpg"]
    pair = env.series_id("a/1.jpg")
    coffee_series = env.series_id("b/3.jpg")
    ids = env.ids()
    # перенести кофе в серию астронавтов
    r = env.client.post(f"/api/v1/groups/{pair}/photos", json={"add": [ids["b/3.jpg"]]}, headers=H)
    assert r.status_code == 200 and len(r.json()["edits"]) == 1
    env.wait()
    assert env.series_of()["a/1.jpg"] == ["a/1.jpg", "a/2.jpg", "b/3.jpg"]
    m = env.manifest()
    assert env.series_id("a/1.jpg") == pair  # 2 из 3 общие — id тот же
    assert coffee_series in m["removed"]["groups"] or coffee_series not in {
        g["id"] for g in m["groups"]
    }
    coffee = next(p for p in m["photos"] if p["photo_id"] == ids["b/3.jpg"])
    assert coffee["decision"]["system"]["of"] == 3  # ранжирование — по исправленной серии

    # новая версия стадии серий — пересчёт всего; правка на месте, id те же
    before = {g["id"]: g["name"] for g in m["groups"] if g["kind"] in ("series", "event")}
    env.current["series"] = SeriesV99()  # type: ignore[attr-defined]
    env.client.post(f"/api/v1/shoots/{env.shoot}/analyze", json={}, headers=H)
    env.wait()
    after = {
        g["id"]: g["name"] for g in env.manifest()["groups"] if g["kind"] in ("series", "event")
    }
    assert after == before and any(i.startswith("evt_") for i in after)  # и события те же
    assert env.series_of()["a/1.jpg"] == ["a/1.jpg", "a/2.jpg", "b/3.jpg"]

    # разделить: тёмный астронавт — отдельно
    r = env.client.post(
        f"/api/v1/groups/{pair}/split", json={"photos": [ids["a/2.jpg"]]}, headers=H
    )
    assert r.status_code == 200
    env.wait()
    assert env.series_of()["a/2.jpg"] == ["a/2.jpg"]
    assert env.series_of()["a/1.jpg"] == ["a/1.jpg", "b/3.jpg"]

    # отменить все правки — серии как у автоматики
    edits = env.client.get(
        "/api/v1/edits", params={"scope": f"shoot:{env.shoot}", "kind": "series"}
    )
    for edit in edits.json()["edits"]:
        assert env.client.delete(f"/api/v1/edits/{edit['id']}", headers=H).status_code == 200
    env.wait()
    assert env.series_of()["a/1.jpg"] == ["a/1.jpg", "a/2.jpg"]
    assert env.series_of()["b/3.jpg"] == ["b/3.jpg"]


def test_edit_refusals(env: Env) -> None:
    pair = env.series_id("a/1.jpg")
    ids = env.ids()
    both = [ids["a/1.jpg"], ids["a/2.jpg"]]
    assert (
        env.client.post(
            f"/api/v1/groups/{pair}/split", json={"photos": both}, headers=H
        ).status_code
        == 400
    )
    r = env.client.post(
        f"/api/v1/groups/{pair}/photos", json={"remove": [ids["b/4.jpg"]]}, headers=H
    )
    assert r.status_code == 400 and "не в этой группе" in r.json()["error"]
    assert (
        env.client.post(f"/api/v1/groups/{pair}/merge", json={"into": pair}, headers=H).status_code
        == 400
    )
    assert (
        env.client.post("/api/v1/groups/ser_nope/merge", json={"into": pair}, headers=H).status_code
        == 404
    )


def test_merge_series(env: Env) -> None:
    pair, cat = env.series_id("a/1.jpg"), env.series_id("b/4.jpg")
    r = env.client.post(f"/api/v1/groups/{cat}/merge", json={"into": pair}, headers=H)
    assert r.status_code == 200
    env.wait()
    assert env.series_of()["b/4.jpg"] == ["a/1.jpg", "a/2.jpg", "b/4.jpg"]
    assert env.series_id("b/4.jpg") == pair


def test_manual_collection(env: Env) -> None:
    ids = env.ids()
    r = env.client.post(
        "/api/v1/groups",
        json={"kind": "manual", "name": "Для альбома", "photos": [ids["a/1.jpg"], ids["b/4.jpg"]]},
        headers=H,
    )
    assert r.status_code == 200
    gid = r.json()["group"]["id"]
    assert gid.startswith("man_")
    edit = {"add": [ids["b/3.jpg"]], "remove": [ids["a/1.jpg"]]}
    r = env.client.post(f"/api/v1/groups/{gid}/photos", json=edit, headers=H)
    assert r.json()["group"]["photos"] == [ids["b/4.jpg"], ids["b/3.jpg"]]
    (g,) = [g for g in env.manifest()["groups"] if g["id"] == gid]
    assert (g["kind"], g["name"], g["size"], g["library_size"]) == ("manual", "Для альбома", 2, 2)
    bad = env.client.post(f"/api/v1/groups/{gid}/photos", json={"add": ["0" * 32]}, headers=H)
    assert bad.status_code == 400
    rev = env.manifest()["revision"]
    assert env.client.delete(f"/api/v1/groups/{gid}", headers=H).status_code == 200
    assert gid in env.manifest(since=rev)["removed"]["groups"]
    pair = env.series_id("a/1.jpg")
    assert env.client.delete(f"/api/v1/groups/{pair}", headers=H).status_code == 400


def test_animal_groups_by_label(env: Env) -> None:
    catalog = env.services.db.catalog()
    jobs.submit(catalog, jobs.JobKind.GROUPS, None, {})
    env.services.runner.wake()
    env.wait()
    m = env.manifest()
    (cats,) = [g for g in m["groups"] if g["kind"] == "animal"]
    assert cats["name"] == "Кошки" and cats["size"] == 1 and cats["library_size"] == 1
    import hashlib

    assert cats["id"] == "ani_" + hashlib.sha256(b"cat").hexdigest()[:16]
    coffee = next(p for p in m["photos"] if cats["id"] in p["groups"])
    assert coffee["animals"] == {"count": 1, "labels": ["cat"]}
    # повтор — ничего не меняется
    rev = m["revision"]
    jobs.submit(catalog, jobs.JobKind.GROUPS, None, {})
    env.services.runner.wake()
    env.wait()
    assert env.manifest()["revision"] == rev
    _ = ShootId


def test_graph_levels_edges_and_pages(env: Env) -> None:
    g = env.client.get("/api/v1/graph", params={"scope": f"shoot:{env.shoot}"}).json()
    kinds = {n["kind"] for n in g["nodes"]}
    assert {"event", "series"} <= kinds and "decision" not in kinds  # выводимые — не узлы
    series = [n for n in g["nodes"] if n["kind"] == "series"]
    contains = [e for e in g["edges"] if e["kind"] == "contains"]
    assert len(contains) == len(series)  # каждая серия — в событии
    photos = env.client.get(
        "/api/v1/graph", params={"scope": f"shoot:{env.shoot}", "level": "photos"}
    ).json()
    assert photos["total"] == 4 and len(photos["nodes"]) == 4 and photos["next"] is None
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for e in photos["edges"]:
        by_kind.setdefault(e["kind"], []).append(e)
    assert len(by_kind["member"]) == 8  # каждый кадр — в серии и в событии
    assert by_kind["time"] and all(0 < e["weight"] <= 1 for e in by_kind["time"])
    page = env.client.get(
        "/api/v1/graph",
        params={"scope": f"shoot:{env.shoot}", "level": "photos", "limit": 2, "edges": "member"},
    ).json()
    assert page["next"] == 2 and len(page["nodes"]) == 2
    assert {e["kind"] for e in page["edges"]} == {"member"}
    pair = env.series_id("a/1.jpg")
    one = env.client.get(
        "/api/v1/graph", params={"scope": f"group:{pair}", "level": "photos"}
    ).json()
    assert one["total"] == 2
    # библиотека: после пересчёта групп — животные и события всех съёмок
    jobs.submit(env.services.db.catalog(), jobs.JobKind.GROUPS, None, {})
    env.services.runner.wake()
    env.wait()
    lib = env.client.get("/api/v1/graph", params={"kinds": "animal,event"}).json()
    assert {n["kind"] for n in lib["nodes"]} == {"animal", "event"}
    for bad in ({"scope": "everything"}, {"limit": 0}, {"scope": "shoot:nope"}):
        assert env.client.get("/api/v1/graph", params=bad).status_code == 400
    assert env.client.get("/api/v1/graph", params={"level": "atoms"}).status_code == 422


def test_photo_neighbors_by_membership_index(env: Env) -> None:
    """Соседи кадра: его события и серии (по индексу состава, без загрузки всех групп
    съёмки) и соседи по времени в событии — те же, что сортировкой всего события; порядок
    события помнится, пока его состав тот же."""
    import dataclasses

    from photoranker.server import graph as GR
    from photoranker.server import groups as G

    catalog = env.services.db.catalog()
    ids = env.ids()
    events = G.groups(catalog, env.shoot, G.GroupKind.EVENT)
    series = G.groups(catalog, env.shoot, G.GroupKind.SERIES)
    for rel, pid in ids.items():
        found = G.groups_of_photo(catalog, pid, (G.GroupKind.EVENT, G.GroupKind.SERIES))
        expect = {g.id for g in events + series if pid in g.members}
        assert {g.id for g in found} == expect and len(found) == len(expect), rel
        r = env.client.get("/api/v1/graph/neighbors", params={"node": pid}).json()
        nodes = {n["id"] for n in r["nodes"]}
        assert expect <= nodes, rel
        # соседи по времени — предыдущий и следующий в событии, как полной сортировкой
        (event,) = [g for g in events if pid in g.members]
        ordered = GR._by_time(catalog, list(event.members))
        k = ordered.index(pid)
        want = {ordered[j] for j in (k - 1, k + 1) if 0 <= j < len(ordered)}
        got = {e["b"] if e["a"] == pid else e["a"] for e in r["edges"] if e["kind"] == "time"}
        assert got == want, rel
    two = env.client.get("/api/v1/graph/neighbors", params={"node": ids["a/1.jpg"], "hops": 2})
    assert two.status_code == 200 and len(two.json()["nodes"]) >= 3
    # порядок события — из кэша, пока состав тот же; другой состав — сортируется заново
    (event,) = [g for g in events if ids["a/1.jpg"] in g.members]
    GR._ORDER.clear()
    first = GR._time_neighbours(catalog, event, ids["a/2.jpg"])
    cached = GR._ORDER[(str(catalog.path), event.id)]
    assert GR._time_neighbours(catalog, event, ids["a/2.jpg"]) == first
    assert GR._ORDER[(str(catalog.path), event.id)] is cached
    fewer = dataclasses.replace(
        event, members=tuple(m for m in event.members if m != ids["a/1.jpg"])
    )
    assert ids["a/1.jpg"] not in GR._time_neighbours(catalog, fewer, ids["a/2.jpg"])
    assert GR._ORDER[(str(catalog.path), event.id)] is not cached
    assert GR._time_neighbours(catalog, event, "нет такого") == []
    assert G.groups_of_photo(catalog, "нет такого", (G.GroupKind.EVENT,)) == []


def test_group_similarity_edges(env: Env) -> None:
    """Похожие группы — по косинусу центров векторов кадров; без изменений не пересчитываются."""
    from photoranker.server import groups as G
    from photoranker.server.regroup import GROUP_SIMILAR_MIN, group_similarity

    ids = env.ids()
    catalog = env.services.db.catalog()
    one = G.create_manual(catalog, "Первая", [ids["a/1.jpg"], ids["a/2.jpg"]])
    same = G.create_manual(catalog, "Та же", [ids["a/1.jpg"], ids["a/2.jpg"]])
    G.create_manual(catalog, "Одна", [ids["b/3.jpg"]])  # от двух кадров — иначе не узел
    analysis, _ = pipelines(SeriesStage())
    assert group_similarity(catalog, analysis)
    assert not group_similarity(catalog, analysis)  # то же — без пересчёта
    rows = catalog.fetch("SELECT a, b, weight FROM edges WHERE kind = 'group_similar'")
    pairs = {frozenset((r["a"], r["b"])): r["weight"] for r in rows}
    assert pairs[frozenset((one.id, same.id))] == pytest.approx(1.0, abs=1e-4)
    assert all(w >= GROUP_SIMILAR_MIN for w in pairs.values())
    g = env.client.get("/api/v1/graph", params={"kinds": "manual", "edges": "group_similar"}).json()
    assert {(e["a"], e["b"]) for e in g["edges"]} >= {tuple(sorted((one.id, same.id)))}
    G.delete_group(catalog, same.id)
    assert group_similarity(catalog, analysis)  # состав изменился — пересчёт
    left = catalog.fetch("SELECT a, b FROM edges WHERE kind = 'group_similar'")
    assert all(same.id not in (r["a"], r["b"]) for r in left)  # удалённой группы нет в рёбрах
