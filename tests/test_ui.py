"""Интерфейс отбора без браузера: сервисный слой и API v1 сервера (данные страницы,
решения, изображения, экспорт, задания), защита локального слушателя."""

import io
import sys
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from photoranker.analysis.series import SeriesParams
from photoranker.assets import FACE_ASSETS, missing
from photoranker.domain.geometry import Box, Disk, Point
from photoranker.domain.photo import CameraId, CaptureInfo, ShootId, TimeSource
from photoranker.domain.sharpness import (
    DirectionalBlur,
    FocusReport,
    RegionSharpness,
    TargetSharpness,
)
from photoranker.domain.subjects import FocusTarget, TargetLevel
from photoranker.ingest import ingest_directory
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.models import ModelRuntime, default_models_dir
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.runner import Runner
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.server.services import Services
from photoranker.stages.animals import AnimalStage
from photoranker.stages.embedding import EmbeddingStage
from photoranker.stages.exposure import ExposureStage
from photoranker.stages.faces import FaceDetectionStage, FaceStage
from photoranker.stages.focus import FocusStage
from photoranker.stages.probes import FaceProbeStage
from photoranker.stages.ranking import RankingStage
from photoranker.stages.series import SeriesStage
from photoranker.stages.sharpness import SharpnessMapStage
from photoranker.stages.subjects import SubjectsStage
from photoranker.storage.catalog import Catalog
from photoranker.web import library as lib
from photoranker.web.library import Library
from tests.conftest import real_rgb, write_jpeg
from tests.server_env import H, server

SHARPNESS_ONLY = AnalysisSetup(Pipeline((SharpnessMapStage(),)), None, ())


class Env:
    def __init__(self, root: Path, shoot_id: str, client: TestClient, services: Services) -> None:
        self.root, self.shoot_id, self.client, self.services = root, shoot_id, client, services

    @property
    def library(self) -> Library:
        return self.services.library

    def photos(self) -> list[dict[str, Any]]:
        r = self.client.get(f"/api/v1/shoots/{self.shoot_id}/photos", params={"warm": False})
        assert r.status_code == 200, r.text
        return r.json()["photos"]

    def pid(self, path: str) -> str:
        return next(p["id"] for p in self.photos() if p["path"] == path)

    def wait(self, job: dict[str, Any], timeout: float = 60) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            current = self.client.get(f"/api/v1/jobs/{job['id']}").json()["job"]
            if current["state"] not in ("queued", "running"):
                return current
            assert time.monotonic() < deadline, current
            time.sleep(0.02)


@pytest.fixture
def env(tmp_path: Path, photo_factory: Callable[..., Path]) -> Iterator[Env]:
    plan = [
        ("a/1.jpg", "astronaut", 0),
        ("a/2.jpg", "astronaut", 1),
        ("b/3.jpg", "coffee", 40),
        ("b/4.jpg", "chelsea", 41),
    ]
    for rel, name, sec in plan:
        photo_factory(rel, name, taken=datetime(2026, 10, 7, 12, 0, sec))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Съёмка")
        Runner(catalog, SHARPNESS_ONLY.pipeline, workers=0).run(shoot)
    with server(tmp_path, lambda: SHARPNESS_ONLY, catalog=path) as (services, client):
        yield Env(tmp_path, shoot.id, client, services)


def test_library_state_survives_refresh_and_rejects_unknown_cover(env: Env) -> None:
    url = f"/api/v1/shoots/{env.shoot_id}/library"
    cover = env.pid("a/1.jpg")
    assert env.client.put(url, json={"pinned": True, "cover": cover}, headers=H).is_success
    assert env.client.put(url, json={"archived": True}, headers=H).is_success
    (shoot,) = env.client.get("/api/v1/shoots").json()["shoots"]
    assert shoot["pinned"] and shoot["archived"] and shoot["cover"] == cover
    bad = env.client.put(url, json={"cover": "missing", "pinned": False}, headers=H)
    assert bad.status_code == 404
    assert env.client.put(url, json={"cover": None, "archived": False}, headers=H).is_success
    (shoot,) = env.client.get("/api/v1/shoots").json()["shoots"]
    assert shoot["pinned"] and not shoot["archived"] and shoot["cover"] != cover


def test_shoots_and_photos_summary(env: Env) -> None:
    (s,) = env.client.get("/api/v1/shoots").json()["shoots"]
    assert (s["name"], s["photos"], s["rootExists"]) == ("Съёмка", 4, True)
    assert s["analyzed"]["sharpness_map"] == 4 and s["analyzed"]["focus"] == 0
    assert s["first"].startswith("2026-10-07T12:00:00") and s["picks"] == 0
    photos = env.photos()
    assert [p["path"] for p in photos] == ["a/1.jpg", "a/2.jpg", "b/3.jpg", "b/4.jpg"]  # по времени
    p = photos[0]
    assert (p["w"], p["h"], p["flag"], p["choice"], p["rating"]) == (512, 512, "none", None, 0)
    assert p["analysis"] == "partial" and p["main"] is None and p["faces"] is None
    assert photos[1]["ts"] - photos[0]["ts"] == 1


def test_shoot_span_mixes_times_with_and_without_offset(
    tmp_path: Path, photo_factory: Callable[..., Path]
) -> None:
    """Пояс в EXIF есть не у всех кадров (снимки с разных камер, Commons) — первый и
    последний кадр по часам камеры, как при сортировке, а не ошибка сравнения."""
    photo_factory("1.jpg", taken=datetime(2026, 10, 7, 12, 0, 5), offset="+03:00")
    photo_factory("2.jpg", taken=datetime(2026, 10, 7, 12, 0, 0))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        ingest_directory(catalog, tmp_path / "shoot", "Съёмка")
    library = Library(path, default_pipeline())
    try:
        (s,) = library.shoots()
    finally:
        library.close()
    assert s["first"] == "2026-10-07T12:00:00" and s["last"] == "2026-10-07T12:00:05+03:00"


def test_photo_details_and_heatmap(env: Env) -> None:
    pid = env.pid("b/3.jpg")
    d = env.client.get(f"/api/v1/shoots/{env.shoot_id}/photos/{pid}").json()
    assert d["roles"]["sharpness_map"]["status"] == "ok" and d["roles"]["focus"] is None
    x0, y0, x1, y1 = d["heatmap"]["extent"]
    assert (x0, y0) == (0, 0) and x1 >= d["w"] and y1 >= d["h"]  # последние плитки бывают неполными
    r = env.client.get(f"/api/v1/photos/{pid}/heatmap.png", params={"v": d["heatmap"]["version"]})
    assert r.status_code == 200 and "immutable" in r.headers["cache-control"]
    img = Image.open(io.BytesIO(r.content))
    rows, cols = d["heatmap"]["grid"]
    assert img.mode == "RGBA" and img.size == (cols, rows)
    missing_photo = env.client.get(f"/api/v1/shoots/{env.shoot_id}/photos/{'0' * 32}")
    assert missing_photo.status_code == 404 and "нет кадра" in missing_photo.json()["error"]


def test_decisions_need_header_and_known_photos(env: Env) -> None:
    url = f"/api/v1/shoots/{env.shoot_id}/decisions"
    first, second = env.pid("a/1.jpg"), env.pid("a/2.jpg")
    body = {"items": [{"photo_id": first, "choice": "keep", "rating": 3}]}
    assert env.client.put(url, json=body).status_code == 403  # без X-PhotoRanker
    assert env.client.put(url, json=body, headers={**H, "host": "evil.example"}).status_code == 403
    assert (
        env.client.get("/api/v1/shoots", headers={"host": "evil.example:8766"}).status_code == 403
    )
    r = env.client.put(url, json=body, headers=H)
    assert r.json()["items"] == [
        {"photo_id": first, "choice": "keep", "rating": 3, "color": None, "flag": "pick"}
    ]
    revision = r.json()["revision"]  # страница узнаёт по ней своё же событие revision
    assert (
        revision
        == env.client.get(f"/api/v1/shoots/{env.shoot_id}/photos").json()["shoot"]["revision"]
    )
    # только выбор — звёзды остаются; метка ставится и снимается
    env.client.put(url, json={"items": [{"photo_id": first, "choice": "reject"}]}, headers=H)
    env.client.put(url, json={"items": [{"photo_id": first, "color": "red"}]}, headers=H)
    p = env.photos()[0]
    assert (p["flag"], p["choice"], p["rating"], p["color"]) == ("reject", "reject", 3, "red")
    bad = {
        "items": [{"photo_id": second, "choice": "keep"}, {"photo_id": "0" * 32, "choice": "keep"}]
    }
    assert env.client.put(url, json=bad, headers=H).status_code == 404
    assert env.photos()[1]["flag"] == "none"  # пачка не записана частично
    over = {"items": [{"photo_id": second, "rating": 6}]}
    assert env.client.put(url, json=over, headers=H).status_code == 422
    assert (
        env.client.put(
            url, json={"items": [{"photo_id": second, "choice": "maybe"}]}, headers=H
        ).status_code
        == 422
    )
    (s,) = env.client.get("/api/v1/shoots").json()["shoots"]
    assert (s["rejects"], s["rated"]) == (1, 1)


def test_previews_and_originals(env: Env) -> None:
    pid = env.photos()[2]["id"]
    r = env.client.get(f"/api/v1/photos/{pid}/preview", params={"max": 320})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert "immutable" in r.headers["cache-control"]
    assert max(Image.open(io.BytesIO(r.content)).size) == 320
    o = env.client.get(f"/api/v1/photos/{pid}/original")
    assert o.status_code == 200 and o.headers["content-type"] == "image/jpeg"
    assert env.client.get(f"/api/v1/photos/{'0123456789abcdef' * 2}/preview").status_code == 404
    (env.root / "shoot" / "b" / "3.jpg").unlink()
    gone = env.client.get(f"/api/v1/photos/{pid}/original")
    assert gone.status_code == 404 and "не найден" in gone.json()["error"]


def test_static_is_revalidated(env: Env) -> None:
    """Модули страницы всегда перепроверяются: после обновления приложения браузер не
    возьмёт старый JS к новому серверу; неизменный файл — ответ 304."""
    r = env.client.get("/static/ui/core.js")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    again = env.client.get("/static/ui/core.js", headers={"If-None-Match": r.headers["etag"]})
    assert again.status_code == 304


def test_export_list_and_copy(env: Env) -> None:
    url = f"/api/v1/shoots/{env.shoot_id}/decisions"
    items = [
        {"photo_id": env.pid("a/1.jpg"), "choice": "keep"},
        {"photo_id": env.pid("b/4.jpg"), "choice": "best", "rating": 4},
    ]
    env.client.put(url, json={"items": items}, headers=H)
    text = env.client.get(f"/api/v1/shoots/{env.shoot_id}/export.txt").text
    assert text.splitlines() == [
        str(env.root / "shoot" / "a/1.jpg"),
        str(env.root / "shoot" / "b/4.jpg"),
    ]
    rated = env.client.get(
        f"/api/v1/shoots/{env.shoot_id}/export.txt", params={"which": "rated", "min_rating": 4}
    ).text
    assert rated.splitlines() == [str(env.root / "shoot" / "b/4.jpg")]
    dest = env.root / "out"

    def export(folder: str) -> Any:
        return env.client.post(
            f"/api/v1/shoots/{env.shoot_id}/export", json={"folder": folder}, headers=H
        )

    done = env.wait(export(str(dest)).json()["job"])
    assert done["state"] == "done" and done["result"]["copied"] == 2
    assert done["done"] == done["total"] == 2
    assert done["title"] == "экспорт «Съёмка»"
    assert (dest / "a" / "1.jpg").read_bytes() == (env.root / "shoot" / "a" / "1.jpg").read_bytes()
    (dest / "b" / "4.jpg").write_bytes(b"other")  # чужой файл под тем же именем
    again = env.wait(export(str(dest)).json()["job"])
    assert again["result"]["same"] == 1 and again["result"]["conflicts"] == ["b/4.jpg"]
    assert (dest / "b" / "4.jpg").read_bytes() == b"other"  # не перезаписан
    assert again["result"]["partial"]
    history = env.client.get(f"/api/v1/jobs/{again['id']}/files").json()["files"]
    assert {row["name"]: row["outcome"] for row in history} == {
        "a/1.jpg": "same",
        "b/4.jpg": "conflict",
    }
    (dest / "b" / "4.jpg").unlink()
    retry = env.wait(env.client.post(f"/api/v1/jobs/{again['id']}/retry", headers=H).json()["job"])
    assert retry["result"]["copied"] == retry["result"]["total"] == 1
    assert not retry["result"]["partial"]
    inside = env.wait(export(str(env.root / "shoot" / "x")).json()["job"])
    assert inside["state"] == "failed" and "внутри съёмки" in inside["error"]
    assert export("out").status_code == 422


def test_relocate_and_load_named_selection(env: Env) -> None:
    chosen = {env.shoot_id: [env.pid("a/1.jpg"), env.pid("b/4.jpg")]}
    response = env.client.post(
        "/api/v1/export/sets", headers=H, json={"name": "Album", "photos": chosen}
    )
    assert response.status_code == 201
    entry = response.json()
    assert env.client.get("/api/v1/export/sets").json()["sets"] == [entry]
    assert env.client.get(f"/api/v1/export/sets/{entry['id']}").json()["photos"] == chosen
    src = env.root / "shoot"
    moved = env.root / "renamed"
    src.rename(moved)
    wrong = env.root / "wrong"
    (wrong / "a").mkdir(parents=True)
    (wrong / "a/1.jpg").write_bytes(b"other")
    endpoint = f"/api/v1/shoots/{env.shoot_id}/relocate"
    assert (
        env.wait(env.client.post(endpoint, headers=H, json={"path": str(wrong)}).json()["job"])[
            "state"
        ]
        == "failed"
    )
    assert env.library.shoot(env.shoot_id).root == src
    assert (
        env.wait(env.client.post(endpoint, headers=H, json={"path": str(moved)}).json()["job"])[
            "state"
        ]
        == "done"
    )
    assert env.library.shoot(env.shoot_id).root == moved
    assert (
        env.client.post("/api/v1/export/plan", headers=H, json={"photos": chosen}).json()["photos"]
        == 2
    )
    (moved / "a/1.jpg").unlink()
    reimport = env.client.post(
        "/api/v1/shoots", headers=H, json={"path": str(moved), "name": "Съёмка"}
    )
    assert env.wait(reimport.json()["job"])["state"] == "done"
    assert env.client.get(f"/api/v1/shoots/{env.shoot_id}/unavailable").json() == {
        "paths": ["a/1.jpg"],
        "more": False,
    }


def test_ingest_and_analyze_jobs(env: Env, photo_factory: Callable[..., Path]) -> None:
    folder = env.root / "second"
    write_jpeg(folder / "x.jpg", real_rgb("camera"), taken=datetime(2026, 10, 7, 13))
    job = env.client.post("/api/v1/shoots", json={"path": str(folder)}, headers=H).json()["job"]
    done = env.wait(job)
    assert done["state"] == "done" and done["result"]["added"] == 1 and not done["cancellable"]
    shoots = env.client.get("/api/v1/shoots").json()["shoots"]
    second = next(s for s in shoots if s["name"] == "second")
    assert shoots[0]["name"] == "second"  # новые сверху
    bad = env.wait(
        env.client.post("/api/v1/shoots", json={"path": str(env.root / "nope")}, headers=H).json()[
            "job"
        ]
    )
    assert bad["state"] == "failed" and "нет такой папки" in bad["error"]
    analyze = f"/api/v1/shoots/{second['id']}/analyze"
    run = env.wait(env.client.post(analyze, json={}, headers=H).json()["job"])
    assert run["state"] == "done" and run["result"]["computed"] == 1
    groups = env.wait({"id": run["result"]["followup_job_id"]})
    assert groups["kind"] == "groups" and groups["state"] == "done", groups
    atlas = env.wait({"id": groups["result"]["followup_job_id"]})
    assert atlas["kind"] == "atlas" and atlas["state"] == "done", atlas
    again = env.wait(env.client.post(analyze, json={}, headers=H).json()["job"])
    assert again["result"]["cached"] == 1 and again["result"]["computed"] == 0


def test_analysis_exposes_failed_followup_and_can_retry(tmp_path: Path) -> None:
    from tests.test_places import geonames_dump

    folder = tmp_path / "shoot"
    write_jpeg(folder / "photo.jpg", real_rgb("camera"))
    geo_dir = tmp_path / "Фото %20 #1" / "runtime" / "geo"
    geo_dir.mkdir(parents=True)
    db = geo_dir / "places.sqlite"
    db.write_bytes(b"broken database")
    # Без моделей: проверяем реальную цепочку заданий и открытие справочника.
    with server(tmp_path, lambda: SHARPNESS_ONLY, geo_dir=geo_dir) as (s, c):
        env = Env(tmp_path, "", c, s)
        imported = env.wait(
            c.post("/api/v1/shoots", json={"path": str(folder)}, headers=H).json()["job"]
        )
        sid = imported["result"]["shoot_id"]
        url = f"/api/v1/shoots/{sid}/analyze"
        result = env.wait(c.post(url, json={}, headers=H).json()["job"])
        assert result["state"] == "done" and result["result"]["failed"] == 0
        failed = env.wait({"id": result["result"]["followup_job_id"]})
        assert failed["state"] == "failed" and failed["kind"] == "groups"
        assert "справочник мест" in failed["error"] and str(db) in failed["error"]
        assert "followup_job_id" not in (failed["result"] or {})

        # Исправленный справочник: повторный запуск чинит группы без сброса библиотеки.
        from photoranker import geo

        db.unlink()
        geo.fetch(geo_dir, source=str(geonames_dump(tmp_path / "dump")), say=lambda _: None)
        retry = env.wait(c.post(url, json={}, headers=H).json()["job"])
        assert retry["result"]["computed"] == 0 and retry["result"]["cached"] == 1
        groups = env.wait({"id": retry["result"]["followup_job_id"]})
        assert groups["id"] != failed["id"] and groups["state"] == "done", groups
        atlas = env.wait({"id": groups["result"]["followup_job_id"]})
        assert atlas["state"] == "done", atlas


def test_explicit_analysis_retries_errors_and_keeps_successful_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from photoranker.imaging import decode as images

    folder = tmp_path / "Для проекта"
    write_jpeg(folder / "good.jpg", real_rgb("camera"))
    write_jpeg(folder / "Татьяна.jpg", real_rgb("astronaut"))
    read = images.read_image

    def narrow_reader(path: Path, flags: int) -> np.ndarray:
        if path.name == "Татьяна.jpg":
            raise OSError(f"{path}: не удалось декодировать изображение")
        return read(path, flags)

    with server(tmp_path, lambda: SHARPNESS_ONLY) as (services, client):
        env = Env(tmp_path, "", client, services)
        imported = env.wait(
            client.post("/api/v1/shoots", json={"path": str(folder)}, headers=H).json()["job"]
        )
        url = f"/api/v1/shoots/{imported['result']['shoot_id']}/analyze"
        monkeypatch.setattr(images, "read_image", narrow_reader)
        failed = env.wait(client.post(url, json={}, headers=H).json()["job"])["result"]
        assert (failed["computed"], failed["failed"]) == (1, 1)
        monkeypatch.setattr(images, "read_image", read)
        retried = env.wait(client.post(url, json={}, headers=H).json()["job"])["result"]
        assert (retried["computed"], retried["cached"], retried["failed"]) == (1, 1, 0)
        cached = env.wait(client.post(url, json={}, headers=H).json()["job"])["result"]
        assert (cached["computed"], cached["cached"], cached["failed"]) == (0, 2, 0)


# ---- правила сводки ----


def ts(
    level: TargetLevel,
    sigma: float | None,
    support: float,
    subject: int | None = 0,
    *,
    probe: bool = True,
    motion: tuple[float, float] | None = None,
) -> TargetSharpness:
    region = Disk(Point(10, 10), 5) if level is TargetLevel.EYE else Box(0, 0, 100, 100)
    d = None if motion is None else DirectionalBlur(0.1, motion[0], motion[1])
    sh = RegionSharpness(support, support, 1.0, sigma, d)
    return TargetSharpness(FocusTarget(level, region, subject), sh, 1.0, probe)


def report(*targets: TargetSharpness) -> FocusReport:
    return FocusReport(RegionSharpness(1, 1, 1.0, 1.0, None), targets)


def test_motion_only_on_large_regions() -> None:
    eye = ts(TargetLevel.EYE, 2.0, 5000, motion=(3.0, 1.0))
    face = ts(TargetLevel.FACE, 2.0, 5000, motion=(2.9, 1.0))
    still = ts(TargetLevel.FACE, 2.0, 5000, motion=(1.5, 1.0))
    small = ts(TargetLevel.BODY, 2.0, lib.RULES.motion_min_support - 1, motion=(3.0, 1.0))
    assert lib.target_json(eye)["motion"] is None  # по глазу смаз не судят
    m = lib.subject_motion(report(eye, face), 0)
    assert m is not None and m["level"] == "face" and m["ratio"] == 2.9
    assert lib.subject_motion(report(still), 0) is None
    assert lib.subject_motion(report(small), 0) is None


def test_capture_texts() -> None:
    c = CaptureInfo(
        None,
        TimeSource.EXIF_ORIGINAL,
        CameraId("Canon", "Canon EOS R5"),
        None,
        1 / 250,
        2.8,
        400,
        85.0,
    )
    assert lib.exposure_text(c) == "1/250 с · f/2,8 · ISO 400 · 85 мм"
    assert lib.camera_text(c) == "Canon EOS R5"
    assert lib.shutter_text(2.0) == "2 с"


# ---- полный анализ: поддельные модели GPU, настоящие модели лиц ----


@pytest.mark.skipif(
    bool(missing(FACE_ASSETS, default_models_dir())),
    reason="нет моделей лиц (photoranker fetch-models)",
)
def test_full_analysis_in_interface(tmp_path: Path) -> None:
    from tests.test_pose import FakeDetection, FakePose

    shoot_dir = tmp_path / "shoot"
    shoot_dir.mkdir()
    data = Path(__file__).parent / "data" / "faces"
    (shoot_dir / "closed.jpg").write_bytes((data / "closed_eyes.jpg").read_bytes())
    write_jpeg(shoot_dir / "astronaut.jpg", real_rgb("astronaut"), taken=datetime(2026, 10, 7, 12))
    stages = (
        SharpnessMapStage(),
        FaceDetectionStage(),
        FaceStage(),
        FaceProbeStage(),
        FakeDetection(),
        FakePose(),
    )
    pipeline = Pipeline((*stages, AnimalStage(), SubjectsStage(), FocusStage()))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, shoot_dir, "s")
        runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
        assert Runner(catalog, pipeline, workers=0, models=runtime).run(shoot).failed == 0
    library = Library(path, pipeline)
    photos = {p["path"]: p for p in library.photos(shoot.id)["photos"]}
    closed, astro = photos["closed.jpg"], photos["astronaut.jpg"]
    assert closed["analysis"] == astro["analysis"] == "done"
    assert closed["faces"] == 1 and closed["closed"] == 1 and closed["eyes"] == "closed"
    assert astro["eyes"] == "open" and astro["closed"] == 0
    # Поддельная детекция ставит «человека» в центральную четверть кадра, и его голова не
    # совпадает с настоящим лицом: лицо — отдельный объект, а самый заметный — поддельное
    # тело. Главная цель — тело (правило заметности), глаза лица меряются по пробе.
    assert astro["main"]["level"] == "body"
    d = library.photo(shoot.id, astro["id"])
    eyes = [t for t in d["targets"] if t["level"] == "eye"]
    assert len(eyes) == 2 and all(t["probe"] and t["region"]["type"] == "disk" for t in eyes)
    assert d["faces"][0]["state"] == "open"
    mask = d["subjects"][0]["mask"]
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(mask["bits"]), np.uint8))[
        : mask["w"] * mask["h"]
    ]
    assert bits.any() and len(bits) == mask["w"] * mask["h"]
    # кэш сводок: тот же ответ без повторного декодирования
    assert library.photos(shoot.id)["photos"] == list(photos.values())
    library.close()


def test_series_in_photo_summary(env: Env, photo_factory: Callable[..., Path]) -> None:
    """Номер серии по сходству у каждого кадра; кадр, импортированный после расчёта, — без
    номера, пока анализ не пересчитает серии."""
    from tests.test_series_stage import FakeEmbedding, NoSubjects

    assert env.client.get(f"/api/v1/shoots/{env.shoot_id}/photos").json()["series"] is None
    assert all(p["series"] is None for p in env.photos())
    pipeline = Pipeline((FakeEmbedding(), NoSubjects(), SeriesStage()))
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=env.root / "models")
    # показ ищет серии по отпечаткам своего конвейера — подделки те же, что при расчёте
    fakes = {EmbeddingStage: FakeEmbedding(), SubjectsStage: NoSubjects()}
    display = Pipeline(tuple(fakes.get(type(s), s) for s in default_pipeline().stages))
    library = Library(env.root / "lib.db", display)
    with Catalog(env.root / "lib.db") as catalog:
        shoot = catalog.shoot_by_id(ShootId(env.shoot_id))
        assert shoot is not None
        assert Runner(catalog, pipeline, workers=0, models=runtime).run(shoot).failed == 0
        data = library.photos(env.shoot_id)
        # астронавт дважды, кофе, кошка — три серии; у второй и третьей — почему граница
        assert data["series"]["count"] == 3
        first, second, third = data["series"]["items"]
        assert first["cut"] is None and first["size"] == 2 and first["weakest"] > 0.99
        assert second["cut"] == third["cut"] == "similarity" and second["size"] == 1
        assert second["similarity"] < SeriesParams().similarity and second["weakest"] is None
        assert [p["series"] for p in data["photos"]] == [0, 0, 1, 2]
        photo_factory("c/5.jpg", "camera", taken=datetime(2026, 10, 7, 12, 1, 0))
        ingest_directory(catalog, env.root / "shoot", "Съёмка")
        assert [p["series"] for p in library.photos(env.shoot_id)["photos"]] == [0, 0, 1, 2, None]
        Runner(catalog, pipeline, workers=0, models=runtime).run(shoot)
        data = library.photos(env.shoot_id)
        assert data["series"]["count"] == 4
        assert [p["series"] for p in data["photos"]] == [0, 0, 1, 2, 3]
    library.close()


def test_ranking_in_summary_and_details(env: Env) -> None:
    """Оценки ранжирования в сводке сетки (место, лучший, брак, находки) и в сведениях
    кадра (вклады признаков — объяснение)."""
    from tests.test_ranking import GrayFocus
    from tests.test_series_stage import FakeEmbedding, NoSubjects

    assert env.client.get(f"/api/v1/shoots/{env.shoot_id}/photos").json()["ranking"] is None
    stages = (
        FakeEmbedding(),
        NoSubjects(),
        GrayFocus(),
        ExposureStage(),
        SeriesStage(),
        RankingStage(),
    )
    pipeline = Pipeline(stages)
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=env.root / "models")
    fakes = {EmbeddingStage: FakeEmbedding(), SubjectsStage: NoSubjects(), FocusStage: GrayFocus()}
    display = Pipeline(tuple(fakes.get(type(s), s) for s in default_pipeline().stages))
    library = Library(env.root / "lib.db", display)
    with Catalog(env.root / "lib.db") as catalog:
        shoot = catalog.shoot_by_id(ShootId(env.shoot_id))
        assert shoot is not None
        assert Runner(catalog, pipeline, workers=0, models=runtime).run(shoot).failed == 0
    data = library.photos(env.shoot_id)
    # два одинаковых астронавта — равные баллы: серия спорная, выбор за человеком
    assert data["ranking"] == {"model": "rules-v1", "disputed": 1}
    v = {p["path"]: p["verdict"] for p in data["photos"]}
    # два астронавта — одна серия: лучший — один из них; кофе и кошка — одиночные серии
    pair = [v["a/1.jpg"], v["a/2.jpg"]]
    assert sorted(x["rank"] for x in pair) == [1, 2] and all(x["of"] == 2 for x in pair)
    assert [x["best"] for x in pair].count(True) == 1 and all(x["disputed"] for x in pair)
    assert sorted(x["outcome"] for x in pair) == ["best", "equal"]  # различий нет — равноценны
    # одиночный без брака — «лучший» (оставить): по LABELING у него два исхода
    assert v["b/3.jpg"]["of"] == 1 and v["b/3.jpg"]["best"] and not v["b/3.jpg"]["leastBad"]
    best = next(p for p in ("a/1.jpg", "a/2.jpg") if v[p]["best"])
    shown = library.photo(env.shoot_id, env.pid(best))
    assert shown["exposure"]["frame"]["p50"] > 0 and shown["exposure"]["subjects"] == []
    details = shown["verdict"]
    assert details["rank"] == 1 and details["outcome"] == "best"
    # объектов нет (подделка) — главная цель не выбрана, резкость — по кадру; у лучшего из
    # двух одинаковых штрафов нет: вкладов нет, резкость — 100 % от лучшей
    assert details["contributions"] == [] and details["sharpness"] == 1.0
    library.close()


def test_best_and_least_bad_places() -> None:
    """Лучший — первый кадр серии без брака, и одиночный тоже; в серии, где брак у всех,
    первый — «лучший из брака» (только предложение); непроанализированный — ни то ни другое."""
    from photoranker.domain.photo import PhotoId
    from photoranker.domain.ranking import PhotoVerdict
    from photoranker.web.library import Placed

    def placed(rank: int, size: int, *, rejected: bool = False, analyzed: bool = True) -> Placed:
        v = PhotoVerdict(PhotoId("a"), rank, 0.5, rejected, (), (), None, None, analyzed)
        return Placed(v, 0, size, False)

    assert placed(1, 1).best and not placed(1, 1).least_bad
    assert not placed(1, 1, rejected=True).best and not placed(1, 1, rejected=True).least_bad
    assert placed(1, 3).best and not placed(2, 3).best
    assert placed(1, 3, rejected=True).least_bad and not placed(2, 3, rejected=True).least_bad
    assert not placed(1, 1, analyzed=False).best


def test_decision_compare_and_set_is_atomic_and_preserves_other_fields(env: Env) -> None:
    first, second = env.pid("a/1.jpg"), env.pid("a/2.jpg")
    url = f"/api/v1/shoots/{env.shoot_id}/decisions"

    def put(items: list[dict[str, Any]]) -> Any:
        return env.client.put(url, json={"items": items}, headers=H)

    assert put([{"photo_id": first, "choice": "best", "rating": 5}]).status_code == 200
    r = put([{"photo_id": first, "choice": "reject", "expected": {"choice": "best"}}])
    assert r.status_code == 200
    assert r.json()["items"][0]["rating"] == 5
    revision = r.json()["revision"]
    # A stale undo and another valid change form one transaction: neither is written.
    r = put(
        [
            {"photo_id": second, "rating": 4},
            {"photo_id": first, "choice": None, "expected": {"choice": "best"}},
        ]
    )
    assert r.status_code == 409
    assert next(p for p in env.photos() if p["id"] == second)["rating"] == 0
    assert env.services.db.catalog().revision(ShootId(env.shoot_id)) == revision
    # No-op writes neither issue revisions nor rewrite decision timestamps.
    assert put([{"photo_id": first, "choice": "reject"}]).json()["revision"] == revision


def test_cross_shoot_decisions_are_one_transaction(env: Env, tmp_path: Path) -> None:
    first = env.pid("a/1.jpg")
    second = env.services.db.catalog().create_shoot("other", tmp_path / "other")
    r = env.client.put(
        "/api/v1/decisions",
        headers=H,
        json={
            "items": [
                {"shoot_id": env.shoot_id, "photo_id": first, "choice": "keep"},
                {"shoot_id": str(second.id), "photo_id": "0" * 32, "choice": "reject"},
            ]
        },
    )
    assert r.status_code == 404
    assert next(p for p in env.photos() if p["id"] == first)["choice"] is None


def test_changed_source_is_not_served_under_the_old_content_id(env: Env) -> None:
    pid = env.pid("a/1.jpg")
    source = env.library.item(env.shoot_id, pid).path
    source.write_bytes(source.read_bytes() + b"changed")
    response = env.client.get(f"/api/v1/photos/{pid}/original")
    assert response.status_code == 404
    assert "изменился" in response.json()["error"]
