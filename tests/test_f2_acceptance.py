"""Приёмка Ф2 целиком (PLATFORM, пункт Ф2; docs/GROUPS.md, раздел 10) — на одной библиотеке
через сервер, как у пользователя:

1. узнавание включено, съёмка разобрана: в манифесте (строгая схема) все виды групп Ф2 —
   серии, события, места, сгустки, люди, животные, находки, решения, альбом, коллекция; у
   кадров `place`, `capture.gps`, `subjects[].person`, `duplicate_of`;
2. правки пользователя: имя человека, «это не она», перенос кадра в серию, имя сгустка;
3. сервер перезапущен с новыми версиями стадий серий, смысла и лиц (как после обновления):
   пересчёт не меняет id и имена групп, правки на месте;
4. узнавание выключено: в каталоге и манифесте нет ничего о лицах, альбом по человеку пуст.

Лица — настоящие YuNet и SFace (без моделей тест пропускается), остальное — подделки стадий.
"""

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
import pytest

from photoranker import geo
from photoranker.domain.geometry import Box
from photoranker.domain.subjects import Subject, SubjectCategory, Subjects
from photoranker.ingest import ingest_directory
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.models import ModelRuntime, default_models_dir
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import FACES, SUBJECTS, Role
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.pipeline.stage import PhotoContext, PhotoStage
from photoranker.server import jobs
from photoranker.server.regroup import people_enabled
from photoranker.server.services import Services
from photoranker.stages.embedding import EmbeddingStage
from photoranker.stages.exposure import ExposureStage
from photoranker.stages.face_embeddings import FaceEmbeddingStage
from photoranker.stages.faces import FaceDetectionStage, FaceStage
from photoranker.stages.focus import FocusStage
from photoranker.stages.ranking import RankingStage
from photoranker.stages.semantic import SemanticStage
from photoranker.stages.series import SeriesStage
from photoranker.stages.subjects import SubjectsStage
from photoranker.storage.catalog import Catalog
from tests.conftest import real_rgb, write_jpeg
from tests.server_env import H, server
from tests.test_gps import with_gps
from tests.test_groups import SeriesV99
from tests.test_people import SFaceV2, needs_models, rgb
from tests.test_places import geonames_dump
from tests.test_series_stage import FakeEmbedding
from tests.test_server_manifest import GrayFrameFocus, check
from tests.test_visual import ColorMeaning, ColorMeaningV2

T = datetime(2026, 10, 7, 12, 0, 0)
F2_KINDS = {
    "series", "event", "place", "visual", "person", "animal", "finding", "decision", "album",
    "manual",
}  # fmt: skip


@dataclass(frozen=True)
class FacesAndCat(PhotoStage[Subjects]):
    """Подделка объектов: каждое найденное лицо — человек с этим лицом; на кадре кофе
    (400 × 600) — ещё и кошка."""

    implementation: ClassVar[str] = "subjects.faces-and-cat"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = SUBJECTS
    requires: ClassVar[tuple[Role[Any], ...]] = (FACES,)

    def run(self, ctx: PhotoContext) -> Subjects:
        faces = ctx.require(FACES)
        items = [
            Subject(i, SubjectCategory.PERSON, "person", f.box, f.score, None, f, None, (), 0.5)
            for i, f in enumerate(faces.items)
        ]
        if ctx.rgb().shape[:2] == (400, 600):
            cat = Box(100, 100, 300, 300)
            items.append(
                Subject(
                    len(items), SubjectCategory.ANIMAL, "cat", cat, 0.9, None, None, None, (), 0.5
                )
            )
        return Subjects(tuple(items))


def pipelines(*, v2: bool, people: bool) -> tuple[Pipeline, Pipeline]:
    """Анализ и показ: показ — конвейер по умолчанию с теми же подделками (узнавание не
    часть показа); v2 — новые версии стадий серий, смысла и лиц."""
    series = SeriesV99() if v2 else SeriesStage()
    meaning = ColorMeaningV2() if v2 else ColorMeaning()
    faces: tuple[PhotoStage[Any], ...] = (
        ((SFaceV2() if v2 else FaceEmbeddingStage()),) if people else ()
    )
    analysis = Pipeline(
        (FakeEmbedding(), FaceDetectionStage(), FaceStage(), FacesAndCat(), GrayFrameFocus(),
         ExposureStage(), meaning, *faces, series, RankingStage())
    )  # fmt: skip
    fakes: dict[type, PhotoStage[Any]] = {
        EmbeddingStage: FakeEmbedding(),
        SubjectsStage: FacesAndCat(),
        FocusStage: GrayFrameFocus(),
        SemanticStage: meaning,
        SeriesStage: series,
    }
    shown = Pipeline(tuple(fakes.get(type(s), s) for s in default_pipeline().stages))
    if v2:  # узнавание включено: отпечаток лиц — новой версии
        shown = Pipeline((*shown.stages, SFaceV2()))
    return analysis, shown


def library(folder: Path) -> None:
    """Один человек трижды и двое других; два кадра у кремля (кошка на кофе); снимок и его
    уменьшенная копия; пять красных и пять зелёных кадров для сгустков."""
    wink = rgb("wink.jpg")
    h, w = wink.shape[:2]
    write_jpeg(folder / "faces/a.jpg", wink, taken=T)
    darker = cv2.convertScaleAbs(wink[h // 20 :, w // 20 :], alpha=0.85, beta=-12)
    write_jpeg(folder / "faces/b.jpg", darker, taken=T.replace(second=5))
    small = cv2.resize(wink, (int(w * 0.85), int(h * 0.85)), interpolation=cv2.INTER_AREA)
    write_jpeg(
        folder / "faces/c.jpg",
        cv2.convertScaleAbs(small, alpha=1.1, beta=8),
        taken=T.replace(second=10),
    )
    write_jpeg(folder / "faces/d.jpg", rgb("closed_eyes.jpg"), taken=T.replace(minute=1))
    write_jpeg(folder / "faces/e.jpg", rgb("upside_down.jpg"), taken=T.replace(minute=2))
    stamp = T.replace(hour=13).timestamp()
    for i, (lat, lon) in enumerate(((55.7988, 49.1052), (55.7990, 49.1060))):
        p = with_gps(folder / f"kazan/k{i}.jpg", lat, lon)
        import os

        os.utime(p, (stamp + i * 60, stamp + i * 60))  # времени в EXIF нет — по файлу
    big = cv2.resize(real_rgb("astronaut"), (1024, 1024), interpolation=cv2.INTER_CUBIC)
    write_jpeg(folder / "dup/IMG_1.jpg", big, taken=T.replace(hour=14))
    write_jpeg(
        folder / "dup/IMG_1_small.jpg",
        cv2.resize(big, (400, 400), interpolation=cv2.INTER_AREA),
        taken=T.replace(hour=14),
    )
    rng = np.random.default_rng(7)
    for color, rgb_value in (("red", (200, 30, 30)), ("green", (30, 190, 40))):
        for i in range(5):
            img = np.full((64, 64, 3), rgb_value, np.uint8)
            img = np.clip(img.astype(int) + rng.integers(-8, 8, img.shape), 0, 255).astype(np.uint8)
            write_jpeg(
                folder / f"color/{color}_{i}.jpg", img, taken=T.replace(hour=15, minute=i * 3)
            )


class Session:
    def __init__(self, services: Services, client: Any, shoot: str) -> None:
        self.services, self.client, self.shoot = services, client, shoot

    def wait(self) -> None:
        deadline = time.monotonic() + 180
        while any(
            j.state.value in ("queued", "running") for j in jobs.recent(self.services.db.catalog())
        ):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        failed = [j for j in jobs.recent(self.services.db.catalog()) if j.state.value == "failed"]
        assert not failed, [j.json() for j in failed]

    def regroup(self) -> None:
        jobs.submit(self.services.db.catalog(), jobs.JobKind.GROUPS, None, {})
        self.services.runner.wake()
        self.wait()

    def manifest(self) -> dict[str, Any]:
        r = self.client.get(f"/api/v1/shoots/{self.shoot}/manifest")
        assert r.status_code == 200, r.text
        return check(r.json())


def by_path(m: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {p["client"]["files"][0]["path"]: p for p in m["photos"]}


def snapshot(m: dict[str, Any]) -> dict[str, tuple[str, str, tuple[str, ...]]]:
    """id группы → (вид, имя, пути её кадров в съёмке)."""
    paths = {p["photo_id"]: p["client"]["files"][0]["path"] for p in m["photos"]}
    return {
        g["id"]: (
            g["kind"],
            g["name"],
            tuple(sorted(paths[p["photo_id"]] for p in m["photos"] if g["id"] in p["groups"])),
        )
        for g in m["groups"]
    }


@needs_models
def test_f2_acceptance(tmp_path: Path) -> None:
    library(tmp_path / "shoot")
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Свадьба")
    gazetteer = geo.fetch(
        tmp_path / "geo", source=str(geonames_dump(tmp_path / "dump")), say=lambda _: None
    )
    # настоящие модели: при свободной видеокарте планировщик отдаёт поиск лиц ей (YuNet в
    # ONNX), и пустой каталог давал «нет модели» на каждом кадре
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=default_models_dir())

    def run(v2: bool, body: Callable[[Session], None]) -> None:
        box: dict[str, Services] = {}

        def setup() -> AnalysisSetup:
            people = people_enabled(box["services"].db.catalog())
            return AnalysisSetup(pipelines(v2=v2, people=people)[0], runtime, ())

        _, shown = pipelines(v2=v2, people=True)
        with server(
            tmp_path,
            setup,
            catalog=path,
            display=shown,
            strict=True,
            geo_dir=gazetteer.parent,
            models_dir=tmp_path / "models",
        ) as (services, client):
            box["services"] = services
            body(Session(services, client, shoot.id))

    state: dict[str, Any] = {}

    def first(s: Session) -> None:
        r = s.client.put("/api/v1/settings/people", json={"enabled": True}, headers=H)
        assert r.status_code == 200
        s.wait()
        s.regroup()
        m = s.manifest()
        kinds = {g["kind"] for g in m["groups"]}
        assert kinds >= F2_KINDS - {"album", "manual"}, kinds
        p = by_path(m)
        # места, GPS, люди на объектах, почти дубликаты
        (place,) = [g for g in m["groups"] if g["kind"] == "place"]
        assert place["name"] == "Казань" and p["kazan/k0.jpg"]["place"]["id"] == place["id"]
        assert p["kazan/k0.jpg"]["capture"]["gps"]["lat"] == pytest.approx(55.7988, abs=1e-4)
        people = {g["id"]: g for g in m["groups"] if g["kind"] == "person"}
        person = next(people[i] for i in p["faces/a.jpg"]["groups"] if i in people)
        for rel in ("faces/a.jpg", "faces/b.jpg", "faces/c.jpg"):
            assert [x["person"] for x in p[rel]["subjects"]] == [person["id"]]
        # и астронавт на снимке и его копии — тоже человек
        (astronaut,) = set(people) - {person["id"]}
        assert [x["person"] for x in p["dup/IMG_1_small.jpg"]["subjects"]] == [astronaut]
        assert p["dup/IMG_1_small.jpg"]["duplicate_of"] == p["dup/IMG_1.jpg"]["photo_id"]
        (animal,) = [g for g in m["groups"] if g["kind"] == "animal"]
        assert person["name"] == "Человек 1 · 3 фото" and animal["size"] == 2

        # правки: имя человека, «это не она», перенос в серию, имя сгустка
        assert (
            s.client.patch(
                f"/api/v1/groups/{person['id']}", json={"name": "Аня"}, headers=H
            ).status_code
            == 200
        )
        units = s.client.get(f"/api/v1/groups/{person['id']}").json()["group"]["units"]
        not_her = next(u for u in units if u.startswith(p["faces/c.jpg"]["photo_id"] + "#"))
        r = s.client.post(
            f"/api/v1/groups/{person['id']}/photos", json={"remove": [not_her]}, headers=H
        )
        assert r.status_code == 200
        series = p["faces/a.jpg"]["series"]["id"]
        r = s.client.post(
            f"/api/v1/groups/{series}/photos",
            json={"add": [p["kazan/k1.jpg"]["photo_id"]]},
            headers=H,
        )
        assert r.status_code == 200
        cluster = max((g for g in m["groups"] if g["kind"] == "visual"), key=lambda g: g["size"])
        s.client.patch(f"/api/v1/groups/{cluster['id']}", json={"name": "Цвет"}, headers=H)
        album = s.client.post(
            "/api/v1/groups",
            json={"kind": "album", "name": "Аня", "rule": "человек:Аня"},
            headers=H,
        ).json()["group"]
        s.client.post(
            "/api/v1/groups",
            json={"kind": "manual", "name": "В печать", "photos": [p["faces/a.jpg"]["photo_id"]]},
            headers=H,
        )
        s.wait()
        s.regroup()
        m = s.manifest()
        assert {g["kind"] for g in m["groups"]} >= F2_KINDS
        p = by_path(m)
        assert [x["person"] for x in p["faces/c.jpg"]["subjects"]] == [
            None
        ]  # одно лицо — не человек
        assert p["kazan/k1.jpg"]["series"]["id"] == series
        (album_g,) = [g for g in m["groups"] if g["id"] == album["id"]]
        assert album_g["size"] == 2 and album_g["rule"] == "человек:Аня"
        state["before"] = snapshot(m)
        state["person"], state["album"] = person["id"], album["id"]
        state["secret"] = bytes(
            s.services.db.catalog().fetch_one(
                "SELECT arrays FROM artifacts WHERE role = 'face_embeddings' AND arrays IS NOT NULL"
            )[0]
        )[-256:]

    def second(s: Session) -> None:
        # новые версии стадий серий, смысла и лиц — пересчёт всего
        s.client.post(f"/api/v1/shoots/{s.shoot}/analyze", json={}, headers=H)
        s.wait()
        s.regroup()
        after = snapshot(s.manifest())
        before = state["before"]
        assert after == before  # те же id, имена и составы — правки на месте
        names = {v[1] for v in after.values()}
        assert {"Аня", "Цвет", "Казань", "В печать"} <= names
        fps = s.services.db.catalog().fetch(
            "SELECT DISTINCT fingerprint FROM artifacts WHERE role = 'face_embeddings'"
        )
        assert len(fps) == 2  # старые и новые эмбеддинги лиц: пересчёт был

    def third(s: Session) -> None:
        r = s.client.put("/api/v1/settings/people", json={"enabled": False}, headers=H)
        assert r.status_code == 200 and r.json()["erased"]["people"] == 2
        m = s.manifest()
        assert "person" not in {g["kind"] for g in m["groups"]}
        assert all(x["person"] is None for p in m["photos"] for x in p["subjects"])
        (album_g,) = [g for g in m["groups"] if g["id"] == state["album"]]
        assert album_g["size"] == 0
        catalog = s.services.db.catalog()
        for table, where in (
            ("artifacts", "role = 'face_embeddings'"),
            ("groups", "kind = 'person'"),
            ("face_members", "1"),
            ("group_edits", "kind = 'person'"),
            ("edges", "kind = 'cooccur'"),
        ):
            assert catalog.fetch(f"SELECT 1 FROM {table} WHERE {where}") == [], table
        on_disk = path.read_bytes()
        wal = path.with_name(path.name + "-wal")
        if wal.exists():
            on_disk += wal.read_bytes()
        assert state["secret"] not in on_disk  # и в свободных страницах файла их нет
        people = s.client.get("/api/v1/settings/people").json()
        assert people == {"enabled": False, "photos_with_faces": 0, "people": 0}
        # анализ после выключения эмбеддинги лиц не считает
        s.client.post(f"/api/v1/shoots/{s.shoot}/analyze", json={}, headers=H)
        s.wait()
        assert catalog.fetch("SELECT 1 FROM artifacts WHERE role = 'face_embeddings'") == []

    run(False, first)
    run(True, second)
    run(True, third)
