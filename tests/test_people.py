"""Люди (docs/GROUPS.md, раздел 5; приёмка Ф2 «выключение узнавания стирает данные лиц»):
эмбеддинги лиц SFace только при включённом узнавании, сгустки людей, имя пользователя,
правка «это не он», стирание с VACUUM."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
import pytest

from photoranker.assets import FACE_ASSETS, PEOPLE_ASSETS, missing
from photoranker.domain.geometry import Box
from photoranker.domain.subjects import Face, Faces
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import default_models_dir
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.runner import Runner
from photoranker.server import groups as G
from photoranker.server.groups import GroupKind
from photoranker.server.manifest import _person
from photoranker.server.regroup import PEOPLE_SETTING, erase_people, persons
from photoranker.stages.face_embeddings import FaceEmbeddingStage
from photoranker.stages.faces import FaceDetectionStage, FaceStage
from photoranker.storage.catalog import Catalog
from tests.conftest import write_jpeg

FACES = Path(__file__).parent / "data" / "faces"
needs_models = pytest.mark.skipif(
    bool(missing((*FACE_ASSETS, *PEOPLE_ASSETS), default_models_dir())),
    reason="нет моделей лиц или SFace (photoranker fetch-models)",
)


def rgb(name: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(FACES / name)), cv2.COLOR_BGR2RGB)


def shoot_with_one_person_thrice(folder: Path) -> None:
    wink = rgb("wink.jpg")
    write_jpeg(folder / "a.jpg", wink)
    h0, w0 = wink.shape[:2]
    darker = cv2.convertScaleAbs(wink[h0 // 20 :, w0 // 20 :], alpha=0.85, beta=-12)
    write_jpeg(folder / "b.jpg", darker)  # темнее и обрезан — тот же человек
    h, w = wink.shape[:2]
    small = cv2.resize(wink, (int(w * 0.85), int(h * 0.85)), interpolation=cv2.INTER_AREA)
    write_jpeg(folder / "c.jpg", cv2.convertScaleAbs(small, alpha=1.1, beta=8))
    write_jpeg(folder / "d.jpg", rgb("closed_eyes.jpg"))  # другие люди
    write_jpeg(folder / "e.jpg", rgb("upside_down.jpg"))


@pytest.fixture
def library(tmp_path: Path) -> tuple[Catalog, dict[str, str]]:
    shoot_with_one_person_thrice(tmp_path / "shoot")
    catalog = Catalog(tmp_path / "lib.db")
    shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
    Runner(
        catalog, Pipeline((FaceDetectionStage(), FaceStage(), FaceEmbeddingStage())), workers=0
    ).run(shoot)
    catalog.set_setting(PEOPLE_SETTING, "1")
    paths = {r.id: loc.rel_path for loc, r in catalog.shoot_photos(shoot.id)}
    return catalog, paths


@needs_models
def test_one_person_in_three_photos(library: tuple[Catalog, dict[str, str]]) -> None:
    catalog, paths = library
    display = Pipeline(
        (FaceDetectionStage(), FaceStage())
    )  # узнавание — не часть показа: отпечаток тот же
    assert persons(catalog, display)
    (person,) = G.groups(catalog, None, GroupKind.PERSON)
    assert sorted(paths[p] for p in person.members) == ["a.jpg", "b.jpg", "c.jpg"]
    assert person.name == "Человек 1 · 3 фото" and all("#" in u for u in person.units)
    assert not persons(catalog, display)  # то же — ничего
    G.rename(catalog, person.id, "Аня")
    # «это не она» — уменьшенная копия убирается из человека и остаётся одна
    small = next(u for u in person.units if paths[u.split("#")[0]] == "c.jpg")
    G.remove_from(catalog, person, [small])
    assert persons(catalog, display)
    (person,) = G.groups(catalog, None, GroupKind.PERSON)
    assert (person.name, person.name_source) == ("Аня", "user")
    assert sorted(paths[p] for p in person.members) == ["a.jpg", "b.jpg"]


@needs_models
def test_disabling_erases_faces(library: tuple[Catalog, dict[str, str]]) -> None:
    catalog, _ = library
    persons(catalog, Pipeline((FaceDetectionStage(), FaceStage())))
    (person,) = G.groups(catalog, None, GroupKind.PERSON)
    G.remove_from(catalog, person, [person.units[-1]])
    blob = catalog.fetch_one(
        "SELECT arrays FROM artifacts WHERE role = 'face_embeddings' AND arrays IS NOT NULL"
    )
    assert blob is not None
    secret = bytes(blob[0])[-256:]  # байты векторов лиц
    erased = erase_people(catalog)
    assert erased["embeddings"] == 5 and erased["people"] == 1 and erased["edits"] == 1
    assert catalog.setting(PEOPLE_SETTING) == "0"
    assert catalog.fetch("SELECT * FROM artifacts WHERE role = 'face_embeddings'") == []
    assert catalog.fetch("SELECT * FROM groups WHERE kind = 'person'") == []
    assert catalog.fetch("SELECT * FROM face_members") == []
    assert catalog.fetch("SELECT * FROM group_edits WHERE kind = 'person'") == []
    path = catalog.path
    on_disk = path.read_bytes() + (
        path.with_name(path.name + "-wal").read_bytes()
        if path.with_name(path.name + "-wal").exists()
        else b""
    )
    assert secret not in on_disk  # и в свободных страницах файла их нет
    catalog.close()


def test_subject_person_via_face_box() -> None:
    a = Face(Box(10, 10, 50, 50), 0.9, None, None, None)
    b = Face(Box(100, 10, 140, 50), 0.9, None, None, None)
    faces = Faces("m", (a, b))
    who = {("p", 1): "per_x"}
    assert _person("p", Face(Box(100, 10, 140, 50), 0.8, None, None, None), faces, who) == "per_x"
    assert _person("p", a, faces, who) is None
    assert _person("p", None, faces, who) is None and _person("p", b, faces, {}) is None


def test_people_setting_api(tmp_path: Path) -> None:
    from tests.server_env import NETWORK_URL, H, server

    with server(tmp_path, network=True) as (services, client):
        assert client.get("/api/v1/settings/people").json()["enabled"] is False
        code = client.post("/api/v1/pairings", headers=H).json()["code"]
        token = client.post(
            f"{NETWORK_URL}/api/v1/pair", json={"code": code, "kind": "app"}
        ).json()["token"]
        auth = {"Authorization": f"Bearer {token}"}
        r = client.put(
            f"{NETWORK_URL}/api/v1/settings/people", json={"enabled": True}, headers=auth
        )
        assert r.status_code == 403  # только с компьютера сервера
        assert client.put("/api/v1/settings/people", json={"enabled": True}, headers=H).json() == {
            "enabled": True
        }
        assert client.get("/api/v1/settings/people").json()["enabled"] is True
        off = client.put("/api/v1/settings/people", json={"enabled": False}, headers=H).json()
        assert off["enabled"] is False and off["erased"]["people"] == 0
        assert services.db.catalog().setting(PEOPLE_SETTING) == "0"


@dataclass(frozen=True)
class SFaceV2(FaceEmbeddingStage):
    """Новая версия стадии эмбеддингов лиц: те же векторы, другой отпечаток."""

    version: ClassVar[int] = 2


@needs_models
def test_new_face_version_keeps_person_name_and_edits(
    library: tuple[Catalog, dict[str, str]],
) -> None:
    """Приёмка Ф2: пересчёт с новой версией стадии лиц — тот же человек (id), имя
    пользователя и правка «это не она» на месте."""
    catalog, paths = library
    persons(catalog, Pipeline((FaceDetectionStage(), FaceStage())))
    (person,) = G.groups(catalog, None, GroupKind.PERSON)
    G.rename(catalog, person.id, "Аня")
    small = next(u for u in person.units if paths[u.split("#")[0]] == "c.jpg")
    G.remove_from(catalog, person, [small])
    persons(catalog, Pipeline((FaceDetectionStage(), FaceStage())))
    v2 = Pipeline((FaceDetectionStage(), FaceStage(), SFaceV2()))
    for shoot in catalog.shoots():
        Runner(catalog, v2, workers=0).run(shoot)
    marker = catalog.setting("groups.person:library")
    persons(catalog, v2)
    assert catalog.setting("groups.person:library") != marker  # пересчитано по новым векторам
    (again,) = G.groups(catalog, None, GroupKind.PERSON)
    assert (again.id, again.name, again.name_source) == (person.id, "Аня", "user")
    assert sorted(paths[p] for p in again.members) == ["a.jpg", "b.jpg"]
    catalog.close()
