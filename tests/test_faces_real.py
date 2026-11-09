"""Настоящие модели лиц (YuNet, FaceMesh V2, Blendshape V2) на реальных снимках.
Медленные: pytest -m slow; пропускаются без файлов моделей (photoranker fetch-models).

Снимки — tests/data/faces (CC0 и общественное достояние, источники — в README там же) и
astronaut из skimage. Пороги — по замерам 2026-10-07 с запасом (в скобках — замер)."""

import shutil
from datetime import datetime
from pathlib import Path

import pytest

from photoranker.analysis.findings import FindingParams, face_eyes_state
from photoranker.assets import FACE_ASSETS, missing
from photoranker.domain.subjects import EyeObservation, Face, Faces, KeypointRole
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import default_models_dir
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import FACES
from photoranker.pipeline.runner import Runner
from photoranker.stages.faces import FaceDetectionStage, FaceStage
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode
from tests.conftest import real_rgb, write_jpeg

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        bool(missing(FACE_ASSETS, default_models_dir())),
        reason="нет файлов моделей лиц (photoranker fetch-models)",
    ),
]
DATA = Path(__file__).parent / "data" / "faces"


def eyes(face: Face) -> tuple[EyeObservation, EyeObservation]:
    assert face.eye_right is not None and face.eye_left is not None
    return face.eye_right, face.eye_left


def measured(e: EyeObservation) -> tuple[float, float]:
    assert e.openness is not None and e.aperture is not None
    return e.openness, e.aperture


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Faces, int, int]]:
    root = tmp_path_factory.mktemp("faces")
    for i, orientation in enumerate([None, 6, 3]):
        write_jpeg(
            root / "shoot" / f"astronaut_{orientation}.jpg",
            real_rgb("astronaut"),
            orientation=orientation,
            taken=datetime(2026, 10, 7, 15, 0, i),
        )
    for f in DATA.glob("*.jpg"):
        shutil.copy(f, root / "shoot" / f.name)
    pipeline = Pipeline((FaceDetectionStage(), FaceStage()))
    out = {}
    with Catalog(root / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, root / "shoot", "s")
        report = Runner(catalog, pipeline, workers=2).run(shoot)  # модели — в рабочих процессах
        # две стадии (поиск лиц и лица) на 6 кадров
        assert (report.computed, report.failed) == (2 * 6, 0), report.failures
        for loc, rec in catalog.shoot_photos(shoot.id):
            a = catalog.artifact(photo_scope(rec.id), "faces", pipeline.fingerprint(FACES))
            assert a is not None and a.payload is not None
            out[loc.rel_path] = (decode(Faces, a.payload), rec.size.width, rec.size.height)
    return out


def only_face(results: dict[str, tuple[Faces, int, int]], name: str) -> Face:
    faces = results[name][0]
    assert len(faces.items) == 1, faces.items
    assert faces.model.startswith("face_detection_yunet_2026may.onnx@")
    return faces.items[0]


def test_open_eyes_and_sides(results: dict[str, tuple[Faces, int, int]]) -> None:
    """Анфас, глаза открыты: левый глаз человека — на снимке справа."""
    right, left = eyes(only_face(results, "astronaut_None.jpg"))
    assert right.center.x < left.center.x
    for e in (right, left):
        openness, aperture = measured(e)
        assert openness > 0.85 and aperture > 0.25  # (0,94–0,95; 0,31)
        assert e.confidence > 0.99


@pytest.mark.parametrize("orientation", [6, 3])
def test_rotated_frame_gives_same_face(
    results: dict[str, tuple[Faces, int, int]], orientation: int
) -> None:
    """Тот же снимок, повёрнутый EXIF на 90° и 180°: глаза — там, куда их переводит поворот
    (замер — 0,3 px), открытость и просвет — те же (замер: ±0,04 и ±0,02). Лицо на боку
    требует перебора поворотов кропа: глаза YuNet у него «как у стоящего»."""
    base = eyes(only_face(results, "astronaut_None.jpg"))
    turned = eyes(only_face(results, f"astronaut_{orientation}.jpg"))
    size = 512
    for b, t in zip(base, turned, strict=True):
        if orientation == 6:  # 90° по часовой: (x, y) → (H − y, x)
            expected = (size - b.center.y, b.center.x)
        else:  # 180°: (x, y) → (W − x, H − y)
            expected = (size - b.center.x, size - b.center.y)
        assert (t.center.x, t.center.y) == pytest.approx(expected, abs=1.5)
        assert measured(t)[0] == pytest.approx(measured(b)[0], abs=0.08)
        assert measured(t)[1] == pytest.approx(measured(b)[1], abs=0.04)
    # поза головы: рыскание и тангаж — те же, крен — плюс поворот кадра
    pb = only_face(results, "astronaut_None.jpg").head_pose
    pt = only_face(results, f"astronaut_{orientation}.jpg").head_pose
    assert pb is not None and pt is not None
    turn = 90.0 if orientation == 6 else 180.0
    assert (pt.yaw, pt.pitch) == (pytest.approx(pb.yaw, abs=3), pytest.approx(pb.pitch, abs=3))
    assert (pt.roll - pb.roll - turn + 180) % 360 - 180 == pytest.approx(0, abs=3)


def test_closed_eyes(results: dict[str, tuple[Faces, int, int]]) -> None:
    for e in eyes(only_face(results, "closed_eyes.jpg")):
        openness, aperture = measured(e)
        assert openness < 0.35 and aperture < 0.08  # (0,14–0,16; 0,03–0,04)
        assert e.iris is not None and e.iris <= 0.03  # между веками — только ресницы (0,00)
    assert face_eyes_state(only_face(results, "closed_eyes.jpg"), FindingParams()) == "closed"


def test_upside_down_face(results: dict[str, tuple[Faces, int, int]]) -> None:
    """Лицо вверх ногами (лежит головой к фотографу), глаза закрыты. Без перебора поворотов
    сетка его не признаёт."""
    face = only_face(results, "upside_down.jpg")
    right, left = eyes(face)
    assert right.center.x > left.center.x  # вверх ногами стороны на снимке меняются местами
    assert face.landmarks is not None
    mouth = face.landmarks.get(KeypointRole.MOUTH_LEFT)
    assert mouth is not None and mouth.y < min(right.center.y, left.center.y)  # рот выше глаз
    for e in (right, left):
        assert e.confidence > 0.99 and measured(e)[1] < 0.12  # просвет (0,07–0,09)
    assert face.head_pose is not None and abs(face.head_pose.roll) > 160  # (−173°)


def test_wink(results: dict[str, tuple[Faces, int, int]]) -> None:
    """Астронавт закрывает левый глаз (описание NASA). Модель недооценивает подмигивание,
    но разница между глазами — явная; видна она только после уточняющих проходов
    (лицо за стеклом шлема, рамка детектора шире лица)."""
    right, left = eyes(only_face(results, "wink.jpg"))
    (open_r, ap_r), (open_l, ap_l) = measured(right), measured(left)
    assert open_l < open_r - 0.25  # (0,49 против 0,91)
    # один глаз закрыт, второй открыт, оба видны — подмигивание, а не пойманное моргание
    assert face_eyes_state(only_face(results, "wink.jpg"), FindingParams()) == "wink"
    assert ap_l < 0.5 * ap_r  # (0,055 против 0,205)
