"""Цели фокуса на настоящих моделях: от снимка до FocusReport. Медленные: pytest -m slow;
пропускаются без среды моделей или файлов моделей лиц."""

import shutil
from pathlib import Path

import cv2
import pytest

from photoranker.assets import FACE_ASSETS, missing
from photoranker.domain.sharpness import FocusReport, TargetSharpness
from photoranker.domain.subjects import TargetLevel
from photoranker.ingest import ingest_directory
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.models import ModelRuntime, default_model_python, default_models_dir
from photoranker.pipeline.roles import FOCUS
from photoranker.pipeline.runner import Runner
from photoranker.stages.detection import YoloDetectionStage
from photoranker.stages.pose import YoloPoseStage
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode

PYTHON = default_model_python()
WEIGHTS = [default_models_dir() / s.weights for s in (YoloDetectionStage(), YoloPoseStage())]
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        PYTHON is None
        or not all(w.exists() for w in WEIGHTS)
        or bool(missing(FACE_ASSETS, default_models_dir())),
        reason="нет среды моделей, весов YOLO или файлов моделей лиц",
    ),
]
DATA = Path(__file__).parent / "data" / "faces"
FACE = (314, 190, 614, 589)  # рамка лица на closed_eyes.jpg (замер стадии лиц)


@pytest.fixture(scope="module")
def reports(tmp_path_factory: pytest.TempPathFactory) -> dict[str, FocusReport]:
    root = tmp_path_factory.mktemp("focus")
    shoot = root / "shoot"
    shoot.mkdir()
    for f in DATA.glob("*.jpg"):
        shutil.copy(f, shoot / f.name)
    # то же, но размыто только лицо (σ 1 px) — «промах фокуса на лице»
    img = cv2.imread(str(DATA / "closed_eyes.jpg"))
    x0, y0, x1, y1 = FACE
    img[y0 - 40 : y1 + 40, x0 - 40 : x1 + 40] = cv2.GaussianBlur(
        img[y0 - 40 : y1 + 40, x0 - 40 : x1 + 40], (0, 0), 1.0
    )
    cv2.imwrite(str(shoot / "closed_eyes_soft.png"), img)  # без потерь: сравнение честное
    sharp = cv2.imread(str(DATA / "closed_eyes.jpg"))
    cv2.imwrite(str(shoot / "closed_eyes_sharp.png"), sharp)
    assert PYTHON is not None
    pipeline = default_pipeline()
    out = {}
    with Catalog(root / "lib.db") as catalog:
        s, _ = ingest_directory(catalog, shoot, "s")
        report = Runner(catalog, pipeline, workers=2, models=ModelRuntime(python=PYTHON)).run(s)
        assert report.failed == 0, report.failures
        for loc, rec in catalog.shoot_photos(s.id):
            a = catalog.artifact(photo_scope(rec.id), "focus", pipeline.fingerprint(FOCUS))
            assert a is not None and a.payload is not None
            out[loc.rel_path] = decode(FocusReport, a.payload)
    return out


def of(report: FocusReport, level: TargetLevel) -> list[TargetSharpness]:
    return [t for t in report.targets if t.target.level is level and t.target.subject == 0]


@pytest.mark.parametrize("name", ["closed_eyes.jpg", "wink.jpg", "upside_down.jpg"])
def test_targets_of_a_person(reports: dict[str, FocusReport], name: str) -> None:
    r = reports[name]
    eyes, faces, bodies = (
        of(r, lv) for lv in (TargetLevel.EYE, TargetLevel.FACE, TargetLevel.BODY)
    )
    assert len(eyes) == 2 and len(faces) == 1 and len(bodies) == 1
    assert all(t.probe for t in eyes + faces) and not bodies[0].probe
    assert faces[0].sharpness.edge_sigma is not None and r.frame.edge_sigma is not None


def test_soft_face_shows_in_eyes_and_face(reports: dict[str, FocusReport]) -> None:
    """Размыто только лицо: глаза и лицо (по пробе) ухудшаются заметно, тело и кадр (по
    карте) — почти нет. Так промах фокуса на лице отличается от общей мягкости кадра."""
    sharp, soft = reports["closed_eyes_sharp.png"], reports["closed_eyes_soft.png"]

    def sigma(r: FocusReport, level: TargetLevel) -> float:
        values = [t.edge_sigma_frame for t in of(r, level)]
        assert all(v is not None for v in values)
        return max(values)  # type: ignore[type-var]

    ratios = {
        lv: sigma(soft, lv) / sigma(sharp, lv)
        for lv in (TargetLevel.EYE, TargetLevel.FACE, TargetLevel.BODY)
    }
    assert sharp.frame.edge_sigma is not None and soft.frame.edge_sigma is not None
    frame_ratio = soft.frame.edge_sigma / sharp.frame.edge_sigma
    # замер 2026-10-07: глаза ×1,27, лицо ×1,83, тело ×1,05, кадр ×1,08 (глаза закрыты —
    # ресницы и складка века мягче кожи, поэтому прирост у глаз меньше, чем у лица)
    assert ratios[TargetLevel.EYE] > 1.15 and ratios[TargetLevel.FACE] > 1.4, ratios
    assert ratios[TargetLevel.BODY] < 1.15 and frame_ratio < 1.15, (ratios, frame_ratio)
