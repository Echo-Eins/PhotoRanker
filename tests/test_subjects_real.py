"""Сборка объектов на настоящих моделях (YOLO26 seg и pose, YuNet, FaceMesh). Медленные:
pytest -m slow; пропускаются без среды моделей или файлов моделей лиц."""

import shutil
from pathlib import Path

import pytest

from photoranker.assets import FACE_ASSETS, missing
from photoranker.domain.subjects import SubjectCategory, Subjects
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime, default_model_python, default_models_dir
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import SUBJECTS
from photoranker.pipeline.runner import Runner
from photoranker.stages.animals import AnimalStage
from photoranker.stages.detection import YoloDetectionStage
from photoranker.stages.faces import FaceStage
from photoranker.stages.pose import YoloPoseStage
from photoranker.stages.subjects import SubjectsStage
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode
from tests.conftest import real_rgb, write_jpeg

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


def test_one_subject_per_person(tmp_path: Path) -> None:
    """У каждого из снимков один человек — и он собирается в один объект с маской, позой,
    лицом и глазами из сетки. На wink.jpg рамка позы — голова и торс, детекции — весь
    скафандр с руками (IoU 0,36): без сопоставления по точкам внутри маски получались два
    «человека»."""
    shoot = tmp_path / "shoot"
    shoot.mkdir()
    for name in ("wink.jpg", "closed_eyes.jpg", "upside_down.jpg"):
        shutil.copy(Path(__file__).parent / "data" / "faces" / name, shoot / name)
    write_jpeg(shoot / "astronaut.jpg", real_rgb("astronaut"))
    assert PYTHON is not None
    pipeline = Pipeline(
        (FaceStage(), YoloDetectionStage(), YoloPoseStage(), AnimalStage(), SubjectsStage())
    )
    with Catalog(tmp_path / "lib.db") as catalog:
        s, _ = ingest_directory(catalog, shoot, "s")
        report = Runner(catalog, pipeline, workers=2, models=ModelRuntime(python=PYTHON)).run(s)
        assert report.failed == 0, report.failures
        for loc, rec in catalog.shoot_photos(s.id):
            a = catalog.artifact(photo_scope(rec.id), "subjects", pipeline.fingerprint(SUBJECTS))
            assert a is not None and a.payload is not None
            people = [
                x
                for x in decode(Subjects, a.payload).items
                if x.category is SubjectCategory.PERSON and x.score >= 0.5
            ]
            assert len(people) == 1, (loc.rel_path, people)
            (p,) = people
            assert p.face is not None and p.keypoints is not None and p.mask is not None
            assert len(p.eyes) == 2 and all(e.openness is not None for e in p.eyes)
            assert p.index == 0, loc.rel_path  # человек — самый заметный объект кадра
