"""Настоящая модель YOLO в среде моделей. Медленные: pytest -m slow; пропускаются, если
среда моделей или веса не настроены (python3.12 tools/models_env.py)."""

import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest

from photoranker.domain.subjects import Detections, SubjectCategory
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime, default_model_python, default_models_dir
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import DETECTIONS
from photoranker.pipeline.runner import Runner
from photoranker.stages.detection import YoloDetectionStage
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode

pytestmark = pytest.mark.slow

PYTHON = default_model_python()
WEIGHTS = default_models_dir() / YoloDetectionStage().weights
needs_models = pytest.mark.skipif(
    PYTHON is None or not WEIGHTS.exists(),
    reason="нет среды моделей или весов (tools/models_env.py)",
)


@needs_models
def test_yolo_on_real_photos(tmp_path: Path, photo_factory: Callable[..., Path]) -> None:
    plan = [
        ("astronaut", None),
        ("chelsea", None),
        ("coffee", None),
        ("coffee", 6),
        ("astronaut", 8),
    ]
    for i, (name, orientation) in enumerate(plan):
        photo_factory(
            f"{i}.jpg", name, taken=datetime(2026, 9, 14, 15, 0, i), orientation=orientation
        )
    assert PYTHON is not None
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        pipeline = Pipeline((YoloDetectionStage(),))
        report = Runner(catalog, pipeline, workers=0, models=ModelRuntime(python=PYTHON)).run(shoot)
        assert (report.computed, report.failed) == (5, 0)
        assert report.model_device is not None
        got: dict[str, Detections] = {}
        records = {}
        for loc, rec in catalog.shoot_photos(shoot.id):
            a = catalog.artifact(
                photo_scope(rec.id), "detections", pipeline.fingerprint(DETECTIONS)
            )
            assert a is not None and a.payload is not None
            got[loc.rel_path] = decode(Detections, a.payload)
            records[loc.rel_path] = rec

    def best(name: str, label: str) -> object:
        return next((d for d in got[name].items if d.label == label), None)

    person = best("0.jpg", "person")
    assert person is not None and person.category is SubjectCategory.PERSON and person.score > 0.5
    assert person.mask is not None and person.box.contains(person.box.center)
    cat = best("1.jpg", "cat")
    assert cat is not None and cat.category is SubjectCategory.ANIMAL
    cup = best("2.jpg", "cup")
    assert cup is not None and cup.category is SubjectCategory.OBJECT
    assert "yolo26m-seg.pt@" in got["0.jpg"].model

    # Тот же кадр, записанный повёрнутым (EXIF 6): чашка в каноническом кадре — на том же
    # месте, что и у неповёрнутого. Точную геометрию поворота проверяет тест с поддельной
    # моделью (test_models_runner); здесь — что настоящая модель на повёрнутом кадре видит то
    # же. Сеть не инвариантна к повороту: замер 2026-10-06 — IoU 0,795, три стороны рамки
    # совпали в пределах 2 % кадра, нижняя захватила блюдце. Порог — 0,7.
    upright, rotated = best("2.jpg", "cup"), best("3.jpg", "cup")
    assert rotated is not None and records["3.jpg"].size == records["2.jpg"].size.transposed()
    w = records["2.jpg"].size.width
    # поворот на 90° по часовой: (x, y) хранимого → (H − y, x) канонического;
    # обратно в систему неповёрнутого: x = y', y = W_rot − x'
    r = rotated.box  # type: ignore[attr-defined]
    back = (r.y0, records["3.jpg"].size.width - r.x1, r.y1, records["3.jpg"].size.width - r.x0)
    u = upright.box  # type: ignore[attr-defined]
    inter_w = max(0.0, min(u.x1, back[2]) - max(u.x0, back[0]))
    inter_h = max(0.0, min(u.y1, back[3]) - max(u.y0, back[1]))
    union = u.area + (back[2] - back[0]) * (back[3] - back[1]) - inter_w * inter_h
    assert inter_w * inter_h / union > 0.7, (u, back, w)
    _ = sys  # среда моделей — отдельный интерпретатор, не этот
