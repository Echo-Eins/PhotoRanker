"""Настоящие модели YOLO в среде моделей. Медленные: pytest -m slow; пропускаются, если
среда моделей или веса не настроены (python3.12 tools/models_env.py)."""

import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest

from photoranker.domain.subjects import Detections, KeypointRole, Poses, SubjectCategory
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime, default_model_python, default_models_dir
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import DETECTIONS, POSES
from photoranker.pipeline.runner import Runner
from photoranker.stages.detection import YoloDetectionStage
from photoranker.stages.pose import YoloPoseStage
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode

pytestmark = pytest.mark.slow

PYTHON = default_model_python()
WEIGHTS = [default_models_dir() / s.weights for s in (YoloDetectionStage(), YoloPoseStage())]
needs_models = pytest.mark.skipif(
    PYTHON is None or not all(w.exists() for w in WEIGHTS),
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
        pipeline = Pipeline((YoloDetectionStage(), YoloPoseStage()))
        report = Runner(catalog, pipeline, workers=0, models=ModelRuntime(python=PYTHON)).run(shoot)
        assert (report.computed, report.failed) == (10, 0)
        assert report.model_device is not None
        got: dict[str, Detections] = {}
        poses: dict[str, Poses] = {}
        records = {}
        for loc, rec in catalog.shoot_photos(shoot.id):
            scope = photo_scope(rec.id)
            a = catalog.artifact(scope, "detections", pipeline.fingerprint(DETECTIONS))
            b = catalog.artifact(scope, "poses", pipeline.fingerprint(POSES))
            assert a is not None and a.payload is not None
            assert b is not None and b.payload is not None
            got[loc.rel_path] = decode(Detections, a.payload)
            poses[loc.rel_path] = decode(Poses, b.payload)
            records[loc.rel_path] = rec

    def best(name: str, label: str) -> object:
        return next((d for d in got[name].items if d.label == label), None)

    person = best("0.jpg", "person")
    assert person is not None and person.category is SubjectCategory.PERSON and person.score > 0.5
    assert person.mask is not None and person.box.contains(person.box.center)
    # Человек во весь кадр — одна уверенная фигура, а не обрезки (так было на одном масштабе
    # 1280 px; ещё одна неуверенная «фигура» 0,28 — шлем, это модель).
    confident = [d for d in got["0.jpg"].items if d.label == "person" and d.score >= 0.5]
    assert len(confident) == 1 and confident[0].box.height > 0.8 * records["0.jpg"].size.height
    # Поза того же человека: рамка совпадает с детекцией, лицо — на лице (на одном масштабе
    # 1280 px нос оказывался на груди), «левый» — левый самого человека: на снимке анфас
    # его левый глаз справа.
    sure = [p for p in poses["0.jpg"].items if p.score >= 0.5]
    assert len(sure) == 1 and sure[0].box.iou(confident[0].box) > 0.8
    kp, body = sure[0].keypoints, confident[0].box
    nose = kp.get(KeypointRole.NOSE, 0.5)
    eye_l, eye_r = kp.get(KeypointRole.EYE_LEFT, 0.5), kp.get(KeypointRole.EYE_RIGHT, 0.5)
    assert nose is not None and eye_l is not None and eye_r is not None
    assert nose.y < body.y0 + 0.4 * body.height  # голова — в верхних 40 % фигуры
    assert eye_r.x < nose.x < eye_l.x and max(eye_l.y, eye_r.y) < nose.y
    assert not poses["1.jpg"].items and not poses["2.jpg"].items  # кошка и чашка — без поз
    assert "yolo26m-pose.pt@" in poses["0.jpg"].model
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
