"""Поза и общий для моделей шаг «несколько масштабов»: перевод в канонический кадр, входы
масштабов и обе модельные стадии в одной волне на поддельной модели."""

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
import pytest

from photoranker.domain.geometry import Rescale, Size
from photoranker.domain.subjects import COCO17, Detections, KeypointRole, Poses, SubjectCategory
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime, ModelSpec, RawPrediction
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import DETECTIONS, POSES
from photoranker.pipeline.runner import Runner, assign_waves
from photoranker.pipeline.stage import PhotoStage, WorkingImage
from photoranker.stages.detection import YoloDetectionStage, predict_scales
from photoranker.stages.pose import YoloPoseStage, to_pose_candidates
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode
from tests.conftest import real_rgb, write_jpeg


def raw_poses(
    boxes: list[list[float]], keypoints: np.ndarray, scores: list[float]
) -> RawPrediction:
    n = len(boxes)
    return RawPrediction(
        boxes=np.array(boxes, np.float32).reshape(n, 4),
        scores=np.array(scores, np.float32),
        classes=np.zeros(n, np.int32),
        masks=(None,) * n,
        keypoints=keypoints.astype(np.float32),
    )


def test_pose_candidates_in_canonical_frame() -> None:
    working, frame = Size(640, 427), Size(6000, 4000)
    kp = np.zeros((3, 17, 3), np.float32)
    kp[0, :, :2] = [320, 200]
    kp[0, :, 2] = 0.8
    kp[0, 1] = [330, 190, 1.4]  # левый глаз; уверенность за пределами [0, 1]
    raw = raw_poses(
        [[64, 42.7, 320, 213.5], [700, 500, 800, 600], [300, 100, 200, 300]],  # 2-я — вне кадра
        kp,
        [0.9, 0.5, 0.7],
    )
    cands = to_pose_candidates(raw, Rescale(working, frame), frame, 640)
    assert len(cands) == 2  # пустая после обрезки кадром рамка отброшена
    first, swapped = cands
    pose = first.value
    assert (pose.box.x0, pose.box.y0, pose.box.x1, pose.box.y1) == pytest.approx(
        (600, 400, 3000, 2000), abs=1
    )
    eye = pose.keypoints.get(KeypointRole.EYE_LEFT)
    assert eye is not None and (eye.x, eye.y) == pytest.approx((3093.75, 1779.86), abs=0.1)
    assert pose.keypoints.confidence_of(KeypointRole.EYE_LEFT) == 1.0
    assert first.model_size == pytest.approx(2400 * 640 / 6000)
    assert first.keypoints is pose.keypoints and first.mask is None and first.label == "person"
    assert swapped.value.box.x0 < swapped.value.box.x1  # перевёрнутая рамка упорядочена
    empty = raw_poses([], np.zeros((0, 0, 3), np.float32), [])
    assert to_pose_candidates(empty, Rescale(working, frame), frame, 640) == []


@dataclass
class FakeCtx:
    size: Size

    def working(self, side: int) -> WorkingImage:
        s = self.size.fit_within(side)
        return WorkingImage(np.zeros((s.height, s.width, 3), np.uint8), Rescale(s, self.size))


class RecordingModel:
    names: ClassVar[dict[int, str]] = {0: "person"}
    model_id = "rec@0"

    def __init__(self) -> None:
        self.calls: list[tuple[int, list[tuple[int, ...]], dict[str, Any]]] = []

    def predict(self, images: Sequence[np.ndarray], **options: Any) -> list[RawPrediction]:
        imgsz = options.pop("imgsz")
        self.calls.append((imgsz, [img.shape for img in images], options))
        return [raw_poses([], np.zeros((0, 17, 3), np.float32), []) for _ in images]


def test_predict_scales_feeds_each_scale_its_own_input() -> None:
    """Каждый масштаб получает копию, вписанную в него (уменьшение — наше, по площади);
    кадр меньше масштаба здесь не увеличивается — это делает подготовка входа процесса моделей."""
    model = RecordingModel()
    ctxs = [FakeCtx(Size(6000, 4000)), FakeCtx(Size(500, 300))]
    out = predict_scales(model, ctxs, (640, 1280), conf=0.3, iou=0.6, max_det=5)  # type: ignore[arg-type]
    assert [(c[0], c[1]) for c in model.calls] == [
        (640, [(427, 640, 3), (300, 500, 3)]),
        (1280, [(853, 1280, 3), (300, 500, 3)]),
    ]
    assert all(
        c[2] == {"conf": 0.3, "iou": 0.6, "max_det": 5, "mask_grid": 64} for c in model.calls
    )
    big, small = out
    assert big[640][1] == Rescale(Size(640, 427), Size(6000, 4000))
    assert big[1280][1] == Rescale(Size(1280, 853), Size(6000, 4000))
    assert small[640][1] == small[1280][1] == Rescale(Size(500, 300), Size(500, 300))


@dataclass(frozen=True)
class FakeDetection(YoloDetectionStage):
    def model_spec(self) -> ModelSpec:
        return ModelSpec("fake", "fake.pt", "segment")


@dataclass(frozen=True)
class FakePose(YoloPoseStage):
    def model_spec(self) -> ModelSpec:
        return ModelSpec("fake", "fake-pose.pt", "pose")


def test_detection_and_pose_run_in_one_wave(
    tmp_path: Path, photo_factory: Callable[..., Path]
) -> None:
    """Обе стадии — в одной волне. Поддельная модель на каждом масштабе находит «человека»
    в центральной четверти входа: два масштаба дают одну фигуру, и в каноническом кадре
    (в том числе повёрнутом) это его центральная четверть."""
    for i, (name, orientation) in enumerate([("astronaut", None), ("coffee", 6), ("chelsea", 8)]):
        photo_factory(
            f"{i}.jpg", name, taken=datetime(2026, 10, 7, 12, 0, i), orientation=orientation
        )
    # Кадр больше обоих масштабов: входы 640 и 1280 разные, ошибка перевода любого из них
    # сдвинула бы его фигуру, и слияние оставило бы две.
    big = cv2.resize(real_rgb("coffee"), (1800, 1200), interpolation=cv2.INTER_CUBIC)
    write_jpeg(
        tmp_path / "shoot" / "3.jpg", big, orientation=6, taken=datetime(2026, 10, 7, 12, 0, 3)
    )
    pipeline = Pipeline((FakeDetection(), FakePose()))
    assert assign_waves([s for s in pipeline.order if isinstance(s, PhotoStage)]) == {
        "detections": 0,
        "poses": 0,
    }
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        report = Runner(catalog, pipeline, workers=0, models=runtime).run(shoot)
        assert (report.computed, report.failed) == (8, 0)
        for _, rec in catalog.shoot_photos(shoot.id):
            scope = photo_scope(rec.id)
            det_a = catalog.artifact(scope, "detections", pipeline.fingerprint(DETECTIONS))
            pose_a = catalog.artifact(scope, "poses", pipeline.fingerprint(POSES))
            assert det_a is not None and det_a.payload is not None
            assert pose_a is not None and pose_a.payload is not None
            det, poses = decode(Detections, det_a.payload), decode(Poses, pose_a.payload)
            w, h = rec.size.width, rec.size.height
            quarter = (w / 4, h / 4, 3 * w / 4, 3 * h / 4)
            assert len(det.items) == 1 and len(poses.items) == 1, (rec.size, det, poses)
            person = det.items[0]
            assert person.category is SubjectCategory.PERSON and person.mask is not None
            b = person.box
            assert (b.x0, b.y0, b.x1, b.y1) == pytest.approx(quarter, abs=0.01 * max(w, h))
            pose = poses.items[0]
            assert pose.keypoints.schema == COCO17
            nose = pose.keypoints.get(KeypointRole.NOSE)
            assert nose is not None and (nose.x, nose.y) == pytest.approx(
                (w / 2, h / 2), abs=0.01 * max(w, h)
            )
            assert poses.model == det.model == "fake@0"
