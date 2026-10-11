"""Поза людей: YOLO26m-pose (Ultralytics, 17 точек COCO) через ONNX Runtime.

Как и детекция, считается на двух масштабах (640 и 1280 px) со слиянием: на одном 1280 px
поза человека во весь кадр уезжала — лицо оказывалось на груди (замер 2026-10-06).
Модель позы находит людей сама; с людьми из детекции позы сопоставляются при сборке
объектов. «Левый» в точках — левый для самого человека: на снимке анфас левый глаз
справа (проверено на реальном снимке).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from photoranker.analysis.multiscale import Candidate, merge_multiscale, model_size
from photoranker.domain.geometry import Box, Rescale, Size
from photoranker.domain.subjects import COCO17, Keypoints, Pose, Poses
from photoranker.pipeline.models import LoadedModel, ModelSpec, ModelStage, RawPrediction
from photoranker.pipeline.roles import POSES, Role
from photoranker.pipeline.stage import PhotoContext
from photoranker.stages.detection import predict_scales


def to_pose_candidates(
    raw: RawPrediction, to_canonical: Rescale, frame: Size, scale: int
) -> list[Candidate[Pose]]:
    """Выход модели позы одного масштаба → кандидаты в каноническом кадре (без сопоставления)."""
    out: list[Candidate[Pose]] = []
    if raw.keypoints.shape[1:] != (len(COCO17.roles), 3):
        return out
    for i in range(len(raw.boxes)):
        x0, y0, x1, y1 = (float(v) for v in raw.boxes[i])
        box = to_canonical.box(Box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))).clip(frame)
        if box.is_empty:
            continue
        keypoints = Keypoints(
            COCO17,
            to_canonical.xy(raw.keypoints[i, :, :2]),
            np.clip(raw.keypoints[i, :, 2], 0.0, 1.0).astype(np.float32),
        )
        score = float(np.clip(raw.scores[i], 0.0, 1.0))
        pose = Pose(box, score, keypoints)
        out.append(
            Candidate(
                "person", box, score, scale, model_size(box, frame, scale), None, keypoints, pose
            )
        )
    return out


@dataclass(frozen=True)
class YoloPoseStage(ModelStage[Poses]):
    implementation: ClassVar[str] = "pose.yolo26"  # ONNX Runtime вместо ultralytics
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = POSES

    weights: str = "yolo26m-pose"  # -fp16.onnx на видеокарте, -fp32.onnx на процессоре
    scales: tuple[int, ...] = (640, 1280)
    conf: float = 0.25
    iou: float = 0.7
    max_det: int = 100
    half: bool = True
    batch: int = 4

    def model_spec(self) -> ModelSpec:
        return ModelSpec("yolo", self.weights, "pose", self.half)

    def input_side(self) -> int:
        return max(self.scales)

    def predict(self, model: LoadedModel, ctxs: Sequence[PhotoContext]) -> list[Poses]:
        outputs = predict_scales(
            model, ctxs, self.scales, conf=self.conf, iou=self.iou, max_det=self.max_det
        )
        out = []
        for ctx, by_scale in zip(ctxs, outputs, strict=True):
            frame = ctx.record.size
            candidates = [
                c
                for scale, (raw, to_canonical) in by_scale.items()
                for c in to_pose_candidates(raw, to_canonical, frame, scale)
            ]
            merged = merge_multiscale(candidates)
            out.append(Poses(model.model_id, tuple(c.value for c in merged)))
        return out
