"""Животные: поза (RTMPose-m, AP-10K) по рамкам детектора и проба головы в полном разрешении.

Исполняется на CPU через OpenCV DNN, как модели лиц: ~20 мс на животное. Идёт после
детекции (ей нужны рамки), кадр в полном разрешении декодируется, только если в кадре
есть млекопитающее нужного размера. Птиц AP-10K не знает (в наборе только
млекопитающие) — у них поза не считается, резкость по-прежнему по телу.

Проба головы — та же, что у лица (FaceProbeStage.probe): глаз зверя на карте кадра 8 Мп
меньше плитки, а «чуть мягкий глаз» виден только в полном разрешении.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import cv2

from photoranker.analysis.animals import (
    AnimalParams,
    crop_for,
    decode_simcc,
    head_box,
    keypoints_in_frame,
    model_input,
)
from photoranker.analysis.sharpness.noise import estimate_noise_sigma_rgb
from photoranker.assets import RTMPOSE_AP10K, verify
from photoranker.domain.animals import AnimalPose, AnimalPoses
from photoranker.domain.geometry import Size
from photoranker.domain.subjects import Detection, Keypoints, SubjectCategory
from photoranker.imaging.decode import RGB8
from photoranker.imaging.opencv_io import read_buffer
from photoranker.pipeline.models import default_models_dir
from photoranker.pipeline.roles import ANIMALS, DETECTIONS, Role
from photoranker.pipeline.stage import PhotoContext, PhotoStage
from photoranker.stages.probes import FaceProbeStage

# Классы COCO, которые есть в AP-10K (23 семейства млекопитающих); птиц там нет.
POSE_LABELS = frozenset(
    {"cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
)


class AnimalPoseModel:
    """Сеть RTMPose одного процесса: файл сверен с реестром, сеть создана один раз."""

    def __init__(self, models_dir: Path) -> None:
        verify(RTMPOSE_AP10K, models_dir)
        onnx = RTMPOSE_AP10K.member(models_dir, RTMPOSE_AP10K.members[0])
        self._net = cv2.dnn.readNetFromONNX(read_buffer(onnx))
        self.model_id = f"rtmpose-m-ap10k@{RTMPOSE_AP10K.sha256[:16]}"

    def keypoints(self, rgb: RGB8, det: Detection, frame: Size) -> Keypoints:
        crop = crop_for(det.box)
        self._net.setInput(model_input(rgb, crop))
        simcc_x, simcc_y = self._net.forward(["simcc_x", "simcc_y"])
        uv, confidence = decode_simcc(simcc_x[0], simcc_y[0])
        return keypoints_in_frame(crop, uv, confidence, frame)


_MODELS: dict[Path, AnimalPoseModel] = {}


def animal_pose_model(models_dir: Path) -> AnimalPoseModel:
    key = models_dir.resolve()
    if key not in _MODELS:
        _MODELS[key] = AnimalPoseModel(key)
    return _MODELS[key]


@dataclass(frozen=True)
class AnimalStage(PhotoStage[AnimalPoses]):
    implementation: ClassVar[str] = "animals.rtmpose-ap10k"
    version: ClassVar[int] = 2  # 2: проба головы — карта резкости с гистерезисом по всему кадру
    provides: ClassVar[Role[Any]] = ANIMALS
    requires: ClassVar[tuple[Role[Any], ...]] = (DETECTIONS,)

    settings: AnimalParams = AnimalParams()
    probes: FaceProbeStage = field(default_factory=FaceProbeStage)  # параметры пробы — как у лиц
    min_side: float = 64.0  # px кадра: у животного мельче точки не различить
    max_animals: int = 8  # по убыванию площади: в стаде поза нужна крупным, не всем

    def run(self, ctx: PhotoContext) -> AnimalPoses:
        frame = ctx.record.size
        animals = sorted(
            (
                d
                for d in ctx.require(DETECTIONS).items
                if d.category is SubjectCategory.ANIMAL
                and d.label in POSE_LABELS
                and min(d.box.width, d.box.height) >= self.min_side
            ),
            key=lambda d: -d.box.area,
        )[: self.max_animals]
        if not animals:
            return AnimalPoses("", None, ())
        model = animal_pose_model(default_models_dir())
        rgb = ctx.rgb()
        noise: float | None = None
        items = []
        for det in animals:
            kp = model.keypoints(rgb, det, frame)
            head = head_box(kp, self.settings)
            probe = None
            if head is not None and max(head.width, head.height) >= self.probes.min_face:
                if noise is None:
                    noise = estimate_noise_sigma_rgb(rgb)
                probe = self.probes.probe(rgb, head, frame, noise)
            items.append(AnimalPose(det.box, kp, head, probe))
        return AnimalPoses(model.model_id, noise, tuple(items))
