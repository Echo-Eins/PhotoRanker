"""Детекция объектов с масками: Ultralytics YOLO26 (сегментация, классы COCO).

Модель считает на рабочей копии на двух масштабах входа — 640 и 1280 px — и находки
сливаются (analysis.multiscale): крупные объекты — с 640, где они в пределах обучения
модели, мелкие — с 1280. На одном масштабе 1280 человек во весь кадр распадался на
обрезки (замер 2026-10-06). Результат переводится в канонический кадр. Маска — контур от
модели, растеризованный в сетку до mask_grid клеток по длинной стороне рамки (BoxMask).

Классы COCO: person — человек; bird, cat, dog, horse, sheep, cow, elephant, bear, zebra,
giraffe — животное (птицы в первой версии — только до уровня головы и тела); остальное —
предмет.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import cv2
import numpy as np
import numpy.typing as npt

from photoranker.analysis.multiscale import Candidate, merge_multiscale
from photoranker.domain.geometry import Box, BoxMask, Rescale, Size
from photoranker.domain.subjects import Detection, Detections, SubjectCategory
from photoranker.imaging.decode import resize_area
from photoranker.pipeline.models import LoadedModel, ModelSpec, ModelStage, RawPrediction
from photoranker.pipeline.roles import DETECTIONS, Role
from photoranker.pipeline.stage import PhotoContext

COCO_ANIMALS = frozenset(
    {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
)
_SUPERSAMPLE = 4  # растеризация с запасом точности, затем усреднение до сетки


def category_of(label: str) -> SubjectCategory:
    if label == "person":
        return SubjectCategory.PERSON
    if label in COCO_ANIMALS:
        return SubjectCategory.ANIMAL
    return SubjectCategory.OBJECT


def rasterize_mask(polygon: npt.NDArray[np.float32], box: Box, cells: int) -> BoxMask | None:
    """Контур в каноническом кадре → булева сетка, натянутая на рамку. Клетка закрашена,
    если контур покрывает не меньше половины её площади."""
    if len(polygon) < 3 or box.is_empty:
        return None
    long_side = max(box.width, box.height)
    gw = max(1, round(cells * box.width / long_side))
    gh = max(1, round(cells * box.height / long_side))
    scale = np.array([gw * _SUPERSAMPLE / box.width, gh * _SUPERSAMPLE / box.height])
    points = (polygon.astype(np.float64) - [box.x0, box.y0]) * scale
    canvas = np.zeros((gh * _SUPERSAMPLE, gw * _SUPERSAMPLE), np.uint8)
    # 4 дробных бита координат: контур не прилипает к целым пикселям холста.
    cv2.fillPoly(canvas, [np.rint(points * 16).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=4)
    grid = cv2.resize(canvas, (gw, gh), interpolation=cv2.INTER_AREA) >= 128
    return BoxMask(box, grid) if grid.any() else None


def to_detections(
    raw: RawPrediction,
    names: Mapping[int, str],
    to_canonical: Rescale,
    frame: Size,
    *,
    mask_grid: int,
    model_id: str,
) -> Detections:
    items = []
    for i in range(len(raw.boxes)):
        x0, y0, x1, y1 = (float(v) for v in raw.boxes[i])
        box = to_canonical.box(Box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))).clip(frame)
        if box.is_empty:
            continue
        label = names.get(int(raw.classes[i]), str(int(raw.classes[i])))
        polygon = raw.polygons[i] if i < len(raw.polygons) else np.zeros((0, 2), np.float32)
        mask = rasterize_mask(to_canonical.xy(polygon), box, mask_grid) if len(polygon) else None
        score = float(np.clip(raw.scores[i], 0.0, 1.0))
        items.append(Detection(category_of(label), label, box, score, mask))
    items.sort(key=lambda d: d.score, reverse=True)
    return Detections(model_id, tuple(items))


def model_size(box: Box, frame: Size, scale: int) -> float:
    """Длинная сторона рамки в пикселях входа модели. Ultralytics вписывает изображение в
    квадрат scale (увеличивая и уменьшая), так что масштаб — scale / длинная сторона кадра."""
    return max(box.width, box.height) * scale / frame.long_side


def predict_scales(
    model: LoadedModel,
    ctxs: Sequence[PhotoContext],
    scales: Sequence[int],
    *,
    conf: float,
    iou: float,
    max_det: int,
) -> list[dict[int, tuple[RawPrediction, Rescale]]]:
    """Выход модели на каждом масштабе для каждого кадра — с переводом в канонический кадр.

    Вход масштаба — рабочая копия наибольшего масштаба, уменьшенная по площади до размера,
    вписанного в масштаб от канонического кадра (как у всех рабочих копий). Так уменьшает и
    валидация ultralytics; его собственное уменьшение — линейное, с алиасингом. Кадры
    меньше масштаба не увеличиваются здесь — это делает ultralytics.
    """
    working = [ctx.working(max(scales)) for ctx in ctxs]
    out: list[dict[int, tuple[RawPrediction, Rescale]]] = [{} for _ in ctxs]
    for scale in scales:
        inputs = []
        for w in working:
            size = w.to_canonical.dst.fit_within(scale)  # как у рабочих копий: от кадра
            inputs.append((resize_area(w.rgb, size), Rescale(size, w.to_canonical.dst)))
        raws = model.predict(
            [rgb for rgb, _ in inputs], imgsz=scale, conf=conf, iou=iou, max_det=max_det
        )
        for i, (raw, (_, to_canonical)) in enumerate(zip(raws, inputs, strict=True)):
            out[i][scale] = (raw, to_canonical)
    return out


@dataclass(frozen=True)
class YoloDetectionStage(ModelStage[Detections]):
    implementation: ClassVar[str] = "detect.ultralytics"
    version: ClassVar[int] = 2  # 2: два масштаба входа со слиянием вместо одного 1280
    provides: ClassVar[Role[Any]] = DETECTIONS

    weights: str = "yolo26m-seg.pt"
    scales: tuple[int, ...] = (640, 1280)
    conf: float = 0.25
    iou: float = 0.7
    max_det: int = 100
    half: bool = True  # fp16 на CUDA; на CPU не используется
    batch: int = 4
    mask_grid: int = 64

    def model_spec(self) -> ModelSpec:
        return ModelSpec("ultralytics", self.weights, "segment", self.half)

    def input_side(self) -> int:
        return max(self.scales)

    def predict(self, model: LoadedModel, ctxs: Sequence[PhotoContext]) -> list[Detections]:
        outputs = predict_scales(
            model, ctxs, self.scales, conf=self.conf, iou=self.iou, max_det=self.max_det
        )
        out = []
        for ctx, by_scale in zip(ctxs, outputs, strict=True):
            frame = ctx.record.size
            candidates = [
                Candidate(
                    d.label, d.box, d.score, scale, model_size(d.box, frame, scale), d.mask, None, d
                )
                for scale, (raw, to_canonical) in by_scale.items()
                for d in to_detections(
                    raw,
                    model.names,
                    to_canonical,
                    frame,
                    mask_grid=self.mask_grid,
                    model_id=model.model_id,
                ).items
            ]
            merged = merge_multiscale(candidates)
            out.append(Detections(model.model_id, tuple(c.value for c in merged)))
        return out
