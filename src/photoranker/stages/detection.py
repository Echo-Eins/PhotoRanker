"""Детекция объектов с масками: YOLO26m-seg (Ultralytics, классы COCO) через ONNX Runtime.

Модель считает на рабочей копии на двух масштабах входа — 640 и 1280 px — и находки
сливаются (analysis.multiscale): крупные объекты — с 640, где они в пределах обучения
модели, мелкие — с 1280. На одном масштабе 1280 человек во весь кадр распадался на
обрезки (замер 2026-10-06). Результат переводится в канонический кадр. Маска — сетка до
mask_grid клеток по длинной стороне рамки (BoxMask), её строит процесс моделей прямо из
прототипов масок (photoranker_models.yolo): клетка закрашена, если маска покрывает не
меньше половины её площади. До перехода на ONNX маска шла через контур ultralytics, и у
объекта из нескольких частей оставалась только склеенная по контуру фигура.

Классы COCO: person — человек; bird, cat, dog, horse, sheep, cow, elephant, bear, zebra,
giraffe — животное (птицы в первой версии — только до уровня головы и тела); остальное —
предмет.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from photoranker.analysis.multiscale import Candidate, merge_multiscale, model_size
from photoranker.domain.geometry import Box, BoxMask, Rescale, Size
from photoranker.domain.subjects import Detection, Detections, SubjectCategory
from photoranker.imaging.decode import resize_area
from photoranker.pipeline.models import LoadedModel, ModelSpec, ModelStage, RawPrediction
from photoranker.pipeline.roles import DETECTIONS, Role
from photoranker.pipeline.stage import PhotoContext

COCO_ANIMALS = frozenset(
    {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
)


def category_of(label: str) -> SubjectCategory:
    if label == "person":
        return SubjectCategory.PERSON
    if label in COCO_ANIMALS:
        return SubjectCategory.ANIMAL
    return SubjectCategory.OBJECT


def to_detections(
    raw: RawPrediction,
    names: Mapping[int, str],
    to_canonical: Rescale,
    frame: Size,
    *,
    model_id: str,
) -> Detections:
    """Сетка маски натянута на рамку во входе модели; перевод в канонический кадр —
    равномерное масштабирование, поэтому та же сетка ложится на рамку в кадре."""
    items = []
    for i in range(len(raw.boxes)):
        x0, y0, x1, y1 = (float(v) for v in raw.boxes[i])
        box = to_canonical.box(Box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))).clip(frame)
        if box.is_empty:
            continue
        label = names.get(int(raw.classes[i]), str(int(raw.classes[i])))
        grid = raw.masks[i] if i < len(raw.masks) else None
        mask = BoxMask(box, grid) if grid is not None and grid.any() else None
        score = float(np.clip(raw.scores[i], 0.0, 1.0))
        items.append(Detection(category_of(label), label, box, score, mask))
    items.sort(key=lambda d: d.score, reverse=True)
    return Detections(model_id, tuple(items))


def predict_scales(
    model: LoadedModel,
    ctxs: Sequence[PhotoContext],
    scales: Sequence[int],
    *,
    conf: float,
    iou: float,
    max_det: int,
    mask_grid: int = 64,
) -> list[dict[int, tuple[RawPrediction, Rescale]]]:
    """Выход модели на каждом масштабе для каждого кадра — с переводом в канонический кадр.

    Вход масштаба — рабочая копия наибольшего масштаба, уменьшенная по площади до размера,
    вписанного в масштаб от канонического кадра (как у всех рабочих копий): уменьшение
    линейной интерполяцией дало бы алиасинг. Кадры меньше масштаба здесь не увеличиваются —
    это делает подготовка входа в процессе моделей (как LetterBox ultralytics).
    """
    working = [ctx.working(max(scales)) for ctx in ctxs]
    out: list[dict[int, tuple[RawPrediction, Rescale]]] = [{} for _ in ctxs]
    for scale in scales:
        inputs = []
        for w in working:
            size = w.to_canonical.dst.fit_within(scale)  # как у рабочих копий: от кадра
            inputs.append((resize_area(w.rgb, size), Rescale(size, w.to_canonical.dst)))
        raws = model.predict(
            [rgb for rgb, _ in inputs],
            imgsz=scale,
            conf=conf,
            iou=iou,
            max_det=max_det,
            mask_grid=mask_grid,
        )
        for i, (raw, (_, to_canonical)) in enumerate(zip(raws, inputs, strict=True)):
            out[i][scale] = (raw, to_canonical)
    return out


@dataclass(frozen=True)
class YoloDetectionStage(ModelStage[Detections]):
    # ONNX Runtime вместо ultralytics: находки те же в пределах шума fp16 (docs/MODELS.md),
    # маска — сеткой из прототипов, а не через контур.
    implementation: ClassVar[str] = "detect.yolo26"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = DETECTIONS

    weights: str = "yolo26m-seg"  # yolo26m-seg-fp16.onnx на видеокарте, -fp32.onnx на процессоре
    scales: tuple[int, ...] = (640, 1280)
    conf: float = 0.25
    iou: float = 0.7  # NMS по классам — сырая голова YOLO26, как ultralytics 8.4 по умолчанию
    max_det: int = 100
    half: bool = True  # fp16 на видеокарте; на процессоре — fp32
    batch: int = 4
    mask_grid: int = 64

    def model_spec(self) -> ModelSpec:
        return ModelSpec("yolo", self.weights, "segment", self.half)

    def input_side(self) -> int:
        return max(self.scales)

    def predict(self, model: LoadedModel, ctxs: Sequence[PhotoContext]) -> list[Detections]:
        outputs = predict_scales(
            model,
            ctxs,
            self.scales,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            mask_grid=self.mask_grid,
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
                    raw, model.names, to_canonical, frame, model_id=model.model_id
                ).items
            ]
            merged = merge_multiscale(candidates)
            out.append(Detections(model.model_id, tuple(c.value for c in merged)))
        return out
