"""Слияние находок модели с нескольких масштабов входа и отсев дублей.

Почему несколько масштабов (замеры 2026-10-06/07, YOLO26 seg и pose, обучены на 640 px):
- сверху: чем крупнее объект на входе модели, тем хуже рамка — человек высотой 300 px на
  входе даёт IoU 0,93, 600 px — 0,88, 900 px — 0,68; во весь вход 1280 px он распадается
  на обрезки, а поза ставит лицо на грудь (на 640 px всё верно);
- снизу: от ~50 px на входе обе модели находят людей уверенно (0,7–0,9); 11–32 px — как
  повезёт с фоном: на одной сцене находятся, на другой уверенность 0,06–0,23 при пороге
  0,25. На входе 1280 px 50 px — около 4 % длинной стороны кадра; люди мельче для
  отбора кадров — фон. Со всего кадра на входе 2560 px они находятся (0,38–0,49), но
  это вчетверо дороже; увеличение рабочей копии 1280 ничего не даёт.
Один масштаб не покрывает оба края: крупные объекты берутся с грубого масштаба (640),
мелкие — с тонкого (1280). max_px = 512 — граница, за которой точность уже заметно падает.

Правило слияния (масштабы по возрастанию):
- грубый масштаб: берутся все находки, кроме дублей;
- тонкие масштабы: находка берётся, только если на входе этого масштаба она не больше
  max_px и не дублирует уже взятую; если дублирует мелкую (< small_px на своём входе)
  находку более грубого масштаба — заменяет её: рамка мелкого объекта точнее там, где
  объект крупнее.

Дубль — тот же класс и:
- у обоих есть маски: пересечение масок ≥ dup_overlap от меньшей из них (обрезок фигуры
  целиком внутри неё; ребёнок перед взрослым — нет: маски экземпляров почти не пересекаются);
- у обоих есть ключевые точки: близкие уверенные точки (OKS-подобная мера ≥ 0,5) или
  IoU рамок ≥ 0,7;
- иначе — IoU рамок ≥ 0,7 или рамка ≥ 0,85 внутри другой.
NMS ultralytics (по умолчанию YOLO26 считается головой «один ко многим» с NMS, IoU 0,7) дубли
пропускает: на 640 px — три рамки одной ложки, одна из них — обрезок. Обрезок, чья маска
почти не пересекается с основной (блик, тень), дублем не считается: по рамкам без масок
легко склеить ребёнка со взрослым.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from photoranker.domain.geometry import Box, BoxMask, Size
from photoranker.domain.subjects import Keypoints

SMALL_PX = 32
MAX_PX = 512
DUP_OVERLAP = 0.6
_SAMPLES = 32  # точек на сторону при оценке пересечения масок


@dataclass(frozen=True, slots=True)
class Candidate[T]:
    """Находка одного масштаба, уже в каноническом кадре."""

    label: str
    box: Box
    score: float
    scale: int  # сторона входа модели
    model_size: float  # длинная сторона рамки в пикселях входа модели
    mask: BoxMask | None
    keypoints: Keypoints | None
    value: T


def model_size(box: Box, frame: Size, input_side: int) -> float:
    """Длинная сторона рамки в пикселях входа модели, вписанного длинной стороной в
    input_side. Ultralytics вписывает изображение ровно в imgsz (увеличивая и уменьшая)."""
    return max(box.width, box.height) * input_side / frame.long_side


def box_containment(a: Box, b: Box) -> float:
    """Пересечение рамок / площадь меньшей."""
    inter = a.intersection(b)
    smaller = min(a.area, b.area)
    return 0.0 if inter is None or smaller == 0 else inter.area / smaller


def mask_containment(a: BoxMask, b: BoxMask) -> float:
    """Пересечение масок / площадь меньшей маски — по сетке точек в пересечении рамок."""
    inter = a.box.intersection(b.box)
    smaller = min(a.area, b.area)
    if inter is None or smaller == 0:
        return 0.0
    t = (np.arange(_SAMPLES) + 0.5) / _SAMPLES
    xs, ys = np.meshgrid(inter.x0 + t * inter.width, inter.y0 + t * inter.height)
    both = a.contains_xy(xs, ys) & b.contains_xy(xs, ys)
    return float(both.mean()) * inter.area / smaller


def keypoint_similarity(a: Keypoints, b: Keypoints, box: Box, min_conf: float = 0.3) -> float:
    """OKS-подобная мера: среднее exp(−d²/(2·(0,1·s)²)) по точкам, уверенным в обоих наборах,
    где s — корень из площади рамки. 0 — нет общих уверенных точек."""
    if a.schema != b.schema:
        return 0.0
    ok = (a.confidence >= min_conf) & (b.confidence >= min_conf)
    if not ok.any():
        return 0.0
    d2 = np.sum((a.xy[ok].astype(np.float64) - b.xy[ok]) ** 2, axis=1)
    scale = 0.1 * math.sqrt(max(box.area, 1.0))
    return float(np.mean(np.exp(-d2 / (2 * scale * scale))))


def is_duplicate(
    a: Candidate[object], b: Candidate[object], dup_overlap: float = DUP_OVERLAP
) -> bool:
    if a.label != b.label:
        return False
    if a.mask is not None and b.mask is not None:
        return mask_containment(a.mask, b.mask) >= dup_overlap
    if a.keypoints is not None and b.keypoints is not None:
        bigger = a.box if a.box.area >= b.box.area else b.box
        return (
            keypoint_similarity(a.keypoints, b.keypoints, bigger) >= 0.5 or a.box.iou(b.box) >= 0.7
        )
    return a.box.iou(b.box) >= 0.7 or box_containment(a.box, b.box) >= 0.85


def merge_multiscale[T](
    candidates: Sequence[Candidate[T]],
    *,
    small_px: float = SMALL_PX,
    max_px: float = MAX_PX,
    dup_overlap: float = DUP_OVERLAP,
) -> list[Candidate[T]]:
    """Находки всех масштабов → без дублей, по убыванию уверенности (правило — в начале модуля)."""
    scales = sorted({c.scale for c in candidates})
    kept: list[Candidate[T]] = []
    for scale in scales:
        coarse = scale == scales[0]
        for c in sorted((c for c in candidates if c.scale == scale), key=lambda c: -c.score):
            if not coarse and c.model_size > max_px:
                continue
            dup = next((i for i, k in enumerate(kept) if is_duplicate(c, k, dup_overlap)), None)
            if dup is None:
                kept.append(c)
            elif kept[dup].scale < scale and kept[dup].model_size < small_px:
                kept[dup] = c
    return sorted(kept, key=lambda c: -c.score)
