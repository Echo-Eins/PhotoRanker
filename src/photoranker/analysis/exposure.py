"""Тона кадра, фона и объектов по рабочей копии кадра (той же, что у детектора).

Полное разрешение не нужно: доли выбитых и провалённых пикселей на копии те же, а блик
мельче пикселя копии дефектом не бывает. Выводы — в analysis/findings.py.
"""

import math

import numpy as np
import numpy.typing as npt

from photoranker.domain.exposure import ExposureReport, SubjectTones, Tones
from photoranker.domain.geometry import Box, BoxMask, Rescale, Size
from photoranker.domain.subjects import Subjects
from photoranker.imaging.decode import RGB8, luminance

CLIP = 245 / 255  # светлее — белое без деталей
CRUSH = 10 / 255  # темнее — чёрное без деталей
# Кожа лица — середина рамки лица (доли ширины и высоты): щёки, нос, лоб без волос и фона
# по бокам и без шеи снизу.
SKIN = (0.2, 0.2, 0.8, 0.9)
MIN_PIXELS = 64  # у меньшей области тона не считаются


def tones(values: npt.NDArray[np.float32]) -> Tones | None:
    """Тона области; None — в ней меньше MIN_PIXELS пикселей."""
    return None if values.size < MIN_PIXELS else measure(values)


def measure(values: npt.NDArray[np.float32]) -> Tones:
    p05, p50, p95 = (float(v) for v in np.percentile(values, (5, 50, 95)))
    return Tones(
        pixels=int(values.size),
        p05=p05,
        p50=p50,
        p95=p95,
        clipped=float(np.count_nonzero(values >= CLIP)) / values.size,
        crushed=float(np.count_nonzero(values <= CRUSH)) / values.size,
    )


def skin_box(face: Box) -> Box:
    x0, y0, x1, y1 = SKIN
    return Box(
        face.x0 + x0 * face.width,
        face.y0 + y0 * face.height,
        face.x0 + x1 * face.width,
        face.y0 + y1 * face.height,
    )


def region_pixels(region: Box | BoxMask, size: Size) -> npt.NDArray[np.bool_]:
    """Пиксели изображения size, центры которых лежат в области."""
    out = np.zeros((size.height, size.width), np.bool_)
    b = region.bounds().clip(size)
    if b.is_empty:
        return out
    x0, y0 = math.floor(b.x0), math.floor(b.y0)
    x1, y1 = math.ceil(b.x1), math.ceil(b.y1)
    xs = np.arange(x0, x1, dtype=np.float64) + 0.5
    ys = np.arange(y0, y1, dtype=np.float64) + 0.5
    if isinstance(region, Box):
        inside = ((ys >= region.y0) & (ys < region.y1))[:, None] & (
            (xs >= region.x0) & (xs < region.x1)
        )[None, :]
    else:
        gx, gy = np.meshgrid(xs, ys)
        inside = region.contains_xy(gx, gy)
    out[y0:y1, x0:x1] = inside
    return out


def exposure_report(rgb: RGB8, to_frame: Rescale, subjects: Subjects) -> ExposureReport:
    """rgb — рабочая копия, to_frame — её перевод в координаты кадра."""
    luma = luminance(rgb)
    size = Size(rgb.shape[1], rgb.shape[0])
    to_copy = to_frame.inverse()
    occupied = np.zeros(luma.shape, np.bool_)
    items = []
    for s in subjects.items:
        body_region = (
            to_copy.box(s.box) if s.mask is None else BoxMask(to_copy.box(s.mask.box), s.mask.grid)
        )
        body = region_pixels(body_region, size)
        occupied |= body
        face = None
        if s.face is not None:
            skin = region_pixels(to_copy.box(skin_box(s.face.box)), size)
            occupied |= region_pixels(to_copy.box(s.face.box), size)
            face = tones(luma[skin])
        items.append(SubjectTones(s.index, face, tones(luma[body])))
    return ExposureReport(
        frame=measure(luma.reshape(-1)),
        background=tones(luma[~occupied]),
        subjects=tuple(items),
        scale=to_copy.sx,
    )
