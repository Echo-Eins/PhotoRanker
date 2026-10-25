"""Оценка шума яркости."""

import math
from collections.abc import Callable

import cv2
import numpy as np
import numpy.typing as npt

from photoranker.imaging.decode import luminance

QUANTIZATION_NOISE = 1.0 / (255.0 * math.sqrt(12.0))
"""σ шума квантования 8-битного изображения в шкале 0..1: нижняя граница шума для любых
поправок, даже если оценка дала меньше (идеально чистая или синтетическая картинка)."""

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
# Полосы оценки и доля исключаемых краёв — их же берёт ядро видеокарты (compute.kernel_params).
STRIP_ROWS = 256
EDGE_FRACTION = 0.1
MAX_PIXELS = 6_000_000


def estimate_noise_sigma(
    lum: npt.NDArray[np.float32],
    *,
    strip_rows: int = STRIP_ROWS,
    edge_fraction: float = EDGE_FRACTION,
    max_pixels: int = MAX_PIXELS,
) -> float:
    """σ белого шума яркости по Иммеркеру (1996) с исключением краёв (Tai, Yang, 2008).

    Маска N гасит плоские и линейные участки; сумма квадратов её коэффициентов равна 36,
    поэтому для белого шума σ величина I∗N распределена как N(0, 36σ²) и
    E|I∗N| = 6σ·√(2/π), откуда σ = √(π/2)·E|I∗N| / 6.
    Края и текстура дают ложный «шум», поэтому в каждой полосе исключается доля
    edge_fraction точек с наибольшим градиентом. Насыщенные точки (≤ 1/255, ≥ 254/255)
    тоже исключаются: шум там срезан. Шумоподавление камеры и JPEG делают реальный шум
    не белым, и оценка его занижает: это величина для поправок и порогов, а не измерение
    шума как такового.

    В больших кадрах берётся каждая k-я полоса, чтобы обработать не больше max_pixels:
    для оценки одного числа шести миллионов точек с избытком.
    """
    h, w = lum.shape
    return _estimate(h, w, lambda a, b: lum[a:b], strip_rows, edge_fraction, max_pixels)


def estimate_noise_sigma_rgb(
    rgb: npt.NDArray[np.uint8],
    *,
    strip_rows: int = STRIP_ROWS,
    edge_fraction: float = EDGE_FRACTION,
    max_pixels: int = MAX_PIXELS,
) -> float:
    """То же по RGB: яркость считается только для полос, которые идут в оценку, — float-копия
    кадра (272 МБ для 68 Мп) не создаётся. Результат равен оценке по полной яркости бит в бит:
    яркость считается попиксельно."""
    h, w = rgb.shape[:2]
    return _estimate(h, w, lambda a, b: luminance(rgb[a:b]), strip_rows, edge_fraction, max_pixels)


def _estimate(
    h: int,
    w: int,
    rows: Callable[[int, int], npt.NDArray[np.float32]],
    strip_rows: int,
    edge_fraction: float,
    max_pixels: int,
) -> float:
    if h < 3 or w < 3:
        return 0.0
    total = 0.0
    count = 0
    every = max(1, math.ceil(h * w / max_pixels))
    for y0 in range(0, h, strip_rows * every):
        y1 = min(h, y0 + strip_rows)
        a, b = max(0, y0 - 1), min(h, y1 + 1)
        strip = rows(a, b)
        resp = np.abs(cv2.filter2D(strip, cv2.CV_32F, _IMMERKAER, borderType=cv2.BORDER_REFLECT))
        grad = np.abs(cv2.Sobel(strip, cv2.CV_32F, 1, 0, ksize=3))
        grad += np.abs(cv2.Sobel(strip, cv2.CV_32F, 0, 1, ksize=3))
        core = slice(y0 - a, y1 - a)
        resp, grad, vals = resp[core], grad[core], strip[core]
        threshold = np.quantile(grad[::4, ::4], 1.0 - edge_fraction)
        valid = (grad <= threshold) & (vals > 1 / 255) & (vals < 254 / 255)
        valid[:, 0] = valid[:, -1] = False  # отражение у края кадра даёт ложный отклик
        if y0 == 0:
            valid[0] = False
        if y1 == h:
            valid[-1] = False
        total += float(resp[valid].sum(dtype=np.float64))
        count += int(np.count_nonzero(valid))
    if count == 0:
        return 0.0
    return math.sqrt(math.pi / 2.0) * total / count / 6.0
