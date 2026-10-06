"""Размытие ступенчатых краёв: σ по градиенту и перепаду яркости.

Модель края — ступенька высоты A, размытая гауссианой σ (оптика, расфокус и сенсор
вместе): I(p) = b + A·Φ(⟨n, p − p₀⟩ / σ), n — единичная нормаль. Градиент считается
центральными разностями gₓ = (I(x+1, y) − I(x−1, y)) / 2 и аналогично g_y. Если центр
края попадает на отсчёт, то при наклоне нормали θ
    |gₓ| = (A/2)·erf(|cos θ| / (σ√2)),    |g_y| = (A/2)·erf(|sin θ| / (σ√2)),
откуда
    a = √2·erfinv(2|gₓ|/A) = |cos θ| / σ,    b = √2·erfinv(2|g_y|/A) = |sin θ| / σ,
    σ = 1 / √(a² + b²) — точно при любом наклоне края.
Если центр края лежит между отсчётами, градиент в ближайшем отсчёте меньше пикового;
это компенсирует параболическое уточнение пика модуля градиента вдоль нормали.

A измеряется по профилю вдоль нормали на слегка сглаженной яркости: максимум на светлой
стороне (по направлению градиента) минус минимум на тёмной, не дальше radius пикселей.
Плато ступеньки сглаживание не меняет, а шум в экстремумах уменьшает. Односторонние
экстремумы не дают соседней яркой детали на тёмной стороне завысить A.

Ограничение модели: тонкая линия (ресница, волос) при сильном размытии даёт заниженную σ
(около 0,66 от истинной), потому что гаснет и её пик. Внутри серии это одинаково для всех
кадров; абсолютные пороги калибруются по разметке.
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

type F32 = npt.NDArray[np.float32]
type F64 = npt.NDArray[np.float64]
type I64 = npt.NDArray[np.int64]

_Z_MAX = 4.0
_Z = np.linspace(0.0, _Z_MAX, 8001)
_ERF = np.array([math.erf(z) for z in _Z])
_SQRT2 = math.sqrt(2.0)
MIN_EDGE_SIGMA = 0.3
"""Меньше этого σ по центральным разностям не различить: такие края считаются идеально резкими."""


def erfinv(u: F64) -> F64:
    """Обратная функция ошибок на [0, erf(4)] по таблице; значения выше обрезаются."""
    return np.interp(np.clip(u, 0.0, _ERF[-1]), _ERF, _Z)


def edge_response(sigma: float) -> float:
    """|g|/A для края, параллельного оси, с центром на отсчёте: (1/2)·erf(1/(σ√2))."""
    return 0.5 * math.erf(1.0 / (sigma * _SQRT2))


@dataclass(frozen=True, slots=True)
class EdgeMeasurements:
    x: I64  # столбец краевой точки
    y: I64  # строка краевой точки (в координатах переданного массива)
    sigma: F64  # σ размытия, пиксели
    contrast: F64  # перепад A
    valid: npt.NDArray[np.bool_]  # перепад достаточен для измерения


def bilinear(img: F32, x: F64, y: F64) -> F64:
    """Билинейная выборка с прижатием к границам."""
    h, w = img.shape
    x = np.clip(x, 0.0, w - 1.0001)
    y = np.clip(y, 0.0, h - 1.0001)
    x0 = x.astype(np.int64)
    y0 = y.astype(np.int64)
    fx = x - x0
    fy = y - y0
    flat = img.ravel()
    i = y0 * w + x0
    top = flat[i] * (1 - fx) + flat[i + 1] * fx
    bottom = flat[i + w] * (1 - fx) + flat[i + w + 1] * fx
    return np.asarray(top * (1 - fy) + bottom * fy, dtype=np.float64)


def measure_edges(
    smooth: F32,
    gx: F32,
    gy: F32,
    mag: F32,
    xs: I64,
    ys: I64,
    *,
    radius: int,
    min_contrast: float,
) -> EdgeMeasurements:
    """σ и перепад в точках (xs, ys). smooth — яркость, сглаженная гауссианой σ≈1 (для перепада);
    gx, gy — центральные разности несглаженной яркости; mag = √(gx² + gy²)."""
    g0 = mag[ys, xs].astype(np.float64)
    gxs = gx[ys, xs].astype(np.float64)
    gys = gy[ys, xs].astype(np.float64)
    nx = gxs / g0
    ny = gys / g0
    xf = xs.astype(np.float64)
    yf = ys.astype(np.float64)

    # Параболическое уточнение пика |g| вдоль нормали по трём отсчётам: −1, 0, +1.
    g_minus = bilinear(mag, xf - nx, yf - ny)
    g_plus = bilinear(mag, xf + nx, yf + ny)
    curvature = g_minus - 2.0 * g0 + g_plus
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(curvature < 0, 0.5 * (g_minus - g_plus) / curvature, 0.0)
    delta = np.clip(delta, -0.5, 0.5)
    peak = g0 - 0.25 * (g_minus - g_plus) * delta
    gain = np.maximum(peak / g0, 1.0)

    # Перепад: односторонние экстремумы профиля вдоль нормали.
    offsets = np.unique(np.concatenate([np.arange(1, 7), np.arange(8, radius + 1, 2), [radius]]))
    px = xf[:, None] + nx[:, None] * offsets[None, :]
    py = yf[:, None] + ny[:, None] * offsets[None, :]
    bright = _nearest(smooth, px, py).max(axis=1)
    px = xf[:, None] - nx[:, None] * offsets[None, :]
    py = yf[:, None] - ny[:, None] * offsets[None, :]
    dark = _nearest(smooth, px, py).min(axis=1)
    contrast = bright - dark
    valid = contrast >= min_contrast

    safe = np.where(valid, contrast, 1.0)
    a = _SQRT2 * erfinv(2.0 * np.abs(gxs) * gain / safe)
    b = _SQRT2 * erfinv(2.0 * np.abs(gys) * gain / safe)
    with np.errstate(divide="ignore"):
        sigma = 1.0 / np.sqrt(a * a + b * b)
    sigma = np.clip(sigma, MIN_EDGE_SIGMA, radius / 3.0)
    return EdgeMeasurements(xs, ys, sigma, contrast, valid)


def _nearest(img: F32, x: F64, y: F64) -> F64:
    h, w = img.shape
    xi = np.clip(np.rint(x).astype(np.int64), 0, w - 1)
    yi = np.clip(np.rint(y).astype(np.int64), 0, h - 1)
    return np.asarray(img.ravel()[yi * w + xi], dtype=np.float64)
