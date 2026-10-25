"""Запросы к карте резкости: какова резкость данной области."""

import math

import numpy as np
import numpy.typing as npt

from photoranker.analysis.sharpness.edges import MIN_EDGE_SIGMA
from photoranker.domain.geometry import Region, coverage
from photoranker.domain.sharpness import (
    ANGLE_BINS,
    DirectionalBlur,
    RegionSharpness,
    SharpnessMap,
)

type F64 = npt.NDArray[np.float64]

LOG_RATIO_QUANTILE = 0.9
"""Спектральный показатель берётся по самой резкой части области: объект в фокусе
не обязан быть резким целиком (рука уходит из зоны резкости, а глаз — нет)."""

EDGE_SIGMA_QUANTILE = 0.25
"""Ширина краёв — по самым узким (резким) краям области, по той же причине."""

DIRECTIONAL_TILE_STAT = 0.5
"""По каждой ориентации берётся взвешенная медиана плиточных 25-х перцентилей σ."""

MIN_EDGES_FOR_DIRECTION = 16
"""Меньше краевых точек какой-то ориентации в области — направление смаза не оценивается."""


def weighted_quantile(values: npt.ArrayLike, weights: npt.ArrayLike, q: float) -> float | None:
    """Взвешенный квантиль с линейной интерполяцией между серединами весовых интервалов.
    None — если нет ни одного конечного значения с положительным весом."""
    v = np.asarray(values, dtype=np.float64).ravel()
    wt = np.asarray(weights, dtype=np.float64).ravel()
    mask = np.isfinite(v) & (wt > 0)
    if not mask.any():
        return None
    v, wt = v[mask], wt[mask]
    order = np.argsort(v, kind="stable")
    v, wt = v[order], wt[order]
    cum = np.cumsum(wt)
    positions = (cum - 0.5 * wt) / cum[-1]
    return float(np.interp(q, positions, v))


def directional_blur(m: SharpnessMap, weights: F64) -> DirectionalBlur | None:
    """σ²(θ) = β₀ + β₁·cos 2θ + β₂·sin 2θ по четырём корзинам ориентации (0°, 45°, 90°, 135°):
    β₀ — среднее σ², β₁ = (y₀ − y₉₀)/2, β₂ = (y₄₅ − y₁₃₅)/2. Это точное решение наименьших
    квадратов для четырёх равноотстоящих ориентаций."""
    counts = m.edge_count_by_angle.astype(np.float64)
    sigmas = m.edge_sigma_by_angle.astype(np.float64)
    y, c = [], []
    for k in range(ANGLE_BINS):
        w = weights * counts[..., k]
        n = float(np.where(np.isfinite(sigmas[..., k]), w, 0.0).sum())
        if n < MIN_EDGES_FOR_DIRECTION:
            return None
        value = weighted_quantile(sigmas[..., k], w, DIRECTIONAL_TILE_STAT)
        if value is None:
            return None
        y.append(value * value)
        c.append(n)
    beta0 = sum(y) / ANGLE_BINS
    beta1 = (y[0] - y[2]) / 2.0
    beta2 = (y[1] - y[3]) / 2.0
    amplitude = math.hypot(beta1, beta2)
    angle = (0.5 * math.atan2(beta2, beta1)) % math.pi
    # число краёв — той же моделью: c(θ) = γ₀ + γ₁·cos 2θ + γ₂·sin 2θ; вдоль смаза и поперёк
    swing = (c[0] - c[2]) / 2.0 * math.cos(2 * angle) + (c[1] - c[3]) / 2.0 * math.sin(2 * angle)
    mean = sum(c) / ANGLE_BINS
    # По четырём корзинам модель может дать β₀ − |β| < 0 (минимум ниже порога прибора);
    # меньше MIN_EDGE_SIGMA σ всё равно не измерить.
    floor = MIN_EDGE_SIGMA * MIN_EDGE_SIGMA
    return DirectionalBlur(
        angle=angle,
        sigma_along=math.sqrt(max(beta0 + amplitude, floor)),
        sigma_across=math.sqrt(max(beta0 - amplitude, floor)),
        edge_balance=max(mean + swing, 0.0) / max(mean - swing, 1.0),
    )


def region_sharpness(m: SharpnessMap, region: Region) -> RegionSharpness:
    """Резкость области: плитки взвешиваются долей покрытия областью, умноженной на уверенность
    плитки (спектральный показатель) или на число краевых точек (σ краёв и их ориентации)."""
    cov = coverage(region, m.tile_boxes()).reshape(m.grid)
    w_spec = cov * m.confidence.astype(np.float64)
    w_edge = cov * m.edge_count.astype(np.float64)
    return RegionSharpness(
        support=float(w_spec.sum()),
        edge_support=float(w_edge.sum()),
        log_ratio=weighted_quantile(m.log_ratio, w_spec, LOG_RATIO_QUANTILE),
        edge_sigma=weighted_quantile(m.edge_sigma, w_edge, EDGE_SIGMA_QUANTILE),
        directional=directional_blur(m, cov),
    )


def frame_sharpness(m: SharpnessMap) -> RegionSharpness:
    """Резкость всего, что покрывает карта: кадра — у карты кадра, рамки — у пробы."""
    return region_sharpness(m, m.window)
