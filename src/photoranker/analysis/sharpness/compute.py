"""Построение карты резкости.

Кадр обрабатывается горизонтальными полосами по strip_tiles плиток с запасом строк
(halo) сверху и снизу: память ограничена полосой, а фильтры у её границ видят настоящих
соседей. По полосам:

1. Полосы частот: B₁ = L − G(σ₁), B₂ = G(σ₁) − G(σ₂); энергии e₁, e₂ — средние квадраты
   по плитке. Белый шум σₙ добавляет к энергии полосы σₙ²·‖h‖², где h — импульсный отклик
   её фильтра (считается точно, теми же вызовами OpenCV). После вычитания:
       log_ratio = log₂((e₁ − n₁ + ε₁) / (e₂ − n₂ + ε₂)),  εᵦ = 1 % от nᵦ;
       confidence = clip(log₁₀((e₂ − n₂)/n₂) / 2, 0, 1): 0 при сигнале на уровне шума,
       1 при превышении в 100 раз; где e₂ − n₂ < n₂, log_ratio = NaN.
2. Центральные разности — в целочисленные производные для детектора Кэнни.

Затем края — детектор Кэнни по всему кадру сразу (порог — по шуму и по наименьшему
перепаду, который ещё можно измерить): гистерезис не обрывается на границах полос.
Выборка до edge_samples_per_tile точек на плитку, σ каждой точки — по модели из edges.py.
По плитке: медиана σ и 25-й перцентиль σ в каждой из четырёх корзин ориентации нормали.

Выборка точек, квантили и гистерезис — общие с ядром видеокарты (photoranker_models.
sharpness): там та же карта считается графом ONNX, а разреженная часть — этими же
функциями. Две реализации расходятся только на округлении float32 (tests/test_sharpness_gpu.py).
"""

import functools
import math
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from photoranker.analysis.sharpness import noise
from photoranker.analysis.sharpness.edges import MIN_EDGE_SIGMA, edge_response, measure_edges
from photoranker.analysis.sharpness.noise import QUANTIZATION_NOISE, estimate_noise_sigma
from photoranker.analysis.sharpness.params import SharpnessParams
from photoranker.domain.geometry import Box, Size
from photoranker.domain.sharpness import ANGLE_BINS, MIN_EDGES_PER_ANGLE, SharpnessMap
from photoranker_models.sharpness import (
    KernelParams,
    TileStats,
    angle_bins,
    group_quantile,
    sample_edges,
    subsample_per_tile,
    tile_stats,
)

type F32 = npt.NDArray[np.float32]
type F64 = npt.NDArray[np.float64]

_DERIVATIVE_SCALE = 16384.0  # |центральная разность| ≤ 0,5 → ≤ 8192 в int16 для Кэнни
ANGLE_QUANTILE = 0.25  # по ориентациям — самые резкие края, как и для всей области
# Полосы с массивами измерения держатся в памяти до конца, если карта не больше стольких
# пикселей (8 Мп — 150 МБ); у карты крупнее они считаются заново на втором проходе.
KEEP_STRIPS_PIXELS = 12_000_000

__all__ = [
    "ANGLE_QUANTILE",
    "angle_bins",
    "band_maps",
    "band_noise_gains",
    "central_differences",
    "compute_sharpness_map",
    "group_quantile",
    "kernel_params",
    "map_from_kernel",
    "subsample_per_tile",
    "tile_means",
]


@functools.cache
def band_noise_gains(fine_sigma: float, mid_sigma: float) -> tuple[float, float]:
    """‖h₁‖², ‖h₂‖² — во сколько раз энергия белого шума передаётся в тонкую и среднюю полосы."""
    size = 2 * math.ceil(8 * mid_sigma) + 1
    impulse = np.zeros((size, size), dtype=np.float32)
    impulse[size // 2, size // 2] = 1.0
    g1 = cv2.GaussianBlur(impulse, (0, 0), fine_sigma)
    g2 = cv2.GaussianBlur(impulse, (0, 0), mid_sigma)
    h1 = impulse - g1
    h2 = g1 - g2
    return float(np.sum(h1.astype(np.float64) ** 2)), float(np.sum(h2.astype(np.float64) ** 2))


def central_differences(img: F32) -> tuple[F32, F32]:
    """gₓ = (I(x+1) − I(x−1))/2, g_y аналогично; на крайних строках и столбцах — 0.

    Это cv2.Sobel с ядром 1×3 [−1, 0, 1] без сглаживания и масштабом ½; при отражении
    BORDER_REFLECT_101 разность на крайнем пикселе ровно 0."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1, scale=0.5, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1, scale=0.5, borderType=cv2.BORDER_REFLECT_101)
    return np.asarray(gx, dtype=np.float32), np.asarray(gy, dtype=np.float32)


def tile_means(arr: F32, tile: int) -> F64:
    """Средние по плиткам tile×tile; неполные плитки у правого и нижнего края учитываются
    по фактической площади.

    Целые плитки усредняет cv2.resize(INTER_AREA): при целом коэффициенте это точное
    блочное среднее, и оно в разы быстрее numpy.add.reduceat. Неполные — отдельно."""
    h, w = arr.shape
    full_r, full_c = h // tile, w // tile
    out = np.empty((-(-h // tile), -(-w // tile)), dtype=np.float64)
    if full_r and full_c:
        block = arr[: full_r * tile, : full_c * tile]
        out[:full_r, :full_c] = cv2.resize(block, (full_c, full_r), interpolation=cv2.INTER_AREA)
    row_starts = np.arange(0, h, tile)
    col_starts = np.arange(0, w, tile)
    if full_c * tile < w:  # правый неполный столбец плиток (вместе с углом)
        part = arr[:, full_c * tile :].sum(axis=1, dtype=np.float64)
        heights = np.minimum(row_starts + tile, h) - row_starts
        out[:, -1] = np.add.reduceat(part, row_starts) / (heights * (w - full_c * tile))
    if full_r * tile < h:  # нижний неполный ряд плиток (вместе с углом)
        part = arr[full_r * tile :].sum(axis=0, dtype=np.float64)
        widths = np.minimum(col_starts + tile, w) - col_starts
        out[-1, :] = np.add.reduceat(part, col_starts) / (widths * (h - full_r * tile))
    return out


def band_maps(e1: F64, e2: F64, noise_sigma: float, params: SharpnessParams) -> tuple[F64, F64]:
    """log_ratio и confidence по энергиям полос и шуму (формулы — в начале модуля)."""
    sigma_eff = max(noise_sigma, QUANTIZATION_NOISE)
    gain1, gain2 = band_noise_gains(params.fine_sigma, params.mid_sigma)
    n1, n2 = sigma_eff**2 * gain1, sigma_eff**2 * gain2
    e1s = e1 - n1
    e2s = e2 - n2
    has_signal = e2s >= n2
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log2((np.maximum(e1s, 0.0) + 0.01 * n1) / (np.maximum(e2s, 0.0) + 0.01 * n2))
        confidence = np.clip(np.log10(np.maximum(e2s, 1e-30) / n2) / 2.0, 0.0, 1.0)
    return np.where(has_signal, log_ratio, np.nan), np.where(has_signal, confidence, 0.0)


def _edge_thresholds(noise_sigma: float, params: SharpnessParams) -> tuple[float, float, float]:
    """Наименьший измеримый перепад и пороги Кэнни (в единицах производных int16)."""
    sigma_eff = max(noise_sigma, QUANTIZATION_NOISE)
    min_contrast = max(params.edge_min_snr * sigma_eff, params.edge_min_contrast)
    # Порог Кэнни: градиент выше шума и не ниже градиента самого размытого измеримого края.
    noise_grad = sigma_eff / math.sqrt(2.0)
    g_min = min_contrast * edge_response(params.max_edge_sigma)
    canny_high = max(4.0 * noise_grad, g_min) * _DERIVATIVE_SCALE
    return min_contrast, 0.5 * canny_high, canny_high


def compute_sharpness_map(
    lum: F32,
    params: SharpnessParams = SharpnessParams(),
    *,
    noise_sigma: float | None = None,
    frame: Size | None = None,
    window: Box | None = None,
) -> SharpnessMap:
    """Карта резкости по яркости lum (float32, 0..1).

    lum — изображение, покрывающее window канонического кадра frame (в своём разрешении).
    По умолчанию lum и есть канонический кадр целиком. Как получить lum для карты кадра
    в уменьшенном разрешении и для пробы в полном — см. maps.py.

    noise_sigma передают, когда карту считают по кропу: шум маленького кропа оценивается
    ненадёжно (текстура похожа на шум)."""
    if lum.dtype != np.float32 or lum.ndim != 2:
        raise ValueError("ожидается двумерный массив яркости float32")
    h, w = lum.shape
    frame = Size(w, h) if frame is None else frame
    window = frame.frame() if window is None else window
    t = params.tile
    rows, cols = -(-h // t), -(-w // t)
    sigma_n = estimate_noise_sigma(lum) if noise_sigma is None else noise_sigma
    min_contrast, canny_low, canny_high = _edge_thresholds(sigma_n, params)

    e1 = np.zeros((rows, cols))
    e2 = np.zeros((rows, cols))
    dx = np.empty((h, w), dtype=np.int16)
    dy = np.empty((h, w), dtype=np.int16)
    halo = params.halo
    strip_rows = params.strip_tiles * t
    keep_strips = h * w <= KEEP_STRIPS_PIXELS
    kept: dict[int, tuple[F32, F32, F32, F32]] = {}

    def strip_bounds(y0: int) -> tuple[int, int, int]:
        y1 = min(h, y0 + strip_rows)
        return y1, max(0, y0 - halo), min(h, y1 + halo)

    def measure_arrays(strip: F32) -> tuple[F32, F32, F32, F32]:
        """Сглаженная яркость, разности и модуль градиента полосы — для измерения краёв."""
        g1 = np.asarray(cv2.GaussianBlur(strip, (0, 0), params.fine_sigma), dtype=np.float32)
        gx, gy = central_differences(strip)
        return g1, gx, gy, np.asarray(cv2.magnitude(gx, gy), dtype=np.float32)

    for r0 in range(0, rows, params.strip_tiles):
        y0 = r0 * t
        y1, a, b = strip_bounds(y0)
        strip = lum[a:b]
        c0, c1 = y0 - a, y1 - a
        r1 = r0 + -(-(y1 - y0) // t)

        g1 = np.asarray(cv2.GaussianBlur(strip, (0, 0), params.fine_sigma), dtype=np.float32)
        g2 = np.asarray(cv2.GaussianBlur(strip, (0, 0), params.mid_sigma), dtype=np.float32)
        band = np.subtract(strip[c0:c1], g1[c0:c1])
        np.multiply(band, band, out=band)
        e1[r0:r1] = tile_means(band, t)
        np.subtract(g1[c0:c1], g2[c0:c1], out=band)
        np.multiply(band, band, out=band)
        e2[r0:r1] = tile_means(band, t)
        del g2, band

        gx, gy = central_differences(strip)
        # |разность| ≤ 0,5, поэтому после умножения на 2¹⁴ значения заведомо помещаются в int16.
        dx[y0:y1] = (gx[c0:c1] * _DERIVATIVE_SCALE).astype(np.int16)
        dy[y0:y1] = (gy[c0:c1] * _DERIVATIVE_SCALE).astype(np.int16)
        if keep_strips:
            kept[y0] = (g1, gx, gy, np.asarray(cv2.magnitude(gx, gy), dtype=np.float32))
        del g1, gx, gy

    edges = cv2.Canny(dx, dy, canny_low, canny_high, L2gradient=True)
    del dx, dy
    flat = np.flatnonzero(edges)
    del edges
    keep, tiles = sample_edges(flat, h, w, t, strip_rows, halo, params.edge_samples_per_tile)
    ys, xs = np.divmod(flat[keep].astype(np.int64), w)
    tiles = tiles[keep]
    sigma = np.empty(xs.size)
    valid = np.zeros(xs.size, dtype=bool)
    bins = np.zeros(xs.size, dtype=np.int64)
    strip_of = ys // strip_rows
    for s in np.unique(strip_of):
        y0 = int(s) * strip_rows
        _, a, b = strip_bounds(y0)
        g1, gx, gy, mag = kept.pop(y0) if keep_strips else measure_arrays(lum[a:b])
        sel = np.flatnonzero(strip_of == s)
        px, py = xs[sel], ys[sel] - a
        m = measure_edges(
            g1, gx, gy, mag, px, py, radius=params.edge_profile_radius, min_contrast=min_contrast
        )
        sigma[sel], valid[sel] = m.sigma, m.valid
        bins[sel] = angle_bins(
            gx[py, px].astype(np.float64), gy[py, px].astype(np.float64), ANGLE_BINS
        )
    stats = tile_stats(
        tiles[valid], sigma[valid], bins[valid], (rows, cols), n_bins=ANGLE_BINS,
        min_edges=params.min_edges, angle_quantile=ANGLE_QUANTILE,
        min_per_angle=MIN_EDGES_PER_ANGLE,
    )  # fmt: skip
    log_ratio, confidence = band_maps(e1, e2, sigma_n, params)
    return _assemble(frame, window, Size(w, h), t, sigma_n, log_ratio, confidence, stats)


def _assemble(
    frame: Size,
    window: Box,
    size: Size,
    tile: int,
    noise_sigma: float,
    log_ratio: F64,
    confidence: F64,
    stats: TileStats,
) -> SharpnessMap:
    return SharpnessMap(
        frame=frame,
        window=window,
        size=size,
        tile=tile,
        noise_sigma=float(noise_sigma),
        log_ratio=log_ratio.astype(np.float16),
        edge_sigma=stats.edge_sigma.astype(np.float16),
        confidence=confidence.astype(np.float16),
        edge_sigma_by_angle=stats.sigma_by_angle.astype(np.float16),
        edge_count_by_angle=np.minimum(stats.count_by_angle, 255).astype(np.uint8),
    )


def kernel_params(params: SharpnessParams) -> KernelParams:
    """Числа алгоритма для ядра видеокарты — из тех же параметров и констант, что у процессора."""
    return KernelParams(
        tile=params.tile,
        fine_sigma=params.fine_sigma,
        mid_sigma=params.mid_sigma,
        radius=params.edge_profile_radius,
        edge_min_snr=params.edge_min_snr,
        edge_min_contrast=params.edge_min_contrast,
        samples_per_tile=params.edge_samples_per_tile,
        min_edges=params.min_edges,
        strip_rows=params.strip_tiles * params.tile,
        halo=params.halo,
        quantization_noise=QUANTIZATION_NOISE,
        derivative_scale=_DERIVATIVE_SCALE,
        min_edge_sigma=MIN_EDGE_SIGMA,
        edge_response=edge_response(params.max_edge_sigma),
        angle_bins=ANGLE_BINS,
        angle_quantile=ANGLE_QUANTILE,
        min_per_angle=MIN_EDGES_PER_ANGLE,
        noise_strip_rows=noise.STRIP_ROWS,
        noise_edge_fraction=noise.EDGE_FRACTION,
        noise_max_pixels=noise.MAX_PIXELS,
    )


def map_from_kernel(
    result: Mapping[str, Any], params: SharpnessParams, frame: Size, size: Size
) -> SharpnessMap:
    """Карта кадра из ответа ядра видеокарты (photoranker_models.sharpness.finish)."""
    log_ratio, confidence = band_maps(result["e1"], result["e2"], result["noise"], params)
    stats = TileStats(result["edge_sigma"], result["sigma_by_angle"], result["count_by_angle"])
    return _assemble(
        frame, frame.frame(), size, params.tile, result["noise"], log_ratio, confidence, stats
    )
