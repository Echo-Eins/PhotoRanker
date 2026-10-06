"""Построение карты резкости.

Кадр обрабатывается горизонтальными полосами по strip_tiles плиток с запасом строк
(halo) сверху и снизу: память ограничена полосой, а фильтры у её границ видят настоящих
соседей. Для каждой полосы:

1. Полосы частот: B₁ = L − G(σ₁), B₂ = G(σ₁) − G(σ₂); энергии e₁, e₂ — средние квадраты
   по плитке. Белый шум σₙ добавляет к энергии полосы σₙ²·‖h‖², где h — импульсный отклик
   её фильтра (считается точно, теми же вызовами OpenCV). После вычитания:
       log_ratio = log₂((e₁ − n₁ + ε₁) / (e₂ − n₂ + ε₂)),  εᵦ = 1 % от nᵦ;
       confidence = clip(log₁₀((e₂ − n₂)/n₂) / 2, 0, 1): 0 при сигнале на уровне шума,
       1 при превышении в 100 раз; где e₂ − n₂ < n₂, log_ratio = NaN.
2. Края: детектор Кэнни по центральным разностям (порог — по шуму и по наименьшему
   перепаду, который ещё можно измерить), равномерная выборка до edge_samples_per_tile
   точек на плитку, σ каждой точки — по модели из edges.py. По плитке: медиана σ и
   25-й перцентиль σ в каждой из четырёх корзин ориентации нормали.
"""

import functools
import math
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from photoranker.analysis.sharpness.edges import edge_response, measure_edges
from photoranker.analysis.sharpness.noise import QUANTIZATION_NOISE, estimate_noise_sigma
from photoranker.analysis.sharpness.params import SharpnessParams
from photoranker.domain.geometry import Box, Size
from photoranker.domain.sharpness import ANGLE_BINS, MIN_EDGES_PER_ANGLE, SharpnessMap

type F32 = npt.NDArray[np.float32]
type F64 = npt.NDArray[np.float64]
type I64 = npt.NDArray[np.int64]

_DERIVATIVE_SCALE = 16384.0  # |центральная разность| ≤ 0,5 → ≤ 8192 в int16 для Кэнни
ANGLE_QUANTILE = 0.25  # по ориентациям — самые резкие края, как и для всей области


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


def angle_bins(gx: F64, gy: F64) -> I64:
    """Корзина ориентации нормали края: 0 — около 0°, 1 — 45°, 2 — 90°, 3 — 135° (±22,5°)."""
    theta = np.arctan2(gy, gx) % np.pi
    return np.asarray(np.rint(theta / (np.pi / ANGLE_BINS)).astype(np.int64) % ANGLE_BINS)


def group_quantile(
    groups: I64, values: F64, n_groups: int, q: float, min_count: int
) -> tuple[F64, I64]:
    """Квантиль q значений в каждой группе (интерполяция между соседними порядковыми
    статистиками, как в np.quantile по умолчанию) и число значений. NaN — если значений
    меньше min_count."""
    result = np.full(n_groups, np.nan)
    counts = np.bincount(groups, minlength=n_groups)
    if groups.size == 0:
        return result, counts
    order = np.lexsort((values, groups))
    v_sorted = values[order]
    uniq, start, cnt = np.unique(groups[order], return_index=True, return_counts=True)
    pos = q * (cnt - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, cnt - 1)
    frac = pos - lo
    quant = v_sorted[start + lo] * (1 - frac) + v_sorted[start + hi] * frac
    ok = cnt >= min_count
    result[uniq[ok]] = quant[ok]
    return result, counts


def subsample_per_tile(
    tile_ids: I64, xs: I64, ys: I64, n_tiles: int, cap: int
) -> npt.NDArray[np.bool_]:
    """Равномерная выборка без сортировки: в плитке с n точками остаётся в среднем n/⌈n/cap⌉ ≤ cap
    точек — те, у которых хэш координат делится на ⌈n/cap⌉. Детерминированно и за O(N)."""
    counts = np.bincount(tile_ids, minlength=n_tiles)
    step = np.maximum(1, -(-counts // cap))
    mixed = (xs * 73856093) ^ (ys * 19349663)
    mixed = (mixed ^ (mixed >> 15)) & 0x7FFFFFFF
    return np.asarray(mixed % step[tile_ids] == 0)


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
    sigma_eff = max(sigma_n, QUANTIZATION_NOISE)
    gain1, gain2 = band_noise_gains(params.fine_sigma, params.mid_sigma)
    n1, n2 = sigma_eff**2 * gain1, sigma_eff**2 * gain2

    e1 = np.zeros((rows, cols))
    e2 = np.zeros((rows, cols))
    edge_sigma = np.full((rows, cols), np.nan)
    sigma_by_angle = np.full((rows, cols, ANGLE_BINS), np.nan)
    count_by_angle = np.zeros((rows, cols, ANGLE_BINS), dtype=np.int64)

    min_contrast = max(params.edge_min_snr * sigma_eff, params.edge_min_contrast)
    # Порог Кэнни: градиент выше шума и не ниже градиента самого размытого измеримого края.
    noise_grad = sigma_eff / math.sqrt(2.0)
    g_min = min_contrast * edge_response(params.max_edge_sigma)
    canny_high = max(4.0 * noise_grad, g_min) * _DERIVATIVE_SCALE
    canny_low = 0.5 * canny_high

    halo = params.halo
    strip_rows = params.strip_tiles * t
    for r0 in range(0, rows, params.strip_tiles):
        y0 = r0 * t
        y1 = min(h, y0 + strip_rows)
        a, b = max(0, y0 - halo), min(h, y1 + halo)
        strip = lum[a:b]
        c0, c1 = y0 - a, y1 - a
        r1 = r0 + -(-(y1 - y0) // t)
        strip_tiles = (r1 - r0) * cols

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
        mag = np.asarray(cv2.magnitude(gx, gy), dtype=np.float32)
        # |разность| ≤ 0,5, поэтому после умножения на 2¹⁴ значения заведомо помещаются в int16.
        dx = (gx * _DERIVATIVE_SCALE).astype(np.int16)
        dy = (gy * _DERIVATIVE_SCALE).astype(np.int16)
        edges = cv2.Canny(dx, dy, canny_low, canny_high, L2gradient=True)
        del dx, dy
        # Без краёв OpenCV возвращает None, хотя его стабы этого не объявляют.
        found: npt.NDArray[Any] | None = cv2.findNonZero(edges[c0:c1])
        if found is None:
            xs = ys = np.zeros(0, dtype=np.int64)
        else:
            points = found.reshape(-1, 2).astype(np.int64)
            xs, ys = points[:, 0], points[:, 1] + c0
        # Края у границ кадра не измерить: там нет разностей и профиля.
        border = 2
        inside = (xs >= border) & (xs < w - border) & (ys + a >= border) & (ys + a < h - border)
        xs, ys = xs[inside], ys[inside]
        tiles = ((ys - c0) // t) * cols + xs // t
        keep = subsample_per_tile(tiles, xs, ys, strip_tiles, params.edge_samples_per_tile)
        xs, ys, tiles = xs[keep], ys[keep], tiles[keep]
        if xs.size:
            m = measure_edges(
                g1,
                gx,
                gy,
                mag,
                xs,
                ys,
                radius=params.edge_profile_radius,
                min_contrast=min_contrast,
            )
            ok = m.valid
            med, _ = group_quantile(tiles[ok], m.sigma[ok], strip_tiles, 0.5, params.min_edges)
            edge_sigma[r0:r1] = med.reshape(r1 - r0, cols)
            bins = angle_bins(
                gx[ys[ok], xs[ok]].astype(np.float64), gy[ys[ok], xs[ok]].astype(np.float64)
            )
            q, cnt = group_quantile(
                tiles[ok] * ANGLE_BINS + bins,
                m.sigma[ok],
                strip_tiles * ANGLE_BINS,
                ANGLE_QUANTILE,
                MIN_EDGES_PER_ANGLE,
            )
            sigma_by_angle[r0:r1] = q.reshape(r1 - r0, cols, ANGLE_BINS)
            count_by_angle[r0:r1] = cnt.reshape(r1 - r0, cols, ANGLE_BINS)
        del g1, gx, gy, mag, edges

    e1s = e1 - n1
    e2s = e2 - n2
    has_signal = e2s >= n2
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log2((np.maximum(e1s, 0.0) + 0.01 * n1) / (np.maximum(e2s, 0.0) + 0.01 * n2))
        confidence = np.clip(np.log10(np.maximum(e2s, 1e-30) / n2) / 2.0, 0.0, 1.0)
    log_ratio = np.where(has_signal, log_ratio, np.nan)
    confidence = np.where(has_signal, confidence, 0.0)

    return SharpnessMap(
        frame=frame,
        window=window,
        size=Size(w, h),
        tile=t,
        noise_sigma=float(sigma_n),
        log_ratio=log_ratio.astype(np.float16),
        edge_sigma=edge_sigma.astype(np.float16),
        confidence=confidence.astype(np.float16),
        edge_sigma_by_angle=sigma_by_angle.astype(np.float16),
        edge_count_by_angle=np.minimum(count_by_angle, 255).astype(np.uint8),
    )
