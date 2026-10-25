"""Карта резкости: части алгоритма, общие для процессора и видеокарты, и ядро для видеокарты.

Алгоритм и его обоснование — в photoranker.analysis.sharpness.compute. Здесь — то, что в
обоих исполнениях должно совпадать до бита: гистерезис краёв Кэнни, выборка краевых точек
по плиткам, квантили σ по плиткам и корзинам ориентации. Процессорное исполнение берёт эти
функции отсюда, ядро — тоже, поэтому карты двух исполнений расходятся только на округлении
float32 (сумма в другом порядке, float32 вместо float64 при измерении точки).

Ядро (sharpness_graph) — граф ONNX, который считает на видеокарте плотную часть: яркость,
уменьшение по площади, оценку шума, энергии полос частот по плиткам, градиенты, подавление
немаксимумов Кэнни (целочисленно, как cv2.Canny) и σ каждого кандидата в края. Разреженная
часть — гистерезис, выборка точек и квантили — на процессоре в процессе моделей
(SharpnessKernel.sharpness): она неудобна видеокарте и стоит десятки миллисекунд.

Модуль не зависит от photoranker.
"""

import hashlib
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from photoranker_models.graph import FLOAT, INT32, UINT8, Graph

type F32 = npt.NDArray[np.float32]
type F64 = npt.NDArray[np.float64]
type I64 = npt.NDArray[np.int64]

CANNY_SHIFT = 15
TG22 = 13573  # tan(22,5°)·2¹⁵, округлённый, — как в cv2.Canny


# ---- общее для обоих исполнений -----------------------------------------------------------


def angle_bins(gx: F64, gy: F64, bins: int) -> I64:
    """Корзина ориентации нормали края: 0 — около 0°, 1 — 45°, 2 — 90°, 3 — 135° (±22,5°)."""
    theta = np.arctan2(gy, gx) % np.pi
    return np.asarray(np.rint(theta / (np.pi / bins)).astype(np.int64) % bins)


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


def _mix(xs: I64, ys: I64) -> I64:
    """Хэш координат выборки (31 бит)."""
    mixed = (xs * 73856093) ^ (ys * 19349663)
    return np.asarray((mixed ^ (mixed >> 15)) & 0x7FFFFFFF)


def subsample_per_tile(
    tile_ids: I64, xs: I64, ys: I64, n_tiles: int, cap: int
) -> npt.NDArray[np.bool_]:
    """Равномерная выборка без сортировки: в плитке с n точками остаётся в среднем n/⌈n/cap⌉ ≤ cap
    точек — те, у которых хэш координат делится на ⌈n/cap⌉. Детерминированно и за O(N)."""
    return _keep(tile_ids, _mix(xs, ys), n_tiles, cap)


def _keep(
    tile_ids: npt.NDArray[np.integer], mixed: npt.NDArray[np.integer], n_tiles: int, cap: int
) -> npt.NDArray[np.bool_]:
    counts = np.bincount(tile_ids, minlength=n_tiles)
    step = np.maximum(1, -(-counts // cap)).astype(mixed.dtype)
    return np.asarray(mixed % step[tile_ids] == 0)


def hysteresis(classes: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
    """Края Кэнни по классам подавления немаксимумов (1 — слабый кандидат, 2 — сильный): край —
    кандидат, связанный с сильным через кандидатов (8 соседей). Так распространяет края и
    cv2.Canny; здесь — компоненты связности по всему кадру сразу."""
    flat = np.flatnonzero(classes)
    edges = np.zeros(classes.size, dtype=bool)
    edges[flat[connected(classes, flat)]] = True
    return edges.reshape(classes.shape)


def connected(
    classes: npt.NDArray[np.uint8], cand: npt.NDArray[np.integer]
) -> npt.NDArray[np.bool_]:
    """Какие кандидаты cand (номера пикселей) — края: в одной компоненте связности кандидатов
    с сильным. Проходы — только по кандидатам, а не по всему кадру."""
    n, labels = cv2.connectedComponents(
        (classes > 0).view(np.uint8), connectivity=8, ltype=cv2.CV_32S
    )
    lc = labels.reshape(-1)[cand]
    keep = np.zeros(n, dtype=bool)
    keep[lc[classes.reshape(-1)[cand] == 2]] = True
    return np.asarray(keep[lc])


@dataclass(frozen=True, slots=True)
class PixelTables:
    """Для кадра одного размера: плитка каждого пикселя (−1 — ближе border к краю кадра, там
    не измеряют) и хэш выборки. Процесс моделей держит их между кадрами одного размера."""

    tile: npt.NDArray[np.int32]  # (h·w,)
    mixed: npt.NDArray[np.int32]  # (h·w,)
    n_tiles: int


def pixel_tables(
    h: int, w: int, tile: int, strip_rows: int, halo: int, border: int = 2
) -> PixelTables:
    ys = np.arange(h, dtype=np.int64)[:, None]
    xs = np.arange(w, dtype=np.int64)[None, :]
    cols = -(-w // tile)
    tiles = (ys // tile) * cols + xs // tile
    inside = (xs >= border) & (xs < w - border) & (ys >= border) & (ys < h - border)
    local = ys - np.maximum(0, (ys // strip_rows) * strip_rows - halo)
    mixed = _mix(np.broadcast_to(xs, (h, w)), np.broadcast_to(local, (h, w)))
    return PixelTables(
        np.where(inside, tiles, -1).astype(np.int32).reshape(-1),
        mixed.astype(np.int32).reshape(-1),
        (-(-h // tile)) * cols,
    )


def sample_edges(
    flat: npt.NDArray[np.integer],
    h: int,
    w: int,
    tile: int,
    strip_rows: int,
    halo: int,
    cap: int,
    border: int = 2,
    tables: PixelTables | None = None,
) -> tuple[npt.NDArray[np.bool_], I64]:
    """Краевые точки для измерения из номеров краевых пикселей flat (строка·w + столбец): какие
    взять (маска по flat) и их плитки — не ближе border к краю кадра (там нет разностей и
    профиля), не больше ~cap на плитку (subsample_per_tile).

    Хэш выборки берёт строку от начала полосы обработки с запасом (strip_rows строк, halo
    сверху): так кадр обходила полосами первая версия алгоритма, и выборка точек осталась той
    же, что у неё."""
    tiles: npt.NDArray[np.integer]
    if tables is not None:
        tiles = tables.tile[flat]
        mixed: npt.NDArray[np.integer] = tables.mixed[flat]
        n_tiles = tables.n_tiles
    else:
        flat = np.asarray(flat, dtype=np.int64)
        ys, xs = np.divmod(flat, w)
        cols = -(-w // tile)
        n_tiles = (-(-h // tile)) * cols
        inside = (xs >= border) & (xs < w - border) & (ys >= border) & (ys < h - border)
        tiles = np.where(inside, (ys // tile) * cols + xs // tile, -1)
        mixed = _mix(xs, ys - np.maximum(0, (ys // strip_rows) * strip_rows - halo))
    inside = tiles >= 0
    keep = np.zeros(flat.size, dtype=bool)
    keep[inside] = _keep(tiles[inside], mixed[inside], n_tiles, cap)
    return keep, tiles.astype(np.int64, copy=False)


@dataclass(frozen=True, slots=True)
class TileStats:
    edge_sigma: F64  # (rows, cols)
    sigma_by_angle: F64  # (rows, cols, bins)
    count_by_angle: I64  # (rows, cols, bins)


def tile_stats(
    tiles: I64,
    sigma: F64,
    bins: I64,
    shape: tuple[int, int],
    *,
    n_bins: int,
    min_edges: int,
    angle_quantile: float,
    min_per_angle: int,
) -> TileStats:
    """Медиана σ годных точек по плиткам и квантиль angle_quantile по плиткам × корзинам."""
    rows, cols = shape
    n = rows * cols
    med, _ = group_quantile(tiles, sigma, n, 0.5, min_edges)
    q, cnt = group_quantile(tiles * n_bins + bins, sigma, n * n_bins, angle_quantile, min_per_angle)
    return TileStats(
        med.reshape(rows, cols), q.reshape(rows, cols, n_bins), cnt.reshape(rows, cols, n_bins)
    )


# ---- ядро для видеокарты ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KernelParams:
    """Числа алгоритма — их передаёт приложение (photoranker.analysis.sharpness): источник у
    чисел один."""

    tile: int
    fine_sigma: float
    mid_sigma: float
    radius: int  # edge_profile_radius
    edge_min_snr: float
    edge_min_contrast: float
    samples_per_tile: int
    min_edges: int
    strip_rows: int  # строк в полосе обработки процессорного исполнения (хэш выборки)
    halo: int
    quantization_noise: float
    derivative_scale: float
    min_edge_sigma: float
    edge_response: float  # |g|/A самого размытого измеримого края (edges.edge_response)
    angle_bins: int
    angle_quantile: float
    min_per_angle: int
    noise_strip_rows: int
    noise_edge_fraction: float
    noise_max_pixels: int

    @property
    def offsets(self) -> list[int]:
        """Отсчёты профиля вдоль нормали — как edges.measure_edges."""
        r = self.radius
        return sorted({*range(1, 7), *range(8, r + 1, 2), r})


def area_table(src: int, dst: int) -> tuple[I64, F32]:
    """Веса уменьшения по площади, как computeResizeAreaTab в OpenCV (cv2.INTER_AREA при
    нецелом коэффициенте): выход i — сумма входов idx[i, k] с весами w[i, k]; лишние места
    строки — вес 0 при последнем входе. Доли пикселя меньше 10⁻³ OpenCV отбрасывает — здесь
    так же."""
    scale = src / dst
    entries: list[list[tuple[int, float]]] = []
    for dx in range(dst):
        fsx1 = dx * scale
        fsx2 = fsx1 + scale
        cell = min(scale, src - fsx1)
        sx1, sx2 = math.ceil(fsx1), math.floor(fsx2)
        sx2 = min(sx2, src - 1)
        sx1 = min(sx1, sx2)
        row = []
        if sx1 - fsx1 > 1e-3:
            row.append((sx1 - 1, float(np.float32((sx1 - fsx1) / cell))))
        row += [(sx, float(np.float32(1.0 / cell))) for sx in range(sx1, sx2)]
        if fsx2 - sx2 > 1e-3:
            row.append((sx2, float(np.float32(min(min(fsx2 - sx2, 1.0), cell) / cell))))
        entries.append(row)
    k = max(len(r) for r in entries)
    idx = np.zeros((dst, k), np.int64)
    w = np.zeros((dst, k), np.float32)
    for i, row in enumerate(entries):
        for j, (s, a) in enumerate(row):
            idx[i, j], w[i, j] = s, a
        idx[i, len(row) :] = row[-1][0]
    return idx, w


ERFINV_CELLS = 1 << 18


def erfinv_table() -> F32:
    """erfinv на равномерной сетке u ∈ [0, 1]: линейная интерполяция по ней расходится с
    таблицей edges.erfinv меньше чем на 10⁻⁶ там, где σ не упирается в нижний предел."""
    z = np.linspace(0.0, 4.0, 8001)
    erf = np.array([math.erf(v) for v in z])
    u = np.linspace(0.0, 1.0, ERFINV_CELLS + 1)
    return np.asarray(np.interp(np.minimum(u, erf[-1]), erf, z), dtype=np.float32)


class _Ops:
    """Сокращения над Graph для ядра."""

    def __init__(self, g: Graph) -> None:
        self.g = g

    def i64(self, *v: int) -> str:
        return self.g.const(np.array(v, np.int64))

    def f(self, v: float) -> str:
        return self.g.const(np.float32(v))

    def i32(self, v: int) -> str:
        return self.g.const(np.int32(v))

    def op(self, op_type: str, *inputs: str, **attrs: Any) -> str:
        """Узел с одним выходом."""
        return str(self.g.op(op_type, *inputs, **attrs))

    def __getattr__(self, op_type: str) -> Callable[..., Any]:
        """o.Add(a, b) — то же, что g.op("Add", a, b); у узлов с несколькими выходами
        (outputs=2) — кортеж имён."""
        return lambda *a, **k: self.g.op(op_type, *a, **k)

    def rows(self, x: str, a: int, b: int) -> str:
        return self.op("Slice", x, self.i64(a), self.i64(b), self.i64(0))

    def cols(self, x: str, a: int, b: int) -> str:
        return self.op("Slice", x, self.i64(a), self.i64(b), self.i64(1))

    def pad(self, x: str, top: int, bottom: int, left: int, right: int) -> str:
        """Отражение без повтора крайнего пикселя (BORDER_REFLECT_101 в OpenCV)."""
        return self.op("Pad", x, self.i64(top, left, bottom, right), mode="reflect")


def _sep_blur(o: _Ops, x: str, h: int, w: int, kernel: F32) -> str:
    """Разделимое гауссово размытие [h, w]: сначала по строкам, потом по столбцам, края —
    отражением 101, как cv2.GaussianBlur. Свёртка по группам (строка — канал) у DirectML
    быстрее обычной свёртки одноканальной картинки."""
    r = len(kernel) // 2

    def along_rows(t: str, n: int) -> str:  # t: [n, m] → свёртка вдоль m
        t4 = o.Unsqueeze(t, o.i64(0, 2))  # [1, n, 1, m]
        p = o.Pad(t4, o.i64(0, 0, 0, r, 0, 0, 0, r), mode="reflect")
        weight = np.tile(kernel.reshape(1, 1, 1, -1), (n, 1, 1, 1)).astype(np.float32)
        return o.op("Squeeze", o.Conv(p, o.g.const(weight), group=n), o.i64(0, 2))

    t = along_rows(x, h)
    t = o.Transpose(t, perm=[1, 0])
    t = along_rows(t, w)
    return o.op("Transpose", t, perm=[1, 0])


def _noise_sigma(o: _Ops, lum: str, h: int, w: int, p: KernelParams) -> str:
    """σ шума по Иммеркеру с исключением краёв — как analysis.sharpness.noise: полосы по
    noise_strip_rows строк, каждая k-я (не больше noise_max_pixels точек), в полосе —
    порог градиента по квантилю (1 − edge_fraction) прореженной сетки ::4, ::4."""
    if h < 3 or w < 3:
        return o.f(0.0)
    every = max(1, math.ceil(h * w / p.noise_max_pixels))
    strips = [
        (y0, min(h, y0 + p.noise_strip_rows)) for y0 in range(0, h, p.noise_strip_rows * every)
    ]
    # Полосы с запасом в строку — подряд в одно изображение: свёртки 3×3 одним заходом.
    pieces, cores, at = [], [], 0
    for y0, y1 in strips:
        a, b = max(0, y0 - 1), min(h, y1 + 1)
        pieces.append(o.rows(lum, a, b))
        cores.append((at + y0 - a, at + y1 - a, y0, y1))
        at += b - a
    view = pieces[0] if len(pieces) == 1 else o.Concat(*pieces, axis=0)
    pv = o.pad(view, 1, 1, 1, 1)
    vh = at

    def sh(dy: int, dx: int) -> str:  # сдвиг на (dy, dx) в рамке [vh, w]
        t = o.rows(pv, 1 + dy, 1 + dy + vh)
        return o.cols(t, 1 + dx, 1 + dx + w)

    c = [[sh(dy, dx) for dx in (-1, 0, 1)] for dy in (-1, 0, 1)]
    two = o.f(2.0)
    # Иммеркер [1 −2 1] ⊗ [1 −2 1]; Собел 3×3 по x и y
    row_imm = [o.Add(o.Sub(c[i][0], o.Mul(c[i][1], two)), c[i][2]) for i in range(3)]
    imm = o.Abs(o.Add(o.Sub(row_imm[0], o.Mul(row_imm[1], two)), row_imm[2]))
    row_dx = [o.Sub(c[i][2], c[i][0]) for i in range(3)]
    sobel_x = o.Add(o.Add(row_dx[0], o.Mul(row_dx[1], two)), row_dx[2])
    col_dy = [o.Sub(c[2][j], c[0][j]) for j in range(3)]
    sobel_y = o.Add(o.Add(col_dy[0], o.Mul(col_dy[1], two)), col_dy[2])
    grad = o.Add(o.Abs(sobel_x), o.Abs(sobel_y))
    total = count = None
    q = 1.0 - p.noise_edge_fraction
    colmask = np.ones(w, np.float32)
    colmask[0] = colmask[-1] = 0.0
    for c0, c1, y0, y1 in cores:
        g_core = o.rows(grad, c0, c1)
        sample = o.Slice(g_core, o.i64(0, 0), o.i64(c1 - c0, w), o.i64(0, 1), o.i64(4, 4))
        n = (-(-(c1 - c0) // 4)) * (-(-w // 4))
        flat = o.Reshape(sample, o.i64(-1))
        values, _ = o.TopK(flat, o.i64(n), outputs=2, largest=0, sorted=1)
        pos = q * (n - 1)
        lo = math.floor(pos)
        hi = min(lo + 1, n - 1)
        t = pos - lo
        a = o.Gather(values, o.g.const(np.int64(lo)))
        b = o.Gather(values, o.g.const(np.int64(hi)))
        diff = o.Sub(b, a)
        # np.quantile (метод linear, numpy._lerp): от ближнего конца
        thr = o.Add(a, o.Mul(diff, o.f(t))) if t < 0.5 else o.Sub(b, o.Mul(diff, o.f(1 - t)))
        v_core = o.rows(view, c0, c1)
        ok = o.And(
            o.LessOrEqual(g_core, thr),
            o.And(o.Greater(v_core, o.f(1 / 255)), o.Less(v_core, o.f(254 / 255))),
        )
        mask = np.ones((c1 - c0, 1), np.float32) * colmask[None, :]
        if y0 == 0:
            mask[0] = 0.0
        if y1 == h:
            mask[-1] = 0.0
        okf = o.Mul(o.Cast(ok, to=FLOAT), o.g.const(mask))
        s_total = o.ReduceSum(o.Mul(o.rows(imm, c0, c1), okf), keepdims=0)
        s_count = o.ReduceSum(okf, keepdims=0)
        total = s_total if total is None else o.Add(total, s_total)
        count = s_count if count is None else o.Add(count, s_count)
    assert total is not None and count is not None
    sigma = o.Div(o.Mul(total, o.f(math.sqrt(math.pi / 2.0) / 6.0)), o.Max(count, o.f(1.0)))
    return o.op("Where", o.Greater(count, o.f(0.0)), sigma, o.f(0.0))


def dense_graph(h0: int, w0: int, h: int, w: int, p: KernelParams) -> bytes:
    """Первый проход ядра для кадра h0×w0 и карты h×w (формы постоянные: граф с постоянными
    формами DirectML сливает в несколько узлов, поэтому граф строится на размер).

    Вход rgb [h0, w0, 3] uint8. Выходы: noise — σ шума карты; min_contrast — наименьший
    измеримый перепад; e1, e2 [rows, cols] — энергии полос по плиткам; classes [h, w] uint8 —
    0, 1 слабый, 2 сильный кандидат в края (подавление немаксимумов Кэнни); g1, gx, gy [h, w]
    — сглаженная яркость и центральные разности для второго прохода (остаются на видеокарте)."""
    g = Graph("photoranker-sharpness-dense")
    o = _Ops(g)
    rgb = g.input("rgb", np.uint8, [h0, w0, 3])
    f = o.Cast(rgb, to=FLOAT)
    luma = np.array([0.2126, 0.7152, 0.0722], np.float32) / np.float32(255.0)
    ch = [o.Squeeze(o.Slice(f, o.i64(i), o.i64(i + 1), o.i64(2)), o.i64(2)) for i in range(3)]
    lum = o.Add(
        o.Add(o.Mul(ch[0], o.f(float(luma[0]))), o.Mul(ch[1], o.f(float(luma[1])))),
        o.Mul(ch[2], o.f(float(luma[2]))),
    )
    # уменьшение по площади: сначала по ширине, потом по высоте (analysis: reduced_luminance)
    if w != w0:
        ix, wx = area_table(w0, w)
        lum = o.ReduceSum(
            o.Mul(o.Gather(lum, g.const(ix), axis=1), g.const(wx)), o.i64(2), keepdims=0
        )
    if h != h0:
        iy, wy = area_table(h0, h)
        t = o.Gather(lum, g.const(iy), axis=0)  # [h, ky, w]
        lum = o.ReduceSum(o.Mul(t, g.const(wy[:, :, None])), o.i64(1), keepdims=0)

    sigma_n = _noise_sigma(o, lum, h, w, p)
    sigma_eff = o.Max(sigma_n, o.f(p.quantization_noise))
    min_contrast = o.Max(o.Mul(sigma_eff, o.f(p.edge_min_snr)), o.f(p.edge_min_contrast))
    noise_grad = o.Div(sigma_eff, o.f(math.sqrt(2.0)))
    g_min = o.Mul(min_contrast, o.f(p.edge_response))
    high_f = o.Mul(o.Max(o.Mul(noise_grad, o.f(4.0)), g_min), o.f(p.derivative_scale))
    low_f = o.Mul(high_f, o.f(0.5))

    def squared_int(t: str) -> str:  # как cv2.Canny с L2gradient: min(32767, t)², вниз до целого
        c = o.Min(t, o.f(32767.0))
        return o.op("Cast", o.Floor(o.Mul(c, c)), to=INT32)

    low, high = squared_int(low_f), squared_int(high_f)

    def gauss(sigma: float) -> F32:
        size = round(sigma * 8 + 1) | 1  # OpenCV для float32: ksize = 8σ + 1, нечётный
        return np.asarray(cv2.getGaussianKernel(size, sigma, cv2.CV_32F), np.float32).ravel()

    g1 = _sep_blur(o, lum, h, w, gauss(p.fine_sigma))
    g2 = _sep_blur(o, lum, h, w, gauss(p.mid_sigma))
    b1 = o.Sub(lum, g1)
    b2 = o.Sub(g1, g2)
    pool = {
        "kernel_shape": [p.tile, p.tile],
        "strides": [p.tile, p.tile],
        "ceil_mode": 1,
        "count_include_pad": 0,
    }
    e1 = o.Squeeze(o.AveragePool(o.Unsqueeze(o.Mul(b1, b1), o.i64(0, 1)), **pool), o.i64(0, 1))
    e2 = o.Squeeze(o.AveragePool(o.Unsqueeze(o.Mul(b2, b2), o.i64(0, 1)), **pool), o.i64(0, 1))

    # центральные разности, края — отражением 101 (на крайнем пикселе 0)
    pl = o.pad(lum, 1, 1, 1, 1)
    half = o.f(0.5)
    gx = o.Mul(
        o.Sub(o.cols(o.rows(pl, 1, h + 1), 2, w + 2), o.cols(o.rows(pl, 1, h + 1), 0, w)), half
    )
    gy = o.Mul(
        o.Sub(o.cols(o.rows(pl, 2, h + 2), 1, w + 1), o.cols(o.rows(pl, 0, h), 1, w + 1)), half
    )
    scale = o.f(p.derivative_scale)
    dx = o.Cast(o.Mul(gx, scale), to=INT32)  # к нулю, как astype(int16)
    dy = o.Cast(o.Mul(gy, scale), to=INT32)
    m = o.Add(o.Mul(dx, dx), o.Mul(dy, dy))
    mp = g.op("Pad", m, o.i64(1, 1, 1, 1))  # вне кадра — 0, как буфер модуля в cv2.Canny

    def nb(dy_: int, dx_: int) -> str:
        return o.cols(o.rows(mp, 1 + dy_, 1 + dy_ + h), 1 + dx_, 1 + dx_ + w)

    ax, ay = o.Abs(dx), o.Abs(dy)
    yy = o.Mul(ay, o.i32(1 << CANNY_SHIFT))
    tg22 = o.Mul(ax, o.i32(TG22))
    tg67 = o.Add(tg22, o.Mul(ax, o.i32(1 << (CANNY_SHIFT + 1))))
    horizontal = o.Less(yy, tg22)
    vertical = o.Greater(yy, tg67)
    n_h = o.And(o.Greater(m, nb(0, -1)), o.GreaterOrEqual(m, nb(0, 1)))
    n_v = o.And(o.Greater(m, nb(-1, 0)), o.GreaterOrEqual(m, nb(1, 0)))
    opposite = o.Less(o.Mul(dx, dy), o.i32(0))  # знаки разные: s = −1
    n_same = o.And(o.Greater(m, nb(-1, -1)), o.Greater(m, nb(1, 1)))
    n_opp = o.And(o.Greater(m, nb(-1, 1)), o.Greater(m, nb(1, -1)))
    i8 = {"to": UINT8}
    # Where над bool не везде есть — выбор через uint8
    n_d = o.Where(opposite, o.Cast(n_opp, **i8), o.Cast(n_same, **i8))
    n_vd = o.Where(vertical, o.Cast(n_v, **i8), n_d)
    nms = o.Where(horizontal, o.Cast(n_h, **i8), n_vd)
    cand = o.And(o.Cast(nms, to=9), o.Greater(m, low))
    strong = o.And(cand, o.Greater(m, high))
    classes = o.Add(o.Cast(cand, **i8), o.Cast(strong, **i8))

    g.output(sigma_n, "noise", np.float32, [])
    g.output(min_contrast, "min_contrast", np.float32, [])
    g.output(e1, "e1", np.float32)
    g.output(e2, "e2", np.float32)
    g.output(classes, "classes", np.uint8, [h, w])
    g.output(g1, "g1", np.float32, [h, w])
    g.output(gx, "gx", np.float32, [h, w])
    g.output(gy, "gy", np.float32, [h, w])
    return g.model(metadata={"photoranker.kernel": "sharpness-dense"})


def measure_graph(h: int, w: int, p: KernelParams) -> bytes:
    """Второй проход: σ краевых точек по градиенту и перепаду, как edges.measure_edges.

    Входы: g1, gx, gy [h, w] — из первого прохода; points [N] int32 — номера пикселей
    (строка·w + столбец); min_contrast — из первого прохода. Выходы: sigma [N] (NaN — перепад
    мал для измерения) и bins [N] uint8 — корзина ориентации нормали."""
    g = Graph("photoranker-sharpness-measure")
    o = _Ops(g)
    g1 = g.input("g1", np.float32, [h, w])
    gx = g.input("gx", np.float32, [h, w])
    gy = g.input("gy", np.float32, [h, w])
    points = g.input("points", np.int32, ["n"])
    min_contrast = g.input("min_contrast", np.float32, [])
    g1f = o.Reshape(g1, o.i64(-1))
    gxf = o.Reshape(gx, o.i64(-1))
    gyf = o.Reshape(gy, o.i64(-1))
    w_i = o.i32(w)
    yi = o.Div(points, w_i)  # целочисленное деление
    xi = o.Sub(points, o.Mul(yi, w_i))
    yf, xf = o.Cast(yi, to=FLOAT), o.Cast(xi, to=FLOAT)

    def mag_at(i: str) -> str:  # cv2.magnitude: √(gx² + gy²)
        a, b = o.Gather(gxf, i), o.Gather(gyf, i)
        return o.op("Sqrt", o.Add(o.Mul(a, a), o.Mul(b, b)))

    gxs = o.Gather(gxf, points)
    gys = o.Gather(gyf, points)
    g0 = o.Sqrt(o.Add(o.Mul(gxs, gxs), o.Mul(gys, gys)))
    nx, ny = o.Div(gxs, g0), o.Div(gys, g0)
    # edges.bilinear прижимает к w − 1,0001; в float32 это округлилось бы до w − 1 (выход за
    # массив), поэтому — w − 1 − 2⁻⁸. Измеряемые точки не ближе 2 px к краю и до прижатия не
    # доходят.
    wm, hm = o.f(w - 1 - 2**-8), o.f(h - 1 - 2**-8)
    zero, one = o.f(0.0), o.f(1.0)

    def bilinear(x: str, y: str) -> str:
        x = o.Clip(x, zero, wm)
        y = o.Clip(y, zero, hm)
        x0, y0 = o.Floor(x), o.Floor(y)
        fx, fy = o.Sub(x, x0), o.Sub(y, y0)
        i = o.Add(o.Mul(o.Cast(y0, to=INT32), w_i), o.Cast(x0, to=INT32))
        top = o.Add(o.Mul(mag_at(i), o.Sub(one, fx)), o.Mul(mag_at(o.Add(i, o.i32(1))), fx))
        bottom = o.Add(
            o.Mul(mag_at(o.Add(i, w_i)), o.Sub(one, fx)),
            o.Mul(mag_at(o.Add(i, o.i32(w + 1))), fx),
        )
        return o.op("Add", o.Mul(top, o.Sub(one, fy)), o.Mul(bottom, fy))

    g_minus = bilinear(o.Sub(xf, nx), o.Sub(yf, ny))
    g_plus = bilinear(o.Add(xf, nx), o.Add(yf, ny))
    curvature = o.Add(o.Sub(g_minus, o.Mul(g0, o.f(2.0))), g_plus)
    concave = o.Less(curvature, zero)
    delta = o.Div(o.Mul(o.f(0.5), o.Sub(g_minus, g_plus)), o.Where(concave, curvature, o.f(-1.0)))
    delta = o.Clip(o.Where(concave, delta, zero), o.f(-0.5), o.f(0.5))
    peak = o.Sub(g0, o.Mul(o.Mul(o.f(0.25), o.Sub(g_minus, g_plus)), delta))
    gain = o.Max(o.Div(peak, g0), one)

    w1, h1 = o.f(w - 1.0), o.f(h - 1.0)

    def nearest(x: str, y: str) -> str:
        xr = o.Cast(o.Round(o.Clip(x, zero, w1)), to=INT32)
        yr = o.Cast(o.Round(o.Clip(y, zero, h1)), to=INT32)
        return o.op("Gather", g1f, o.Add(o.Mul(yr, w_i), xr))

    bright = dark = None
    for k in p.offsets:
        kf = o.f(float(k))
        sx, sy = o.Mul(nx, kf), o.Mul(ny, kf)
        v = nearest(o.Add(xf, sx), o.Add(yf, sy))
        bright = v if bright is None else o.Max(bright, v)
        v = nearest(o.Sub(xf, sx), o.Sub(yf, sy))
        dark = v if dark is None else o.Min(dark, v)
    assert bright is not None and dark is not None
    contrast = o.Sub(bright, dark)
    valid = o.GreaterOrEqual(contrast, min_contrast)
    safe = o.Where(valid, contrast, one)
    table = g.const(erfinv_table())

    def erfinv(u: str) -> str:
        t = o.Mul(o.Clip(u, zero, one), o.f(float(ERFINV_CELLS)))
        i = o.Floor(t)
        frac = o.Sub(t, i)
        i0 = o.Cast(o.Min(i, o.f(ERFINV_CELLS - 1.0)), to=INT32)
        z0 = o.Gather(table, i0)
        z1 = o.Gather(table, o.Add(i0, o.i32(1)))
        return o.op("Add", z0, o.Mul(o.Sub(z1, z0), frac))

    two_gain = o.Mul(gain, o.f(2.0))
    sqrt2 = o.f(math.sqrt(2.0))
    a = o.Mul(erfinv(o.Div(o.Mul(o.Abs(gxs), two_gain), safe)), sqrt2)
    b = o.Mul(erfinv(o.Div(o.Mul(o.Abs(gys), two_gain), safe)), sqrt2)
    sigma = o.Div(one, o.Sqrt(o.Add(o.Mul(a, a), o.Mul(b, b))))
    sigma = o.Clip(sigma, o.f(p.min_edge_sigma), o.f(p.radius / 3.0))
    sigma = o.Where(valid, sigma, o.f(float("nan")))

    # корзина ориентации нормали: сектора по |gy|/|gx|, как rint(θ/45°) mod 4
    agx, agy = o.Abs(gxs), o.Abs(gys)
    t1, t3 = math.tan(math.pi / 8), math.tan(3 * math.pi / 8)
    near0 = o.Less(agy, o.Mul(agx, o.f(t1)))
    near90 = o.Greater(agy, o.Mul(agx, o.f(t3)))
    same = o.Greater(o.Mul(gxs, gys), zero)
    diag = o.Where(same, g.const(np.uint8(1)), g.const(np.uint8(3)))
    bins = o.Where(near0, g.const(np.uint8(0)), o.Where(near90, g.const(np.uint8(2)), diag))
    g.output(sigma, "sigma", np.float32, ["n"])
    g.output(bins, "bins", np.uint8, ["n"])
    return g.model(metadata={"photoranker.kernel": "sharpness-measure"})


def kernel_digest() -> str:
    """Отпечаток исходника ядра — часть идентификатора «модели»."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def select_points(
    classes: npt.NDArray[np.uint8], p: KernelParams, tables: PixelTables | None = None
) -> tuple[npt.NDArray[np.int32], I64]:
    """Между проходами ядра: края гистерезисом по классам кандидатов, выборка точек —
    номера пикселей (по возрастанию) и их плитки."""
    h, w = classes.shape
    cand = np.flatnonzero(classes)
    flat = cand[connected(classes, cand)]
    keep, tiles = sample_edges(
        flat, h, w, p.tile, p.strip_rows, p.halo, p.samples_per_tile, tables=tables
    )
    return flat[keep].astype(np.int32), tiles[keep]


DENSE_OUT = ("noise", "min_contrast", "e1", "e2", "classes")
KEEP_ON_DEVICE = ("g1", "gx", "gy")


class SharpnessKernel:
    """«Модель» процесса моделей (бэкенд sharpness): два прохода ядра на кадр, между ними —
    выборка точек на процессоре; промежуточные массивы остаются на видеокарте. Графы строятся
    на размер кадра и карты, сессии запоминаются (кадров разного размера в съёмке немного)."""

    max_sessions = 6
    select_threads = 3  # выборка точек — ~0,1 с процессора на кадр 8 Мп

    def __init__(self, options: dict[str, Any]) -> None:
        from photoranker_models.runtime import resolve_device

        self.dev = resolve_device(str(options.get("device", "auto")))
        self.device = self.dev.name
        self.params = KernelParams(**options["params"])
        self.cpu_threads = int(options.get("cpu_threads", 0))
        self.model_id = f"sharpness-kernel@{kernel_digest()}"
        self.names: dict[int, str] = {}
        self._denses: dict[tuple[int, int, int, int], Any] = {}
        self._measures: dict[tuple[int, int], Any] = {}
        self._tables: dict[tuple[int, int], PixelTables] = {}

    def _session(self, cache: dict[Any, Any], key: Any, build: Any) -> Any:
        from photoranker_models.runtime import session

        if key not in cache:
            if len(cache) >= self.max_sessions:
                cache.pop(next(iter(cache)))
            cache[key] = session(build(), self.dev, cpu_threads=self.cpu_threads)
        return cache[key]

    def _pixel_tables(self, h: int, w: int) -> PixelTables:
        if (h, w) not in self._tables:
            if len(self._tables) >= 2:  # 8 Мп — 64 МБ на размер
                self._tables.pop(next(iter(self._tables)))
            p = self.params
            self._tables[(h, w)] = pixel_tables(h, w, p.tile, p.strip_rows, p.halo)
        return self._tables[(h, w)]

    def _dense(self, rgb: np.ndarray, h: int, w: int) -> dict[str, Any]:
        h0, w0 = rgb.shape[:2]
        p = self.params
        dense = self._session(self._denses, (h0, w0, h, w), lambda: dense_graph(h0, w0, h, w, p))
        bind = dense.io_binding()
        bind.bind_cpu_input("rgb", np.ascontiguousarray(rgb))
        for name in DENSE_OUT:
            bind.bind_output(name, "cpu")
        for name in KEEP_ON_DEVICE:
            bind.bind_output(name, self.dev.kind, self.dev.index)
        dense.run_with_iobinding(bind)
        return dict(zip((*DENSE_OUT, *KEEP_ON_DEVICE), bind.get_outputs(), strict=True))

    def _select(self, values: dict[str, Any], h: int, w: int) -> tuple[Any, I64]:
        return select_points(values["classes"].numpy(), self.params, self._pixel_tables(h, w))

    def _measure(
        self, values: dict[str, Any], points: Any, tiles: I64, h: int, w: int
    ) -> dict[str, Any]:
        p = self.params
        sigma = np.zeros(0, np.float32)
        bins = np.zeros(0, np.uint8)
        if points.size:
            measure = self._session(self._measures, (h, w), lambda: measure_graph(h, w, p))
            mb = measure.io_binding()
            for name in KEEP_ON_DEVICE:
                mb.bind_ortvalue_input(name, values[name])
            mb.bind_cpu_input("points", points)
            mb.bind_cpu_input("min_contrast", values["min_contrast"].numpy())
            mb.bind_output("sigma", "cpu")
            mb.bind_output("bins", "cpu")
            measure.run_with_iobinding(mb)
            sigma, bins = mb.copy_outputs_to_cpu()
        ok = np.isfinite(sigma)
        stats = tile_stats(
            tiles[ok], sigma[ok].astype(np.float64), bins[ok].astype(np.int64),
            (-(-h // p.tile), -(-w // p.tile)), n_bins=p.angle_bins, min_edges=p.min_edges,
            angle_quantile=p.angle_quantile, min_per_angle=p.min_per_angle,
        )  # fmt: skip
        return {
            "noise": float(values["noise"].numpy()),
            "e1": values["e1"].numpy().astype(np.float64),
            "e2": values["e2"].numpy().astype(np.float64),
            "edge_sigma": stats.edge_sigma,
            "sigma_by_angle": stats.sigma_by_angle,
            "count_by_angle": stats.count_by_angle,
        }

    def sharpness(self, rgb: np.ndarray, width: int, height: int) -> dict[str, Any]:
        return self.sharpness_batch([(rgb, width, height)])[0]

    def sharpness_batch(self, items: list[tuple[np.ndarray, int, int]]) -> list[dict[str, Any]]:
        """Кадры пачки (rgb, ширина карты, высота карты). Плотные проходы идут на видеокарте
        подряд, а выборка точек — в потоках процессора, пока видеокарта считает следующие кадры
        (ONNX Runtime, OpenCV и numpy отпускают GIL): время пачки ≈ большее из двух."""
        out: list[dict[str, Any]] = []
        with ThreadPoolExecutor(self.select_threads) as pool:
            queue: list[tuple[dict[str, Any], int, int, Any]] = []
            for rgb, w, h in items:
                values = self._dense(rgb, h, w)
                queue.append((values, h, w, pool.submit(self._select, values, h, w)))
                while queue and queue[0][3].done():
                    pv, ph, pw, fut = queue.pop(0)
                    points, tiles = fut.result()
                    out.append(self._measure(pv, points, tiles, ph, pw))
            for pv, ph, pw, fut in queue:
                points, tiles = fut.result()
                out.append(self._measure(pv, points, tiles, ph, pw))
        return out

    def describe(self) -> dict[str, Any]:
        return asdict(self.params)
