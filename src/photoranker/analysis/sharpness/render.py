"""Наглядная карта резкости поверх снимка: для отладки и для проверки на своих фото."""

from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt

from photoranker.domain.sharpness import SharpnessMap

type Measure = Literal["edge_sigma", "log_ratio", "confidence", "directional"]

# Зелёный — хорошо (резко, уверенно), жёлтый — середина, красный — плохо.
_STOPS = np.array([[46, 160, 67], [242, 201, 76], [214, 48, 49]], dtype=np.float64)
_LUT = np.stack(
    [np.interp(np.linspace(0, 1, 256), [0.0, 0.5, 1.0], _STOPS[:, ch]) for ch in range(3)], axis=1
).astype(np.uint8)


def _badness(
    m: SharpnessMap, measure: Measure
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Величина плитки в шкале «0 — хорошо, 1 — плохо» и непрозрачность наложения."""
    conf = m.confidence.astype(np.float64)
    match measure:
        case "edge_sigma":
            v = m.edge_sigma.astype(np.float64)
            # σ ≤ 0,8 px — резко, ≥ 3 px — заметно мягко на полном разрешении.
            bad = (v - 0.8) / (3.0 - 0.8)
            alpha = np.where(np.isfinite(v), 0.6, 0.0)
        case "log_ratio":
            v = m.log_ratio.astype(np.float64)
            finite = v[np.isfinite(v) & (conf > 0.3)]
            hi = np.percentile(finite, 95) if finite.size else 0.0
            bad = (hi - v) / 3.0  # 3 единицы log₂ ниже лучших плиток кадра — уже плохо
            alpha = 0.6 * conf
        case "confidence":
            bad = 1.0 - conf
            alpha = np.full_like(conf, 0.6)
        case "directional":
            # Добавка к σ² вдоль самой широкой ориентации против самой узкой: 0 — изотропно,
            # ≥ 4 px² — уширение, как от смаза на 5–6 пикселей.
            s2 = m.edge_sigma_by_angle.astype(np.float64) ** 2
            valid = np.isfinite(s2)
            widest = np.where(valid, s2, -np.inf).max(axis=-1)
            narrowest = np.where(valid, s2, np.inf).min(axis=-1)
            spread = np.where(valid.sum(axis=-1) >= 2, widest - narrowest, np.nan)
            bad = spread / 4.0
            alpha = np.where(np.isfinite(spread), 0.6, 0.0)
    bad = np.clip(np.nan_to_num(bad, nan=0.0), 0.0, 1.0)
    return bad, np.clip(alpha, 0.0, 1.0)


def tile_rgba(m: SharpnessMap, measure: Measure = "log_ratio") -> npt.NDArray[np.uint8]:
    """Цвет и непрозрачность каждой плитки карты, (строки, столбцы, 4) RGBA — то же, что
    рисует render_overlay, но без снимка: для наложения в браузере, плитка — пиксель."""
    bad, alpha = _badness(m, measure)
    rgba = np.empty((*bad.shape, 4), np.uint8)
    rgba[..., :3] = _LUT[np.rint(bad * 255).astype(np.int64)]
    rgba[..., 3] = np.rint(alpha * 255).astype(np.uint8)
    return rgba


def render_overlay(
    rgb: npt.NDArray[np.uint8],
    m: SharpnessMap,
    *,
    measure: Measure = "edge_sigma",
    max_side: int = 1600,
) -> npt.NDArray[np.uint8]:
    """Снимок (канонический кадр), уменьшенный до max_side, с плитками карты, окрашенными по
    выбранной величине. Карта может быть в другом разрешении и покрывать часть кадра."""
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    out_w, out_h = max(1, round(w * scale)), max(1, round(h * scale))
    base = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA).astype(np.float64)
    bad, alpha = _badness(m, measure)
    colors = _LUT[np.rint(bad * 255).astype(np.int64)].astype(np.float64)
    # Центр пикселя наложения → канонический кадр → пиксели карты → номер плитки.
    rows, cols = m.grid
    win = m.window
    map_x = ((np.arange(out_w) + 0.5) / scale - win.x0) * (m.size.width / win.width)
    map_y = ((np.arange(out_h) + 0.5) / scale - win.y0) * (m.size.height / win.height)
    col = np.floor(map_x / m.tile).astype(np.int64)
    row = np.floor(map_y / m.tile).astype(np.int64)
    inside = ((row >= 0) & (row < rows))[:, None] & ((col >= 0) & (col < cols))[None, :]
    rr = np.clip(row, 0, rows - 1)[:, None]
    cc = np.clip(col, 0, cols - 1)[None, :]
    color_img = colors[rr, cc]
    alpha_img = np.where(inside, alpha[rr, cc], 0.0)[..., None]
    blended = base * (1 - alpha_img) + color_img * alpha_img
    out: npt.NDArray[np.uint8] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return out
