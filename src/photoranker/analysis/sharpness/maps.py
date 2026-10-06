"""Карта кадра в заданном разрешении и пробы в полном разрешении.

Карта всего кадра считается в разрешении не больше max_megapixels: так время не растёт
с числом мегапикселей камеры (68 Мп обходится как 8 Мп), а кадры разных камер измеряются
на одном масштабе — «резкость при одинаковом размере просмотра». Различия, видимые только
на 100 % (чуть мягкий глаз на 60-Мп кадре), меряют пробы: тот же алгоритм на кропе
цели фокуса в полном разрешении, с мелкими плитками.
"""

from photoranker.analysis.sharpness.compute import compute_sharpness_map
from photoranker.analysis.sharpness.params import SharpnessParams
from photoranker.domain.geometry import Box, Size
from photoranker.domain.sharpness import SharpnessMap
from photoranker.imaging.decode import RGB8, luminance, reduced_luminance

DEFAULT_MAX_MEGAPIXELS = 8.0


def analysis_size(frame: Size, max_megapixels: float | None) -> Size:
    """Размер, в котором считается карта кадра. None — полное разрешение; любое
    положительное число мегапикселей допустимо; кадр не увеличивается."""
    if max_megapixels is None:
        return frame
    return frame.fit_area(max_megapixels * 1e6)


def frame_map(
    rgb: RGB8,
    params: SharpnessParams = SharpnessParams(),
    max_megapixels: float | None = DEFAULT_MAX_MEGAPIXELS,
    *,
    noise_sigma: float | None = None,
) -> SharpnessMap:
    """Карта всего канонического кадра rgb в разрешении не больше max_megapixels.
    noise_sigma — σ шума в разрешении карты; по умолчанию оценивается по самой карте."""
    frame = Size(rgb.shape[1], rgb.shape[0])
    size = analysis_size(frame, max_megapixels)
    lum = reduced_luminance(rgb, size)
    return compute_sharpness_map(
        lum, params, noise_sigma=noise_sigma, frame=frame, window=frame.frame()
    )


def probe_map(
    rgb: RGB8,
    window: Box,
    params: SharpnessParams,
    *,
    noise_sigma: float | None = None,
    max_megapixels: float | None = None,
) -> SharpnessMap:
    """Карта рамки window канонического кадра в полном разрешении.

    Рамка расширяется до целых пикселей. noise_sigma — шум в полном разрешении: у маленького
    кропа своя оценка ненадёжна. max_megapixels ограничивает разрешение пробы: рамка
    крупнее считается уменьшенной по площади, и тогда шум оценивается по самой пробе —
    она большая, оценка надёжна, а шум полного разрешения в другое разрешение не
    пересчитать (у реального шума камеры есть корреляция)."""
    frame = Size(rgb.shape[1], rgb.shape[0])
    x0, y0, x1, y1 = window.pixel_bounds(frame)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"рамка пробы {window} не пересекается с кадром {frame}")
    crop = rgb[y0:y1, x0:x1]
    full = Size(x1 - x0, y1 - y0)
    size = analysis_size(full, max_megapixels)
    if size == full:
        lum = luminance(crop)
    else:
        lum = reduced_luminance(crop, size)
        noise_sigma = None
    return compute_sharpness_map(
        lum,
        params,
        noise_sigma=noise_sigma,
        frame=frame,
        window=Box(float(x0), float(y0), float(x1), float(y1)),
    )
