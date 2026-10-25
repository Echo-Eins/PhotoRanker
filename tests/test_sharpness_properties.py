"""Свойства карты резкости на реальных фотографиях."""

import math
from itertools import pairwise

import numpy as np
import pytest

from photoranker.analysis.sharpness import (
    SharpnessParams,
    compute_sharpness_map,
    frame_sharpness,
    region_sharpness,
)
from photoranker.domain.geometry import Box, BoxMask, Disk, Point
from tests.conftest import (
    REAL_PHOTOS,
    angle_error_deg,
    blur,
    disk_kernel,
    motion_kernel,
    real_luminance,
)

PARAMS = SharpnessParams(tile=32)  # снимки skimage маленькие (≈ 0,2 Мп)


def frame(lum: np.ndarray):
    return frame_sharpness(compute_sharpness_map(lum, PARAMS))


@pytest.mark.parametrize("name", REAL_PHOTOS)
def test_blur_monotonic(name: str) -> None:
    lum = real_luminance(name)
    results = [frame(lum if r == 0 else blur(lum, disk_kernel(r))) for r in (0, 1, 2, 3, 5)]
    ratios = [f.log_ratio for f in results]
    sigmas = [f.edge_sigma for f in results]
    assert all(a > b for a, b in pairwise(ratios)), ratios
    # σ краёв у сверхрезких (перешарпленных) кадров упирается в нижний предел прибора 0,3 px:
    # ореолы повышения резкости поднимают градиент сильнее перепада. Различать такие кадры —
    # задача спектрального показателя; σ обязана не убывать и строго расти с r = 2.
    assert all(a <= b for a, b in pairwise(sigmas)), sigmas
    assert all(a < b for a, b in pairwise(sigmas[2:])), sigmas
    assert sigmas[1] < sigmas[2], sigmas


@pytest.mark.parametrize("name", REAL_PHOTOS)
@pytest.mark.parametrize(("gain", "offset"), [(0.5, 0.0), (0.7, 0.15), (0.4, 0.5)])
def test_invariant_to_brightness_and_contrast(name: str, gain: float, offset: float) -> None:
    lum = real_luminance(name)
    a, b = frame(lum), frame((gain * lum + offset).astype(np.float32))
    assert b.log_ratio == pytest.approx(a.log_ratio, abs=0.1)
    assert b.edge_sigma == pytest.approx(a.edge_sigma, rel=0.06)


@pytest.mark.parametrize("name", REAL_PHOTOS)
def test_noise_does_not_masquerade_as_sharpness(name: str) -> None:
    rng = np.random.default_rng(2)
    lum = real_luminance(name)
    sharp = frame(lum)
    soft = blur(lum, disk_kernel(3))
    noisy_soft = frame((soft + rng.normal(0, 0.02, soft.shape)).astype(np.float32))
    assert noisy_soft.log_ratio < sharp.log_ratio - 0.5
    assert noisy_soft.edge_sigma > sharp.edge_sigma * 1.3


@pytest.mark.parametrize("name", REAL_PHOTOS)
def test_map_localizes_blur(name: str) -> None:
    """Размыта только правая половина. Сравнивается та же область до и после: справа
    резкость падает, слева не меняется; запросы маской и кругом справа тоже видят падение."""
    lum = real_luminance(name)
    h, w = lum.shape
    half = (w // 2) // PARAMS.tile * PARAMS.tile  # граница по плиткам
    mixed = lum.copy()
    mixed[:, half:] = blur(lum, disk_kernel(4))[:, half:]
    before = compute_sharpness_map(lum, PARAMS)
    after = compute_sharpness_map(mixed, PARAMS, noise_sigma=before.noise_sigma)
    left = Box(0, 0, half - PARAMS.tile, h)
    right = Box(half + PARAMS.tile, 0, w, h)
    r0, r1 = region_sharpness(before, right), region_sharpness(after, right)
    assert r1.log_ratio < r0.log_ratio - 0.5
    assert r1.edge_sigma > r0.edge_sigma * 1.3
    assert region_sharpness(after, left).log_ratio == pytest.approx(
        region_sharpness(before, left).log_ratio, abs=1e-6
    )
    mask = BoxMask(Box(half + PARAMS.tile, h * 0.2, w, h * 0.8), np.ones((4, 4), bool))
    assert region_sharpness(after, mask).log_ratio < region_sharpness(before, mask).log_ratio - 0.5
    disk = Disk(Point((half + w) / 2 + PARAMS.tile / 2, h / 2), min(h, w) / 5)
    assert region_sharpness(after, disk).log_ratio < region_sharpness(before, disk).log_ratio - 0.5


def test_rotation_consistency() -> None:
    """Повёрнутый на 90° кадр даёт повёрнутую карту: геометрия плиток и разностей согласована."""
    lum = real_luminance("astronaut")  # 512×512, плитки ложатся ровно
    # Шум оценивается по полосам строк; чтобы проверять именно геометрию, σ шума общая.
    m = compute_sharpness_map(lum, PARAMS, noise_sigma=0.008)
    r = compute_sharpness_map(np.ascontiguousarray(np.rot90(lum)), PARAMS, noise_sigma=0.008)
    np.testing.assert_allclose(
        np.rot90(m.log_ratio.astype(np.float64)),
        r.log_ratio.astype(np.float64),
        atol=0.02,
        equal_nan=True,
    )
    assert frame_sharpness(r).edge_sigma == pytest.approx(frame_sharpness(m).edge_sigma, rel=0.03)


# Направленный смаз проверяется так же, как его будут судить внутри серии: сравнением
# с тем же кадром без смаза. Смаз добавляет дисперсию краям вдоль своего направления и
# почти не добавляет поперёк; расфокус добавляет её во все стороны поровну.
# Замеры 2026-10-06 при двух способах прореживания краевых точек (сортировкой и хэшем):
# худшее «вдоль/поперёк» 2,4–3,3 при ℓ = 9 и 3,8–4,9 при ℓ = 15; разброс добавки при
# расфокусе r ≥ 3 — не больше 0,50 от средней (то есть максимум/минимум ≤ 1,7);
# направление — в пределах 12°. Пороги взяты с запасом на разброс выборки.
@pytest.mark.parametrize("name", REAL_PHOTOS)
@pytest.mark.parametrize(("length", "min_ratio"), [(9, 2.0), (15, 2.5)])
def test_motion_blur_adds_variance_along_motion(name: str, length: int, min_ratio: float) -> None:
    lum = real_luminance(name)
    before = frame(lum).directional
    assert before is not None
    for angle in (0, 30, 60, 90, 120, 150):
        after = frame(blur(lum, motion_kernel(length, angle))).directional
        assert after is not None
        assert angle_error_deg(after.angle, angle) <= 15, (angle, math.degrees(after.angle))
        t = math.radians(angle)
        along = after.sigma_at(t) ** 2 - before.sigma_at(t) ** 2
        across = after.sigma_at(t + math.pi / 2) ** 2 - before.sigma_at(t + math.pi / 2) ** 2
        assert along >= min_ratio * max(across, 0.1), (angle, along, across)
        # смаз гасит перепады вдоль движения: краёв там меньше, чем поперёк (пряди и ткань,
        # уширяющие края одной ориентации, наоборот добавляют их — findings.motion_blur)
        assert after.edge_balance is not None and after.edge_balance < 1.0, (angle, after)


@pytest.mark.parametrize("name", REAL_PHOTOS)
@pytest.mark.parametrize("radius", [3, 5])
def test_defocus_adds_variance_evenly(name: str, radius: int) -> None:
    lum = real_luminance(name)
    before = frame(lum).directional
    after = frame(blur(lum, disk_kernel(radius))).directional
    assert before is not None and after is not None
    added = [
        after.sigma_at(math.radians(a)) ** 2 - before.sigma_at(math.radians(a)) ** 2
        for a in range(0, 180, 15)
    ]
    assert min(added) > 0
    assert (max(added) - min(added)) / np.mean(added) <= 0.6, added
