"""Калибровка измерительных приборов на эталонах с известным ответом.

Это не данные для оценки качества системы: здесь проверяется, что прибор меряет то,
что заявлено, с известной погрешностью — как проверяют линейку по эталонному метру.
"""

import math

import cv2
import numpy as np
import pytest

from photoranker.analysis.sharpness import SharpnessParams, compute_sharpness_map
from photoranker.analysis.sharpness.compute import (
    band_noise_gains,
    central_differences,
    tile_means,
)
from photoranker.analysis.sharpness.edges import erfinv
from photoranker.analysis.sharpness.noise import estimate_noise_sigma
from photoranker.analysis.sharpness.query import weighted_quantile
from tests.conftest import REAL_PHOTOS, real_luminance

_ERF = np.vectorize(math.erf)


def gaussian_step(sigma: float, theta: float, phase: float, size: int = 160) -> np.ndarray:
    """Ступенька высоты 0,5, размытая гауссианой σ, нормаль под углом θ, центр сдвинут на phase
    пикселя относительно сетки; значения — в центрах пикселей."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    c = size / 2 + phase
    d = (xx - c) * math.cos(theta) + (yy - c) * math.sin(theta)
    return (0.25 + 0.25 * (1 + _ERF(d / (sigma * math.sqrt(2))))).astype(np.float32)


# Допуски — по калибровке 2026-10-06: при σ = 0,7 сдвиг центра края между пикселями
# заметен даже после уточнения пика, дальше погрешность быстро падает.
TOLERANCE = {0.7: 0.12, 1.0: 0.05, 1.5: 0.02, 2.0: 0.02, 3.0: 0.02, 4.0: 0.02}


@pytest.mark.parametrize("sigma", sorted(TOLERANCE))
def test_edge_sigma_on_gaussian_steps(sigma: float) -> None:
    params = SharpnessParams(tile=32, min_edges=4)
    for theta_deg in (0, 15, 30, 45, 70):
        estimates = []
        for phase in (0.0, 0.25, 0.5, 0.75):
            img = gaussian_step(sigma, math.radians(theta_deg), phase)
            m = compute_sharpness_map(img, params, noise_sigma=0.0)
            v = m.edge_sigma.astype(np.float64)
            estimates.append(float(np.median(v[np.isfinite(v)])))
        rel = float(np.median(estimates)) / sigma - 1
        assert abs(rel) <= TOLERANCE[sigma], f"σ={sigma}, θ={theta_deg}°: ошибка {rel:+.1%}"


def test_edge_sigma_with_noise() -> None:
    rng = np.random.default_rng(7)
    params = SharpnessParams(tile=32, min_edges=4)
    for sigma in (1.0, 2.0, 3.0):
        img = gaussian_step(sigma, math.radians(20), 0.3)
        noisy = (img + rng.normal(0, 0.01, img.shape)).astype(np.float32)
        m = compute_sharpness_map(noisy, params)
        v = m.edge_sigma.astype(np.float64)
        rel = float(np.median(v[np.isfinite(v)])) / sigma - 1
        assert abs(rel) <= 0.08, f"σ={sigma}: ошибка {rel:+.1%} при шуме 0,01 (контраст 50:1)"


def test_band_noise_gains_match_white_noise() -> None:
    """‖h‖² из импульсного отклика против прямого измерения энергии отфильтрованного шума."""
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 1.0, (1024, 1024)).astype(np.float32)
    g1 = cv2.GaussianBlur(noise, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(noise, (0, 0), 2.0)
    gain1, gain2 = band_noise_gains(1.0, 2.0)
    assert np.mean((noise - g1) ** 2) == pytest.approx(gain1, rel=0.01)
    assert np.mean((g1 - g2) ** 2) == pytest.approx(gain2, rel=0.02)


def test_noise_estimate_exact_on_white_noise() -> None:
    rng = np.random.default_rng(5)
    for sigma in (0.005, 0.01, 0.03):
        img = (0.5 + rng.normal(0, sigma, (512, 512))).astype(np.float32)
        assert estimate_noise_sigma(img) == pytest.approx(sigma, rel=0.05)


@pytest.mark.parametrize("name", REAL_PHOTOS)
def test_noise_estimate_tracks_added_noise_on_real_photos(name: str) -> None:
    """На текстурных кадрах оценка завышается (текстура похожа на шум), но рост σ при добавлении
    известного шума отслеживается: по калибровке 2026-10-06 расхождение не больше +18 %."""
    rng = np.random.default_rng(11)
    lum = real_luminance(name)
    base = estimate_noise_sigma(lum)
    for added in (0.005, 0.01, 0.02):
        noisy = (lum + rng.normal(0, added, lum.shape)).astype(np.float32)
        expected = math.hypot(base, added)
        assert estimate_noise_sigma(noisy) == pytest.approx(expected, rel=0.25)


def test_erfinv_inverts_erf() -> None:
    z = np.linspace(0, 3.5, 50)
    np.testing.assert_allclose(erfinv(_ERF(z)), z, atol=1e-3)


def test_weighted_quantile() -> None:
    assert weighted_quantile([1, 2, 3], [1, 1, 1], 0.5) == pytest.approx(2.0)
    assert weighted_quantile([1, 2, 3], [0, 0, 5], 0.1) == pytest.approx(3.0)
    assert weighted_quantile([np.nan, 5.0], [1, 1], 0.5) == pytest.approx(5.0)
    assert weighted_quantile([np.nan], [1], 0.5) is None
    assert weighted_quantile([1.0, 2.0], [0, 0], 0.5) is None


@pytest.mark.parametrize(
    ("h", "w", "tile"), [(128, 96, 32), (130, 101, 32), (31, 70, 32), (200, 64, 64)]
)
def test_tile_means_match_numpy_reference(h: int, w: int, tile: int) -> None:
    rng = np.random.default_rng(h * w)
    arr = rng.random((h, w)).astype(np.float32)
    got = tile_means(arr, tile)
    rows, cols = -(-h // tile), -(-w // tile)
    expected = np.array(
        [
            [
                arr[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile].mean(dtype=np.float64)
                for c in range(cols)
            ]
            for r in range(rows)
        ]
    )
    np.testing.assert_allclose(got, expected, rtol=1e-5)


def test_central_differences_definition() -> None:
    rng = np.random.default_rng(0)
    img = rng.random((37, 53)).astype(np.float32)
    gx, gy = central_differences(img)
    ex = np.zeros_like(img)
    ex[:, 1:-1] = (img[:, 2:] - img[:, :-2]) * 0.5
    ey = np.zeros_like(img)
    ey[1:-1] = (img[2:] - img[:-2]) * 0.5
    np.testing.assert_allclose(gx, ex, atol=1e-7)
    np.testing.assert_allclose(gy, ey, atol=1e-7)
