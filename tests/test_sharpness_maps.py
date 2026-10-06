"""Карта кадра в заданном разрешении и пробы в полном разрешении."""

import math

import cv2
import numpy as np
import pytest

from photoranker.analysis.sharpness import (
    SharpnessParams,
    analysis_size,
    compute_sharpness_map,
    frame_map,
    frame_sharpness,
    probe_map,
    region_sharpness,
)
from photoranker.domain.geometry import Box, Size
from photoranker.imaging.decode import luminance, reduced_luminance
from photoranker.pipeline.pipeline import Pipeline
from photoranker.stages.sharpness import SharpnessMapStage
from tests.conftest import REAL_PHOTOS, blur, disk_kernel, real_rgb

PARAMS = SharpnessParams(tile=32)


@pytest.mark.parametrize("mp", [1e-4, 0.001, 0.3, 2.5, 8.0, 24.0, 61.0, 68.0, 1000.0])
def test_analysis_size_accepts_any_positive_number(mp: float) -> None:
    for frame in (Size(9504, 6336), Size(6000, 4000), Size(4000, 6000), Size(640, 427)):
        size = analysis_size(frame, mp)
        assert size.area <= max(mp * 1e6, 1) or size == Size(1, 1)
        assert size.width <= frame.width and size.height <= frame.height  # не увеличивает
        if frame.area <= mp * 1e6:
            assert size == frame
        elif size.width > 20 and size.height > 20:
            assert size.width / size.height == pytest.approx(frame.width / frame.height, rel=0.05)
    assert analysis_size(Size(6000, 4000), None) == Size(6000, 4000)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_invalid_resolution_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        analysis_size(Size(100, 100), bad)
    with pytest.raises(ValueError):
        SharpnessMapStage(max_megapixels=bad)


@pytest.mark.parametrize(("w", "h"), [(347, 231), (600, 133), (123, 400), (12, 8)])
def test_reduced_luminance_matches_full(w: int, h: int) -> None:
    """Полосами, без float-копии кадра — то же, что INTER_AREA по всему кадру: бит в бит при
    обычных коэффициентах, до округления float32 при уменьшении в десятки раз (12×8 из 600×400)."""
    rgb = real_rgb("coffee")
    expected = cv2.resize(luminance(rgb), (w, h), interpolation=cv2.INTER_AREA)
    for strip in (37, 64, 512):
        got = reduced_luminance(rgb, Size(w, h), strip_rows=strip)
        if w >= 100:
            np.testing.assert_array_equal(got, expected)
        else:
            np.testing.assert_allclose(got, expected, rtol=1e-5)


def test_frame_map_is_the_algorithm_on_the_reduced_image() -> None:
    rgb = real_rgb("chelsea")
    full = frame_map(rgb, PARAMS, None)
    assert full == compute_sharpness_map(luminance(rgb), PARAMS)
    size = analysis_size(Size(rgb.shape[1], rgb.shape[0]), 0.05)
    reduced = frame_map(rgb, PARAMS, 0.05)
    lum = cv2.resize(luminance(rgb), (size.width, size.height), interpolation=cv2.INTER_AREA)
    direct = compute_sharpness_map(lum, PARAMS)
    assert reduced.size == size and reduced.frame == Size(451, 300)
    np.testing.assert_array_equal(reduced.log_ratio, direct.log_ratio)
    np.testing.assert_array_equal(reduced.edge_sigma, direct.edge_sigma)


@pytest.mark.parametrize("mp", [1e-4, 0.01, 0.07, None])
def test_tile_boxes_cover_canonical_frame(mp: float | None) -> None:
    rgb = real_rgb("coffee")
    m = frame_map(rgb, PARAMS, mp)
    boxes = m.tile_boxes()
    assert boxes[:, 0].min() == 0 and boxes[:, 1].min() == 0
    assert boxes[:, 2].max() == pytest.approx(600) and boxes[:, 3].max() == pytest.approx(400)
    assert np.sum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) == pytest.approx(
        600 * 400
    )
    assert frame_sharpness(m).support >= 0  # запрос работает на любой сетке, даже 1×1


@pytest.mark.parametrize("name", REAL_PHOTOS)
def test_reduced_map_localizes_in_canonical_coordinates(name: str) -> None:
    """Кадр увеличен в 3 раза (как снимок камеры с бо́льшим числом мегапикселей), правая
    половина размыта в полном разрешении; карта считается в исходном размере. Сравнивается
    та же область до и после: справа резкость падает, слева не меняется (размытие не
    «протекает» через границу)."""
    rgb = real_rgb(name)
    h, w = rgb.shape[:2]
    big = cv2.resize(rgb, (3 * w, 3 * h), interpolation=cv2.INTER_CUBIC)
    soft = np.stack(
        [blur(big[..., c].astype(np.float32), disk_kernel(9)) for c in range(3)], axis=-1
    )
    half = 3 * w // 2
    mixed = big.copy()
    mixed[:, half:] = np.clip(soft[:, half:], 0, 255).astype(np.uint8)
    before = frame_map(big, PARAMS, w * h / 1e6)
    # σ шума общая для кадра: размытая половина её снижает. Чтобы проверять именно
    # геометрию, обе карты считаются с одной σ.
    after = frame_map(mixed, PARAMS, w * h / 1e6, noise_sigma=before.noise_sigma)
    assert after.scale == pytest.approx(1 / 3, rel=0.02)
    margin = 3 * PARAMS.tile * 3  # три плитки карты в пикселях большого кадра
    left, right = Box(0, 0, half - margin, 3 * h), Box(half + margin, 0, 3 * w, 3 * h)
    r0, r1 = region_sharpness(before, right), region_sharpness(after, right)
    l0, l1 = region_sharpness(before, left), region_sharpness(after, left)
    # Размытия складываются в квадратуре: диск r = 9 при уменьшении в 3 раза добавляет
    # дисперсию r²/4 = 2,25 px² карты. Замер 2026-10-06: добавка 1,25–2,26 px² (у уже мягкой
    # области и у краёв на нижнем пределе прибора — меньше), падение log_ratio 2,5–3,1.
    assert r1.log_ratio < r0.log_ratio - 2.0
    assert r1.edge_sigma**2 - r0.edge_sigma**2 > 1.0
    assert l1.log_ratio == pytest.approx(l0.log_ratio, abs=1e-6)
    assert l1.edge_sigma == pytest.approx(l0.edge_sigma, rel=1e-6)


@pytest.mark.parametrize("name", ["astronaut", "coffee"])
def test_reduced_map_keeps_blur_order(name: str) -> None:
    """Размытие в полном разрешении 3× кадра видно и на карте исходного размера."""
    rgb = real_rgb(name)
    h, w = rgb.shape[:2]
    big = cv2.resize(rgb, (3 * w, 3 * h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    ratios, sigmas = [], []
    for r in (0, 3, 6, 12):
        img = big if r == 0 else np.stack([blur(big[..., c], disk_kernel(r)) for c in range(3)], -1)
        f = frame_sharpness(frame_map(np.clip(img, 0, 255).astype(np.uint8), PARAMS, w * h / 1e6))
        ratios.append(f.log_ratio)
        sigmas.append(f.edge_sigma)
    assert ratios == sorted(ratios, reverse=True) and len(set(ratios)) == len(ratios), ratios
    assert sigmas[1:] == sorted(sigmas[1:]) and sigmas[-1] > sigmas[0], sigmas


def test_probe_map_is_full_resolution_crop() -> None:
    rgb = real_rgb("astronaut")
    window = Box(100.4, 60.0, 300.0, 251.7)  # расширяется до целых пикселей
    probe = probe_map(rgb, window, SharpnessParams(tile=16), noise_sigma=0.008)
    assert probe.window == Box(100, 60, 300, 252) and probe.scale == 1.0
    assert probe.frame == Size(512, 512) and probe.size == Size(200, 192)
    direct = compute_sharpness_map(
        luminance(rgb[60:252, 100:300]), SharpnessParams(tile=16), noise_sigma=0.008
    )
    np.testing.assert_array_equal(probe.log_ratio, direct.log_ratio)
    boxes = probe.tile_boxes()
    assert boxes[:, 0].min() == 100 and boxes[:, 2].max() == 300
    assert boxes[:, 1].min() == 60 and boxes[:, 3].max() == 252
    # Область вне окна пробы не покрыта ни одной плиткой.
    assert region_sharpness(probe, Box(0, 0, 90, 50)).support == 0
    with pytest.raises(ValueError):
        probe_map(rgb, Box(600, 600, 700, 700), PARAMS)


def test_resolution_is_part_of_the_fingerprint() -> None:
    fp = {
        mp: Pipeline((SharpnessMapStage(max_megapixels=mp),)).fingerprint("sharpness_map")
        for mp in (8.0, 8.5, 24.0, None)
    }
    assert len(set(fp.values())) == 4
