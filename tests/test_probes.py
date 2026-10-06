"""Пробы лиц в полном разрешении и шум полного разрешения полосами."""

from dataclasses import dataclass

import cv2
import numpy as np
import pytest

from photoranker.analysis.sharpness import SharpnessParams
from photoranker.analysis.sharpness.maps import frame_map, probe_map
from photoranker.analysis.sharpness.noise import estimate_noise_sigma, estimate_noise_sigma_rgb
from photoranker.analysis.sharpness.query import region_sharpness
from photoranker.domain.geometry import Box, Size
from photoranker.domain.subjects import Face, Faces
from photoranker.imaging.decode import luminance
from photoranker.pipeline.roles import FACES
from photoranker.stages.probes import FaceProbeStage
from tests.conftest import real_rgb


def noisy(name: str, size: tuple[int, int], sigma: float = 4.0) -> np.ndarray:
    rgb = cv2.resize(real_rgb(name), size, interpolation=cv2.INTER_CUBIC).astype(np.float64)
    rgb += np.random.default_rng(0).normal(0, sigma, rgb.shape)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def test_noise_from_rgb_equals_noise_from_luminance() -> None:
    """По RGB полосами — бит в бит то же, что по полной яркости (с прореживанием полос)."""
    rgb = noisy("chelsea", (2400, 1600))
    for max_pixels in (6_000_000, 1_000_000):
        a = estimate_noise_sigma(luminance(rgb), max_pixels=max_pixels)
        assert estimate_noise_sigma_rgb(rgb, max_pixels=max_pixels) == a


def test_probe_resolution_cap() -> None:
    rgb = noisy("coffee", (1800, 1200))
    window = Box(100.5, 50.2, 1500.0, 1150.0)
    full = probe_map(rgb, window, SharpnessParams(tile=32), noise_sigma=0.01)
    assert (full.size.width, full.size.height) == (1400, 1100)  # рамка до целых пикселей
    assert full.noise_sigma == 0.01 and full.window == Box(100, 50, 1500, 1150)
    capped = probe_map(rgb, window, SharpnessParams(tile=32), noise_sigma=0.01, max_megapixels=0.5)
    assert capped.size.area <= 0.5e6 and capped.window == full.window
    # уменьшенная проба — шум по ней самой, а не по полному разрешению
    assert capped.noise_sigma != 0.01 and capped.noise_sigma > 0


@dataclass
class Record:
    size: Size


class Ctx:
    def __init__(self, rgb: np.ndarray, faces: Faces) -> None:
        self._rgb, self._faces = rgb, faces
        self.record = Record(Size(rgb.shape[1], rgb.shape[0]))
        self.decoded = 0

    def rgb(self) -> np.ndarray:
        self.decoded += 1
        return self._rgb

    def require(self, role: object) -> Faces:
        assert role is FACES
        return self._faces


def face_at(box: Box) -> Face:
    return Face(box, 0.9, None, None, None)


def test_probe_stage_windows_tiles_and_skips() -> None:
    rgb = noisy("astronaut", (1600, 1600))
    small, mid, edge = Box(10, 10, 30, 34), Box(600, 300, 900, 660), Box(1500, 0, 1600, 120)
    ctx = Ctx(rgb, Faces("f", (face_at(small), face_at(mid), face_at(edge))))
    out = FaceProbeStage().run(ctx)  # type: ignore[arg-type]
    assert out.items[0] is None  # мельче 32 px
    probe = out.items[1]
    assert probe is not None
    # рамка лица ×1,5; плитка — 360 / 12 = 30 px
    assert probe.window == Box(525, 210, 975, 750) and probe.tile == 30
    assert out.noise_sigma is not None and probe.noise_sigma == out.noise_sigma
    edge_probe = out.items[2]
    assert edge_probe is not None and edge_probe.window.x1 == 1600 and edge_probe.window.y0 == 0
    assert edge_probe.tile == 16  # мельче — не бывает


def test_no_faces_no_decoding() -> None:
    ctx = Ctx(np.zeros((10, 10, 3), np.uint8), Faces("f", ()))
    out = FaceProbeStage().run(ctx)  # type: ignore[arg-type]
    assert out.items == () and out.noise_sigma is None and ctx.decoded == 0


def test_tile_rule() -> None:
    stage = FaceProbeStage()
    assert [stage.tile_for(px) for px in (100, 240, 360, 2000)] == [16, 20, 30, 64]


@pytest.mark.parametrize(
    ("name", "box"),
    [
        ("astronaut", Box(150, 40, 310, 210)),
        ("chelsea", Box(120, 40, 360, 280)),
        ("camera", Box(160, 40, 360, 240)),
        ("coffee", Box(171, 17, 412, 310)),
    ],
)
def test_probe_sees_slight_softness_the_frame_map_misses(name: str, box: Box) -> None:
    """Лёгкое размытие только области (σ 0,7 px полного разрешения) на реальном снимке в
    родном разрешении: карта кадра в разрешении 0,34 от полного (как 8 Мп для 68-Мп кадра)
    почти его не видит, проба — видит явно. Замер 2026-10-07 на этих снимках: σ краёв —
    карта +3…9 %, проба +28…34 %; log_ratio — карта −0,1…−0,25, проба −1,7…−2,0. На
    реальном 20-Мп снимке с лицом 990 px — карта +4 %, проба +64 %."""
    rgb = real_rgb(name)
    if rgb.ndim == 2:
        rgb = np.dstack([rgb] * 3)
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box.pixel_bounds(Size(w, h))
    soft = rgb.copy()
    soft[y0:y1, x0:x1] = cv2.GaussianBlur(rgb[y0:y1, x0:x1], (0, 0), 0.7)
    params = SharpnessParams(tile=16)

    def measure(img: np.ndarray) -> tuple[float, float, float, float]:
        frame = region_sharpness(frame_map(img, params, w * h / 1e6 * 8 / 68), box)
        noise = estimate_noise_sigma_rgb(img)
        probe = region_sharpness(probe_map(img, box, params, noise_sigma=noise), box)
        values = (frame.edge_sigma, probe.edge_sigma, frame.log_ratio, probe.log_ratio)
        assert all(v is not None for v in values)
        return values  # type: ignore[return-value]

    before, after = measure(rgb), measure(soft)
    frame_sigma, probe_sigma = after[0] / before[0] - 1, after[1] / before[1] - 1
    frame_drop, probe_drop = before[2] - after[2], before[3] - after[3]
    assert probe_sigma > 0.2 and probe_sigma > 3 * frame_sigma, (frame_sigma, probe_sigma)
    assert probe_drop > 1.2 and probe_drop > 4 * frame_drop, (frame_drop, probe_drop)
