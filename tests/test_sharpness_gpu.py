"""Карта резкости ядром для видеокарты (photoranker_models.sharpness) — та же карта, что у
процессорного исполнения: края — до пикселя, плитки — до округления float32. Ядро здесь
исполняется ONNX Runtime на процессоре (CPUExecutionProvider): граф тот же, что на видеокарте."""

from dataclasses import asdict

import cv2
import numpy as np
import onnxruntime as ort
import pytest

from photoranker.analysis.sharpness import SharpnessParams, frame_map
from photoranker.analysis.sharpness.compute import (
    _edge_thresholds,
    central_differences,
    kernel_params,
    map_from_kernel,
)
from photoranker.analysis.sharpness.maps import analysis_size
from photoranker.analysis.sharpness.noise import estimate_noise_sigma
from photoranker.domain.geometry import Size
from photoranker.imaging.decode import reduced_luminance
from photoranker_models.graph import Graph
from photoranker_models.sharpness import (
    SharpnessKernel,
    area_table,
    dense_graph,
    hysteresis,
    pixel_tables,
    sample_edges,
)
from tests.conftest import REAL_PHOTOS, real_rgb

PARAMS = SharpnessParams(tile=32)


def kernel() -> SharpnessKernel:
    return SharpnessKernel({"device": "cpu", "params": asdict(kernel_params(PARAMS))})


def frame_of(name: str, scale: float = 1.5) -> np.ndarray:
    """Снимок, увеличенный в scale раз: карта считается уменьшенной, как у камер."""
    rgb = real_rgb(name)
    return cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


@pytest.mark.parametrize("name", REAL_PHOTOS)
def test_kernel_map_equals_cpu_map(name: str) -> None:
    rgb = frame_of(name)
    frame = Size(rgb.shape[1], rgb.shape[0])
    mp = frame.width * frame.height / 1e6 * 0.7  # карта — 70 % площади кадра
    size = analysis_size(frame, mp)
    cpu = frame_map(rgb, PARAMS, mp)
    gpu = map_from_kernel(kernel().sharpness(rgb, size.width, size.height), PARAMS, frame, size)
    assert gpu.size == cpu.size and gpu.noise_sigma == pytest.approx(cpu.noise_sigma, rel=1e-4)
    for field in ("edge_sigma", "edge_sigma_by_angle"):
        a = getattr(gpu, field).astype(np.float64)
        b = getattr(cpu, field).astype(np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b)), field
        ok = ~np.isnan(a)
        off = np.abs(a[ok] - b[ok]) > 1e-3 * np.abs(b[ok])
        assert off.mean() <= 0.01, (field, off.sum())  # единицы плиток из тысяч — float32
    counts = np.abs(gpu.edge_count_by_angle.astype(int) - cpu.edge_count_by_angle.astype(int))
    # точка на границе годности или корзины (float32 против float64, другая сборка OpenCV)
    assert counts.max() <= 2 and (counts > 0).mean() <= 0.01
    lr_a, lr_b = gpu.log_ratio.astype(np.float64), cpu.log_ratio.astype(np.float64)
    assert np.array_equal(np.isnan(lr_a), np.isnan(lr_b))
    np.testing.assert_allclose(lr_a[~np.isnan(lr_a)], lr_b[~np.isnan(lr_b)], atol=0.02)


@pytest.mark.parametrize("name", ["astronaut", "coffee"])
def test_kernel_edges_are_canny(name: str) -> None:
    """Подавление немаксимумов ядра (целочисленно, как cv2.Canny) и гистерезис по
    компонентам связности дают ровно края cv2.Canny по тем же производным."""
    rgb = frame_of(name)
    frame = Size(rgb.shape[1], rgb.shape[0])
    size = analysis_size(frame, frame.width * frame.height / 1e6 * 0.7)
    lum = reduced_luminance(rgb, size)
    _, low, high = _edge_thresholds(estimate_noise_sigma(lum), PARAMS)
    gx, gy = central_differences(lum)
    dx = (gx * 16384).astype(np.int16)
    dy = (gy * 16384).astype(np.int16)
    canny = cv2.Canny(dx, dy, low, high, L2gradient=True) > 0
    graph = dense_graph(rgb.shape[0], rgb.shape[1], size.height, size.width, kernel_params(PARAMS))
    session = ort.InferenceSession(graph, providers=["CPUExecutionProvider"])
    (classes,) = session.run(["classes"], {"rgb": rgb})
    edges = hysteresis(classes)
    assert canny.sum() > 1000
    assert int((edges != canny).sum()) <= 2  # единичные пиксели — округление яркости


@pytest.mark.parametrize(("src", "dst"), [(4000, 3265), (3000, 2449), (101, 37), (64, 64 // 3)])
def test_area_table_is_opencv_inter_area(src: int, dst: int) -> None:
    rng = np.random.default_rng(src)
    row = rng.random((3, src)).astype(np.float32)
    idx, w = area_table(src, dst)
    ours = (row[:, idx] * w).sum(axis=2)
    ref = cv2.resize(row, (dst, 3), interpolation=cv2.INTER_AREA)
    np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-6)


def test_sampling_with_and_without_tables() -> None:
    rng = np.random.default_rng(1)
    h, w = 300, 410
    flat = np.flatnonzero(rng.random(h * w) < 0.2)
    plain = sample_edges(flat, h, w, 32, 256, 20, 16)
    tabled = sample_edges(flat, h, w, 32, 256, 20, 16, tables=pixel_tables(h, w, 32, 256, 20))
    np.testing.assert_array_equal(plain[0], tabled[0])
    np.testing.assert_array_equal(plain[1], tabled[1])


def test_batch_equals_single_frames() -> None:
    k = kernel()
    items = []
    for name in ("astronaut", "rocket", "astronaut"):
        rgb = frame_of(name, 1.2)
        size = analysis_size(Size(rgb.shape[1], rgb.shape[0]), rgb.shape[0] * rgb.shape[1] * 0.6e-6)
        items.append((rgb, size.width, size.height))
    batch = k.sharpness_batch(items)
    for item, got in zip(items, batch, strict=True):
        single = k.sharpness(*item)
        np.testing.assert_array_equal(got["edge_sigma"], single["edge_sigma"])
        assert got["noise"] == single["noise"]


def test_graph_builder_basics() -> None:
    g = Graph("t")
    x = g.input("x", np.float32, ["n"])
    scalar = g.const(np.int64(1))
    shape = g.op("Shape", x)
    n = g.op("Gather", shape, g.const(np.int64(0)))
    r = g.op("Range", g.const(np.int64(0)), n, scalar)  # Range требует скаляров
    y = g.op("Add", g.op("Mul", x, g.const(np.float32(2.0))), g.op("Cast", r, to=1))
    vals, _ = g.op("TopK", y, g.const(np.array([2], np.int64)), outputs=2, largest=1)
    g.output(y, "y", np.float32)
    g.output(vals, "top", np.float32)
    s = ort.InferenceSession(g.model(), providers=["CPUExecutionProvider"])
    out_y, out_top = s.run(None, {"x": np.array([1.0, -1.0, 3.0], np.float32)})
    np.testing.assert_allclose(out_y, [2.0, -1.0, 8.0])
    np.testing.assert_allclose(out_top, [8.0, 2.0])
