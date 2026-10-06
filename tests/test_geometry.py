import math

import numpy as np
import pytest

from photoranker.domain.geometry import Box, BoxMask, Disk, Point, Rescale, Size, coverage


def brute_coverage(region, boxes, step: float = 0.05) -> np.ndarray:
    """Эталон: доля покрытия по очень частой сетке точек."""
    out = []
    for x0, y0, x1, y1 in boxes:
        xs = np.arange(x0 + step / 2, x1, step)
        ys = np.arange(y0 + step / 2, y1, step)
        gx, gy = np.meshgrid(xs, ys)
        out.append(region.contains_xy(gx, gy).mean())
    return np.array(out)


TILES = np.array([[x, y, x + 8, y + 8] for y in range(0, 32, 8) for x in range(0, 32, 8)], float)


def test_box_basics() -> None:
    b = Box(2, 3, 10, 7)
    assert (b.width, b.height, b.area) == (8, 4, 32)
    assert b.center == Point(6, 5)
    assert b.intersection(Box(8, 0, 20, 4)) == Box(8, 3, 10, 4)
    assert b.intersection(Box(10, 0, 20, 4)) is None  # касание — не пересечение
    assert b.iou(b) == 1.0
    assert b.clip(Size(9, 5)) == Box(2, 3, 9, 5)
    assert b.expanded(scale=2.0) == Box(-2, 1, 14, 9)
    assert b.pixel_bounds(Size(100, 100)) == (2, 3, 10, 7)
    assert Box(1.2, 1.7, 3.1, 2.0).pixel_bounds(Size(100, 100)) == (1, 1, 4, 2)
    with pytest.raises(ValueError):
        Box(3, 0, 2, 1)
    with pytest.raises(ValueError):
        Box(0, 0, math.nan, 1)


def test_box_coverage_is_exact() -> None:
    region = Box(3.5, 5.0, 19.25, 13.0)
    np.testing.assert_allclose(coverage(region, TILES), brute_coverage(region, TILES), atol=0.01)


@pytest.mark.parametrize("radius", [1.5, 3.0, 11.0])
def test_disk_coverage_matches_brute_force(radius: float) -> None:
    region = Disk(Point(13.3, 17.8), radius)
    got = coverage(region, TILES)
    # Точный малый круг внутри плитки не теряется, хотя он меньше шага грубой сетки 4×4.
    assert got.sum() > 0
    np.testing.assert_allclose(got, brute_coverage(region, TILES), atol=0.03)


def test_mask_coverage_matches_brute_force() -> None:
    grid = np.zeros((6, 5), bool)
    grid[1:5, 1:4] = True
    grid[0, 0] = True
    region = BoxMask(Box(4, 6, 24, 30), grid)
    np.testing.assert_allclose(coverage(region, TILES), brute_coverage(region, TILES), atol=0.03)
    assert region.area == pytest.approx(grid.mean() * 20 * 24)


def test_mask_is_immutable_and_compared_by_value() -> None:
    grid = np.eye(3, dtype=bool)
    m = BoxMask(Box(0, 0, 3, 3), grid)
    grid[0, 1] = True  # исходный массив не связан с маской
    assert not m.grid[0, 1]
    with pytest.raises(ValueError):
        m.grid[0, 0] = False
    assert m == BoxMask(Box(0, 0, 3, 3), np.eye(3, dtype=bool))
    assert m != BoxMask(Box(0, 0, 3, 3), np.ones((3, 3), dtype=bool))


def test_rescale_roundtrip_and_regions() -> None:
    r = Rescale(Size(1500, 1000), Size(6000, 4000))
    b = Box(10, 20, 110, 220)
    assert r.box(b) == Box(40, 80, 440, 880)
    assert r.inverse().box(r.box(b)) == b
    d = r.region(Disk(Point(10, 10), 2.0))
    assert isinstance(d, Disk) and d.radius == pytest.approx(8.0)
    np.testing.assert_allclose(r.xy([[1, 2], [3, 4]]), [[4, 8], [12, 16]])


def test_size_fit_within() -> None:
    assert Size(6000, 4000).fit_within(1500) == Size(1500, 1000)
    assert Size(800, 600).fit_within(1500) == Size(800, 600)  # не увеличивает
    assert Size(4000, 6000).fit_within(1500) == Size(1000, 1500)
