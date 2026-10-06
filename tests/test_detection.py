"""Перевод выхода детектора в доменный тип и быстрое декодирование рабочих копий."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from photoranker.domain.geometry import Box, Rescale, Size
from photoranker.domain.photo import Orientation
from photoranker.domain.subjects import SubjectCategory
from photoranker.imaging.decode import load_rgb, load_working, resize_area
from photoranker.imaging.exif import read_header
from photoranker.pipeline.models import RawPrediction
from photoranker.stages.detection import category_of, rasterize_mask, to_detections
from tests.conftest import real_rgb, write_jpeg


def test_categories() -> None:
    assert category_of("person") is SubjectCategory.PERSON
    assert (
        category_of("dog") is SubjectCategory.ANIMAL
        and category_of("bird") is SubjectCategory.ANIMAL
    )
    assert category_of("cup") is SubjectCategory.OBJECT


def test_mask_rasterization_matches_polygon_area() -> None:
    """Площадь растеризованной маски — площадь многоугольника (формула Гаусса) с точностью
    до клеток сетки."""
    polygon = np.array([[120, 80], [380, 100], [420, 330], [200, 390], [90, 250]], np.float32)
    x, y = polygon[:, 0].astype(float), polygon[:, 1].astype(float)
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    box = Box(90, 80, 420, 390)
    mask = rasterize_mask(polygon, box, 64)
    assert mask is not None and max(mask.grid.shape) == 64
    assert mask.area == pytest.approx(area, rel=0.03)
    assert mask.contains_xy(np.array([250.0]), np.array([230.0]))[0]  # центр внутри
    assert not mask.contains_xy(np.array([95.0]), np.array([85.0]))[0]  # угол рамки снаружи
    assert rasterize_mask(polygon[:2], box, 64) is None  # не многоугольник


def test_to_detections_maps_to_canonical_frame() -> None:
    working, canonical = Size(640, 427), Size(6000, 4000)
    to_canonical = Rescale(working, canonical)
    raw = RawPrediction(
        boxes=np.array(
            [[64, 42.7, 320, 213.5], [600, 400, 700, 500], [10, 10, 20, 20]], np.float32
        ),
        scores=np.array([0.5, 0.9, 1.2], np.float32),  # 1,2 — за пределами [0, 1]
        classes=np.array([0, 16, 41], np.int32),
        polygons=(
            np.array([[64, 42.7], [320, 42.7], [320, 213.5], [64, 213.5]], np.float32),
            np.zeros((0, 2), np.float32),
            np.zeros((0, 2), np.float32),
        ),
        keypoints=np.zeros((0, 0, 3), np.float32),
    )
    d = to_detections(
        raw,
        {0: "person", 16: "dog", 41: "cup"},
        to_canonical,
        canonical,
        mask_grid=32,
        model_id="m@1",
    )
    assert d.model == "m@1"
    assert [x.label for x in d.items] == ["cup", "dog", "person"]  # по убыванию уверенности
    cup, dog, person = d.items
    assert cup.score == 1.0  # прижато к [0, 1]
    assert dog.category is SubjectCategory.ANIMAL
    assert (dog.box.x0, dog.box.y0, dog.box.x1, dog.box.y1) == pytest.approx(
        (5625, 3747.07, 6000, 4000), abs=0.1
    )  # обрезано кадром
    assert person.box.x0 == pytest.approx(600) and person.box.y1 == pytest.approx(2000, abs=1)
    assert person.mask is not None and person.mask.grid.mean() > 0.9 and dog.mask is None


@pytest.mark.parametrize("orientation", [1, 6, 8])
def test_working_copy_matches_full_decode(tmp_path: Path, orientation: int) -> None:
    """Быстрое уменьшенное декодирование ≈ полное декодирование с уменьшением. Замер
    2026-10-06 (coffee, astronaut, chelsea; 3000×2000 и 6000×4000; 320–1500 px): худший
    случай — 3000×2000 → 320 px, в среднем 1,68 уровня, 99-й перцентиль 15: после
    масштабирования в DCT остаётся уменьшение всего в 1,17 раза, и разница двух фильтров
    видна сильнее. При 1280 px — не больше 0,43 / 3."""
    big = cv2.resize(real_rgb("coffee"), (3000, 2000), interpolation=cv2.INTER_CUBIC)
    path = write_jpeg(tmp_path / "x.jpg", big, orientation=orientation)
    h = read_header(path)
    for side in (320, 640, 1500):
        fast = load_working(path, h.orientation, h.stored_size, side)
        full = resize_area(
            load_rgb(path, h.orientation),
            h.orientation.oriented_size(h.stored_size).fit_within(side),
        )
        assert fast.shape == full.shape
        diff = np.abs(fast.astype(int) - full.astype(int))
        assert diff.mean() < 2.0 and np.percentile(diff, 99) <= 16, (side, diff.mean())


def test_working_copy_fallback_for_png(tmp_path: Path) -> None:
    path = tmp_path / "x.png"
    cv2.imwrite(str(path), cv2.cvtColor(real_rgb("chelsea"), cv2.COLOR_RGB2BGR))
    h = read_header(path)
    fast = load_working(path, Orientation.NORMAL, h.stored_size, 200)
    np.testing.assert_array_equal(
        fast, resize_area(load_rgb(path, Orientation.NORMAL), Size(451, 300).fit_within(200))
    )
