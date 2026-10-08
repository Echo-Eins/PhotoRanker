"""Тона кадра, фона и объектов (analysis.exposure) на синтетике с известным ответом."""

import numpy as np
import pytest

from photoranker.analysis.exposure import (
    CLIP,
    CRUSH,
    MIN_PIXELS,
    exposure_report,
    region_pixels,
    skin_box,
    tones,
)
from photoranker.domain.geometry import Box, BoxMask, Rescale, Size
from photoranker.domain.subjects import Face, Subject, SubjectCategory, Subjects


def test_tones_quantiles_and_fractions() -> None:
    values = np.linspace(0.0, 1.0, 1001, dtype=np.float32)
    t = tones(values)
    assert t is not None and t.pixels == 1001
    assert (t.p05, t.p50, t.p95) == pytest.approx((0.05, 0.5, 0.95), abs=1e-6)
    assert t.clipped == pytest.approx(1.0 - CLIP, abs=2e-3)
    assert t.crushed == pytest.approx(CRUSH, abs=2e-3)
    assert tones(values[: MIN_PIXELS - 1]) is None


def test_region_pixels_box_and_mask() -> None:
    size = Size(8, 6)
    # пиксель i занимает [i, i + 1): входит, если центр i + 0,5 внутри рамки
    box = region_pixels(Box(1.6, 0.4, 4.5, 2.6), size)
    assert np.argwhere(box).tolist() == [[r, c] for r in (0, 1, 2) for c in (2, 3)]
    on_center = region_pixels(Box(1.5, 0.5, 2.5, 1.5), size)  # граница — ровно центр пикселя
    assert np.argwhere(on_center).tolist() == [[0, 1]]
    grid = np.array([[False, True], [False, False]])  # верхняя правая четверть рамки 0..8×0..6
    mask = region_pixels(BoxMask(Box(0, 0, 8, 6), grid), size)
    assert mask[:3, 4:].all() and mask.sum() == 12
    assert not region_pixels(Box(10, 10, 12, 12), size).any()


def test_skin_box_is_middle_of_face() -> None:
    assert skin_box(Box(100, 200, 200, 300)) == Box(120, 220, 180, 290)


def test_report_regions_on_working_copy() -> None:
    """Рабочая копия вдвое меньше кадра: области переводятся в её координаты. Лицо выбито,
    тело тёмное, фон — средний и без объекта."""
    rgb = np.full((300, 400, 3), 128, np.uint8)  # копия 400×300, кадр 800×600
    rgb[50:250, 100:200] = 20  # тело
    rgb[60:110, 125:175] = 255  # лицо
    body = Box(200, 100, 400, 500)  # в координатах кадра
    face = Face(Box(250, 120, 350, 220), 0.9, None, None, None)
    person = Subject(0, SubjectCategory.PERSON, "person", body, 0.9, None, face, None, (), 0.5)
    rep = exposure_report(rgb, Rescale(Size(400, 300), Size(800, 600)), Subjects((person,)))
    assert rep.scale == pytest.approx(0.5)
    (st,) = rep.subjects
    assert st.face is not None and st.face.clipped == 1.0 and st.face.p50 == pytest.approx(1.0)
    assert st.body is not None and st.body.p50 == pytest.approx(20 / 255, abs=0.01)
    assert rep.background is not None and rep.background.p50 == pytest.approx(128 / 255, abs=0.01)
    assert rep.background.pixels == 400 * 300 - 100 * 200
    assert rep.frame.pixels == 400 * 300
