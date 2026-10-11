"""Разбор выхода YOLO26 без ultralytics (photoranker_models.yolo): синтетические выходы с
известным ответом. Совпадение с ultralytics на настоящих моделях —
tests/test_models_onnx_real.py."""

import numpy as np
import pytest

from photoranker_models import yolo


def candidates(rows: list[list[float]], classes: int, extra: int = 0) -> np.ndarray:
    """Строки кандидатов [cx, cy, w, h, уверенности классов…, доп…] → (n, C), как их отдаёт
    граф после отбора по порогу (tools/export_onnx.py, with_candidates)."""
    out = np.zeros((len(rows), 4 + classes + extra), np.float32)
    for k, r in enumerate(rows):
        out[k, : len(r)] = r
    return out


def test_letterbox_like_ultralytics() -> None:
    """Квадрат масштаба серым 114 по центру (rect=False): 1280×853 при 1280 — сверху 213,
    снизу 214 (round(213,5 ∓ 0,1)). Наименьший прямоугольник (rect=True) — до кратного 32:
    1280×864, сверху 5, снизу 6."""
    img = np.full((853, 1280, 3), 200, np.uint8)
    x, lb = yolo.letterbox(img, 1280)
    assert x.shape == (1280, 1280, 3) and (lb.top, lb.left) == (213, 0)
    assert (x[:213] == 114).all() and (x[-214:] == 114).all() and (x[213:-214] == 200).all()
    assert lb.gain_x == lb.gain_y == 1.0
    rect, lb_rect = yolo.letterbox(img, 1280, square=False)
    assert rect.shape == (864, 1280, 3) and (lb_rect.top, lb_rect.left) == (5, 0)
    small, lb2 = yolo.letterbox(np.zeros((300, 451, 3), np.uint8), 640)  # меньший — увеличивается
    assert small.shape == (640, 640, 3) and lb2.top == 107  # 451 → 640, 300 → 426, (640−426)/2
    assert lb2.gain_x == pytest.approx(640 / 451) and lb2.gain_y == pytest.approx(426 / 300)


def test_batch_class_is_power_of_two() -> None:
    from photoranker_models.runtime import batch_class

    assert [batch_class(n) for n in (1, 2, 3, 4, 5, 8, 9)] == [1, 2, 4, 4, 8, 8, 16]


def test_select_keeps_best_class_and_suppresses_overlaps() -> None:
    rows = candidates(
        [
            [100, 100, 50, 50, 0.9, 0.1],  # класс 0, лучшая
            [102, 101, 50, 50, 0.8, 0.0],  # то же место, класс 0 — подавлена
            [101, 100, 50, 50, 0.0, 0.7],  # то же место, класс 1 — остаётся (NMS по классам)
            [400, 300, 40, 40, 0.3, 0.0],
        ],
        classes=2,
    )
    sel = yolo.select(rows, 2, iou=0.7, max_det=10)
    assert sel.classes.tolist() == [0, 1, 0]
    assert sel.scores.tolist() == pytest.approx([0.9, 0.7, 0.3])
    np.testing.assert_allclose(sel.boxes[0], [75, 75, 125, 125])
    assert yolo.select(rows, 2, iou=0.7, max_det=2).classes.tolist() == [0, 1]


def test_select_without_candidates() -> None:
    sel = yolo.select(np.zeros((0, 4 + 1 + 51), np.float32), 1, iou=0.7, max_det=10)
    assert sel.boxes.shape == (0, 4) and sel.extra.shape == (0, 51)
    lb = yolo.Letterbox(640, 480, 1.0, 1.0, 0, 0, 640, 480)
    assert yolo.to_image_keypoints(sel.extra, lb).shape == (0, 17, 3)


def test_boxes_and_keypoints_back_to_the_image() -> None:
    lb = yolo.Letterbox(451, 300, 640 / 451, 426 / 300, 0, 11, 640, 448)
    boxes = np.array([[64, 11 + 42.6, 640 + 5, 448]], np.float32)
    out = yolo.to_image_boxes(boxes, lb)
    np.testing.assert_allclose(out, [[64 * 451 / 640, 30, 451, 300]], rtol=1e-5)  # в границах
    kpts = np.array([[320, 11 + 213, 0.9] * 17], np.float32)
    k = yolo.to_image_keypoints(kpts, lb)
    np.testing.assert_allclose(k[0, 0], [225.5, 150, 0.9], rtol=1e-5)


def test_mask_grid_from_prototypes() -> None:
    """Прототип — круг (логит > 0 внутри): сетка над его рамкой закрашивает долю ≈ π/4, а
    нулевой прототип (логит 0 — не больше нуля) даёт пустую маску: находка отбрасывается."""
    mh = mw = 160  # вход 640×640
    yy, xx = np.mgrid[0:mh, 0:mw]
    circle = 40 - np.hypot(xx + 0.5 - 80, yy + 0.5 - 80)  # радиус 40 прототипов = 160 px входа
    proto = np.stack([circle, np.zeros_like(circle)]).astype(np.float16)
    lb = yolo.Letterbox(640, 640, 1.0, 1.0, 0, 0, 640, 640)
    box = np.array([160, 160, 480, 480], np.float32)
    grid = yolo.mask_grid(proto, np.array([1.0, 0.0], np.float32), box, lb, 32)
    assert grid is not None and grid.shape == (32, 32)
    assert grid.mean() == pytest.approx(np.pi / 4, abs=0.02)
    assert grid[16, 16] and not grid[0, 0]
    assert yolo.mask_grid(proto, np.array([0.0, 1.0], np.float32), box, lb, 32) is None
    wide = yolo.mask_grid(
        proto, np.array([1.0, 0.0], np.float32), np.array([160, 280, 480, 360], np.float32), lb, 32
    )
    assert wide is not None and wide.shape == (8, 32)  # по длинной стороне — 32 клетки


def test_nms_handles_identical_and_disjoint_boxes() -> None:
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]], np.float32)
    assert yolo.nms(boxes, np.array([0.5, 0.9, 0.4], np.float32), 0.7) == [1, 2]
    zero = np.array([[5, 5, 5, 5], [5, 5, 5, 5]], np.float32)  # пустые рамки: без деления на 0
    assert yolo.nms(zero, np.array([0.9, 0.8], np.float32), 0.7) == [0, 1]
