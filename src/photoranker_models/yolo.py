"""YOLO26 (сырая голова): подготовка входа и разбор выхода — без torch и ultralytics.

Повторяет то, как конвейер считал YOLO26 через ultralytics 8.4 (nms=None, docs/F0.md,
раздел д), и проверяется против него контрактным тестом (tests/test_models_onnx_real.py):

- вход — как LetterBox предсказателя с rect=False: кадр вписывается в масштаб (меньший
  увеличивается, cv2.INTER_LINEAR) и добивается до квадрата масштаба серым 114 по центру.
  Квадрат, а не наименьший прямоугольник: ONNX Runtime на CUDA при каждой смене формы
  входа заново строит свёртки — 8,9 мс на кадр при одной форме и 95–250 мс при меняющейся
  (замер 2026-10-11). Так считал и ultralytics, когда в пачке были кадры разных пропорций;
  результат кадра не зависит ни от соседей по пачке, ни от того, какие формы были раньше;
- выход сырой головы (B, 4 + классы + доп., якоря): рамка xywh во входе, уверенности классов
  (уже после сигмоиды), затем коэффициенты масок или точки позы. Якоря с лучшим классом не
  уверенней порога conf отсеивает сам граф (tools/export_onnx.py, with_candidates): сюда
  приходят только строки кандидатов (N, C) в float32 и номер кадра пачки у каждой;
- отбор — как non_max_suppression: лучший класс якоря, NMS по классам (рамки разнесены
  сдвигом класс × 7680), не больше max_det; без ограничения по времени, которое у
  ultralytics делает результат зависящим от нагрузки машины;
- рамки и точки — обратно в пиксели кадра и в его границы (scale_boxes, scale_coords);
- маска — логиты прототипов (сигмоида > 0,5 ⇔ логит > 0), но сразу сеткой над рамкой
  (BoxMask): у ultralytics маска поднималась до размера входа и превращалась в контур, а
  контур — снова в сетку. Клетка закрашена, если не меньше половины её подточек в маске.
  Находка без единой точки маски отбрасывается, как и у ultralytics.

Модуль не зависит от photoranker.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

STRIDE = 32
PAD_VALUE = 114
MAX_WH = 7680  # сдвиг рамок разных классов при NMS — как в ultralytics
MAX_NMS = 30000
SUPERSAMPLE = 4  # подточек на сторону клетки сетки маски
PROTO_STRIDE = 4  # прототипы масок — в 4 раза мельче входа


@dataclass(frozen=True, slots=True)
class Letterbox:
    """Как кадр лёг во вход сети: вход = кадр · gain + (left, top)."""

    width: int  # размер кадра
    height: int
    gain_x: float
    gain_y: float
    left: int
    top: int
    input_width: int
    input_height: int

    def to_image(self, x: npt.NDArray[np.float32], y: npt.NDArray[np.float32]) -> None:
        """Координаты входа → пиксели кадра, на месте."""
        x -= self.left
        y -= self.top
        x /= self.gain_x
        y /= self.gain_y


def letterbox(
    rgb: npt.NDArray[np.uint8], size: int, *, square: bool = True
) -> tuple[npt.NDArray[np.uint8], Letterbox]:
    """square=False — наименьший прямоугольник, кратный шагу сети (rect=True ultralytics)."""
    h, w = rgb.shape[:2]
    r = min(size / h, size / w)
    new_w, new_h = round(w * r), round(h * r)
    dw, dh = size - new_w, size - new_h
    if not square:
        dw, dh = dw % STRIDE, dh % STRIDE
    dw, dh = dw / 2, dh / 2
    if (new_w, new_h) != (w, h):
        rgb = np.asarray(cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR))
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    if top or bottom or left or right:
        rgb = np.asarray(
            cv2.copyMakeBorder(
                rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3
            )
        )
    box = Letterbox(w, h, new_w / w, new_h / h, left, top, rgb.shape[1], rgb.shape[0])
    return np.ascontiguousarray(rgb), box


def nms(boxes: npt.NDArray[np.float32], scores: npt.NDArray[np.float32], iou: float) -> list[int]:
    """Жадный NMS по убыванию уверенности (как torchvision.ops.nms): оставшиеся индексы."""
    order = np.argsort(-scores, kind="stable")
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size:
        i, rest = int(order[0]), order[1:]
        keep.append(i)
        w = np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0])
        h = np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1])
        inter = np.clip(w, 0, None) * np.clip(h, 0, None)
        union = area[i] + area[rest] - inter
        order = rest[inter <= iou * union]  # IoU ≤ порога; без деления на ноль
    return keep


@dataclass(frozen=True, slots=True)
class Selected:
    """Находки одного кадра после NMS — в координатах входа сети."""

    boxes: npt.NDArray[np.float32]  # (N, 4) x0, y0, x1, y1
    scores: npt.NDArray[np.float32]
    classes: npt.NDArray[np.int32]
    extra: npt.NDArray[np.float32]  # (N, доп.) — коэффициенты масок или точки позы


def select(rows: npt.NDArray[np.float32], classes: int, *, iou: float, max_det: int) -> Selected:
    """Строки кандидатов одного кадра (n, 4 + classes + доп.) → находки после NMS."""
    if len(rows) == 0:
        empty = np.zeros((0, 4), np.float32)
        return Selected(empty, np.zeros(0, np.float32), np.zeros(0, np.int32),
                        np.zeros((0, rows.shape[1] - 4 - classes), np.float32))  # fmt: skip
    cols = rows
    cls = cols[:, 4 : 4 + classes].argmax(axis=1).astype(np.int32)
    score = cols[np.arange(len(cols)), 4 + cls]
    if len(cols) > MAX_NMS:
        top = np.argsort(-score, kind="stable")[:MAX_NMS]
        cols, cls, score = cols[top], cls[top], score[top]
    xy, half = cols[:, :2], cols[:, 2:4] / 2
    boxes = np.concatenate([xy - half, xy + half], axis=1)
    keep = nms(boxes + cls[:, None].astype(np.float32) * MAX_WH, score, iou)[:max_det]
    return Selected(boxes[keep], score[keep], cls[keep], cols[keep, 4 + classes :])


def to_image_boxes(boxes: npt.NDArray[np.float32], lb: Letterbox) -> npt.NDArray[np.float32]:
    out = boxes.copy()
    lb.to_image(out[:, 0], out[:, 1])
    lb.to_image(out[:, 2], out[:, 3])
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, lb.width)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, lb.height)
    return out


def to_image_keypoints(kpts: npt.NDArray[np.float32], lb: Letterbox) -> npt.NDArray[np.float32]:
    """(N, K·3) во входе → (N, K, 3) в пикселях кадра, в его границах."""
    out = kpts.reshape(len(kpts), kpts.shape[1] // 3, 3).copy()  # -1 не годится при N = 0
    lb.to_image(out[..., 0], out[..., 1])
    out[..., 0] = out[..., 0].clip(0, lb.width)
    out[..., 1] = out[..., 1].clip(0, lb.height)
    return out


def grid_shape(width: float, height: float, cells: int) -> tuple[int, int]:
    """Сетка маски: cells клеток по длинной стороне рамки (как BoxMask у детекции)."""
    long_side = max(width, height)
    return max(1, round(cells * height / long_side)), max(1, round(cells * width / long_side))


def mask_grid(
    proto: npt.NDArray[np.floating],
    coeffs: npt.NDArray[np.float32],
    box: npt.NDArray[np.float32],
    lb: Letterbox,
    cells: int,
) -> npt.NDArray[np.bool_] | None:
    """Маска одной находки сеткой над её рамкой (box — в пикселях кадра). None — маска пуста.

    Подточки клеток переводятся во вход сети, затем в прототипы (у ultralytics маска
    поднимается из прототипов билинейно, align_corners=False: точка входа u ↔ прототип
    u/4 − 0,5); логит считается только в нужном куске прототипов."""
    x0, y0, x1, y1 = (float(v) for v in box)
    if x1 <= x0 or y1 <= y0:
        return None
    gh, gw = grid_shape(x1 - x0, y1 - y0, cells)
    sx = x0 + (np.arange(gw * SUPERSAMPLE) + 0.5) * (x1 - x0) / (gw * SUPERSAMPLE)
    sy = y0 + (np.arange(gh * SUPERSAMPLE) + 0.5) * (y1 - y0) / (gh * SUPERSAMPLE)
    px = (sx * lb.gain_x + lb.left) / PROTO_STRIDE - 0.5
    py = (sy * lb.gain_y + lb.top) / PROTO_STRIDE - 0.5
    _, mh, mw = proto.shape
    cx0, cx1 = max(0, int(np.floor(px[0]))), min(mw, int(np.floor(px[-1])) + 2)
    cy0, cy1 = max(0, int(np.floor(py[0]))), min(mh, int(np.floor(py[-1])) + 2)
    piece = proto[:, cy0:cy1, cx0:cx1].astype(np.float32, copy=False)  # граф отдаёт float32
    logits = (coeffs @ piece.reshape(len(coeffs), -1)).reshape(cy1 - cy0, cx1 - cx0)
    map_x = np.broadcast_to((px - cx0).astype(np.float32)[None, :], (len(py), len(px)))
    map_y = np.broadcast_to((py - cy0).astype(np.float32)[:, None], (len(py), len(px)))
    sampled = cv2.remap(
        logits, np.ascontiguousarray(map_x), np.ascontiguousarray(map_y),
        interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )  # fmt: skip
    inside = (sampled > 0).astype(np.uint8) * 255
    if not inside.any():
        return None
    # Доля подточек клетки ≥ ½ — усреднением по площади (ровно SUPERSAMPLE² на клетку).
    share = cv2.resize(inside, (gw, gh), interpolation=cv2.INTER_AREA)
    grid: npt.NDArray[np.bool_] = np.asarray(share >= 128)
    return grid
