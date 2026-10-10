"""Поза животного (RTMPose-m, AP-10K): кроп по рамке, разбор выхода SimCC, голова и глаз.

Модель сверху вниз: на входе квадрат 256×256 вокруг рамки животного (сторона — 1,25
длинной стороны рамки, как TopDownGetBboxCenterScale в MMPose), на выходе по каждой из 17
точек два распределения SimCC — по x и по y с шагом полпикселя входа. Точка — максимум
каждого, уверенность — меньший из двух максимумов (get_simcc_maximum в MMPose). Значения
не нормированы: у видимых глаз и носа 0,6–1,8, у невидимых (зверь спиной) 0,1–0,2 (замер
2026-10-10, 28 снимков Commons); в Keypoints уверенность обрезается до 1.

Голова — квадрат 1,5 размаха уверенных глаз и носа вокруг их среднего (как у людей по
позе, analysis.focus.head_box): анфас — межглазье, профиль — от глаза до носа; как цель —
только часть квадрата внутри маски тела (head_region). Глаз —
круг радиусом eye_radius размаха: у кошки анфас это сам глаз, у лошади в профиль — глаз с
окружающей шерстью (размах у неё от глаза до конца морды); резкость там — та же плоскость.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from photoranker.domain.geometry import Box, BoxMask, Point, Region, Size
from photoranker.domain.subjects import AP10K, KeypointRole, Keypoints
from photoranker.imaging.decode import RGB8

INPUT = 256  # сторона входа модели
PADDING = 1.25  # сторона кропа — во столько раз длиннее стороны рамки
SPLIT_RATIO = 2.0  # шагов SimCC на пиксель входа
MEAN = np.array([123.675, 116.28, 103.53], np.float32)  # RGB, как в конфиге MMPose
STD = np.array([58.395, 57.12, 57.375], np.float32)
HEAD_ROLES = (KeypointRole.EYE_LEFT, KeypointRole.EYE_RIGHT, KeypointRole.NOSE)
EYE_ROLES = (KeypointRole.EYE_LEFT, KeypointRole.EYE_RIGHT)


@dataclass(frozen=True, slots=True)
class AnimalParams:
    # Видимые глаза и нос — 0,6–1,8, невидимые — 0,1–0,2 (замер на 28 снимках Commons).
    confidence: float = 0.5
    head_region: float = 1.5  # сторона квадрата головы — столько размахов глаз и носа
    head_cells: int = 32  # сетка головы, вырезанной из маски тела
    eye_radius: float = 0.25  # радиус круга глаза — такая доля размаха глаз и носа
    min_extent: float = 8.0  # px кадра: размах меньше — головы не различить


@dataclass(frozen=True, slots=True)
class Crop:
    """Квадрат кадра, уменьшенный (или увеличенный) до входа модели."""

    x0: float
    y0: float
    side: float  # сторона квадрата в пикселях кадра

    @property
    def scale(self) -> float:
        """Пикселей кадра на пиксель входа."""
        return self.side / INPUT

    def to_frame(self, uv: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Точки входа модели (пиксельные координаты) → канонический кадр."""
        return np.stack(
            [
                self.x0 + (uv[:, 0] + 0.5) * self.scale - 0.5,
                self.y0 + (uv[:, 1] + 0.5) * self.scale - 0.5,
            ],
            axis=1,
        )


def crop_for(box: Box) -> Crop:
    side = PADDING * max(box.width, box.height)
    center = box.center
    return Crop(round(center.x - side / 2), round(center.y - side / 2), max(1, round(side)))


def model_input(rgb: RGB8, crop: Crop) -> npt.NDArray[np.float32]:
    """Кроп (за краем кадра — чёрное, как в MMPose) → вход сети (1, 3, 256, 256)."""
    h, w = rgb.shape[:2]
    x0, y0, side = int(crop.x0), int(crop.y0), int(crop.side)
    canvas = np.zeros((side, side, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + side), min(h, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    interp = cv2.INTER_AREA if side > INPUT else cv2.INTER_LINEAR
    image = cv2.resize(canvas, (INPUT, INPUT), interpolation=interp).astype(np.float32)
    return ((image - MEAN) / STD).transpose(2, 0, 1)[None].copy()


def decode_simcc(
    simcc_x: npt.NDArray[np.float32], simcc_y: npt.NDArray[np.float32]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float32]]:
    """(K, 2·INPUT) по x и по y → точки во входе модели (K, 2) и уверенности (K,)."""
    u = simcc_x.argmax(axis=1) / SPLIT_RATIO
    v = simcc_y.argmax(axis=1) / SPLIT_RATIO
    confidence = np.minimum(simcc_x.max(axis=1), simcc_y.max(axis=1)).astype(np.float32)
    return np.stack([u, v], axis=1).astype(np.float64), confidence


def keypoints_in_frame(
    crop: Crop, uv: npt.NDArray[np.float64], confidence: npt.NDArray[np.float32], frame: Size
) -> Keypoints:
    xy = crop.to_frame(uv)
    xy[:, 0] = np.clip(xy[:, 0], 0, frame.width)
    xy[:, 1] = np.clip(xy[:, 1], 0, frame.height)
    return Keypoints(AP10K, xy.astype(np.float32), np.clip(confidence, 0.0, 1.0))


def head_points(kp: Keypoints, p: AnimalParams) -> list[Point]:
    return [pt for r in HEAD_ROLES if (pt := kp.get(r, p.confidence)) is not None]


def head_extent(kp: Keypoints, p: AnimalParams) -> float | None:
    """Размах уверенных глаз и носа; None — их меньше двух или голова мельче min_extent."""
    pts = head_points(kp, p)
    if len(pts) < 2:
        return None
    extent = max(a.distance_to(b) for a in pts for b in pts)
    return extent if extent >= p.min_extent else None


def head_box(kp: Keypoints, p: AnimalParams) -> Box | None:
    extent = head_extent(kp, p)
    if extent is None:
        return None
    pts = head_points(kp, p)
    center = Point(sum(q.x for q in pts) / len(pts), sum(q.y for q in pts) / len(pts))
    return Box.around(center, p.head_region * extent, p.head_region * extent)


def eye_disks(kp: Keypoints, p: AnimalParams) -> list[tuple[Point, float]]:
    """Уверенные глаза: центр и радиус круга цели."""
    extent = head_extent(kp, p)
    if extent is None:
        return []
    radius = p.eye_radius * extent
    return [(pt, radius) for r in EYE_ROLES if (pt := kp.get(r, p.confidence)) is not None]


def head_region(kp: Keypoints, mask: BoxMask | None, p: AnimalParams) -> Region | None:
    """Голова как цель: квадрат головы, а при маске тела — только его часть внутри маски.
    Квадрат вокруг глаз и носа захватывает фон: у собаки в проводке смазанная трава за
    головой давала «смаз головы» 2,95 при резкой морде (Commons, 2026-10-10)."""
    box = head_box(kp, p)
    if box is None or mask is None:
        return box
    t = (np.arange(p.head_cells, dtype=np.float64) + 0.5) / p.head_cells
    xs, ys = np.meshgrid(box.x0 + t * box.width, box.y0 + t * box.height)
    grid = mask.contains_xy(xs, ys)
    return BoxMask(box, grid) if grid.any() else None
