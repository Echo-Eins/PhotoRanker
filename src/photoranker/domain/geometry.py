"""Геометрия в каноническом кадре.

Канонический кадр — изображение после применения EXIF-ориентации, в полном
разрешении. Координаты непрерывные, в пикселях: пиксель (столбец i, строка j)
занимает [i, i+1) × [j, j+1), его центр — (i + 0.5, j + 0.5); ось x направлена
вправо, y — вниз. Все области в доменных типах хранятся в этом кадре; модель,
работающая на уменьшенной копии, переводит свои результаты через Rescale.

Область (Region) — то, о чём можно спросить карту резкости или экспозиции:
прямоугольник, круг (глаз) или маска объекта. У всех областей общий интерфейс:
bounds() и contains_xy().
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from photoranker.domain._arrays import array_aware_eq, frozen_array

type FloatArray = npt.NDArray[np.float64]
type BoolArray = npt.NDArray[np.bool_]


def _check_finite(*values: float) -> None:
    for value in values:
        if not math.isfinite(value):
            raise ValueError(f"координата должна быть конечным числом, получено {value!r}")


@dataclass(frozen=True, slots=True)
class Size:
    """Размер изображения в пикселях."""

    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"размер должен быть положительным: {self.width}×{self.height}")

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def long_side(self) -> int:
        return max(self.width, self.height)

    def transposed(self) -> Size:
        return Size(self.height, self.width)

    def fit_within(self, max_side: int) -> Size:
        """Размер, вписанный в квадрат max_side с сохранением пропорций; не увеличивает."""
        if max_side <= 0:
            raise ValueError("max_side должен быть положительным")
        scale = min(1.0, max_side / self.long_side)
        return Size(max(1, round(self.width * scale)), max(1, round(self.height * scale)))

    def fit_area(self, max_pixels: float) -> Size:
        """Размер с той же пропорцией и площадью не больше max_pixels; не увеличивает.
        Принимает любое положительное число, в том числе дробное и меньше одного мегапикселя."""
        if not (math.isfinite(max_pixels) and max_pixels > 0):
            raise ValueError(f"предел площади должен быть положительным числом: {max_pixels!r}")
        if self.area <= max_pixels:
            return self
        scale = math.sqrt(max_pixels / self.area)
        width = max(1, math.floor(self.width * scale))
        height = max(1, math.floor(self.height * scale))
        return Size(width, height)

    def frame(self) -> Box:
        """Весь кадр как рамка."""
        return Box(0.0, 0.0, float(self.width), float(self.height))


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float

    def __post_init__(self) -> None:
        _check_finite(self.x, self.y)

    def distance_to(self, other: Point) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


@dataclass(frozen=True, slots=True)
class Box:
    """Прямоугольник [x0, x1) × [y0, y1); пустой, если ширина или высота равны нулю."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        _check_finite(self.x0, self.y0, self.x1, self.y1)
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"у рамки перепутаны углы: {self}")

    @classmethod
    def from_xywh(cls, x: float, y: float, width: float, height: float) -> Box:
        return cls(x, y, x + width, y + height)

    @classmethod
    def around(cls, center: Point, width: float, height: float) -> Box:
        return cls(
            center.x - width / 2, center.y - height / 2, center.x + width / 2, center.y + height / 2
        )

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Point:
        return Point((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)

    @property
    def is_empty(self) -> bool:
        return self.width == 0 or self.height == 0

    def bounds(self) -> Box:
        return self

    def intersection(self, other: Box) -> Box | None:
        x0, y0 = max(self.x0, other.x0), max(self.y0, other.y0)
        x1, y1 = min(self.x1, other.x1), min(self.y1, other.y1)
        if x1 <= x0 or y1 <= y0:
            return None
        return Box(x0, y0, x1, y1)

    def hull(self, other: Box) -> Box:
        """Наименьшая рамка, содержащая обе."""
        return Box(
            min(self.x0, other.x0),
            min(self.y0, other.y0),
            max(self.x1, other.x1),
            max(self.y1, other.y1),
        )

    def iou(self, other: Box) -> float:
        inter = self.intersection(other)
        if inter is None:
            return 0.0
        union = self.area + other.area - inter.area
        return inter.area / union if union > 0 else 0.0

    def clip(self, size: Size) -> Box:
        """Рамка в пределах кадра; может оказаться пустой."""
        x0 = min(max(self.x0, 0.0), float(size.width))
        y0 = min(max(self.y0, 0.0), float(size.height))
        x1 = min(max(self.x1, x0), float(size.width))
        y1 = min(max(self.y1, y0), float(size.height))
        return Box(x0, y0, x1, y1)

    def expanded(self, scale: float = 1.0, margin: float = 0.0) -> Box:
        """Рамка с тем же центром: размеры × scale, плюс margin с каждой стороны."""
        width = max(self.width * scale + 2 * margin, 0.0)
        height = max(self.height * scale + 2 * margin, 0.0)
        return Box.around(self.center, width, height)

    def contains(self, point: Point) -> bool:
        return self.x0 <= point.x < self.x1 and self.y0 <= point.y < self.y1

    def contains_xy(self, x: FloatArray, y: FloatArray) -> BoolArray:
        return (x >= self.x0) & (x < self.x1) & (y >= self.y0) & (y < self.y1)

    def pixel_bounds(self, size: Size) -> tuple[int, int, int, int]:
        """Пиксели, которые задевает рамка, в пределах кадра: (x0, y0, x1, y1), правые границы
        не включаются. Подходит для среза массива: arr[y0:y1, x0:x1]."""
        x0 = min(max(math.floor(self.x0), 0), size.width)
        y0 = min(max(math.floor(self.y0), 0), size.height)
        x1 = min(max(math.ceil(self.x1), x0), size.width)
        y1 = min(max(math.ceil(self.y1), y0), size.height)
        return x0, y0, x1, y1


@dataclass(frozen=True, slots=True)
class Disk:
    """Круг: область глаза или другой точечной цели."""

    center: Point
    radius: float

    def __post_init__(self) -> None:
        _check_finite(self.radius)
        if self.radius <= 0:
            raise ValueError(f"радиус должен быть положительным: {self.radius}")

    def bounds(self) -> Box:
        return Box.around(self.center, 2 * self.radius, 2 * self.radius)

    def contains_xy(self, x: FloatArray, y: FloatArray) -> BoolArray:
        dx = x - self.center.x
        dy = y - self.center.y
        return dx * dx + dy * dy <= self.radius * self.radius


@dataclass(frozen=True, slots=True, eq=False)
class BoxMask:
    """Маска объекта: булева сетка, равномерно натянутая на рамку box.

    Клетка (строка r, столбец c) покрывает
    [x0 + c·w/gw, x0 + (c+1)·w/gw) × [y0 + r·h/gh, y0 + (r+1)·h/gh).
    Разрешение сетки выбирает адаптер модели (обычно до 64 клеток по длинной стороне):
    этого хватает, чтобы взвешивать плитки карт, и хранилище не раздувается.
    """

    box: Box
    grid: BoolArray

    def __post_init__(self) -> None:
        grid = frozen_array(self.grid, dtype=np.bool_, ndim=2, name="BoxMask.grid")
        if grid.shape[0] == 0 or grid.shape[1] == 0:
            raise ValueError("сетка маски пуста")
        if self.box.is_empty:
            raise ValueError("рамка маски пуста")
        object.__setattr__(self, "grid", grid)

    __eq__ = array_aware_eq

    def bounds(self) -> Box:
        return self.box

    @property
    def cell_size(self) -> tuple[float, float]:
        gh, gw = self.grid.shape
        return self.box.width / gw, self.box.height / gh

    @property
    def area(self) -> float:
        return float(self.grid.mean()) * self.box.area

    def contains_xy(self, x: FloatArray, y: FloatArray) -> BoolArray:
        gh, gw = self.grid.shape
        col = np.floor((x - self.box.x0) / self.box.width * gw).astype(np.int64)
        row = np.floor((y - self.box.y0) / self.box.height * gh).astype(np.int64)
        inside = (col >= 0) & (col < gw) & (row >= 0) & (row < gh)
        out = np.zeros(np.shape(x), dtype=np.bool_)
        out[inside] = self.grid[row[inside], col[inside]]
        return out


type Region = Box | Disk | BoxMask


def coverage(region: Region, boxes: npt.ArrayLike) -> FloatArray:
    """Доля площади каждой рамки boxes[N, 4] = (x0, y0, x1, y1), покрытая областью.

    Для Box считается точно. Для Disk и BoxMask — по сетке s×s точек внутри каждой рамки:
    s ≥ 8 (доля квантуется не грубее 1/64) и такое, чтобы на характерный размер области
    (радиус круга, клетку маски) приходилось не меньше четырёх шагов сетки (s ≤ 64).
    Рамки вне габарита области не проверяются.
    """
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    bounds = region.bounds()
    iw = np.clip(np.minimum(b[:, 2], bounds.x1) - np.maximum(b[:, 0], bounds.x0), 0.0, None)
    ih = np.clip(np.minimum(b[:, 3], bounds.y1) - np.maximum(b[:, 1], bounds.y0), 0.0, None)
    areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    out = np.zeros(len(b), dtype=np.float64)
    if isinstance(region, Box):
        np.divide(iw * ih, areas, out=out, where=areas > 0)
        return out

    candidates = np.flatnonzero((iw * ih > 0) & (areas > 0))
    if candidates.size == 0:
        return out
    cb = b[candidates]
    widths = cb[:, 2] - cb[:, 0]
    heights = cb[:, 3] - cb[:, 1]
    feature = region.radius if isinstance(region, Disk) else min(region.cell_size)
    steps = int(np.clip(math.ceil(4.0 * max(widths.max(), heights.max()) / feature), 8, 64))
    t = (np.arange(steps, dtype=np.float64) + 0.5) / steps
    xs = cb[:, 0, None] + t[None, :] * widths[:, None]
    ys = cb[:, 1, None] + t[None, :] * heights[:, None]
    grid_x = np.broadcast_to(xs[:, None, :], (len(candidates), steps, steps))
    grid_y = np.broadcast_to(ys[:, :, None], (len(candidates), steps, steps))
    out[candidates] = region.contains_xy(grid_x, grid_y).mean(axis=(1, 2))
    return out


@dataclass(frozen=True, slots=True)
class Rescale:
    """Перевод координат между двумя разрешениями одного изображения (только масштаб).

    Непрерывные координаты переводятся умножением: край [0, W) переходит в [0, W'),
    что согласовано с уменьшением через cv2.INTER_AREA.
    """

    src: Size
    dst: Size

    @property
    def sx(self) -> float:
        return self.dst.width / self.src.width

    @property
    def sy(self) -> float:
        return self.dst.height / self.src.height

    def inverse(self) -> Rescale:
        return Rescale(self.dst, self.src)

    def point(self, p: Point) -> Point:
        return Point(p.x * self.sx, p.y * self.sy)

    def box(self, b: Box) -> Box:
        return Box(b.x0 * self.sx, b.y0 * self.sy, b.x1 * self.sx, b.y1 * self.sy)

    def region(self, r: Region) -> Region:
        match r:
            case Box():
                return self.box(r)
            case Disk():
                return Disk(self.point(r.center), r.radius * math.sqrt(self.sx * self.sy))
            case BoxMask():
                return BoxMask(self.box(r.box), r.grid)

    def xy(self, points: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """Массив точек (N, 2) в новом кадре."""
        arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        out: npt.NDArray[np.float32] = (arr * np.array([self.sx, self.sy])).astype(np.float32)
        return out
