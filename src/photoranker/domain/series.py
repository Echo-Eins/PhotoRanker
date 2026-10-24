"""Эмбеддинги кадров и серии похожих кадров."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from photoranker.domain._arrays import array_aware_eq, frozen_array
from photoranker.domain.photo import PhotoId


@dataclass(frozen=True, slots=True, eq=False)
class Embedding:
    model: str
    vector: npt.NDArray[np.float32]  # (D,), нормирован: ‖v‖ = 1, сходство — скалярное произведение

    def __post_init__(self) -> None:
        vec = frozen_array(self.vector, dtype=np.float32, ndim=1, name="Embedding.vector")
        norm = float(np.linalg.norm(vec))
        if not abs(norm - 1.0) < 1e-3:
            raise ValueError(f"эмбеддинг должен быть нормирован, ‖v‖ = {norm}")
        object.__setattr__(self, "vector", vec)

    __eq__ = array_aware_eq


@dataclass(frozen=True, slots=True)
class SeriesBoundary:
    """Почему серия отделена от предыдущей серии той же камеры — объяснение границы и
    основание отметить её сомнительной (близко к порогу — пусть посмотрит человек).

    cut: orientation — другая ориентация кадра (правило 4); similarity — кадр не похож на
    последние кадры прежней серии (сюжет, план, место); scale — крупность людей сменилась
    (правило 3); composition — состав группы (правило 2); edit — так решил пользователь."""

    cut: str
    similarity: float | None  # сходство первого кадра с последними кадрами прежней серии
    scale: float | None = None  # во сколько раз крупнее лица тех же людей (cut = scale)


@dataclass(frozen=True, slots=True)
class Series:
    index: int
    photos: tuple[PhotoId, ...]  # в порядке съёмки
    cohesion: float  # среднее сходство соседних кадров: для отладки порогов
    # None — первая серия своей камеры: отделять её не от чего
    boundary: SeriesBoundary | None = None
    # наименьшее сходство кадра серии с её последними кадрами: близко к порогу — серия,
    # возможно, из двух; None — в серии один кадр
    weakest: float | None = None
    # порог сходства, по которому резался поток камеры (под съёмку, analysis.series); None —
    # серию собрала правка или кадр без эмбеддинга
    threshold: float | None = None

    def __post_init__(self) -> None:
        if not self.photos:
            raise ValueError("серия не может быть пустой")


@dataclass(frozen=True, slots=True)
class CameraClock:
    """Сдвиг часов камеры съёмки относительно опорной (analysis.clock)."""

    camera: str  # CameraId.key
    offset_s: float  # прибавить ко времени камеры — время опорной камеры
    pairs: int  # по скольким согласным парам почти одинаковых кадров


@dataclass(frozen=True, slots=True)
class SeriesSet:
    method: str
    items: tuple[Series, ...]  # по поправленному времени первого кадра
    clock: tuple[CameraClock, ...] = ()  # камеры, чьи часы поправлены
