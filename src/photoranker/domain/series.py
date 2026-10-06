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
class Series:
    index: int
    photos: tuple[PhotoId, ...]  # в порядке съёмки
    cohesion: float  # среднее сходство соседних кадров: для отладки порогов

    def __post_init__(self) -> None:
        if not self.photos:
            raise ValueError("серия не может быть пустой")


@dataclass(frozen=True, slots=True)
class SeriesSet:
    method: str
    items: tuple[Series, ...]
