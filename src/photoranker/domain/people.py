"""Эмбеддинги лиц для узнавания людей (docs/GROUPS.md, раздел 5) — только при включённом
узнавании библиотеки; выключение стирает их из каталога."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from photoranker.domain._arrays import array_aware_eq, frozen_array


@dataclass(frozen=True, slots=True, eq=False)
class FaceVector:
    vector: npt.NDArray[np.float32]  # (128,), нормирован: сходство — скалярное произведение

    def __post_init__(self) -> None:
        vec = frozen_array(self.vector, dtype=np.float32, ndim=1, name="FaceVector.vector")
        if not abs(float(np.linalg.norm(vec)) - 1.0) < 1e-3:
            raise ValueError("вектор лица должен быть нормирован")
        object.__setattr__(self, "vector", vec)

    __eq__ = array_aware_eq


@dataclass(frozen=True, slots=True)
class FaceEmbeddings:
    model: str
    items: tuple[FaceVector | None, ...]  # по лицу Faces.items; None — лицо мелкое или неуверенное
