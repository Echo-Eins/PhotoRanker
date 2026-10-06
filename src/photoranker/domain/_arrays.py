"""Вспомогательное для доменных типов, которые хранят массивы numpy.

Доменные типы неизменяемы, поэтому массивы внутри них копируются и защищаются от
записи. Сравнение таких типов идёт поэлементно: тип, форма и значения (NaN == NaN).
"""

from dataclasses import fields
from typing import Any, cast

import numpy as np
import numpy.typing as npt


def frozen_array(value: Any, *, dtype: npt.DTypeLike, ndim: int, name: str) -> npt.NDArray[Any]:
    """Копия массива нужного типа и размерности, защищённая от записи."""
    arr = np.array(value, dtype=dtype, copy=True)
    if arr.ndim != ndim:
        raise ValueError(f"{name}: ожидалась размерность {ndim}, получена форма {arr.shape}")
    arr.flags.writeable = False
    return arr


def _arrays_equal(a: npt.NDArray[Any], b: npt.NDArray[Any]) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


def array_aware_eq(self: Any, other: object) -> bool:
    """__eq__ для датаклассов с полями-массивами. Объекты разных типов не равны."""
    if type(self) is not type(other):
        return False
    for f in fields(cast(Any, self)):  # проверка типа выше сужает self до object
        a, b = getattr(self, f.name), getattr(other, f.name)
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
                return False
            if not _arrays_equal(a, b):
                return False
        elif a != b:
            return False
    return True
