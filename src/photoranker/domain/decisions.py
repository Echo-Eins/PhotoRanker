"""Решения отбора: что фотограф оставил, что отбросил, сколько звёзд поставил.

Решение принадлежит файлу в съёмке (съёмка и путь), а не содержимому: одна и та же
фотография в двух съёмках может быть отобрана по-разному. Модели решений не принимают —
это то, что делает человек в интерфейсе; разметка для обучения и проверки моделей —
отдельно (photoranker.labels).
"""

from dataclasses import dataclass
from enum import StrEnum

MAX_RATING = 5


class Flag(StrEnum):
    NONE = "none"
    PICK = "pick"
    REJECT = "reject"


@dataclass(frozen=True, slots=True)
class Decision:
    flag: Flag = Flag.NONE
    rating: int = 0  # 0 — без звёзд

    def __post_init__(self) -> None:
        if not 0 <= self.rating <= MAX_RATING:
            raise ValueError(f"звёзд должно быть от 0 до {MAX_RATING}, получено {self.rating}")

    @property
    def is_default(self) -> bool:
        return self.flag is Flag.NONE and self.rating == 0


UNDECIDED = Decision()
