"""Решения отбора: что фотограф выбрал лучшим, оставил, отбросил, сколько звёзд поставил и
какой цветной меткой отметил.

Решение принадлежит кадру в съёмке (съёмка и photo_id): побайтные копии одного снимка под
разными путями — один кадр и одно решение (docs/SERVER.md, раздел 3). Одна и та же
фотография в двух съёмках может быть отобрана по-разному. Модели решений не принимают —
это то, что делает человек; разметка для обучения и проверки моделей — отдельно
(photoranker.labels).
"""

from dataclasses import dataclass
from enum import StrEnum

MAX_RATING = 5


class Choice(StrEnum):
    """Выбор пользователя (манифест v1: decision.user.value)."""

    BEST = "best"  # лучший в серии — заменяет выбор системы
    KEEP = "keep"  # оставить
    REJECT = "reject"  # брак


class ColorLabel(StrEnum):
    """Цветные метки — пять меток Lightroom (манифест v1: decision.color)."""

    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    BLUE = "blue"
    PURPLE = "purple"


@dataclass(frozen=True, slots=True)
class Decision:
    choice: Choice | None = None  # None — выбора нет (только звёзды или метка)
    rating: int = 0  # 0 — без звёзд
    color: ColorLabel | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.rating <= MAX_RATING:
            raise ValueError(f"звёзд должно быть от 0 до {MAX_RATING}, получено {self.rating}")

    @property
    def is_default(self) -> bool:
        return self.choice is None and self.rating == 0 and self.color is None


UNDECIDED = Decision()


class Disagreement(StrEnum):
    """Несогласие фотографа с оценкой системы — пара или метка для калибровки по обычному
    отбору (docs/CALIBRATION.md, раздел 6а). Решения отбора говорят, что фотограф оставил;
    несогласие — что система поставила не так."""

    PREFER = "prefer"  # этот кадр лучше того, что система поставила выше
    NOT_REJECT = "not_reject"  # система отбраковала кадр, а это не брак


@dataclass(frozen=True, slots=True)
class Feedback:
    id: int
    kind: Disagreement
    photo: str  # photo_id кадра, за который фотограф
    other: str | None  # PREFER: photo_id кадра, который система поставила выше
    model: str  # версия оценки, с которой не согласились
    created_at: str
