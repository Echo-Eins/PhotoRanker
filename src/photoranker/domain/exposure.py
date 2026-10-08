"""Экспозиция кадра: тона кадра, фона и объектов. Выводы (недодержка, пересвет) — находки."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Tones:
    """Тона области: яркость Y′ (Rec. 709 по гамма-кодированным значениям, 0..1)."""

    pixels: int  # сколько пикселей рабочей копии в области
    p05: float
    p50: float
    p95: float
    clipped: float  # доля выбитых: белое без деталей
    crushed: float  # доля провалённых: чёрное без деталей


@dataclass(frozen=True, slots=True)
class SubjectTones:
    subject: int  # Subject.index
    face: Tones | None  # кожа лица: середина рамки лица, без волос и фона по краям
    body: Tones | None  # маска объекта (без маски — его рамка)


@dataclass(frozen=True, slots=True)
class ExposureReport:
    frame: Tones
    background: Tones | None  # кадр без объектов; None — объекты заняли почти весь кадр
    subjects: tuple[SubjectTones, ...]
    scale: float  # пикселей рабочей копии на пиксель кадра
