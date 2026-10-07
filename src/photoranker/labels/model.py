"""Модель разметки съёмки. Правила — в docs/LABELING.md; здесь — их машинная форма.

На каждый кадр: номер серии, оценка 1–4 (решение: оставить или нет) и дефекты с уровнем
0/1/2 (восприятие: виден ли дефект и при каком просмотре). Восприятие отделено от
решения: дефект уровня 2 бывает и у лучшего кадра, если момент неповторим.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Literal

from photoranker.domain.findings import FindingCode

RULES_VERSION = "1.1"


class Level(IntEnum):
    """Уровень дефекта — по тому, при каком просмотре он виден."""

    NONE = 0  # нет, или эффект намеренный
    MINOR = 1  # виден только при увеличении 100 %
    VISIBLE = 2  # виден при просмотре кадра целиком на экране


class Grade(IntEnum):
    """Оценка кадра — решение отборщика; 2–4 — относительно других кадров серии."""

    REJECT = 1  # брак: не отдал бы ни при каких условиях
    WEAK = 2  # слабый: годен, но заметно хуже лучших кадров серии
    SPARE = 3  # запасной: оставил бы, если бы не было лучшего
    BEST = 4  # лучший: этот кадр оставляю из серии


class Defect(StrEnum):
    """Колонки дефектов в файле разметки."""

    FOCUS_MISSED = "focus_missed"  # резкость не на главном объекте, а где-то ещё
    FOCUS_SOFT = "focus_soft"  # резкого нет нигде
    SHAKE = "shake"  # шевелёнка: смазано всё, в одну сторону
    MOTION = "motion"  # смазан движущийся объект, неподвижное резко
    UNDER = "under"  # главный объект слишком тёмный
    OVER = "over"  # главный объект слишком светлый, пересвет
    EYES = "eyes"  # 1 — полузакрыты, 2 — закрыты
    CUT = "cut"  # объект неудачно обрезан краем кадра


DEFECT_FINDINGS: Mapping[Defect, tuple[FindingCode, ...]] = {
    Defect.FOCUS_MISSED: (FindingCode.FOCUS_MISSED,),
    Defect.FOCUS_SOFT: (FindingCode.SOFT_OVERALL,),
    Defect.SHAKE: (FindingCode.CAMERA_SHAKE,),
    Defect.MOTION: (FindingCode.SUBJECT_MOTION,),
    Defect.UNDER: (FindingCode.SUBJECT_UNDEREXPOSED, FindingCode.SHADOWS_CRUSHED),
    Defect.OVER: (FindingCode.SUBJECT_OVEREXPOSED, FindingCode.HIGHLIGHTS_CLIPPED),
    Defect.EYES: (FindingCode.EYES_HALF_CLOSED, FindingCode.EYES_CLOSED),
    Defect.CUT: (FindingCode.SUBJECT_CUT, FindingCode.CUT_AT_JOINT),
}
"""Какие находки системы соответствуют колонке разметки — для оценки системы."""

METRIC_GROUPS: Mapping[str, tuple[Defect, ...]] = {
    "смаз": (Defect.SHAKE, Defect.MOTION),
    "фокус": (Defect.FOCUS_MISSED, Defect.FOCUS_SOFT),
    "экспозиция": (Defect.UNDER, Defect.OVER),
}
"""Три класса Macro-F1 из презентации: класс положителен, если положительна любая колонка."""

DEFECT_TITLES: Mapping[Defect, str] = {
    Defect.FOCUS_MISSED: "фокус мимо",
    Defect.FOCUS_SOFT: "мягко всё",
    Defect.SHAKE: "шевелёнка",
    Defect.MOTION: "смаз движения",
    Defect.UNDER: "недодержка",
    Defect.OVER: "пересвет",
    Defect.EYES: "глаза",
    Defect.CUT: "кадрирование",
}

GRADE_TITLES: Mapping[Grade, str] = {
    Grade.REJECT: "брак",
    Grade.WEAK: "слабый",
    Grade.SPARE: "запасной",
    Grade.BEST: "лучший",
}

COLUMNS: tuple[str, ...] = ("file", "time", "series", "grade", *Defect, "comment")
"""Колонки файла разметки по порядку. time заполняет шаблон, при чтении она не нужна."""

REQUIRED_COLUMNS = frozenset({"file", "series", "grade", *Defect})


@dataclass(frozen=True, slots=True)
class PhotoLabel:
    file: str  # путь относительно папки съёмки, как в каталоге
    series: int  # номер серии ≥ 1
    grade: Grade
    defects: Mapping[Defect, Level]  # только ненулевые
    comment: str

    def level(self, defect: Defect) -> Level:
        return self.defects.get(defect, Level.NONE)

    def has(self, group: str, at_least: Level = Level.VISIBLE) -> bool:
        """Положителен ли класс метрики (смаз, фокус, экспозиция) на заданном уровне."""
        return any(self.level(d) >= at_least for d in METRIC_GROUPS[group])


@dataclass(frozen=True, slots=True)
class DraftLabel:
    """Строка файла разметки в работе: серия и оценка могут быть ещё не поставлены."""

    file: str
    time: str  # время съёмки из шаблона, только для ориентира
    series: int | None
    grade: Grade | None
    defects: Mapping[Defect, Level]  # только ненулевые
    comment: str

    @property
    def complete(self) -> bool:
        return self.series is not None and self.grade is not None

    def finished(self) -> PhotoLabel:
        if self.series is None or self.grade is None:
            raise ValueError(f"{self.file}: серия или оценка не поставлены")
        return PhotoLabel(self.file, self.series, self.grade, self.defects, self.comment)


@dataclass(frozen=True, slots=True)
class ShootLabels:
    shoot: str
    annotator: str
    photos: tuple[PhotoLabel, ...]  # в порядке съёмки

    def by_file(self) -> dict[str, PhotoLabel]:
        return {p.file: p for p in self.photos}

    def series(self) -> dict[int, list[PhotoLabel]]:
        out: dict[int, list[PhotoLabel]] = {}
        for p in self.photos:
            out.setdefault(p.series, []).append(p)
        return out


@dataclass(frozen=True, slots=True)
class Issue:
    severity: Literal["error", "warning"]
    row: int | None  # строка файла, считая заголовок первой
    file: str | None
    message: str

    def __str__(self) -> str:
        where = " ".join(
            part for part in (f"строка {self.row}" if self.row else "", self.file or "") if part
        )
        kind = "ошибка" if self.severity == "error" else "предупреждение"
        return f"{kind}: {where + ': ' if where else ''}{self.message}"
