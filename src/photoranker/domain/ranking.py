"""Признаки кадра и итог ранжирования серии с объяснением."""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from photoranker.domain.findings import Finding
from photoranker.domain.photo import PhotoId


@dataclass(frozen=True, slots=True)
class FeatureVector:
    """Признаки кадра для модели ранжирования. Имена с точкой: "focus.eye_sigma_rel".
    Относительные признаки (сравнение с медианой серии) имеют суффикс _rel."""

    values: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class Contribution:
    """Вклад признака в балл: из таких вкладов получается объяснение выбора."""

    feature: str
    value: float
    weight: float

    @property
    def amount(self) -> float:
        return self.value * self.weight


class Outcome(StrEnum):
    """Итог кадра в серии — по смыслу оценок разметки (LABELING, раздел 5), а не по месту."""

    BEST = "best"  # лучший в серии; одиночный кадр без брака — тоже
    EQUAL = "equal"  # равноценен лучшему: различия — только при 100 % или ниже шума
    SPARE = "spare"  # запасной: близок к лучшему
    WEAK = "weak"  # заметно хуже лучшего
    REJECT = "reject"  # брак


@dataclass(frozen=True, slots=True)
class PhotoVerdict:
    photo: PhotoId
    rank: int  # 1 — лучший в серии
    score: float
    rejected: bool  # отсеян жёстким правилом (брак)
    findings: tuple[Finding, ...]
    contributions: tuple[Contribution, ...]
    main_subject: int | None  # Subject.index главного объекта серии в этом кадре
    note: str | None  # причина словами от VLM: только у спорных серий
    analyzed: bool = True  # False — кадр не проанализирован: места в конце, выводов нет
    outcome: Outcome | None = None  # None — кадр не проанализирован
    # резкость главного (без него — кадра) от лучшей в серии при одинаковом размере
    # просмотра: 1 — резче всех, 0,5 — σ вдвое больше; None — не мерили
    sharpness: float | None = None


@dataclass(frozen=True, slots=True)
class SeriesRanking:
    series: int
    verdicts: tuple[PhotoVerdict, ...]  # по возрастанию rank
    disputed: bool  # у лучшего есть равноценные (Outcome.EQUAL): выбор за фотографом или VLM


@dataclass(frozen=True, slots=True)
class ShootRanking:
    model: str
    items: tuple[SeriesRanking, ...]


def candidates_key(photos: Sequence[str]) -> str:
    """Состав кандидатов без порядка: выбор модели прикладывается, только если состав тот же
    (правка серии меняет состав)."""
    return hashlib.sha256("|".join(sorted(photos)).encode()).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class VlmChoice:
    """Выбор модели VLM среди равноценных в одной серии (analysis.vlm). candidates —
    photo_id в том порядке, в каком их видела модель (кадр 1, 2, …); order — они же от
    лучшего к худшему; reason — почему лучший, словами модели."""

    candidates: tuple[str, ...]
    best: str
    order: tuple[str, ...]
    reason: str
    model: str
    prompt_version: int
    # лучший совпал и при обратном порядке кадров (analysis.vlm.consensus); False — модель
    # не определилась: ответ хранится (не спрашивать снова), но к оценке не прикладывается
    agreed: bool = True
    # лучший по ответу с кадрами в обратном порядке (проверка); None — проверки не было или
    # ответ записан до того, как его стали хранить: журнал решения показывает его рядом
    check: str | None = None

    @property
    def key(self) -> str:
        return candidates_key(self.candidates)
