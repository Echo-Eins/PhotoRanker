"""Метрики качества — общие для согласия разметчиков и для оценки системы по разметке.

Одни и те же функции дают и потолок (насколько согласны между собой люди), и результат
системы (насколько она согласна с людьми): сравнение честное, если меряется одинаково.

    pairwise_scores     — группировка в серии (Pairwise F1 из презентации);
    binary_scores       — дефект есть или нет: F1 и каппа Коэна (Macro-F1 — среднее F1 по группам);
    pooled              — сложить счёт дефекта по нескольким съёмкам;
    weighted_kappa      — согласие по порядковой шкале (оценки кадров 1–4);
    preference_scores   — совпадение предпочтений внутри серий («попарные предпочтения»).
"""

from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np


def _pairs(n: int) -> int:
    return n * (n - 1) // 2


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


@dataclass(frozen=True, slots=True)
class PairwiseScores:
    """Пары кадров, которые оказались в одной серии: у эталона, у проверяемого и у обоих."""

    pairs_reference: int
    pairs_predicted: int
    pairs_common: int

    @property
    def precision(self) -> float:
        """Доля предсказанных пар, верных по эталону. Нет предсказанных пар — 1."""
        return 1.0 if self.pairs_predicted == 0 else self.pairs_common / self.pairs_predicted

    @property
    def recall(self) -> float:
        return 1.0 if self.pairs_reference == 0 else self.pairs_common / self.pairs_reference

    @property
    def f1(self) -> float:
        """2·общие / (эталон + проверяемый); симметрична. Обе разбивки из одиночек — 1."""
        total = self.pairs_reference + self.pairs_predicted
        return 1.0 if total == 0 else 2.0 * self.pairs_common / total


def pairwise_scores(reference: Sequence[Hashable], predicted: Sequence[Hashable]) -> PairwiseScores:
    """Серии заданы метками: reference[i] и predicted[i] — серия i-го кадра в двух разбивках.
    Считается за O(n) по таблице сопряжённости, без перебора пар."""
    if len(reference) != len(predicted):
        raise ValueError("разбивки должны описывать одни и те же кадры")
    ref = sum(_pairs(n) for n in Counter(reference).values())
    pred = sum(_pairs(n) for n in Counter(predicted).values())
    common = sum(_pairs(n) for n in Counter(zip(reference, predicted, strict=True)).values())
    return PairwiseScores(ref, pred, common)


@dataclass(frozen=True, slots=True)
class BinaryScores:
    n: int
    positives_reference: int
    positives_predicted: int
    true_positives: int

    @property
    def precision(self) -> float | None:
        p = self.positives_predicted
        return None if p == 0 else self.true_positives / p

    @property
    def recall(self) -> float | None:
        r = self.positives_reference
        return None if r == 0 else self.true_positives / r

    @property
    def f1(self) -> float | None:
        """None — если положительных нет ни у кого: F1 не определена, в среднее не входит."""
        total = self.positives_reference + self.positives_predicted
        return None if total == 0 else 2.0 * self.true_positives / total

    @property
    def kappa(self) -> float | None:
        """Каппа Коэна: согласие сверх случайного. None — если случайное согласие полное
        (оба всегда говорят одно и то же)."""
        if self.n == 0:
            return None
        tp = self.true_positives
        tn = self.n - self.positives_reference - self.positives_predicted + tp
        observed = (tp + tn) / self.n
        pr, pp = self.positives_reference / self.n, self.positives_predicted / self.n
        expected = pr * pp + (1 - pr) * (1 - pp)
        return None if expected >= 1.0 else (observed - expected) / (1.0 - expected)


def binary_scores(reference: Sequence[bool], predicted: Sequence[bool]) -> BinaryScores:
    if len(reference) != len(predicted):
        raise ValueError("метки должны описывать одни и те же кадры")
    return BinaryScores(
        n=len(reference),
        positives_reference=sum(map(bool, reference)),
        positives_predicted=sum(map(bool, predicted)),
        true_positives=sum(1 for a, b in zip(reference, predicted, strict=True) if a and b),
    )


def pooled(scores: Iterable[BinaryScores]) -> BinaryScores:
    """Сложить счёт по съёмкам: F1 по всем кадрам вместе, а не среднее F1 съёмок (у редких
    дефектов на одной съёмке F1 — 0 или 1)."""
    items = list(scores)
    return BinaryScores(
        sum(s.n for s in items),
        sum(s.positives_reference for s in items),
        sum(s.positives_predicted for s in items),
        sum(s.true_positives for s in items),
    )


def macro_f1(scores: Sequence[BinaryScores]) -> float | None:
    """Среднее F1 по классам, где F1 определена."""
    values = [s.f1 for s in scores if s.f1 is not None]
    return None if not values else sum(values) / len(values)


def weighted_kappa(
    reference: Sequence[int], predicted: Sequence[int], categories: Sequence[int]
) -> float | None:
    """Взвешенная каппа с квадратичными весами: расхождение 4 против 1 весит больше, чем 4
    против 3. None — если ожидаемое расхождение нулевое (все оценки одинаковы)."""
    if len(reference) != len(predicted):
        raise ValueError("оценки должны описывать одни и те же кадры")
    k = len(categories)
    index = {c: i for i, c in enumerate(categories)}
    observed = np.zeros((k, k))
    for a, b in zip(reference, predicted, strict=True):
        observed[index[a], index[b]] += 1
    if observed.sum() == 0 or k < 2:
        return None
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    i, j = np.indices((k, k))
    weights = ((i - j) / (k - 1)) ** 2
    disagreement_expected = float((weights * expected).sum())
    if disagreement_expected == 0:
        return None
    return 1.0 - float((weights * observed).sum()) / disagreement_expected


@dataclass(frozen=True, slots=True)
class PreferenceScores:
    """Пары кадров одной серии. comparable — пары, где обе стороны предпочитают один кадр
    другому (не ставят равные оценки); agreed — из них предпочтение совпало."""

    pairs: int
    decided_reference: int
    decided_predicted: int
    comparable: int
    agreed: int

    @property
    def rate(self) -> float | None:
        return None if self.comparable == 0 else self.agreed / self.comparable


def preference_scores(
    groups: Sequence[Hashable], reference: Sequence[float], predicted: Sequence[float]
) -> PreferenceScores:
    """groups[i] — серия кадра i (по эталону); reference и predicted — оценки, где больше —
    лучше. У системы это непрерывный балл, у разметчика — оценка 1–4 с равенствами."""
    if not len(groups) == len(reference) == len(predicted):
        raise ValueError("серии и оценки должны описывать одни и те же кадры")
    members: dict[Hashable, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    pairs = decided_ref = decided_pred = comparable = agreed = 0
    for idx in members.values():
        for i, j in combinations(idx, 2):
            pairs += 1
            dr = _sign(reference[i] - reference[j])
            dp = _sign(predicted[i] - predicted[j])
            decided_ref += dr != 0
            decided_pred += dp != 0
            if dr != 0 and dp != 0:
                comparable += 1
                agreed += dr == dp
    return PreferenceScores(pairs, decided_ref, decided_pred, comparable, agreed)
