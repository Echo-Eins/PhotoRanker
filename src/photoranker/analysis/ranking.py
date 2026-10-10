"""Ранжирование кадров серии v0: признаки относительно серии, балл — сумма вкладов с весами,
брак — по тяжёлым находкам. Вклады признаков — это и объяснение «почему этот кадр».

Веса ручные (rules-v0): дефекты весят больше, резкость главной цели относительно лучшего
кадра серии упорядочивает остальное. После разметки команды веса учатся попарной моделью
по оценкам кадров внутри серий (docs/ROADMAP.md, раздел 7).
"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace

from photoranker.analysis.findings import (
    FindingParams,
    FrameFacts,
    at_level,
    common_level,
    findings,
    frame_ratio,
    series_context,
    target_ratio,
)
from photoranker.domain.findings import Finding, FindingCode
from photoranker.domain.photo import PhotoId
from photoranker.domain.ranking import Contribution, FeatureVector, PhotoVerdict, SeriesRanking

MODEL = "rules-v0"

# Признак → вес. Резкость — доля от лучшей в серии (1 — резче всех), находки — их тяжесть.
WEIGHTS: tuple[tuple[str, float], ...] = (
    ("focus.target_rel", 1.0),
    ("focus.frame_rel", 0.3),
    (FindingCode.CAMERA_SHAKE.value, -0.9),
    (FindingCode.FOCUS_MISSED.value, -0.8),
    (FindingCode.EYES_CLOSED.value, -0.8),
    (FindingCode.EYES_HALF_CLOSED.value, -0.8),  # тяжесть вдвое меньше: 0,5 у главного
    (FindingCode.SUBJECT_MOTION.value, -0.7),
    (FindingCode.SOFT_OVERALL.value, -0.6),
    (FindingCode.SUBJECT_OVEREXPOSED.value, -0.6),
    (FindingCode.SUBJECT_UNDEREXPOSED.value, -0.6),
    (FindingCode.SUBJECT_CUT.value, -0.5),
    (FindingCode.CUT_AT_JOINT.value, -0.15),
)
REJECT_CODES = frozenset(
    {
        FindingCode.CAMERA_SHAKE,
        FindingCode.FOCUS_MISSED,
        FindingCode.SUBJECT_MOTION,
        FindingCode.EYES_CLOSED,
    }
)


@dataclass(frozen=True, slots=True)
class RankingParams:
    weights: tuple[tuple[str, float], ...] = WEIGHTS
    reject_severity: float = 0.7  # находка-брак такой тяжести отсеивает кадр
    disputed_margin: float = 0.05  # два лучших ближе — серия спорная (для VLM)
    findings: FindingParams = FindingParams()


def features(found: Sequence[Finding], target: float | None, frame: float | None) -> FeatureVector:
    values: dict[str, float] = {}
    if target is not None and target > 0:
        values["focus.target_rel"] = 1.0 / target
    if frame is not None and frame > 0:
        values["focus.frame_rel"] = 1.0 / frame
    for x in found:
        key = x.code.value
        values[key] = values.get(key, 0.0) + x.severity  # закрытые глаза у двоих — вдвое
    return FeatureVector(values)


NEUTRAL = ("focus.target_rel", "focus.frame_rel")


def _neutral_fill(vectors: Sequence[FeatureVector | None]) -> list[FeatureVector | None]:
    """Признак резкости, не измеренный у кадра, — медиана серии: отсутствие измерения не
    даёт ни преимущества, ни штрафа. Находки не заполняются: нет находки — нет дефекта."""
    out = list(vectors)
    for name in NEUTRAL:
        known = [v.values[name] for v in vectors if v is not None and name in v.values]
        if not known:
            continue
        median = statistics.median(known)
        out = [
            v if v is None or name in v.values else FeatureVector({**v.values, name: median})
            for v in out
        ]
    return out


def contributions(v: FeatureVector, p: RankingParams) -> tuple[Contribution, ...]:
    out = [Contribution(name, v.values[name], w) for name, w in p.weights if name in v.values]
    return tuple(sorted(out, key=lambda c: -abs(c.amount)))


def rejected(found: Sequence[Finding], p: RankingParams) -> bool:
    return any(x.code in REJECT_CODES and x.severity >= p.reject_severity for x in found)


def rank_series(
    index: int,
    photos: Sequence[PhotoId],
    facts: Sequence[FrameFacts | None],
    p: RankingParams = RankingParams(),
) -> SeriesRanking:
    """Кадры серии (в порядке съёмки) и их факты (None — кадр не проанализирован) → места.
    Резкость сравнивается на общем для серии уровне цели (common_level). Порядок:
    проанализированные без брака по баллу, затем отсеянные, затем без анализа — о них
    выводов нет, и браком они не помечаются; при равном балле — порядок съёмки."""
    level = common_level(facts)
    facts = [None if f is None else at_level(f, level) for f in facts]
    ctx = series_context([f for f in facts if f is not None], p.findings)
    found_all = [None if f is None else findings(f, ctx, p.findings) for f in facts]
    vectors = _neutral_fill(
        [
            None if f is None or found is None else
            features(found, target_ratio(f, ctx), frame_ratio(f, ctx))
            for f, found in zip(facts, found_all, strict=True)
        ]
    )  # fmt: skip
    rows: list[tuple[tuple[int, float, int], PhotoVerdict]] = []
    for order, (photo, f, found, vec) in enumerate(
        zip(photos, facts, found_all, vectors, strict=True)
    ):
        if f is None or found is None or vec is None:
            empty = PhotoVerdict(photo, 0, 0.0, False, (), (), None, None, analyzed=False)
            rows.append(((2, 0.0, order), empty))
            continue
        contrib = contributions(vec, p)
        score = sum(c.amount for c in contrib)
        bad = rejected(found, p)
        main = None if f.main_subject is None else f.main_subject.index
        verdict = PhotoVerdict(photo, 0, score, bad, tuple(found), contrib, main, None)
        rows.append(((1 if bad else 0, -score, order), verdict))
    rows.sort(key=lambda r: r[0])
    verdicts = tuple(replace(v, rank=rank) for rank, (_, v) in enumerate(rows, start=1))
    good = [v for v in verdicts if not v.rejected and v.contributions]
    disputed = len(good) >= 2 and good[0].score - good[1].score < p.disputed_margin
    return SeriesRanking(index, verdicts, disputed)
