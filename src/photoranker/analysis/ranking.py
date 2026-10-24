"""Ранжирование кадров серии v0: признаки относительно серии, балл — сумма вкладов с весами,
брак — по тяжёлым находкам. Вклады признаков — это и объяснение «почему этот кадр».

Веса ручные (rules-v0): дефекты весят больше, резкость главной цели относительно лучшего
кадра серии упорядочивает остальное. После разметки команды веса учатся попарной моделью
по оценкам кадров внутри серий (docs/ROADMAP.md, раздел 7).
"""

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace

from photoranker.analysis.findings import (
    GAMMA,
    Expression,
    FindingParams,
    FrameFacts,
    at_level,
    common_level,
    exposure_tone,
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
    # Экспозиция. Замер 2026-10-24 (eval/calibrate: 4 съёмки телефона, сведённая разметка
    # двух разметчиков, и 4 съёмки с подмешанными дефектами; остальные веса — эти же): сетка
    # по весу находок экспозиции (−0,6…−3) и ev_off (0…−1,5), подбор без одной съёмки и
    # замер на ней — во всех 8 прогонах находки −1,5, ev_off −0,25…−0,5; совпадение
    # предпочтений на переносе 0,622 → 0,712, лучший кадр серии 0,526 → 0,576. С весом
    # −0,6 пересвеченный на +2 EV кадр выходил лучшим: выбитое белое — резкие края.
    (FindingCode.SUBJECT_OVEREXPOSED.value, -1.5),
    (FindingCode.SUBJECT_UNDEREXPOSED.value, -1.5),
    (FindingCode.HIGHLIGHTS_CLIPPED.value, -1.5),  # то же у сцены: в сравнении с серией
    (FindingCode.SHADOWS_CRUSHED.value, -1.5),
    ("exposure.ev_off", -0.25),  # ступени от медианы серии, по модулю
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


def features(
    found: Sequence[Finding],
    target: float | None,
    frame: float | None,
    expression: Expression | None = None,
    ev_off: float | None = None,
) -> FeatureVector:
    """Признаки кадра в серии. Выражение — признак без веса в rules-v0: его вес — дело
    калибровки по разметке (photoranker calibrate), а не догадки; у экспозиции
    относительно серии вес подобран (WEIGHTS)."""
    values: dict[str, float] = {}
    if target is not None and target > 0:
        values["focus.target_rel"] = 1.0 / target
    if frame is not None and frame > 0:
        values["focus.frame_rel"] = 1.0 / frame
    for x in found:
        key = x.code.value
        values[key] = values.get(key, 0.0) + x.severity  # закрытые глаза у двоих — вдвое
    if expression is not None:
        measured = {
            "face.smile": expression.smile,
            "face.facing": expression.facing,
            "eyes.open_min": expression.eyes_open,
        }
        values |= {k: v for k, v in measured.items() if v is not None}
    if ev_off is not None:
        values["exposure.ev_off"] = ev_off
    return FeatureVector(values)


# Признаки-измерения: не измерен у кадра — медиана серии. Находки сюда не входят.
NEUTRAL = (
    "focus.target_rel",
    "focus.frame_rel",
    "face.smile",
    "face.facing",
    "eyes.open_min",
    "exposure.ev_off",
)


def ev_offsets(facts: Sequence[FrameFacts | None]) -> list[float | None]:
    """Насколько (в ступенях, по модулю) кадр темнее или светлее медианы серии — по
    середине тонов главного объекта, без него — кадра (findings.exposure_tone). В серии
    выбирают лучшую экспозицию (docs/ROADMAP.md, раздел 6.2); у серии из одного кадра — 0."""
    tones = [None if f is None else exposure_tone(f) for f in facts]
    known = [t for t in tones if t is not None]
    if not known:
        return [None] * len(facts)
    median = statistics.median(known)
    return [None if t is None else GAMMA * abs(math.log2(t / median)) for t in tones]


@dataclass(frozen=True, slots=True)
class SeriesMeasure:
    """Находки и признаки кадров серии — общие для ранжирования и калибровки весов."""

    facts: tuple[FrameFacts | None, ...]  # на общем для серии уровне цели
    found: tuple[tuple[Finding, ...] | None, ...]
    vectors: tuple[FeatureVector | None, ...]


def measure_series(facts: Sequence[FrameFacts | None], p: RankingParams) -> SeriesMeasure:
    """Резкость сравнивается на общем для серии уровне цели (common_level)."""
    level = common_level(facts)
    at = [None if f is None else at_level(f, level) for f in facts]
    ctx = series_context([f for f in at if f is not None], p.findings)
    found_all = [None if f is None else findings(f, ctx, p.findings) for f in at]
    offsets = ev_offsets(at)
    vectors = _neutral_fill(
        [
            None if f is None or found is None else
            features(found, target_ratio(f, ctx), frame_ratio(f, ctx), f.expression, off)
            for f, found, off in zip(at, found_all, offsets, strict=True)
        ]
    )  # fmt: skip
    return SeriesMeasure(tuple(at), tuple(found_all), tuple(vectors))


def _neutral_fill(vectors: Sequence[FeatureVector | None]) -> list[FeatureVector | None]:
    """Измерение, которого у кадра нет, — медиана серии: отсутствие измерения не даёт ни
    преимущества, ни штрафа. Находки не заполняются: нет находки — нет дефекта."""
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
    """Вклады признаков с ненулевым весом и значением: признак без веса и нулевой вклад
    (экспозиция ровно как у серии) в объяснение не входят."""
    out = [
        Contribution(name, v.values[name], w)
        for name, w in p.weights
        if w != 0 and v.values.get(name, 0.0) != 0
    ]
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
    m = measure_series(facts, p)
    rows: list[tuple[tuple[int, float, int], PhotoVerdict]] = []
    for order, (photo, f, found, vec) in enumerate(
        zip(photos, m.facts, m.found, m.vectors, strict=True)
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
