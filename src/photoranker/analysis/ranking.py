"""Ранжирование кадров серии: признаки относительно серии, балл — сумма вкладов с весами,
брак — по тяжёлым находкам, итог кадра — по смыслу оценок разметки. Вклады признаков — это и
объяснение «почему этот кадр».

Порядок проверок — как у отборщика (LABELING, раздел 5): брак; дефекты, видимые на экране,
и мягкость, заметная на экране; момент (глаза, взгляд в камеру, выражение); мелочи, видимые
только при 100 %, — лишь при прочих равных. Поэтому резкость входит двумя признаками:
насколько кадр на экране мягче лучшего в серии (focus.visible, в долях порога видимости: 0 —
на экране разницы нет) и насколько он мягче при 100 % сверх шума измерения (focus.fine,
малый вес). Прежде балл почти целиком решала доля резкости от лучшего кадра: у телефона резки
все кадры серии, и 5–10 % разницы, которых на экране не видно, выбирали «лучший» по шуму
измерения (Dep1: совпадение предпочтений с разметкой 0,58 при 0,50 наугад).

Итог кадра (Outcome): лучший; равноценный лучшему — различаются только мелочи при 100 %
(тогда серия спорная: выбор за фотографом, позже — VLM); запасной — близок к лучшему; слабый;
брак.

Веса ручные (rules-v1): дефекты весят больше, резкость на экране — как видимый дефект.
После разметки команды веса учатся попарной моделью по оценкам кадров внутри серий
(photoranker calibrate, docs/CALIBRATION.md).
"""

import math
import statistics
from collections.abc import Mapping, Sequence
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
    screen_sigma,
    series_context,
    soft_in_series,
)
from photoranker.domain.findings import Finding, FindingCode
from photoranker.domain.photo import PhotoId
from photoranker.domain.ranking import (
    Contribution,
    FeatureVector,
    Outcome,
    PhotoVerdict,
    SeriesRanking,
)

MODEL = "rules-v1"

# Признак → вес. Резкость — при одинаковом размере просмотра: на экране в долях порога
# видимости и при 100 % сверх шума; находки — их тяжесть (видимые только при 100 % находки
# резкости — вместе, defect.minor, с малым весом).
WEIGHTS: tuple[tuple[str, float], ...] = (
    ("focus.visible", -1.5),
    ("focus.fine", -0.5),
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
    ("defect.minor", -0.3),
)
# Различия ниже порога находок: σ мягче лучшего, но меньше, чем нужно для находки резкости
# (soft_ratio), — при 100 % отборщик их не заметит, и такие кадры равноценны
# (Outcome.EQUAL). Найденный дефект, видимый только при 100 % (defect.minor), — заметит:
# с ним кадр запасной, а не равноценный.
FINE = frozenset({"focus.fine"})
# Находки резкости: их тяжесть ниже VISIBLE — мягкость, видимая только при 100 %
# (findings._visible), это мелочь, а не дефект, видимый на экране.
SHARPNESS_CODES = frozenset(
    {
        FindingCode.FOCUS_MISSED,
        FindingCode.SOFT_OVERALL,
        FindingCode.CAMERA_SHAKE,
        FindingCode.SUBJECT_MOTION,
    }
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
    # Равноценен лучшему: разница баллов без мелочей при 100 % (FINE) меньше этого — у ручных
    # весов это 1/30 видимого дефекта, у выученных (логарифм шансов) — калибровка.
    equal_margin: float = 0.05
    spare_margin: float = 0.5  # запасной — балл не дальше этого от лучшего, дальше — слабый
    visible_severity: float = 0.5  # тяжесть находки резкости, с которой она видна на экране
    # Шум сравнения σ между кадрами серии: σ из медиан по плиткам расходится на 2–5 % у
    # одного и того же кадра в соседних снимках (замер 2026-10-08, NRW) — разница меньше не
    # в счёт.
    fine_noise: float = 0.05
    # Решатель ничьих: среди лучшего и равноценных ему порядок — по этим признакам с этими
    # весами (сумма вес × значение, больше — лучше). Балл, вклады и итоги кадров не
    # меняются: серия остаётся спорной, а первым в ней встаёт кадр с лучшим моментом —
    # улыбка, обращённость к камере, открытость глаз (findings.Expression). Пусто — порядок
    # по баллу, как в rules-v1; веса в общем балле у выражения остаются нулевыми до
    # разметки команды.
    tie_break: tuple[tuple[str, float], ...] = ()
    findings: FindingParams = FindingParams()


@dataclass(frozen=True, slots=True)
class Sharpness:
    """Резкость кадра относительно лучшего в серии при одинаковом размере просмотра."""

    ratio: float  # σ / лучшая σ серии (≥ 1)
    visible: float  # насколько на экране мягче лучшего, в долях порога видимости (0 — не видно)
    fine: float  # насколько мягче при 100 % сверх шума измерения


def sharpness(f: FrameFacts, ratio: float | None, p: RankingParams) -> Sharpness | None:
    """По главной цели, без главного объекта — по самой резкой части кадра
    (findings.soft_in_series); главный объект есть, но не измерить — None (медиана серии:
    резкой частью кадра тогда может оказаться фон). На экране: σ кадра и лучшего в пикселях
    экрана; ниже порога видимости кадр выглядит резким, и разница между двумя такими кадрами
    не видна."""
    if f.main is None and f.main_subject is not None:
        return None
    sigma = f.frame_sigma if f.main is None else f.main.edge_sigma_frame
    if ratio is None or sigma is None or ratio <= 0:
        return None
    fp = p.findings
    own = screen_sigma(sigma, f.size, fp)
    best = own / ratio
    floor = fp.visible_sigma
    visible = max(0.0, own - max(best, floor)) / floor
    fine = max(0.0, ratio - 1.0 - p.fine_noise)
    return Sharpness(ratio, visible, fine)


def features(
    found: Sequence[Finding],
    sharp: Sharpness | None,
    expression: Expression | None = None,
    ev_off: float | None = None,
    p: RankingParams = RankingParams(),
) -> FeatureVector:
    """Признаки кадра в серии. Выражение — признак без веса в rules-v1: его вес — дело
    калибровки по разметке (photoranker calibrate), а не догадки; у экспозиции
    относительно серии вес подобран (WEIGHTS)."""
    values: dict[str, float] = {}
    if sharp is not None:
        values["focus.visible"] = sharp.visible
        values["focus.fine"] = sharp.fine
    for x in found:
        minor = x.code in SHARPNESS_CODES and x.severity < p.visible_severity
        key = "defect.minor" if minor else x.code.value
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
    "focus.visible",
    "focus.fine",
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
    sharpness: tuple[Sharpness | None, ...] = ()


def measure_series(facts: Sequence[FrameFacts | None], p: RankingParams) -> SeriesMeasure:
    """Резкость сравнивается на общем для серии уровне цели (common_level)."""
    level = common_level(facts)
    at = [None if f is None else at_level(f, level) for f in facts]
    ctx = series_context([f for f in at if f is not None], p.findings)
    found_all = [None if f is None else findings(f, ctx, p.findings) for f in at]
    offsets = ev_offsets(at)
    sharp = [None if f is None else sharpness(f, soft_in_series(f, ctx), p) for f in at]
    vectors = _neutral_fill(
        [
            None if f is None or found is None else
            features(found, sh, f.expression, off, p)
            for f, found, off, sh in zip(at, found_all, offsets, sharp, strict=True)
        ]
    )  # fmt: skip
    return SeriesMeasure(tuple(at), tuple(found_all), tuple(vectors), tuple(sharp))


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


def main_score(v: PhotoVerdict) -> float:
    """Балл без мелочей при 100 % (FINE): по нему решается, равноценны ли кадры."""
    return sum(c.amount for c in v.contributions if c.feature not in FINE)


def outcomes(verdicts: Sequence[PhotoVerdict], p: RankingParams) -> list[Outcome | None]:
    """Итог каждого кадра серии (verdicts — по месту): брак; лучший; равноценный лучшему —
    балл без мелочей при 100 % ближе equal_margin; запасной — балл не дальше spare_margin;
    слабый. Кадр без анализа — None."""
    good = [v for v in verdicts if v.analyzed and not v.rejected]
    top = good[0] if good else None
    out: list[Outcome | None] = []
    for v in verdicts:
        if not v.analyzed:
            out.append(None)
        elif v.rejected:
            out.append(Outcome.REJECT)
        elif top is None or v is top:
            out.append(Outcome.BEST)
        elif main_score(top) - main_score(v) < p.equal_margin:
            out.append(Outcome.EQUAL)
        elif top.score - v.score < p.spare_margin:
            out.append(Outcome.SPARE)
        else:
            out.append(Outcome.WEAK)
    return out


def rank_series(
    index: int,
    photos: Sequence[PhotoId],
    facts: Sequence[FrameFacts | None],
    p: RankingParams = RankingParams(),
) -> SeriesRanking:
    """Кадры серии (в порядке съёмки) и их факты (None — кадр не проанализирован) → места
    и итоги. Резкость сравнивается на общем для серии уровне цели (common_level). Порядок:
    проанализированные без брака по баллу, затем отсеянные, затем без анализа — о них
    выводов нет, и браком они не помечаются; при равном балле — порядок съёмки."""
    m = measure_series(facts, p)
    rows: list[tuple[tuple[int, float, int], PhotoVerdict]] = []
    sharps = m.sharpness or (None,) * len(photos)
    vectors: dict[PhotoId, FeatureVector] = {}
    for order, (photo, f, found, vec, sh) in enumerate(
        zip(photos, m.facts, m.found, m.vectors, sharps, strict=True)
    ):
        if f is None or found is None or vec is None:
            empty = PhotoVerdict(photo, 0, 0.0, False, (), (), None, None, analyzed=False)
            rows.append(((2, 0.0, order), empty))
            continue
        vectors[photo] = vec
        contrib = contributions(vec, p)
        score = sum(c.amount for c in contrib)
        bad = rejected(found, p)
        main = None if f.main_subject is None else f.main_subject.index
        rel = None if sh is None else 1.0 / sh.ratio
        verdict = PhotoVerdict(
            photo, 0, score, bad, tuple(found), contrib, main, None, sharpness=rel
        )
        rows.append(((1 if bad else 0, -score, order), verdict))
    rows.sort(key=lambda r: r[0])
    placed = [replace(v, rank=rank) for rank, (_, v) in enumerate(rows, start=1)]
    verdicts = tuple(
        replace(v, outcome=o) for v, o in zip(placed, outcomes(placed, p), strict=True)
    )
    verdicts = break_ties(verdicts, vectors, p)
    disputed = any(v.outcome is Outcome.EQUAL for v in verdicts)
    return SeriesRanking(index, verdicts, disputed)


def tie_score(v: FeatureVector, p: RankingParams) -> float:
    """Балл решателя ничьих (RankingParams.tie_break); признака нет — 0."""
    return sum(w * v.values.get(name, 0.0) for name, w in p.tie_break)


def break_ties(
    verdicts: Sequence[PhotoVerdict], vectors: Mapping[PhotoId, FeatureVector], p: RankingParams
) -> tuple[PhotoVerdict, ...]:
    """Лучший и равноценные ему — в порядке балла решателя ничьих (при равном балле — как
    были); они занимают свои прежние места в серии (между ними могут стоять запасные —
    равноценность судится без мелочей при 100 %, а порядок — по полному баллу). Первый из
    них — лучший, остальные — равноценные; прочие кадры не трогаются."""
    if not p.tie_break:
        return tuple(verdicts)
    slots = [i for i, v in enumerate(verdicts) if v.outcome in (Outcome.BEST, Outcome.EQUAL)]
    if len(slots) < 2:
        return tuple(verdicts)
    group = [verdicts[i] for i in slots]
    ordered = sorted(group, key=lambda v: -tie_score(vectors[v.photo], p))
    out = list(verdicts)
    for k, (i, v) in enumerate(zip(slots, ordered, strict=True)):
        out[i] = replace(v, rank=i + 1, outcome=Outcome.BEST if k == 0 else Outcome.EQUAL)
    return tuple(out)
