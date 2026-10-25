"""Замер по решениям фотографа (photoranker eval --from-decisions): насколько выбор системы
совпал с тем, что фотограф в итоге оставил на отобранной в приложении съёмке.

Разметка команды здесь не нужна, поэтому замер доступен на любой отобранной съёмке — но
для итоговых метрик он не годится: фотограф видел подсказки системы, и согласие с ней
завышено (подсказка сдвигает выбор). Годится для разработки — где система ошибается чаще
всего, — и как основа будущей подстройки весов под конкретного фотографа.

Серии — те, что видел фотограф: системы вместе с его правками (сохранённый результат
ранжирования). Предпочтение фотографа — по выбору и звёздам: лучший > оставлен > без
отметки со звёздами > брак; звёзды различают кадры одного выбора. Кадр без выбора и без
звёзд — не решён и в замер не входит.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations, pairwise

from photoranker.analysis.ranking import REJECT_CODES, RankingParams
from photoranker.domain.decisions import Choice, Decision, Disagreement, Feedback
from photoranker.domain.findings import FindingCode
from photoranker.eval.metrics import (
    BinaryScores,
    PreferenceScores,
    binary_scores,
    preference_scores,
)
from photoranker.eval.system import SystemOutput
from photoranker.labels.model import Grade, PhotoLabel, ShootLabels

BASE = {Choice.BEST: 3.0, Choice.KEEP: 2.0, None: 1.0, Choice.REJECT: 0.0}
KEPT = 2.0  # выбор «оставлен» и выше
# Пауза длиннее — фотограф отвлёкся: в активное время отбора она не входит
PAUSE = timedelta(minutes=5)


def active_time(times: Iterable[datetime], pause: timedelta = PAUSE) -> float | None:
    """Активное время отбора, секунды: сумма промежутков между соседними решениями, кроме
    пауз длиннее pause. Время решения — последнее изменение кадра (каталог хранит только
    его), поэтому передумывания укорачивают замер, а не удлиняют. None — решений меньше двух."""
    ordered = sorted(times)
    if len(ordered) < 2:
        return None
    gaps = [(b - a).total_seconds() for a, b in pairwise(ordered)]
    return sum(g for g in gaps if g <= pause.total_seconds())


def user_score(d: Decision | None) -> float | None:
    """Чем больше — тем охотнее фотограф отдал бы кадр; None — кадр не решён."""
    if d is None or (d.choice is None and d.rating == 0):
        return None
    return BASE[d.choice] + d.rating / 10


@dataclass(frozen=True, slots=True)
class DecisionReport:
    shoot: str
    decided: int  # кадров с решением (из проанализированных)
    series: int  # серий системы, где решено хотя бы два кадра
    preferences: PreferenceScores
    best_series: int  # серий, где фотограф оставил хотя бы один кадр
    best_agreed: int  # …и лучший кадр системы — среди оставленных им лучших
    rejects: BinaryScores  # брак фотографа против брака системы
    series_edits: int  # правок серий фотографом
    active_s: float | None = None  # активное время отбора (active_time)

    @property
    def best_rate(self) -> float | None:
        return self.best_agreed / self.best_series if self.best_series else None


def decision_report(
    shoot: str,
    outputs: Mapping[str, SystemOutput],
    decisions: Mapping[str, Decision],
    series_edits: int = 0,
    times: Iterable[datetime] = (),
) -> DecisionReport:
    """outputs и decisions — по файлам съёмки; times — когда принимались решения."""
    scored = {f: s for f, o in outputs.items() if (s := user_score(decisions.get(f))) is not None}
    files = list(scored)
    groups = [outputs[f].series for f in files]
    prefs = preference_scores(groups, [scored[f] for f in files], [-outputs[f].rank for f in files])
    members: dict[int, list[str]] = {}
    for f in files:
        members.setdefault(outputs[f].series, []).append(f)
    best_series = best_agreed = 0
    for series in {o.series for o in outputs.values()}:
        decided = members.get(series, [])
        kept = [f for f in decided if scored[f] >= KEPT]
        if not kept:
            continue
        own = [f for f, o in outputs.items() if o.series == series]
        if len(own) < 2:
            continue  # из одиночки выбирать не из чего
        best_series += 1
        top = max(scored[f] for f in kept)
        system_best = min(own, key=lambda f: outputs[f].rank)
        best_agreed += not outputs[system_best].rejected and scored.get(system_best) == top
    rejects = binary_scores(
        [decisions[f].choice is Choice.REJECT for f in files], [outputs[f].rejected for f in files]
    )
    return DecisionReport(
        shoot,
        len(files),
        sum(1 for g in members.values() if len(g) >= 2),
        prefs,
        best_series,
        best_agreed,
        rejects,
        series_edits,
        active_time(times),
    )


def _pct(part: int, whole: int) -> str:
    return "—" if whole == 0 else f"{100 * part / whole:.0f} %"


def _timing(r: DecisionReport) -> str:
    if r.active_s is None:
        return "Время отбора: не измерить — решений меньше двух"
    if r.active_s <= 0:
        return "Время отбора: не измерить — решения записаны разом (пакетом)"
    minutes = r.active_s / 60
    pace = r.decided / minutes if minutes > 0 else 0.0
    return (
        f"Время отбора: {minutes:.0f} мин активной работы (паузы дольше "
        f"{PAUSE.seconds // 60} мин не в счёт), {pace:.0f} кадров в минуту".replace(".", ",")
    )


def format_decisions(r: DecisionReport) -> str:
    p, b = r.preferences, r.rejects
    lines = [
        f"Съёмка {r.shoot}: кадров с решением {r.decided}, серий, где решены хотя бы два "
        f"кадра, — {r.series}; правок серий фотографом — {r.series_edits}",
        f"Предпочтения внутри серий: сравнимых пар {p.comparable}, совпало {p.agreed} "
        f"({_pct(p.agreed, p.comparable)})",
        f"Лучший кадр системы оставлен фотографом лучшим: {r.best_agreed} из {r.best_series} "
        f"({_pct(r.best_agreed, r.best_series)})",
        f"Брак: у фотографа {b.positives_reference}, у системы {b.positives_predicted}, "
        f"совпало {b.true_positives}",
        _timing(r),
        "Внимание: фотограф видел подсказки системы — согласие завышено; для итоговых метрик "
        "нужна независимая разметка (photoranker eval со сведённым final.csv).",
    ]
    return "\n".join(lines)


# ---- разметка из обычного отбора (calibrate --from-decisions) -----------------------------

GRADE_OF_CHOICE: Mapping[Choice | None, Grade] = {
    Choice.BEST: Grade.BEST,
    Choice.KEEP: Grade.SPARE,
    None: Grade.WEAK,  # без выбора, но со звёздами
    Choice.REJECT: Grade.REJECT,
}
ANNOTATOR = "решения фотографа"


@dataclass(frozen=True, slots=True)
class DecisionLabels:
    """Разметка из решений и несогласий фотографа. Оценка кадра — по выбору; серии — те, что
    он видел (системы с его правками). Пары (лучше, хуже) сверх пар по оценкам: несогласия
    «этот лучше» и звёзды внутри одного выбора. «Отклонить» в обычном отборе — не «брак»
    (отклоняют и слабый момент), поэтому порог брака по решениям не подбирается; а кадры,
    отбракованные системой, но оставленные фотографом или отмеченные им «не брак», — явные
    ошибки брака (false_rejects)."""

    labels: ShootLabels
    series_of: Mapping[str, int]  # файл → серия, которую видел фотограф
    pairs: tuple[tuple[str, str], ...]
    not_reject: frozenset[str]  # файлы, отмеченные «не брак»
    feedback: int  # несогласий всего


def decision_labels(
    shoot: str,
    outputs: Mapping[str, SystemOutput],
    decisions: Mapping[str, Decision],
    feedback: Sequence[Feedback],
    files: Mapping[str, str],
) -> DecisionLabels:
    """outputs, decisions — по файлам; files — photo_id → файл (для несогласий)."""
    scored = {f: s for f, o in outputs.items() if (s := user_score(decisions.get(f))) is not None}
    photos = tuple(
        PhotoLabel(f, outputs[f].series + 1, GRADE_OF_CHOICE[decisions[f].choice], {}, "")
        for f in sorted(scored)
    )
    series_of = {f: o.series for f, o in outputs.items()}
    pairs: list[tuple[str, str]] = []
    for a, b in combinations(sorted(scored), 2):
        da, db = decisions[a], decisions[b]
        if series_of[a] == series_of[b] and da.choice == db.choice and da.rating != db.rating:
            pairs.append((a, b) if da.rating > db.rating else (b, a))
    not_reject = set()
    for f in feedback:
        photo, other = files.get(f.photo), None if f.other is None else files.get(f.other)
        if photo is None or photo not in outputs:
            continue
        if f.kind is Disagreement.PREFER and other is not None and other in outputs:
            pairs.append((photo, other))
        elif f.kind is Disagreement.NOT_REJECT:
            not_reject.add(photo)
    return DecisionLabels(
        ShootLabels(shoot, ANNOTATOR, photos),
        series_of,
        tuple(pairs),
        frozenset(not_reject),
        len(feedback),
    )


def false_rejects(
    outputs: Mapping[str, SystemOutput],
    decisions: Mapping[str, Decision],
    not_reject: Iterable[str],
    p: RankingParams = RankingParams(),
) -> tuple[int, Counter[FindingCode]]:
    """Брак системы, который фотограф оставил (лучший или «оставить») или отметил «не брак»:
    сколько таких кадров и какие находки уводили их в брак — где правила ошибаются в работе."""
    kept = {f for f, d in decisions.items() if d.choice in (Choice.BEST, Choice.KEEP)}
    wrong = [f for f in {*kept, *not_reject} if f in outputs and outputs[f].rejected]
    codes: Counter[FindingCode] = Counter()
    for f in wrong:
        codes.update(
            {x.code for x in outputs[f].findings
             if x.code in REJECT_CODES and x.severity >= p.reject_severity}
        )  # fmt: skip
    return len(wrong), codes


def format_false_rejects(shoot: str, count: int, codes: Counter[FindingCode]) -> str:
    from photoranker.domain.findings import FINDING_TEXT

    if not count:
        return f"Съёмка {shoot}: брака системы, который вы оставили, нет"
    reasons = ", ".join(f"{FINDING_TEXT[c]} — {n}" for c, n in codes.most_common())
    return (
        f"Съёмка {shoot}: брак системы, который вы оставили или отметили «не брак», — "
        f"{count}; причины: {reasons}"
    )
