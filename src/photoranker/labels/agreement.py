"""Согласие двух разметчиков на одной съёмке — потолок для метрик системы.

Если люди согласны в предпочтениях на 78 %, цель «система ≥ 80 %» бессмысленна; поэтому
согласие считается теми же функциями (photoranker.eval.metrics), что и качество системы.
"""

from dataclasses import dataclass

from photoranker.eval.metrics import (
    BinaryScores,
    PairwiseScores,
    PreferenceScores,
    binary_scores,
    macro_f1,
    pairwise_scores,
    preference_scores,
    weighted_kappa,
)
from photoranker.labels.model import METRIC_GROUPS, Defect, Grade, Level, ShootLabels


@dataclass(frozen=True, slots=True)
class DefectAgreement:
    name: str
    visible: BinaryScores  # уровень 2: виден на экране
    any_level: BinaryScores  # уровень ≥ 1


@dataclass(frozen=True, slots=True)
class Agreement:
    shoot: str
    annotators: tuple[str, str]
    common: int
    only_first: tuple[str, ...]
    only_second: tuple[str, ...]
    series_counts: tuple[int, int]
    series: PairwiseScores
    groups: tuple[DefectAgreement, ...]  # классы Macro-F1: смаз, фокус, экспозиция
    columns: tuple[DefectAgreement, ...]  # все колонки дефектов
    grade_exact: float | None
    grade_kappa: float | None
    preferences: PreferenceScores  # пары, которые оба отнесли к одной серии
    best_series: int  # общих серий, где оба выбрали лучший кадр
    best_agreed: int  # из них лучшие кадры пересекаются
    # У системы — рекомендованные кадры серии: лучший и равноценные ему (Outcome.EQUAL).
    top_series: int = 0  # общих серий с лучшим у первого и рекомендованными у второго
    top_agreed: int = 0  # из них лучший первого — среди рекомендованных
    top_frames: int = 0  # рекомендованных кадров в этих сериях всего

    @property
    def macro_f1_visible(self) -> float | None:
        return macro_f1([g.visible for g in self.groups])


def compare(a: ShootLabels, b: ShootLabels) -> Agreement:
    fa, fb = a.by_file(), b.by_file()
    files = [p.file for p in a.photos if p.file in fb]
    pa = [fa[f] for f in files]
    pb = [fb[f] for f in files]

    def defect_agreement(name: str, check_a: list[int], check_b: list[int]) -> DefectAgreement:
        return DefectAgreement(
            name,
            binary_scores(
                [v >= Level.VISIBLE for v in check_a], [v >= Level.VISIBLE for v in check_b]
            ),
            binary_scores([v >= Level.MINOR for v in check_a], [v >= Level.MINOR for v in check_b]),
        )

    groups = tuple(
        defect_agreement(
            name,
            [max(p.level(d) for d in members) for p in pa],
            [max(p.level(d) for d in members) for p in pb],
        )
        for name, members in METRIC_GROUPS.items()
    )
    columns = tuple(
        defect_agreement(d.value, [p.level(d) for p in pa], [p.level(d) for p in pb])
        for d in Defect
    )

    # Кадры в одной клетке (серия у первого, серия у второго) оба считают одной серией.
    cells = [(x.series, y.series) for x, y in zip(pa, pb, strict=True)]
    preferences = preference_scores(cells, [p.grade for p in pa], [p.grade for p in pb])
    members: dict[tuple[int, int], list[int]] = {}
    for i, cell in enumerate(cells):
        members.setdefault(cell, []).append(i)
    best_series = best_agreed = 0
    for idx in members.values():
        if len(idx) < 2:
            continue
        best_a = {i for i in idx if pa[i].grade is Grade.BEST}
        best_b = {i for i in idx if pb[i].grade is Grade.BEST}
        if best_a and best_b:
            best_series += 1
            best_agreed += bool(best_a & best_b)

    grades = [g.value for g in Grade]
    return Agreement(
        shoot=a.shoot,
        annotators=(a.annotator, b.annotator),
        common=len(files),
        only_first=tuple(p.file for p in a.photos if p.file not in fb),
        only_second=tuple(p.file for p in b.photos if p.file not in fa),
        series_counts=(len({p.series for p in pa}), len({p.series for p in pb})),
        series=pairwise_scores([p.series for p in pa], [p.series for p in pb]),
        groups=groups,
        columns=columns,
        grade_exact=None
        if not files
        else sum(x.grade == y.grade for x, y in zip(pa, pb, strict=True)) / len(files),
        grade_kappa=weighted_kappa(
            [p.grade.value for p in pa], [p.grade.value for p in pb], grades
        ),
        preferences=preferences,
        best_series=best_series,
        best_agreed=best_agreed,
    )


def _num(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def _pct(part: int, whole: int) -> str:
    return "—" if whole == 0 else f"{100 * part / whole:.0f} %"


def format_report(r: Agreement, *, details: bool = False) -> str:
    a, b = r.annotators
    lines = [
        f"Съёмка {r.shoot}: разметчики {a} и {b}, общих кадров {r.common}"
        + (
            f" (только у {a}: {len(r.only_first)}, только у {b}: {len(r.only_second)})"
            if r.only_first or r.only_second
            else ""
        ),
        f"Серии: {a} — {r.series_counts[0]}, {b} — {r.series_counts[1]}; "
        f"Pairwise F1 = {_num(r.series.f1)} (пар в одной серии: {a} {r.series.pairs_reference}, "
        f"{b} {r.series.pairs_predicted}, общих {r.series.pairs_common})",
    ]

    def table(title: str, rows: tuple[DefectAgreement, ...], visible: bool) -> list[str]:
        out = [f"{title:<38}{'F1':>6}{'κ':>7}{'A+':>5}{'B+':>5}{'оба':>5}"]
        for row in rows:
            s = row.visible if visible else row.any_level
            out.append(
                f"  {row.name:<36}{_num(s.f1, 2):>6}{_num(s.kappa, 2):>7}"
                f"{s.positives_reference:>5}{s.positives_predicted:>5}{s.true_positives:>5}"
            )
        return out

    lines.append(f"A — {a}, B — {b}; A+ и B+ — сколько кадров с дефектом у каждого")
    lines += table("Дефекты, уровень 2 (виден на экране)", r.groups, True)
    lines.append(f"  Macro-F1 = {_num(r.macro_f1_visible)}")
    lines += table("Дефекты, уровень ≥ 1", r.groups, False)
    lines.append(f"  Macro-F1 = {_num(macro_f1([g.any_level for g in r.groups]))}")
    if details:
        lines += table("По колонкам, уровень 2", r.columns, True)
        lines += table("По колонкам, уровень ≥ 1", r.columns, False)
    p = r.preferences
    exact = None if r.grade_exact is None else 100 * r.grade_exact
    tie_a = p.decided_predicted - p.comparable  # у a равенство, у b — предпочтение
    tie_b = p.decided_reference - p.comparable
    lines += [
        f"Оценки: точное совпадение {_num(exact, 0)} %, взвешенная κ = {_num(r.grade_kappa, 2)}",
        f"Предпочтения внутри общих серий: пар {p.pairs}, предпочтение есть у обоих "
        f"{p.comparable}, совпало {p.agreed} ({_pct(p.agreed, p.comparable)}); "
        f"равенство только у {a}: {tie_a}, только у {b}: {tie_b}",
        f"Лучший кадр серии совпал: {r.best_agreed} из {r.best_series} "
        f"({_pct(r.best_agreed, r.best_series)})",
    ]
    if r.top_series:
        size = _num(r.top_frames / r.top_series, 1)
        lines.append(
            f"Лучший по разметке — среди рекомендованных {b} (лучший и равноценные ему): "
            f"{r.top_agreed} из {r.top_series} ({_pct(r.top_agreed, r.top_series)}), "
            f"рекомендованных в серии в среднем {size}"
        )
    return "\n".join(lines)
