"""Оценка системы по разметке команды — теми же функциями, что и согласие разметчиков
(labels.agreement.compare): выводы системы записываются как ещё один «разметчик», поэтому
метрики системы и потолок согласия людей меряются одинаково.

Перевод выводов в разметку:
- серия — серия системы;
- оценка — по итогу кадра (Outcome): брак → 1, лучший кадр серии и одиночный кадр без
  брака → 4, равноценный лучшему и запасной → 3, слабый → 2;
- уровень дефекта колонки — по находкам (labels.model.DEFECT_FINDINGS): тяжесть не ниже
  порога колонки — 2 (виден на экране), ниже — 1 (только при 100 %). Видимость система не
  меряет, тяжесть её заменяет; порог по умолчанию — 0,5, свой у каждой колонки подбирает
  калибровка (photoranker calibrate). Глаза — по степени: полузакрыты — 1, закрыты — 2.

Попарные предпочтения — по месту кадра в серии системы (непрерывный порядок), а не по
грубой оценке 1–4: иначе равные «2» у кадров ниже второго места выглядели бы отказом
выбирать. Лучший и равноценные ему (Outcome.EQUAL) — для системы ничья: между ними она не
выбирает, и порядок их мест — не её предпочтение. Кадры без анализа в оценку не входят
(они в списке «только у разметки»).
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from photoranker.domain.findings import Finding, FindingCode
from photoranker.domain.photo import PhotoId, ShootId
from photoranker.domain.ranking import Outcome, ShootRanking
from photoranker.eval.metrics import preference_scores
from photoranker.labels.agreement import Agreement, compare
from photoranker.labels.model import (
    DEFECT_FINDINGS,
    Defect,
    Grade,
    Level,
    PhotoLabel,
    ShootLabels,
)
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import RANKING
from photoranker.storage.catalog import Catalog, shoot_scope
from photoranker.storage.codec import decode

VISIBLE_SEVERITY = 0.5  # тяжесть находки, с которой дефект считается видимым на экране
# Колонка «глаза» — степень, а не видимость (LABELING: 1 — полузакрыты, 2 — закрыты).
CODE_LEVEL: Mapping[FindingCode, Level] = {
    FindingCode.EYES_HALF_CLOSED: Level.MINOR,
    FindingCode.EYES_CLOSED: Level.VISIBLE,
}


@dataclass(frozen=True, slots=True)
class SystemOutput:
    """Выводы системы о кадре."""

    series: int
    rank: int  # место в серии системы, 1 — лучший
    rejected: bool
    findings: tuple[Finding, ...]
    outcome: Outcome | None = None  # None — по месту (выводы прежних версий)


TOP = frozenset({Outcome.BEST, Outcome.EQUAL})  # рекомендованные кадры серии
GRADE_OF: Mapping[Outcome, Grade] = {
    Outcome.BEST: Grade.BEST,
    Outcome.EQUAL: Grade.SPARE,
    Outcome.SPARE: Grade.SPARE,
    Outcome.WEAK: Grade.WEAK,
    Outcome.REJECT: Grade.REJECT,
}


def grade(out: SystemOutput) -> Grade:
    if out.rejected:
        return Grade.REJECT
    if out.outcome is not None:
        return GRADE_OF[out.outcome]
    if out.rank == 1:
        return Grade.BEST
    return Grade.SPARE if out.rank == 2 else Grade.WEAK


def finding_level(f: Finding, visible: float = VISIBLE_SEVERITY) -> Level:
    fixed = CODE_LEVEL.get(f.code)
    if fixed is not None:
        return fixed
    return Level.VISIBLE if f.severity >= visible else Level.MINOR


def defect_levels(
    found: tuple[Finding, ...], visible: Mapping[Defect, float] | None = None
) -> dict[Defect, Level]:
    """visible — с какой тяжести дефект колонки виден на экране (нет колонки — 0,5)."""
    out: dict[Defect, Level] = {}
    for defect, codes in DEFECT_FINDINGS.items():
        threshold = VISIBLE_SEVERITY if visible is None else visible.get(defect, VISIBLE_SEVERITY)
        levels = [finding_level(f, threshold) for f in found if f.code in codes]
        if levels:
            out[defect] = max(levels)
    return out


def system_labels(
    shoot: str,
    name: str,
    outputs: Mapping[str, SystemOutput],
    visible: Mapping[Defect, float] | None = None,
) -> ShootLabels:
    photos = tuple(
        PhotoLabel(file, o.series + 1, grade(o), defect_levels(o.findings, visible), "")
        for file, o in outputs.items()
    )
    return ShootLabels(shoot, name, photos)


def evaluate(
    labels: ShootLabels,
    outputs: Mapping[str, SystemOutput],
    name: str,
    visible: Mapping[Defect, float] | None = None,
) -> Agreement:
    """Разметка — эталон (первый «разметчик»), система — второй."""
    result = compare(labels, system_labels(labels.shoot, name, outputs, visible))
    common = [p for p in labels.photos if p.file in outputs]
    cells = [(p.series, outputs[p.file].series) for p in common]
    top = [outputs[p.file].outcome in TOP for p in common]
    preferences = preference_scores(
        cells,
        [p.grade for p in common],
        [0 if t else -outputs[p.file].rank for p, t in zip(common, top, strict=True)],
    )
    members: dict[tuple[int, int], list[int]] = {}
    for i, cell in enumerate(cells):
        members.setdefault(cell, []).append(i)
    top_series = top_agreed = top_frames = 0
    for idx in members.values():
        best = {i for i in idx if common[i].grade is Grade.BEST}
        chosen = {i for i in idx if top[i]}
        if len(idx) >= 2 and best and chosen:
            top_series += 1
            top_agreed += bool(best & chosen)
            top_frames += len(chosen)
    return replace(
        result,
        preferences=preferences,
        top_series=top_series,
        top_agreed=top_agreed,
        top_frames=top_frames,
    )


def system_outputs(
    catalog: Catalog, shoot: ShootId, pipeline: Pipeline
) -> tuple[str, dict[str, SystemOutput]] | None:
    """Модель и выводы системы по файлам съёмки из каталога (результат RankingStage с
    отпечатком конвейера); None — ранжирования ещё нет: нужен анализ."""
    a = catalog.artifact(shoot_scope(shoot), RANKING.name, pipeline.fingerprint(RANKING))
    if a is None or a.payload is None:
        return None
    ranking = decode(ShootRanking, a.payload)
    files = {rec.id: loc.rel_path for loc, rec in catalog.shoot_photos(shoot)}
    return ranking.model, outputs_of(ranking, files)


def outputs_of(ranking: ShootRanking, files: Mapping[PhotoId, str]) -> dict[str, SystemOutput]:
    """Выводы по файлам; кадры без анализа и кадры, которых больше нет в съёмке, — нет."""
    return {
        files[v.photo]: SystemOutput(s.series, v.rank, v.rejected, v.findings, v.outcome)
        for s in ranking.items
        for v in s.verdicts
        if v.analyzed and v.photo in files
    }
