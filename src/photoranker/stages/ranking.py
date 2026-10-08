"""Ранжирование кадров каждой серии (analysis.ranking): находки, признаки, лучший кадр."""

from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.analysis.findings import FrameFacts, frame_facts
from photoranker.analysis.ranking import MODEL, RankingParams, rank_series
from photoranker.domain.ranking import ShootRanking
from photoranker.pipeline.roles import EXPOSURE, FOCUS, RANKING, SERIES, SUBJECTS, Role
from photoranker.pipeline.stage import ShootContext, ShootStage


@dataclass(frozen=True)
class RankingStage(ShootStage[ShootRanking]):
    implementation: ClassVar[str] = "ranking.rules"
    version: ClassVar[int] = 2  # 2: экспозиция
    provides: ClassVar[Role[Any]] = RANKING
    requires: ClassVar[tuple[Role[Any], ...]] = (SERIES, FOCUS, SUBJECTS, EXPOSURE)

    settings: RankingParams = RankingParams()

    def run(self, ctx: ShootContext) -> ShootRanking:
        records = {rec.id: rec for rec in ctx.photos}
        items = []
        for series in ctx.require(SERIES).items:
            facts: list[FrameFacts | None] = []
            for pid in series.photos:
                report = ctx.photo_artifact(FOCUS, pid)
                subjects = ctx.photo_artifact(SUBJECTS, pid)
                exposure = ctx.photo_artifact(EXPOSURE, pid)
                rec = records.get(pid)
                if report is None or subjects is None or rec is None:
                    facts.append(None)  # не проанализирован: выводов нет
                    continue
                facts.append(
                    frame_facts(
                        report, subjects, rec.size, self.settings.findings, exposure=exposure
                    )
                )
            items.append(rank_series(series.index, series.photos, facts, self.settings))
        return ShootRanking(MODEL, tuple(items))
