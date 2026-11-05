"""Ранжирование кадров каждой серии (analysis.ranking): находки, признаки, лучший кадр."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.analysis import findings, people
from photoranker.analysis import ranking as rules
from photoranker.analysis.findings import FrameInput, series_facts
from photoranker.analysis.ranking import MODEL, RankingParams, rank_series
from photoranker.domain.photo import PhotoId, PhotoRecord
from photoranker.domain.ranking import ShootRanking
from photoranker.pipeline.roles import (
    EMBEDDING,
    EXPOSURE,
    FOCUS,
    RANKING,
    SERIES,
    SUBJECTS,
    Role,
)
from photoranker.pipeline.stage import ShootContext, ShootStage, source_digest


@dataclass(frozen=True)
class RankingStage(ShootStage[ShootRanking]):
    implementation: ClassVar[str] = "ranking.rules"
    # 2: экспозиция; 3: главный объект и уровень цели — по серии; 4: смаз и экспозиция — у
    # живых; 5: закрытые глаза не-главного — ниже порога брака, решатель ничьих
    # (RankingParams.tie_break). Правки правил меняют отпечаток и без версии: в параметрах
    # хэш их исходников.
    version: ClassVar[int] = 5
    provides: ClassVar[Role[Any]] = RANKING
    requires: ClassVar[tuple[Role[Any], ...]] = (SERIES, FOCUS, SUBJECTS, EXPOSURE, EMBEDDING)

    settings: RankingParams = RankingParams()

    def params(self) -> dict[str, object]:
        return {**super().params(), "rules": source_digest(findings, people, rules)}

    def run(self, ctx: ShootContext) -> ShootRanking:
        records = {rec.id: rec for rec in ctx.photos}
        items = []
        for series in ctx.require(SERIES).items:
            frames = frame_inputs(ctx, series.photos, records)
            facts = series_facts(frames, self.settings.findings)
            items.append(rank_series(series.index, series.photos, facts, self.settings))
        return ShootRanking(MODEL, tuple(items))


def frame_inputs(
    ctx: ShootContext, photos: Sequence[PhotoId], records: Mapping[PhotoId, PhotoRecord]
) -> list[FrameInput | None]:
    """Измерения кадров серии; None — кадр не проанализирован: выводов о нём нет. Общее для
    стадии и калибровки (eval.calibrate): веса учатся на тех же входах, что ранжируют."""
    frames: list[FrameInput | None] = []
    for pid in photos:
        report = ctx.photo_artifact(FOCUS, pid)
        subjects = ctx.photo_artifact(SUBJECTS, pid)
        rec = records.get(pid)
        if report is None or subjects is None or rec is None:
            frames.append(None)
            continue
        embedding = ctx.photo_artifact(EMBEDDING, pid)
        frames.append(
            FrameInput(
                report, subjects, rec.size, ctx.photo_artifact(EXPOSURE, pid),
                None if embedding is None else embedding.vector,
            )
        )  # fmt: skip
    return frames
