"""Серии похожих кадров на всю съёмку (analysis.series)."""

from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.analysis.series import Frame, SeriesParams, find_series
from photoranker.domain.series import Series, SeriesSet
from photoranker.pipeline.roles import EMBEDDING, SERIES, Role
from photoranker.pipeline.stage import ShootContext, ShootStage
from photoranker.storage.catalog import capture_sort_key


@dataclass(frozen=True)
class SeriesStage(ShootStage[SeriesSet]):
    implementation: ClassVar[str] = "series.similarity"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = SERIES
    requires: ClassVar[tuple[Role[Any], ...]] = (EMBEDDING,)

    settings: SeriesParams = SeriesParams()

    def run(self, ctx: ShootContext) -> SeriesSet:
        frames, alone = [], []
        for rec in ctx.photos:
            emb = ctx.photo_artifact(EMBEDDING, rec.id)
            if emb is None:  # эмбеддинга нет (ошибка анализа) — кадр сам себе серия
                alone.append(rec)
                continue
            frames.append(
                Frame(
                    rec.id,
                    capture_sort_key(rec.capture),
                    rec.capture.camera.key,
                    rec.size.width,
                    rec.size.height,
                    emb.vector,
                )
            )
        segments = find_series(frames, self.settings)
        items = [Series(0, tuple(f.photo for f in s.frames), s.cohesion) for s in segments]
        items += [Series(0, (rec.id,), 1.0) for rec in alone]
        order = {rec.id: i for i, rec in enumerate(ctx.photos)}
        items.sort(key=lambda s: order[s.photos[0]])
        return SeriesSet(
            self.implementation,
            tuple(Series(i, s.photos, s.cohesion) for i, s in enumerate(items)),
        )
