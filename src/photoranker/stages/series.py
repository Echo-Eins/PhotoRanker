"""Серии похожих кадров на всю съёмку (analysis.series): сходство эмбеддингов и крупность
главного человека из объектов кадра."""

from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.analysis.series import Frame, SeriesParams, find_series, subject_scale
from photoranker.domain.series import Series, SeriesSet
from photoranker.pipeline.roles import EMBEDDING, SERIES, SUBJECTS, Role
from photoranker.pipeline.stage import ShootContext, ShootStage
from photoranker.storage.catalog import capture_sort_key


@dataclass(frozen=True)
class SeriesStage(ShootStage[SeriesSet]):
    implementation: ClassVar[str] = "series.similarity"
    version: ClassVar[int] = 2  # 2: крупность главного человека (правило 3)
    provides: ClassVar[Role[Any]] = SERIES
    requires: ClassVar[tuple[Role[Any], ...]] = (EMBEDDING, SUBJECTS)

    settings: SeriesParams = SeriesParams()

    def run(self, ctx: ShootContext) -> SeriesSet:
        frames, alone = [], []
        for rec in ctx.photos:
            emb = ctx.photo_artifact(EMBEDDING, rec.id)
            if emb is None:  # эмбеддинга нет (ошибка анализа) — кадр сам себе серия
                alone.append(rec)
                continue
            subjects = ctx.photo_artifact(SUBJECTS, rec.id)  # нет — крупность не мерится
            frames.append(
                Frame(
                    rec.id,
                    capture_sort_key(rec.capture),
                    rec.capture.camera.key,
                    rec.size.width,
                    rec.size.height,
                    emb.vector,
                    None
                    if subjects is None
                    else subject_scale(subjects, rec.size.height, self.settings.main_dominance),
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
