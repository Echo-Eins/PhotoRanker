"""Серии похожих кадров на всю съёмку (analysis.series): сходство эмбеддингов, крупность и
состав людей из объектов кадра (analysis.people)."""

from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.analysis import people, series
from photoranker.analysis.people import frame_people
from photoranker.analysis.series import Frame, SeriesParams, find_series
from photoranker.domain.series import Series, SeriesSet
from photoranker.pipeline.roles import EMBEDDING, SERIES, SUBJECTS, Role
from photoranker.pipeline.stage import ShootContext, ShootStage, source_digest
from photoranker.storage.catalog import capture_sort_key


@dataclass(frozen=True)
class SeriesStage(ShootStage[SeriesSet]):
    implementation: ClassVar[str] = "series.similarity"
    # 2: крупность (правило 3); 3: люди сопоставляются, состав (2); 4: мимолётный состав;
    # 5: прохожий по развороту корпуса (LABELING v1.1)
    version: ClassVar[int] = 5
    provides: ClassVar[Role[Any]] = SERIES
    requires: ClassVar[tuple[Role[Any], ...]] = (EMBEDDING, SUBJECTS)

    settings: SeriesParams = SeriesParams()

    def params(self) -> dict[str, object]:
        """Правки правил серий меняют отпечаток сами: в параметрах хэш их исходников."""
        return {**super().params(), "rules": source_digest(series, people)}

    def run(self, ctx: ShootContext) -> SeriesSet:
        frames, alone = [], []
        for rec in ctx.photos:
            emb = ctx.photo_artifact(EMBEDDING, rec.id)
            if emb is None:  # эмбеддинга нет (ошибка анализа) — кадр сам себе серия
                alone.append(rec)
                continue
            subjects = ctx.photo_artifact(SUBJECTS, rec.id)  # нет — люди не сравниваются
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
                    else frame_people(subjects, rec.size, self.settings.people),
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
