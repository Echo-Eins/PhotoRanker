"""Серии похожих кадров на всю съёмку (analysis.series): сходство эмбеддингов, крупность и
состав людей из объектов кадра (analysis.people)."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any, ClassVar

from photoranker.analysis import clock, people, series
from photoranker.analysis.clock import ClockFrame, camera_offsets
from photoranker.analysis.people import frame_people
from photoranker.analysis.series import Frame, SeriesParams, find_series
from photoranker.domain.edits import apply_edits
from photoranker.domain.photo import PhotoId
from photoranker.domain.series import Series, SeriesBoundary, SeriesSet
from photoranker.pipeline.roles import EMBEDDING, SERIES, SUBJECTS, Role
from photoranker.pipeline.stage import ShootContext, ShootStage, source_digest
from photoranker.storage.catalog import capture_sort_key

EDITED = SeriesBoundary("edit", None)


@dataclass(frozen=True)
class SeriesStage(ShootStage[SeriesSet]):
    implementation: ClassVar[str] = "series.similarity"
    # 2: крупность (правило 3); 3: люди сопоставляются, состав (2); 4: мимолётный состав;
    # 5: прохожий по развороту корпуса (LABELING v1.1); 6: правки пользователя поверх;
    # 7: причина границы и самое слабое звено серии — для объяснения и сомнительных границ;
    # 8: часы камер — серии разных камер по поправленному времени; 9: порог сходства под
    # съёмку (analysis.series.stream_threshold), крупность — по группе и телам
    version: ClassVar[int] = 9
    provides: ClassVar[Role[Any]] = SERIES
    requires: ClassVar[tuple[Role[Any], ...]] = (EMBEDDING, SUBJECTS)
    # перенос кадра между сериями, разделение, объединение (docs/GROUPS.md, раздел 3):
    # ранжирование идёт по исправленным сериям
    uses_edits: ClassVar[str | None] = "series"

    settings: SeriesParams = SeriesParams()

    def params(self) -> dict[str, object]:
        """Правки правил серий меняют отпечаток сами: в параметрах хэш их исходников."""
        return {**super().params(), "rules": source_digest(series, people, clock)}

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
        clocks = camera_offsets(
            [ClockFrame(f.camera, f.time, f.vector) for f in frames if f.time is not None],
            self.settings.clock,
        )
        segments = find_series(frames, self.settings, {c.camera: c.offset_s for c in clocks})
        items = [
            Series(
                0, tuple(f.photo for f in s.frames), s.cohesion, s.boundary, s.weakest, s.threshold
            )
            for s in segments
        ]
        items += [Series(0, (rec.id,), 1.0) for rec in alone]
        order = {rec.id: i for i, rec in enumerate(ctx.photos)}
        edits = ctx.edits("series")
        if edits:
            auto = {s.photos: s for s in items}
            vectors = {f.photo: f.vector for f in frames}
            edited = apply_edits([list(s.photos) for s in items], edits)
            items = []
            for group in edited:
                photos = tuple(sorted((PhotoId(p) for p in group), key=order.__getitem__))
                same = auto.get(photos)
                if same is None:  # серию собрала правка: граница — решение пользователя
                    same = Series(0, photos, _cohesion(photos, vectors), EDITED, None)
                items.append(same)
        # по поправленному времени первого кадра (часы камер), без времени — в конце
        shift = {c.camera: c.offset_s for c in clocks}
        start = {}
        for rec in ctx.photos:
            t = capture_sort_key(rec.capture)
            start[rec.id] = (
                t is None,
                (t or 0.0) + shift.get(rec.capture.camera.key, 0.0),
                order[rec.id],
            )
        items.sort(key=lambda s: start[s.photos[0]])
        return SeriesSet(
            self.implementation,
            tuple(replace(s, index=i) for i, s in enumerate(items)),
            tuple(clocks),
        )


def _cohesion(photos: tuple[PhotoId, ...], vectors: Mapping[PhotoId, Any]) -> float:
    """Среднее сходство соседних кадров серии, собранной правкой (как у автоматической)."""
    sims = [
        float(vectors[a] @ vectors[b]) for a, b in pairwise(photos) if a in vectors and b in vectors
    ]
    return sum(sims) / len(sims) if sims else 1.0
