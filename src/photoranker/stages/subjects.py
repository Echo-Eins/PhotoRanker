"""Объекты кадра: сопоставление детекций, поз и лиц (analysis.subjects)."""

from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.analysis.subjects import MatchParams, assemble
from photoranker.domain.subjects import Subjects
from photoranker.pipeline.roles import ANIMALS, DETECTIONS, FACES, POSES, SUBJECTS, Role
from photoranker.pipeline.stage import PhotoContext, PhotoStage


@dataclass(frozen=True)
class SubjectsStage(PhotoStage[Subjects]):
    implementation: ClassVar[str] = "subjects.match"
    # 2: лицо без пары на животном или предмете — не человек; 3: точки позы животных
    version: ClassVar[int] = 3
    provides: ClassVar[Role[Any]] = SUBJECTS
    requires: ClassVar[tuple[Role[Any], ...]] = (DETECTIONS, POSES, FACES, ANIMALS)

    matching: MatchParams = MatchParams()

    def run(self, ctx: PhotoContext) -> Subjects:
        return assemble(
            ctx.require(DETECTIONS), ctx.require(POSES), ctx.require(FACES), ctx.record.size,
            self.matching, ctx.require(ANIMALS),
        )  # fmt: skip
