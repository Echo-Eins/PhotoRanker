"""Объекты кадра: сопоставление детекций, поз и лиц (analysis.subjects)."""

from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.analysis.subjects import MatchParams, assemble
from photoranker.domain.subjects import Subjects
from photoranker.pipeline.roles import DETECTIONS, FACES, POSES, SUBJECTS, Role
from photoranker.pipeline.stage import PhotoContext, PhotoStage


@dataclass(frozen=True)
class SubjectsStage(PhotoStage[Subjects]):
    implementation: ClassVar[str] = "subjects.match"
    version: ClassVar[int] = 2  # 2: лицо без пары на животном или предмете — не человек
    provides: ClassVar[Role[Any]] = SUBJECTS
    requires: ClassVar[tuple[Role[Any], ...]] = (DETECTIONS, POSES, FACES)

    matching: MatchParams = MatchParams()

    def run(self, ctx: PhotoContext) -> Subjects:
        return assemble(
            ctx.require(DETECTIONS), ctx.require(POSES), ctx.require(FACES), ctx.record.size,
            self.matching,
        )  # fmt: skip
