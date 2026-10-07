"""Резкость целей фокуса кадра (analysis.focus)."""

from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.analysis.focus import focus_report, probes_by_face
from photoranker.domain.sharpness import FocusReport
from photoranker.pipeline.roles import (
    FACE_PROBES,
    FACES,
    FOCUS,
    SHARPNESS_MAP,
    SUBJECTS,
    Role,
)
from photoranker.pipeline.stage import PhotoContext, PhotoStage


@dataclass(frozen=True)
class FocusStage(PhotoStage[FocusReport]):
    implementation: ClassVar[str] = "focus.targets"
    version: ClassVar[int] = 2  # 2: масштаб карты кадра в отчёте (frame_scale)
    provides: ClassVar[Role[Any]] = FOCUS
    requires: ClassVar[tuple[Role[Any], ...]] = (SUBJECTS, SHARPNESS_MAP, FACES, FACE_PROBES)

    def run(self, ctx: PhotoContext) -> FocusReport:
        probes = probes_by_face(ctx.require(FACES).items, ctx.require(FACE_PROBES).items)
        return focus_report(ctx.require(SUBJECTS), ctx.require(SHARPNESS_MAP), probes)
