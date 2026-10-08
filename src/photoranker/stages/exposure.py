"""Тона кадра, фона и объектов (analysis.exposure)."""

from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.analysis.exposure import exposure_report
from photoranker.domain.exposure import ExposureReport
from photoranker.pipeline.roles import EXPOSURE, SUBJECTS, Role
from photoranker.pipeline.stage import PhotoContext, PhotoStage


@dataclass(frozen=True)
class ExposureStage(PhotoStage[ExposureReport]):
    implementation: ClassVar[str] = "exposure.tones"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = EXPOSURE
    requires: ClassVar[tuple[Role[Any], ...]] = (SUBJECTS,)

    working_side: int = 1280  # та же копия, что у детектора и позы

    def run(self, ctx: PhotoContext) -> ExposureReport:
        w = ctx.working(self.working_side)
        return exposure_report(w.rgb, w.to_canonical, ctx.require(SUBJECTS))
