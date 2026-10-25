"""Резкость целей фокуса кадра (analysis.focus)."""

from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.analysis.focus import box_key, focus_report, probes_by_face
from photoranker.domain.sharpness import FocusReport
from photoranker.pipeline.roles import (
    ANIMALS,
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
    # 2: масштаб карты кадра в отчёте (frame_scale); 3, 4: глаз и голова животного по
    # пробе головы (4 — голова только внутри маски тела); 5: баланс краёв в направленности
    version: ClassVar[int] = 5
    provides: ClassVar[Role[Any]] = FOCUS
    requires: ClassVar[tuple[Role[Any], ...]] = (
        SUBJECTS, SHARPNESS_MAP, FACES, FACE_PROBES, ANIMALS,
    )  # fmt: skip

    def run(self, ctx: PhotoContext) -> FocusReport:
        probes = probes_by_face(ctx.require(FACES).items, ctx.require(FACE_PROBES).items)
        heads = {box_key(a.box): a.probe for a in ctx.require(ANIMALS).items if a.probe is not None}
        return focus_report(ctx.require(SUBJECTS), ctx.require(SHARPNESS_MAP), probes, heads)
