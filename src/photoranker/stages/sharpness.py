"""Стадия карты резкости кадра."""

import math
from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.analysis.sharpness import DEFAULT_MAX_MEGAPIXELS, SharpnessParams, frame_map
from photoranker.domain.sharpness import SharpnessMap
from photoranker.pipeline.roles import SHARPNESS_MAP, Role
from photoranker.pipeline.stage import PhotoContext, PhotoStage, Resource


@dataclass(frozen=True)
class SharpnessMapStage(PhotoStage[SharpnessMap]):
    """max_megapixels — разрешение карты кадра: любое положительное число мегапикселей или
    None (полное разрешение). Кадр не увеличивается: 8 Мп для 12-Мп камеры — это 8 Мп,
    для 6-Мп — полные 6."""

    implementation: ClassVar[str] = "sharpness.tiled"
    version: ClassVar[int] = 2
    provides: ClassVar[Role[Any]] = SHARPNESS_MAP
    resource: ClassVar[Resource] = Resource.CPU

    settings: SharpnessParams = SharpnessParams()
    max_megapixels: float | None = DEFAULT_MAX_MEGAPIXELS

    def __post_init__(self) -> None:
        mp = self.max_megapixels
        if mp is not None and not (math.isfinite(mp) and mp > 0):
            raise ValueError(f"max_megapixels — положительное число или None, получено {mp!r}")

    def run(self, ctx: PhotoContext) -> SharpnessMap:
        return frame_map(ctx.rgb(), self.settings, self.max_megapixels)
