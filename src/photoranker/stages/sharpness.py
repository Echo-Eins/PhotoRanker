"""Стадия карты резкости кадра: на процессоре (analysis.sharpness) или ядром на видеокарте
(photoranker_models.sharpness) — карта одна и та же до округления float32."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, ClassVar

from photoranker.analysis.sharpness import DEFAULT_MAX_MEGAPIXELS, SharpnessParams, frame_map
from photoranker.analysis.sharpness.compute import kernel_params, map_from_kernel
from photoranker.analysis.sharpness.maps import analysis_size
from photoranker.domain.sharpness import SharpnessMap
from photoranker.pipeline.models import LoadedModel, ModelSpec
from photoranker.pipeline.roles import SHARPNESS_MAP, Role
from photoranker.pipeline.stage import PhotoContext, PhotoStage, Resource

# Карта крупнее — только на процессоре (полосами): на видеокарте у ядра на кадр 8 Мп ~0,3 ГБ
# промежуточных массивов, у полного разрешения 60-Мп кадра было бы больше 2 ГБ.
GPU_MAX_PIXELS = 24_000_000
GPU_MIN_SIDE = 64  # мельче — на процессоре: доли миллисекунды, ядро не окупается


@dataclass(frozen=True)
class SharpnessMapStage(PhotoStage[SharpnessMap]):
    """max_megapixels — разрешение карты кадра: любое положительное число мегапикселей или
    None (полное разрешение). Кадр не увеличивается: 8 Мп для 12-Мп камеры — это 8 Мп,
    для 6-Мп — полные 6."""

    implementation: ClassVar[str] = "sharpness.tiled"
    # 3: гистерезис Кэнни по всему кадру, а не по полосам (общий с ядром видеокарты)
    version: ClassVar[int] = 3
    provides: ClassVar[Role[Any]] = SHARPNESS_MAP
    resource: ClassVar[Resource] = Resource.CPU
    resources: ClassVar[tuple[Resource, ...]] = (Resource.CPU, Resource.GPU)

    settings: SharpnessParams = SharpnessParams()
    max_megapixels: float | None = DEFAULT_MAX_MEGAPIXELS
    batch: int = 4

    def __post_init__(self) -> None:
        mp = self.max_megapixels
        if mp is not None and not (math.isfinite(mp) and mp > 0):
            raise ValueError(f"max_megapixels — положительное число или None, получено {mp!r}")

    def params(self) -> dict[str, object]:
        # пачка — дело исполнения, а не результата: в отпечаток не входит
        return {k: v for k, v in super().params().items() if k != "batch"}

    def run(self, ctx: PhotoContext) -> SharpnessMap:
        return frame_map(ctx.rgb(), self.settings, self.max_megapixels)

    # ---- на видеокарте (исполнитель моделей) ----

    def model_spec(self) -> ModelSpec:
        params = asdict(kernel_params(self.settings))
        return ModelSpec("sharpness", "", "sharpness", half=False, options=(("params", params),))

    def input_side(self) -> int:
        return 0  # кадр в полном разрешении

    def batch_size(self) -> int:
        return max(1, self.batch)

    def predict(self, model: LoadedModel, ctxs: Sequence[PhotoContext]) -> list[SharpnessMap]:
        out: list[SharpnessMap | None] = [None] * len(ctxs)
        todo = []
        for i, ctx in enumerate(ctxs):
            frame = ctx.record.size
            size = analysis_size(frame, self.max_megapixels)
            small = min(size.width, size.height) < GPU_MIN_SIDE
            if small or size.width * size.height > GPU_MAX_PIXELS:
                out[i] = self.run(ctx)
            else:
                todo.append((i, ctx, frame, size))
        if todo:
            results = model.sharpness(
                [ctx.rgb() for _, ctx, _, _ in todo], [(s.width, s.height) for *_, s in todo]
            )
            for (i, _, frame, size), result in zip(todo, results, strict=True):
                out[i] = map_from_kernel(result, self.settings, frame, size)
        return [m for m in out if m is not None]
