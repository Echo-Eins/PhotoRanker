"""Смысловой вектор кадра: SigLIP 2 base-patch16-256 через ONNX Runtime в процессе моделей
(docs/GROUPS.md, раздел 5).

Вектор нужен тематическим сгусткам («закаты», «собаки», «еда») — DINOv2 grid3 серий
чувствителен к компоновке и для тем не годится — и их именам: он сравним с векторами
подсказок словаря (siglip2-vocab-ru.npz), а в Ф5 — с запросом поиска. Вход модели — кадр
целиком, сжатый до 256×256 без сохранения пропорций, как при обучении SigLIP.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import cv2
import numpy as np

from photoranker.assets import SIGLIP_VISION
from photoranker.domain.series import Embedding
from photoranker.imaging.decode import RGB8
from photoranker.pipeline.models import LoadedModel, ModelSpec, ModelStage
from photoranker.pipeline.roles import SEMANTIC, Role
from photoranker.pipeline.stage import PhotoContext


@dataclass(frozen=True)
class SemanticStage(ModelStage[Embedding]):
    implementation: ClassVar[str] = "semantic.siglip2"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = SEMANTIC

    weights: str = SIGLIP_VISION  # siglip2-base-patch16-256-vision-fp32.onnx (assets)
    side: int = 256
    batch: int = 16

    def square(self, rgb: RGB8) -> RGB8:
        """Кадр целиком, сжатый до side×side (как при обучении SigLIP)."""
        out = cv2.resize(rgb, (self.side, self.side), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(out, dtype=np.uint8)

    def model_spec(self) -> ModelSpec:
        return ModelSpec("siglip", self.weights, "embed", half=False)

    def input_side(self) -> int:
        return 1280  # та же рабочая копия, что у детекции, позы и эмбеддинга серий

    def predict(self, model: LoadedModel, ctxs: Sequence[PhotoContext]) -> list[Embedding]:
        images = [self.square(ctx.working(self.input_side()).rgb) for ctx in ctxs]
        vectors = model.embed(images, pool="")
        return [Embedding(model.model_id, v) for v in vectors]
