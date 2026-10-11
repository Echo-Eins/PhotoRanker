"""Эмбеддинг кадра для серий: DINOv2 ViT-B/14 через ONNX Runtime в процессе моделей.

Кадр целиком, без обрезки: вход — рабочая копия, уменьшенная так, чтобы короткая сторона
была short_side, а стороны кратны патчу модели (14 px); DINOv2 принимает такой вход без
искажения пропорций.

Вектор — патчи, усреднённые по сетке 3×3 клеток кадра (pool="grid3"; другие свёртки — в
photoranker_models.runtime.EmbedModel). Замер 2026-10-07 на bench/series, DINOv2-B/14,
среднее Pairwise F1 двух съёмок при лучшем общем пороге: grid3 0,84, cls+grid3 0,81,
cls 0,78, mean 0,78. Вектор класса (cls) знает смысл кадра, но не компоновку: того же
человека крупнее и мельче он считает почти одинаковыми, а правила серий их разделяют.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.assets import DINOV2
from photoranker.domain.geometry import Size
from photoranker.domain.series import Embedding
from photoranker.imaging.decode import RGB8, resize_area
from photoranker.pipeline.models import LoadedModel, ModelSpec, ModelStage
from photoranker.pipeline.roles import EMBEDDING, Role
from photoranker.pipeline.stage import PhotoContext


def embed_size(frame: Size, short_side: int, patch: int) -> Size:
    s = short_side / min(frame.width, frame.height)

    def side(v: int) -> int:
        return max(patch, round(v * s / patch) * patch)

    return Size(side(frame.width), side(frame.height))


def embed_input(rgb: RGB8, short_side: int, patch: int) -> RGB8:
    """Вход эмбеддера из уменьшенной копии кадра (общий для стадии и tools/series_bench.py)."""
    h, w = rgb.shape[:2]
    return resize_area(rgb, embed_size(Size(w, h), short_side, patch))


@dataclass(frozen=True)
class EmbeddingStage(ModelStage[Embedding]):
    implementation: ClassVar[str] = "embed.dinov2"
    # 2: ONNX Runtime (fp32 и на видеокарте) вместо transformers в fp16; векторы те же —
    # косинус с прежними ≥ 0,99997 (docs/F0.md, раздел д).
    version: ClassVar[int] = 2
    provides: ClassVar[Role[Any]] = EMBEDDING

    weights: str = DINOV2  # dinov2-base-fp32.onnx в каталоге моделей (assets.MODEL_ASSETS)
    short_side: int = 224
    patch: int = 14
    pool: str = "grid3"
    batch: int = 16

    def model_spec(self) -> ModelSpec:
        return ModelSpec("embed", self.weights, "embed", half=False)

    def input_side(self) -> int:
        return 1280  # та же рабочая копия, что у детекции и позы

    def predict(self, model: LoadedModel, ctxs: Sequence[PhotoContext]) -> list[Embedding]:
        images = [
            embed_input(ctx.working(self.input_side()).rgb, self.short_side, self.patch)
            for ctx in ctxs
        ]
        vectors = model.embed(images, pool=self.pool)
        return [Embedding(model.model_id, v) for v in vectors]
