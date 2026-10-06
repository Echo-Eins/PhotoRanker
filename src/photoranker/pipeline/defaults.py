"""Конвейер по умолчанию. Новые стадии добавляются сюда по мере появления."""

from photoranker.analysis.sharpness import DEFAULT_MAX_MEGAPIXELS
from photoranker.pipeline.pipeline import Pipeline
from photoranker.stages.sharpness import SharpnessMapStage


def default_pipeline(
    *, sharpness_max_megapixels: float | None = DEFAULT_MAX_MEGAPIXELS
) -> Pipeline:
    return Pipeline((SharpnessMapStage(max_megapixels=sharpness_max_megapixels),))
