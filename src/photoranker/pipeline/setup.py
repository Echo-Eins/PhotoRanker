"""Настройка анализа: конвейер по умолчанию из того, что доступно на этой машине.

Общая для командной строки и веб-интерфейса. Стадии, для которых нет моделей, не
включаются вовсе — вместе со всем, что от них зависит (объекты кадра и цели фокуса
зависят от детекции): иначе запуск падал бы на первом кадре. Причины — в warnings.
"""

from dataclasses import dataclass
from pathlib import Path

from photoranker.analysis.sharpness import DEFAULT_MAX_MEGAPIXELS
from photoranker.assets import EMBED_ASSETS, FACE_ASSETS, missing
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.models import ModelRuntime, default_model_python, default_models_dir
from photoranker.pipeline.pipeline import Pipeline
from photoranker.stages.detection import YoloDetectionStage
from photoranker.stages.pose import YoloPoseStage


@dataclass(frozen=True)
class AnalysisSetup:
    pipeline: Pipeline
    runtime: ModelRuntime | None
    warnings: tuple[str, ...]


def analysis_setup(
    *,
    sharpness_mp: float | None = DEFAULT_MAX_MEGAPIXELS,
    models_dir: Path | None = None,
    model_python: Path | None = None,
    device: str = "auto",
    no_models: bool = False,
) -> AnalysisSetup:
    models_dir = models_dir or default_models_dir()
    warnings = []
    absent = missing(FACE_ASSETS, models_dir)
    if absent:
        names = ", ".join(a.name for a in absent)
        warnings.append(
            f"нет файлов моделей лиц в {models_dir} ({names}): лица, пробы лиц, объекты, "
            "цели фокуса и серии по сходству не считаются; скачать — photoranker fetch-models"
        )
    runtime = None
    if not no_models:
        python = model_python or default_model_python()
        weights = [YoloDetectionStage().weights, YoloPoseStage().weights]
        absent_weights = [w for w in weights if not (models_dir / w).is_file()]
        if python is None:
            warnings.append(
                "среда моделей не найдена (.venv-models или $PHOTORANKER_MODEL_PYTHON): "
                "детекция, поза, объекты и цели фокуса не считаются; настройка — docs/MODELS.md"
            )
        elif absent_weights:
            warnings.append(
                f"нет весов {', '.join(absent_weights)} в {models_dir}: детекция, поза, объекты "
                "и цели фокуса не считаются; скачать — python3.12 tools/models_env.py"
            )
        else:
            runtime = ModelRuntime(python=python, models_dir=models_dir, device=device)
    embed_absent = missing(EMBED_ASSETS, models_dir)
    if runtime is not None and not absent and embed_absent:
        warnings.append(
            f"нет эмбеддера кадров в {models_dir} ({embed_absent[0].name.split('/')[0]}): серии "
            "по сходству не строятся, кадры группируются по паузам; скачать — "
            "photoranker fetch-models"
        )
    pipeline = default_pipeline(
        sharpness_max_megapixels=sharpness_mp,
        detection=runtime is not None,
        faces=not absent,
        embeddings=not embed_absent,
    )
    return AnalysisSetup(pipeline, runtime, tuple(warnings))
