"""Настройка анализа: конвейер по умолчанию из того, что доступно на этой машине.

Общая для командной строки и веб-интерфейса. Стадии, для которых нет моделей, не
включаются вовсе — вместе со всем, что от них зависит (объекты кадра и цели фокуса
зависят от детекции): иначе запуск падал бы на первом кадре. Причины — в warnings.
"""

from dataclasses import dataclass
from pathlib import Path

from photoranker.analysis.sharpness import DEFAULT_MAX_MEGAPIXELS
from photoranker.assets import (
    DETECTION_ASSETS,
    EMBED_ASSETS,
    FACE_ASSETS,
    PEOPLE_ASSETS,
    SEMANTIC_ASSETS,
    Asset,
    AssetError,
    is_own_build,
    missing,
    required,
    verify_cached,
)
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.models import ModelRuntime, default_models_dir
from photoranker.pipeline.pipeline import Pipeline


@dataclass(frozen=True)
class AnalysisSetup:
    pipeline: Pipeline
    runtime: ModelRuntime | None
    warnings: tuple[str, ...]
    notes: tuple[str, ...] = ()  # сведения, а не предупреждения: в итог анализа не идут


def analysis_setup(
    *,
    sharpness_mp: float | None = DEFAULT_MAX_MEGAPIXELS,
    models_dir: Path | None = None,
    device: str = "auto",
    no_models: bool = False,
    people: bool = False,
) -> AnalysisSetup:
    """people — узнавание людей включено в библиотеке (settings people.enabled)."""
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
        # fp16 — ускорение на видеокарте: без него там fp32 (assets.optional)
        absent_models = missing(required(DETECTION_ASSETS), models_dir)
        if not _onnxruntime_present():
            warnings.append(
                "нет onnxruntime: детекция, поза, объекты и цели фокуса не считаются; "
                "установите photoranker[gpu], [directml] или [cpu] (docs/MODELS.md)"
            )
        elif absent_models:
            names = ", ".join(a.name for a in absent_models)
            warnings.append(
                f"нет моделей {names} в {models_dir}: детекция, поза, объекты и цели фокуса "
                "не считаются; установить — photoranker fetch-models"
            )
        elif wrong := _wrong_versions(DETECTION_ASSETS, models_dir):
            warnings.append(
                f"модели {wrong} в {models_dir} — не закреплённой версии (повреждены или "
                "собраны иначе): детекция, поза, объекты и цели фокуса не считаются; заменить — "
                "photoranker fetch-models --force"
            )
        else:
            runtime = ModelRuntime(models_dir=models_dir, device=device)
    own = [
        a.name
        for a in (*DETECTION_ASSETS, *EMBED_ASSETS, *SEMANTIC_ASSETS)
        if is_own_build(a, models_dir)
    ]
    notes: list[str] = []
    if runtime is not None and own:
        notes.append(
            f"модели {', '.join(own)} — своя сборка (принята fetch-models --own-build по "
            "закреплённым весам и инструментам; байты — не авторской сборки)"
        )
    embed_absent = missing(EMBED_ASSETS, models_dir) or (
        list(EMBED_ASSETS) if _wrong_versions(EMBED_ASSETS, models_dir) else []
    )
    if runtime is not None and not absent and embed_absent:
        warnings.append(
            f"нет эмбеддера кадров {embed_absent[0].name} в {models_dir}: серии по сходству не "
            "строятся, кадры группируются по паузам; установить — photoranker fetch-models"
        )
    semantic_absent = missing(SEMANTIC_ASSETS, models_dir) or (
        list(SEMANTIC_ASSETS) if _wrong_versions(SEMANTIC_ASSETS, models_dir) else []
    )
    if runtime is not None and semantic_absent:
        warnings.append(
            f"нет SigLIP 2 ({semantic_absent[0].name}) в {models_dir}: сгустки по темам "
            "строятся по DINOv2 и без имён; установить — photoranker fetch-models"
        )
    people_absent = missing(PEOPLE_ASSETS, models_dir) if people else []
    if people and people_absent:
        warnings.append(
            f"узнавание людей включено, но нет модели {people_absent[0].name} в {models_dir}: "
            "люди не считаются; установить — photoranker fetch-models"
        )
    pipeline = default_pipeline(
        sharpness_max_megapixels=sharpness_mp,
        detection=runtime is not None,
        faces=not absent,
        embeddings=not embed_absent,
        semantic=not semantic_absent,
        people=people and not people_absent,
    )
    return AnalysisSetup(pipeline, runtime, tuple(warnings), tuple(notes))


def _onnxruntime_present() -> bool:
    from importlib.util import find_spec

    return find_spec("onnxruntime") is not None


def _wrong_versions(assets: tuple[Asset, ...], models_dir: Path) -> str:
    """Имена файлов, не совпавших с закреплённым хэшем (пусто — все верны). Необязательный
    файл (fp16), которого нет, — не ошибка; который есть — сверяется, как остальные."""
    wrong = []
    for asset in assets:
        if not asset.path(models_dir).is_file() and asset not in required([asset]):
            continue
        try:
            verify_cached(asset, models_dir)
        except AssetError:
            wrong.append(asset.name)
    return ", ".join(wrong)
