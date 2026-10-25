"""Конвейер по умолчанию. Новые стадии добавляются сюда по мере появления."""

from photoranker.analysis.sharpness import DEFAULT_MAX_MEGAPIXELS
from photoranker.pipeline.pipeline import AnyStage, Pipeline
from photoranker.stages.animals import AnimalStage
from photoranker.stages.detection import YoloDetectionStage
from photoranker.stages.embedding import EmbeddingStage
from photoranker.stages.exposure import ExposureStage
from photoranker.stages.face_embeddings import FaceEmbeddingStage
from photoranker.stages.faces import FaceDetectionStage, FaceStage
from photoranker.stages.focus import FocusStage
from photoranker.stages.pose import YoloPoseStage
from photoranker.stages.probes import FaceProbeStage
from photoranker.stages.ranking import RankingStage
from photoranker.stages.semantic import SemanticStage
from photoranker.stages.series import SeriesStage
from photoranker.stages.sharpness import SharpnessMapStage
from photoranker.stages.subjects import SubjectsStage


def default_pipeline(
    *,
    sharpness_max_megapixels: float | None = DEFAULT_MAX_MEGAPIXELS,
    detection: bool = True,
    faces: bool = True,
    embeddings: bool = True,
    semantic: bool = True,
    people: bool = False,
) -> Pipeline:
    """people — узнавание людей включено в библиотеке: эмбеддинги лиц SFace считаются."""
    stages: list[AnyStage] = [SharpnessMapStage(max_megapixels=sharpness_max_megapixels)]
    if faces:
        stages += [FaceDetectionStage(), FaceStage(), FaceProbeStage()]
    if faces and people:
        stages.append(FaceEmbeddingStage())
    if detection:
        stages += [YoloDetectionStage(), YoloPoseStage()]
    if detection and faces:
        stages += [AnimalStage(), SubjectsStage(), FocusStage(), ExposureStage()]
    if detection and faces and embeddings:  # серии берут крупность из объектов кадра
        stages += [EmbeddingStage(), SeriesStage(), RankingStage()]
    if detection and semantic:  # смысл кадра: сгустки по темам и их имена (процесс моделей)
        stages.append(SemanticStage())
    return Pipeline(tuple(stages))
