"""Роли артефактов — контракты между стадиями.

Роль — это имя, область (кадр или съёмка) и доменный тип результата. Стадия объявляет,
какую роль производит и какие потребляет; какая реализация стоит за ролью, решает
конфигурация конвейера. Так два эмбеддера или два измерителя резкости сравниваются
сменой конфигурации, а не правкой кода потребителей.
"""

from dataclasses import dataclass
from enum import StrEnum

from photoranker.domain.animals import AnimalPoses
from photoranker.domain.exposure import ExposureReport
from photoranker.domain.people import FaceEmbeddings
from photoranker.domain.ranking import ShootRanking
from photoranker.domain.series import Embedding, SeriesSet
from photoranker.domain.sharpness import FaceProbes, FocusReport, SharpnessMap
from photoranker.domain.subjects import Detections, Faces, Poses, Subjects


class Scope(StrEnum):
    PHOTO = "photo"  # результат на каждый кадр
    SHOOT = "shoot"  # результат на всю съёмку (серии, ранжирование)


@dataclass(frozen=True, slots=True)
class Role[T]:
    name: str
    scope: Scope
    output: type[T]
    # Поля-массивы результата, которые в каталоге лежат в float16 (storage.codec.encode);
    # в памяти они float32 — доменный тип приводит при чтении, и отпечаток стадии не
    # меняется (старые записи float32 читаются так же). Только там, где замер показал, что
    # округление не меняет выводов.
    half: frozenset[str] = frozenset()


# Покадровые
SHARPNESS_MAP = Role("sharpness_map", Scope.PHOTO, SharpnessMap)
DETECTIONS = Role("detections", Scope.PHOTO, Detections)
FACE_DETECTIONS = Role("face_detections", Scope.PHOTO, Faces)  # YuNet: рамки и пять точек
FACES = Role("faces", Scope.PHOTO, Faces)
POSES = Role("poses", Scope.PHOTO, Poses)
FACE_PROBES = Role("face_probes", Scope.PHOTO, FaceProbes)
ANIMALS = Role("animals", Scope.PHOTO, AnimalPoses)  # позы животных и пробы их голов
SUBJECTS = Role("subjects", Scope.PHOTO, Subjects)
# Эмбеддинг серий — в float16: 6912 чисел на кадр, вдвое меньше места. Замер 2026-11-05
# (1609 кадров, 10 размеченных съёмок): сходства уходят не больше чем на 3,5·10⁻⁵, серии
# всех съёмок те же. Смысл кадра (SigLIP 2) остаётся float32: сгустки HDBSCAN от округления
# меняются (56 сгустков, другой состав).
EMBEDDING = Role("embedding", Scope.PHOTO, Embedding, half=frozenset({"vector"}))
SEMANTIC = Role("semantic", Scope.PHOTO, Embedding)  # SigLIP 2: смысл кадра (сгустки, поиск)
FACE_EMBEDDINGS = Role("face_embeddings", Scope.PHOTO, FaceEmbeddings)  # только с узнаванием
FOCUS = Role("focus", Scope.PHOTO, FocusReport)
EXPOSURE = Role("exposure", Scope.PHOTO, ExposureReport)

# На съёмку
SERIES = Role("series", Scope.SHOOT, SeriesSet)
RANKING = Role("ranking", Scope.SHOOT, ShootRanking)
