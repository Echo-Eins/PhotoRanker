"""Объекты в кадре: детекции, лица, позы, собранные из них объекты и цели фокуса.

Поток данных:
    Detections, Faces, Poses — сырые выходы моделей (каждая модель — своя стадия);
    Subjects — объекты, собранные из них: человеку приписаны лицо, поза и глаза,
               животному — поза и глаза из ключевых точек;
    FocusTarget — что именно должно быть резким, по убыванию важности:
               глаз → лицо → голова → тело → объект → заметная область → весь кадр.

Анализ обращается к ключевым точкам только по ролям (KeypointRole), а не по номерам
конкретной модели. Новый вид объектов (например, птицы с ключевыми точками глаз)
подключается новой схемой точек и автоматически получает цели уровня «глаз».
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum, StrEnum

import numpy as np
import numpy.typing as npt

from photoranker.domain._arrays import array_aware_eq, frozen_array
from photoranker.domain.geometry import Box, BoxMask, Disk, Point, Region


def _check_unit(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} должен быть в [0, 1], получено {value}")


class KeypointRole(StrEnum):
    """Смысл ключевой точки вне модели. «Левый» — левый для самого объекта, как в COCO."""

    NOSE = "nose"
    EYE_LEFT = "eye_left"
    EYE_RIGHT = "eye_right"
    EAR_LEFT = "ear_left"
    EAR_RIGHT = "ear_right"
    MOUTH_LEFT = "mouth_left"
    MOUTH_RIGHT = "mouth_right"
    NECK = "neck"
    SHOULDER_LEFT = "shoulder_left"
    SHOULDER_RIGHT = "shoulder_right"
    ELBOW_LEFT = "elbow_left"
    ELBOW_RIGHT = "elbow_right"
    WRIST_LEFT = "wrist_left"
    WRIST_RIGHT = "wrist_right"
    HIP_LEFT = "hip_left"
    HIP_RIGHT = "hip_right"
    KNEE_LEFT = "knee_left"
    KNEE_RIGHT = "knee_right"
    ANKLE_LEFT = "ankle_left"
    ANKLE_RIGHT = "ankle_right"
    PAW_FRONT_LEFT = "paw_front_left"
    PAW_FRONT_RIGHT = "paw_front_right"
    PAW_BACK_LEFT = "paw_back_left"
    PAW_BACK_RIGHT = "paw_back_right"
    TAIL_ROOT = "tail_root"


EYE_ROLES = frozenset({KeypointRole.EYE_LEFT, KeypointRole.EYE_RIGHT})
HEAD_ROLES = frozenset(
    {
        KeypointRole.NOSE,
        KeypointRole.EYE_LEFT,
        KeypointRole.EYE_RIGHT,
        KeypointRole.EAR_LEFT,
        KeypointRole.EAR_RIGHT,
        KeypointRole.MOUTH_LEFT,
        KeypointRole.MOUTH_RIGHT,
    }
)
LIMB_JOINT_ROLES = frozenset(
    {
        KeypointRole.ELBOW_LEFT,
        KeypointRole.ELBOW_RIGHT,
        KeypointRole.WRIST_LEFT,
        KeypointRole.WRIST_RIGHT,
        KeypointRole.KNEE_LEFT,
        KeypointRole.KNEE_RIGHT,
        KeypointRole.ANKLE_LEFT,
        KeypointRole.ANKLE_RIGHT,
    }
)
"""Суставы, по которым кадр нельзя резать краем: классическая ошибка кадрирования."""


@dataclass(frozen=True, slots=True)
class KeypointSchema:
    """Порядок точек конкретной модели: roles[i] — смысл i-й точки."""

    name: str
    roles: tuple[KeypointRole, ...]

    def __post_init__(self) -> None:
        if not self.roles:
            raise ValueError(f"схема {self.name!r} пуста")
        if len(set(self.roles)) != len(self.roles):
            raise ValueError(f"в схеме {self.name!r} роли повторяются")

    def index(self, role: KeypointRole) -> int | None:
        try:
            return self.roles.index(role)
        except ValueError:
            return None


_R = KeypointRole
COCO17 = KeypointSchema(
    "coco17",
    (
        _R.NOSE,
        _R.EYE_LEFT,
        _R.EYE_RIGHT,
        _R.EAR_LEFT,
        _R.EAR_RIGHT,
        _R.SHOULDER_LEFT,
        _R.SHOULDER_RIGHT,
        _R.ELBOW_LEFT,
        _R.ELBOW_RIGHT,
        _R.WRIST_LEFT,
        _R.WRIST_RIGHT,
        _R.HIP_LEFT,
        _R.HIP_RIGHT,
        _R.KNEE_LEFT,
        _R.KNEE_RIGHT,
        _R.ANKLE_LEFT,
        _R.ANKLE_RIGHT,
    ),
)
"""Поза человека в формате COCO (YOLO-pose, RTMPose, ViTPose)."""

AP10K = KeypointSchema(
    "ap10k",
    (
        _R.EYE_LEFT,
        _R.EYE_RIGHT,
        _R.NOSE,
        _R.NECK,
        _R.TAIL_ROOT,
        _R.SHOULDER_LEFT,
        _R.ELBOW_LEFT,
        _R.PAW_FRONT_LEFT,
        _R.SHOULDER_RIGHT,
        _R.ELBOW_RIGHT,
        _R.PAW_FRONT_RIGHT,
        _R.HIP_LEFT,
        _R.KNEE_LEFT,
        _R.PAW_BACK_LEFT,
        _R.HIP_RIGHT,
        _R.KNEE_RIGHT,
        _R.PAW_BACK_RIGHT,
    ),
)
"""Поза четвероногого в формате AP-10K (RTMPose): глаза, нос, шея, корень хвоста, по три
точки на ногу. Передние «локоть» и задние «колено» — суставы ног (роли — как у человека)."""

FACE5 = KeypointSchema(
    "face5",
    (_R.EYE_RIGHT, _R.EYE_LEFT, _R.NOSE, _R.MOUTH_RIGHT, _R.MOUTH_LEFT),
)
"""Пять точек лица в порядке YuNet: правый глаз, левый, кончик носа, правый и левый угол рта
(стороны — самого человека)."""


@dataclass(frozen=True, slots=True, eq=False)
class Keypoints:
    schema: KeypointSchema
    xy: npt.NDArray[np.float32]  # (K, 2), канонический кадр
    confidence: npt.NDArray[np.float32]  # (K,), 0..1

    def __post_init__(self) -> None:
        xy = frozen_array(self.xy, dtype=np.float32, ndim=2, name="Keypoints.xy")
        conf = frozen_array(self.confidence, dtype=np.float32, ndim=1, name="Keypoints.confidence")
        k = len(self.schema.roles)
        if xy.shape != (k, 2) or conf.shape != (k,):
            raise ValueError(
                f"схема {self.schema.name!r} требует {k} точек: "
                f"xy {xy.shape}, confidence {conf.shape}"
            )
        if not np.all(np.isfinite(xy)) or not np.all((conf >= 0) & (conf <= 1)):
            raise ValueError("координаты точек должны быть конечными, уверенность — в [0, 1]")
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "confidence", conf)

    __eq__ = array_aware_eq

    def get(self, role: KeypointRole, min_confidence: float = 0.0) -> Point | None:
        i = self.schema.index(role)
        if i is None or self.confidence[i] < min_confidence:
            return None
        return Point(float(self.xy[i, 0]), float(self.xy[i, 1]))

    def confidence_of(self, role: KeypointRole) -> float:
        i = self.schema.index(role)
        return 0.0 if i is None else float(self.confidence[i])

    def bounds(
        self, roles: Iterable[KeypointRole] | None = None, min_confidence: float = 0.0
    ) -> Box | None:
        """Рамка вокруг уверенных точек с указанными ролями (по умолчанию — всех)."""
        wanted = set(self.schema.roles if roles is None else roles)
        idx = [
            i
            for i, r in enumerate(self.schema.roles)
            if r in wanted and self.confidence[i] >= min_confidence
        ]
        if not idx:
            return None
        pts = self.xy[idx]
        return Box(
            float(pts[:, 0].min()),
            float(pts[:, 1].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].max()),
        )


class SubjectCategory(StrEnum):
    PERSON = "person"
    ANIMAL = "animal"
    OBJECT = "object"


@dataclass(frozen=True, slots=True)
class Detection:
    """Объект, найденный детектором."""

    category: SubjectCategory
    label: str  # класс модели: "person", "dog", "bird", "cup", ...
    box: Box
    score: float
    mask: BoxMask | None = None  # если модель сегментирующая

    def __post_init__(self) -> None:
        _check_unit("score", self.score)
        if self.box.is_empty:
            raise ValueError("рамка детекции пуста")


@dataclass(frozen=True, slots=True)
class Detections:
    model: str  # идентификатор модели и весов
    items: tuple[Detection, ...]


@dataclass(frozen=True, slots=True)
class Pose:
    """Поза одного объекта. Модель позы ищет объекты сама, поэтому у позы своя рамка; с
    находками детектора позы сопоставляются при сборке объектов (Subjects), чтобы поза не
    зависела от детекции и обе модели шли в одной волне."""

    box: Box
    score: float
    keypoints: Keypoints

    def __post_init__(self) -> None:
        _check_unit("score", self.score)
        if self.box.is_empty:
            raise ValueError("рамка позы пуста")


@dataclass(frozen=True, slots=True)
class Poses:
    model: str
    items: tuple[Pose, ...]


@dataclass(frozen=True, slots=True)
class EyeObservation:
    """Глаз: где он и открыт ли. Источник — точки лица (люди) или позы (животные).

    Открытость меряется двумя независимыми способами, потому что ни один не надёжен один
    (замер 2026-10-07): модель недооценивает подмигивание (закрытый глаз — 0,3–0,4 вместо
    ~0,6), а геометрия век путается в очках и при опущенном взгляде. Порог «закрыт» —
    дело находок, по разметке; здесь — только измерения.
    """

    center: Point
    radius: float  # характерный радиус области глаза, пиксели канонического кадра
    openness: float | None  # оценка модели: 0 — закрыт, 1 — открыт; None — не оценивалось
    confidence: float
    aperture: float | None = None  # просвет век / ширина глаза (≈0,3 открыт, <0,15 закрыт)
    # высота видимой тёмной части (зрачок, радужка) в ширинах глаза: при взгляде вниз веки
    # опущены, но радужка видна (≥ 0,07), у закрытого — только ресницы (≤ 0,05)
    iris: float | None = None

    def __post_init__(self) -> None:
        if self.radius <= 0:
            raise ValueError("радиус глаза должен быть положительным")
        if self.openness is not None:
            _check_unit("openness", self.openness)
        if self.aperture is not None and not (math.isfinite(self.aperture) and self.aperture >= 0):
            raise ValueError(f"aperture должен быть конечным и неотрицательным: {self.aperture}")
        _check_unit("confidence", self.confidence)

    def region(self) -> Region:
        return Disk(self.center, self.radius)


@dataclass(frozen=True, slots=True)
class HeadPose:
    """Поворот головы в градусах: рыскание (влево-вправо), тангаж, крен."""

    yaw: float
    pitch: float
    roll: float


@dataclass(frozen=True, slots=True)
class Face:
    box: Box
    score: float
    landmarks: Keypoints | None
    eye_left: EyeObservation | None  # левый глаз самого человека
    eye_right: EyeObservation | None
    head_pose: HeadPose | None = None
    smile: float | None = None  # улыбка (Blendshape, 0..1): прищур от улыбки — норма

    def __post_init__(self) -> None:
        _check_unit("score", self.score)


@dataclass(frozen=True, slots=True)
class Faces:
    model: str
    items: tuple[Face, ...]


@dataclass(frozen=True, slots=True)
class Subject:
    """Объект кадра со всем, что о нём известно. Главный объект выбирается не здесь, а по серии:
    это объект, который есть в большинстве кадров серии примерно на одном месте."""

    index: int  # номер в кадре, по убыванию заметности
    category: SubjectCategory
    label: str
    box: Box
    score: float
    mask: BoxMask | None
    face: Face | None  # только у людей
    keypoints: Keypoints | None  # поза
    eyes: tuple[EyeObservation, ...]  # из лица или из позы; пусто, если глаза не видны
    prominence: float  # заметность в кадре 0..1: размер и положение

    def __post_init__(self) -> None:
        _check_unit("score", self.score)
        _check_unit("prominence", self.prominence)


@dataclass(frozen=True, slots=True)
class Subjects:
    items: tuple[Subject, ...]


class TargetLevel(IntEnum):
    """Уровень цели фокуса: чем меньше число, тем важнее резкость."""

    EYE = 0
    FACE = 1
    HEAD = 2
    BODY = 3
    OBJECT = 4
    SALIENT = 5
    FRAME = 6


@dataclass(frozen=True, slots=True)
class FocusTarget:
    """Что должно быть резким."""

    level: TargetLevel
    region: Region
    subject: int | None  # Subject.index; None — цель без объекта (заметная область, весь кадр)
