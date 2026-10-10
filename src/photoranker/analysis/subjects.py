"""Сборка объектов кадра из выходов моделей: детекций, поз и лиц.

Модели независимы (каждая ищет своё), поэтому одна фигура приходит тремя находками; здесь
они сопоставляются:
- поза ↔ человек из детекции — по IoU рамок или по доле уверенных точек позы внутри
  маски человека (рамка позы бывает частью фигуры: у астронавта поза — голова и торс,
  детекция — весь скафандр с руками, IoU 0,36); жадно по убыванию; поза без пары — тоже
  человек (детектор его не нашёл);
- лицо ↔ человек — по близости к голове из позы (среднее уверенных носа и глаз),
  в размерах лица; у человека без уверенной головы — лицо должно лежать внутри его маски
  (или рамки), и из нескольких таких берётся меньший: лицо ребёнка перед взрослым лежит
  и в рамке взрослого. Лицо без пары — отдельный человек (в толпе видны только лица),
  если только оно не лежит на маске животного или предмета: тогда это морда, узор или
  портрет в газете, а не человек (детектор лиц находит лица на кошачьей морде, ступице
  колеса, газетных фото) — кроме уверенного лица (водитель за стеклом машины);
- животные и предметы — как есть; животному достаются точки его позы (stages.animals: поза
  считается по рамке детектора, поэтому сопоставление — по совпадению рамок).

Глаза объекта — из лица (точки сетки), иначе из позы (только уверенные, без оценки
открытости). Заметность — сторона объекта в долях кадра (корень доли площади маски или
рамки), ослабленная к краю кадра вдвое; это порядок объектов кадра, а не выбор главного —
главный выбирается по серии.
"""

import dataclasses
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from photoranker.domain.animals import AnimalPoses
from photoranker.domain.geometry import Box, BoxMask, Point, Size
from photoranker.domain.subjects import (
    Detection,
    Detections,
    EyeObservation,
    Face,
    Faces,
    KeypointRole,
    Keypoints,
    Pose,
    Poses,
    Subject,
    SubjectCategory,
    Subjects,
)

HEAD_ROLES_FOR_POINT = (KeypointRole.NOSE, KeypointRole.EYE_LEFT, KeypointRole.EYE_RIGHT)
HEAD_EXTENT_ROLES = (*HEAD_ROLES_FOR_POINT, KeypointRole.EAR_LEFT, KeypointRole.EAR_RIGHT)
EYE_RADIUS_PER_HEAD = 0.12  # глаз ≈ 0,24 межзрачкового, межзрачковое ≈ половина головы


@dataclass(frozen=True, slots=True)
class MatchParams:
    pose_iou: float = 0.5  # поза и человек детекции — одна фигура
    pose_inside: float = 0.8  # …или такая доля уверенных точек позы внутри его маски
    face_distance: float = 1.0  # лицо дальше от головы позы (в размерах лица) — не её
    keypoint_confidence: float = 0.3  # уверенность точек головы позы
    eye_confidence: float = 0.5  # глаз из позы — только такой уверенности
    # Лицо без пары на маске животного или предмета — не человек, если детектор уверен в нём
    # меньше. Замер 2026-10-09 (Open Images: животные на природе, читающие газеты): 38 таких
    # лиц — морды кошки и птиц, ступица колеса трактора, портреты в газетах и журналах — с
    # уверенностью 0,60–0,86; среди лиц людей на NRW, Apolda и демо таких нет ни одного.
    # 0,9 — тот же порог, с которым стадия лиц оставляет лицо без подтверждения сеткой.
    object_face_score: float = 0.9


def greedy(pairs: Iterable[tuple[float, int, int]]) -> dict[int, int]:
    """Пары (стоимость, a, b) → a ↦ b, жадно по возрастанию стоимости, каждый — не больше
    одного раза. Порядок при равной стоимости — по индексам, детерминированно."""
    out: dict[int, int] = {}
    used: set[int] = set()
    for _, a, b in sorted(pairs):
        if a in out or b in used:
            continue
        out[a] = b
        used.add(b)
    return out


def head_point(kp: Keypoints | None, min_conf: float) -> Point | None:
    if kp is None:
        return None
    pts = [p for r in HEAD_ROLES_FOR_POINT if (p := kp.get(r, min_conf)) is not None]
    if not pts:
        return None
    return Point(sum(p.x for p in pts) / len(pts), sum(p.y for p in pts) / len(pts))


def contains(box: Box, mask: BoxMask | None, point: Point) -> bool:
    if mask is not None:
        return bool(mask.contains_xy(np.array([point.x]), np.array([point.y]))[0])
    return box.contains(point)


def pose_eyes(kp: Keypoints | None, params: MatchParams) -> tuple[EyeObservation, ...]:
    """Уверенные глаза из позы; радиус — по размаху уверенных точек головы."""
    if kp is None:
        return ()
    head = [p for r in HEAD_EXTENT_ROLES if (p := kp.get(r, params.keypoint_confidence))]
    extent = max((a.distance_to(b) for a in head for b in head), default=0.0)
    if extent <= 0:
        return ()
    eyes = []
    for role in (KeypointRole.EYE_RIGHT, KeypointRole.EYE_LEFT):
        p = kp.get(role, params.eye_confidence)
        if p is not None:
            eyes.append(
                EyeObservation(p, EYE_RADIUS_PER_HEAD * extent, None, kp.confidence_of(role))
            )
    return tuple(eyes)


def face_eyes(face: Face) -> tuple[EyeObservation, ...]:
    return tuple(e for e in (face.eye_right, face.eye_left) if e is not None)


def prominence(box: Box, mask: BoxMask | None, frame: Size) -> float:
    area = mask.area if mask is not None else box.area
    side = math.sqrt(max(0.0, min(1.0, area / frame.area)))
    center = frame.frame().center
    half_diagonal = math.hypot(frame.width, frame.height) / 2
    offset = min(1.0, box.center.distance_to(center) / half_diagonal)
    return side * (1.0 - 0.5 * offset)


@dataclass(frozen=True, slots=True)
class _Person:
    box: Box
    score: float
    label: str
    mask: BoxMask | None
    keypoints: Keypoints | None


def inside_fraction(kp: Keypoints, box: Box, mask: BoxMask | None, min_conf: float) -> float:
    """Доля уверенных точек позы внутри маски (или рамки, если маски нет)."""
    ok = kp.confidence >= min_conf
    if not ok.any():
        return 0.0
    xs, ys = kp.xy[ok, 0].astype(np.float64), kp.xy[ok, 1].astype(np.float64)
    inside = mask.contains_xy(xs, ys) if mask is not None else box.contains_xy(xs, ys)
    return float(inside.mean())


def _persons(
    detections: Sequence[Detection], poses: Sequence[Pose], params: MatchParams
) -> list[_Person]:
    pairs = []
    for i, pose in enumerate(poses):
        for j, det in enumerate(detections):
            iou = pose.box.iou(det.box)
            inside = inside_fraction(pose.keypoints, det.box, det.mask, params.keypoint_confidence)
            if iou >= params.pose_iou or (det.mask is not None and inside >= params.pose_inside):
                pairs.append((-(iou + inside), i, j))
    pose_of = {j: i for i, j in greedy(pairs).items()}
    persons = [
        _Person(
            d.box,
            d.score,
            d.label,
            d.mask,
            poses[pose_of[j]].keypoints if j in pose_of else None,
        )
        for j, d in enumerate(detections)
    ]
    matched = set(pose_of.values())
    persons += [
        _Person(p.box, p.score, "person", None, p.keypoints)
        for i, p in enumerate(poses)
        if i not in matched
    ]
    return persons


def _face_owner(
    persons: Sequence[_Person], faces: Sequence[Face], frame: Size, params: MatchParams
) -> dict[int, int]:
    """лицо ↦ человек."""
    pairs = []
    for f, face in enumerate(faces):
        center = face.box.center
        size = max(face.box.width, face.box.height)
        for p, person in enumerate(persons):
            head = head_point(person.keypoints, params.keypoint_confidence)
            if head is not None:
                distance = center.distance_to(head) / size
                if distance <= params.face_distance:
                    pairs.append((distance, f, p))
            elif contains(person.box, person.mask, center):
                pairs.append((1.0 + person.box.area / frame.area, f, p))
    return greedy(pairs)


def _on_any(face: Face, detections: Sequence[Detection]) -> bool:
    """Центр лица лежит на маске (без маски — в рамке) одной из детекций."""
    c = face.box.center
    for d in detections:
        if d.mask is not None:
            if bool(d.mask.contains_xy(np.array([c.x]), np.array([c.y]))[0]):
                return True
        elif d.box.contains(c):
            return True
    return False


def _animal_keypoints(d: Detection, animals: AnimalPoses | None) -> Keypoints | None:
    """Точки позы животного: поза считалась по рамке этой детекции."""
    if animals is None or d.category is not SubjectCategory.ANIMAL:
        return None
    return next((a.keypoints for a in animals.items if a.box == d.box), None)


def assemble(
    detections: Detections,
    poses: Poses,
    faces: Faces,
    frame: Size,
    params: MatchParams,
    animals: AnimalPoses | None = None,
) -> Subjects:
    people = [d for d in detections.items if d.category is SubjectCategory.PERSON]
    others = [d for d in detections.items if d.category is not SubjectCategory.PERSON]
    persons = _persons(people, poses.items, params)
    owner = _face_owner(persons, faces.items, frame, params)
    face_of = {p: f for f, p in owner.items()}

    def subject(
        category: SubjectCategory,
        label: str,
        box: Box,
        score: float,
        mask: BoxMask | None,
        face: Face | None,
        keypoints: Keypoints | None,
        eyes: tuple[EyeObservation, ...],
    ) -> Subject:  # номер — после сортировки
        return Subject(
            0, category, label, box, score, mask, face, keypoints, eyes,
            prominence(box, mask, frame),
        )  # fmt: skip

    found = []
    for p, person in enumerate(persons):
        face = faces.items[face_of[p]] if p in face_of else None
        eyes = face_eyes(face) if face is not None else pose_eyes(person.keypoints, params)
        found.append(
            subject(
                SubjectCategory.PERSON, person.label, person.box, person.score, person.mask,
                face, person.keypoints, eyes,
            )
        )  # fmt: skip
    found += [
        subject(SubjectCategory.PERSON, "face", f.box, f.score, None, f, None, face_eyes(f))
        for i, f in enumerate(faces.items)
        if i not in owner and not (f.score < params.object_face_score and _on_any(f, others))
    ]
    found += [
        subject(
            d.category, d.label, d.box, d.score, d.mask, None, _animal_keypoints(d, animals), ()
        )
        for d in others
    ]
    found.sort(key=lambda s: (-s.prominence, -s.score, s.box.x0, s.box.y0))
    return Subjects(tuple(dataclasses.replace(s, index=i) for i, s in enumerate(found)))
