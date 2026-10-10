"""Цели фокуса кадра и их резкость.

Цели объекта — по убыванию важности (TargetLevel):
- EYE — глаза из сетки лица: круг 1,5 радиуса глаза (половины его ширины) — веки и
  ресницы; у животного — уверенные глаза позы AP-10K (analysis.animals.eye_disks). Глаза
  только по детектору или по позе человека в цели не идут: без пробы их мерить не по чему —
  на карте кадра 8 Мп глаз меньше плитки, и цифра описывала бы лоб и щёку. У животного
  своя проба головы, поэтому его глаз — цель;
- FACE — рамка лица;
- HEAD — голова по точкам позы, если лица нет (затылок, профиль, мелкое лицо):
  квадрат 1,5 размаха уверенных точек головы вокруг их среднего; у животного — по глазам и
  носу (analysis.animals.head_box), мерится по пробе головы;
- BODY — маска (или рамка) человека или животного; у человека, найденного только по
  лицу, тела нет;
- OBJECT — маска (или рамка) предмета.
Цели без объекта (SALIENT) пока нет; кадр целиком — FocusReport.frame.

Где мерить: глаза и лицо — по пробе лица в полном разрешении, если она есть; остальное
крупное — по карте кадра.
"""

from collections.abc import Mapping, Sequence

from photoranker.analysis.animals import AnimalParams, eye_disks, head_region
from photoranker.analysis.sharpness.query import frame_sharpness, region_sharpness
from photoranker.analysis.subjects import HEAD_EXTENT_ROLES
from photoranker.domain.geometry import Box, BoxMask, Disk, Point
from photoranker.domain.sharpness import FocusReport, SharpnessMap, TargetSharpness
from photoranker.domain.subjects import (
    Face,
    FocusTarget,
    Keypoints,
    Subject,
    SubjectCategory,
    Subjects,
    TargetLevel,
)

EYE_REGION = 1.5  # круг глаза — столько его радиусов
HEAD_REGION = 1.5  # сторона квадрата головы — столько размахов точек головы
HEAD_CONFIDENCE = 0.3

type BoxKey = tuple[float, float, float, float]


def box_key(box: Box) -> BoxKey:
    return (box.x0, box.y0, box.x1, box.y1)


def head_box(kp: Keypoints | None) -> Box | None:
    if kp is None:
        return None
    pts = [p for r in HEAD_EXTENT_ROLES if (p := kp.get(r, HEAD_CONFIDENCE)) is not None]
    if len(pts) < 2:
        return None
    extent = max(a.distance_to(b) for a in pts for b in pts)
    if extent <= 0:
        return None
    center = Point(sum(p.x for p in pts) / len(pts), sum(p.y for p in pts) / len(pts))
    return Box.around(center, HEAD_REGION * extent, HEAD_REGION * extent)


def face_targets(face: Face, subject: int) -> list[FocusTarget]:
    eyes = [
        FocusTarget(TargetLevel.EYE, Disk(e.center, EYE_REGION * e.radius), subject)
        for e in (face.eye_right, face.eye_left)
        if e is not None and e.openness is not None  # глаз по сетке
    ]
    return [*eyes, FocusTarget(TargetLevel.FACE, face.box, subject)]


def animal_targets(
    kp: Keypoints, mask: BoxMask | None, subject: int, probed: bool, p: AnimalParams
) -> list[FocusTarget]:
    """Глаза (только с пробой головы — иначе мерить не по чему) и голова животного."""
    head = head_region(kp, mask, p)
    if head is None:
        return []
    eyes = [
        FocusTarget(TargetLevel.EYE, Disk(center, radius), subject)
        for center, radius in eye_disks(kp, p)
    ]
    return [*(eyes if probed else []), FocusTarget(TargetLevel.HEAD, head, subject)]


def subject_targets(
    s: Subject, probed: bool = False, animals: AnimalParams = AnimalParams()
) -> list[FocusTarget]:
    """Цели объекта; probed — у животного есть проба головы."""
    out: list[FocusTarget] = []
    if s.face is not None:
        out += face_targets(s.face, s.index)
    elif s.category is SubjectCategory.PERSON and (head := head_box(s.keypoints)) is not None:
        out.append(FocusTarget(TargetLevel.HEAD, head, s.index))
    elif s.category is SubjectCategory.ANIMAL and s.keypoints is not None:
        out += animal_targets(s.keypoints, s.mask, s.index, probed, animals)
    if s.category is SubjectCategory.OBJECT:
        out.append(FocusTarget(TargetLevel.OBJECT, s.mask or s.box, s.index))
    elif not (s.face is not None and s.face.box == s.box):  # у «только лица» тела нет
        out.append(FocusTarget(TargetLevel.BODY, s.mask or s.box, s.index))
    return out


def map_scale(m: SharpnessMap) -> float:
    return m.size.width / m.window.width


def focus_report(
    subjects: Subjects,
    frame_map: SharpnessMap,
    face_probes: Mapping[BoxKey, SharpnessMap],
    head_probes: Mapping[BoxKey, SharpnessMap] | None = None,
) -> FocusReport:
    """face_probes: рамка лица → его проба; head_probes: рамка животного → проба головы."""
    measured = []
    heads = head_probes or {}
    for s in subjects.items:
        if s.face is not None:
            probe, probed_levels = (
                face_probes.get(box_key(s.face.box)),
                (TargetLevel.EYE, TargetLevel.FACE),
            )
        elif s.category is SubjectCategory.ANIMAL:
            probe, probed_levels = heads.get(box_key(s.box)), (TargetLevel.EYE, TargetLevel.HEAD)
        else:
            probe, probed_levels = None, (TargetLevel.EYE, TargetLevel.FACE)
        for t in subject_targets(s, probed=probe is not None):
            use_probe = probe is not None and t.level in probed_levels
            m = probe if use_probe and probe is not None else frame_map
            measured.append(
                TargetSharpness(t, region_sharpness(m, t.region), map_scale(m), m is probe)
            )
    return FocusReport(frame_sharpness(frame_map), tuple(measured), map_scale(frame_map))


def probes_by_face(
    faces: Sequence[Face], probes: Sequence[SharpnessMap | None]
) -> dict[BoxKey, SharpnessMap]:
    if len(faces) != len(probes):
        raise ValueError(f"проб {len(probes)} на {len(faces)} лиц")
    return {box_key(f.box): p for f, p in zip(faces, probes, strict=True) if p is not None}
