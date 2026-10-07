"""Цели фокуса кадра и их резкость.

Цели объекта — по убыванию важности (TargetLevel):
- EYE — глаза из сетки лица: круг 1,5 радиуса глаза (половины его ширины) — веки и
  ресницы. Глаза только по детектору или по позе в цели не идут: без пробы их мерить не
  по чему — на карте кадра 8 Мп глаз меньше плитки, и цифра описывала бы лоб и щёку;
- FACE — рамка лица;
- HEAD — голова по точкам позы, если лица нет (затылок, профиль, мелкое лицо):
  квадрат 1,5 размаха уверенных точек головы вокруг их среднего;
- BODY — маска (или рамка) человека или животного; у человека, найденного только по
  лицу, тела нет;
- OBJECT — маска (или рамка) предмета.
Цели без объекта (SALIENT) пока нет; кадр целиком — FocusReport.frame.

Где мерить: глаза и лицо — по пробе лица в полном разрешении, если она есть; остальное
крупное — по карте кадра.
"""

from collections.abc import Mapping, Sequence

from photoranker.analysis.sharpness.query import frame_sharpness, region_sharpness
from photoranker.analysis.subjects import HEAD_EXTENT_ROLES
from photoranker.domain.geometry import Box, Disk, Point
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


def subject_targets(s: Subject) -> list[FocusTarget]:
    out: list[FocusTarget] = []
    if s.face is not None:
        out += face_targets(s.face, s.index)
    elif s.category is SubjectCategory.PERSON and (head := head_box(s.keypoints)) is not None:
        out.append(FocusTarget(TargetLevel.HEAD, head, s.index))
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
) -> FocusReport:
    """face_probes: рамка лица → его проба."""
    measured = []
    for s in subjects.items:
        probe = face_probes.get(box_key(s.face.box)) if s.face is not None else None
        for t in subject_targets(s):
            use_probe = probe is not None and t.level in (TargetLevel.EYE, TargetLevel.FACE)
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
