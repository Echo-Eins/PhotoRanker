"""Цели фокуса и их резкость: состав целей, по чему мерить, масштаб."""

import numpy as np
import pytest

from photoranker.analysis.focus import (
    EYE_REGION,
    focus_report,
    head_box,
    probes_by_face,
    subject_targets,
)
from photoranker.analysis.sharpness import SharpnessParams
from photoranker.analysis.sharpness.maps import frame_map, probe_map
from photoranker.analysis.sharpness.query import frame_sharpness, region_sharpness
from photoranker.domain.geometry import Box, BoxMask, Disk, Point
from photoranker.domain.sharpness import TargetSharpness
from photoranker.domain.subjects import (
    COCO17,
    EyeObservation,
    Face,
    KeypointRole,
    Keypoints,
    Subject,
    SubjectCategory,
    Subjects,
    TargetLevel,
)
from tests.conftest import real_rgb


def eye(x: float, y: float, mesh: bool = True) -> EyeObservation:
    return EyeObservation(Point(x, y), 10.0, 0.9 if mesh else None, 1.0, 0.3 if mesh else None)


def make_face(box: Box, mesh: bool = True) -> Face:
    cy = box.y0 + 0.4 * box.height
    return Face(
        box, 0.9, None,
        eye_left=eye(box.x0 + 0.7 * box.width, cy, mesh),
        eye_right=eye(box.x0 + 0.3 * box.width, cy, mesh),
    )  # fmt: skip


def head_pose(center: tuple[float, float]) -> Keypoints:
    xy = np.zeros((17, 2), np.float32)
    conf = np.zeros(17, np.float32)
    cx, cy = center
    for role, dx in (
        (KeypointRole.EAR_RIGHT, -30),
        (KeypointRole.NOSE, 0),
        (KeypointRole.EAR_LEFT, 30),
    ):
        i = COCO17.index(role)
        assert i is not None
        xy[i], conf[i] = (cx + dx, cy), 0.9
    return Keypoints(COCO17, xy, conf)


def subject(
    index: int,
    box: Box,
    category: SubjectCategory = SubjectCategory.PERSON,
    *,
    face: Face | None = None,
    keypoints: Keypoints | None = None,
    mask: BoxMask | None = None,
    label: str = "person",
) -> Subject:
    return Subject(index, category, label, box, 0.9, mask, face, keypoints, (), 0.5)


def levels(s: Subject) -> list[TargetLevel]:
    return [t.level for t in subject_targets(s)]


def test_targets_by_subject_kind() -> None:
    body = Box(100, 100, 500, 900)
    f = make_face(Box(250, 120, 350, 240))
    eye_, face_, head_, body_, obj_ = (
        TargetLevel.EYE,
        TargetLevel.FACE,
        TargetLevel.HEAD,
        TargetLevel.BODY,
        TargetLevel.OBJECT,
    )
    assert levels(subject(0, body, face=f)) == [eye_, eye_, face_, body_]
    detector_eyes = make_face(f.box, mesh=False)
    assert levels(subject(0, body, face=detector_eyes)) == [face_, body_]  # глаза детектора
    assert levels(subject(0, body, keypoints=head_pose((300, 150)))) == [head_, body_]
    assert levels(subject(0, body)) == [body_]
    only_face = subject(0, f.box, face=f, label="face")
    assert levels(only_face) == [eye_, eye_, face_]  # только лицо — без тела
    assert levels(subject(0, body, SubjectCategory.ANIMAL, label="dog")) == [body_]
    assert levels(subject(0, body, SubjectCategory.OBJECT, label="cup")) == [obj_]


def test_target_regions() -> None:
    body = Box(100, 100, 500, 900)
    mask = BoxMask(body, np.ones((8, 8), bool))
    f = make_face(Box(250, 120, 350, 240))
    targets = subject_targets(subject(3, body, face=f, mask=mask))
    right_eye = f.eye_right
    assert right_eye is not None
    assert targets[0].region == Disk(right_eye.center, EYE_REGION * right_eye.radius)
    assert targets[2].region == f.box and targets[3].region is mask
    assert {t.subject for t in targets} == {3}
    head = head_box(head_pose((300, 150)))
    assert head is not None and head.center == Point(300, 150) and head.width == pytest.approx(90)


@pytest.fixture(scope="module")
def maps() -> tuple[np.ndarray, Box, object, object]:
    rgb = real_rgb("chelsea")  # 451×300
    face_box = Box(140, 40, 330, 250)
    fm = frame_map(rgb, SharpnessParams(tile=16), 0.05)  # уменьшенная карта кадра
    probe = probe_map(rgb, face_box.expanded(1.5), SharpnessParams(tile=16), noise_sigma=0.01)
    return rgb, face_box, fm, probe


def test_report_routes_targets_to_probe_or_frame_map(maps) -> None:  # type: ignore[no-untyped-def]
    _, face_box, fm, probe = maps
    f = make_face(face_box)
    cat = subject(0, Box(0, 0, 451, 300), SubjectCategory.ANIMAL, face=f, label="cat")
    cup = subject(1, Box(10, 200, 100, 290), SubjectCategory.OBJECT, label="cup")
    report = focus_report(Subjects((cat, cup)), fm, probes_by_face([f], [probe]))
    assert report.frame == frame_sharpness(fm)
    # σ самой резкой части кадра — в пикселях кадра, как у целей
    assert report.frame_scale == pytest.approx(fm.size.width / 451)
    assert report.frame.edge_sigma is not None
    assert report.frame_sigma_frame == pytest.approx(report.frame.edge_sigma / report.frame_scale)
    by_level: dict[TargetLevel, list[TargetSharpness]] = {}
    for t in report.targets:
        by_level.setdefault(t.target.level, []).append(t)
    for t in by_level[TargetLevel.EYE] + by_level[TargetLevel.FACE]:
        assert t.probe and t.scale == 1.0
        assert t.sharpness == region_sharpness(probe, t.target.region)
    for t in by_level[TargetLevel.BODY] + by_level[TargetLevel.OBJECT]:
        assert not t.probe and t.scale == pytest.approx(fm.size.width / 451)
        assert t.sharpness == region_sharpness(fm, t.target.region)
    body = by_level[TargetLevel.BODY][0]
    assert body.sharpness.edge_sigma is not None
    assert body.edge_sigma_frame == pytest.approx(body.sharpness.edge_sigma / body.scale)


def test_face_without_probe_measured_on_frame_map(maps) -> None:  # type: ignore[no-untyped-def]
    _, face_box, fm, _ = maps
    f = make_face(face_box)
    report = focus_report(Subjects((subject(0, Box(0, 0, 451, 300), face=f),)), fm, {})
    assert all(not t.probe for t in report.targets)


def test_probes_must_match_faces(maps) -> None:  # type: ignore[no-untyped-def]
    _, face_box, _, probe = maps
    with pytest.raises(ValueError, match="проб"):
        probes_by_face([make_face(face_box)], [probe, None])
    assert probes_by_face([make_face(face_box)], [None]) == {}


def test_scale_must_be_positive(maps) -> None:  # type: ignore[no-untyped-def]
    _, face_box, fm, _ = maps
    report = focus_report(Subjects((subject(0, face_box),)), fm, {})
    t = report.targets[0]
    with pytest.raises(ValueError, match="масштаб"):
        TargetSharpness(t.target, t.sharpness, 0.0, False)
