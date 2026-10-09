"""Сборка объектов кадра: сопоставление детекций, поз и лиц, глаза, заметность."""

import numpy as np
import pytest

from photoranker.analysis.subjects import MatchParams, assemble, greedy, prominence
from photoranker.domain.geometry import Box, BoxMask, Point, Size
from photoranker.domain.subjects import (
    COCO17,
    FACE5,
    Detection,
    Detections,
    EyeObservation,
    Face,
    Faces,
    KeypointRole,
    Keypoints,
    Pose,
    Poses,
    SubjectCategory,
)

FRAME = Size(4000, 3000)
P = MatchParams()


def person(box: Box, score: float = 0.9, mask: BoxMask | None = None) -> Detection:
    return Detection(SubjectCategory.PERSON, "person", box, score, mask)


def full_mask(box: Box) -> BoxMask:
    return BoxMask(box, np.ones((32, 32), bool))


def pose(box: Box, head: tuple[float, float] | None, eye_conf: float = 0.9) -> Pose:
    """Поза с точками по рамке; голова (нос и глаза) — в head, если задана."""
    xy = np.zeros((17, 2), np.float32)
    conf = np.zeros(17, np.float32)
    # плечи, бёдра — внутри рамки
    for role, fx, fy in (
        (KeypointRole.SHOULDER_LEFT, 0.7, 0.3), (KeypointRole.SHOULDER_RIGHT, 0.3, 0.3),
        (KeypointRole.HIP_LEFT, 0.65, 0.6), (KeypointRole.HIP_RIGHT, 0.35, 0.6),
    ):  # fmt: skip
        i = COCO17.index(role)
        assert i is not None
        xy[i] = (box.x0 + fx * box.width, box.y0 + fy * box.height)
        conf[i] = 0.9
    if head is not None:
        hx, hy = head
        for role, dx, dy, c in (
            (KeypointRole.NOSE, 0, 10, 0.9), (KeypointRole.EYE_RIGHT, -20, 0, eye_conf),
            (KeypointRole.EYE_LEFT, 20, 0, eye_conf), (KeypointRole.EAR_RIGHT, -45, 5, 0.6),
            (KeypointRole.EAR_LEFT, 45, 5, 0.6),
        ):  # fmt: skip
            i = COCO17.index(role)
            assert i is not None
            xy[i], conf[i] = (hx + dx, hy + dy), c
    return Pose(box, 0.8, Keypoints(COCO17, xy, conf))


def face(center: tuple[float, float], size: float, score: float = 0.9) -> Face:
    cx, cy = center
    pts = np.array(
        [(cx - 0.2 * size, cy - 0.1 * size), (cx + 0.2 * size, cy - 0.1 * size), (cx, cy),
         (cx - 0.15 * size, cy + 0.25 * size), (cx + 0.15 * size, cy + 0.25 * size)],
        np.float32,
    )  # fmt: skip
    eye = lambda i: EyeObservation(Point(*map(float, pts[i])), 0.1 * size, 0.9, 1.0, 0.3)  # noqa: E731
    return Face(
        Box.around(Point(cx, cy), size, size), score, Keypoints(FACE5, pts, np.ones(5, np.float32)),
        eye_left=eye(1), eye_right=eye(0),
    )  # fmt: skip


def run(dets: list[Detection], poses: list[Pose], faces: list[Face]):  # type: ignore[no-untyped-def]
    return assemble(
        Detections("d", tuple(dets)), Poses("p", tuple(poses)), Faces("f", tuple(faces)), FRAME, P
    ).items


def test_greedy_matching() -> None:
    assert greedy([(0.5, 0, 0), (0.1, 0, 1), (0.2, 1, 1), (0.3, 1, 0)]) == {0: 1, 1: 0}
    assert greedy([]) == {}


def test_pose_partial_figure_matched_by_keypoints() -> None:
    """Рамка позы — часть фигуры (IoU < 0,5), но точки позы — внутри маски человека."""
    body = Box(1000, 500, 2200, 2900)
    p = pose(Box(1100, 600, 1700, 1500), head=(1400, 700))
    assert p.box.iou(body) < 0.5
    out = run([person(body, mask=full_mask(body))], [p], [])
    assert len(out) == 1 and out[0].keypoints is p.keypoints and out[0].mask is not None
    # без маски одна вложенность рамок — не довод: это могут быть двое
    apart = run([person(body)], [p], [])
    assert len(apart) == 2


def test_pose_without_detection_is_a_person() -> None:
    p = pose(Box(100, 100, 600, 1400), head=(350, 200))
    (s,) = run([], [p], [])
    assert s.category is SubjectCategory.PERSON and s.mask is None and s.keypoints is p.keypoints


def test_face_goes_to_pose_head() -> None:
    """Двое рядом, рамки перекрыты: лицо — тому, чья голова позы рядом."""
    a, b = Box(500, 400, 1700, 2900), Box(1300, 400, 2500, 2900)
    pa, pb = pose(a, head=(1000, 600)), pose(b, head=(1950, 620))
    fa, fb = face((1010, 610), 200), face((1940, 630), 200)
    out = run([person(a), person(b)], [pa, pb], [fb, fa])
    by_box = {(s.box.x0, s.box.y0): s for s in out}
    assert by_box[(500, 400)].face is fa and by_box[(1300, 400)].face is fb


def test_child_in_front_of_adult_without_poses() -> None:
    """Без поз лицо должно лежать в маске; из нескольких — меньшему: лицо ребёнка лежит и
    в рамке взрослого."""
    adult, child = Box(1000, 200, 2600, 2900), Box(1400, 1500, 2200, 2900)
    f_adult, f_child = face((1800, 500), 300), face((1800, 1800), 250)
    out = run(  # маска взрослого сплошная: лицо ребёнка лежит в обеих
        [person(adult, mask=full_mask(adult)), person(child, mask=full_mask(child))],
        [],
        [f_child, f_adult],
    )
    by_x = {(s.box.x0, s.box.y0): s for s in out}
    assert by_x[(1000, 200)].face is f_adult and by_x[(1400, 1500)].face is f_child


def test_face_far_from_pose_head_and_lone_face() -> None:
    """Лицо дальше размера лица от головы позы — не её; лицо без пары — отдельный человек."""
    body = Box(500, 400, 1700, 2900)
    p = pose(body, head=(1000, 600))
    far = face((1500, 2000), 200)  # внутри рамки, но далеко от головы
    out = run([person(body)], [p], [far])
    assert len(out) == 2
    lone = next(s for s in out if s.label == "face")
    assert lone.face is far and lone.box == far.box and lone.keypoints is None
    owner = next(s for s in out if s.label == "person")
    assert owner.face is None


def test_lone_face_on_animal_or_object_is_not_a_person() -> None:
    """Лицо без пары на маске животного или предмета — морда, узор, портрет в газете, а не
    человек (кошачья морда — 0,83, ступица колеса — 0,79, газетные фото — 0,60–0,86); уверенное
    лицо (≥ 0,9: водитель за стеклом) остаётся человеком; лицо вне объектов — тоже."""
    cat_box = Box(1000, 500, 3000, 2500)
    cat = Detection(SubjectCategory.ANIMAL, "cat", cat_box, 0.9, full_mask(cat_box))
    paper = Detection(SubjectCategory.OBJECT, "book", Box(3200, 0, 4000, 800), 0.8)  # без маски
    muzzle = face((2000, 1200), 600, score=0.83)
    printed = face((3500, 300), 60, score=0.7)
    driver = face((1500, 800), 300, score=0.95)
    lone = face((400, 2800), 200, score=0.8)
    out = run([cat, paper], [], [muzzle, printed, driver, lone])
    faces_left = sorted((s.face.box.center.x, s.face.score) for s in out if s.face is not None)
    assert faces_left == [(400, 0.8), (1500, 0.95)]
    assert sorted(s.label for s in out) == ["book", "cat", "face", "face"]


def test_eyes_from_face_or_pose() -> None:
    body, other = Box(500, 400, 1700, 2900), Box(2500, 400, 3500, 2900)
    f = face((1000, 610), 200)
    out = run(
        [person(body), person(other), person(Box(100, 2000, 400, 2900))],
        [pose(body, head=(1000, 600)), pose(other, head=(3000, 600)),
         pose(Box(100, 2000, 400, 2900), head=(250, 2100), eye_conf=0.3)],
        [f],
    )  # fmt: skip
    by_x = {s.box.x0: s for s in out}
    assert by_x[500].eyes == (f.eye_right, f.eye_left)  # из сетки
    pose_eyes = by_x[2500].eyes
    assert len(pose_eyes) == 2 and all(e.openness is None for e in pose_eyes)
    # радиус — 0,12 размаха головы: уши на ±45 px → 90 px
    assert pose_eyes[0].radius == pytest.approx(0.12 * 90, rel=0.01)
    assert (pose_eyes[0].center.x, pose_eyes[1].center.x) == (2980, 3020)  # правый, левый
    assert by_x[100].eyes == ()  # глаза позы неуверенны


def test_other_categories_and_order() -> None:
    dog = Detection(SubjectCategory.ANIMAL, "dog", Box(1500, 1000, 2500, 2000), 0.8)
    cup = Detection(SubjectCategory.OBJECT, "cup", Box(0, 0, 100, 100), 0.95)
    big = person(Box(200, 200, 1400, 2900))
    out = run([cup, dog, big], [], [])
    assert [s.index for s in out] == [0, 1, 2]
    assert [s.label for s in out] == ["person", "dog", "cup"]  # по заметности
    assert all(s.eyes == () and s.face is None for s in out)
    prominences = [s.prominence for s in out]
    assert prominences == sorted(prominences, reverse=True)


def test_prominence() -> None:
    whole = FRAME.frame()
    assert prominence(whole, None, FRAME) == pytest.approx(1.0)
    center = Box.around(Point(2000, 1500), 1000, 1000)
    corner = Box(0, 0, 1000, 1000)
    assert prominence(center, None, FRAME) > prominence(corner, None, FRAME)
    # маска вдвое меньше рамки — заметность меньше в √2 раз
    half = np.zeros((10, 10), bool)
    half[:, :5] = True
    ratio = prominence(center, BoxMask(center, half), FRAME) / prominence(center, None, FRAME)
    assert ratio == pytest.approx(1 / np.sqrt(2))
