"""Сопоставление людей между кадрами (analysis.people): выравнивание по лицам, группа, смена
состава и крупности. Координаты — в долях высоты кадра; кадр 3:2 — ширина 1,5."""

import math

import numpy as np
import pytest

from photoranker.analysis.people import (
    FramePeople,
    PeopleParams,
    Person,
    align,
    composition_changed,
    frame_people,
    group,
    scale_changed,
)
from photoranker.domain.geometry import Box, Size
from photoranker.domain.subjects import (
    COCO17,
    Face,
    KeypointRole,
    Keypoints,
    Subject,
    SubjectCategory,
    Subjects,
)

P = PeopleParams()


def person(
    cx: float, cy: float, face: float | None, body: float = 3.0, shoulders: float | None = 2.0
) -> Person:
    """Человек с лицом высоты face (центр лица — cx, cy) и телом в body высот лица ниже;
    face=None — лица не видно (отвернулся), рамка тела та же; shoulders — плечи в высотах
    лица (2 — стоит к камере, меньше 1 — боком), None — плеч не видно."""
    h = face if face is not None else 0.1
    box = Box(cx - h, cy - h / 2, cx + h, min(1.0, cy + body * h))
    face_box = None if face is None else Box(cx - h / 2, cy - h / 2, cx + h / 2, cy + h / 2)
    return Person(box, face_box, None if shoulders is None else shoulders * h)


def frame(*people: Person, aspect: float = 1.5) -> FramePeople:
    return FramePeople(aspect, people)


def moved(f: FramePeople, scale: float, dx: float, dy: float) -> FramePeople:
    """Тот же кадр, снятый с другим приближением и сдвигом: p → scale·p + d."""

    def t(b: Box | None) -> Box | None:
        if b is None:
            return None
        return Box(scale * b.x0 + dx, scale * b.y0 + dy, scale * b.x1 + dx, scale * b.y1 + dy)

    return FramePeople(f.aspect, tuple(Person(t(p.box) or p.box, t(p.face)) for p in f.people))


TRIO = frame(person(0.4, 0.3, 0.12), person(0.75, 0.32, 0.11), person(1.1, 0.3, 0.12))


def test_frame_people_in_frame_heights() -> None:
    face = Face(Box(400, 100, 600, 350), 0.9, None, None, None)
    xy = np.zeros((17, 2), np.float32)
    conf = np.zeros(17, np.float32)
    for role, x, c in (
        (KeypointRole.SHOULDER_LEFT, 650, 0.9),
        (KeypointRole.SHOULDER_RIGHT, 350, 0.8),
    ):
        i = COCO17.index(role)
        assert i is not None
        xy[i], conf[i] = (x, 400), c
    pose = Keypoints(COCO17, xy, conf)
    subjects = Subjects(
        (
            Subject(0, SubjectCategory.PERSON, "person", Box(300, 50, 700, 1000), 0.9,
                    None, face, pose, (), 0.5),
            Subject(1, SubjectCategory.ANIMAL, "dog", Box(0, 0, 10, 10), 0.9,
                    None, None, None, (), 0.1),
        )
    )  # fmt: skip
    f = frame_people(subjects, Size(1500, 1000), P)
    assert f.aspect == 1.5 and len(f.people) == 1  # животное — не человек
    assert f.people[0].shoulders == pytest.approx(0.3)  # 300 px из 1000 по высоте
    unsure = frame_people(subjects, Size(1500, 1000), PeopleParams(shoulder_confidence=0.85))
    assert unsure.people[0].shoulders is None  # правое плечо — 0,8
    face_box, body = f.people[0].face, f.people[0].box
    assert face_box is not None
    assert (face_box.x0, face_box.y0, face_box.x1, face_box.y1) == pytest.approx(
        (0.4, 0.1, 0.6, 0.35)
    )
    assert (body.x0, body.y0, body.x1, body.y1) == pytest.approx((0.3, 0.05, 0.7, 1.0))


def test_align_recovers_camera_zoom_and_shift() -> None:
    b = moved(TRIO, 1.4, -0.3, -0.1)
    al = align(TRIO, b, P)
    assert al is not None
    assert al.scale == pytest.approx(1.4) and al.pairs == ((0, 0), (1, 1), (2, 2))
    assert (al.dx, al.dy) == pytest.approx((-0.3, -0.1))
    assert scale_changed(al, 1.3) and not scale_changed(al, 1.5)
    same = align(TRIO, TRIO, P)
    assert same is not None and same.scale == pytest.approx(1.0) and not scale_changed(same, 1.3)


def test_align_needs_faces_in_both_frames() -> None:
    no_faces = frame(person(0.5, 0.3, None))
    assert align(TRIO, no_faces, P) is None and align(no_faces, TRIO, P) is None
    empty_face = frame(Person(Box(0.4, 0.2, 0.6, 0.9), Box(0.5, 0.3, 0.6, 0.3)))  # высота 0
    assert empty_face.faces == {} and align(TRIO, empty_face, P) is None


def test_crowd_aligns_by_its_largest_faces() -> None:
    """Толпа из 30 лиц: опоры — среди 6 крупнейших, сопоставляются все; сдвиг найден."""
    crowd = frame(*(person(0.1 + 0.045 * k, 0.2 + 0.02 * (k % 7), 0.04 + 0.001 * k)
                    for k in range(30)))  # fmt: skip
    al = align(crowd, moved(crowd, 1.0, 0.01, 0.0), P)
    assert al is not None and len(al.pairs) == 30 and al.dx == pytest.approx(0.01)


def test_align_prefers_the_transform_most_faces_agree_on() -> None:
    """Двое разного размера: опора «большое лицо ↔ маленькое» (её пробуют первой — люди во
    втором кадре перечислены в другом порядке) дала бы масштаб 0,55, но с ней сходится одна
    пара, а с верными опорами — обе."""
    a = frame(person(0.4, 0.4, 0.2), person(1.0, 0.4, 0.1))
    m = moved(a, 1.1, 0.02, 0.0)
    b = frame(m.people[1], m.people[0])
    al = align(a, b, P)
    assert al is not None and al.pairs == ((0, 1), (1, 0)) and al.scale == pytest.approx(1.1)


def test_single_pair_prefers_the_smallest_change() -> None:
    """В a одно лицо, в b — три, ни одна опора не находит второй пары: выбирается та, что
    меньше всего меняет кадр (тот же размер, то же место), — в любом порядке перечисления."""
    a = frame(person(0.75, 0.3, 0.2))
    same_spot = person(0.78, 0.31, 0.19)
    others = [person(0.25, 0.4, 0.12), person(1.25, 0.35, 0.3)]
    for people in ([same_spot, *others], [*others, same_spot], [others[1], same_spot, others[0]]):
        b = frame(*people)
        al = align(a, b, P)
        assert al is not None and al.pairs == ((0, people.index(same_spot)),)
        assert al.scale == pytest.approx(0.95)


def test_face_of_another_size_on_the_spot_is_not_the_same_person() -> None:
    """Средний ушёл, на его месте видно лицо втрое мельче (стоящий позади): по положению
    подходит, по размеру — нет; сопоставляются только крайние."""
    behind = person(0.76, 0.3, 0.04)
    b = frame(TRIO.people[0], behind, TRIO.people[2])
    al = align(TRIO, b, P)
    assert al is not None and al.pairs == ((0, 0), (2, 2))


def test_group_is_visible_comparable_faces_inside_the_frame() -> None:
    f = frame(
        person(0.5, 0.3, 0.15),  # член группы
        person(0.9, 0.3, 0.09),  # 0,6 от крупнейшего — член группы
        person(1.2, 0.3, 0.05),  # 0,33 — стоит поодаль
        person(0.2, 0.6, 0.03),  # мельче min_face — фон
        person(1.47, 0.3, 0.1),  # лицо обрезано правым краем
        person(0.7, 0.8, None),  # затылок: лица нет
        person(0.03, 0.3, 0.1),  # обрезано левым краем
        person(0.5, 0.97, 0.1),  # нижним
        person(1.0, 0.02, 0.1),  # верхним
        person(1.2, 0.6, 0.12, shoulders=0.6),  # корпус боком — прохожий, хоть лицо и видно
        person(0.3, 0.6, 0.12, shoulders=None),  # плеч не видно — в группе
    )
    assert group(f, P) == [0, 1, 10]
    assert group(frame(person(0.5, 0.5, 0.03)), P) == []  # одни мелкие лица — группы нет


def test_member_cropped_out_changes_composition() -> None:
    """Камера приблизила (×1,1) и ушла влево — содержимое сдвинулось вправо: правый из
    троих за краем (1,1·1,1 + 0,35 = 1,56 > 1,5) — новая серия; тот же кадр — состав тот же."""
    b = moved(TRIO, 1.1, 0.35, -0.03)
    tight = FramePeople(b.aspect, b.people[:2])  # третий за краем, детектор его не видит
    al = align(TRIO, tight, P)
    assert al is not None and len(al.pairs) == 2
    assert composition_changed(TRIO, tight, al, P)
    al_same = align(TRIO, TRIO, P)
    assert al_same is not None and not composition_changed(TRIO, TRIO, al_same, P)


def test_turned_away_member_is_still_present() -> None:
    """Лицо не нашлось (отвернулся), но рамка человека на месте — состав тот же; пропал
    совсем — сменился."""
    turned = frame(TRIO.people[0], TRIO.people[1], person(1.1, 0.3, None))
    al = align(TRIO, turned, P)
    assert al is not None and not composition_changed(TRIO, turned, al, P)
    gone = frame(TRIO.people[0], TRIO.people[1])
    al_gone = align(TRIO, gone, P)
    assert al_gone is not None and composition_changed(TRIO, gone, al_gone, P)


def test_new_member_or_only_background_appears() -> None:
    """Подошёл и встал к камере человек со сравнимым лицом — состав сменился; позади
    мелькнул человек с мелким лицом, затылок на переднем плане или прошёл мимо прохожий
    (корпус боком, голова повёрнута в камеру) — нет."""
    joined = frame(*TRIO.people, person(0.15, 0.35, 0.11))
    al = align(TRIO, joined, P)
    assert al is not None and composition_changed(TRIO, joined, al, P)
    passer = person(0.15, 0.35, 0.11, shoulders=0.5)
    for extra in (person(0.15, 0.2, 0.03), person(0.15, 0.6, None), passer):
        busy = frame(*TRIO.people, extra)
        al_busy = align(TRIO, busy, P)
        assert al_busy is not None and not composition_changed(TRIO, busy, al_busy, P)


def test_two_people_of_different_size_keep_their_scale() -> None:
    """Двое почти равной заметности, лица разного размера: «главный» сменился бы, а
    сопоставление сравнивает каждого с самим собой (NRW #109→#110 до сопоставления)."""
    a = frame(person(0.4, 0.35, 0.16), person(1.05, 0.4, 0.12))
    b = moved(a, 1.05, -0.02, 0.0)
    al = align(a, b, P)
    assert al is not None and al.pairs == ((0, 0), (1, 1))
    assert math.isclose(al.scale, 1.05) and not scale_changed(al, 1.3)
