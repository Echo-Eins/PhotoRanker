"""Серии похожих кадров: правила разметки (docs/LABELING.md, раздел 4) как алгоритм."""

import numpy as np
import pytest

from photoranker.analysis.people import FramePeople, Person
from photoranker.analysis.series import Frame, SeriesParams, find_series, same_orientation
from photoranker.domain.geometry import Box
from photoranker.domain.photo import PhotoId

P = SeriesParams(similarity=0.7, lookback=3)
RNG = np.random.default_rng(0)
SCENES = [v / np.linalg.norm(v) for v in RNG.normal(size=(6, 64))]


def vec(scene: int, noise: float = 0.0) -> np.ndarray:
    """Вектор сцены с примесью другого направления: сходство со сценой ≈ cos(noise)."""
    other = RNG.normal(size=64)
    other -= other @ SCENES[scene] * SCENES[scene]
    other /= np.linalg.norm(other)
    v = np.cos(noise) * SCENES[scene] + np.sin(noise) * other
    return (v / np.linalg.norm(v)).astype(np.float32)


def frame(
    name: str, t: float | None, v: np.ndarray, camera: str = "a", w: int = 6000, h: int = 4000
) -> Frame:
    return Frame(PhotoId(name), t, camera, w, h, v)


def series(frames: list[Frame], p: SeriesParams = P) -> list[list[str]]:
    return [[f.photo for f in s.frames] for s in find_series(frames, p)]


def test_burst_and_scene_change() -> None:
    frames = [
        frame("a1", 0.0, vec(0, 0.3)), frame("a2", 0.5, vec(0, 0.4)), frame("a3", 1.0, vec(0, 0.3)),
        frame("b1", 20.0, vec(1, 0.2)), frame("b2", 21.0, vec(1, 0.3)),
        frame("c1", 80.0, vec(2)),
    ]  # fmt: skip
    assert series(frames) == [["a1", "a2", "a3"], ["b1", "b2"], ["c1"]]
    segments = find_series(frames, P)
    assert 0.8 < segments[0].cohesion <= 1.0 and segments[2].cohesion == 1.0


def test_pause_does_not_decide() -> None:
    """Решает сходство, а не пауза: 0,65 при пороге 0,7 — новая серия и через полсекунды;
    0,75 — та же серия и через минуту."""
    a, low, high = vec(0), vec(0, np.arccos(0.65)), vec(0, np.arccos(0.75))
    assert float(a @ low) == pytest.approx(0.65, abs=1e-5)
    assert series([frame("x", 0.0, a), frame("y", 0.5, low)]) == [["x"], ["y"]]
    assert series([frame("x", 0.0, a), frame("y", 60.0, high)]) == [["x", "y"]]


def test_threshold_follows_the_shoot() -> None:
    """Порог под съёмку: у телефона соседние кадры почти одинаковы (≈ 0,99), и другой сюжет на
    том же фоне (0,80) — новая серия: порог — медиана соседних минус 0,08, не выше 0,9. С
    постоянным порогом (relative ≥ 1) — склеены; пар меньше relative_min_pairs — постоянный."""
    from photoranker.analysis.series import stream_threshold

    other = SCENES[0] * 0.8 + SCENES[1] * 0.6
    other /= np.linalg.norm(other)

    def near(v: np.ndarray) -> np.ndarray:
        noise = RNG.normal(size=64) * 0.012
        return ((v + noise) / np.linalg.norm(v + noise)).astype(np.float32)

    frames = [frame(f"a{i}", float(i), near(SCENES[0])) for i in range(8)]
    frames += [frame(f"b{i}", 8.0 + i, near(other)) for i in range(8)]
    base = SeriesParams(similarity=0.75)
    assert stream_threshold(frames, base) == pytest.approx(0.9)
    assert [len(s) for s in series(frames, base)] == [8, 8]
    assert [len(s) for s in series(frames, SeriesParams(similarity=0.75, relative=1.0))] == [16]
    few = frames[6:10]  # 3 пары — порог постоянный
    assert stream_threshold(few, base) == 0.75 and series(few, base) == [[f.photo for f in few]]


def test_orientation_change_splits() -> None:
    v = vec(0)
    frames = [
        frame("h", 0.0, v),
        frame("v", 1.0, v, w=4000, h=6000),
        frame("sq", 2.0, v, w=4000, h=4100),
    ]
    assert series(frames) == [["h"], ["v", "sq"]]  # квадрат подходит к любой
    assert same_orientation(frames[0], frames[2], 0.1)


def test_lookback_keeps_series_after_a_drifted_frame() -> None:
    """a2 ушёл в сторону (сходство с a1 — 0,76, порог 0,7 пройден), a3 с a2 почти не похож
    (0,36), но похож на a1 (0,88): сравнение с последними кадрами серии оставляет a3 в ней.
    С просмотром только соседнего кадра серия порвалась бы."""
    s, o = SCENES[0], vec(1)
    o = o - (o @ s) * s
    o /= np.linalg.norm(o)
    a1 = s.astype(np.float32)
    a2 = (np.cos(0.7) * s + np.sin(0.7) * o).astype(np.float32)
    a3 = (np.cos(0.5) * s - np.sin(0.5) * o).astype(np.float32)
    assert float(a1 @ a2) == pytest.approx(0.765, abs=0.01)
    assert float(a2 @ a3) == pytest.approx(0.362, abs=0.01)
    frames = [frame("a1", 0.0, a1), frame("a2", 1.0, a2), frame("a3", 2.0, a3)]
    assert series(frames) == [["a1", "a2", "a3"]]
    assert series(frames, SeriesParams(similarity=0.7, lookback=1)) == [["a1", "a2"], ["a3"]]


def test_other_subject_in_between_is_a_boundary() -> None:
    """Правило 1: вернулись к сюжету после кадра другого сюжета — новая серия."""
    frames = [frame("a1", 0.0, vec(0, 0.2)), frame("a2", 1.0, vec(0, 0.2)),
              frame("odd", 2.0, vec(3)), frame("a3", 3.0, vec(0, 0.2))]  # fmt: skip
    assert series(frames) == [["a1", "a2"], ["odd"], ["a3"]]


def test_two_cameras_interleaved() -> None:
    """Двое снимают одно и то же вперемешку по времени: каждая камера — свой поток."""
    frames = [
        frame("a1", 0.0, vec(0, 0.2), "A"), frame("b1", 0.5, vec(1, 0.2), "B"),
        frame("a2", 1.0, vec(0, 0.2), "A"), frame("b2", 1.5, vec(1, 0.2), "B"),
    ]  # fmt: skip
    assert series(frames) == [["a1", "a2"], ["b1", "b2"]]


def test_untimed_frames_go_last() -> None:
    """Кадр без времени съёмки — в конце потока своей камеры: его место во времени неизвестно."""
    a = vec(0)
    frames = [frame("n1", None, vec(0, 0.2)), frame("t1", 10.0, a), frame("t2", 11.0, vec(1))]
    assert series(frames) == [["t1"], ["t2"], ["n1"]]  # n1 похож на t1, но идёт после t2
    assert series([frame("n1", None, a), frame("n2", None, vec(0, 0.2))]) == [["n1", "n2"]]


def one(face: float | None, cx: float = 0.75, extra: Person | None = None) -> FramePeople:
    """Кадр 3:2 с человеком в центре: лицо высоты face (доли высоты кадра); None — отвернулся."""
    h = face if face is not None else 0.2
    body = Box(cx - h, 0.3 - h / 2, cx + h, 1.0)
    face_box = None if face is None else Box(cx - h / 2, 0.3 - h / 2, cx + h / 2, 0.3 + h / 2)
    people = (Person(body, face_box),) if extra is None else (Person(body, face_box), extra)
    return FramePeople(1.5, people)


def framed(plan: list[tuple[str, FramePeople | None]]) -> list[Frame]:
    v = vec(0)
    return [Frame(PhotoId(n), float(t), "a", 6000, 4000, v, ppl) for t, (n, ppl) in enumerate(plan)]


def test_scale_change_splits_series() -> None:
    """Правило 3: лицо того же человека 0,40 → 0,36 (×1,11) — та же серия; кадр без лица
    решения не меняет; 0,36 → 0,25 (×1,44 к последнему кадру с лицом) — новая."""
    frames = framed([("a", one(0.40)), ("b", one(0.36)), ("c", one(None)), ("d", one(0.25)),
                     ("e", one(0.26))])  # fmt: skip
    assert series(frames) == [["a", "b", "c"], ["d", "e"]]
    assert series(frames, SeriesParams(similarity=0.7, scale_ratio=1.5)) == [
        ["a", "b", "c", "d", "e"]
    ]
    # без объектов кадра (None) люди не сравниваются
    assert series(framed([("a", one(0.4)), ("b", None), ("c", one(0.2))])) == [["a", "b"], ["c"]]


def test_scale_only_by_the_group_and_checked_by_bodies() -> None:
    """Крупность — по членам группы: прохожие вдали (лицо 1–2 % высоты) подошли ближе ×2 —
    план тот же. У человека во весь рост рамка лица от поворота головы 0,08 → 0,055 (×0,69),
    а тело то же — та же серия; тело тоже ×0,69 — новая."""

    def far(face: float) -> FramePeople:  # прохожий вдали: лицо и тело мельче члена группы
        return FramePeople(1.5, (Person(Box(0.2, 0.5, 0.2 + face * 2, 0.5 + face * 7),
                                        Box(0.2, 0.5, 0.2 + face, 0.5 + face)),))  # fmt: skip

    assert series(framed([("a", far(0.01)), ("b", far(0.02))])) == [["a", "b"]]

    def standing(face: float, body: float) -> FramePeople:  # во весь рост: тело не у краёв
        return FramePeople(1.5, (Person(Box(0.6, 0.05, 0.85, 0.05 + body),
                                        Box(0.7, 0.06, 0.7 + face, 0.06 + face)),))  # fmt: skip

    turned = framed([("a", standing(0.08, 0.85)), ("b", standing(0.055, 0.84))])
    assert series(turned) == [["a", "b"]]
    farther = framed([("a", standing(0.08, 0.85)), ("b", standing(0.055, 0.585))])
    assert series(farther) == [["a"], ["b"]]
    (_, cut) = find_series(farther, P)
    assert cut.boundary is not None and cut.boundary.cut == "scale"
    assert cut.boundary.scale == pytest.approx(0.585 / 0.85)  # тело: перемена меньше лица


def test_composition_change_splits_series() -> None:
    """Правило 2: к человеку подошёл второй со сравнимым лицом — новая серия; отключено
    (composition=False) — та же."""
    friend = Person(Box(0.02, 0.18, 0.46, 1.0), Box(0.13, 0.2, 0.35, 0.42))  # лицо 0,22
    frames = framed([("a", one(0.36)), ("b", one(0.35)), ("c", one(0.36, extra=friend))])
    assert series(frames) == [["a", "b"], ["c"]]
    assert series(frames, SeriesParams(similarity=0.7, composition=False)) == [["a", "b", "c"]]


PASSER = Person(Box(0.02, 0.18, 0.46, 1.0), Box(0.13, 0.2, 0.35, 0.42))  # лицо 0,22 — как у члена


def test_passerby_for_a_frame_or_two_does_not_split() -> None:
    """Правило 2 с оглядкой вперёд: человек со сравнимым лицом мелькнул на одном или двух
    кадрах и ушёл — та же серия (прохожий; или детектор на кадр-другой его придумал)."""
    a, ap = one(0.36), one(0.36, extra=PASSER)
    once = framed([("a", a), ("b", a), ("p", ap), ("c", a)])
    assert series(once) == [["a", "b", "p", "c"]]
    twice = framed([("a", a), ("p1", ap), ("p2", ap), ("c", a)])
    assert series(twice) == [["a", "p1", "p2", "c"]]
    assert series(twice, SeriesParams(similarity=0.7, transient=0)) == [["a"], ["p1", "p2"], ["c"]]
    # кадр без лиц (все отвернулись) решения не даёт — смотрим дальше
    turned = framed([("a", a), ("p", ap), ("n", one(None)), ("c", a)])
    assert series(turned) == [["a", "p", "n", "c"]]


def test_lasting_composition_change_splits() -> None:
    """Задержался дольше transient кадров — смена: новая серия, и уход — тоже (правило 1);
    смена до конца серии (дальше другой сюжет) — новая серия."""
    a, ap = one(0.36), one(0.36, extra=PASSER)
    long = framed([("a", a), ("p1", ap), ("p2", ap), ("p3", ap), ("c", a)])
    assert series(long) == [["a"], ["p1", "p2", "p3"], ["c"]]
    frames = framed([("a", a), ("b", a), ("p", ap)])
    other = Frame(PhotoId("x"), 3.0, "a", 6000, 4000, vec(2), a)
    assert series([*frames, other]) == [["a", "b"], ["p"], ["x"]]


def test_member_lost_for_one_frame_is_still_the_group() -> None:
    """Детектор на кадре не нашёл одного из двоих (ни лица, ни тела) — та же серия."""
    two = one(0.36, extra=PASSER)
    lost = one(0.36)
    assert series(framed([("a", two), ("b", lost), ("c", two)])) == [["a", "b", "c"]]


def test_passerby_walking_by_does_not_split_however_long() -> None:
    """LABELING v1.1: прохожий (корпус боком, голова в камеру) не меняет состав — серия
    цела, даже если он в кадре дольше мимолётного."""
    walker = Person(Box(0.02, 0.18, 0.46, 1.0), Box(0.13, 0.2, 0.35, 0.42), shoulders=0.12)
    a, aw = one(0.36), one(0.36, extra=walker)
    frames = framed([("a", a), ("w1", aw), ("w2", aw), ("w3", aw), ("c", a)])
    assert series(frames) == [["a", "w1", "w2", "w3", "c"]]


def test_boundary_says_which_rule_cut() -> None:
    """У каждой серии, кроме первой в потоке камеры, — почему граница: ориентация, сходство
    (и какое), крупность (и во сколько раз); самое слабое звено — наименьшее сходство кадра
    с серией."""
    v = vec(0)
    low = vec(0, np.arccos(0.6))
    frames = [
        frame("h1", 0.0, v), frame("h2", 1.0, vec(0, 0.3)),
        frame("v", 2.0, v, w=4000, h=6000),
        frame("w", 3.0, low, w=4000, h=6000),
    ]  # fmt: skip
    first, portrait, other = find_series(frames, P)
    assert first.boundary is None and first.weakest == pytest.approx(float(np.cos(0.3)), abs=0.01)
    assert portrait.boundary is not None and portrait.boundary.cut == "orientation"
    assert other.boundary is not None and other.boundary.cut == "similarity"
    assert other.boundary.similarity == pytest.approx(0.6, abs=1e-4)
    assert portrait.weakest is None  # один кадр
    scaled = find_series(framed([("a", one(0.40)), ("b", one(0.25))]), P)
    b = scaled[1].boundary
    assert b is not None and b.cut == "scale" and b.scale == pytest.approx(0.25 / 0.40, rel=0.02)
