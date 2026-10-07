"""Серии похожих кадров: правила разметки (docs/LABELING.md, раздел 4) как алгоритм."""

import numpy as np
import pytest

from photoranker.analysis.series import (
    Frame,
    SeriesParams,
    find_series,
    same_orientation,
    scale_changed,
    subject_scale,
)
from photoranker.domain.geometry import Box
from photoranker.domain.photo import PhotoId
from photoranker.domain.subjects import Face, Subject, SubjectCategory, Subjects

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


def person(
    prominence: float, face_height: float | None, category: SubjectCategory = SubjectCategory.PERSON
) -> Subject:
    face = (
        None
        if face_height is None
        else Face(Box(10, 10, 10 + face_height, 10 + face_height), 0.9, None, None, None)
    )
    return Subject(
        0, category, category.value, Box(0, 0, 100, 100), 0.9, None, face, None, (), prominence
    )


def test_subject_scale_only_for_a_clear_main_person() -> None:
    """Крупность — лицо главного человека в долях высоты кадра; не мерится, если людей нет,
    главный неоднозначен (второй ≥ 0,7 от него) или его лицо не найдено — по лицу другого
    человека сравнение было бы ложным."""

    def scale(*items: Subject) -> float | None:
        return subject_scale(Subjects(items), 1000, 0.7)

    assert scale() is None
    assert scale(person(0.6, 250)) == 0.25
    assert scale(person(0.6, 250), person(0.3, 100)) == 0.25  # второй — фон
    assert scale(person(0.6, 250), person(0.45, 100)) is None  # двое почти равных
    assert scale(person(0.6, None), person(0.2, 100)) is None  # главный отвернулся
    # животное и предмет крупность не задают и главного не оспаривают
    assert scale(person(0.5, 200), person(0.9, None, SubjectCategory.ANIMAL)) == 0.2


def test_scale_change_splits_series() -> None:
    v = vec(0)
    plan = [("a", 0.40), ("b", 0.36), ("c", None), ("d", 0.25), ("e", 0.26)]
    frames = [Frame(PhotoId(n), float(t), "a", 6000, 4000, v, sc) for t, (n, sc) in enumerate(plan)]
    # 0,40 → 0,36 (×1,11) — та же; c без лица; d: 0,36 → 0,25 (×1,44) — новая
    assert series(frames) == [["a", "b", "c"], ["d", "e"]]
    assert series(frames, SeriesParams(similarity=0.7, scale_ratio=1.5)) == [
        ["a", "b", "c", "d", "e"]
    ]
    assert not scale_changed(0.4, 0.4 / 1.3, 1.3)  # ровно на пороге — ещё та же
    assert scale_changed(0.4, 0.4 / 1.31, 1.3)
    assert not scale_changed(None, 0.2, 1.3) and not scale_changed(0.2, None, 1.3)
