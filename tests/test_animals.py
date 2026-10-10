"""Поза животных (analysis.animals, сборка объектов, цели фокуса): кроп и обратный перевод
точек, разбор SimCC, голова и глаза по уверенности, голова только внутри маски тела."""

import numpy as np
import pytest

from photoranker.analysis.animals import (
    INPUT,
    MEAN,
    STD,
    AnimalParams,
    crop_for,
    decode_simcc,
    eye_disks,
    head_box,
    head_region,
    keypoints_in_frame,
    model_input,
)
from photoranker.analysis.focus import box_key, focus_report, subject_targets
from photoranker.analysis.sharpness import SharpnessParams
from photoranker.analysis.sharpness.maps import frame_map
from photoranker.analysis.subjects import MatchParams, assemble
from photoranker.domain.animals import AnimalPose, AnimalPoses
from photoranker.domain.geometry import Box, BoxMask, Disk, Size
from photoranker.domain.subjects import (
    AP10K,
    Detection,
    Detections,
    Faces,
    KeypointRole,
    Keypoints,
    Poses,
    SubjectCategory,
    TargetLevel,
)

P = AnimalParams()
FRAME = Size(2000, 1500)


def animal_kp(eyes: tuple[float, float] = (0.9, 0.9), nose: float = 0.9) -> Keypoints:
    """Морда анфас: глаза (900, 500) и (1000, 500), нос (950, 580); остальное — в теле."""
    xy = np.tile(np.array([[950.0, 900.0]], np.float32), (17, 1))
    conf = np.full(17, 0.8, np.float32)
    left, right, nose_i = (
        AP10K.index(r) for r in (KeypointRole.EYE_LEFT, KeypointRole.EYE_RIGHT, KeypointRole.NOSE)
    )
    assert left is not None and right is not None and nose_i is not None
    xy[left], xy[right], xy[nose_i] = (1000, 500), (900, 500), (950, 580)
    conf[left], conf[right], conf[nose_i] = eyes[0], eyes[1], nose
    return Keypoints(AP10K, xy, conf)


def test_crop_maps_input_back_to_frame() -> None:
    """Квадрат 1,25 длинной стороны рамки вокруг её центра; центр входа — центр рамки, угол
    входа — угол квадрата (с точностью до полупикселя кадра)."""
    box = Box(400, 300, 800, 500)
    crop = crop_for(box)
    assert crop.side == 500 and (crop.x0, crop.y0) == (350, 150)
    corners = crop.to_frame(np.array([[INPUT / 2 - 0.5, INPUT / 2 - 0.5], [-0.5, -0.5]]))
    assert corners[0] == pytest.approx([600 - 0.5, 400 - 0.5], abs=1e-9)
    assert corners[1] == pytest.approx([350 - 0.5, 150 - 0.5], abs=1e-9)


def test_model_input_pads_outside_frame_with_black() -> None:
    """Рамка у края: часть квадрата за кадром — чёрная (после нормировки — −mean/std)."""
    rgb = np.full((300, 400, 3), 200, np.uint8)
    x = model_input(rgb, crop_for(Box(0, 0, 200, 200)))  # квадрат 250 от (−25, −25)
    assert x.shape == (1, 3, INPUT, INPUT) and x.dtype == np.float32
    black = -MEAN / STD
    assert x[0, :, 2, 2] == pytest.approx(black, abs=1e-5)  # левый верхний угол — за кадром
    assert x[0, :, 128, 128] == pytest.approx((200 - MEAN) / STD, abs=1e-4)


def test_simcc_decoding() -> None:
    """Точка — максимум каждого распределения (шаг — полпикселя входа), уверенность —
    меньший из двух максимумов."""
    sx = np.zeros((17, 2 * INPUT), np.float32)
    sy = np.zeros((17, 2 * INPUT), np.float32)
    sx[0, 101], sy[0, 300] = 1.4, 0.7
    sx[1, 0], sy[1, 511] = 0.2, 1.1
    uv, conf = decode_simcc(sx, sy)
    assert uv[0] == pytest.approx([50.5, 150.0]) and conf[0] == pytest.approx(0.7)
    assert uv[1] == pytest.approx([0.0, 255.5]) and conf[1] == pytest.approx(0.2)
    kp = keypoints_in_frame(crop_for(Box(0, 0, 256, 256)), uv, conf * 2, Size(300, 300))
    assert kp.schema is AP10K and float(kp.confidence.max()) <= 1.0  # обрезана до 1
    assert float(kp.xy[:, 0].min()) >= 0  # за кадром — на краю


def test_head_and_eyes_need_confident_points() -> None:
    """Голова — квадрат 1,5 размаха уверенных глаз и носа; глаз — круг 0,25 размаха.
    Двух уверенных точек нет (зверь спиной) — ни головы, ни глаз."""
    kp = animal_kp()
    head = head_box(kp, P)
    assert head is not None
    extent = 100.0  # анфас размах — межглазье (глаз — нос: 94)
    assert head.width == pytest.approx(1.5 * extent)
    disks = eye_disks(kp, P)
    assert [round(c.x) for c, _ in disks] == [1000, 900]
    assert disks[0][1] == pytest.approx(0.25 * extent)
    one_eye = animal_kp(eyes=(0.9, 0.2))  # профиль: глаз и нос
    assert [round(c.x) for c, _ in eye_disks(one_eye, P)] == [1000]
    back = animal_kp(eyes=(0.17, 0.19), nose=0.12)  # корова спиной (Commons): 0,12–0,19
    assert head_box(back, P) is None and eye_disks(back, P) == []


def test_head_region_is_cut_by_body_mask() -> None:
    """Голова как цель — только внутри маски тела: фон за мордой (смазанная трава при
    проводке) в неё не входит. Без маски — квадрат; маска мимо головы — цели нет."""
    kp = animal_kp()
    head = head_box(kp, P)
    assert head is not None
    assert head_region(kp, None, P) == head
    grid = np.zeros((40, 40), bool)
    grid[:, :20] = True  # левая половина рамки животного
    mask = BoxMask(Box(500, 300, 1400, 1200), grid)  # граница маски — x = 950
    region = head_region(kp, mask, P)
    assert isinstance(region, BoxMask) and region.box == head
    assert 0.4 < float(region.grid.mean()) < 0.6  # граница проходит через середину головы
    away = BoxMask(Box(1500, 1200, 1900, 1400), np.ones((4, 4), bool))
    assert head_region(kp, away, P) is None


def detection(box: Box, label: str = "dog") -> Detection:
    return Detection(SubjectCategory.ANIMAL, label, box, 0.9, BoxMask(box, np.ones((32, 32), bool)))


def test_assembly_attaches_animal_pose_by_box() -> None:
    """Поза считалась по рамке детекции — у этого животного её точки; у другого (птица без
    позы) и у предмета точек нет."""
    dog, bird = detection(Box(600, 300, 1400, 1200)), detection(Box(100, 100, 300, 300), "bird")
    kp = animal_kp()
    animals = AnimalPoses("rtm", None, (AnimalPose(dog.box, kp, head_box(kp, P), None),))
    out = assemble(
        Detections("d", (dog, bird)), Poses("p", ()), Faces("f", ()), FRAME, MatchParams(), animals
    ).items
    by_label = {s.label: s for s in out}
    assert by_label["dog"].keypoints is kp and by_label["bird"].keypoints is None


def test_animal_targets_eye_only_with_head_probe() -> None:
    """С пробой головы — глаза и голова по пробе, тело по карте кадра; без пробы глаз не
    цель (на карте кадра он меньше плитки), голова — по карте кадра; птица — одно тело."""
    dog = detection(Box(600, 300, 1400, 1200))
    kp = animal_kp()
    animals = AnimalPoses("rtm", None, (AnimalPose(dog.box, kp, head_box(kp, P), None),))
    subjects = assemble(
        Detections("d", (dog,)), Poses("p", ()), Faces("f", ()), FRAME, MatchParams(), animals
    )
    (s,) = subjects.items
    levels = [t.level for t in subject_targets(s, probed=True)]
    assert levels == [TargetLevel.EYE, TargetLevel.EYE, TargetLevel.HEAD, TargetLevel.BODY]
    assert isinstance(subject_targets(s, probed=True)[0].region, Disk)
    assert [t.level for t in subject_targets(s)] == [TargetLevel.HEAD, TargetLevel.BODY]

    rgb = np.random.default_rng(1).integers(0, 255, (FRAME.height, FRAME.width, 3), np.uint8)
    whole = frame_map(rgb, SharpnessParams(), 1.0)
    head = head_box(kp, P)
    assert head is not None
    probe = frame_map(rgb, SharpnessParams(tile=16), None)  # «проба» — полное разрешение
    report = focus_report(subjects, whole, {}, {box_key(dog.box): probe})
    on_probe = {t.target.level: t.probe for t in report.targets}
    assert on_probe == {TargetLevel.EYE: True, TargetLevel.HEAD: True, TargetLevel.BODY: False}
    plain = focus_report(subjects, whole, {})
    assert [t.target.level for t in plain.targets] == [TargetLevel.HEAD, TargetLevel.BODY]
    assert not any(t.probe for t in plain.targets)


def test_stage_without_mammals_needs_no_model_or_frame() -> None:
    """Птица, мелкий зверь, предмет: кадр не декодируется и модель не грузится (в каталоге
    моделей её может и не быть)."""
    from photoranker.pipeline.roles import DETECTIONS
    from photoranker.stages.animals import AnimalStage

    dets = Detections("yolo", (
        detection(Box(100, 100, 400, 400), "bird"),
        detection(Box(20, 900, 60, 940)),  # мельче 64 px
        Detection(SubjectCategory.OBJECT, "chair", Box(500, 500, 900, 900), 0.9),
    ))  # fmt: skip

    class Context:
        record = type("Record", (), {"size": FRAME})()

        def rgb(self) -> object:
            raise AssertionError("кадр не нужен")

        def require(self, role: object) -> Detections:
            assert role is DETECTIONS
            return dets

    assert AnimalStage().run(Context()).items == ()  # type: ignore[arg-type]
