"""Находки (analysis.findings): правила LABELING.md, раздел 6, и его исключения — на
синтетических измерениях с известным ответом."""

import math
from dataclasses import replace

import numpy as np
import pytest

from photoranker.analysis.findings import (
    FindingParams,
    FrameFacts,
    FrameInput,
    Motion,
    at_level,
    common_level,
    eye_state,
    eye_states,
    face_eyes_state,
    findings,
    frame_facts,
    frame_ratio,
    main_subject,
    main_target,
    series_context,
    series_facts,
    series_main,
)
from photoranker.analysis.ranking import RankingParams, rank_series
from photoranker.domain.exposure import ExposureReport, SubjectTones, Tones
from photoranker.domain.findings import FindingCode
from photoranker.domain.geometry import Box, Disk, Point, Size
from photoranker.domain.photo import PhotoId
from photoranker.domain.sharpness import (
    DirectionalBlur,
    FocusReport,
    RegionSharpness,
    TargetSharpness,
)
from photoranker.domain.subjects import (
    AP10K,
    COCO17,
    EyeObservation,
    Face,
    FocusTarget,
    HeadPose,
    KeypointRole,
    Keypoints,
    Subject,
    SubjectCategory,
    Subjects,
    TargetLevel,
)

P = FindingParams()
IDS = [PhotoId(c) for c in "abcd"]
SIZE = Size(1500, 1000)


def ts(
    level: TargetLevel,
    sigma: float | None,
    support: float = 5000,
    subject: int | None = 0,
    *,
    # (σ вдоль, σ поперёк, угол рад[, баланс краёв])
    motion: tuple[float, ...] | None = None,
) -> TargetSharpness:
    region = Disk(Point(700, 300), 10) if level is TargetLevel.EYE else Box(600, 200, 900, 500)
    d = None if motion is None else DirectionalBlur(motion[2], motion[0], motion[1], *motion[3:])
    return TargetSharpness(FocusTarget(level, region, subject),
                           RegionSharpness(support, support, 1.0, sigma, d), 1.0, True)  # fmt: skip


def report(*targets: TargetSharpness, frame_sigma: float = 1.0, frame_motion=None) -> FocusReport:  # type: ignore[no-untyped-def]
    d = (
        None
        if frame_motion is None
        else DirectionalBlur(frame_motion[2], frame_motion[0], frame_motion[1])
    )
    return FocusReport(RegionSharpness(9000, 9000, 1.0, frame_sigma, d), targets, 1.0)


def eye(
    openness: float | None, aperture: float | None, iris: float | None = None
) -> EyeObservation:
    return EyeObservation(Point(0, 0), 5, openness, 1.0, aperture, iris)


FACE_BOX = Box(650, 150, 800, 330)
BODY_BOX = Box(550, 100, 950, 1000)


def face(box: Box = FACE_BOX, *, closed: bool = False) -> Face:
    e = eye(0.3, 0.05) if closed else eye(0.9, 0.3)
    return Face(box, 0.9, None, eye_left=e, eye_right=e)


def person(index: int, prominence: float, f: Face | None = None, keypoints: Keypoints | None = None,
           box: Box = BODY_BOX) -> Subject:  # fmt: skip
    return Subject(
        index, SubjectCategory.PERSON, "person", box, 0.9, None, f, keypoints, (), prominence
    )


def test_eye_state_rules() -> None:
    def f(r: EyeObservation, left: EyeObservation, *, size: float = 200, smile: float | None = None,
          pose: HeadPose | None = None) -> Face:  # fmt: skip
        return Face(Box(0, 0, size, size), 0.9, None, eye_left=left, eye_right=r, head_pose=pose,
                    smile=smile)  # fmt: skip

    big = f(eye(0.9, 0.3), eye(0.9, 0.3))
    assert eye_state(big, eye(0.4, 0.05), P) == "closed"
    assert eye_state(big, eye(0.4, 0.25), P) == "open"  # просвет большой — не сомкнут
    assert eye_state(big, eye(0.9, 0.05), P) == "open"  # модель уверена, что открыт
    assert eye_state(big, eye(None, None), P) is None
    # сомкнут: закрыт при малом просвете или моргании больше половины, иначе — полузакрыт
    assert eye_state(big, eye(0.55, 0.13), P) == "half"  # взгляд вниз, NRW-238: 0,60 / 0,13
    assert eye_state(big, eye(0.45, 0.13), P) == "closed"
    assert eye_state(big, eye(0.55, 0.08), P) == "closed"
    assert face_eyes_state(f(eye(0.9, 0.3), eye(0.55, 0.13)), P) == "half"
    assert face_eyes_state(f(eye(0.55, 0.13), eye(0.4, 0.05)), P) == "closed"  # по худшему
    # один закрыт, другой открыт у лица анфас — подмигивание (моргают оба глаза разом);
    # второй полузакрыт или не оценён, лицо вполоборота или поза неизвестна — скорее моргание
    frontal = HeadPose(-5.0, 0.0, 0.0)
    assert face_eyes_state(f(eye(0.9, 0.3), eye(0.4, 0.05), pose=frontal), P) == "wink"
    assert face_eyes_state(f(eye(0.9, 0.3), eye(0.4, 0.05)), P) == "closed"  # поза неизвестна
    turned = HeadPose(41.0, 0.0, 0.0)  # NRW-151: дальний глаз мерится «открытым»
    assert face_eyes_state(f(eye(0.9, 0.3), eye(0.4, 0.05), pose=turned), P) == "closed"
    assert face_eyes_state(f(eye(0.55, 0.13), eye(0.4, 0.05)), P) == "closed"
    assert face_eyes_state(f(eye(None, None), eye(0.4, 0.05)), P) == "closed"
    assert face_eyes_state(f(eye(0.9, 0.3), eye(0.9, 0.3)), P) == "open"
    assert face_eyes_state(f(eye(0.9, 0.3), eye(None, None)), P) == "unknown"


def test_smile_squint_and_small_faces() -> None:
    """Прищур от улыбки — норма: у улыбающегося веки опущены (моргание до 0,66), закрыт только
    глаз с явным морганием; без улыбки те же меры — «закрыт». Лицо мельче 60 px — глаза не
    оцениваются: на превью сетка «закрывает» открытые глаза."""

    def f(openness: float, *, size: float = 244, smile: float | None) -> Face:
        e = eye(openness, 0.06)
        return Face(Box(0, 0, size, size), 0.9, None, eye_left=e, eye_right=e, smile=smile)

    assert face_eyes_state(f(0.34, smile=0.87), P) == "open"  # Apolda-15 на 3840 px
    assert face_eyes_state(f(0.34, smile=0.1), P) == "closed"
    assert face_eyes_state(f(0.34, smile=None), P) == "closed"  # улыбка не мерилась
    assert face_eyes_state(f(0.15, smile=0.87), P) == "closed"  # моргнул, улыбаясь
    assert face_eyes_state(f(0.15, size=50, smile=0.0), P) == "unknown"
    assert face_eyes_state(f(0.15, size=P.eye_min_face, smile=0.0), P) == "closed"


def test_profile_judged_by_near_eye() -> None:
    """В профиль дальний глаз сетка додумывает (просвет 0,5–0,7) — судим по ближнему: нос к
    правому краю кадра — ближе правый глаз самого человека."""
    shut, wild = eye(0.34, 0.13), eye(0.9, 0.6)

    def f(yaw: float, right: EyeObservation, left: EyeObservation) -> Face:
        return Face(Box(0, 0, 150, 150), 0.9, None, eye_left=left, eye_right=right,
                    head_pose=HeadPose(yaw, -10.0, 0.0))  # fmt: skip

    assert face_eyes_state(f(69.0, shut, wild), P) == "closed"  # поцелуй в профиль
    assert face_eyes_state(f(-69.0, wild, shut), P) == "closed"  # зеркально
    assert face_eyes_state(f(69.0, eye(0.9, 0.3), shut), P) == "open"  # дальний не в счёт
    assert eye_states(f(69.0, eye(0.9, 0.3), shut), P) == ("open", None)
    assert face_eyes_state(f(30.0, eye(0.9, 0.3), shut), P) == "wink"  # анфас: видны оба
    assert face_eyes_state(f(40.0, eye(0.9, 0.3), shut), P) == "closed"  # вполоборота
    assert face_eyes_state(f(30.0, shut, shut), P) == "closed"
    assert face_eyes_state(f(P.eye_profile_yaw, eye(0.9, 0.3), shut), P) == "open"


def test_main_target_rules() -> None:
    eye_soft, eye_sharp = ts(TargetLevel.EYE, 2.0, 300), ts(TargetLevel.EYE, 1.2, 300)
    face_t = ts(TargetLevel.FACE, 1.0)
    assert main_target(report(eye_soft, eye_sharp, face_t), P) is eye_sharp  # из глаз — резкий
    weak_eye = ts(TargetLevel.EYE, 0.5, P.min_support - 1)
    assert main_target(report(weak_eye, face_t), P) is face_t  # глаз без опоры — к лицу
    table = ts(TargetLevel.OBJECT, 1.0, 9000, subject=0)
    body = ts(TargetLevel.BODY, 3.0, 9000, subject=1)
    assert main_target(report(table, body), P) is body  # живой объект важнее предмета
    assert main_target(report(table), P) is table
    assert main_target(report(), P) is None
    # с объектами кадра: крошечный человек в пейзаже не главный — главное кадр
    tiny = Subjects((person(0, 0.04),))
    assert main_target(report(ts(TargetLevel.BODY, 3.0)), P, tiny) is None
    big = Subjects((person(0, 0.4),))
    assert main_target(report(ts(TargetLevel.BODY, 3.0)), P, big) is not None


def facts(rep: FocusReport, *subjects: Subject) -> FrameFacts:
    return frame_facts(rep, Subjects(subjects), SIZE, P)


def codes(f: FrameFacts, *others: FrameFacts) -> list[FindingCode]:
    ctx = series_context([f, *others])
    return [x.code for x in findings(f, ctx, P)]


SHARP = report(ts(TargetLevel.FACE, 1.0), frame_sigma=1.0)
MAN = person(0, 0.5, face())


def test_sharp_frame_has_no_findings() -> None:
    assert codes(facts(SHARP, MAN), facts(SHARP, MAN)) == []


def test_focus_missed_versus_soft_overall() -> None:
    """Лицо вдвое мягче, чем в соседнем кадре: если резко что-то другое (фон) — фокус мимо;
    если резкого нет нигде — мягко всё. Малая ГРИП (лицо резкое, фон мягкий) — не дефект."""
    missed = facts(report(ts(TargetLevel.FACE, 2.0), frame_sigma=1.0), MAN)
    soft = facts(report(ts(TargetLevel.FACE, 2.0), frame_sigma=1.9), MAN)
    best = facts(SHARP, MAN)
    assert codes(missed, best) == [FindingCode.FOCUS_MISSED]
    assert codes(soft, best) == [FindingCode.SOFT_OVERALL]
    bokeh = facts(report(ts(TargetLevel.FACE, 1.0), frame_sigma=1.0), MAN)
    assert codes(bokeh, best) == []
    # серия из одного кадра — сравнить не с чем, выводов о резкости нет
    assert codes(missed) == []


def test_softness_invisible_on_screen_is_level_one() -> None:
    """Вдвое мягче соседа, но на экране (1920 px) σ меньше 1,1 px — целиком этого не видно:
    тяжесть не выше 0,45 (уровень 1, не брак). Кадр 4000 px: σ 2 px — 0,96 на экране; σ 3 px
    — 1,44, видно. Снимок меньше экрана не растягивается."""
    big = Size(4000, 3000)

    def found(sigma: float, best: float, size: Size = big) -> tuple[FindingCode, float]:
        def f(s: float) -> FrameFacts:
            return frame_facts(report(ts(TargetLevel.FACE, s), frame_sigma=0.4),
                               Subjects((MAN,)), size, P)  # fmt: skip

        a = f(sigma)
        ((x,),) = [findings(a, series_context([a, f(best)]), P)]
        return x.code, x.severity

    assert found(2.0, 1.0) == (FindingCode.FOCUS_MISSED, pytest.approx(0.45))
    assert found(3.0, 1.5) == (FindingCode.FOCUS_MISSED, pytest.approx(1.0))
    assert found(1.2, 0.6, Size(1200, 900)) == (FindingCode.FOCUS_MISSED, pytest.approx(1.0))
    assert found(1.0, 0.5, Size(1200, 900)) == (FindingCode.FOCUS_MISSED, pytest.approx(0.45))


def test_shake_panning_and_subject_motion() -> None:
    """Смазан кадр и лицо в одном направлении — шевелёнка; смазан только фон при резком
    лице — проводка (не дефект); смазано лицо при резком фоне — смаз объекта."""
    blur = (3.0, 1.0, 0.3)
    shake = facts(report(ts(TargetLevel.FACE, 2.5, motion=blur), frame_motion=blur), MAN)
    panning = facts(report(ts(TargetLevel.FACE, 1.0), frame_motion=blur), MAN)
    moving = facts(report(ts(TargetLevel.FACE, 2.5, motion=blur)), MAN)
    best = facts(SHARP, MAN)
    assert codes(shake, best) == [FindingCode.CAMERA_SHAKE]
    assert codes(panning, best) == []
    assert codes(moving, best) == [FindingCode.SUBJECT_MOTION]
    # направление кадра поперёк направления лица — не шевелёнка, а смаз объекта
    across = facts(report(ts(TargetLevel.FACE, 2.5, motion=blur),
                          frame_motion=(3.0, 1.0, 0.3 + math.pi / 2)), MAN)  # fmt: skip
    assert codes(across, best) == [FindingCode.SUBJECT_MOTION]
    # ориентированная фактура у предела прибора: вдоль 0,64, поперёк 0,3 — не смаз
    texture = facts(report(ts(TargetLevel.FACE, 1.0), frame_motion=(0.64, 0.3, 1.0)), MAN)
    assert texture.frame_motion is None and codes(texture, best) == []


def test_strands_are_not_motion() -> None:
    """Пряди на профиле: края одной ориентации уширены, но таких краёв больше, чем поперечных
    (DirectionalBlur.edge_balance > 1), — это не смаз (Dep1 181850–181853 уходили в брак);
    у смаза их меньше. Отчёт прежней версии (баланса нет) судится как раньше."""
    strands = facts(report(ts(TargetLevel.FACE, 1.1, motion=(1.7, 0.5, 2.2, 1.4))), MAN)
    moving = facts(report(ts(TargetLevel.FACE, 2.5, motion=(3.0, 1.0, 0.3, 0.3))), MAN)
    old = facts(report(ts(TargetLevel.FACE, 1.1, motion=(1.7, 0.5, 2.2))), MAN)
    best = facts(SHARP, MAN)
    assert strands.main_motion is None and codes(strands, best) == []
    assert codes(moving, best) == [FindingCode.SUBJECT_MOTION]
    assert old.main_motion is not None


def test_shake_of_a_soft_frame_with_weak_direction() -> None:
    """Кадр мягок в серии, и края кадра уширены в одном направлении слабее motion_ratio (на
    тексте и фактуре так выходит и заметный смаз): шевелёнка, а не «мягко всё», с тяжестью
    по мягкости. Без мягкости та же направленность — не дефект; у расфокуса её нет."""
    skew, round_ = (1.6, 1.0, 0.3), (1.1, 1.0, 0.3)
    shaken = facts(report(ts(TargetLevel.FACE, 2.0), frame_sigma=1.9, frame_motion=skew), MAN)
    defocus = facts(report(ts(TargetLevel.FACE, 2.0), frame_sigma=1.9, frame_motion=round_), MAN)
    sharp = facts(report(ts(TargetLevel.FACE, 1.0), frame_motion=skew), MAN)
    best = facts(SHARP, MAN)
    assert shaken.frame_motion is None and shaken.frame_skew is not None
    (f,) = findings(shaken, series_context([shaken, best]), P)
    assert f.code is FindingCode.CAMERA_SHAKE
    assert f.severity == pytest.approx(1.0)  # вдвое мягче лучшего — как у «мягко всё»
    assert f.evidence["soft"] == pytest.approx(2.0)
    assert codes(defocus, best) == [FindingCode.SOFT_OVERALL]
    assert codes(sharp, best) == []
    # лицо смазано поперёк направленности кадра — смаз объекта, не шевелёнка
    across = facts(report(ts(TargetLevel.FACE, 2.5, motion=(3.0, 1.0, 0.3 + math.pi / 2)),
                          frame_sigma=1.9, frame_motion=skew), MAN)  # fmt: skip
    assert codes(across, best) == [FindingCode.SUBJECT_MOTION]
    # пейзаж: мягкость — по самой резкой части кадра
    scene = facts(report(frame_sigma=2.0, frame_motion=(1.6, 1.0, 0.0)))
    assert codes(scene, facts(report(frame_sigma=1.0))) == [FindingCode.CAMERA_SHAKE]
    assert codes(scene) == []  # одиночный кадр — сравнить не с чем


def test_dynamics_of_limbs_is_not_a_defect() -> None:
    """LABELING v1.1: смазаны руки, ноги, волосы при резком лице — приём. У человека смаз
    только тела не считается; у животного или предмета — считается."""
    blur = (3.0, 1.0, 0.3)
    dance = facts(report(ts(TargetLevel.FACE, 1.0), ts(TargetLevel.BODY, 2.5, motion=blur)), MAN)
    assert dance.main_motion is None
    assert codes(dance, facts(SHARP, MAN)) == []
    dog = Subject(
        0, SubjectCategory.ANIMAL, "dog", Box(500, 300, 1000, 900), 0.9, None, None, None, (), 0.5
    )
    run = facts(report(ts(TargetLevel.BODY, 2.5, motion=blur)), dog)
    assert run.main_motion is not None and run.main_motion.level is TargetLevel.BODY


def test_animal_motion_needs_wide_blur() -> None:
    """У животного смаз мерится только по телу, где шерсть и усы дают направленные края:
    неподвижная кошка с усами (Commons) — отношение 2,65 при σ вдоль 1,2 px. У животного σ
    вдоль должно быть не меньше 2 px; у лица человека хватает 1 px. Без смаза главного
    направленный кадр — не шевелёнка: кошка занимает кадр, и края кадра те же."""
    cat = Subject(
        0, SubjectCategory.ANIMAL, "cat", Box(300, 100, 1300, 1000), 0.9, None, None, None, (), 0.8
    )
    whiskers = (1.2, 0.45, 2.7)
    still = facts(report(ts(TargetLevel.BODY, 1.2, motion=whiskers), frame_motion=whiskers), cat)
    assert still.main_motion is None and codes(still) == []
    moving = facts(report(ts(TargetLevel.BODY, 2.5, motion=(2.4, 1.0, 2.7))), cat)
    assert moving.main_motion is not None and codes(moving) == [FindingCode.SUBJECT_MOTION]
    face_level = facts(report(ts(TargetLevel.FACE, 1.2, motion=whiskers)), MAN)
    assert face_level.main_motion is not None  # у человека порог прежний


def test_animal_with_head_moves_by_head() -> None:
    """У животного с измеримой головой (поза AP-10K) смаз — по голове, порог σ вдоль 1,8 px:
    смазанные головы (Commons) — 1,99–4,08, неподвижные с рогами, шерстью и усами — до 1,6
    при отношении до 3,05. Смазанное тело при резкой голове — динамика (лапы, хвост)."""
    goat = Subject(
        0,
        SubjectCategory.ANIMAL,
        "sheep",
        Box(300, 100, 1300, 1000),
        0.9,
        None,
        None,
        None,
        (),
        0.8,
    )

    def at(head_motion: tuple[float, float, float] | None, body_motion=None):  # type: ignore[no-untyped-def]
        return facts(report(ts(TargetLevel.HEAD, 1.0, motion=head_motion),
                            ts(TargetLevel.BODY, 1.2, motion=body_motion)), goat)  # fmt: skip

    running = at((2.3, 0.9, 0.2))  # мотнувшая головой кошка: 2,63 при σ вдоль 2,34
    assert running.main_motion is not None and running.main_motion.level is TargetLevel.HEAD
    assert codes(running) == [FindingCode.SUBJECT_MOTION]
    horns = at((0.95, 0.31, 1.0))  # рога и шерсть неподвижного оленя: 3,05 при 0,95
    kitten = at((1.08, 0.5, 1.0))  # усы котёнка: 2,15 при 1,08
    assert horns.main_motion is None and kitten.main_motion is None
    yawn = at((1.6, 0.79, 1.0))  # усы зевающей львицы: 2,03 при 1,6
    assert yawn.main_motion is None
    assert at((1.99, 0.3, 0.2)).main_motion is not None  # самая слабая смазанная голова
    tail = at(None, body_motion=(3.0, 1.0, 0.3))  # хвост и лапы смазаны, голова резкая
    assert tail.main_motion is None and codes(tail) == []


def test_objects_get_no_motion_or_exposure_findings() -> None:
    """Предмет сам не движется, а белое у него — по замыслу: главный — плетёный стул с
    «направленными» краями (Apolda-23) или белая буква (Apolda-40) — без смаза и пересвета.
    Резкость предмета по-прежнему сравнивается."""
    chair = Subject(0, SubjectCategory.OBJECT, "chair", Box(400, 300, 900, 900), 0.9, None, None,
                    None, (), 0.4)  # fmt: skip
    wicker = report(ts(TargetLevel.OBJECT, 2.5, motion=(3.0, 0.8, 2.6)))
    white = Tones(9000, 0.2, 0.98, 0.99, 0.65, 0.0)
    rep = ExposureReport(white, None, (SubjectTones(0, None, white),), 1.0)
    f = frame_facts(wicker, Subjects((chair,)), SIZE, P, exposure=rep)
    assert f.main_motion is None and f.main_tones is None
    assert f.main is not None and f.main.target.level is TargetLevel.OBJECT
    sharp = frame_facts(report(ts(TargetLevel.OBJECT, 1.0)), Subjects((chair,)), SIZE, P)
    assert codes(f, sharp) == [FindingCode.FOCUS_MISSED]  # стул мягче соседа, фон резкий


def test_frame_sharpness_needs_the_same_view() -> None:
    """σ самой резкой части кадра сравнивается только с кадрами того же вида (сходство
    эмбеддингов ≥ same_view); вид неизвестен — со всеми, как без эмбеддингов."""
    a, b = np.array([1.0, 0.0], np.float32), np.array([0.8, 0.6], np.float32)  # сходство 0,8
    near = np.array([0.95, np.sqrt(1 - 0.95**2)], np.float32)  # с a — 0,95
    sharp = replace(facts(report(frame_sigma=1.0)), view=a)
    other = replace(facts(report(frame_sigma=2.0)), view=b)
    again = replace(facts(report(frame_sigma=2.0)), view=near)
    assert codes(other, sharp) == []  # другой вид — сравнивать не с чем
    assert codes(again, sharp) == [FindingCode.SOFT_OVERALL]
    unknown = facts(report(frame_sigma=2.0))
    assert codes(unknown, sharp) == [FindingCode.SOFT_OVERALL]
    ctx = series_context([sharp, other, again])
    assert frame_ratio(other, ctx) == 1.0 and frame_ratio(again, ctx) == 2.0
    # порог вида — из параметров ранжирования: при 0,7 виды a и b — один вид
    loose = RankingParams(findings=replace(P, same_view=0.7))
    ranked = rank_series(0, IDS[:2], [sharp, other], loose).verdicts
    assert [f.code for v in ranked for f in v.findings] == [FindingCode.SOFT_OVERALL]


def test_closed_eyes_of_group_members() -> None:
    """Глаза закрыты у главного — тяжесть 1 (брак), у другого члена группы — ниже порога
    брака (моргнувший сопровождающий не уводит кадр в брак целиком: находка и место ниже);
    у прохожего позади с мелким лицом — не в счёт (он не в группе)."""
    friend = person(
        1, 0.4, face(Box(1000, 150, 1140, 320), closed=True), box=Box(950, 100, 1250, 1000)
    )
    passer = person(2, 0.05, face(Box(100, 400, 120, 420), closed=True), box=Box(90, 390, 130, 480))
    main_closed = person(0, 0.5, face(closed=True))
    f = facts(SHARP, main_closed, friend, passer)
    out = findings(f, series_context([f]), P)
    closed = [(x.subject, x.severity) for x in out if x.code is FindingCode.EYES_CLOSED]
    assert closed == [(0, 1.0), (1, P.eye_other_closed_severity)]
    assert P.eye_other_closed_severity < RankingParams().reject_severity
    only_friend = facts(SHARP, person(0, 0.5, face()), friend)
    fine = facts(SHARP, person(0, 0.5, face()), person(1, 0.4, face(Box(1000, 150, 1140, 320)),
                                                      box=Box(950, 100, 1250, 1000)))  # fmt: skip
    ranked = rank_series(0, IDS[:2], [only_friend, fine])
    blinked = next(v for v in ranked.verdicts if v.photo == IDS[0])
    assert not blinked.rejected and blinked.rank == 2
    assert [x.code for x in blinked.findings] == [FindingCode.EYES_CLOSED]


def test_eyes_only_when_the_main_subject_is_a_person() -> None:
    """Главного объекта нет (человек мельче порога заметности — пейзаж с человеком у края)
    или главный — не человек: моргание людей в кадре — не дефект, в брак не уводит."""
    small = person(0, 0.08, face(closed=True))  # заметность ниже min_main_prominence 0,1
    f = facts(SHARP, small)
    assert f.main_subject is None and f.closed_eyes == ()
    dog = Subject(1, SubjectCategory.ANIMAL, "dog", Box(100, 300, 600, 900), 0.9, None, None,
                  None, (), 0.6)  # fmt: skip
    owner = person(0, 0.2, face(closed=True))
    with_dog = facts(report(ts(TargetLevel.BODY, 1.0, subject=1)), dog, owner)
    assert with_dog.main_subject is dog and with_dog.closed_eyes == ()


def test_iris_decides_between_closed_and_looking_down() -> None:
    """Веки сомкнуты по мерам — решает радужка: видна тёмная полоска (взгляд вниз,
    NRW-153: 0,08) — полузакрыт; одни ресницы (NRW-130: 0) — закрыт, даже если по мерам
    вышло бы «полузакрыт». Открытый по мерам глаз радужкой не перепроверяется."""
    big = Face(Box(0, 0, 200, 200), 0.9, None, eye_left=eye(0.9, 0.3), eye_right=eye(0.9, 0.3))
    assert eye_state(big, eye(0.4, 0.05, iris=0.08), P) == "half"
    assert eye_state(big, eye(0.4, 0.05, iris=0.0), P) == "closed"
    assert eye_state(big, eye(0.55, 0.13, iris=0.02), P) == "closed"
    assert eye_state(big, eye(0.55, 0.13, iris=P.eye_iris_visible), P) == "half"
    assert eye_state(big, eye(0.9, 0.3, iris=0.0), P) == "open"


def test_wink_is_not_a_defect() -> None:
    """Подмигивание — выражение, не брак: ни у главного, ни у члена группы."""
    wink = Face(
        FACE_BOX,
        0.9,
        None,
        eye_left=eye(0.4, 0.05),
        eye_right=eye(0.9, 0.3),
        head_pose=HeadPose(-5.0, 0.0, 0.0),
    )
    f = facts(SHARP, person(0, 0.5, wink))
    assert f.closed_eyes == () and f.half_eyes == ()
    assert codes(f) == []


def test_half_closed_eyes_are_a_defect_not_a_reject() -> None:
    """Полузакрыты (LABELING, уровень 1): находка 0,5 у главного и 0,35 у члена группы —
    кадр хуже, но не брак; закрыты — брак."""
    half = Face(FACE_BOX, 0.9, None, eye_left=eye(0.55, 0.13), eye_right=eye(0.55, 0.13))
    friend = person(1, 0.4, face(Box(1000, 150, 1140, 320)), box=Box(950, 100, 1250, 1000))
    f = facts(SHARP, person(0, 0.5, half), friend)
    found = [(x.code, x.subject, x.severity) for x in findings(f, series_context([f]), P)]
    assert found == [(FindingCode.EYES_HALF_CLOSED, 0, 0.5)]
    ranked = rank_series(0, IDS[:1], [f])
    assert not ranked.verdicts[0].rejected


def test_closed_eyes_in_profile_are_a_finding_not_a_reject() -> None:
    """В профиль сетка видит и ближний глаз сбоку: у девушки в очках (Dep1 181850(0)) точки
    глаза легли на оправу — ложный брак. «Закрыты» в профиль — находка ниже порога брака;
    вполоборота — по-прежнему брак."""
    shut, wild = eye(0.06, 0.04), eye(0.08, 0.38)

    def turned(yaw: float) -> Subject:
        f = Face(FACE_BOX, 0.9, None, eye_left=wild, eye_right=shut,
                 head_pose=HeadPose(yaw, -2.0, 0.0))  # fmt: skip
        return person(0, 0.5, f)

    profile = facts(SHARP, turned(50.0))
    (found,) = findings(profile, series_context([profile]), P)
    assert found.code is FindingCode.EYES_CLOSED
    assert found.severity == pytest.approx(P.eye_profile_closed_severity)
    assert not rank_series(0, IDS[:1], [profile]).verdicts[0].rejected
    half_turned = facts(SHARP, turned(40.0))  # вполоборота: видны оба, моргание — брак
    assert rank_series(0, IDS[:1], [half_turned]).verdicts[0].rejected


def test_cut_face_and_joint() -> None:
    """Лицо срезано боковым или нижним краем — дефект; срезана макушка при крупном плане —
    нет (портретное кадрирование); колено у самого нижнего края — край режет по суставу."""
    side = person(0, 0.5, face(Box(0, 150, 140, 330)))
    assert FindingCode.SUBJECT_CUT in codes(facts(SHARP, side))
    top = person(0, 0.5, face(Box(650, 0, 800, 180)))
    assert codes(facts(SHARP, top)) == []
    # крупный план: лицо выше половины кадра, подбородок у нижнего края — по замыслу
    close = person(0, 0.9, face(Box(500, 400, 900, 1000)), box=Box(400, 300, 1000, 1000))
    assert codes(facts(SHARP, close)) == []
    low = person(0, 0.5, face(Box(650, 700, 800, 1000)), box=Box(550, 600, 950, 1000))
    assert FindingCode.SUBJECT_CUT in codes(facts(SHARP, low))  # то же у мелкого лица — срез
    xy = np.zeros((17, 2), np.float32)
    conf = np.zeros(17, np.float32)
    i = COCO17.index(KeypointRole.KNEE_LEFT)
    assert i is not None
    xy[i], conf[i] = (700, 995), 0.9
    knee = person(0, 0.5, face(), Keypoints(COCO17, xy, conf))
    assert codes(facts(SHARP, knee)) == [FindingCode.CUT_AT_JOINT]
    # общий план: человек ниже 0,6 высоты кадра — край у его колена не кадрирование человека
    small = person(0, 0.5, face(), Keypoints(COCO17, xy, conf), box=Box(600, 450, 800, 1000))
    assert codes(facts(SHARP, small)) == []
    # у зверя точки «колено» и «локоть» тоже есть, но правило — о кадрировании человека
    # (лапы спящей кошки у края кадра, Open Images: семь таких «срезов» до правила)
    ak = np.zeros((17, 2), np.float32)
    ac = np.zeros(17, np.float32)
    j = AP10K.index(KeypointRole.KNEE_LEFT)
    assert j is not None
    ak[j], ac[j] = (700, 995), 0.9
    cat = Subject(0, SubjectCategory.ANIMAL, "cat", BODY_BOX, 0.9, None, None,
                  Keypoints(AP10K, ak, ac), (), 0.5)  # fmt: skip
    assert codes(facts(report(ts(TargetLevel.BODY, 1.0)), cat)) == []


def test_scene_without_main_subject() -> None:
    """Главного объекта нет (пейзаж): мягкость — по самой резкой части кадра, смаз кадра —
    шевелёнка."""
    scene = facts(report(frame_sigma=2.0))
    best = facts(report(frame_sigma=1.0))
    assert scene.main is None and codes(scene, best) == [FindingCode.SOFT_OVERALL]
    shaken = facts(report(frame_sigma=2.0, frame_motion=(3.0, 1.0, 0.0)))
    assert codes(shaken, best) == [FindingCode.CAMERA_SHAKE]
    # направлен, но резок, как сосед того же вида (рябь на воде, сетка) — не шевелёнка;
    # одиночный — сравнить не с чем, решает направленность
    rippled = facts(report(frame_sigma=1.2, frame_motion=(3.0, 1.0, 0.0)))
    assert codes(rippled, best) == []
    assert codes(rippled) == [FindingCode.CAMERA_SHAKE]


def test_motion_degrees_and_severity_scale() -> None:
    m = Motion(math.pi / 4, 3.0)
    assert m.degrees == pytest.approx(45.0)
    moving = facts(report(ts(TargetLevel.FACE, 2.5, motion=(2.0, 1.0, 0.0))), MAN)
    (f,) = findings(moving, series_context([moving, facts(SHARP, MAN)]), P)
    assert f.severity == pytest.approx(0.5)  # на пороге (σ вдоль/поперёк = 2) — 0,5


def test_frame_sharpness_needs_support() -> None:
    """Резкость кадра на скудной карте (превью: десятки краёв, σ у предела прибора) не
    сравнивается — иначе шум становится «мягко всё»."""
    sparse = FocusReport(RegionSharpness(80, 80, 1.0, 2.0, None), (), 1.0)
    f = facts(sparse)
    assert f.frame_sigma is None
    assert codes(f, facts(report(frame_sigma=1.0))) == []


def test_exposure_of_main_subject() -> None:
    """Пересвет — выбита кожа главного человека; недодержка — темны и светлые тона кожи, и в
    кадре нет светлого. Почти чёрный человек — силуэт, светлый кадр — контровой свет или
    сцена по замыслу. Без главного объекта и без замера — выводов нет."""

    def tone(p50: float, p95: float, clipped: float = 0.0) -> Tones:
        return Tones(5000, p50 / 2, p50, p95, clipped, 0.0)

    def run(skin: Tones, frame_p95: float, *, main: bool = True) -> list[tuple[FindingCode, float]]:
        rep = ExposureReport(
            frame=tone(0.3, frame_p95),
            background=None,
            subjects=(SubjectTones(0, skin, tone(0.5, 0.8)),),
            scale=1.0,
        )
        man = MAN if main else person(0, 0.04, face())  # мельче 10 % — не главный
        f = frame_facts(SHARP, Subjects((man,)), SIZE, P, exposure=rep)
        return [(x.code, x.severity) for x in findings(f, series_context([f]), P)]

    assert run(tone(0.5, 0.8), 0.9) == []
    ((code, severity),) = run(tone(0.9, 1.0, clipped=0.15), 1.0)
    assert code is FindingCode.SUBJECT_OVEREXPOSED and severity == pytest.approx(0.75)
    ((code, severity),) = run(tone(0.12, 0.2), 0.35)
    assert code is FindingCode.SUBJECT_UNDEREXPOSED and severity == pytest.approx(5 / 6)
    assert run(tone(0.12, 0.2), 0.9) == []  # в кадре есть светлое: контровой свет, сцена
    assert run(tone(0.03, 0.2), 0.35) == []  # силуэт
    assert run(tone(0.9, 1.0, clipped=0.5), 1.0, main=False) == []  # главное — кадр
    no_exposure = frame_facts(SHARP, Subjects((MAN,)), SIZE, P)
    assert no_exposure.frame_tones is None and findings(no_exposure, series_context([]), P) == ()


def test_exposure_against_the_series() -> None:
    """Сцена без живого объекта: по самому кадру выводов нет, а рядом с остальными кадрами
    серии — есть: светлее медианы на ступень и больше и выбит — выбиты света; темнее, и
    светлого в кадре нет, — провалены тени. Смена сюжета тоже сдвигает середину тонов, но
    не выбивает света и оставляет светлое в кадре. У человека — то же по коже, если
    абсолютные пороги промолчали."""

    def scene(p50: float, p95: float, clipped: float = 0.0) -> FrameFacts:
        rep = ExposureReport(Tones(5000, p50 / 2, p50, p95, clipped, 0.0), None, (), 1.0)
        return frame_facts(report(), Subjects(()), SIZE, P, exposure=rep)

    def found(f: FrameFacts, *others: FrameFacts) -> list[tuple[FindingCode, float]]:
        return [(x.code, x.severity) for x in findings(f, series_context([f, *others]), P)
                if x.code.value.startswith("exposure")]  # fmt: skip

    normal = [scene(0.4, 0.8, 0.01), scene(0.42, 0.82, 0.01)]
    ((code, severity),) = found(scene(0.8, 1.0, 0.15), *normal)
    assert code is FindingCode.HIGHLIGHTS_CLIPPED and severity == pytest.approx(0.75)
    ((code, severity),) = found(scene(0.1, 0.3), *normal)  # −4,4 ступени
    assert code is FindingCode.SHADOWS_CRUSHED and severity == pytest.approx(1.0)
    assert found(scene(0.1, 0.7), *normal) == []  # темнее, но светлое в кадре есть
    assert found(scene(0.8, 1.0, 0.03), *normal) == []  # светлее, но не выбит
    assert found(scene(0.8, 1.0, 0.3)) == []  # один кадр — сравнить не с чем
    assert found(normal[0], *normal[1:]) == []

    def man(p50: float, frame_p95: float) -> FrameFacts:
        skin = Tones(5000, p50 / 2, p50, p50 * 1.6, 0.0, 0.0)
        rep = ExposureReport(Tones(5000, 0.1, 0.3, frame_p95, 0.0, 0.0), None,
                             (SubjectTones(0, skin, skin),), 1.0)  # fmt: skip
        return frame_facts(SHARP, Subjects((MAN,)), SIZE, P, exposure=rep)

    dark = man(0.22, 0.4)  # p95 кожи 0,35 — выше under_p95: по самому кадру не недодержка
    assert found(dark) == []
    ((code, _),) = found(dark, man(0.5, 0.9), man(0.52, 0.9))
    assert code is FindingCode.SUBJECT_UNDEREXPOSED


def test_exposure_region_face_or_body() -> None:
    """Тона главного: кожа лица, а без лица — маска."""
    face_t, body_t = Tones(900, 0.4, 0.5, 0.6, 0.0, 0.0), Tones(9000, 0.1, 0.2, 0.3, 0.0, 0.0)
    rep = ExposureReport(body_t, None, (SubjectTones(0, face_t, body_t),), 1.0)
    assert frame_facts(SHARP, Subjects((MAN,)), SIZE, P, exposure=rep).main_tones == face_t
    rep = ExposureReport(body_t, None, (SubjectTones(0, None, body_t),), 1.0)
    assert frame_facts(SHARP, Subjects((MAN,)), SIZE, P, exposure=rep).main_tones == body_t


def test_main_subject_does_not_depend_on_measurability() -> None:
    """Главный — самый заметный объект, даже если его цели не измерить (мало краёв): иначе
    главным стал бы менее заметный, но измеримый. Тогда главной цели нет, и выводов о
    резкости тоже нет — ни о главном, ни «мягко всё» по кадру."""
    weak = ts(TargetLevel.BODY, 2.0, P.min_support - 1, subject=0)
    other = ts(TargetLevel.BODY, 1.0, 5000, subject=1)
    rep = report(weak, other, frame_sigma=3.0)
    people = Subjects((person(0, 0.5), person(1, 0.3, box=Box(1000, 100, 1400, 1000))))
    assert main_subject(rep, P, people) == 0 and main_target(rep, P, people) is None
    f = frame_facts(rep, people, SIZE, P)
    assert f.main is None and f.main_subject is not None and f.main_subject.index == 0
    sharp = frame_facts(report(weak, other, frame_sigma=1.0), people, SIZE, P)
    assert codes(f, sharp) == []  # кадр втрое мягче соседа, но главного не измерить


def test_series_compares_on_common_level() -> None:
    """Расфокус уменьшает число краёв: у мягкого кадра глаз ушёл ниже порога опоры, и кадр
    мерится «по лицу». Серия сравнивает всех на общем уровне — лице, и мягкий кадр вдвое
    хуже соседей, а не «резче всех» среди одного себя."""
    sharp = report(ts(TargetLevel.EYE, 1.0, 300), ts(TargetLevel.FACE, 1.0), frame_sigma=1.0)
    soft = report(ts(TargetLevel.EYE, 2.0, P.min_support - 1), ts(TargetLevel.FACE, 2.0),
                  frame_sigma=1.9)  # fmt: skip
    series = [facts(sharp, MAN), facts(sharp, MAN), facts(soft, MAN)]
    assert series[2].main is not None and series[2].main.target.level is TargetLevel.FACE
    assert common_level(series) is TargetLevel.FACE
    ranked = rank_series(0, IDS[:3], series)
    worst = next(v for v in ranked.verdicts if v.photo == IDS[2])
    assert [f.code for f in worst.findings] == [FindingCode.SOFT_OVERALL]
    # общего уровня нет: берётся измеримый в большинстве, у остальных главной цели нет
    body = report(ts(TargetLevel.BODY, 1.0))
    mixed = [facts(sharp, MAN), facts(sharp, MAN), facts(body, MAN)]
    assert common_level(mixed) is TargetLevel.EYE
    assert at_level(mixed[2], TargetLevel.EYE).main is None


def test_main_subject_is_chosen_by_series() -> None:
    """Прохожий в одном кадре крупнее группы: главным кадра стал бы он, но главный серии —
    тот, кто главный в большинстве кадров; в кадре с прохожим он же (сопоставлен по лицу)."""

    def man(index: int, prominence: float, x: float, height: float = 180) -> Subject:
        f = face(Box(x, 150, x + 0.8 * height, 150 + height))
        return person(index, prominence, f, box=Box(x - 100, 100, x + 250, 1000))

    def inp(*people: Subject) -> FrameInput:
        targets = [ts(TargetLevel.FACE, 1.0, subject=x.index) for x in people]
        return FrameInput(report(*targets), Subjects(people), SIZE)

    alone = inp(man(0, 0.4, 300))
    passer = inp(man(0, 0.6, 900, 300), man(1, 0.4, 310))
    frames = [alone, passer, alone]
    assert series_main(frames, P) == [0, 1, 0]
    built = series_facts(frames, P)
    assert [f.main_subject.index for f in built if f is not None and f.main_subject] == [0, 1, 0]
    # главного серии в кадре нет (остался второй из пары): свой главный остаётся — по нему
    # глаза, срез, экспозиция, — но резкость с остальными не сравнивается. Одно лицо в
    # каждом кадре сопоставилось бы всегда (предел analysis.people), поэтому их двое.
    pair = inp(man(0, 0.5, 300), man(1, 0.3, 800, 150))
    second = inp(man(0, 0.3, 800, 150))
    assert series_main([pair, pair, second], P) == [0, 0, None]
    last = series_facts([pair, pair, second], P)[2]
    assert last is not None and last.main_subject is not None and last.main is None
    assert last.targets == ()


def test_series_track_of_animal_by_box() -> None:
    """Не люди сопоставляются по метке и перекрытию рамок: собака — главная в двух кадрах
    из трёх, в третьем рядом крупнее предмет — главной остаётся собака."""

    def thing(
        index: int, label: str, category: SubjectCategory, box: Box, prominence: float
    ) -> Subject:
        return Subject(index, category, label, box, 0.9, None, None, None, (), prominence)

    dog = thing(0, "dog", SubjectCategory.ANIMAL, Box(400, 300, 900, 900), 0.4)
    moved = thing(1, "dog", SubjectCategory.ANIMAL, Box(430, 310, 930, 900), 0.4)
    table = thing(0, "dining table", SubjectCategory.OBJECT, Box(0, 500, 1500, 1000), 0.7)

    def inp(*things: Subject) -> FrameInput:
        level = {
            SubjectCategory.ANIMAL: TargetLevel.BODY,
            SubjectCategory.OBJECT: TargetLevel.OBJECT,
        }
        targets = [ts(level[x.category], 1.0, subject=x.index) for x in things]
        return FrameInput(report(*targets), Subjects(things), SIZE)

    # живой важнее предмета и так; проверяем трек: во втором кадре собака — номер 1
    assert series_main([inp(dog), inp(table, moved), inp(dog)], P) == [0, 1, 0]
    far = thing(1, "dog", SubjectCategory.ANIMAL, Box(1200, 0, 1450, 200), 0.1)
    assert series_main([inp(dog), inp(table, far)], P) == [0, None]  # не перекрывается — другая
