"""Ранжирование (analysis.ranking, RankingStage): порядок в серии, брак, итог кадра
(лучший, равноценный, запасной, слабый), объяснение вкладами."""

import math
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from photoranker.analysis.findings import FrameFacts
from photoranker.analysis.ranking import RankingParams, rank_series
from photoranker.domain.findings import FindingCode
from photoranker.domain.geometry import Box, Point
from photoranker.domain.photo import PhotoId
from photoranker.domain.ranking import Outcome, ShootRanking
from photoranker.domain.series import Embedding
from photoranker.domain.sharpness import FocusReport, RegionSharpness
from photoranker.domain.subjects import Face, HeadPose, Subjects, TargetLevel
from photoranker.ingest import ingest_directory
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import EMBEDDING, FOCUS, RANKING, SUBJECTS, Role
from photoranker.pipeline.runner import Runner
from photoranker.pipeline.stage import PhotoContext, PhotoStage
from photoranker.stages.exposure import ExposureStage
from photoranker.stages.ranking import RankingStage
from photoranker.stages.series import SeriesStage
from photoranker.storage.catalog import Catalog, shoot_scope
from photoranker.storage.codec import decode
from tests.conftest import write_jpeg
from tests.test_findings import FACE_BOX, MAN, SHARP, P, eye, face, facts, person, report, ts
from tests.test_series_stage import ConstEmbedding, SquareFace

IDS = [PhotoId(c) for c in "abcd"]


def test_sharpest_first_rejects_after_unanalyzed_last() -> None:
    soft = facts(report(ts(TargetLevel.FACE, 1.3), frame_sigma=1.0), MAN)
    sharp = facts(SHARP, MAN)
    blink = facts(SHARP, person(0, 0.5, face(closed=True)))
    r = rank_series(7, IDS, [soft, blink, None, sharp])
    order = [v.photo for v in r.verdicts]
    assert order == [IDS[3], IDS[0], IDS[1], IDS[2]]  # резкий, помягче, брак, без анализа
    assert [v.rank for v in r.verdicts] == [1, 2, 3, 4]
    best, _, closed, unknown = r.verdicts
    assert closed.rejected and [f.code for f in closed.findings] == [FindingCode.EYES_CLOSED]
    assert not unknown.rejected and unknown.contributions == () and unknown.findings == ()
    assert best.main_subject == 0 and r.series == 7


def test_score_is_the_sum_of_contributions() -> None:
    soft = facts(report(ts(TargetLevel.FACE, 2.0), frame_sigma=1.0), MAN)  # фокус мимо
    r = rank_series(0, IDS[:2], [soft, facts(SHARP, MAN)])
    worst = r.verdicts[1]
    assert worst.photo == IDS[0] and worst.rejected  # тяжесть 1,0 ≥ 0,7
    assert worst.score == pytest.approx(sum(c.amount for c in worst.contributions))
    amounts = [abs(c.amount) for c in worst.contributions]
    assert amounts == sorted(amounts, reverse=True)  # объяснение — самое важное первым
    names = {c.feature for c in worst.contributions}
    assert {"focus.visible", "focus.fine", "focus.missed"} <= names


def test_outcomes_follow_what_a_culler_would_see() -> None:
    """Одинаковые кадры — равноценны (серия спорная); мягче на экране — запасной; мягче
    только при 100 % ниже порога находки — равноценен; найденный дефект, видимый только при
    100 %, — уже запасной; заметно хуже — слабый; брак — брак; один кадр — лучший."""
    a, b = facts(SHARP, MAN), facts(SHARP, MAN)
    same = rank_series(0, IDS[:2], [a, b])
    assert [v.outcome for v in same.verdicts] == [Outcome.BEST, Outcome.EQUAL] and same.disputed
    on_screen = facts(report(ts(TargetLevel.FACE, 1.3), frame_sigma=1.0), MAN)  # 1,3 px на экране
    r = rank_series(0, IDS[:2], [a, on_screen])
    assert [v.outcome for v in r.verdicts] == [Outcome.BEST, Outcome.SPARE] and not r.disputed

    def large(sigma: float) -> FrameFacts:  # 8000 px: 1 px кадра — 0,24 px экрана
        f = facts(report(ts(TargetLevel.FACE, sigma), frame_sigma=1.0), MAN)
        return replace(f, size=replace(f.size, width=8000, height=6000))

    big = large(1.0)
    r = rank_series(0, IDS[:2], [big, large(1.2)])  # мягче на 20 % — ни находки, ни на экране
    assert [v.outcome for v in r.verdicts] == [Outcome.BEST, Outcome.EQUAL]
    assert {c.feature for c in r.verdicts[1].contributions} == {"focus.fine"}
    r = rank_series(0, IDS[:2], [big, large(1.6)])  # находка, но на экране не видна
    v = r.verdicts[1]
    assert v.outcome is Outcome.SPARE and "defect.minor" in {c.feature for c in v.contributions}
    worse = facts(report(ts(TargetLevel.FACE, 1.45), frame_sigma=1.0), MAN)  # мягко, на экране
    blink = facts(SHARP, person(0, 0.5, face(closed=True)))
    r = rank_series(0, IDS[:3], [worse, blink, a])
    assert [v.outcome for v in r.verdicts] == [Outcome.BEST, Outcome.WEAK, Outcome.REJECT]
    assert [v.outcome for v in rank_series(0, IDS[:1], [a]).verdicts] == [Outcome.BEST]
    strict = rank_series(0, IDS[:2], [a, b], RankingParams(equal_margin=0.0))
    assert strict.disputed is False


def test_tie_break_orders_only_the_equal_frames() -> None:
    """Решатель ничьих (RankingParams.tie_break): среди лучшего и равноценных ему первым
    встаёт кадр с лучшим выражением — здесь обращённость к камере; балл, вклады и
    спорность серии те же, запасной остаётся на своём месте. Без tie_break (rules-v1) —
    порядок съёмки."""

    def facing(yaw: float) -> FrameFacts:
        f = Face(FACE_BOX, 0.9, None, eye_left=eye(0.9, 0.3), eye_right=eye(0.9, 0.3),
                 head_pose=HeadPose(yaw, 0.0, 0.0), smile=0.5)  # fmt: skip
        return facts(SHARP, person(0, 0.5, f))

    half = Face(FACE_BOX, 0.9, None, eye_left=eye(0.55, 0.13), eye_right=eye(0.55, 0.13))
    frames = [facing(60.0), facing(0.0), facing(20.0), facts(SHARP, person(0, 0.5, half))]
    plain = rank_series(0, IDS, frames)
    assert [v.photo for v in plain.verdicts] == IDS
    assert [v.outcome for v in plain.verdicts] == [
        Outcome.BEST, Outcome.EQUAL, Outcome.EQUAL, Outcome.SPARE
    ]  # fmt: skip
    p = RankingParams(tie_break=(("face.facing", 1.0),))
    r = rank_series(0, IDS, frames, p)
    assert [v.photo for v in r.verdicts] == [IDS[1], IDS[2], IDS[0], IDS[3]]
    assert [v.rank for v in r.verdicts] == [1, 2, 3, 4]
    assert [v.outcome for v in r.verdicts] == [
        Outcome.BEST, Outcome.EQUAL, Outcome.EQUAL, Outcome.SPARE
    ]  # fmt: skip
    assert r.disputed and [v.score for v in r.verdicts] == [v.score for v in plain.verdicts]
    assert all("face.facing" not in {c.feature for c in v.contributions} for v in r.verdicts)
    alone = rank_series(0, IDS[:2], [frames[0], frames[3]], p)  # равноценных нет — как было
    assert [v.photo for v in alone.verdicts] == IDS[:2]


def test_sharpness_is_compared_at_the_same_viewing_size() -> None:
    """Кадры одной серии разного разрешения (телефон: 12 и 50 Мп): σ в пикселях у 50-Мп
    кадра вдвое больше при той же резкости на экране — это не мягкость и не промах фокуса."""
    small = facts(SHARP, MAN)
    w, h = small.size.width, small.size.height
    doubled = facts(report(ts(TargetLevel.FACE, 2.0), frame_sigma=2.0), MAN)
    doubled = replace(doubled, size=replace(doubled.size, width=2 * w, height=2 * h))
    r = rank_series(0, IDS[:2], [small, doubled])
    assert all(v.findings == () for v in r.verdicts)
    assert [v.sharpness for v in r.verdicts] == [pytest.approx(1.0), pytest.approx(1.0)]
    assert r.verdicts[1].outcome is Outcome.EQUAL


@dataclass(frozen=True)
class GrayFocus(PhotoStage[FocusReport]):
    """Подделка резкости: чем темнее кадр, тем мягче лицо (σ = 1 + (255 − яркость)/100)."""

    implementation: ClassVar[str] = "focus.gray"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = FOCUS

    def run(self, ctx: PhotoContext) -> FocusReport:
        sigma = 1.0 + (255.0 - float(ctx.rgb().mean())) / 100.0
        return report(ts(TargetLevel.FACE, sigma), frame_sigma=1.0)


def test_ranking_stage_in_pipeline(tmp_path: Path) -> None:
    """Серия из трёх кадров одного «лица»: лучший — самый светлый (самый резкий по подделке)."""
    for i, level in enumerate([200, 250, 150]):
        img = np.full((300, 400, 3), level, np.uint8)
        img[100:160, 150:210] = 255  # «лицо» одного размера — одна серия
        write_jpeg(tmp_path / "shoot" / f"{i}.jpg", img, taken=datetime(2026, 10, 8, 12, 0, i))
    pipeline = Pipeline(
        (
            ConstEmbedding(),
            SquareFace(),
            GrayFocus(),
            ExposureStage(),
            SeriesStage(),
            RankingStage(),
        )
    )
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        rep = Runner(catalog, pipeline, workers=0).run(shoot)
        assert rep.failed == 0, rep.failures
        names = {rec.id: loc.rel_path for loc, rec in catalog.shoot_photos(shoot.id)}
        a = catalog.artifact(shoot_scope(shoot.id), "ranking", pipeline.fingerprint(RANKING))
        assert a is not None and a.payload is not None
        ranking = decode(ShootRanking, a.payload)
    assert ranking.model == "rules-v1" and len(ranking.items) == 1
    assert [names[v.photo] for v in ranking.items[0].verdicts] == ["1.jpg", "0.jpg", "2.jpg"]


@dataclass(frozen=True)
class TwoViews(PhotoStage[Embedding]):
    """Два вида одного места: белый угол кадра — второй вид. Сходство видов 0,8 — одна
    серия (порог серий 0,75), но не один вид (same_view 0,9)."""

    implementation: ClassVar[str] = "embed.two-views"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = EMBEDDING

    def run(self, ctx: PhotoContext) -> Embedding:
        second = float(ctx.rgb()[:20, :20].mean()) > 128
        return Embedding("views", np.array([0.8, 0.6] if second else [1.0, 0.0], np.float32))


@dataclass(frozen=True)
class NoSubjects(PhotoStage[Subjects]):
    implementation: ClassVar[str] = "subjects.none"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = SUBJECTS

    def run(self, ctx: PhotoContext) -> Subjects:
        return Subjects(())


@dataclass(frozen=True)
class GrayFrame(PhotoStage[FocusReport]):
    """Подделка резкости кадра без целей: чем темнее середина, тем мягче кадр."""

    implementation: ClassVar[str] = "focus.gray-frame"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = FOCUS

    def run(self, ctx: PhotoContext) -> FocusReport:
        return report(frame_sigma=1.0 + (255.0 - float(ctx.rgb()[100:200].mean())) / 100.0)


def test_frame_sharpness_compared_within_one_view(tmp_path: Path) -> None:
    """Без главного объекта сравнивается самая резкая часть кадра — и только с кадрами того
    же вида: клумба снизу против общего плана той же клумбы (Apolda-84…87) — не «мягко»,
    а повтор того же вида вдвое мягче — «мягко». Вид — эмбеддинг из EMBEDDING."""
    # 240 — ещё не выбит (CLIP 245): выбитый целиком рядом с серыми — пересвет сцены
    for i, (level, second) in enumerate([(240, False), (150, False), (150, True)]):
        img = np.full((300, 400, 3), level, np.uint8)
        img[:20, :20] = 255 if second else 0
        write_jpeg(tmp_path / "shoot" / f"{i}.jpg", img, taken=datetime(2026, 10, 10, 12, 0, i))
    pipeline = Pipeline(
        (TwoViews(), NoSubjects(), GrayFrame(), ExposureStage(), SeriesStage(), RankingStage())
    )
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        rep = Runner(catalog, pipeline, workers=0).run(shoot)
        assert rep.failed == 0, rep.failures
        names = {rec.id: loc.rel_path for loc, rec in catalog.shoot_photos(shoot.id)}
        a = catalog.artifact(shoot_scope(shoot.id), "ranking", pipeline.fingerprint(RANKING))
        assert a is not None and a.payload is not None
        ranking = decode(ShootRanking, a.payload)
    (series,) = ranking.items  # одна серия: сходство видов 0,8 выше порога серий
    codes = {names[v.photo]: [f.code for f in v.findings] for v in series.verdicts}
    assert codes == {"0.jpg": [], "1.jpg": [FindingCode.SOFT_OVERALL], "2.jpg": []}
    rel = {names[v.photo]: v.sharpness for v in series.verdicts}
    assert rel["2.jpg"] == pytest.approx(1.0) and rel["1.jpg"] < 0.6


def test_reject_goes_below_even_with_higher_score() -> None:
    """Брак ниже любого кадра без брака, даже с баллом выше: резкий кадр с закрытыми
    глазами (балл ≈ 0,5) — после мягкого кадра со срезанным лицом (≈ 0,2). Спорность —
    только между кадрами без брака: здесь он один."""
    cut = person(0, 0.5, face(Box(0, 150, 140, 330)))
    weak = facts(report(ts(TargetLevel.FACE, 1.45), frame_sigma=1.0), cut)
    blink = facts(SHARP, person(0, 0.5, face(closed=True)))
    r = rank_series(0, IDS[:2], [blink, weak])
    first, second = r.verdicts
    assert first.photo == IDS[1] and not first.rejected
    assert second.photo == IDS[0] and second.rejected and second.score > first.score
    assert not r.disputed


def test_mild_reject_code_below_threshold_is_not_a_reject() -> None:
    """Фокус мимо тяжести 0,5 (вполовину мягче лучшего) — находка, но не брак (порог 0,7)."""
    mild = facts(report(ts(TargetLevel.FACE, 1.5), frame_sigma=1.0), MAN)
    r = rank_series(0, IDS[:2], [mild, facts(SHARP, MAN)])
    v = r.verdicts[1]
    assert [(f.code, f.severity) for f in v.findings] == [
        (FindingCode.FOCUS_MISSED, pytest.approx(0.5))
    ]
    assert not v.rejected


def test_missing_sharpness_is_neutral() -> None:
    """У кадра нет измеримой главной цели — ему медиана серии: он не первый за счёт
    отсутствия штрафа и не последний за счёт отсутствия признака."""
    a = facts(report(ts(TargetLevel.FACE, 1.0), frame_sigma=1.0), MAN)
    b = facts(report(ts(TargetLevel.FACE, 1.3), frame_sigma=1.0), MAN)  # мягче, без находок
    c = facts(report(ts(TargetLevel.FACE, None), frame_sigma=1.0), MAN)  # σ лица не измерена
    assert c.main is None or c.main.edge_sigma_frame is None
    r = rank_series(0, IDS[:3], [a, b, c])
    assert [v.photo for v in r.verdicts] == [IDS[0], IDS[2], IDS[1]]  # c — посередине, как медиана
    middle = r.verdicts[1]
    assert {x.feature for x in middle.contributions} == {"focus.visible", "focus.fine"}


def test_analyzed_without_measurements_is_still_analyzed() -> None:
    """Кадр проанализирован, но мерить нечего (цели мельче порога опоры, находок нет):
    вкладов нет, а кадр — проанализирован; не проанализирован — только без фактов."""
    sparse = RegionSharpness(80, 80, 1.0, 2.0, None)  # карта кадра без опоры (превью)
    bare = facts(FocusReport(sparse, (ts(TargetLevel.FACE, 1.0, P.min_support - 1),), 1.0), MAN)
    r = rank_series(0, IDS[:2], [bare, None])
    first, second = r.verdicts
    assert first.analyzed and first.contributions == () and first.rank == 1
    assert not second.analyzed


def test_expression_of_the_group() -> None:
    """Выражение — по лицам группы не мельче eye_min_face: средняя улыбка и обращённость к
    камере, открытость глаз — у самого «закрытого» лица; в профиль — по ближнему глазу."""
    from photoranker.analysis.findings import expression
    from photoranker.domain.subjects import EyeObservation, Face, HeadPose

    def eye(openness: float) -> EyeObservation:
        return EyeObservation(Point(0, 0), 5, openness, 1.0, 0.3)

    def one(box: Box, smile: float, pose: HeadPose, left: float, right: float) -> Face:
        return Face(box, 0.9, None, eye(left), eye(right), pose, smile)

    big = Box(0, 0, 100, 100)
    a = one(big, 0.8, HeadPose(0, 0, 0), 0.9, 0.9)
    b = one(big, 0.4, HeadPose(60, 0, 0), 0.3, 0.9)  # профиль: ближний — правый глаз (0,9)
    c = one(big, 0.6, HeadPose(20, 0, 0), 0.3, 0.5)
    tiny = one(Box(0, 0, 30, 30), 0.0, HeadPose(0, 0, 0), 0.0, 0.0)  # мелкое — не судится
    e = expression([person(i, 0.5, f) for i, f in enumerate([a, b, c, tiny])], P)
    assert e is not None
    assert e.smile == pytest.approx(0.6)
    assert e.facing == pytest.approx((1.0 + 0.5 + math.cos(math.radians(20))) / 3)
    assert e.eyes_open == pytest.approx(0.4)  # c: (0,3 + 0,5) / 2; у b дальний глаз не в счёт
    assert expression([person(0, 0.5, tiny)], P) is None


def test_exposure_offset_from_the_series() -> None:
    """Отклонение от медианы серии — в ступенях по модулю (Y′ гамма-кодирована: 2,2 · log2
    отношения); почти чёрный тон и кадр без тонов не сравниваются."""
    from photoranker.analysis.ranking import GAMMA, ev_offsets
    from photoranker.domain.exposure import Tones

    def lit(p50: float | None) -> FrameFacts:
        tones = None if p50 is None else Tones(100, p50 / 2, p50, min(1.0, p50 * 2), 0.0, 0.0)
        return replace(facts(SHARP, MAN), main_tones=tones, frame_tones=tones)

    got = ev_offsets([lit(0.4), lit(0.4), lit(0.2), lit(None), lit(0.001), None])
    assert got[:3] == [pytest.approx(0.0), pytest.approx(0.0), pytest.approx(GAMMA)]
    assert got[3:] == [None, None, None]


def test_weightless_features_do_not_rank_or_explain() -> None:
    """Признаки без веса (выражение, экспозиция в серии) измеряются для калибровки, но в
    rules-v0 не меняют порядок и не входят в объяснение; с весом — меняют."""
    from photoranker.analysis.findings import Expression
    from photoranker.analysis.ranking import WEIGHTS, measure_series

    def smiling(smile: float) -> FrameFacts:
        return replace(facts(SHARP, MAN), expression=Expression(smile, 1.0, 0.9))

    frames = [smiling(0.1), smiling(0.9)]
    m = measure_series(frames, RankingParams())
    assert [v.values["face.smile"] for v in m.vectors if v is not None] == [0.1, 0.9]
    plain = rank_series(0, IDS[:2], frames)
    assert [v.photo for v in plain.verdicts] == IDS[:2]  # равны: порядок съёмки
    assert all(c.feature != "face.smile" for v in plain.verdicts for c in v.contributions)
    tuned = RankingParams(weights=(*WEIGHTS, ("face.smile", 0.5), ("face.facing", 0.0)))
    r = rank_series(0, IDS[:2], frames, tuned)
    assert [v.photo for v in r.verdicts] == [IDS[1], IDS[0]]
    assert {c.feature for c in r.verdicts[0].contributions} >= {"face.smile"}
    assert all(c.feature != "face.facing" for v in r.verdicts for c in v.contributions)
