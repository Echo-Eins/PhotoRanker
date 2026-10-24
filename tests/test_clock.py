"""Часы камер (analysis.clock): сдвиг второй камеры — по почти одинаковым кадрам обеих."""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from photoranker.analysis.clock import ClockFrame, ClockParams, camera_offsets
from photoranker.domain.series import SeriesSet
from photoranker.ingest import ingest_directory
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import SERIES
from photoranker.pipeline.runner import Runner
from photoranker.stages.series import SeriesStage
from photoranker.storage.catalog import Catalog, shoot_scope
from photoranker.storage.codec import decode

RNG = np.random.default_rng(3)


def moment(k: int, noise: float = 0.05) -> np.ndarray:
    """Вектор «момента k»: кадры одного момента почти одинаковы, разных — нет."""
    base = np.random.default_rng(k).normal(size=64)
    v = base / np.linalg.norm(base) + RNG.normal(scale=noise, size=64) / 8
    return (v / np.linalg.norm(v)).astype(np.float32)


def shoot(shift: float, moments: int = 8, extra: int = 0) -> list[ClockFrame]:
    """Камера a — опорная (кадров больше), b снимает те же моменты, её часы отстают на shift."""
    frames = []
    for k in range(moments):
        t = 600.0 * k
        frames += [ClockFrame("a", t, moment(k)), ClockFrame("a", t + 2, moment(k))]
        frames.append(ClockFrame("b", t + 5 - shift, moment(k)))
    frames += [ClockFrame("b", 99_999.0 + i, moment(1000 + i)) for i in range(extra)]
    return frames


def test_offset_is_found_from_shared_moments() -> None:
    (clock,) = camera_offsets(shoot(3600.0))
    assert clock.camera == "b" and clock.pairs == 8
    assert abs(clock.offset_s - (3600.0 - 4.0)) < 5  # опорные кадры — в 0 и 2 с от момента


def test_unrelated_frames_do_not_move_the_clock() -> None:
    """Свои кадры второй камеры (ничего похожего у первой) — не свидетели. Их много, и
    опорной становится b (у неё больше кадров): тот же сдвиг — у a, с обратным знаком."""
    (clock,) = camera_offsets(shoot(-1800.0, extra=20))
    assert clock.camera == "a" and clock.pairs == 16
    assert abs(clock.offset_s - (1800.0 + 4.0)) < 5


def test_no_confident_offset_no_correction() -> None:
    # часы совпадают — поправлять нечего
    assert camera_offsets(shoot(0.0)) == []
    # свидетелей меньше трёх
    assert camera_offsets(shoot(3600.0, moments=2)) == []
    # одна камера
    assert camera_offsets([f for f in shoot(3600.0) if f.camera == "a"]) == []
    # свидетели не согласны: каждый момент второй камеры — со своим сдвигом
    scattered = [
        ClockFrame(f.camera, f.time - (k * 977.0 if f.camera == "b" else 0), f.vector)
        for k, f in enumerate(shoot(0.0))
    ]
    assert camera_offsets(scattered, ClockParams(min_share=0.6)) == []


def test_series_of_two_cameras_follow_the_corrected_clock(tmp_path: Path) -> None:
    """Две камеры снимают одни и те же три момента, часы второй отстают на час: без поправки
    все её серии шли бы раньше; с поправкой серии камер идут вперемежку, по моментам, а
    сдвиг — в результате серий."""
    from tests.conftest import write_jpeg
    from tests.test_calibrate import AngleEmbedding
    from tests.test_series_stage import NoSubjects

    t0 = datetime(2026, 10, 24, 12, 0, 0)
    for k, corner in enumerate((0, 128, 255)):  # 0°, 45°, 90°: моменты похожи на 0,71
        img = np.full((300, 400, 3), 180, np.uint8)
        img[:40, :40] = corner  # момент — угол кадра: у обеих камер одинаковый
        at = t0 + timedelta(minutes=10 * k)
        for j in range(2):
            write_jpeg(tmp_path / "shoot" / f"a{k}{j}.jpg", img, taken=at + timedelta(seconds=j),
                       camera=("Canon", "R6"))  # fmt: skip
        # вторая камера — через 5 с после момента, но её часы отстают на час
        write_jpeg(tmp_path / "shoot" / f"b{k}.jpg", img, taken=at - timedelta(hours=1, seconds=-5),
                   camera=("Sony", "A7"))  # fmt: skip
    pipeline = Pipeline((AngleEmbedding(), NoSubjects(), SeriesStage()))
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        assert Runner(catalog, pipeline, workers=0).run(shoot).failed == 0
        names = {rec.id: loc.rel_path for loc, rec in catalog.shoot_photos(shoot.id)}
        a = catalog.artifact(shoot_scope(shoot.id), "series", pipeline.fingerprint(SERIES))
        assert a is not None and a.payload is not None
        ss = decode(SeriesSet, a.payload)
    got = [[names[p] for p in s.photos] for s in ss.items]
    # серии одного момента — рядом (порядок внутри момента — ничья: поправленное время
    # кадра второй камеры совпало с опорным кадром того же момента)
    for k in range(3):
        pair = {tuple(got[2 * k]), tuple(got[2 * k + 1])}
        assert pair == {(f"a{k}0.jpg", f"a{k}1.jpg"), (f"b{k}.jpg",)}, got
    (clock,) = ss.clock
    assert clock.camera == "Sony|A7|" and clock.pairs == 3
    assert abs(clock.offset_s - 3595.0) < 2  # к опорному кадру момента — 5 с раньше


def test_events_follow_the_corrected_clock(tmp_path: Path) -> None:
    """События делятся по паузам больше полутора часов: у второй камеры с отставшими на три
    часа часами её кадры без поправки ушли бы в своё «событие»."""
    from photoranker.server.regroup import events
    from tests.conftest import write_jpeg

    t0 = datetime(2026, 10, 24, 15, 0, 0)
    img = np.full((60, 80, 3), 128, np.uint8)
    for k in range(3):
        at = t0 + timedelta(minutes=5 * k)
        write_jpeg(tmp_path / "s" / f"a{k}.jpg", img + k, taken=at, camera=("Canon", "R6"))
        write_jpeg(tmp_path / "s" / f"b{k}.jpg", img + 10 + k, taken=at - timedelta(hours=3),
                   camera=("Sony", "A7"))  # fmt: skip
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "s", "s")
        rows = catalog.shoot_photos(shoot.id)
        _, split = events(catalog, shoot.id, rows)
        _, joined = events(catalog, shoot.id, rows, {"Sony|A7|": 3 * 3600.0})
    assert len(set(split.values())) == 2
    assert len(set(joined.values())) == 1
