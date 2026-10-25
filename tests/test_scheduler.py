"""Аппаратный планировщик (pipeline.scheduler): место стадий с двумя исполнениями и число
процессов по ценам стадий; цены — в каталоге (stage_costs); исполнитель — по плану."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from photoranker.analysis.sharpness import SharpnessParams
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import SHARPNESS_MAP
from photoranker.pipeline.runner import Runner
from photoranker.pipeline.scheduler import (
    Costs,
    GiB,
    Hardware,
    StageCost,
    make_plan,
    worker_budget,
)
from photoranker.pipeline.stage import Resource
from photoranker.stages.detection import YoloDetectionStage
from photoranker.stages.faces import FaceDetectionStage
from photoranker.stages.sharpness import SharpnessMapStage
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode
from photoranker_models.protocol import Arena, read_message, write_message
from tests.conftest import real_rgb, write_jpeg

CPU, GPU = Resource.CPU, Resource.GPU
STAGES = [SharpnessMapStage(), FaceDetectionStage(), YoloDetectionStage()]


def hw(gpu: str | None = "dml:0", **kw: object) -> Hardware:
    base = Hardware(cpus=24, memory_total=64 * GiB, memory_available=40 * GiB, gpu=gpu)
    return replace(base, **kw)  # type: ignore[arg-type]


def plan(hardware: Hardware, costs: Costs | None = None, **kw: object):  # type: ignore[no-untyped-def]
    return make_plan(
        STAGES,
        hardware,
        costs or Costs(gpu=hardware.gpu),
        megapixels=12.0,
        max_megapixels=12.0,
        **kw,  # type: ignore[arg-type]
    )


def test_without_gpu_everything_movable_goes_to_cpu() -> None:
    p = plan(hw(gpu=None))
    assert p.placement["sharpness_map"] is CPU and p.placement["face_detections"] is CPU
    assert p.placement["detections"] is GPU  # модельная — очередь моделей (на процессоре)


def test_free_gpu_takes_the_kernel_when_cpu_is_the_bottleneck() -> None:
    """Карта резкости на процессоре — 0,62 с, на видеокарте — 0,045: при 4 процессах узкое
    место — процессор, и ядро уходит на видеокарту."""
    p = plan(hw(cpus=6), workers=4)
    assert p.placement["sharpness_map"] is GPU
    assert "видеокарте: sharpness_map" in p.reason


def test_busy_gpu_keeps_movable_stages_on_cpu() -> None:
    p = plan(hw(cpus=6, gpu_busy=96.0), workers=4)
    assert p.placement["sharpness_map"] is CPU and p.placement["face_detections"] is CPU
    assert "занята другой программой" in p.reason
    low_vram = plan(hw(cpus=6, vram_free=1 * GiB), workers=4)
    assert low_vram.placement["sharpness_map"] is CPU


def test_measured_costs_override_priors() -> None:
    """По прошлым анализам видеокарта на ядре медленна (2 с) — ядро остаётся на процессоре."""
    slow = StageCost("sharpness.tiled", SharpnessMapStage.version, "dml:0", 50, 2.0, 12.0)
    stale = StageCost("sharpness.tiled", SharpnessMapStage.version - 1, "dml:0", 50, 0.001, 12.0)
    costs = Costs({("sharpness.tiled", "dml:0"): slow}, gpu="dml:0")
    assert plan(hw(cpus=6), costs, workers=4).placement["sharpness_map"] is CPU
    old = Costs({("sharpness.tiled", "dml:0"): stale}, gpu="dml:0")  # другая версия — не в счёт
    assert plan(hw(cpus=6), old, workers=4).placement["sharpness_map"] is GPU


def test_explicit_placement_and_workers_win() -> None:
    p = plan(hw(), placement={"sharpness_map": CPU, "face_detections": GPU}, workers=3)
    assert p.placement["sharpness_map"] is CPU and p.placement["face_detections"] is GPU
    assert p.workers == 3


def test_worker_budget_by_cpu_and_memory() -> None:
    assert worker_budget(hw(cpus=24), 12.0) == 20  # 1/6 потоков — системе
    assert worker_budget(hw(cpus=4), 12.0) == 2  # не меньше двух — системе
    tight = hw(cpus=24, memory_available=8 * GiB)
    assert worker_budget(tight, 50.0) == 2  # кадр 50 Мп — ~1,9 ГиБ на процесс, 60 % от 8 ГиБ


def test_gpu_bound_plan_does_not_start_idle_workers() -> None:
    """Очередь моделей — узкое место: процессов ровно столько, чтобы процессор успевал."""
    p = plan(hw(), workers=None)
    assert p.model_load > 0 and p.workers <= 20
    assert p.workers >= 2


def test_arena_roundtrip_through_shared_memory() -> None:
    import io

    arena = Arena()
    try:
        big = np.arange(3 << 20, dtype=np.uint8).reshape(1024, 1024, 3)
        small = np.arange(10, dtype=np.int32)
        buf = io.BytesIO()
        write_message(buf, {"op": "x"}, [big, small], arena=arena)
        assert buf.tell() < 4096  # большой массив — не в канале
        buf.seek(0)
        header, arrays = read_message(buf)
        assert header["op"] == "x"
        np.testing.assert_array_equal(arrays[0], big)
        np.testing.assert_array_equal(arrays[1], small)
        del arrays
    finally:
        arena.close()


def test_stage_costs_accumulate_with_decay(tmp_path: Path) -> None:
    with Catalog(tmp_path / "lib.db") as c:
        c.record_stage_costs("h", {("sharpness.tiled", 3, "cpu"): (10, 6.0, 120.0)})
        c.record_stage_costs("h", {("sharpness.tiled", 3, "cpu"): (10, 4.0, 120.0)})
        (row,) = c.stage_costs("h")
        assert row.frames == 15  # 10·0,5 + 10
        assert row.seconds == pytest.approx((0.5 * 10 * 0.6 + 4.0) / 15)
        assert c.stage_costs("другая машина") == []


def test_runner_streams_kernel_on_model_process_and_records_where(tmp_path: Path) -> None:
    """Карта резкости в процессе моделей (ядро на ONNX Runtime, здесь — на процессоре): та же
    карта, что в пуле; у результата — где посчитан; цены стадий — в каталоге."""
    shoot_dir = tmp_path / "shoot"
    for i, name in enumerate(("astronaut", "coffee", "rocket")):
        write_jpeg(shoot_dir / f"{i}.jpg", real_rgb(name))
    params = SharpnessParams(tile=32)
    runtime = ModelRuntime(
        python=Path(sys.executable), models_dir=tmp_path / "models", device="cpu"
    )
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, shoot_dir, "s")
        pipeline = Pipeline((SharpnessMapStage(settings=params),))
        on_gpu = Runner(
            catalog, pipeline, workers=0, models=runtime, placement={"sharpness_map": GPU}
        ).run(shoot)
        assert (on_gpu.computed, on_gpu.failed) == (3, 0)
        assert on_gpu.plan is not None and on_gpu.plan["placement"]["sharpness_map"] == "gpu"
        fp = pipeline.fingerprint(SHARPNESS_MAP)
        kernel = {}
        for _, rec in catalog.shoot_photos(shoot.id):
            a = catalog.artifact(photo_scope(rec.id), "sharpness_map", fp)
            assert a is not None and a.payload is not None and a.device == "cpu"
            kernel[rec.id] = decode(SHARPNESS_MAP.output, a.payload)
        cpu = Runner(catalog, pipeline, workers=0).run(shoot, force=True)
        assert cpu.computed == 3
        for _, rec in catalog.shoot_photos(shoot.id):
            a = catalog.artifact(photo_scope(rec.id), "sharpness_map", fp)
            assert a is not None and a.payload is not None
            m = decode(SHARPNESS_MAP.output, a.payload)
            k = kernel[rec.id]
            ok = ~np.isnan(m.edge_sigma)
            assert np.array_equal(ok, ~np.isnan(k.edge_sigma))
            off = np.abs(k.edge_sigma[ok].astype(float) - m.edge_sigma[ok].astype(float))
            assert (off > 2e-3 * m.edge_sigma[ok].astype(float)).mean() <= 0.02
        costs = catalog.fetch("SELECT implementation, device, frames FROM stage_costs")
        assert {(r["implementation"], r["device"]) for r in costs} == {("sharpness.tiled", "cpu")}
