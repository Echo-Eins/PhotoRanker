"""Протокол и процесс моделей. Процесс запускается текущим интерпретатором с поддельной
моделью: проверяется всё, кроме самой нейросети (её — test_models_real.py)."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest

from photoranker.pipeline.models import (
    ModelError,
    ModelRuntime,
    ModelSpec,
    ModelsUnavailableError,
    ModelWorker,
    WorkerDiedError,
)
from photoranker_models.protocol import ProtocolError, read_message, write_message
from tests.conftest import real_rgb

SHAPES = [(0,), (0, 2), (0, 0, 3), (3, 0), (5,), (4, 3), (2, 3, 4)]


def test_protocol_roundtrip_including_empty_arrays() -> None:
    """Регрессия 2026-10-06: memoryview.cast не принимает многомерные пустые массивы, и
    запись обрывалась посередине — канал рассинхронизировался, а приложение висло."""
    stream = io.BytesIO()
    arrays = [np.arange(int(np.prod(s)), dtype=np.float32).reshape(s) for s in SHAPES]
    arrays.append(np.array([[1, 2], [3, 4]], dtype=np.int32)[:, ::-1])  # не непрерывный
    write_message(stream, {"op": "x", "n": 1}, arrays)
    write_message(stream, {"op": "second"})  # следующее сообщение не должно съехать
    stream.seek(0)
    header, back = read_message(stream)
    assert header == {"op": "x", "n": 1}
    for a, b in zip(arrays, back, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    assert read_message(stream)[0] == {"op": "second"}
    with pytest.raises(EOFError):
        read_message(stream)


def test_protocol_rejects_garbage() -> None:
    with pytest.raises(ProtocolError):
        read_message(io.BytesIO(b"HTTP/1.1 200 OK\r\n"))


def test_failed_write_leaves_stream_untouched() -> None:
    stream = io.BytesIO()
    with pytest.raises(TypeError):
        write_message(stream, {"bad": object()})  # JSON не соберётся
    assert stream.getvalue() == b""


@pytest.fixture
def worker() -> ModelWorker:
    w = ModelWorker(ModelRuntime(python=Path(sys.executable), models_dir=Path("/nonexistent")))
    yield w
    w.close()


def test_worker_hello_load_predict(worker: ModelWorker) -> None:
    info = worker.hello()
    assert info["ok"] and info["python"] == sys.version.split()[0]
    model = worker.load(ModelSpec("fake", "fake.pt", "segment"))
    assert model.model_id == "fake@0" and model.names[0] == "person"
    images = [real_rgb("coffee"), real_rgb("astronaut")]
    raws = model.predict(images, imgsz=640, conf=0.25, iou=0.7, max_det=10)
    assert len(raws) == 2
    h, w = images[0].shape[:2]
    np.testing.assert_allclose(raws[0].boxes, [[w / 4, h / 4, 3 * w / 4, 3 * h / 4]])
    mask = raws[0].masks[0]
    assert mask is not None and mask.shape == (64, 64) and 0.45 < mask.mean() < 0.55  # ромб
    assert raws[0].keypoints.shape == (1, 17, 3)


def test_worker_errors_do_not_break_the_channel(worker: ModelWorker) -> None:
    model = worker.load(ModelSpec("fake", "fake.pt", "segment", options=(("fail_marker", 7),)))
    bad = real_rgb("coffee").copy()
    bad[0, 0, 0] = 7
    with pytest.raises(ModelError) as e:
        model.predict([bad], imgsz=640, conf=0.25, iou=0.7, max_det=10)
    assert not e.value.oom
    good = model.predict([real_rgb("coffee")], imgsz=640, conf=0.25, iou=0.7, max_det=10)
    assert len(good) == 1  # канал в порядке после ошибки


def test_worker_reports_oom(worker: ModelWorker) -> None:
    model = worker.load(ModelSpec("fake", "fake.pt", "segment", options=(("oom_above", 1),)))
    with pytest.raises(ModelError) as e:
        model.predict([real_rgb("coffee")] * 2, imgsz=640, conf=0.25, iou=0.7, max_det=10)
    assert e.value.oom


def test_worker_death_is_detected_and_restartable(worker: ModelWorker) -> None:
    model = worker.load(ModelSpec("fake", "fake.pt", "segment", options=(("die_on_call", 1),)))
    with pytest.raises(WorkerDiedError):
        model.predict([real_rgb("coffee")], imgsz=640, conf=0.25, iou=0.7, max_det=10)
    assert worker.hello()["ok"]  # новый процесс поднимается сам


def test_missing_python_or_weights(tmp_path: Path) -> None:
    with pytest.raises(ModelsUnavailableError):
        ModelWorker(ModelRuntime(python=tmp_path / "nope" / "python")).hello()
    w = ModelWorker(ModelRuntime(python=Path(sys.executable), models_dir=tmp_path))
    with pytest.raises(ModelsUnavailableError, match="нет модели"):
        w.load(ModelSpec("yolo", "yolo26m-seg", "segment"))
    w.close()


def test_out_of_memory_is_recognised() -> None:
    """Признаки нехватки видеопамяти у ONNX Runtime, torch и cuDNN; прочие ошибки — нет."""
    from photoranker_models.runtime import is_oom

    oom = [
        RuntimeError("BFCArena::AllocateRawInternal Failed to allocate memory for buffer"),
        RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"),
        RuntimeError(
            "CUDNN failure 4000: CUDNN_STATUS_INTERNAL_ERROR ; GPU=0 ; "
            "expr=cudnnCreate(&cudnn_handle_); "
        ),
        MemoryError(),
    ]
    other = [
        RuntimeError("CUDNN failure 3: CUDNN_STATUS_BAD_PARAM ; expr=cudnnConvolutionForward"),
        ValueError("cannot identify image file"),
    ]
    assert all(is_oom(e) for e in oom) and not any(is_oom(e) for e in other)


def test_auto_device_falls_back_to_cpu_when_the_gpu_provider_does_not_come_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Пакет DirectML объявляет DmlExecutionProvider и там, где у видеокарты нет DirectX 12
    (виртуальная машина, базовый адаптер): сессия уходит на процессор. auto — тогда процессор
    (с fp32-моделями), а не ошибка каждого кадра; явно заданный dml — строгая ошибка с
    причиной про DirectX, а не про CUDA."""
    from photoranker_models import runtime

    class Session:
        def __init__(self, model: object, sess_options: object, providers: list) -> None:
            first = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
            self.first = first if working.get(first, True) else "CPUExecutionProvider"

        def get_providers(self) -> list[str]:
            return [self.first, "CPUExecutionProvider"]

    class FakeOrt:
        class SessionOptions:
            log_severity_level = 0
            graph_optimization_level = 0
            intra_op_num_threads = 0

        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        InferenceSession = Session

        @staticmethod
        def get_available_providers() -> list[str]:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

    working = {"DmlExecutionProvider": False}
    monkeypatch.setattr(runtime, "_ort", lambda: FakeOrt)
    monkeypatch.setattr(runtime, "_WORKS", {})
    assert runtime.resolve_device("auto") == runtime.Device("cpu")
    with pytest.raises(runtime.DeviceUnavailableError, match="DirectX 12"):
        runtime.session(Path("m.onnx"), runtime.resolve_device("dml"))
    working["DmlExecutionProvider"] = True
    monkeypatch.setattr(runtime, "_WORKS", {})
    assert runtime.resolve_device("auto") == runtime.Device("dml")
