"""Модели: отдельный процесс со своей средой и пакетное исполнение модельных стадий.

Процесс моделей (photoranker_models.worker) запускается в интерпретаторе среды моделей —
например, Python 3.12 с torch и ultralytics, — пока приложение работает на 3.14 без torch.
Модели загружаются один раз на запуск, кадры идут пачками. Изображения декодирует
приложение (с ориентацией и цветом, как во всём конвейере), процесс моделей только считает.

Исполнитель (ModelExecutor) для пачки кадров:
- декодирует рабочие копии в потоках и заранее готовит следующую пачку;
- исполняет модельные стадии по порядку зависимостей;
- изолирует ошибки: если пачка упала, кадры пересчитываются по одному — ошибка
  остаётся только у виновного кадра;
- при нехватке видеопамяти делит пачку пополам вплоть до одного кадра;
- если процесс моделей умер, перезапускает его один раз и повторяет пачку.
"""

import json
import os
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, ClassVar

import numpy as np
import numpy.typing as npt

import photoranker
import photoranker_models
from photoranker.pipeline.context import LocalPhotoContext
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.stage import PhotoContext, PhotoStage, Resource
from photoranker.pipeline.tasks import (
    PhotoTask,
    StageResult,
    TaskResult,
    artifact_loader,
    describe_error,
)
from photoranker.storage.catalog import Catalog
from photoranker.storage.codec import encode
from photoranker_models.protocol import read_message, write_message

# Пакет процесса моделей загружается из его каталога, не открывая соседние пакеты
# приложения: в sys.path интерпретатора моделей не должно попасть ничего от 3.14.
_BOOTSTRAP = (
    "import importlib.util, sys\n"
    "root = sys.argv[1]\n"
    "spec = importlib.util.spec_from_file_location(\n"
    "    'photoranker_models', root + '/__init__.py', submodule_search_locations=[root])\n"
    "module = importlib.util.module_from_spec(spec); sys.modules['photoranker_models'] = module\n"
    "spec.loader.exec_module(module)\n"
    "from photoranker_models.worker import main\n"
    "main()\n"
)


def default_models_dir() -> Path:
    if env := os.environ.get("PHOTORANKER_MODELS_DIR"):
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "photoranker" / "models"


def default_model_python() -> Path | None:
    """Интерпретатор среды моделей: $PHOTORANKER_MODEL_PYTHON или .venv-models у исходников."""
    if env := os.environ.get("PHOTORANKER_MODEL_PYTHON"):
        return Path(env)
    candidate = Path(photoranker.__file__).resolve().parents[2] / ".venv-models" / "bin" / "python"
    return candidate if candidate.exists() else None


class ModelsUnavailableError(RuntimeError):
    pass


class ModelError(RuntimeError):
    def __init__(self, message: str, *, oom: bool = False) -> None:
        super().__init__(message)
        self.oom = oom


class WorkerDiedError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ModelRuntime:
    """Где взять процесс моделей и веса."""

    python: Path
    models_dir: Path = field(default_factory=default_models_dir)
    device: str = "auto"  # auto, cpu, cuda, cuda:N
    decode_threads: int = 4


@dataclass(frozen=True, slots=True)
class ModelSpec:
    backend: str  # "ultralytics", "hf-embed" или "fake" (для тестов исполнителя)
    weights: str  # файл весов (папка — для hf-embed) в каталоге моделей
    task: str  # "segment", "pose", "detect", "embed"
    half: bool = True
    options: tuple[tuple[str, Any], ...] = ()  # для fake: fail_marker, oom_above

    @property
    def key(self) -> str:
        return json.dumps(
            [self.backend, self.weights, self.task, self.half, list(self.options)], sort_keys=True
        )


@dataclass(frozen=True, slots=True)
class RawPrediction:
    """Выход модели для одного изображения, в пикселях этого изображения (рабочей копии)."""

    boxes: npt.NDArray[np.float32]  # (N, 4) x0, y0, x1, y1
    scores: npt.NDArray[np.float32]  # (N,)
    classes: npt.NDArray[np.int32]  # (N,)
    polygons: tuple[
        npt.NDArray[np.float32], ...
    ]  # контур маски каждого объекта (k, 2); пусто — нет маски
    keypoints: npt.NDArray[np.float32]  # (N, K, 3) x, y, уверенность; (0, 0, 3) — нет


class ModelWorker:
    """Клиент процесса моделей. Потокобезопасен: запросы идут по одному."""

    def __init__(self, runtime: ModelRuntime) -> None:
        self.runtime = runtime
        self._proc: subprocess.Popen[bytes] | None = None
        self._log: IO[bytes] | None = None
        self._lock = threading.Lock()
        self.restarts = 0

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self.runtime.python.exists():
            raise ModelsUnavailableError(f"нет интерпретатора среды моделей: {self.runtime.python}")
        # Журнал процесса моделей живёт, пока жив процесс: хвост — в сообщения об ошибках.
        self._log = tempfile.TemporaryFile()  # noqa: SIM115
        package_dir = Path(photoranker_models.__file__).resolve().parent
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        env.update(YOLO_OFFLINE="1", YOLO_AUTOINSTALL="false", YOLO_VERBOSE="false")
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")  # transformers — без сети
        self._proc = subprocess.Popen(
            [str(self.runtime.python), "-I", "-c", _BOOTSTRAP, str(package_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            env=env,
        )

    def _stderr_tail(self, limit: int = 2000) -> str:
        if self._log is None:
            return ""
        self._log.seek(0)
        return self._log.read().decode("utf-8", errors="replace")[-limit:]

    def request(
        self, header: dict[str, Any], arrays: Sequence[np.ndarray] = ()
    ) -> tuple[dict[str, Any], list[np.ndarray]]:
        with self._lock:
            self.start()
            proc = self._proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None
            try:
                write_message(proc.stdin, header, list(arrays))
                reply, out = read_message(proc.stdout)
            except (BrokenPipeError, EOFError, OSError) as e:
                proc.kill()
                proc.wait()
                self._proc = None
                raise WorkerDiedError(
                    f"процесс моделей завершился: {e}\n{self._stderr_tail()}"
                ) from e
        if not reply.get("ok"):
            raise ModelError(str(reply.get("error")), oom=bool(reply.get("oom")))
        return reply, out

    def hello(self) -> dict[str, Any]:
        return self.request({"op": "hello"})[0]

    def load(self, spec: ModelSpec) -> LoadedModel:
        weights = self.runtime.models_dir / spec.weights
        present = weights.is_file() or (weights / "config.json").is_file()  # файл или папка
        if spec.backend != "fake" and not present:
            raise ModelsUnavailableError(
                f"нет весов {weights}; скачайте: "
                f"python3.12 tools/models_env.py --weights {spec.weights}"
            )
        header = {
            "op": "load",
            "key": spec.key,
            "backend": spec.backend,
            "weights": str(weights),
            "task": spec.task,
            "half": spec.half,
            "device": self.runtime.device,
            **dict(spec.options),
        }
        reply, _ = self.request(header)
        names = {int(k): str(v) for k, v in reply["names"].items()}
        return LoadedModel(self, spec, str(reply["model_id"]), str(reply["device"]), names)

    def close(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
            if proc is None:
                return
            try:
                if proc.poll() is None and proc.stdin is not None and proc.stdout is not None:
                    write_message(proc.stdin, {"op": "shutdown"})
                    read_message(proc.stdout)
                proc.wait(timeout=10)
            except OSError, EOFError, subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if self._log is not None:
                self._log.close()
                self._log = None

    def __enter__(self) -> ModelWorker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@dataclass(slots=True)
class LoadedModel:
    worker: ModelWorker
    spec: ModelSpec
    model_id: str  # имя и хэш весов — для воспроизводимости
    device: str
    names: dict[int, str]

    def predict(
        self,
        images: Sequence[npt.NDArray[np.uint8]],
        *,
        imgsz: int,
        conf: float,
        iou: float,
        max_det: int,
    ) -> list[RawPrediction]:
        header = {
            "op": "predict",
            "key": self.spec.key,
            "imgsz": imgsz,
            "conf": conf,
            "iou": iou,
            "max_det": max_det,
        }
        reply, arrays = self.worker.request(header, list(images))
        per = int(reply["per_image"])
        out = []
        for i in range(int(reply["count"])):
            boxes, scores, classes, flat, offsets, keypoints = arrays[i * per : (i + 1) * per]
            polygons = tuple(flat[offsets[k] : offsets[k + 1]] for k in range(len(boxes)))
            out.append(RawPrediction(boxes, scores, classes, polygons, keypoints))
        return out

    def embed(
        self, images: Sequence[npt.NDArray[np.uint8]], *, pool: str = "cls"
    ) -> npt.NDArray[np.float32]:
        """Нормированные векторы (N, D); изображения — уже нужного модели размера."""
        _, arrays = self.worker.request(
            {"op": "embed", "key": self.spec.key, "pool": pool}, list(images)
        )
        vectors: npt.NDArray[np.float32] = np.asarray(arrays[0], np.float32)
        if len(vectors) != len(images):
            raise ModelError(f"векторов {len(vectors)} на {len(images)} изображений")
        return vectors


class ModelStage[T](PhotoStage[T], ABC):
    """Стадия с моделью: исполняется только пачками через исполнитель моделей.

    Подкласс задаёт модель (model_spec), размер рабочей копии (input_side), размер пачки
    (поле batch) и predict — перевод выхода модели в доменный тип."""

    resource: ClassVar[Resource] = Resource.GPU

    @abstractmethod
    def model_spec(self) -> ModelSpec: ...

    @abstractmethod
    def input_side(self) -> int: ...

    @abstractmethod
    def predict(self, model: LoadedModel, ctxs: Sequence[PhotoContext]) -> list[T]: ...

    def batch_size(self) -> int:
        return max(1, int(getattr(self, "batch", 8)))

    def run(self, ctx: PhotoContext) -> T:
        raise TypeError(f"{self.implementation}: модельные стадии исполняются пачками")


@dataclass(slots=True)
class _Item:
    task: PhotoTask
    ctx: LocalPhotoContext
    results: dict[str, StageResult] = field(default_factory=dict)
    error: str | None = None  # ошибка декодирования — общая для всех ролей кадра


class ModelExecutor:
    def __init__(self, runtime: ModelRuntime, pipeline: Pipeline, catalog_path: Path) -> None:
        self.runtime = runtime
        self.pipeline = pipeline
        self.catalog_path = catalog_path
        self.worker = ModelWorker(runtime)
        self._loaded: dict[str, LoadedModel] = {}
        self.stop = threading.Event()

    def close(self) -> None:
        self.worker.close()

    @property
    def device(self) -> str | None:
        """Устройство загруженных моделей (cuda:0, cpu); None — модели не загружались."""
        return next((m.device for m in self._loaded.values()), None)

    def _model(self, stage: ModelStage[Any]) -> LoadedModel:
        spec = stage.model_spec()
        if spec.key not in self._loaded:
            self._loaded[spec.key] = self.worker.load(spec)
        return self._loaded[spec.key]

    def _stages(self, tasks: Sequence[PhotoTask]) -> list[ModelStage[Any]]:
        names = {r for t in tasks for r in t.roles}
        stages = [s for s in self.pipeline.order if s.provides.name in names]
        for s in stages:
            if not isinstance(s, ModelStage):
                raise TypeError(f"{s.implementation} — не модельная стадия")
        return stages  # type: ignore[return-value]

    def execute(self, tasks: Sequence[PhotoTask]) -> Iterator[TaskResult]:
        """Посчитать модельные роли задач; результаты — по кадру, по мере готовности."""
        if not tasks:
            return
        stages = self._stages(tasks)
        chunk = max(s.batch_size() for s in stages)
        sides = sorted({s.input_side() for s in stages})
        catalog = Catalog(self.catalog_path, readonly=True)
        try:
            with ThreadPoolExecutor(max(1, self.runtime.decode_threads)) as pool:
                chunks = [tasks[i : i + chunk] for i in range(0, len(tasks), chunk)]
                pending = self._prepare(pool, catalog, chunks[0], sides)
                for k in range(len(chunks)):
                    if self.stop.is_set():
                        return
                    items = [f.result() for f in pending]
                    if k + 1 < len(chunks):
                        pending = self._prepare(pool, catalog, chunks[k + 1], sides)
                    for stage in stages:
                        self._run_stage(stage, items)
                    for item in items:
                        item.ctx.release()
                        yield TaskResult(
                            item.task.record.id,
                            tuple(item.results[r] for r in item.task.roles),
                        )
        finally:
            catalog.close()

    def _prepare(
        self,
        pool: ThreadPoolExecutor,
        catalog: Catalog,
        tasks: Sequence[PhotoTask],
        sides: list[int],
    ) -> list[Future[_Item]]:
        def decode_one(task: PhotoTask) -> _Item:
            ctx = LocalPhotoContext(
                task.record, Path(task.path), artifact_loader(catalog, self.pipeline, task.record)
            )
            item = _Item(task, ctx)
            try:
                for side in sides:
                    ctx.working(side)
            except Exception as exc:  # битый или исчезнувший файл — ошибка только этого кадра
                item.error = describe_error(exc)
            return item

        return [pool.submit(decode_one, t) for t in tasks]

    def _run_stage(self, stage: ModelStage[Any], items: list[_Item]) -> None:
        role = stage.provides.name
        todo = []
        for item in items:
            if role not in item.task.roles:
                continue
            blocked = [d.name for d in stage.requires if self._failed(item, d.name)]
            if item.error is not None:
                item.results[role] = StageResult(role, "error", None, item.error, 0.0)
            elif blocked:
                message = f"нет зависимостей: {', '.join(blocked)}"
                item.results[role] = StageResult(role, "skipped", None, message, 0.0)
            else:
                todo.append(item)
        if todo:
            self._predict(stage, todo, stage.batch_size())

    @staticmethod
    def _failed(item: _Item, role: str) -> bool:
        result = item.results.get(role)
        return result is not None and result.status != "ok"

    def _predict(self, stage: ModelStage[Any], items: list[_Item], batch: int) -> None:
        role = stage.provides.name
        for start in range(0, len(items), batch):
            group = items[start : start + batch]
            try:
                values, seconds = self._call(stage, group)
            except ModelError as e:
                if e.oom and len(group) > 1:
                    self._predict(stage, group, max(1, len(group) // 2))
                    continue
                if len(group) > 1:
                    self._predict(stage, group, 1)  # найти виновный кадр
                    continue
                group[0].results[role] = StageResult(role, "error", None, f"модель: {e}", 0.0)
                continue
            except Exception as exc:
                if len(group) > 1:
                    self._predict(stage, group, 1)
                    continue
                group[0].results[role] = StageResult(role, "error", None, describe_error(exc), 0.0)
                continue
            elapsed = seconds / len(group)
            for item, value in zip(group, values, strict=True):
                if not isinstance(value, stage.provides.output):
                    message = f"{stage.implementation} вернула {type(value).__name__}"
                    item.results[role] = StageResult(role, "error", None, message, elapsed)
                    continue
                item.ctx.provide(stage.provides, value)
                item.results[role] = StageResult(role, "ok", encode(value), None, elapsed)

    def _call(self, stage: ModelStage[Any], group: list[_Item]) -> tuple[list[Any], float]:
        """predict с одним перезапуском процесса моделей, если он умер. Время — только
        предсказания: загрузка модели в него не входит."""
        for attempt in (1, 2):
            try:
                model = self._model(stage)
                started = time.perf_counter()
                values = stage.predict(model, [item.ctx for item in group])
                elapsed = time.perf_counter() - started
            except WorkerDiedError:
                self._loaded.clear()
                self.worker.restarts += 1
                if attempt == 2:
                    raise
                continue
            if len(values) != len(group):
                raise ModelError(
                    f"{stage.implementation}: {len(values)} результатов на {len(group)} кадров"
                )
            return values, elapsed
        raise AssertionError("недостижимо")
