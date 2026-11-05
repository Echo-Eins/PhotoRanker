"""Модели: отдельный процесс и пакетное исполнение модельных стадий.

Процесс моделей (photoranker_models.worker) исполняет файлы ONNX через ONNX Runtime в той
же среде, что и приложение, — отдельный он ради изоляции: падение драйвера видеокарты или
нехватка памяти не роняет приложение. Модели загружаются один раз на запуск, кадры идут
пачками. Изображения декодирует приложение (с ориентацией и цветом, как во всём конвейере),
процесс моделей только считает.

Исполнитель (ModelExecutor) для пачки кадров:
- декодирует рабочие копии в потоках и заранее готовит следующую пачку;
- исполняет модельные стадии по порядку зависимостей;
- изолирует ошибки: если пачка упала, кадры пересчитываются по одному — ошибка
  остаётся только у виновного кадра;
- при нехватке видеопамяти делит пачку пополам вплоть до одного кадра; не хватает и
  одному — просит других отпустить видеокарту, перезапускает свой процесс и повторяет, а
  не вышло — откладывает роль (не пишет ошибкой: посчитается при следующем анализе);
- если процесс моделей умер, перезапускает его один раз и повторяет пачку.
"""

import itertools
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, ClassVar

import numpy as np
import numpy.typing as npt

import photoranker_models
from photoranker import paths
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
from photoranker_models.protocol import Arena, read_message, write_message

log = logging.getLogger(__name__)

# Процесс моделей запускается изолированным интерпретатором (-I: без PYTHONPATH, текущей
# папки и пользовательских пакетов); пакет берётся из того же каталога, что у приложения.
_BOOTSTRAP = (
    "import sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from photoranker_models.worker import main\n"
    "main()\n"
)


def default_models_dir() -> Path:
    if env := os.environ.get("PHOTORANKER_MODELS_DIR"):
        return Path(env)
    return paths.cache_dir("models")


class ModelsUnavailableError(RuntimeError):
    pass


class ModelError(RuntimeError):
    def __init__(self, message: str, *, oom: bool = False) -> None:
        super().__init__(message)
        self.oom = oom


class WorkerDiedError(RuntimeError):
    pass


def _models_python() -> Path:
    env = os.environ.get("PHOTORANKER_MODELS_PYTHON")
    return Path(env) if env else Path(sys.executable)


@dataclass(frozen=True, slots=True)
class ModelRuntime:
    """Где взять модели и на чём их считать."""

    models_dir: Path = field(default_factory=default_models_dir)
    device: str = "auto"  # auto, cpu, cuda, cuda:N, dml, dml:N
    decode_threads: int = 4
    cpu_threads: int = 0  # потоков ONNX Runtime на процессоре; 0 — по числу ядер
    # интерпретатор процесса моделей: $PHOTORANKER_MODELS_PYTHON (приложение на ПК — среда с
    # onnxruntime-gpu компонента CUDA) или этот же
    python: Path = field(default_factory=_models_python)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    # "yolo", "embed", "siglip", "restore", "osediff", "yunet", "sharpness" (ядро, без файла)
    # или "fake" (тесты исполнителя)
    backend: str
    # модель в каталоге моделей без точности: yolo26m-seg → yolo26m-seg-fp16.onnx; у yunet —
    # имя файла целиком, у ядра sharpness — пусто
    weights: str
    task: str  # "segment", "pose", "embed"
    half: bool = True  # fp16 на видеокарте, если такой файл есть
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
    # Маска каждого объекта — булева сетка, натянутая на его рамку (как BoxMask); None — нет.
    masks: tuple[npt.NDArray[np.bool_] | None, ...]
    keypoints: npt.NDArray[np.float32]  # (N, K, 3) x, y, уверенность; (0, 0, 3) — нет


class ModelWorker:
    """Клиент процесса моделей. Потокобезопасен: запросы идут по одному."""

    def __init__(self, runtime: ModelRuntime) -> None:
        self.runtime = runtime
        self._proc: subprocess.Popen[bytes] | None = None
        self._log: IO[bytes] | None = None
        self._lock = threading.Lock()
        self._arena = Arena()  # кадры для ядер — через общую память, а не канал
        self.restarts = 0

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self.runtime.python.exists():
            raise ModelsUnavailableError(f"нет интерпретатора: {self.runtime.python}")
        # Журнал процесса моделей живёт, пока жив процесс: хвост — в сообщения об ошибках.
        self._log = tempfile.TemporaryFile()  # noqa: SIM115
        source_root = Path(photoranker_models.__file__).resolve().parents[1]
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        self._proc = subprocess.Popen(
            [str(self.runtime.python), "-I", "-c", _BOOTSTRAP, str(source_root)],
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
                write_message(proc.stdin, header, list(arrays), arena=self._arena)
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

    def device(self) -> str:
        """Исполнитель, на котором пойдут модели (cuda:0, dml:0, cpu), — без загрузки моделей."""
        return str(self.request({"op": "device", "device": self.runtime.device})[0]["device"])

    def load(self, spec: ModelSpec) -> LoadedModel:
        weights = self.runtime.models_dir / spec.weights
        files = [weights.with_name(f"{weights.name}-{p}.onnx") for p in ("fp32", "fp16")]
        if spec.backend == "osediff":  # папка модели torch (tools/export_osediff.py)
            if not (weights / "osediff.json").is_file():
                raise ModelsUnavailableError(
                    f"нет модели {weights}; соберите: tools/export_osediff.py"
                )
        elif spec.backend == "yunet":  # файл из реестра как есть, без пары fp16/fp32
            if not weights.is_file():
                raise ModelsUnavailableError(
                    f"нет модели {weights}; установите: photoranker fetch-models"
                )
        elif spec.backend not in ("fake", "sharpness") and not any(f.is_file() for f in files):
            raise ModelsUnavailableError(
                f"нет модели {files[0]}; установите: photoranker fetch-models"
            )
        header = {
            "op": "load",
            "key": spec.key,
            "backend": spec.backend,
            "weights": str(weights),
            "task": spec.task,
            "half": spec.half,
            "device": self.runtime.device,
            "cpu_threads": self.runtime.cpu_threads,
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
            self._arena.close()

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
        mask_grid: int = 64,
    ) -> list[RawPrediction]:
        header = {
            "op": "predict",
            "key": self.spec.key,
            "imgsz": imgsz,
            "conf": conf,
            "iou": iou,
            "max_det": max_det,
            "mask_grid": mask_grid,
        }
        reply, arrays = self.worker.request(header, list(images))
        per = int(reply["per_image"])
        out = []
        for i in range(int(reply["count"])):
            boxes, scores, classes, flat, shapes, keypoints = arrays[i * per : (i + 1) * per]
            masks: list[npt.NDArray[np.bool_] | None] = []
            at = 0
            for gh, gw in shapes.reshape(-1, 2):
                n = int(gh) * int(gw)
                masks.append(
                    flat[at : at + n].reshape(int(gh), int(gw)).astype(bool) if n else None
                )
                at += n
            masks += [None] * (len(boxes) - len(masks))
            out.append(RawPrediction(boxes, scores, classes, tuple(masks), keypoints))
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

    def sharpness(
        self, images: Sequence[npt.NDArray[np.uint8]], sizes: Sequence[tuple[int, int]]
    ) -> list[dict[str, Any]]:
        """Карты резкости ядром (photoranker_models.sharpness): кадры RGB в полном разрешении и
        размеры карт (ширина, высота) → по кадру шум, энергии полос и статистики σ по плиткам."""
        reply, arrays = self.worker.request(
            {"op": "sharpness", "key": self.spec.key, "sizes": [list(s) for s in sizes]},
            list(images),
        )
        fields = ("e1", "e2", "edge_sigma", "sigma_by_angle", "count_by_angle")
        per = int(reply["per_image"])
        return [
            {
                "noise": float(reply["noise"][i]),
                **dict(zip(fields, arrays[i * per : (i + 1) * per], strict=True)),
            }
            for i in range(len(images))
        ]

    def faces(
        self,
        images: Sequence[npt.NDArray[np.uint8]],
        *,
        score: float,
        nms: float,
        top_k: int = 5000,
    ) -> list[npt.NDArray[np.float32]]:
        """Находки YuNet (photoranker_models.yunet) на изображениях BGR: (N, 15) на изображение."""
        _, arrays = self.worker.request(
            {"op": "faces", "key": self.spec.key, "score": score, "nms": nms, "top_k": top_k},
            list(images),
        )
        return [np.asarray(a, np.float32).reshape(-1, 15) for a in arrays]

    def prompt(self, image: npt.NDArray[np.uint8]) -> str:
        """Подсказка OSEDiff — теги DAPE по области (DAPE_SIZE² RGB uint8)."""
        reply, _ = self.worker.request({"op": "prompt", "key": self.spec.key}, [image])
        return str(reply["prompt"])

    def enhance(self, tiles: npt.NDArray[np.uint8], prompt: str) -> npt.NDArray[np.uint8]:
        """Плитки OSEDiff (N, S, S, 3) uint8 — того же размера (вход уже увеличен)."""
        _, arrays = self.worker.request(
            {"op": "enhance", "key": self.spec.key, "prompt": prompt}, [tiles]
        )
        out: npt.NDArray[np.uint8] = np.asarray(arrays[0], np.uint8)
        if out.shape != tiles.shape:
            raise ModelError(f"улучшено {out.shape} вместо {tiles.shape}")
        return out

    def restore(self, tiles: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Восстановленные плитки (N, S, S, 3) uint8 — того же размера (photoranker.restore)."""
        _, arrays = self.worker.request({"op": "restore", "key": self.spec.key}, [tiles])
        out: npt.NDArray[np.uint8] = np.asarray(arrays[0], np.uint8)
        if out.shape != tiles.shape:
            raise ModelError(f"восстановлено {out.shape} вместо {tiles.shape}")
        return out


def gpu_capable(stage: PhotoStage[Any]) -> bool:
    """Стадию можно исполнить в процессе моделей: модельная или с исполнением на видеокарте
    (resources), то есть с model_spec, input_side, predict и batch_size, как у ModelStage."""
    return isinstance(stage, ModelStage) or Resource.GPU in stage.resources


class ModelStage[T](PhotoStage[T], ABC):
    """Стадия с моделью: исполняется только пачками через исполнитель моделей.

    Подкласс задаёт модель (model_spec), размер рабочей копии (input_side), размер пачки
    (поле batch) и predict — перевод выхода модели в доменный тип."""

    resource: ClassVar[Resource] = Resource.GPU

    @abstractmethod
    def model_spec(self) -> ModelSpec: ...

    @abstractmethod
    def input_side(self) -> int:
        """Сторона рабочей копии; 0 — кадр в полном разрешении (ядра)."""

    @abstractmethod
    def predict(self, model: LoadedModel, ctxs: Sequence[PhotoContext]) -> list[T]: ...

    def batch_size(self) -> int:
        return max(1, int(getattr(self, "batch", 8)))

    def run(self, ctx: PhotoContext) -> T:
        raise TypeError(f"{self.implementation}: модельные стадии исполняются пачками")


class GpuInbox:
    """Очередь задач исполнителю моделей. runner кладёт задачу кадра, как только готовы её
    входы, и закрывает очередь, когда задач больше не будет."""

    def __init__(self) -> None:
        self._tasks: deque[PhotoTask] = deque()
        self._cv = threading.Condition()
        self._closed = False

    def put(self, task: PhotoTask) -> None:
        with self._cv:
            self._tasks.append(task)
            self._cv.notify_all()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def roles(self, head: int = 64) -> set[str]:
        """Роли первых head задач очереди — по ним выбирается размер пачки."""
        with self._cv:
            return {r for t in itertools.islice(self._tasks, head) for r in t.roles}

    def take(
        self, n: int, stop: threading.Event, *, block: bool, linger: float = 0.05
    ) -> list[PhotoTask] | None:
        """До n задач. block — ждать хотя бы одну и ещё linger секунд, пока пачка не наберётся
        (если очередь не закрыта); None — очередь закрыта и пуста или остановка."""
        with self._cv:
            if block:
                while not self._tasks and not self._closed and not stop.is_set():
                    self._cv.wait(0.1)
                deadline = time.monotonic() + linger
                while len(self._tasks) < n and not self._closed and not stop.is_set():
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    self._cv.wait(left)
            if stop.is_set() or not self._tasks:
                return None
            return [self._tasks.popleft() for _ in range(min(n, len(self._tasks)))]


@dataclass(slots=True)
class _Item:
    task: PhotoTask
    ctx: LocalPhotoContext
    results: dict[str, StageResult] = field(default_factory=dict)
    error: str | None = None  # ошибка декодирования — общая для всех ролей кадра


# Подряд неудачных попыток освободить видеопамять, после которых кадры с нехваткой
# откладываются сразу: память держит чужой процесс, и перезапуск на каждом кадре только
# перезагружал бы модели.
MAX_RELIEFS = 2
DEFERRED_OOM = "нехватка видеопамяти — кадр посчитается при следующем анализе"


class ModelExecutor:
    """relieve — попросить других пользователей видеокарты отпустить её (сервер: простаивающие
    процессы исправления резкости); True — что-то освобождено."""

    def __init__(
        self,
        runtime: ModelRuntime,
        pipeline: Pipeline,
        catalog_path: Path,
        relieve: Callable[[], bool] | None = None,
    ) -> None:
        self.runtime = runtime
        self.pipeline = pipeline
        self.catalog_path = catalog_path
        self.worker = ModelWorker(runtime)
        self._loaded: dict[str, LoadedModel] = {}
        self.stop = threading.Event()
        self.relieve = relieve
        self._reliefs = 0  # подряд попыток освободить память без успешного предсказания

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
            if not isinstance(s, PhotoStage) or not gpu_capable(s):
                raise TypeError(f"{s.implementation} — не исполняется в процессе моделей")
        return stages  # type: ignore[return-value]

    def execute(self, tasks: Sequence[PhotoTask]) -> Iterator[TaskResult]:
        """Посчитать модельные роли готового списка задач; результаты — по кадру."""
        inbox = GpuInbox()
        for task in tasks:
            inbox.put(task)
        inbox.close()
        yield from self.serve(inbox)

    def serve(self, inbox: GpuInbox) -> Iterator[TaskResult]:
        """Считать задачи из очереди по мере поступления (runner кладёт их, когда готовы
        входы кадра), пачками по наибольшему batch стадий; результаты — по кадру. Пока
        видеокарта считает пачку, потоки декодируют следующую."""
        catalog = Catalog(self.catalog_path, readonly=True)
        try:
            with ThreadPoolExecutor(max(1, self.runtime.decode_threads)) as pool:

                def prepare(tasks: list[PhotoTask]) -> list[Future[_Item]]:
                    sides = sorted({s.input_side() for s in self._stages(tasks)})
                    return self._prepare(pool, catalog, tasks, sides)

                def take(block: bool) -> list[PhotoTask] | None:
                    return inbox.take(self._chunk(inbox), self.stop, block=block)

                first = take(block=True)
                if not first:
                    return
                pending: list[Future[_Item]] | None = prepare(first)
                while pending is not None:
                    if self.stop.is_set():
                        return
                    items = [f.result() for f in pending]
                    ahead = take(block=False)  # уже готовые задачи — декодировать заранее
                    pending = prepare(ahead) if ahead else None
                    for stage in self._stages([item.task for item in items]):
                        self._run_stage(stage, items)
                    for item in items:
                        item.ctx.release()
                        yield TaskResult(
                            item.task.record.id,
                            tuple(item.results[r] for r in item.task.roles),
                        )
                    if pending is None:
                        nxt = take(block=True)
                        pending = prepare(nxt) if nxt else None
        finally:
            catalog.close()

    def _chunk(self, inbox: GpuInbox) -> int:
        """Пачка — наибольший batch стадий, которые сейчас в очереди (у YOLO на DirectML пачка
        из 4 кадров вдвое быстрее одиночных: 54 мс на кадр против 118)."""
        names = inbox.roles()
        sizes = [
            s.batch_size()  # type: ignore[attr-defined]  # есть у исполнимых в процессе моделей
            for s in self.pipeline.order
            if s.provides.name in names and isinstance(s, PhotoStage) and gpu_capable(s)
        ]
        return int(max([1, *sizes]))

    def _prepare(
        self,
        pool: ThreadPoolExecutor,
        catalog: Catalog,
        tasks: Sequence[PhotoTask],
        sides: list[int],
    ) -> list[Future[_Item]]:
        def decode_one(task: PhotoTask) -> _Item:
            ctx = LocalPhotoContext(
                task.record,
                Path(task.path),
                artifact_loader(catalog, self.pipeline, task.record, task.inputs),
            )
            item = _Item(task, ctx)
            try:
                for side in sides:
                    if side == 0:
                        ctx.rgb()  # ядру — кадр в полном разрешении
                    else:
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

    def _relieve_memory(self) -> bool:
        """Нехватка видеопамяти на одном кадре: попросить других её отпустить и перезапустить
        свой процесс моделей (арены ONNX Runtime загруженных моделей памяти не возвращают);
        модели загрузятся заново по мере надобности. False — попытки исчерпаны."""
        if self._reliefs >= MAX_RELIEFS:
            return False
        self._reliefs += 1
        if self.relieve is not None:
            try:
                freed = self.relieve()
            except Exception:
                log.exception("освобождение видеопамяти")
                freed = False
            log.warning("нехватка видеопамяти: другие процессы освободили память — %s", freed)
        self.worker.close()
        self._loaded.clear()
        return True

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
                if e.oom:
                    # временно: освободить память и повторить; не вышло — отложить, а не
                    # записать ошибкой (иначе кадр так и остался бы «не посчитан»)
                    if self._relieve_memory():
                        self._predict(stage, group, 1)
                    else:
                        group[0].results[role] = StageResult(
                            role, "deferred", None, DEFERRED_OOM, 0.0
                        )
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
            self._reliefs = 0
            elapsed = seconds / len(group)
            device = self._model(stage).device
            for item, value in zip(group, values, strict=True):
                if not isinstance(value, stage.provides.output):
                    message = f"{stage.implementation} вернула {type(value).__name__}"
                    item.results[role] = StageResult(role, "error", None, message, elapsed)
                    continue
                item.ctx.provide(stage.provides, value)
                payload = encode(value, stage.provides.half)
                item.results[role] = StageResult(role, "ok", payload, None, elapsed, device)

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
