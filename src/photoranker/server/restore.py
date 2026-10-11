"""Служба восстановления резкости (docs/RESTORE.md): очередь задач, свой процесс моделей.

Задача — область одного кадра и вид исправления (photoranker.restore.MODES). Исполнитель —
один поток: видеокарта одна, а две сети разом только делят её. Процесс моделей свой (не
процесс анализа: тот может часами разбирать съёмку), поднимается к первой задаче и гаснет
после IDLE_S без задач — видеопамять возвращается анализу. Новая задача того же кадра
отменяет прежнюю, ещё не начатую (передумали — область другая).

Итог задачи — до и после (только область, JPEG) в каталоге задачи: страница показывает их
поверх снимка, ползунком «до / после». Сохранение — полный кадр с вклеенной областью новым
файлом в <данные>/restore/saved; исходник не меняется никогда. Задачи старше KEEP_S и сверх
KEEP задач удаляются при запуске службы и после каждой новой.
"""

import json
import logging
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image

from photoranker import restore as R
from photoranker.assets import RESTORE_ASSETS, AssetError, verify_cached
from photoranker.domain.photo import PhotoRecord
from photoranker.imaging.decode import load_rgb
from photoranker.pipeline.models import LoadedModel, ModelRuntime, ModelSpec, ModelWorker

log = logging.getLogger(__name__)

IDLE_S = 600.0
KEEP = 60
KEEP_S = 7 * 24 * 3600.0
BATCH = 1  # плиток за вызов: на 8 ГБ видеопамяти больше одной 512² в fp32 — тесно


class RestoreError(RuntimeError):
    pass


@dataclass
class Task:
    id: str
    photo: str
    mode: str
    box: R.Box
    source: Path
    record: PhotoRecord
    name: str  # имя файла кадра — для имени сохранённой копии
    state: str = "queued"  # queued, running, done, error, cancelled
    done: int = 0
    total: int = 0
    error: str | None = None
    device: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    saved: list[str] = field(default_factory=list)

    def json(self) -> dict[str, Any]:
        elapsed = (self.finished or time.time()) - self.started if self.started else None
        eta = (
            elapsed / self.done * (self.total - self.done)
            if elapsed is not None and self.done and self.state == "running"
            else None
        )
        return {
            "id": self.id,
            "photo": self.photo,
            "mode": self.mode,
            "box": [self.box.x0, self.box.y0, self.box.x1, self.box.y1],
            "state": self.state,
            "done": self.done,
            "total": self.total,
            "error": self.error,
            "device": self.device,
            "elapsed": None if elapsed is None else round(elapsed, 2),
            "eta": None if eta is None else round(eta, 1),
            "saved": self.saved,
        }


class RestoreService:
    def __init__(
        self,
        root: Path,
        runtime: ModelRuntime,
        publish: Callable[[str, dict[str, Any]], Any] | None = None,
        *,
        worker_factory: Callable[[ModelRuntime], ModelWorker] = ModelWorker,
        tile: int = R.TILE,
        verify: bool = True,
    ) -> None:
        self.root = root
        self.runtime = runtime
        self.publish = publish or (lambda _t, _d: None)
        self.worker_factory = worker_factory
        self.tile = tile
        self.verify = verify  # сверять файлы моделей с закреплёнными хэшами (тесты — без)
        self.tasks: OrderedDict[str, Task] = OrderedDict()
        self._queue: list[str] = []
        self._cond = threading.Condition()
        self._stop = False
        self._worker: ModelWorker | None = None
        self._models: dict[str, LoadedModel] = {}
        self._last_used = 0.0
        self._frame: tuple[str, npt.NDArray[np.uint8]] | None = None  # последний кадр целиком
        self._frame_lock = threading.Lock()
        self.saved_dir.mkdir(parents=True, exist_ok=True)
        self._prune()
        self._thread = threading.Thread(target=self._run, name="restore", daemon=True)
        self._thread.start()

    @property
    def saved_dir(self) -> Path:
        return self.root / "saved"

    def task_dir(self, task: str) -> Path:
        return self.root / "tasks" / task

    # ---- что умеем ----

    def status(self) -> dict[str, Any]:
        models = self.runtime.models_dir
        modes = []
        for m in R.MODES.values():
            files = [a for a in RESTORE_ASSETS if a.name.startswith(f"{m.model}-")]
            have = [a for a in files if a.path(models).is_file()]
            modes.append(
                {
                    "key": m.key,
                    "title": m.title,
                    "hint": m.hint,
                    "available": any(a.name.endswith("-fp32.onnx") for a in have),
                }
            )
        return {
            "modes": modes,
            "maxSide": R.MAX_SIDE,
            "tile": self.tile,
            "device": self.runtime.device,
            "suggest": R.SUGGEST,
        }

    # ---- задачи ----

    def submit(
        self,
        record: PhotoRecord,
        source: Path,
        mode: str,
        box: tuple[float, float, float, float],
        name: str,
    ) -> Task:
        if mode not in R.MODES:
            raise RestoreError(f"нет вида исправления {mode!r}: {', '.join(R.MODES)}")
        if not next(m for m in self.status()["modes"] if m["key"] == mode)["available"]:
            raise RestoreError(
                f"модели «{R.MODES[mode].title}» нет: photoranker fetch-models --from КАТАЛОГ"
            )
        size = record.size
        fitted = R.Box.fit(box, size.width, size.height)
        task = Task(uuid.uuid4().hex[:16], str(record.id), mode, fitted, source, record, name)
        outer = R.plan(fitted, size.width, size.height)
        task.total = R.tiles_for(outer.h, outer.w, self.tile)
        with self._cond:
            # прежние, ещё не начатые задачи этого кадра — не нужны
            for tid in list(self._queue):
                old = self.tasks[tid]
                if old.photo == task.photo:
                    self._queue.remove(tid)
                    old.state = "cancelled"
                    self._emit(old)
            self.tasks[task.id] = task
            self._queue.append(task.id)
            self._cond.notify()
        self._emit(task)
        self._prune()
        return task

    def get(self, task_id: str) -> Task:
        task = self.tasks.get(task_id)
        if task is None:
            raise KeyError(f"нет задачи {task_id}")
        return task

    def cancel(self, task_id: str) -> Task:
        task = self.get(task_id)
        with self._cond:
            if task.state == "queued":
                self._queue.remove(task.id)
            if task.state in ("queued", "running"):
                task.state = "cancelled"
        self._emit(task)
        return task

    def result(self, task_id: str, which: str) -> Path:
        task = self.get(task_id)
        if task.state != "done" or which not in ("before", "after"):
            raise KeyError("результата нет")
        return self.task_dir(task.id) / f"{which}.jpg"

    def save(self, task_id: str, strength: float) -> dict[str, Any]:
        """Полный кадр с исправленной областью — новым файлом; исходник не трогается."""
        task = self.get(task_id)
        if task.state != "done":
            raise RestoreError("исправление ещё не готово")
        with Image.open(self.task_dir(task.id) / "after.jpg") as after:
            restored = np.asarray(after.convert("RGB"))
        frame = self._load_frame(task)
        out = R.composite(frame, task.box, restored, strength)
        stem = Path(task.name).stem or task.photo[:12]
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:80]
        k = 1
        while (path := self.saved_dir / f"{safe}_fix-{task.mode}-{k}.jpg").exists():
            k += 1
        data = R.encode_jpeg(out, R.source_exif(task.source))
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        task.saved.append(path.name)
        self._emit(task)
        return {
            "file": path.name,
            "bytes": len(data),
            "width": out.shape[1],
            "height": out.shape[0],
        }

    def saved_file(self, name: str) -> Path:
        path = (self.saved_dir / name).resolve()
        if path.parent != self.saved_dir.resolve() or not path.is_file():
            raise KeyError("нет такого файла")
        return path

    # ---- исполнитель ----

    def _emit(self, task: Task) -> None:
        self.publish("restore", task.json())

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stop:
                    # без задач дольше IDLE_S — процесс моделей не держит видеопамять
                    if self._worker is not None and time.monotonic() - self._last_used > IDLE_S:
                        self._close_worker()
                    self._cond.wait(timeout=30)
                if self._stop:
                    return
                task = self.tasks[self._queue.pop(0)]
                task.state = "running"
            task.started = time.time()
            self._emit(task)
            try:
                self._process(task)
                task.state = "done"
            except InterruptedError:
                task.state = "cancelled"
            except Exception as e:
                log.exception("исправление %s", task.id)
                task.state = "error"
                task.error = str(e) or type(e).__name__
            finally:
                task.finished = time.time()
                self._last_used = time.monotonic()
                self._emit(task)

    def _model(self, mode: str) -> LoadedModel:
        m = R.MODES[mode]
        for asset in RESTORE_ASSETS if self.verify else ():
            if (
                asset.name.startswith(f"{m.model}-")
                and asset.path(self.runtime.models_dir).is_file()
            ):
                try:
                    verify_cached(asset, self.runtime.models_dir)
                except AssetError as e:
                    raise RestoreError(str(e)) from e
        if self._worker is None:
            self._worker = self.worker_factory(self.runtime)
        if mode not in self._models:
            self._models[mode] = self._worker.load(ModelSpec("restore", m.model, "restore", m.half))
        return self._models[mode]

    def _close_worker(self) -> None:
        if self._worker is not None:
            self._worker.close()
        self._worker = None
        self._models.clear()

    def _load_frame(self, task: Task) -> npt.NDArray[np.uint8]:
        """Кадр целиком в каноническом виде; последний помнится (исправлять область за
        областью одного кадра — частое дело, а 60 Мп декодируются полсекунды)."""
        with self._frame_lock:
            if self._frame is not None and self._frame[0] == task.photo:
                return self._frame[1]
            frame = load_rgb(task.source, task.record.orientation)
            self._frame = (task.photo, frame)
            return frame

    def _process(self, task: Task) -> None:
        frame = self._load_frame(task)
        model = self._model(task.mode)
        task.device = model.device

        def progress(done: int, total: int) -> None:
            task.done, task.total = done, total
            self._emit(task)

        after = R.restore_region(
            frame,
            task.box,
            model.restore,
            tile=self.tile,
            batch=BATCH,
            progress=progress,
            cancelled=lambda: task.state == "cancelled",
        )
        before = frame[task.box.y0 : task.box.y1, task.box.x0 : task.box.x1]
        out = self.task_dir(task.id)
        out.mkdir(parents=True, exist_ok=True)
        (out / "before.jpg").write_bytes(R.encode_jpeg(np.ascontiguousarray(before)))
        (out / "after.jpg").write_bytes(R.encode_jpeg(after))
        (out / "task.json").write_text(json.dumps(task.json(), ensure_ascii=False), "utf-8")

    def _prune(self) -> None:
        """Каталоги задач — не больше KEEP и не старше KEEP_S (сохранённые копии — не
        трогаются)."""
        tasks = self.root / "tasks"
        if not tasks.is_dir():
            return
        dirs = sorted((p for p in tasks.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        now = time.time()
        busy = {t.id for t in self.tasks.values() if t.state in ("queued", "running")}
        for k, d in enumerate(dirs):
            if d.name in busy:
                continue
            if len(dirs) - k > KEEP or now - d.stat().st_mtime > KEEP_S:
                shutil.rmtree(d, ignore_errors=True)
                self.tasks.pop(d.name, None)

    def close(self) -> None:
        with self._cond:
            self._stop = True
            for tid in self._queue:
                self.tasks[tid].state = "cancelled"
            self._queue.clear()
            running = [t for t in self.tasks.values() if t.state == "running"]
            for t in running:
                t.state = "cancelled"
            self._cond.notify_all()
        self._thread.join(timeout=30)
        self._close_worker()
