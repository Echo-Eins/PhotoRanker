"""Служба восстановления резкости (docs/RESTORE.md): очередь задач, свой процесс моделей.

Задача — область одного кадра и вид исправления (photoranker.restore.MODES). Исполнитель —
один поток: видеокарта одна, а две сети разом только делят её. Процесс моделей свой (не
процесс анализа: тот может часами разбирать съёмку), поднимается к первой задаче и гаснет
после IDLE_S без задач — видеопамять возвращается анализу. Новая задача того же кадра
отменяет прежнюю, ещё не начатую (передумали — область другая); переход страницы к другому
кадру задачу не отменяет — она досчитывается, и страница находит её по кадру (of_photo).

Итог задачи — до и после (только область, JPEG) в каталоге задачи: страница показывает их
поверх снимка, ползунком «до / после». Сохранение — полный кадр с вклеенной областью новым
файлом в <данные>/restore/saved (увеличенная ×2 область — отдельным кадром); исходник не
меняется никогда. Задачи старше KEEP_S и сверх KEEP задач удаляются при запуске службы и после
каждой новой.

Движков два: Restormer — процесс моделей ONNX Runtime; OSEDiff («Улучшить детали») — процесс
моделей в среде с torch (torch_python). Оба держатся загруженными (OSEDiff около 2,5 ГБ,
Restormer до 1,5 — на 8 ГБ помещаются вместе; перезапуск OSEDiff — 15–20 с); не хватило
видеопамяти — другой процесс закрывается, и задача считается заново поодиночке. Цепочка
«сначала убрать смаз» — Restormer по области с полем, затем OSEDiff по его итогу.
"""

import dataclasses
import json
import logging
import os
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
from photoranker.i18n import stored, tr
from photoranker.imaging.decode import load_rgb
from photoranker.pipeline.models import (
    LoadedModel,
    ModelError,
    ModelRuntime,
    ModelSpec,
    ModelWorker,
)

log = logging.getLogger(__name__)

IDLE_S = 600.0
# ошибка задачи пишется в фоне по-русски; на язык клиента — task_json и поток событий
NO_VIDEO_MEMORY = (
    "не хватило видеопамяти: её держат другие программы или идущий анализ — освободите её"
    " и повторите (меньшая область не поможет: плитка та же)"
)
KEEP = 60
KEEP_S = 7 * 24 * 3600.0
BATCH = 1  # плиток за вызов: на 8 ГБ видеопамяти больше одной 512² в fp32 — тесно


class RestoreError(RuntimeError):
    pass


def task_json(task: Task) -> dict[str, Any]:
    """Задача для клиента: ошибка (её пишет фон по-русски) — на языке запроса."""
    out = task.json()
    if isinstance(out.get("error"), str):
        out["error"] = stored(out["error"])
    return out


@dataclass
class Task:
    id: str
    photo: str
    mode: str
    box: R.Box
    source: Path
    record: PhotoRecord
    name: str  # имя файла кадра — для имени сохранённой копии
    scale: int = 1  # увеличение итога (только «Улучшить детали»)
    chain: str | None = None  # что убрать Restormer перед улучшением (motion, defocus, denoise)
    prompt: str | None = None  # теги DAPE, по которым улучшала OSEDiff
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
            "scale": self.scale,
            "chain": self.chain,
            "prompt": self.prompt,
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
        torch_python: Path | None = None,
        torch_models_dir: Path | None = None,
    ) -> None:
        self.root = root
        self.runtime = runtime
        # интерпретатор среды с torch (OSEDiff); None — «Улучшить детали» недоступно
        self.torch_python = torch_python
        # модели среды с torch (OSEDiff) — свой каталог у компонента приложения на ПК;
        # None — общий каталог моделей
        self.torch_models_dir = torch_models_dir
        self.publish = publish or (lambda _t, _d: None)
        self.worker_factory = worker_factory
        self.tile = tile
        self.verify = verify  # сверять файлы моделей с закреплёнными хэшами (тесты — без)
        self.tasks: OrderedDict[str, Task] = OrderedDict()
        self._queue: list[str] = []
        self._cond = threading.Condition()
        self._stop = False
        self._workers: dict[str, ModelWorker] = {}  # движок → процесс моделей
        self._exclusive = False  # после нехватки видеопамяти — движки поодиночке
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

    def availability(self, m: R.Mode) -> str | None:
        """Почему вид недоступен; None — доступен."""
        models = self.runtime.models_dir
        if m.engine == "torch":
            embedded = bool(os.environ.get("PHOTORANKER_EMBEDDED"))
            if self.torch_python is None or not self.torch_python.is_file():
                if embedded:
                    return tr("поставьте компонент «Улучшить детали» (приложение → Компоненты)")
                return tr("нет среды с torch (tools/models_env.py; serve --torch-python)")
            if not ((self.torch_models_dir or models) / m.model / "osediff.json").is_file():
                if embedded:
                    return tr("компонент «Улучшить детали» неполон — поставьте его заново")
                return tr("модель не собрана: tools/export_osediff.py")
            return None
        files = [a for a in RESTORE_ASSETS if a.name.startswith(f"{m.model}-")]
        if not any(a.name.endswith("-fp32.onnx") and a.path(models).is_file() for a in files):
            return tr("модели нет: photoranker fetch-models --from КАТАЛОГ")
        return None

    def status(self) -> dict[str, Any]:
        modes = []
        for m in R.MODES.values():
            why = self.availability(m)
            modes.append(
                {
                    "key": m.key,
                    "title": tr(m.title),
                    "hint": tr(m.hint),
                    "available": why is None,
                    "why": why,
                    "generative": m.generative,
                    "maxOut": m.max_out,
                    "overlap": m.overlap,
                    "scales": list(R.SCALES) if m.engine == "torch" else [1],
                    "chains": list(R.CHAINS) if m.engine == "torch" else [],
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
        *,
        scale: int = 1,
        chain: str | None = None,
    ) -> Task:
        if mode not in R.MODES:
            raise RestoreError(
                tr(
                    "нет вида исправления {mode}: {modes}",
                    mode=repr(mode),
                    modes=", ".join(R.MODES),
                )
            )
        m = R.MODES[mode]
        why = self.availability(m)
        if why is not None:
            raise RestoreError(tr("«{title}» недоступно: {why}", title=tr(m.title), why=why))
        if m.engine != "torch" and (scale != 1 or chain is not None):
            raise RestoreError(tr("увеличение и цепочка — только у «Улучшить детали»"))
        if scale not in R.SCALES:
            raise RestoreError(tr("увеличение — {scales}", scales=", ".join(map(str, R.SCALES))))
        if chain is not None:
            if chain not in R.CHAINS:
                raise RestoreError(tr("перед улучшением — {modes}", modes=", ".join(R.CHAINS)))
            why = self.availability(R.MODES[chain])
            if why is not None:
                title = tr(R.MODES[chain].title)
                raise RestoreError(tr("«{title}» недоступно: {why}", title=title, why=why))
        size = record.size
        fitted = R.Box.fit(box, size.width, size.height, m.max_out // scale)
        task = Task(uuid.uuid4().hex[:16], str(record.id), mode, fitted, source, record, name)
        task.scale, task.chain = scale, chain
        outer = R.plan(fitted, size.width, size.height)
        task.total = R.tiles_for(outer.h * scale, outer.w * scale, self.tile, m.overlap)
        if chain is not None:
            task.total += R.tiles_for(outer.h, outer.w, self.tile, R.MODES[chain].overlap)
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

    def of_photo(self, photo_id: str) -> list[Task]:
        """Задачи кадра, новые первыми: страница, вернувшись к кадру, показывает идущую или
        готовую (переход к другому кадру задачу не отменяет)."""
        with self._cond:
            tasks = [t for t in self.tasks.values() if t.photo == photo_id]
        return sorted(tasks, key=lambda t: t.created, reverse=True)

    def get(self, task_id: str) -> Task:
        task = self.tasks.get(task_id)
        if task is None:
            raise KeyError(tr("нет задачи {id}", id=task_id))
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
            raise KeyError(tr("результата нет"))
        return self.task_dir(task.id) / f"{which}.jpg"

    def save(self, task_id: str, strength: float) -> dict[str, Any]:
        """Полный кадр с исправленной областью — новым файлом; увеличенная область (×2, ×4) —
        отдельным кадром этой области (в кадр исходного размера её не вклеить без потери
        увеличения). Исходник не трогается."""
        task = self.get(task_id)
        if task.state != "done":
            raise RestoreError(tr("исправление ещё не готово"))
        with Image.open(self.task_dir(task.id) / "after.jpg") as after:
            restored = np.asarray(after.convert("RGB"))
        frame = self._load_frame(task)
        if task.scale == 1:
            out = R.composite(frame, task.box, restored, strength)
            kind = f"fix-{task.mode}"
        else:
            region = frame[task.box.y0 : task.box.y1, task.box.x0 : task.box.x1]
            base = R.upscale(np.ascontiguousarray(region), task.scale)
            whole = R.Box(0, 0, base.shape[1], base.shape[0])
            out = R.composite(base, whole, restored, strength)
            kind = f"x{task.scale}-{task.mode}"
        stem = Path(task.name).stem or task.photo[:12]
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:80]
        k = 1
        while (path := self.saved_dir / f"{safe}_{kind}-{k}.jpg").exists():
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
            raise KeyError(tr("нет такого файла"))
        return path

    # ---- исполнитель ----

    def _emit(self, task: Task) -> None:
        self.publish("restore", task.json())

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stop:
                    # без задач дольше IDLE_S — процессы моделей не держат видеопамять
                    if self._workers and time.monotonic() - self._last_used > IDLE_S:
                        self._close_workers()
                    self._cond.wait(timeout=30)
                if self._stop:
                    return
                task = self.tasks[self._queue.pop(0)]
                task.state = "running"
            task.started = time.time()
            self._emit(task)
            try:
                try:
                    self._process(task)
                except ModelError as e:
                    if not e.oom or task.state == "cancelled":
                        raise
                    # видеопамяти не хватило: процессы закрыть и посчитать заново поодиночке
                    log.warning("исправление %s: мало видеопамяти — движки поодиночке", task.id)
                    self._close_workers()
                    self._exclusive = True
                    task.done = 0
                    self._process(task)
                task.state = "done"
            except InterruptedError:
                task.state = "cancelled"
            except ModelError as e:
                log.exception("исправление %s", task.id)
                task.state = "error"
                # и поодиночке не хватило: память держат чужие процессы — текст CUDA не нужен
                task.error = NO_VIDEO_MEMORY if e.oom else (str(e) or type(e).__name__)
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
        for asset in RESTORE_ASSETS if self.verify and m.engine == "onnx" else ():
            if (
                asset.name.startswith(f"{m.model}-")
                and asset.path(self.runtime.models_dir).is_file()
            ):
                try:
                    verify_cached(asset, self.runtime.models_dir)
                except AssetError as e:
                    raise RestoreError(str(e)) from e
        # видеопамяти не хватило — процесс другого движка закрыть (поодиночке)
        if self._exclusive:
            for engine in [e for e in self._workers if e != m.engine]:
                self._close_workers(engine)
        worker = self._workers.get(m.engine)
        if worker is None:
            runtime = self.runtime
            if m.engine == "torch":
                assert self.torch_python is not None
                runtime = dataclasses.replace(
                    runtime,
                    python=self.torch_python,
                    models_dir=self.torch_models_dir or runtime.models_dir,
                )
            worker = self._workers[m.engine] = self.worker_factory(runtime)
        if mode not in self._models:
            backend = "osediff" if m.engine == "torch" else "restore"
            self._models[mode] = worker.load(ModelSpec(backend, m.model, backend, m.half))
        return self._models[mode]

    def _close_workers(self, engine: str | None = None) -> None:
        for name in [e for e in self._workers if engine is None or e == engine]:
            self._workers.pop(name).close()
            for key in [k for k, m in R.MODES.items() if m.engine == name]:
                self._models.pop(key, None)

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
        m = R.MODES[task.mode]
        h, w = frame.shape[:2]
        outer = R.plan(task.box, w, h)
        crop = np.ascontiguousarray(frame[outer.y0 : outer.y1, outer.x0 : outer.x1])
        base = 0  # плиток пройдено прежними шагами цепочки

        def progress(done: int, _total: int) -> None:
            task.done = base + done
            self._emit(task)

        def cancelled() -> bool:
            return task.state == "cancelled"

        if task.chain is not None:  # сначала Restormer по области с полем
            first = self._model(task.chain)
            task.device = first.device
            crop = R.restore_image(
                crop,
                first.restore,
                tile=self.tile,
                overlap=R.MODES[task.chain].overlap,
                batch=BATCH,
                progress=progress,
                cancelled=cancelled,
            )
            base = R.tiles_for(crop.shape[0], crop.shape[1], self.tile, R.MODES[task.chain].overlap)
        model = self._model(task.mode)
        task.device = model.device
        if m.engine == "torch":
            up = R.upscale(crop, task.scale)
            dy, dx = (task.box.y0 - outer.y0) * task.scale, (task.box.x0 - outer.x0) * task.scale
            bh, bw = task.box.h * task.scale, task.box.w * task.scale
            # подсказка — по самой области (поле контекста — чужие предметы), один раз
            task.prompt = model.prompt(
                R.dape_input(np.ascontiguousarray(up[dy : dy + bh, dx : dx + bw]))
            )
            prompt = task.prompt
            enhanced = R.restore_image(
                up,
                lambda tiles: model.enhance(tiles, prompt),
                tile=self.tile,
                overlap=m.overlap,
                batch=BATCH,
                progress=progress,
                cancelled=cancelled,
            )
            enhanced = R.adain(enhanced, up)
            after = np.ascontiguousarray(enhanced[dy : dy + bh, dx : dx + bw])
        else:
            restored = R.restore_image(
                crop,
                model.restore,
                tile=self.tile,
                overlap=m.overlap,
                batch=BATCH,
                progress=progress,
                cancelled=cancelled,
            )
            dy, dx = task.box.y0 - outer.y0, task.box.x0 - outer.x0
            after = np.ascontiguousarray(restored[dy : dy + task.box.h, dx : dx + task.box.w])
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

    def release_idle(self) -> bool:
        """Отпустить видеокарту по просьбе анализа (ему не хватило памяти): процессы моделей
        закрываются, если сейчас ничего не исправляется; следующая задача поднимет их снова.
        True — что-то закрыто."""
        with self._cond:
            if self._stop or any(t.state == "running" for t in self.tasks.values()):
                return False
            had = bool(self._workers)
            self._close_workers()
            return had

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
        self._thread.join()
        self._close_workers()
