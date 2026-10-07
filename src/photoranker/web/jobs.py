"""Фоновые задачи интерфейса: импорт, анализ, копирование отобранного.

Задачи идут по одной, остальные ждут в очереди: анализ занимает видеокарту и все ядра,
копирование — диск, вместе они только мешали бы друг другу. Остановить можно задачу в
очереди и идущие анализ (между кадрами — посчитанное сохранено, повторный запуск
продолжит) и копирование (между файлами). Импорт не останавливается: он короткий, а
каталог после него и так согласован.
"""

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from photoranker.ingest import ShootRootMismatchError, ingest_directory
from photoranker.pipeline.models import ModelsUnavailableError, WorkerDiedError
from photoranker.pipeline.runner import RunCancelled, Runner
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.storage.catalog import Catalog
from photoranker.web.library import Library, Which, copy_selection

log = logging.getLogger(__name__)


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Cancelled(Exception):
    """Задача остановлена по запросу."""


@dataclass
class Job:
    id: int
    kind: str  # ingest, analyze, export
    title: str
    shoot_id: str | None
    cancellable: bool
    state: JobState = JobState.QUEUED
    done: int = 0
    total: int = 0
    message: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "shootId": self.shoot_id,
            "state": self.state.value,
            "cancellable": self.cancellable and self.state in (JobState.QUEUED, JobState.RUNNING),
            "cancelRequested": self.cancel_event.is_set(),
            "done": self.done,
            "total": self.total,
            "message": self.message,
            "result": self.result,
            "error": self.error,
            "created": self.created,
            "started": self.started,
            "finished": self.finished,
        }


class JobContext:
    def __init__(self, job: Job) -> None:
        self._job = job

    @property
    def cancel_event(self) -> threading.Event:
        return self._job.cancel_event

    def cancelled(self) -> bool:
        return self._job.cancel_event.is_set()

    def progress(self, done: int, total: int) -> None:
        self._job.done, self._job.total = done, total

    def say(self, message: str) -> None:
        self._job.message = message


type Task = Callable[[JobContext], dict[str, Any] | None]


class Jobs:
    def __init__(self, keep: int = 30) -> None:
        self._keep = keep
        self._jobs: dict[int, Job] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple[Job, Task] | None] = queue.Queue()
        self._next = 1
        self._thread = threading.Thread(target=self._work, name="jobs", daemon=True)
        self._thread.start()

    def submit(
        self, kind: str, title: str, shoot_id: str | None, task: Task, *, cancellable: bool = True
    ) -> Job:
        with self._lock:
            job = Job(self._next, kind, title, shoot_id, cancellable)
            self._next += 1
            self._jobs[job.id] = job
            self._trim()
        self._queue.put((job, task))
        return job

    def cancel(self, job_id: int) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"нет задачи {job_id}")
            if not job.cancellable:
                raise ValueError("эту задачу остановить нельзя")
            job.cancel_event.set()
            if job.state is JobState.QUEUED:
                job.state, job.finished = JobState.CANCELLED, time.time()
        return job

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.json() for j in sorted(self._jobs.values(), key=lambda j: -j.id)]

    def get(self, job_id: int) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def active(self, kind: str, shoot_id: str | None) -> Job | None:
        """Задача этого вида для этой съёмки, которая ещё ждёт или идёт."""
        with self._lock:
            for j in self._jobs.values():
                if (
                    j.kind == kind
                    and j.shoot_id == shoot_id
                    and j.state in (JobState.QUEUED, JobState.RUNNING)
                ):
                    return j
        return None

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Для тестов: дождаться, пока очередь опустеет."""
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            with self._lock:
                if all(
                    j.state not in (JobState.QUEUED, JobState.RUNNING) for j in self._jobs.values()
                ):
                    return True
            time.sleep(0.02)
        return False

    def shutdown(self, timeout: float = 10.0) -> None:
        with self._lock:
            for j in self._jobs.values():
                j.cancel_event.set()
        self._queue.put(None)
        self._thread.join(timeout)

    def _trim(self) -> None:
        finished = [
            j for j in self._jobs.values() if j.state not in (JobState.QUEUED, JobState.RUNNING)
        ]
        for j in sorted(finished, key=lambda j: j.id)[: max(0, len(self._jobs) - self._keep)]:
            del self._jobs[j.id]

    def _work(self) -> None:
        while (item := self._queue.get()) is not None:
            job, task = item
            if job.state is JobState.CANCELLED:
                continue
            job.state, job.started = JobState.RUNNING, time.time()
            try:
                job.result = task(JobContext(job))
                job.state = JobState.CANCELLED if job.cancel_event.is_set() else JobState.DONE
            except Cancelled, RunCancelled:
                job.state = JobState.CANCELLED
            except Exception as exc:
                log.exception("задача %s (%s) упала", job.id, job.title)
                job.state, job.error = JobState.FAILED, str(exc) or type(exc).__name__
            finally:
                job.finished = time.time()


# ---- задачи ----


def ingest_task(catalog_path: Path, folder: Path, name: str | None) -> Task:
    def run(ctx: JobContext) -> dict[str, Any]:
        ctx.say("чтение файлов")
        try:
            with Catalog(catalog_path) as catalog:
                shoot, report = ingest_directory(catalog, folder, name, progress=ctx.progress)
        except NotADirectoryError as e:
            raise ValueError(f"нет такой папки: {e.args[0]}") from e
        except ShootRootMismatchError as e:
            raise ValueError(str(e)) from e
        return {
            "shootId": shoot.id,
            "shoot": shoot.name,
            "added": report.added,
            "unchanged": report.unchanged,
            "removed": report.removed,
            "failed": [{"path": p, "error": e} for p, e in report.failed[:50]],
            "failedTotal": len(report.failed),
        }

    return run


def analyze_task(
    catalog_path: Path,
    shoot_id: str,
    setup: Callable[[], AnalysisSetup],
    *,
    workers: int,
    force: bool = False,
) -> Task:
    def run(ctx: JobContext) -> dict[str, Any]:
        s = setup()
        ctx.say("подготовка")
        with Catalog(catalog_path) as catalog:
            shoot = catalog.shoot_by_id(shoot_id)  # type: ignore[arg-type]
            if shoot is None:
                raise ValueError("съёмка удалена")
            ctx.say("анализ")
            try:
                report = Runner(catalog, s.pipeline, workers=workers, models=s.runtime).run(
                    shoot, force=force, progress=ctx.progress, cancel=ctx.cancel_event
                )
            except (ModelsUnavailableError, WorkerDiedError) as e:
                raise RuntimeError(f"модели: {e}") from e
        return {
            "computed": report.computed,
            "cached": report.cached,
            "failed": report.failed,
            "skipped": report.skipped,
            "seconds": round(report.elapsed_s, 1),
            "device": report.model_device,
            "failures": [{"scope": s_, "role": r, "error": e} for s_, r, e in report.failures[:20]],
            "warnings": list(s.warnings),
        }

    return run


def export_task(library: Library, shoot_id: str, which: Which, min_rating: int, dest: Path) -> Task:
    def run(ctx: JobContext) -> dict[str, Any]:
        shoot = library.shoot(shoot_id)
        items = library.selection(shoot_id, which, min_rating)
        ctx.say(f"копирование {len(items)} файлов")
        report = copy_selection(
            items, shoot.root, dest, progress=ctx.progress, cancelled=ctx.cancelled
        )
        return {"dest": str(dest.expanduser().resolve()), "total": len(items), **report.as_json()}

    return run
