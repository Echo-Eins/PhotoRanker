"""Исполнитель конвейера над съёмкой.

Порядок:
1. План: для каждого кадра — какие покадровые роли ещё не посчитаны с текущим отпечатком.
   Посчитанное не повторяется; результат с ошибкой не повторяется без retry_failed
   (битый файл не исправится сам); стадия, у которой зависимость завершилась ошибкой,
   пропускается.
2. Покадровые CPU-стадии: задача = один кадр со всеми его недостающими ролями, чтобы
   изображение декодировалось один раз. Задачи идут в пул процессов окном ограниченного
   размера (иначе десятки декодированных 24-Мп кадров ждут в очереди и съедают память).
   Рабочие процессы читают каталог только для чтения; пишет главный процесс, пачками.
3. Барьер, затем стадии уровня съёмки — в главном процессе.

Ошибка стадии на одном кадре записывается как результат со статусом error и не
останавливает обработку остальных. Прерывание (Ctrl+C) сохраняет всё готовое: при
следующем запуске работа продолжится с того же места.
"""

import json
import os
import signal
import subprocess
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2

import photoranker
from photoranker.domain.photo import PhotoId, PhotoRecord, Shoot
from photoranker.pipeline.context import LocalPhotoContext, LocalShootContext
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import Role
from photoranker.pipeline.stage import PhotoStage, Resource, ShootStage
from photoranker.storage.catalog import Catalog, StoredArtifact, photo_scope, shoot_scope
from photoranker.storage.codec import Encoded, decode, encode

type Progress = Callable[[int, int], None]


class MissingArtifactError(RuntimeError):
    pass


def default_workers() -> int:
    """Половина логических ядер, но не больше 8: машина остаётся отзывчивой."""
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def code_version() -> str:
    """Версия пакета и коммит (с пометкой о незакоммиченных изменениях), если есть git."""
    version = photoranker.__version__
    src = Path(photoranker.__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "-C", str(src), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(src), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except OSError, subprocess.SubprocessError:
        return version
    return f"{version}+{commit}{'.dirty' if dirty else ''}"


@dataclass(frozen=True, slots=True)
class _PhotoTask:
    record: PhotoRecord
    path: str
    roles: tuple[str, ...]  # в порядке исполнения


@dataclass(frozen=True, slots=True)
class _StageResult:
    role: str
    status: Literal["ok", "error", "skipped"]
    payload: Encoded | None
    error: str | None
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class _TaskResult:
    photo: PhotoId
    results: tuple[_StageResult, ...]


@dataclass(slots=True)
class RunReport:
    run_id: int = 0
    computed: int = 0  # результатов посчитано в этом запуске
    cached: int = 0  # уже были в каталоге
    failed: int = 0  # стадия завершилась ошибкой
    skipped: int = 0  # не запускались: зависимость с ошибкой
    elapsed_s: float = 0.0
    failures: list[tuple[str, str, str]] = field(default_factory=list)  # (область, роль, ошибка)

    def as_json(self) -> str:
        return json.dumps(
            {
                "computed": self.computed,
                "cached": self.cached,
                "failed": self.failed,
                "skipped": self.skipped,
                "elapsed_s": round(self.elapsed_s, 3),
            }
        )


def _describe_error(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__)[-3:]
    where = " ← ".join(f"{Path(f.filename).name}:{f.lineno}" for f in reversed(frames))
    return f"{type(exc).__name__}: {exc} [{where}]"


def execute_photo_task(task: _PhotoTask, pipeline: Pipeline, catalog: Catalog) -> _TaskResult:
    """Посчитать роли одного кадра. Вызывается в рабочем процессе (или в главном при workers=0)."""
    scope = photo_scope(task.record.id)

    def load(role: Role[Any]) -> object:
        stored = catalog.artifact(scope, role.name, pipeline.fingerprint(role))
        if stored is None or stored.payload is None:
            raise MissingArtifactError(f"нет готового результата {role.name!r} для {scope}")
        return decode(role.output, stored.payload)

    ctx = LocalPhotoContext(task.record, Path(task.path), load)
    failed: set[str] = set()
    results: list[_StageResult] = []
    try:
        for name in task.roles:
            stage = pipeline.stage(name)
            assert isinstance(stage, PhotoStage)
            blocked = [dep.name for dep in stage.requires if dep.name in failed]
            if blocked:
                failed.add(name)
                results.append(
                    _StageResult(
                        name, "skipped", None, f"нет зависимостей: {', '.join(blocked)}", 0.0
                    )
                )
                continue
            started = time.perf_counter()
            try:
                value = stage.run(ctx)
                if not isinstance(value, stage.provides.output):
                    raise TypeError(
                        f"{stage.implementation} вернула {type(value).__name__}, "
                        f"ожидался {stage.provides.output.__name__}"
                    )
                payload = encode(value)
            except Exception as exc:  # ошибка на одном кадре не останавливает съёмку
                failed.add(name)
                results.append(
                    _StageResult(
                        name, "error", None, _describe_error(exc), time.perf_counter() - started
                    )
                )
                continue
            ctx.provide(stage.provides, value)
            results.append(_StageResult(name, "ok", payload, None, time.perf_counter() - started))
    finally:
        ctx.release()
    return _TaskResult(task.record.id, tuple(results))


_worker_state: tuple[Pipeline, Catalog] | None = None


def _worker_init(pipeline: Pipeline, catalog_path: str) -> None:
    # Ctrl+C обрабатывает главный процесс: он отменяет очередь, а начатые кадры дорабатываются
    # и сохраняются, а не теряются посередине.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(1)  # параллелизм — процессами; потоки OpenCV внутри только мешали бы
    global _worker_state
    _worker_state = (pipeline, Catalog(Path(catalog_path), readonly=True))


def _worker_run(task: _PhotoTask) -> _TaskResult:
    assert _worker_state is not None
    pipeline, catalog = _worker_state
    return execute_photo_task(task, pipeline, catalog)


class Runner:
    def __init__(self, catalog: Catalog, pipeline: Pipeline, *, workers: int | None = None) -> None:
        self.catalog = catalog
        self.pipeline = pipeline
        self.workers = default_workers() if workers is None else workers
        self.flush_every = 16  # результатов кадров на одну транзакцию записи

    def run(
        self,
        shoot: Shoot,
        roles: Sequence[Role[Any] | str] | None = None,
        *,
        force: bool = False,
        retry_failed: bool = False,
        progress: Progress | None = None,
    ) -> RunReport:
        stages = self.pipeline.closure(roles) if roles else self.pipeline.order
        photo_stages = [s for s in stages if isinstance(s, PhotoStage)]
        shoot_stages = [s for s in stages if isinstance(s, ShootStage)]
        if self.workers > 0 and any(s.resource is Resource.GPU for s in photo_stages):
            raise NotImplementedError(
                "GPU-стадии нельзя исполнять в пуле процессов: каждый процесс загрузил бы свои "
                "модели в видеопамять. Отдельный GPU-исполнитель появится вместе с первой "
                "такой стадией; пока запускайте их с workers=0."
            )

        report = RunReport()
        report.run_id = self.catalog.start_run(
            shoot.id, self.pipeline.describe(stages), code_version()
        )
        started = time.perf_counter()
        status: Literal["done", "failed", "interrupted"] = "failed"
        try:
            items = self.catalog.shoot_photos(shoot.id)
            tasks = self._plan(shoot, items, photo_stages, report, force, retry_failed)
            self._execute(tasks, report, progress)
            records = [rec for _, rec in items]
            for stage in shoot_stages:
                self._run_shoot_stage(stage, shoot, records, report, force, retry_failed)
            status = "done"
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        finally:
            report.elapsed_s = time.perf_counter() - started
            self.catalog.finish_run(report.run_id, status, report.as_json())
        return report

    def _plan(
        self,
        shoot: Shoot,
        items: Sequence[tuple[Any, PhotoRecord]],
        stages: Sequence[PhotoStage[Any]],
        report: RunReport,
        force: bool,
        retry_failed: bool,
    ) -> list[_PhotoTask]:
        scopes = [photo_scope(rec.id) for _, rec in items]
        cached = {
            s.provides.name: self.catalog.artifact_statuses(
                s.provides.name, self.pipeline.fingerprint(s.provides), scopes
            )
            for s in stages
        }
        tasks = []
        for (loc, rec), scope in zip(items, scopes, strict=True):
            state: dict[str, str] = {}  # роль → ok | error | todo
            todo: list[str] = []
            for s in stages:
                name = s.provides.name
                if any(state.get(dep.name) == "error" for dep in s.requires):
                    state[name] = "error"
                    report.skipped += 1
                    continue
                have = cached[name].get(scope)
                if force or have is None or (have == "error" and retry_failed):
                    state[name] = "todo"
                    todo.append(name)
                else:
                    state[name] = have
                    report.cached += 1
            if todo:
                tasks.append(_PhotoTask(rec, str(shoot.root / loc.rel_path), tuple(todo)))
        return tasks

    def _execute(
        self, tasks: list[_PhotoTask], report: RunReport, progress: Progress | None
    ) -> None:
        if not tasks:
            return
        pending: list[_TaskResult] = []
        done = 0

        def collect(result: _TaskResult) -> None:
            nonlocal done
            pending.append(result)
            done += 1
            if len(pending) >= self.flush_every:
                self._store(pending, report)
                pending.clear()
            if progress is not None:
                progress(done, len(tasks))

        try:
            if self.workers == 0:
                for task in tasks:
                    collect(execute_photo_task(task, self.pipeline, self.catalog))
            else:
                self._execute_pool(tasks, collect)
        finally:
            self._store(pending, report)

    def _execute_pool(
        self, tasks: list[_PhotoTask], collect: Callable[[_TaskResult], None]
    ) -> None:
        window = 2 * self.workers
        queue = iter(tasks)
        with ProcessPoolExecutor(
            max_workers=self.workers,
            initializer=_worker_init,
            initargs=(self.pipeline, str(self.catalog.path)),
        ) as pool:
            running: set[Future[_TaskResult]] = set()
            try:
                for task in queue:
                    running.add(pool.submit(_worker_run, task))
                    if len(running) >= window:
                        finished, running = wait(running, return_when=FIRST_COMPLETED)
                        for fut in finished:
                            collect(fut.result())
                while running:
                    finished, running = wait(running, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        collect(fut.result())
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                for fut in running:
                    if fut.done() and not fut.cancelled() and fut.exception() is None:
                        collect(fut.result())
                raise

    def _store(self, results: Sequence[_TaskResult], report: RunReport) -> None:
        artifacts = []
        for task_result in results:
            scope = photo_scope(task_result.photo)
            for r in task_result.results:
                if r.status == "skipped":
                    report.skipped += 1
                    continue
                stage = self.pipeline.stage(r.role)
                artifacts.append(
                    StoredArtifact(
                        scope,
                        r.role,
                        self.pipeline.fingerprint(r.role),
                        stage.implementation,
                        r.status,
                        r.payload,
                        r.error,
                        r.elapsed_s,
                    )
                )
                if r.status == "ok":
                    report.computed += 1
                else:
                    report.failed += 1
                    report.failures.append((scope, r.role, r.error or ""))
        if artifacts:
            self.catalog.put_artifacts(artifacts)

    def _run_shoot_stage(
        self,
        stage: ShootStage[Any],
        shoot: Shoot,
        records: Sequence[PhotoRecord],
        report: RunReport,
        force: bool,
        retry_failed: bool,
    ) -> None:
        scope = shoot_scope(shoot.id)
        name = stage.provides.name
        fingerprint = self.pipeline.fingerprint(name)
        have = self.catalog.artifact_statuses(name, fingerprint, [scope]).get(scope)
        if not force and (have == "ok" or (have == "error" and not retry_failed)):
            report.cached += 1
            return

        def photo_loader(role: Role[Any], photo: PhotoId) -> object | None:
            stored = self.catalog.artifact(
                photo_scope(photo), role.name, self.pipeline.fingerprint(role)
            )
            return (
                None
                if stored is None or stored.payload is None
                else decode(role.output, stored.payload)
            )

        def shoot_loader(role: Role[Any]) -> object:
            stored = self.catalog.artifact(scope, role.name, self.pipeline.fingerprint(role))
            if stored is None or stored.payload is None:
                raise MissingArtifactError(f"нет готового результата {role.name!r} для съёмки")
            return decode(role.output, stored.payload)

        ctx = LocalShootContext(shoot, records, photo_loader, shoot_loader)
        started = time.perf_counter()
        try:
            value = stage.run(ctx)
            payload: Encoded | None = encode(value)
            status: Literal["ok", "error"] = "ok"
            error = None
        except Exception as exc:
            payload, status, error = None, "error", _describe_error(exc)
        self.catalog.put_artifacts(
            [
                StoredArtifact(
                    scope,
                    name,
                    fingerprint,
                    stage.implementation,
                    status,
                    payload,
                    error,
                    time.perf_counter() - started,
                )
            ]
        )
        if status == "ok":
            report.computed += 1
        else:
            report.failed += 1
            report.failures.append((scope, name, error or ""))
