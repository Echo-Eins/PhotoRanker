"""Исполнитель конвейера над съёмкой.

Покадровые стадии делятся на волны: стадия, которой нужен результат стадии с другим
ресурсом (CPU ↔ модели), идёт в следующую волну, остальные — в волну своих зависимостей.
Внутри волны CPU-стадии исполняет пул процессов, а модельные — исполнитель моделей
(photoranker.pipeline.models) в отдельном потоке, одновременно: карта резкости и
детекция друг от друга не зависят и считаются параллельно. Между волнами — барьер:
следующая волна берёт готовые результаты из каталога.

Для каждой волны:
1. План: какие роли каждого кадра ещё не посчитаны с текущим отпечатком. Посчитанное
   не повторяется; результат с ошибкой не повторяется без retry_failed (битый файл не
   исправится сам); стадия, у которой зависимость завершилась ошибкой, пропускается.
2. CPU-задача = кадр со всеми его недостающими CPU-ролями волны, чтобы изображение
   декодировалось один раз; задачи идут в пул окном ограниченного размера. Рабочие
   процессы читают каталог только для чтения; пишет главный процесс, пачками.
3. Модельные роли — пачками через процесс моделей (модели загружаются один раз).
После всех волн — стадии уровня съёмки, в главном процессе.

Ошибка стадии на одном кадре записывается как результат со статусом error и не
останавливает обработку остальных. Прерывание (Ctrl+C) сохраняет всё готовое: при
следующем запуске работа продолжится с того же места.
"""

import hashlib
import json
import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2

import photoranker
from photoranker.domain.photo import PhotoId, PhotoRecord, Shoot
from photoranker.pipeline.context import LocalPhotoContext, LocalShootContext
from photoranker.pipeline.models import ModelExecutor, ModelRuntime, ModelsUnavailableError
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import Role, Scope
from photoranker.pipeline.stage import PhotoStage, Resource, ShootStage
from photoranker.pipeline.tasks import (
    MissingArtifactError,
    PhotoTask,
    StageResult,
    TaskResult,
    artifact_loader,
    describe_error,
)
from photoranker.storage.catalog import Catalog, StoredArtifact, photo_scope, shoot_scope
from photoranker.storage.codec import Encoded, decode, encode

type Progress = Callable[[int, int], None]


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


class RunCancelled(Exception):
    """Запуск остановлен по запросу (Runner.run(cancel=…)): посчитанное сохранено, повторный
    запуск продолжит с того же места."""


@dataclass(slots=True)
class RunReport:
    run_id: int = 0
    computed: int = 0  # результатов посчитано в этом запуске
    cached: int = 0  # уже были в каталоге
    failed: int = 0  # стадия завершилась ошибкой
    skipped: int = 0  # не запускались: зависимость с ошибкой
    elapsed_s: float = 0.0
    model_device: str | None = None
    failures: list[tuple[str, str, str]] = field(default_factory=list)  # (область, роль, ошибка)

    def as_json(self) -> str:
        return json.dumps(
            {
                "computed": self.computed,
                "cached": self.cached,
                "failed": self.failed,
                "skipped": self.skipped,
                "elapsed_s": round(self.elapsed_s, 3),
                "model_device": self.model_device,
            }
        )


def assign_waves(stages: Sequence[PhotoStage[Any]]) -> dict[str, int]:
    """Номер волны каждой покадровой роли: смена ресурса между зависимостями — новая волна.
    stages — в порядке исполнения (зависимости раньше)."""
    by_name = {s.provides.name: s for s in stages}
    waves: dict[str, int] = {}
    for stage in stages:
        wave = 0
        for dep in stage.requires:
            upstream = by_name.get(dep.name)
            if upstream is None:
                continue
            step = 0 if upstream.resource is stage.resource else 1
            wave = max(wave, waves[dep.name] + step)
        waves[stage.provides.name] = wave
    return waves


def execute_photo_task(task: PhotoTask, pipeline: Pipeline, catalog: Catalog) -> TaskResult:
    """Посчитать CPU-роли одного кадра — в рабочем процессе (или в главном при workers=0)."""
    ctx = LocalPhotoContext(
        task.record, Path(task.path), artifact_loader(catalog, pipeline, task.record)
    )
    failed: set[str] = set()
    results: list[StageResult] = []
    try:
        for name in task.roles:
            stage = pipeline.stage(name)
            assert isinstance(stage, PhotoStage)
            blocked = [dep.name for dep in stage.requires if dep.name in failed]
            if blocked:
                failed.add(name)
                message = f"нет зависимостей: {', '.join(blocked)}"
                results.append(StageResult(name, "skipped", None, message, 0.0))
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
                elapsed = time.perf_counter() - started
                results.append(StageResult(name, "error", None, describe_error(exc), elapsed))
                continue
            ctx.provide(stage.provides, value)
            results.append(StageResult(name, "ok", payload, None, time.perf_counter() - started))
    finally:
        ctx.release()
    return TaskResult(task.record.id, tuple(results))


_worker_state: tuple[Pipeline, Catalog] | None = None


def _worker_init(pipeline: Pipeline, catalog_path: str) -> None:
    # Ctrl+C обрабатывает главный процесс: он отменяет очередь, а начатые кадры дорабатываются
    # и сохраняются, а не теряются посередине.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(1)  # параллелизм — процессами; потоки OpenCV внутри только мешали бы
    global _worker_state
    _worker_state = (pipeline, Catalog(Path(catalog_path), readonly=True))


def _worker_run(task: PhotoTask) -> TaskResult:
    assert _worker_state is not None
    pipeline, catalog = _worker_state
    return execute_photo_task(task, pipeline, catalog)


class Runner:
    def __init__(
        self,
        catalog: Catalog,
        pipeline: Pipeline,
        *,
        workers: int | None = None,
        models: ModelRuntime | None = None,
        keep_models: bool = False,
    ) -> None:
        """keep_models — не закрывать процесс моделей после run: сервер считает загружаемые
        кадры порциями, и запуск моделей (секунды) не должен ложиться на каждую порцию.
        Тогда процесс закрывает close()."""
        self.catalog = catalog
        self.pipeline = pipeline
        self.workers = default_workers() if workers is None else workers
        self.models = models
        self.keep_models = keep_models
        self.flush_every = 16  # результатов кадров на одну транзакцию записи
        self._executor: ModelExecutor | None = None

    def close(self) -> None:
        if self._executor is not None:
            self._executor.close()
            self._executor = None

    def __enter__(self) -> Runner:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def run(
        self,
        shoot: Shoot,
        roles: Sequence[Role[Any] | str] | None = None,
        *,
        force: bool = False,
        retry_failed: bool = False,
        progress: Progress | None = None,
        cancel: threading.Event | None = None,
    ) -> RunReport:
        """cancel — событие остановки: проверяется после каждого кадра; тогда run
        поднимает RunCancelled, а запуск в каталоге отмечается прерванным."""
        stages = self.pipeline.closure(roles) if roles else self.pipeline.order
        photo_stages = [s for s in stages if isinstance(s, PhotoStage)]
        shoot_stages = [s for s in stages if isinstance(s, ShootStage)]
        if any(s.resource is Resource.GPU for s in photo_stages) and self.models is None:
            raise ModelsUnavailableError(
                "в конвейере есть модельные стадии, но среда моделей не задана "
                "(см. docs/MODELS.md или выберите роли без моделей)"
            )
        waves = assign_waves(photo_stages)

        report = RunReport()
        report.run_id = self.catalog.start_run(
            shoot.id, self.pipeline.describe(stages), code_version()
        )
        started = time.perf_counter()
        status: Literal["done", "failed", "interrupted"] = "failed"
        try:
            items = self.catalog.shoot_photos(shoot.id)
            total = sum(
                len(t.roles)
                for t in self._plan(shoot, items, photo_stages, None, force, retry_failed, None)
            )
            done = [0]
            stopping = [False]

            def tick(result: TaskResult) -> None:
                done[0] += len(result.results)
                if progress is not None:
                    progress(min(done[0], total), total)
                # Один раз: при остановке пул отдаёт уже готовые кадры через этот же путь,
                # и они должны сохраниться, а не оборвать сохранение повторной остановкой.
                if cancel is not None and cancel.is_set() and not stopping[0]:
                    stopping[0] = True
                    raise RunCancelled()

            for wave in sorted(set(waves.values())):
                if cancel is not None and cancel.is_set():
                    raise RunCancelled()
                emit = {name for name, w in waves.items() if w == wave}
                tasks = self._plan(shoot, items, photo_stages, report, force, retry_failed, emit)
                self._execute_wave(tasks, report, tick)
            records = [rec for _, rec in items]
            for stage in shoot_stages:
                self._run_shoot_stage(stage, shoot, records, report, force, retry_failed)
            status = "done"
        except KeyboardInterrupt, RunCancelled:
            status = "interrupted"
            raise
        finally:
            if self._executor is not None:
                report.model_device = self._executor.device
                if not self.keep_models or status != "done":
                    self.close()  # после сбоя процесс моделей поднимется заново
                else:
                    self._executor.stop.clear()
            report.elapsed_s = time.perf_counter() - started
            self.catalog.finish_run(report.run_id, status, report.as_json())
        return report

    def _plan(
        self,
        shoot: Shoot,
        items: Sequence[tuple[Any, PhotoRecord]],
        stages: Sequence[PhotoStage[Any]],
        report: RunReport | None,
        force: bool,
        retry_failed: bool,
        emit: set[str] | None,
    ) -> list[PhotoTask]:
        """Задачи на роли из emit (None — все). Состояние остальных ролей — по каталогу:
        от него зависит, не заблокирована ли роль ошибкой зависимости."""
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
                counted = report is not None and (emit is None or name in emit)
                if any(state.get(dep.name) == "error" for dep in s.requires):
                    state[name] = "error"
                    if counted:
                        report.skipped += 1  # type: ignore[union-attr]
                    continue
                have = cached[name].get(scope)
                if force or have is None or (have == "error" and retry_failed):
                    state[name] = "todo"
                    if emit is None or name in emit:
                        todo.append(name)
                else:
                    state[name] = have
                    if counted:
                        report.cached += 1  # type: ignore[union-attr]
            if todo:
                tasks.append(PhotoTask(rec, str(shoot.root / loc.rel_path), tuple(todo)))
        return tasks

    def _split(self, tasks: list[PhotoTask]) -> tuple[list[PhotoTask], list[PhotoTask]]:
        cpu, gpu = [], []
        for task in tasks:
            mine = [r for r in task.roles if self.pipeline.stage(r).resource is Resource.CPU]
            theirs = [r for r in task.roles if r not in mine]
            if mine:
                cpu.append(PhotoTask(task.record, task.path, tuple(mine)))
            if theirs:
                gpu.append(PhotoTask(task.record, task.path, tuple(theirs)))
        return cpu, gpu

    def _execute_wave(
        self, tasks: list[PhotoTask], report: RunReport, tick: Callable[[TaskResult], None]
    ) -> None:
        if not tasks:
            return
        cpu_tasks, gpu_tasks = self._split(tasks)
        pending: list[TaskResult] = []

        def collect(result: TaskResult) -> None:
            pending.append(result)
            if len(pending) >= self.flush_every:
                self._store(pending, report)
                pending.clear()
            tick(result)

        model_results: queue.Queue[tuple[str, object]] = queue.Queue()
        thread = None
        if gpu_tasks:
            if self._executor is None:
                assert self.models is not None
                self._executor = ModelExecutor(self.models, self.pipeline, self.catalog.path)
            executor = self._executor

            def run_models() -> None:
                try:
                    for result in executor.execute(gpu_tasks):
                        model_results.put(("result", result))
                except BaseException as exc:
                    model_results.put(("error", exc))
                finally:
                    model_results.put(("done", None))

            thread = threading.Thread(target=run_models, name="models", daemon=True)
            thread.start()

        models_done = thread is None

        def drain(block: bool = False) -> None:
            nonlocal models_done
            while not models_done:
                try:
                    kind, value = (
                        model_results.get(timeout=0.05) if block else model_results.get_nowait()
                    )
                except queue.Empty:
                    return
                if kind == "result":
                    collect(value)  # type: ignore[arg-type]
                elif kind == "error":
                    raise value  # type: ignore[misc]
                else:
                    models_done = True

        try:
            if cpu_tasks:
                if self.workers == 0:
                    for task in cpu_tasks:
                        collect(execute_photo_task(task, self.pipeline, self.catalog))
                        drain()
                else:
                    self._execute_pool(cpu_tasks, collect, drain)
            while not models_done:
                drain(block=True)
        except BaseException:
            if self._executor is not None:
                self._executor.stop.set()
            if thread is not None:
                thread.join(timeout=30)
            raise
        finally:
            self._store(pending, report)

    def _execute_pool(
        self,
        tasks: list[PhotoTask],
        collect: Callable[[TaskResult], None],
        drain: Callable[[], None],
    ) -> None:
        window = 2 * self.workers
        queue_iter = iter(tasks)
        with ProcessPoolExecutor(
            max_workers=self.workers,
            initializer=_worker_init,
            initargs=(self.pipeline, str(self.catalog.path)),
        ) as pool:
            running: set[Future[TaskResult]] = set()
            try:
                exhausted = False
                while running or not exhausted:
                    while not exhausted and len(running) < window:
                        task = next(queue_iter, None)
                        if task is None:
                            exhausted = True
                        else:
                            running.add(pool.submit(_worker_run, task))
                    if running:
                        finished, running = wait(running, timeout=0.05, return_when=FIRST_COMPLETED)
                        for fut in finished:
                            collect(fut.result())
                    drain()
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                for fut in running:
                    if fut.done() and not fut.cancelled() and fut.exception() is None:
                        collect(fut.result())
                raise

    def _store(self, results: Sequence[TaskResult], report: RunReport) -> None:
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
        inputs = self._shoot_inputs(stage, shoot, records)
        stored = self.catalog.artifact(scope, name, fingerprint)
        if (
            not force
            and stored is not None
            and stored.inputs == inputs  # тот же состав съёмки и те же входы
            and (stored.status == "ok" or not retry_failed)
        ):
            report.cached += 1
            return

        def photo_loader(role: Role[Any], photo: PhotoId) -> object | None:
            stored = self.catalog.artifact(
                photo_scope(photo), role.name, self.pipeline.fingerprint(role)
            )
            if stored is None or stored.payload is None:
                return None
            value: object = decode(role.output, stored.payload)
            return value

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
            payload, status, error = None, "error", describe_error(exc)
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
                    inputs=inputs,
                )
            ]
        )
        if status == "ok":
            report.computed += 1
        else:
            report.failed += 1
            report.failures.append((scope, name, error or ""))

    def _shoot_inputs(
        self, stage: ShootStage[Any], shoot: Shoot, records: Sequence[PhotoRecord]
    ) -> str:
        """Подпись входов результата уровня съёмки: какие кадры и когда записаны их
        результаты, нужные стадии. Импорт новых файлов или пересчёт кадров меняют её — и
        результат съёмки считается заново, хотя отпечаток конвейера тот же."""
        h = hashlib.sha256()
        for rec in sorted(records, key=lambda r: r.id):
            h.update(rec.id.encode())
        for role in stage.requires:
            fp = self.pipeline.fingerprint(role)
            if role.scope is Scope.PHOTO:
                arts = self.catalog.shoot_artifacts(shoot.id, role.name, fp, payload=False)
                for pid in sorted(arts):
                    h.update(
                        f"{role.name}|{pid}|{arts[pid].status}|{arts[pid].created_at}".encode()
                    )
            else:
                a = self.catalog.artifact(shoot_scope(shoot.id), role.name, fp)
                h.update(f"{role.name}|{None if a is None else a.created_at}".encode())
        return h.hexdigest()


__all__ = [
    "RunReport",
    "Runner",
    "assign_waves",
    "code_version",
    "default_workers",
    "execute_photo_task",
]
