"""Исполнитель конвейера над съёмкой.

Покадровые стадии идут потоком: роль кадра уходит в работу, как только посчитаны её
зависимости, — без барьеров между «волнами». Ресурсов два, и они работают одновременно:
- пул процессов (CPU): задача — кадр со всеми его готовыми CPU-ролями и теми, что от них
  зависят внутри той же задачи, чтобы изображение декодировалось один раз;
- исполнитель моделей (photoranker.pipeline.models) в отдельном потоке: модели и ядра на
  видеокарте пачками из очереди задач (GpuInbox).
Где идёт стадия с двумя исполнениями (карта резкости, детектор лиц) и сколько процессов
запускать, решает план (photoranker.pipeline.scheduler): по умолчанию — место стадии по
умолчанию (resource) и default_workers(), с auto=True — аппаратный планировщик по ценам стадий
этой машины.

Ход:
1. Состояние ролей каждого кадра — по каталогу: посчитанное с текущим отпечатком не
   повторяется; результат с ошибкой не повторяется без retry_failed (битый файл не исправится
   сам); роль, у которой зависимость завершилась ошибкой, пропускается.
2. Готовые роли кадра уходят в пул или в очередь моделей. Продолжение начатого кадра идёт
   раньше нового: кадры заканчиваются по порядку съёмки и не держат память. Результаты
   зависимостей, посчитанные в этом запуске, едут с задачей (PhotoTask.inputs) — ждать записи
   в каталог не нужно; рабочие процессы читают каталог только для чтения, пишет главный
   процесс, пачками.
3. Временный сбой (нехватка видеопамяти) в каталог не пишется: роль остаётся не посчитанной,
   а зависящие от неё стадии ждут следующего анализа.
После всех кадров — стадии уровня съёмки, в главном процессе; затем цены стадий этого запуска
идут в каталог (stage_costs) — по ним планировщик решает в следующий раз.

Ошибка стадии на одном кадре записывается как результат со статусом error и не
останавливает обработку остальных. Упавший или зависший процесс пула не валит анализ:
подозреваемые кадры считаются по одному в отдельном процессе, и виновник получает ошибку.
Прерывание (Ctrl+C, cancel) сохраняет всё готовое: при следующем запуске работа продолжится с
того же места.
"""

import contextlib
import functools
import hashlib
import heapq
import itertools
import json
import os
import queue
import signal
import statistics
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2

import photoranker
from photoranker.domain.edits import Edit
from photoranker.domain.photo import PhotoId, PhotoRecord, Shoot
from photoranker.pipeline import scheduler
from photoranker.pipeline.context import LocalPhotoContext, LocalShootContext
from photoranker.pipeline.limits import limit_memory, watch_parent
from photoranker.pipeline.models import (
    GpuInbox,
    ModelExecutor,
    ModelRuntime,
    ModelsUnavailableError,
    gpu_capable,
)
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import Role, Scope
from photoranker.pipeline.scheduler import Plan
from photoranker.pipeline.stage import PhotoStage, Resource, ShootStage, resources_of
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


@functools.cache
def code_version() -> str:
    """Версия пакета и коммит (с пометкой о незакоммиченных изменениях), если есть git. Один
    раз за процесс: /health и каждый запуск анализа не запускают git заново."""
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
    skipped: int = 0  # не запускались: зависимость с ошибкой или отложена
    deferred: int = 0  # временный сбой (нехватка видеопамяти): посчитается в следующий раз
    elapsed_s: float = 0.0
    model_device: str | None = None
    failures: list[tuple[str, str, str]] = field(default_factory=list)  # (область, роль, ошибка)
    plan: dict[str, Any] | None = None  # где шли стадии и сколько процессов (scheduler.Plan)

    def as_json(self) -> str:
        return json.dumps(
            {
                "computed": self.computed,
                "cached": self.cached,
                "failed": self.failed,
                "skipped": self.skipped,
                "deferred": self.deferred,
                "elapsed_s": round(self.elapsed_s, 3),
                "model_device": self.model_device,
                "plan": self.plan,
            },
            ensure_ascii=False,
        )


def assign_waves(
    stages: Sequence[PhotoStage[Any]],
    resource_of: Callable[[PhotoStage[Any]], Resource] = lambda s: s.resource,
) -> dict[str, int]:
    """Номер «этапа» каждой покадровой роли: смена ресурса между зависимостями — следующий
    этап. Исполнитель идёт потоком, без барьеров; этапы — для хода в интерфейсе. stages —
    в порядке исполнения (зависимости раньше)."""
    by_name = {s.provides.name: s for s in stages}
    waves: dict[str, int] = {}
    for stage in stages:
        wave = 0
        for dep in stage.requires:
            upstream = by_name.get(dep.name)
            if upstream is None:
                continue
            step = 0 if resource_of(upstream) is resource_of(stage) else 1
            wave = max(wave, waves[dep.name] + step)
        waves[stage.provides.name] = wave
    return waves


def execute_photo_task(task: PhotoTask, pipeline: Pipeline, catalog: Catalog) -> TaskResult:
    """Посчитать CPU-роли одного кадра — в рабочем процессе (или в главном при workers=0)."""
    ctx = LocalPhotoContext(
        task.record, Path(task.path), artifact_loader(catalog, pipeline, task.record, task.inputs)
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
                payload = encode(value, stage.provides.half)
            except Exception as exc:  # ошибка на одном кадре не останавливает съёмку
                failed.add(name)
                elapsed = time.perf_counter() - started
                results.append(StageResult(name, "error", None, describe_error(exc), elapsed))
                continue
            ctx.provide(stage.provides, value)
            elapsed = time.perf_counter() - started
            results.append(StageResult(name, "ok", payload, None, elapsed, "cpu"))
    finally:
        ctx.release()
    return TaskResult(task.record.id, tuple(results))


_worker_state: tuple[Pipeline, Catalog] | None = None


def _worker_init(
    pipeline: Pipeline,
    catalog_path: str,
    memory_limit: int | None = None,
    main: int | None = None,
) -> None:
    # Ctrl+C обрабатывает главный процесс: он отменяет очередь, а начатые кадры дорабатываются
    # и сохраняются, а не теряются посередине.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    limit_memory(memory_limit)
    cv2.setNumThreads(1)  # параллелизм — процессами; потоки OpenCV внутри только мешали бы
    scheduler.lower_priority()  # компьютер отзывчив, пока идёт анализ
    watch_parent(main)
    global _worker_state
    _worker_state = (pipeline, Catalog(Path(catalog_path), readonly=True))


class WorkersBrokenError(RuntimeError):
    """Рабочие процессы анализа не запускаются вовсе — сбой среды, а не кадра."""


def _worker_ping() -> int:
    return os.getpid()


def _succeeded(fut: Future[TaskResult]) -> bool:
    return fut.done() and not fut.cancelled() and fut.exception() is None


def _worker_run(task: PhotoTask) -> TaskResult:
    assert _worker_state is not None
    pipeline, catalog = _worker_state
    return execute_photo_task(task, pipeline, catalog)


# Состояние роли кадра в запуске.
OK, ERROR, TODO, RUNNING, BLOCKED, DEFERRED = (
    "ok",
    "error",
    "todo",
    "running",
    "blocked",
    "deferred",
)


@dataclass(slots=True)
class _Frame:
    """Кадр в запуске: что с каждой его ролью и результаты этого запуска для зависимых задач."""

    order: int  # по времени съёмки
    record: PhotoRecord
    path: str
    state: dict[str, str]
    fresh: dict[str, Encoded] = field(default_factory=dict)
    started: bool = False  # хотя бы одна задача кадра ушла в работу
    megapixels: float = 0.0

    def finished(self) -> bool:
        return all(s not in (TODO, RUNNING) for s in self.state.values())


class Runner:
    def __init__(
        self,
        catalog: Catalog,
        pipeline: Pipeline,
        *,
        workers: int | None = None,
        models: ModelRuntime | None = None,
        keep_models: bool = False,
        memory_limit: int | None = None,
        task_timeout_s: float | None = None,
        relieve_memory: Callable[[], bool] | None = None,
        auto: bool = False,
        placement: Mapping[str, Resource] | None = None,
    ) -> None:
        """keep_models — не закрывать процесс моделей после run: сервер считает загружаемые
        кадры порциями, и запуск моделей (секунды) не должен ложиться на каждую порцию.
        Тогда процесс закрывает close().

        memory_limit — предел адресного пространства рабочего процесса сверх его библиотек
        (RLIMIT_AS, pipeline.limits);
        task_timeout_s — сколько пул может не отдавать ни одного кадра, прежде чем зависший
        процесс убивается. Упавший или зависший процесс не валит анализ: подозреваемые кадры
        считаются по одному в отдельном процессе, и виновник получает ошибку в каталоге.

        relieve_memory — попросить других пользователей видеокарты её отпустить, когда
        модели не хватает памяти даже на один кадр (ModelExecutor).

        auto — место стадий с двумя исполнениями и число процессов выбирает аппаратный
        планировщик (pipeline.scheduler), если они не заданы явно (workers, placement);
        иначе — место по умолчанию у каждой стадии и default_workers()."""
        self.catalog = catalog
        self.pipeline = pipeline
        self.workers = workers
        self.models = models
        self.keep_models = keep_models
        self.memory_limit = memory_limit
        self.task_timeout_s = task_timeout_s
        self.relieve_memory = relieve_memory
        self.auto = auto
        self.placement = dict(placement or {})
        self.flush_every = 16  # результатов кадров на одну транзакцию записи
        # …но не реже раза в секунду: убитый посреди анализа процесс теряет не больше
        # секунды работы — остальное при следующем запуске берётся из каталога
        self.flush_interval_s = 1.0
        self._executor: ModelExecutor | None = None
        self._plan: Plan | None = None

    def close(self) -> None:
        if self._executor is not None:
            self._executor.close()
            self._executor = None

    def __enter__(self) -> Runner:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- план ----

    def _executor_for(self) -> ModelExecutor:
        if self._executor is None:
            assert self.models is not None
            self._executor = ModelExecutor(
                self.models, self.pipeline, self.catalog.path, self.relieve_memory
            )
        return self._executor

    def _make_plan(
        self,
        stages: Sequence[PhotoStage[Any]],
        records: Sequence[PhotoRecord],
        frames: Sequence[_Frame] = (),
    ) -> Plan:
        for role, where in self.placement.items():
            stage = self.pipeline.stage(role)
            if where not in resources_of(stage):
                raise ValueError(f"{stage.implementation} не исполняется на {where}")
        models = self.models is not None
        mps = [r.size.width * r.size.height / 1e6 for r in records] or [12.0]
        if not self.auto:
            placement = {
                s.provides.name: self.placement.get(s.provides.name, s.resource) for s in stages
            }
            workers = default_workers() if self.workers is None else self.workers
            return Plan(placement, workers, 0.0, 0.0, "место по умолчанию")
        gpu = None
        if models and any(gpu_capable(s) for s in stages):
            try:
                gpu = self._executor_for().worker.device()
            except Exception:  # процесс моделей не поднялся — ошибка придёт при загрузке модели
                gpu = None
        hw = scheduler.detect_hardware(gpu)
        measured = {
            (c.implementation, c.device): scheduler.StageCost(
                c.implementation, c.version, c.device, c.frames, c.seconds, c.megapixels
            )
            for c in self.catalog.stage_costs(hw.host)
        }
        costs = scheduler.Costs(measured, hw.gpu)
        todo = None
        if frames:  # посчитанное берётся из каталога: в нагрузку — только то, что нужно
            todo = {
                s.provides.name: sum(f.state[s.provides.name] == TODO for f in frames) / len(frames)
                for s in stages
            }
        return scheduler.make_plan(
            stages,
            hw,
            costs,
            megapixels=statistics.median(mps),
            max_megapixels=max(mps),
            workers=self.workers,
            placement=self.placement or None,
            models=models,
            todo=todo,
        )

    def _resource(self, stage: PhotoStage[Any]) -> Resource:
        assert self._plan is not None
        return self._plan.placement.get(stage.provides.name, stage.resource)

    # ---- запуск ----

    def run(
        self,
        shoot: Shoot,
        roles: Sequence[Role[Any] | str] | None = None,
        *,
        force: bool = False,
        retry_failed: bool = False,
        progress: Progress | None = None,
        cancel: threading.Event | None = None,
        on_wave: Callable[[int, int, list[str]], None] | None = None,
    ) -> RunReport:
        """cancel — событие остановки: проверяется после каждого кадра; тогда run
        поднимает RunCancelled, а запуск в каталоге отмечается прерванным. on_wave(номер,
        всего, роли) — перед каждым этапом: что сейчас считается (для хода в интерфейсе)."""
        stages = self.pipeline.closure(roles) if roles else self.pipeline.order
        photo_stages = [s for s in stages if isinstance(s, PhotoStage)]
        shoot_stages = [s for s in stages if isinstance(s, ShootStage)]
        report = RunReport()
        report.run_id = self.catalog.start_run(
            shoot.id, self.pipeline.describe(stages), code_version()
        )
        started = time.perf_counter()
        status: Literal["done", "failed", "interrupted"] = "failed"
        timings: list[tuple[str, int, str, float, float]] = []
        try:
            if cancel is not None and cancel.is_set():
                raise RunCancelled()
            items = self.catalog.shoot_photos(shoot.id)
            records = [rec for _, rec in items]
            frames = self._frames(shoot, items, photo_stages, report, force, retry_failed)
            self._plan = self._make_plan(photo_stages, records, frames)
            report.plan = self._plan.describe()
            # модели нужны, только если модельной стадии есть что считать: пересчёт оценки
            # поверх готовых результатов кадров идёт и без них
            if self.models is None and any(
                self._resource(s) is Resource.GPU
                and any(f.state.get(s.provides.name) == TODO for f in frames)
                for s in photo_stages
            ):
                raise ModelsUnavailableError(
                    "в конвейере есть модельные стадии, но среда моделей не задана "
                    "(см. docs/MODELS.md или выберите роли без моделей)"
                )
            planned = sum(s == TODO for f in frames for s in f.state.values())
            # ход — по всей съёмке (кадры × роли), а не по оставшемуся: после перезапуска или
            # догрузки кадров уже посчитанное — уже сделано, полоса не падает в ноль
            total = max(planned, len({rec.id for rec in records}) * len(photo_stages))
            if on_wave is not None and photo_stages:
                on_wave(1, 1, [s.provides.name for s in photo_stages])
            self._stream(
                frames, photo_stages, report, total - planned, total, progress, cancel, timings
            )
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
            self._record_costs(timings, report.model_device)
        return report

    def _record_costs(
        self, timings: list[tuple[str, int, str, float, float]], gpu: str | None
    ) -> None:
        """Цены стадий этого запуска — в каталог (stage_costs) для следующих планов."""
        if not timings:
            return
        try:
            host = scheduler.detect_hardware(gpu).host
            self.catalog.record_stage_costs(host, scheduler.costs_from_results(timings))
        except Exception:  # цены — подсказка планировщику, а не результат анализа
            return

    def _frames(
        self,
        shoot: Shoot,
        items: Sequence[tuple[Any, PhotoRecord]],
        stages: Sequence[PhotoStage[Any]],
        report: RunReport,
        force: bool,
        retry_failed: bool,
    ) -> list[_Frame]:
        """Состояние ролей каждого кадра по каталогу."""
        scopes = [photo_scope(rec.id) for _, rec in items]
        cached = {
            s.provides.name: self.catalog.artifact_statuses(
                s.provides.name, self.pipeline.fingerprint(s.provides), scopes
            )
            for s in stages
        }
        frames = []
        for order, ((loc, rec), scope) in enumerate(zip(items, scopes, strict=True)):
            state: dict[str, str] = {}
            for s in stages:
                name = s.provides.name
                deps = [state.get(d.name) for d in s.requires if d.name in state]
                if any(d in (ERROR, BLOCKED) for d in deps):
                    state[name] = BLOCKED
                    report.skipped += 1
                    continue
                have = cached[name].get(scope)
                if force or have is None or (have == ERROR and retry_failed):
                    state[name] = TODO
                else:
                    state[name] = have
                    report.cached += 1
            mp = rec.size.width * rec.size.height / 1e6
            frames.append(_Frame(order, rec, str(shoot.root / loc.rel_path), state, megapixels=mp))
        return frames

    def _group(
        self, frame: _Frame, stages: Sequence[PhotoStage[Any]], where: Resource
    ) -> list[str]:
        """Готовые роли кадра на ресурсе where и зависящие от них там же — одной задачей."""
        group: list[str] = []
        for s in stages:
            name = s.provides.name
            if frame.state[name] != TODO or self._resource(s) is not where:
                continue
            deps = [d.name for d in s.requires if d.name in frame.state]
            if all(frame.state[d] == OK or d in group for d in deps):
                group.append(name)
        return group

    def _task(self, frame: _Frame, roles: list[str]) -> PhotoTask:
        needed = {d.name for r in roles for d in self.pipeline.stage(r).requires} - set(roles)
        inputs = tuple((n, frame.fresh[n]) for n in sorted(needed) if n in frame.fresh)
        for r in roles:
            frame.state[r] = RUNNING
        frame.started = True
        return PhotoTask(frame.record, frame.path, tuple(roles), inputs)

    def _propagate(
        self, frame: _Frame, stages: Sequence[PhotoStage[Any]], report: RunReport
    ) -> None:
        """Роли, у которых зависимость с ошибкой или отложена, уже не посчитаются в этом запуске."""
        for s in stages:
            name = s.provides.name
            if frame.state[name] != TODO:
                continue
            deps = [frame.state[d.name] for d in s.requires if d.name in frame.state]
            if any(d in (ERROR, BLOCKED) for d in deps):
                frame.state[name] = BLOCKED
                report.skipped += 1
            elif any(d == DEFERRED for d in deps):
                frame.state[name] = DEFERRED
                report.skipped += 1

    def _stream(
        self,
        frames: list[_Frame],
        stages: Sequence[PhotoStage[Any]],
        report: RunReport,
        done_before: int,
        total: int,
        progress: Progress | None,
        cancel: threading.Event | None,
        timings: list[tuple[str, int, str, float, float]],
    ) -> None:
        by_id = {f.record.id: f for f in frames}
        done = [done_before]
        pending: list[TaskResult] = []
        flushed = [time.monotonic()]
        stopping = [False]
        seq = itertools.count()
        cpu_queue: list[tuple[int, int, int, PhotoTask]] = []  # (новый кадр?, порядок, №, задача)
        gpu_running = 0
        dirty: set[int] = set(range(len(frames)))  # кадры, у которых могли появиться готовые роли
        gpu_roles = {s.provides.name for s in stages if self._resource(s) is Resource.GPU}
        # ролей видеокарты, которые ещё не ушли в работу и не отпали: 0 — новых задач не будет
        gpu_waiting = [
            sum(st == TODO for f in frames for r, st in f.state.items() if r in gpu_roles)
        ]

        def collect(result: TaskResult) -> None:
            frame = by_id[result.photo]
            before = sum(frame.state[r] == TODO for r in gpu_roles)
            for r in result.results:
                state = {"ok": OK, "error": ERROR, "skipped": BLOCKED, "deferred": DEFERRED}[
                    r.status
                ]
                frame.state[r.role] = state
                if r.status == "ok" and r.payload is not None:
                    frame.fresh[r.role] = r.payload
                    stage = self.pipeline.stage(r.role)
                    timings.append(
                        (
                            stage.implementation,
                            stage.version,
                            r.device or "cpu",
                            r.elapsed_s,
                            frame.megapixels,
                        )
                    )
            self._propagate(frame, stages, report)
            gpu_waiting[0] -= before - sum(frame.state[r] == TODO for r in gpu_roles)
            dirty.add(frame.order)
            if frame.finished():
                frame.fresh.clear()
            pending.append(result)
            now = time.monotonic()
            if len(pending) >= self.flush_every or now - flushed[0] >= self.flush_interval_s:
                self._store(pending, report)
                pending.clear()
                flushed[0] = now
            done[0] += len(result.results)
            if progress is not None:
                progress(min(done[0], total), total)
            # Один раз: при остановке пул отдаёт уже готовые кадры через этот же путь,
            # и они должны сохраниться, а не оборвать сохранение повторной остановкой.
            if cancel is not None and cancel.is_set() and not stopping[0]:
                stopping[0] = True
                raise RunCancelled()

        inbox: GpuInbox | None = None
        model_results: queue.Queue[tuple[str, object]] = queue.Queue()
        thread: threading.Thread | None = None

        def dispatch() -> None:
            """Готовые задачи изменившихся кадров — в очередь пула и в очередь моделей."""
            nonlocal inbox, thread, gpu_running
            for order in sorted(dirty):
                frame = frames[order]
                if frame.finished():
                    continue
                cpu = self._group(frame, stages, Resource.CPU)
                if cpu:
                    task = self._task(frame, cpu)
                    heapq.heappush(
                        cpu_queue, (0 if frame.started else 1, frame.order, next(seq), task)
                    )
                gpu = self._group(frame, stages, Resource.GPU)
                if gpu:
                    gpu_waiting[0] -= len(gpu)
                    task = self._task(frame, gpu)
                    if inbox is None:
                        inbox = GpuInbox()
                        thread = self._models_thread(inbox, model_results)
                    inbox.put(task)
                    gpu_running += 1
            dirty.clear()

        def drain(block: bool = False) -> bool:
            """Результаты моделей; True — что-то пришло."""
            nonlocal gpu_running, thread
            got = False
            while thread is not None:
                try:
                    kind, value = (
                        model_results.get(timeout=0.05) if block else model_results.get_nowait()
                    )
                except queue.Empty:
                    return got
                block = False
                if kind == "result":
                    gpu_running -= 1
                    collect(value)  # type: ignore[arg-type]
                    got = True
                elif kind == "error":
                    raise value  # type: ignore[misc]
                else:
                    thread = None
                    if gpu_running:  # иначе ждали бы эти кадры вечно
                        raise RuntimeError(
                            f"исполнитель моделей остановился, не отдав кадров: {gpu_running}"
                        )
            return got

        def close_inbox_if_idle() -> None:
            # Новых задач видеокарте не будет, если у кадров не осталось ролей на видеокарте,
            # которые ещё ждут: тогда очередь закрывается, и исполнитель не ждёт пачку зря.
            if inbox is not None and gpu_waiting[0] <= 0:
                inbox.close()

        try:
            dispatch()
            close_inbox_if_idle()
            if self.workers_for_run() == 0:
                while cpu_queue or gpu_running:
                    if cpu_queue:
                        task = heapq.heappop(cpu_queue)[3]
                        collect(execute_photo_task(task, self.pipeline, self.catalog))
                        drain()
                    else:
                        drain(block=True)
                    dispatch()
                    close_inbox_if_idle()
            else:
                self._pool_loop(
                    cpu_queue, collect, drain, dispatch, close_inbox_if_idle, lambda: gpu_running
                )
        except BaseException:
            if self._executor is not None:
                self._executor.stop.set()
            if inbox is not None:
                inbox.close()
            if thread is not None:
                thread.join(timeout=30)
            raise
        finally:
            self._store(pending, report)

    def _models_thread(
        self, inbox: GpuInbox, out: queue.Queue[tuple[str, object]]
    ) -> threading.Thread:
        """Поток исполнителя моделей: результаты кадров — в out, в конце — «done»."""
        executor = self._executor_for()

        def run_models() -> None:
            try:
                for result in executor.serve(inbox):
                    out.put(("result", result))
            except BaseException as exc:
                out.put(("error", exc))
            finally:
                out.put(("done", None))

        thread = threading.Thread(target=run_models, name="models", daemon=True)
        thread.start()
        return thread

    def workers_for_run(self) -> int:
        assert self._plan is not None
        return self._plan.workers

    # ---- пул процессов ----

    def _pool(self, workers: int) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=workers,
            initializer=_worker_init,
            initargs=(self.pipeline, str(self.catalog.path), self.memory_limit, os.getpid()),
        )

    def _pool_loop(
        self,
        cpu_queue: list[tuple[int, int, int, PhotoTask]],
        collect: Callable[[TaskResult], None],
        drain: Callable[..., bool],
        dispatch: Callable[[], None],
        close_inbox_if_idle: Callable[[], None],
        gpu_running: Callable[[], int],
    ) -> None:
        """Задачи — в пул окном 2 × workers. Пул сломался (процесс упал или завис) — задачи,
        бывшие в работе, идут в карантин: по одной, каждая в своём процессе; та, что роняет
        процесс и там, получает ошибку. Остальное — снова в общий пул."""
        workers = self.workers_for_run()
        window = 2 * workers
        pool = self._pool(workers)
        running: dict[Future[TaskResult], PhotoTask] = {}
        last_done = time.monotonic()
        try:
            while cpu_queue or running or gpu_running():
                while cpu_queue and len(running) < window:
                    if not running:  # пул простаивал (ждал видеокарту) — отсчёт зависания заново
                        last_done = time.monotonic()
                    task = heapq.heappop(cpu_queue)[3]
                    running[pool.submit(_worker_run, task)] = task
                broken = False
                if running:
                    finished, _ = wait(running, timeout=0.05, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        try:
                            result = fut.result()
                        except BrokenProcessPool:
                            broken = True
                            break
                        del running[fut]
                        collect(result)
                        last_done = time.monotonic()
                    timeout = self.task_timeout_s
                    if (
                        not broken
                        and not finished
                        and timeout
                        and time.monotonic() - last_done > timeout
                    ):
                        broken = True
                    drain()
                else:
                    drain(block=True)
                if broken:
                    suspects = self._broken(pool, running, collect)
                    running.clear()
                    self._check_workers()
                    for task in suspects:
                        collect(self._isolated(task))
                        drain()
                    pool = self._pool(workers)
                    last_done = time.monotonic()
                dispatch()
                close_inbox_if_idle()
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            for fut in running:
                if _succeeded(fut):
                    with contextlib.suppress(RunCancelled):
                        collect(fut.result())
            raise
        pool.shutdown(wait=True)

    def _check_workers(self) -> None:
        """Пустой вызов в свежем процессе. Не прошёл — дело не в кадрах, а в среде (процесс
        не импортирует модули, не открывает каталог): кадры нельзя помечать ошибкой — они бы
        больше не пересчитывались."""
        pool = self._pool(1)
        try:
            pool.submit(_worker_ping).result(timeout=120)
        except (BrokenProcessPool, FutureTimeout) as e:
            raise WorkersBrokenError(
                "рабочие процессы анализа не запускаются (импорт модулей, предел памяти?)"
            ) from e
        finally:
            with contextlib.suppress(ProcessLookupError, ValueError):
                pool.kill_workers()
            pool.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _broken(
        pool: ProcessPoolExecutor,
        running: dict[Future[TaskResult], PhotoTask],
        collect: Callable[[TaskResult], None],
    ) -> list[PhotoTask]:
        """Пул сломан: готовое — сохранить, бывшее в работе — в подозреваемые."""
        with contextlib.suppress(ProcessLookupError, ValueError):
            pool.kill_workers()
        pool.shutdown(wait=True, cancel_futures=True)
        suspects = []
        for fut, task in running.items():
            if _succeeded(fut):
                collect(fut.result())
            else:
                suspects.append(task)
        return suspects

    def _isolated(self, task: PhotoTask) -> TaskResult:
        """Одна задача в своём процессе: упала или зависла и здесь — значит, дело в кадре."""
        pool = self._pool(1)
        future = pool.submit(_worker_run, task)
        try:
            return future.result(timeout=self.task_timeout_s)
        except BrokenProcessPool:
            message = "рабочий процесс упал на этом кадре (декодер или предел памяти)"
        except FutureTimeout:
            message = f"кадр считается дольше {self.task_timeout_s:.0f} с — остановлен"
        finally:
            with contextlib.suppress(ProcessLookupError, ValueError):
                if not future.done():
                    pool.kill_workers()
            pool.shutdown(wait=True, cancel_futures=True)
        return TaskResult(
            task.record.id, tuple(StageResult(r, "error", None, message, 0.0) for r in task.roles)
        )

    def _store(self, results: Sequence[TaskResult], report: RunReport) -> None:
        artifacts = []
        for task_result in results:
            scope = photo_scope(task_result.photo)
            for r in task_result.results:
                if r.status == "skipped":
                    report.skipped += 1
                    continue
                if r.status == "deferred":
                    report.deferred += 1
                    report.failures.append((scope, r.role, r.error or ""))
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
                        device=r.device,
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

        def edits_loader(kind: str) -> Sequence[Edit]:
            return self.catalog.edits(scope, kind)

        ctx = LocalShootContext(shoot, records, photo_loader, shoot_loader, edits_loader)
        started = time.perf_counter()
        try:
            value = stage.run(ctx)
            payload: Encoded | None = encode(value, stage.provides.half)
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
                    device="cpu",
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
        if stage.uses_edits is not None:  # правки пользователя — тоже вход
            digest = self.catalog.edits_digest(shoot_scope(shoot.id), stage.uses_edits)
            h.update(f"edits|{stage.uses_edits}|{digest}".encode())
        return h.hexdigest()


__all__ = [
    "RunReport",
    "Runner",
    "assign_waves",
    "code_version",
    "default_workers",
    "execute_photo_task",
]
