"""Задания сервера в каталоге (docs/SERVER.md, раздел 5): очередь, исполнение по одному,
отмена, продолжение после перезапуска.

Задания идут по одному: анализ занимает видеокарту и все ядра, копирование — диск, вместе
они только мешали бы друг другу. Состояние — в каталоге, поэтому:
- сервер, убитый посреди задания, при следующем запуске вернёт его в очередь и доделает
  (анализ берёт посчитанное из каталога и продолжает с того же кадра);
- задание, поставленное другим процессом (командой photoranker), подхватывается опросом.
Прогресс пишется в каталог не чаще раза в секунду и сразу уходит событием.

Сообщение, ошибка и предупреждения задания пишутся по-русски (у потока заданий нет языка
запроса); на язык клиента их переводит `localized` при выдаче — в ответах API и в потоке
событий (docs/I18N.md).
"""

import json
import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from photoranker.i18n import stored, tr
from photoranker.pipeline.runner import RunCancelled
from photoranker.server.db import Database
from photoranker.storage.catalog import Catalog

log = logging.getLogger(__name__)
PROGRESS_STEP_S = 1.0
POLL_S = 1.0
RESUMED = "продолжение после перезапуска"  # сообщение задания, вернувшегося в очередь


class JobKind(StrEnum):
    INGEST = "ingest"  # импорт папки этого компьютера (режим «по пути»)
    ANALYZE = "analyze"  # анализ съёмки; пока открыт пакет загрузки — ждёт новых кадров
    ASSESS = "assess"  # пересчёт серий и оценки поверх готовых результатов кадров (без моделей)
    REFINE = "refine"  # спорные серии — выбор моделью VLM среди равноценных
    EXPORT = "export"  # копирование отобранного
    GC = "gc"  # очистка хранилища объектов
    GROUPS = "groups"  # пересчёт групп: библиотеки (места, сгустки, люди…) или событий съёмки
    ATLAS = "atlas"  # Атлас: раскладка «Сходство» (UMAP), миниатюры и их страницы


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


ACTIVE = (JobState.QUEUED, JobState.RUNNING)


class Cancelled(Exception):
    """Задание остановлено по запросу."""


@dataclass(frozen=True, slots=True)
class Job:
    id: int
    kind: JobKind
    shoot_id: str | None
    params: Mapping[str, Any]
    state: JobState
    done: int
    total: int
    message: str
    result: Mapping[str, Any] | None
    error: str | None
    cancel_requested: bool
    device_id: str | None
    created_at: str
    started_at: str | None
    finished_at: str | None

    def json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "shoot_id": self.shoot_id,
            "params": dict(self.params),
            "state": self.state.value,
            "done": self.done,
            "total": self.total,
            "message": self.message,
            "result": None if self.result is None else dict(self.result),
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "cancellable": self.kind is not JobKind.INGEST,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


def localized(data: Mapping[str, Any]) -> dict[str, Any]:
    """Задание (Job.json) на языке запроса: сообщение, ошибка и предупреждения результата
    сохранены по-русски — перевод по словарю и шаблонам (i18n.stored)."""
    out = dict(data)
    for key in ("message", "error"):
        if isinstance(out.get(key), str) and out[key]:
            out[key] = stored(out[key])
    result = out.get("result")
    if isinstance(result, dict) and isinstance(result.get("warnings"), list):
        out["result"] = {
            **result,
            "warnings": [stored(w) if isinstance(w, str) else w for w in result["warnings"]],
        }
    return out


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _job(r: Any) -> Job:
    return Job(
        r["id"],
        JobKind(r["kind"]),
        r["shoot_id"],
        json.loads(r["params"]),
        JobState(r["state"]),
        r["done"],
        r["total"],
        r["message"],
        None if r["result"] is None else json.loads(r["result"]),
        r["error"],
        bool(r["cancel_requested"]),
        r["device_id"],
        r["created_at"],
        r["started_at"],
        r["finished_at"],
    )


# --- хранилище -------------------------------------------------------------------


def submit(
    catalog: Catalog,
    kind: JobKind,
    shoot_id: str | None,
    params: Mapping[str, Any] | None = None,
    *,
    device_id: str | None = None,
    merge_running: bool = True,
) -> Job:
    """Поставить задание. Такое же уже в очереди или идёт (вид, съёмка, параметры) — вернуть:
    второй анализ той же съёмки ничего бы не добавил. merge_running=False — склеивать только
    с ожидающим: идущее могло уже пройти точку, где заметило бы новые кадры (загрузка)."""
    states = ("queued", "running") if merge_running else ("queued",)
    parameters = dict(params or {})
    if kind is JobKind.INGEST and "path" in parameters:
        parameters["path"] = str(Path(str(parameters["path"])).expanduser().resolve())
    with catalog.transaction() as conn:
        candidates = conn.execute(
            f"SELECT * FROM jobs WHERE kind = ? AND shoot_id IS ?"
            f" AND state IN ({','.join('?' * len(states))}) ORDER BY id",
            (kind.value, shoot_id, *states),
        ).fetchall()
        if kind is not JobKind.EXPORT:
            for same in candidates:
                if json.loads(same["params"]) == parameters:
                    return _job(same)
        cur = conn.execute(
            "INSERT INTO jobs (kind, shoot_id, params, state, device_id, created_at)"
            " VALUES (?, ?, ?, 'queued', ?, ?) RETURNING *",
            (kind.value, shoot_id, json.dumps(parameters), device_id, _now()),
        )
        return _job(cur.fetchone())


def get(catalog: Catalog, job_id: int) -> Job | None:
    row = catalog.fetch_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    return None if row is None else _job(row)


def recent(catalog: Catalog, limit: int = 50) -> list[Job]:
    """Действующие — все, завершённые — последние limit."""
    rows = catalog.fetch(
        "SELECT * FROM jobs WHERE state IN ('queued', 'running')"
        " UNION ALL SELECT * FROM (SELECT * FROM jobs WHERE state NOT IN ('queued', 'running')"
        " ORDER BY id DESC LIMIT ?) ORDER BY id DESC",
        (limit,),
    )
    return [_job(r) for r in rows]


def active(catalog: Catalog, kind: JobKind, shoot_id: str | None) -> Job | None:
    row = catalog.fetch_one(
        "SELECT * FROM jobs WHERE kind = ? AND shoot_id IS ? AND state IN ('queued', 'running')"
        " ORDER BY id LIMIT 1",
        (kind.value, shoot_id),
    )
    return None if row is None else _job(row)


def request_cancel(catalog: Catalog, job_id: int) -> Job:
    """В очереди — отменяется сразу; идущее — отметка, исполнитель увидит её между кадрами.
    Импорт не отменяется: он короткий, и каталог после него и так согласован."""
    with catalog.transaction() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(tr("нет задания {id}", id=job_id))
        job = _job(row)
        if job.kind is JobKind.INGEST:
            raise ValueError(tr("импорт не останавливается"))
        if job.state is JobState.QUEUED:
            conn.execute(
                "UPDATE jobs SET state = 'cancelled', finished_at = ? WHERE id = ?",
                (_now(), job_id),
            )
        elif job.state is JobState.RUNNING:
            conn.execute("UPDATE jobs SET cancel_requested = 1 WHERE id = ?", (job_id,))
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return _job(row)


def recover(catalog: Catalog) -> list[int]:
    """При запуске сервера: прерванные остановкой — снова в очередь; те, кого просили
    остановить, — отменены."""
    with catalog.transaction() as conn:
        rows = conn.execute("SELECT id, cancel_requested FROM jobs WHERE state = 'running'")
        ids = []
        for r in rows.fetchall():
            if r["cancel_requested"]:
                conn.execute(
                    "UPDATE jobs SET state = 'cancelled', finished_at = ? WHERE id = ?",
                    (_now(), r["id"]),
                )
            else:
                conn.execute(
                    "UPDATE jobs SET state = 'queued', started_at = NULL, message = ? WHERE id = ?",
                    (RESUMED, r["id"]),
                )
                ids.append(r["id"])
    return ids


def _claim(catalog: Catalog) -> Job | None:
    with catalog.transaction() as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE state = 'queued' ORDER BY id LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "UPDATE jobs SET state = 'running', started_at = ?, message = '' WHERE id = ?",
            (_now(), row["id"]),
        )
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()
    return _job(row)


def _finish(
    catalog: Catalog,
    job_id: int,
    state: JobState,
    *,
    result: Mapping[str, Any] | None = None,
    error: str | None = None,
) -> None:
    with catalog.transaction() as conn:
        conn.execute(
            "UPDATE jobs SET state = ?, result = ?, error = ?, finished_at = ? WHERE id = ?",
            (
                state.value,
                None if result is None else json.dumps(dict(result), ensure_ascii=False),
                error,
                _now(),
                job_id,
            ),
        )


# --- исполнение ------------------------------------------------------------------


class Notify(Protocol):
    def __call__(self, job: Job) -> None: ...


class JobContext:
    """То, что видит исполняемое задание: прогресс, сообщения, признак отмены."""

    def __init__(self, db: Database, job: Job, notify: Notify) -> None:
        self.job = job
        self._db = db
        self._notify = notify
        self._last = 0.0
        self._done = job.done
        self._total = job.total
        self._message = job.message
        self.cancel_event = threading.Event()

    @property
    def catalog(self) -> Catalog:
        return self._db.catalog()

    def cancelled(self) -> bool:
        if not self.cancel_event.is_set():
            row = self.catalog.fetch_one(
                "SELECT cancel_requested FROM jobs WHERE id = ?", (self.job.id,)
            )
            if row is not None and row[0]:
                self.cancel_event.set()
        return self.cancel_event.is_set()

    def check(self) -> None:
        if self.cancelled():
            raise Cancelled

    def progress(self, done: int, total: int) -> None:
        self._done, self._total = done, total
        self._flush(force=done == total)

    def say(self, message: str) -> None:
        self._message = message
        self._flush(force=True)

    def _flush(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last < PROGRESS_STEP_S:
            return
        self._last = now
        with self.catalog.transaction() as conn:
            conn.execute(
                "UPDATE jobs SET done = ?, total = ?, message = ? WHERE id = ?",
                (self._done, self._total, self._message, self.job.id),
            )
            row = conn.execute("SELECT cancel_requested FROM jobs WHERE id = ?", (self.job.id,))
            if row.fetchone()[0]:
                self.cancel_event.set()
        current = get(self.catalog, self.job.id)
        if current is not None:
            self._notify(current)


type Handler = Callable[[JobContext], Mapping[str, Any]]


class JobRunner:
    """Поток, исполняющий задания по одному. stop() просит текущее задание остановиться
    между кадрами (посчитанное сохранено) и ждёт его."""

    def __init__(
        self,
        db: Database,
        handlers: Mapping[JobKind, Handler],
        notify: Notify | None = None,
    ) -> None:
        self._db = db
        self._handlers = dict(handlers)
        self._notify: Notify = notify or (lambda job: None)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._current: JobContext | None = None
        self._thread = threading.Thread(target=self._loop, name="jobs", daemon=True)

    def start(self) -> JobRunner:
        recovered = recover(self._db.catalog())
        if recovered:
            log.info("задания %s продолжатся после перезапуска", recovered)
        self._thread.start()
        return self

    def wake(self) -> None:
        self._wake.set()

    def cancel_running(self, job_id: int) -> None:
        ctx = self._current
        if ctx is not None and ctx.job.id == job_id:
            ctx.cancel_event.set()

    def stop(self, timeout: float | None = 60.0) -> None:
        self._stop.set()
        ctx = self._current
        if ctx is not None:
            ctx.cancel_event.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise TimeoutError("задание ещё выполняется; каталог нельзя закрывать")  # i18n: нет

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = _claim(self._db.catalog())
            if job is None:
                self._wake.wait(POLL_S)
                self._wake.clear()
                continue
            self._run(job)

    def _run(self, job: Job) -> None:
        catalog = self._db.catalog()
        ctx = JobContext(self._db, job, self._notify)
        self._current = ctx
        if self._stop.is_set():
            ctx.cancel_event.set()
        self._notify(job)
        handler = self._handlers.get(job.kind)
        try:
            if handler is None:
                raise RuntimeError(tr("нет исполнителя заданий {kind}", kind=job.kind))
            result = handler(ctx)  # прерванное задание поднимает Cancelled, а не возвращается
            requested = _cancel_requested(catalog, job.id)
            _finish(
                catalog, job.id, JobState.CANCELLED if requested else JobState.DONE, result=result
            )
        except Cancelled, RunCancelled:
            if self._stop.is_set() and not _cancel_requested(catalog, job.id):
                return  # остановка сервера, а не отмена: останется running → recover
            _finish(catalog, job.id, JobState.CANCELLED)
        except Exception as exc:
            log.exception("задание %s (%s) упало", job.id, job.kind)
            _finish(catalog, job.id, JobState.FAILED, error=str(exc) or type(exc).__name__)
        finally:
            self._current = None
            final = get(catalog, job.id)
            if final is not None:
                self._notify(final)


def _cancel_requested(catalog: Catalog, job_id: int) -> bool:
    row = catalog.fetch_one("SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,))
    return bool(row is not None and row[0])
