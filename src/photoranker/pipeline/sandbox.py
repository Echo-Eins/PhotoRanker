"""Рабочий процесс для разовых вызовов над недоверенными файлами (docs/SERVER.md, раздел 9).

Чтение заголовка загруженного файла — разбор чужих байтов: декодер может упасть
(segfault), зациклиться или съесть память. Поэтому вызов идёт в отдельном процессе с
пределом адресного пространства и сроком: упавший или зависший процесс убивается и
запускается заново, а вызов получает SandboxError — сервер продолжает работать."""

import contextlib
import logging
import os
import threading
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool

from photoranker.pipeline.limits import sandbox_init

log = logging.getLogger(__name__)


class SandboxError(RuntimeError):
    """Рабочий процесс упал, превысил срок или память."""


class Sandbox:
    def __init__(self, *, max_memory: int | None, timeout_s: float = 60.0) -> None:
        self.max_memory = max_memory
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._pool: ProcessPoolExecutor | None = None

    def _ensure(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=1, initializer=sandbox_init, initargs=(self.max_memory, os.getpid())
            )
        return self._pool

    def _restart(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            with contextlib.suppress(ProcessLookupError, ValueError):
                pool.kill_workers()  # процесс мог уже умереть сам
            pool.shutdown(wait=False, cancel_futures=True)

    def call[**P, T](self, fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Выполнить fn в рабочем процессе. Исключение fn приходит как есть (кроме
        MemoryError — она означает предел и тоже становится SandboxError)."""
        with self._lock:  # один процесс — вызовы по очереди
            future = self._ensure().submit(fn, *args, **kwargs)
            try:
                return future.result(timeout=self.timeout_s)
            except FutureTimeout:
                self._restart()
                raise SandboxError(f"чтение не уложилось в {self.timeout_s:.0f} с") from None
            except BrokenProcessPool:
                self._restart()
                raise SandboxError("рабочий процесс упал при чтении файла") from None
            except MemoryError:
                self._restart()
                raise SandboxError("файлу не хватило предела памяти") from None

    def close(self) -> None:
        with self._lock:
            self._restart()
