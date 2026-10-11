"""Каталог для потоков сервера: у каждого потока — своё соединение.

Одно соединение SQLite, общее для потоков, смешало бы их транзакции: BEGIN одного потока
подхватил бы запросы другого. В режиме WAL отдельные соединения читают параллельно, а
писатели ждут друг друга (busy_timeout). Миграции схемы — один раз, при открытии в
главном потоке (Database.open)."""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from photoranker.storage.catalog import Catalog


class Database:
    def __init__(self, path: Path, *, backup_dir: Path | None = None) -> None:
        self.path = path
        self.backup_dir = backup_dir
        self._local = threading.local()
        self._all: list[Catalog] = []
        self._lock = threading.Lock()

    def open(self) -> Database:
        """Открыть каталог и довести схему до текущей (с копией перед миграцией)."""
        self.catalog()
        return self

    def catalog(self) -> Catalog:
        catalog: Catalog | None = getattr(self._local, "catalog", None)
        if catalog is None:
            catalog = Catalog(self.path, backup_dir=self.backup_dir)
            self._local.catalog = catalog
            with self._lock:
                self._all.append(catalog)
        return catalog

    @contextmanager
    def __call__(self) -> Iterator[Catalog]:
        yield self.catalog()

    def close(self) -> None:
        with self._lock:
            for catalog in self._all:
                catalog.close()
            self._all.clear()
        self._local = threading.local()
