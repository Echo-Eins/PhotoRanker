"""Импорт RAW: зависший или упавший декодер не держит остановку и не теряет соседей."""

import os
import time
from pathlib import Path
from typing import Any

import pytest

from photoranker import ingest
from photoranker.storage.catalog import Catalog


def hang_raw(*args: Any) -> str:
    time.sleep(60)
    return "unreachable"


def crash_raw(*args: Any) -> str:
    os._exit(17)


def test_raw_shutdown_terminates_pending_decoders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "image.CR2"
    raw.write_bytes(b"RAW")
    with Catalog(tmp_path / "catalog.db") as catalog:
        shoot = catalog.create_shoot("raw", tmp_path)
    monkeypatch.setattr(ingest, "_read_safely", hang_raw)
    started = time.monotonic()

    def check() -> None:
        if time.monotonic() - started > 0.6:
            raise InterruptedError("shutdown")

    items = [(raw.name, raw.stat(), None)] * 200
    with pytest.raises(InterruptedError, match="shutdown"):
        list(ingest._read_raws(tmp_path, shoot, items, 2, check))
    assert time.monotonic() - started < 8


def test_raw_crash_returns_failure_for_every_remaining_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "image.CR2"
    raw.write_bytes(b"RAW")
    with Catalog(tmp_path / "catalog.db") as catalog:
        shoot = catalog.create_shoot("raw", tmp_path)
    monkeypatch.setattr(ingest, "_read_safely", crash_raw)
    items = [(f"{n}.CR2", raw.stat(), None) for n in range(3)]
    result = list(ingest._read_raws(tmp_path, shoot, items, 1))
    assert sorted(rel for rel, _ in result) == ["0.CR2", "1.CR2", "2.CR2"]
    assert all(isinstance(error, str) and "чтение RAW" in error for _, error in result)
