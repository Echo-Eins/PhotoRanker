"""Пул анализа не валится от одного кадра (docs/SERVER.md, раздел 9): упавший или зависший
рабочий процесс убивается, подозреваемые кадры считаются по одному, виновник получает
ошибку в каталоге и при следующем запуске не повторяется; перерасход памяти в процессе с
пределом — обычная ошибка стадии."""

from pathlib import Path

import numpy as np
import pytest

from photoranker.ingest import ingest_directory
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.runner import Runner
from photoranker.storage.catalog import Catalog, photo_scope
from tests.conftest import write_jpeg
from tests.fragile_stages import CRASH, HANG, HOG, FragileStage

pytestmark = pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="нужен POSIX")


def frames(root: Path, widths: list[int]) -> None:
    rng = np.random.default_rng(0)
    for w in widths:
        write_jpeg(root / f"{w}.jpg", rng.integers(0, 255, (40, w, 3), dtype=np.uint8))


PIPELINE = Pipeline((FragileStage(),))


def errors(catalog: Catalog) -> dict[int, str | None]:
    out = {}
    for loc, rec in catalog.shoot_photos(next(iter(catalog.shoots())).id):
        art = catalog.artifact(photo_scope(rec.id), "t_width", PIPELINE.fingerprint("t_width"))
        assert art is not None, loc.rel_path
        out[rec.size.width] = art.error if art.status == "error" else None
    return out


def test_crash_and_hang_are_quarantined(tmp_path: Path) -> None:
    widths = [100, 101, CRASH, 102, HANG, 103, 104, 105]
    frames(tmp_path / "shoot", widths)
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        runner = Runner(catalog, PIPELINE, workers=2, task_timeout_s=3)
        report = runner.run(shoot)
        assert report.failed == 2 and report.computed == len(widths) - 2
        got = errors(catalog)
        assert got[CRASH] is not None and "упал" in got[CRASH]
        assert got[HANG] is not None and "дольше" in got[HANG]
        assert all(got[w] is None for w in widths if w not in (CRASH, HANG))
        again = runner.run(shoot)  # виновники не повторяются: ошибка — тоже результат
        assert again.computed == 0 and again.failed == 0


def test_memory_limit_turns_bomb_into_stage_error(tmp_path: Path) -> None:
    frames(tmp_path / "shoot", [100, HOG])
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        runner = Runner(catalog, PIPELINE, workers=1, memory_limit=8 << 30)
        report = runner.run(shoot)
        assert report.failed == 1 and report.computed == 1
        assert "MemoryError" in (errors(catalog)[HOG] or "")


def test_broken_environment_is_not_blamed_on_frames(tmp_path: Path) -> None:
    """Процессы не запускаются вовсе (инициализатор падает: модули не импортируются) — это
    ошибка запуска, а не кадров: ни один кадр не помечен, следующий запуск посчитает всё.
    (Малый предел памяти так больше не ломает: он — сверх библиотек, pipeline.limits.)"""
    from concurrent.futures import ProcessPoolExecutor

    from photoranker.pipeline.runner import WorkersBrokenError
    from tests.fragile_stages import broken_init

    frames(tmp_path / "shoot", [100, 101, 102])
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        broken = Runner(catalog, PIPELINE, workers=2)
        broken._pool = lambda workers: ProcessPoolExecutor(workers, initializer=broken_init)
        with pytest.raises(WorkersBrokenError):
            broken.run(shoot)
        assert catalog.fetch("SELECT * FROM artifacts") == []
        assert Runner(catalog, PIPELINE, workers=2).run(shoot).computed == 3
