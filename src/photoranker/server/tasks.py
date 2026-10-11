"""Исполнители заданий сервера (docs/SERVER.md, раздел 5).

Анализ съёмки, у которой открыт пакет загрузки, не заканчивается на последнем готовом
кадре: он ждёт новых и считает их порциями — по PORTION кадров или раз в PORTION_WAIT_S, —
не закрывая процесс моделей. Серии и оценка пересчитываются после каждой порции: первые
серии видны, пока остальное ещё загружается (PLATFORM, раздел 0, принцип 4).
"""

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from photoranker.domain.photo import ShootId
from photoranker.ingest import ShootRootMismatchError, ingest_directory
from photoranker.pipeline.models import ModelsUnavailableError, WorkerDiedError
from photoranker.pipeline.runner import Runner, RunReport
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.server.jobs import Handler, JobContext, JobKind
from photoranker.storage.catalog import Catalog
from photoranker.web.library import Library, Which, copy_selection

PORTION = 32  # новых кадров, ради которых стоит перезапускать анализ
PORTION_WAIT_S = 10.0
IDLE_POLL_S = 1.0


def open_batches(catalog: Catalog, shoot: ShootId) -> int:
    row = catalog.fetch_one(
        "SELECT count(*) FROM batches WHERE shoot_id = ? AND state = 'open'", (shoot,)
    )
    return int(row[0]) if row is not None else 0


def photo_count(catalog: Catalog, shoot: ShootId) -> int:
    row = catalog.fetch_one(
        "SELECT count(DISTINCT photo_id) FROM photo_locations WHERE shoot_id = ?", (shoot,)
    )
    return int(row[0]) if row is not None else 0


def ingest(ctx: JobContext) -> Mapping[str, Any]:
    folder = Path(str(ctx.job.params["path"])).expanduser()
    name = ctx.job.params.get("name") or None
    ctx.say("чтение файлов")
    try:
        shoot, report = ingest_directory(ctx.catalog, folder, name, progress=ctx.progress)
    except NotADirectoryError as e:
        raise ValueError(f"нет такой папки: {e.args[0]}") from e
    except ShootRootMismatchError as e:
        raise ValueError(str(e)) from e
    return {
        "shoot_id": shoot.id,
        "shoot": shoot.name,
        "added": report.added,
        "unchanged": report.unchanged,
        "removed": report.removed,
        "failed": [{"path": p, "error": e} for p, e in report.failed[:50]],
        "failed_total": len(report.failed),
    }


def analyze(setup: Callable[[], AnalysisSetup], workers: int) -> Handler:
    def run(ctx: JobContext) -> Mapping[str, Any]:
        s = setup()
        catalog = ctx.catalog
        shoot_id = ShootId(str(ctx.job.shoot_id))
        force = bool(ctx.job.params.get("force", False))
        totals = RunReport()
        device = None
        with Runner(catalog, s.pipeline, workers=workers, models=s.runtime, keep_models=True) as r:
            while True:
                shoot = catalog.shoot_by_id(shoot_id)
                if shoot is None:
                    raise ValueError("съёмка удалена")
                ctx.say("анализ")
                seen = photo_count(catalog, shoot_id)
                try:
                    report = r.run(
                        shoot, force=force, progress=ctx.progress, cancel=ctx.cancel_event
                    )
                except (ModelsUnavailableError, WorkerDiedError) as e:
                    raise RuntimeError(f"модели: {e}") from e
                force = False
                totals.computed += report.computed
                totals.cached += report.cached
                totals.failed += report.failed
                totals.skipped += report.skipped
                totals.failures.extend(report.failures)
                device = report.model_device or device
                if not _wait_for_more(ctx, catalog, shoot_id, seen):
                    break
        return {
            "computed": totals.computed,
            "cached": totals.cached,
            "failed": totals.failed,
            "skipped": totals.skipped,
            "device": device,
            "failures": [{"scope": a, "role": b, "error": c} for a, b, c in totals.failures[:20]],
            "warnings": list(s.warnings),
        }

    return run


def _wait_for_more(ctx: JobContext, catalog: Catalog, shoot: ShootId, seen: int) -> bool:
    """Ждать новых кадров, пока открыт пакет загрузки: True — есть порция для анализа,
    False — пакет закрыт и всё посчитано."""
    first_new: float | None = None
    while True:
        ctx.check()
        count = photo_count(catalog, shoot)
        still_open = open_batches(catalog, shoot) > 0
        if count > seen:
            first_new = first_new or time.monotonic()
            if (
                count - seen >= PORTION
                or not still_open
                or time.monotonic() - first_new >= PORTION_WAIT_S
            ):
                return True
        elif not still_open:
            return False
        else:
            ctx.say("ждёт новых кадров")
        time.sleep(IDLE_POLL_S)


def export(library: Library) -> Handler:
    def run(ctx: JobContext) -> Mapping[str, Any]:
        p = ctx.job.params
        shoot = library.shoot(str(ctx.job.shoot_id))
        which: Which = p.get("which", "picks")
        items = library.selection(shoot.id, which, int(p.get("min_rating", 1)))
        ctx.say(f"копирование {len(items)} файлов")
        dest = Path(str(p["dest"]))
        report = copy_selection(
            items, shoot.root, dest, progress=ctx.progress, cancelled=ctx.cancelled
        )
        return {"dest": str(dest.expanduser().resolve()), "total": len(items), **report.as_json()}

    return run


def handlers(
    setup: Callable[[], AnalysisSetup], library: Library, *, workers: int
) -> dict[JobKind, Handler]:
    return {
        JobKind.INGEST: ingest,
        JobKind.ANALYZE: analyze(setup, workers),
        JobKind.EXPORT: export(library),
    }
