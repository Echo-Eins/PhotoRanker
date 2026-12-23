"""Исполнители заданий сервера (docs/SERVER.md, раздел 5).

Ход задания (`ctx.say`), предупреждения и ошибки пишутся по-русски: у потока заданий нет
языка запроса, и `tr()` здесь отдаёт русский ключ. Переводит выдача — `i18n.stored()` по
словарю и шаблонам en.STORED (docs/I18N.md).

Анализ съёмки, у которой открыт пакет загрузки, не заканчивается на последнем готовом
кадре: он ждёт новых и считает их порциями — по PORTION кадров или раз в PORTION_WAIT_S, —
не закрывая процесс моделей. Серии и оценка пересчитываются после каждой порции: первые
серии видны, пока остальное ещё загружается (PLATFORM, раздел 0, принцип 4).
"""

import json
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from photoranker.atlas import data as atlas_data
from photoranker.atlas.service import AtlasService, photo_source
from photoranker.domain.photo import ShootId, ShootKind
from photoranker.i18n import tr
from photoranker.ingest import ShootRootMismatchError, ingest_directory, relocate
from photoranker.pipeline.models import ModelsUnavailableError, WorkerDiedError
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.runner import Runner, RunReport, WorkersBrokenError, default_workers
from photoranker.pipeline.sandbox import Sandbox
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.refine import RefineError, VlmEndpoint, refine_shoot
from photoranker.server import jobs
from photoranker.server.jobs import Handler, JobContext, JobKind
from photoranker.server.objects import ObjectStore
from photoranker.server.regroup import refresh_library, refresh_shoot
from photoranker.server.uploads import BATCH_IDLE_S
from photoranker.storage.catalog import Catalog
from photoranker.web.library import ExportFile, Library, Which, copy_selection

PORTION = 32  # новых кадров, ради которых стоит перезапускать анализ
PORTION_WAIT_S = 10.0
IDLE_POLL_S = 1.0


def after_change(catalog: Catalog) -> jobs.Job:
    """Кадры или их результаты изменились — пересчитать группы библиотеки (места,
    животные, сгустки, люди): задание в очередь, склеивается с уже ожидающим. Пересчёт сам
    узнаёт, что входы вида не изменились, и ничего не делает."""
    return jobs.submit(catalog, JobKind.GROUPS, None, {})


def open_batches(catalog: Catalog, shoot: ShootId) -> int:
    """Открытые пакеты съёмки, по которым что-то приходило последние BATCH_IDLE_S. Молчащий
    пакет (телефон ушёл из сети) не держит анализ — и с ним очередь заданий: анализ
    досчитывает имеющееся и заканчивается, а следующий кусок загрузки поставит его снова."""
    since = (datetime.now(UTC) - timedelta(seconds=BATCH_IDLE_S)).isoformat()
    row = catalog.fetch_one(
        "SELECT count(*) FROM batches WHERE shoot_id = ? AND state = 'open'"
        " AND coalesce(updated_at, created_at) >= ?",
        (shoot, since),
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
    ctx.say(tr("чтение файлов"))
    try:
        if ctx.job.params.get("relocate"):
            previous = ctx.catalog.shoot_by_id(ShootId(str(ctx.job.shoot_id)))
            if previous is None:
                raise ValueError(tr("нет такой съёмки"))
            relocate(ctx.catalog, previous, folder, ctx.check)
        shoot, report = ingest_directory(
            ctx.catalog, folder, name, progress=ctx.progress, check=ctx.check
        )
    except NotADirectoryError as e:
        raise ValueError(tr("нет такой папки: {path}", path=e.args[0])) from e
    except ShootRootMismatchError as e:
        raise ValueError(str(e)) from e
    after_change(ctx.catalog)
    analysis = None
    if ctx.job.params.get("analyze"):
        # «Импортировать и анализировать» одной кнопкой: анализ — следующим заданием
        analysis = jobs.submit(ctx.catalog, JobKind.ANALYZE, shoot.id, {})
    return {
        "shoot_id": shoot.id,
        "shoot": shoot.name,
        "analyze_job_id": None if analysis is None else analysis.id,
        "added": report.added,
        "reread": report.reread,
        "unchanged": report.unchanged,
        "removed": report.removed,
        "failed": [{"path": p, "error": e} for p, e in report.failed[:50]],
        "failed_total": len(report.failed),
    }


# стадии анализа по-человечески — для хода на карточке съёмки (ключи словаря en.MESSAGES)
STAGE_TEXT = {
    "embedding": "сходство кадров",
    "semantic": "смысл кадров",
    "detections": "люди и объекты",
    "poses": "позы",
    "face_detections": "поиск лиц",
    "faces": "лица",
    "face_probes": "глаза",
    "face_embeddings": "узнавание лиц",
    "animals": "животные",
    "sharpness_map": "карта резкости",
    "subjects": "главный объект",
    "focus": "фокус",
    "exposure": "экспозиция",
}


def analyze(
    setup: Callable[[], AnalysisSetup],
    workers: int | None,
    *,
    memory_limit: int | None = None,
    task_timeout_s: float | None = None,
    relieve_memory: Callable[[], bool] | None = None,
) -> Handler:
    """relieve_memory — отпустить видеокарту другими службами сервера (исправление
    резкости), когда моделям анализа не хватает памяти даже на один кадр."""

    def run(ctx: JobContext) -> Mapping[str, Any]:
        started = time.monotonic()
        s = setup()
        catalog = ctx.catalog
        shoot_id = ShootId(str(ctx.job.shoot_id))
        shoot = catalog.shoot_by_id(shoot_id)
        if shoot is None:
            raise ValueError(tr("съёмка удалена"))
        imported = None
        if shoot.kind is ShootKind.PATH:
            ctx.say(tr("проверка файлов"))
            _, imported = ingest_directory(
                catalog, shoot.root, shoot.name, progress=ctx.progress, check=ctx.check
            )
        force = bool(ctx.job.params.get("force", False))
        retry_failed = bool(ctx.job.params.get("retry_failed", False))
        totals = RunReport()
        device = None
        with Runner(
            catalog,
            s.pipeline,
            workers=workers,
            models=s.runtime,
            keep_models=True,
            auto=True,
            memory_limit=memory_limit,
            task_timeout_s=task_timeout_s,
            relieve_memory=relieve_memory,
        ) as r:
            while True:
                shoot = catalog.shoot_by_id(shoot_id)
                if shoot is None:
                    raise ValueError(tr("съёмка удалена"))
                ctx.say(tr("анализ"))
                seen = photo_count(catalog, shoot_id)
                try:
                    report = r.run(
                        shoot,
                        force=force,
                        retry_failed=retry_failed,
                        progress=ctx.progress,
                        cancel=ctx.cancel_event,
                        on_wave=lambda k, n, roles: ctx.say(
                            tr(
                                "этап {k} из {n}: {stages}",
                                k=k,
                                n=n,
                                stages=", ".join(tr(STAGE_TEXT.get(r, r)) for r in roles),
                            )
                        ),
                    )
                except (ModelsUnavailableError, WorkerDiedError) as e:
                    raise RuntimeError(tr("модели: {error}", error=e)) from e
                except WorkersBrokenError as e:
                    raise RuntimeError(str(e)) from e
                force = False
                retry_failed = False  # старые ошибки — один раз за явный запуск, не за порцию
                # события и стабильные id серий — сразу, а не при запросе
                refresh_shoot(catalog, shoot_id, s.pipeline)
                totals.computed += report.computed
                totals.cached += report.cached
                totals.failed += report.failed
                totals.skipped += report.skipped
                totals.deferred += report.deferred
                totals.failures.extend(report.failures)
                device = report.model_device or device
                if not _wait_for_more(ctx, catalog, shoot_id, seen):
                    break
        followup = after_change(catalog)
        warnings = list(s.warnings)
        if imported is not None and imported.failed:
            warnings.append(
                tr("не прочитано файлов при проверке папки: {n}", n=len(imported.failed))
            )
        if totals.deferred:
            warnings.append(
                tr(
                    "не хватило видеопамяти: {n} результатов отложено — «Продолжить анализ»"
                    " досчитает их, когда видеокарта освободится",
                    n=totals.deferred,
                )
            )
        return {
            "seconds": round(time.monotonic() - started, 2),
            "computed": totals.computed,
            "cached": totals.cached,
            "failed": totals.failed,
            "skipped": totals.skipped,
            "deferred": totals.deferred,
            "device": device,
            "failures": [{"scope": a, "role": b, "error": c} for a, b, c in totals.failures[:20]],
            "warnings": warnings,
            "followup_job_id": followup.id,
        }

    return run


def assess(library: Library) -> Handler:
    """Серии и оценка съёмки устарели (новая версия стадий), а результаты кадров все на
    месте: пересчёт стадий съёмки в этом процессе, без моделей и рабочих процессов —
    секунды. Если к заданию кадрам уже снова нужен анализ, оно ничего не делает."""

    def run(ctx: JobContext) -> Mapping[str, Any]:
        started = time.monotonic()
        shoot_id = ShootId(str(ctx.job.shoot_id))
        shoot = ctx.catalog.shoot_by_id(shoot_id)
        if shoot is None:
            raise ValueError(tr("съёмка удалена"))
        state = library.assessment(shoot_id)
        if state != "stale":
            return {"skipped": state}
        ctx.say(tr("пересчёт оценки"))
        with Runner(ctx.catalog, library.display, workers=0) as r:
            report = r.run(shoot, ["ranking"], cancel=ctx.cancel_event)
        refresh_shoot(ctx.catalog, shoot_id, library.display)
        followup = after_change(ctx.catalog)
        return {
            "seconds": round(time.monotonic() - started, 2),
            "computed": report.computed,
            "failed": report.failed,
            "followup_job_id": followup.id,
        }

    return run


def refine(library: Library, endpoint: VlmEndpoint | None) -> Handler:
    """Спорные серии съёмки — модели VLM (refine): ответы в каталог, страница перечитает
    съёмку по окончании задания. Модель не задана — ошибка с подсказкой, как задать."""

    def run(ctx: JobContext) -> Mapping[str, Any]:
        if endpoint is None:
            raise RuntimeError(tr("модель VLM не задана: photoranker serve --vlm-model ИМЯ"))
        started = time.monotonic()
        shoot = ShootId(str(ctx.job.shoot_id))
        if ctx.catalog.shoot_by_id(shoot) is None:
            raise ValueError(tr("съёмка удалена"))
        ctx.say(tr("спорные серии — модели"))
        try:
            report = refine_shoot(
                ctx.catalog,
                shoot,
                library.display,
                endpoint,
                lambda pid: library.source(str(pid)),
                force=bool(ctx.job.params.get("force", False)),
                progress=ctx.progress,
                check=ctx.check,
                say=ctx.say,  # каждый шаг консультанта — событием job: журнал решений вживую
            )
        except RefineError as e:
            raise RuntimeError(str(e)) from e
        return {
            "seconds": round(time.monotonic() - started, 2),
            "series": report.series,
            "asked": report.asked,
            "cached": report.cached,
            "failed": report.failed,
            "undecided": report.undecided,  # ответы в прямом и обратном порядке разошлись
            "requests": report.requests,
            "vlm_seconds": round(report.seconds, 2),  # только вопросы модели, без очереди
        }

    return run


def queue_assessment(catalog: Catalog, library: Library, shoot: ShootId) -> jobs.Job | None:
    """Поставить пересчёт оценки, если она устарела и пересчитывается без анализа кадров;
    анализ съёмки, уже стоящий в очереди, посчитает её и сам."""
    if jobs.active(catalog, JobKind.ANALYZE, shoot) is not None:
        return None
    if library.assessment(shoot) != "stale":
        return None
    return jobs.submit(catalog, JobKind.ASSESS, shoot, {})


def queue_stale_assessments(catalog: Catalog, library: Library) -> list[jobs.Job]:
    """При запуске сервера: оценки всех съёмок, устаревшие после обновления, — в очередь.
    Иначе страница и манифест показывали бы съёмку без рекомендаций, пока её не
    проанализируют заново."""
    queued = []
    for shoot in catalog.shoots():
        job = queue_assessment(catalog, library, shoot.id)
        if job is not None:
            queued.append(job)
    return queued


def others_waiting(catalog: Catalog, job_id: int) -> bool:
    """В очереди есть другое задание: ожидающий кадров анализ ему уступает."""
    row = catalog.fetch_one(
        "SELECT 1 FROM jobs WHERE state = 'queued' AND id != ? LIMIT 1", (job_id,)
    )
    return row is not None


def _wait_for_more(ctx: JobContext, catalog: Catalog, shoot: ShootId, seen: int) -> bool:
    """Ждать новых кадров, пока пакет загрузки открыт и жив: True — есть порция для анализа,
    False — закончить (пакет закрыт или замолчал, либо очередь ждёт другое задание: загрузка
    с телефона идёт часами, и экспорт другой съёмки не должен ждать её конца — следующий
    загруженный кадр поставит анализ снова)."""
    first_new: float | None = None
    while True:
        ctx.check()
        count = photo_count(catalog, shoot)
        still_open = open_batches(catalog, shoot) > 0
        yielding = others_waiting(catalog, ctx.job.id)
        if count > seen:
            first_new = first_new or time.monotonic()
            if (
                count - seen >= PORTION
                or not still_open
                or yielding
                or time.monotonic() - first_new >= PORTION_WAIT_S
            ):
                return True
        elif not still_open or yielding:
            return False
        else:
            ctx.say(tr("ждёт новых кадров"))
        time.sleep(IDLE_POLL_S)


def export(library: Library) -> Handler:
    def save_plan(ctx: JobContext) -> None:
        p = ctx.job.params
        roots: list[Path]
        gone = 0
        if "retry_of" in p:
            with ctx.catalog.transaction() as conn:
                conn.execute(
                    "INSERT INTO export_plans SELECT ?, roots, 0 FROM export_plans WHERE job_id=?",
                    (ctx.job.id, p["retry_of"]),
                )
                conn.execute(
                    "INSERT INTO export_files SELECT ?, ordinal, source, name, content, NULL"
                    " FROM export_files WHERE job_id=? AND outcome IN"
                    " ('missing','error','changed','conflict')",
                    (ctx.job.id, p["retry_of"]),
                )
            return
        if "photos" in p:  # выборка из Атласа: кадры любых съёмок
            plan = library.export_photos(
                p["photos"], device_id=ctx.job.device_id, flat=bool(p.get("flat"))
            )
            files, roots, gone = plan.files, plan.roots, plan.gone
        else:
            shoot = library.shoot(str(ctx.job.shoot_id))
            which: Which = p.get("which", "picks")
            items = library.selection(shoot.id, which, int(p.get("min_rating", 1)))
            files = library.export_files(
                shoot, items, device_id=ctx.job.device_id, flat=bool(p.get("flat"))
            )
            roots = [shoot.root]
        with ctx.catalog.transaction() as conn:
            conn.execute(
                "INSERT INTO export_plans VALUES (?,?,?)",
                (ctx.job.id, json.dumps([str(r) for r in roots]), gone),
            )
            conn.executemany(
                "INSERT INTO export_files VALUES (?,?,?,?,?,NULL)",
                ((ctx.job.id, n, str(f.source), f.name, f.content) for n, f in enumerate(files)),
            )

    def run(ctx: JobContext) -> Mapping[str, Any]:
        p = ctx.job.params
        key = (ctx.job.id,)
        if ctx.catalog.fetch_one("SELECT 1 FROM export_plans WHERE job_id=?", key) is None:
            save_plan(ctx)
        plan = ctx.catalog.fetch_one("SELECT roots, gone FROM export_plans WHERE job_id=?", key)
        assert plan is not None
        rows = ctx.catalog.fetch("SELECT * FROM export_files WHERE job_id=? ORDER BY ordinal", key)
        pending = [row for row in rows if row["outcome"] is None]
        total = len(rows)
        completed = total - len(pending)
        ctx.say(tr("копирование {n} файлов", n=total))
        ctx.progress(completed, total)
        dest = Path(str(p["dest"]))

        def record(n: int, outcome: str) -> None:
            with ctx.catalog.transaction() as conn:
                conn.execute(
                    "UPDATE export_files SET outcome=? WHERE job_id=? AND ordinal=?",
                    (outcome, ctx.job.id, pending[n]["ordinal"]),
                )
            ctx.progress(completed + n + 1, total)

        copy_selection(
            [ExportFile(Path(r["source"]), r["name"], r["content"]) for r in pending],
            [Path(r) for r in json.loads(plan["roots"])],
            dest,
            cancelled=ctx.cancelled,
            recorded=record,
        )
        ctx.check()
        outcomes: dict[str, list[str]] = {}
        for r in ctx.catalog.fetch(
            "SELECT name,outcome FROM export_files WHERE job_id=? ORDER BY ordinal", key
        ):
            outcomes.setdefault(r["outcome"], []).append(r["name"])
        return {
            "dest": str(dest.expanduser().resolve()),
            "total": total,
            "gone": plan["gone"],
            "copied": len(outcomes.get("copied", [])),
            "same": len(outcomes.get("same", [])),
            "conflicts": outcomes.get("conflict", []),
            "missing": outcomes.get("missing", []),
            "changed": outcomes.get("changed", []),
            "errors": outcomes.get("error", []),
            "partial": bool(plan["gone"] or outcomes.keys() - {"copied", "same"}),
        }

    return run


def gc(objects: ObjectStore) -> Handler:
    def run(ctx: JobContext) -> Mapping[str, Any]:
        ctx.say(tr("очистка хранилища"))
        return objects.collect_garbage(ctx.catalog, cancelled=ctx.cancelled)

    return run


def regroup(
    display: Pipeline,
    sandbox: Sandbox | None,
    geo_dir: Path | None = None,
    models_dir: Path | None = None,
) -> Handler:
    """Пересчёт групп: съёмки (если задание её) или библиотеки."""

    def run(ctx: JobContext) -> Mapping[str, Any]:
        if ctx.job.shoot_id is not None:
            ctx.say(tr("группы съёмки"))
            changed = refresh_shoot(ctx.catalog, ShootId(ctx.job.shoot_id), display)
            return {"changed": changed}
        ctx.say(tr("группы библиотеки"))
        out = refresh_library(
            ctx.catalog,
            display,
            sandbox=sandbox,
            geo_dir=geo_dir,
            models_dir=models_dir,
            cancelled=ctx.cancelled,
        )
        # группы и кадры библиотеки обновлены — Атлас досчитает раскладку и миниатюры
        followup = jobs.submit(ctx.catalog, JobKind.ATLAS, None, {})
        return {"changed": out, "followup_job_id": followup.id}

    return run


def atlas_job(library: Library, atlas: AtlasService, workers: int | None) -> Handler:
    """Атлас библиотеки: «Сходство» (UMAP — дорого, поэтому в задании), клетки, миниатюры,
    страницы. Остальные раскладки считаются по запросу."""

    def run(ctx: JobContext) -> Mapping[str, Any]:
        ctx.say(tr("данные Атласа"))
        a = atlas_data.build(ctx.catalog, library.display, "library", atlas.columns)
        vec = atlas.vectors(ctx.catalog, library.display, a)
        changed = atlas.update_similarity(vec, ctx.say)
        if ctx.cancelled():
            return {"similarity": changed}
        pages = atlas.update_pages(
            ctx.catalog,
            a,
            photo_source(library),
            workers=max(1, default_workers() if workers is None else workers),
            say=ctx.say,
            progress=ctx.progress,
            cancelled=ctx.cancelled,
        )
        return {
            "similarity": changed,
            "pages": pages,
            "photos": len(a.ids),
            "vectors": vec.stamp.role,
        }

    return run


def handlers(
    setup: Callable[[], AnalysisSetup],
    library: Library,
    objects: ObjectStore,
    *,
    workers: int | None,
    memory_limit: int | None = None,
    task_timeout_s: float | None = None,
    sandbox: Sandbox | None = None,
    geo_dir: Path | None = None,
    models_dir: Path | None = None,
    atlas: AtlasService | None = None,
    relieve_memory: Callable[[], bool] | None = None,
    vlm: VlmEndpoint | None = None,
) -> dict[JobKind, Handler]:
    return {
        JobKind.INGEST: ingest,
        JobKind.ANALYZE: analyze(
            setup,
            workers,
            memory_limit=memory_limit,
            task_timeout_s=task_timeout_s,
            relieve_memory=relieve_memory,
        ),
        JobKind.ASSESS: assess(library),
        JobKind.REFINE: refine(library, vlm),
        JobKind.EXPORT: export(library),
        JobKind.GC: gc(objects),
        JobKind.GROUPS: regroup(library.display, sandbox, geo_dir, models_dir),
        **({JobKind.ATLAS: atlas_job(library, atlas, workers)} if atlas is not None else {}),
    }
