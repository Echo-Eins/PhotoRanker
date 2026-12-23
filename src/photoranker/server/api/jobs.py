"""Задания: список, одно, остановка."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from photoranker.i18n import tr
from photoranker.server import jobs
from photoranker.server.api import services
from photoranker.server.api.shoots import job_json
from photoranker.server.app import LocalOnly, principal

router = APIRouter(prefix="/api/v1", tags=["задания"])  # i18n: нет


@router.get("/jobs")
def list_jobs(request: Request) -> dict[str, Any]:
    return {"jobs": [job_json(request, j) for j in jobs.recent(services(request).db.catalog())]}


@router.get("/jobs/{job_id}")
def one(job_id: int, request: Request) -> dict[str, Any]:
    job = jobs.get(services(request).db.catalog(), job_id)
    if job is None:
        raise HTTPException(404, tr("нет задания {id}", id=job_id))
    return {"job": job_json(request, job)}


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: int, request: Request) -> dict[str, Any]:
    s = services(request)
    try:
        job = jobs.request_cancel(s.db.catalog(), job_id)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    except ValueError as e:
        raise HTTPException(409, str(e.args[0])) from e
    s.runner.cancel_running(job_id)
    s.events.publish("job", job.json())  # сообщения — по-русски: переводит поток событий
    return {"job": job_json(request, job)}


@router.get("/jobs/{job_id}/files")
def export_history(job_id: int, request: Request, offset: int = 0) -> dict[str, Any]:
    catalog = services(request).db.catalog()
    job = jobs.get(catalog, job_id)
    if job is None or job.kind is not jobs.JobKind.EXPORT:
        raise HTTPException(404, tr("нет задания {id}", id=job_id))
    rows = catalog.fetch(
        "SELECT name, outcome FROM export_files WHERE job_id=? ORDER BY ordinal LIMIT 101 OFFSET ?",
        (job_id, max(0, offset)),
    )
    return {"files": [dict(row) for row in rows[:100]], "more": len(rows) > 100}


@router.get("/export/history")
def history(request: Request, offset: int = 0) -> dict[str, Any]:
    rows = (
        services(request)
        .db.catalog()
        .fetch(
            "SELECT jobs.id, created_at, (? AND state='done' AND EXISTS ("
            "SELECT 1 FROM export_files WHERE job_id=jobs.id AND outcome IN "
            "('missing','error','changed','conflict'))) AS retryable FROM jobs"
            " JOIN export_plans ON jobs.id=export_plans.job_id"
            " ORDER BY jobs.id DESC LIMIT 51 OFFSET ?",
            (principal(request).local, max(0, offset)),
        )
    )
    return {"jobs": [dict(row) for row in rows[:50]], "more": len(rows) > 50}


@router.post("/jobs/{job_id}/retry")
def retry_export(job_id: int, request: Request, _: LocalOnly) -> dict[str, Any]:
    s = services(request)
    catalog = s.db.catalog()
    job = jobs.get(catalog, job_id)
    if job is None or job.kind is not jobs.JobKind.EXPORT:
        raise HTTPException(404, tr("нет задания {id}", id=job_id))
    if job.state is not jobs.JobState.DONE or not catalog.fetch_one(
        "SELECT 1 FROM export_files WHERE job_id=? AND outcome IN"
        " ('missing','error','changed','conflict') LIMIT 1",
        (job_id,),
    ):
        raise HTTPException(409, tr("нет пропущенных файлов"))
    retry = jobs.submit(
        catalog,
        jobs.JobKind.EXPORT,
        job.shoot_id,
        {"dest": job.params["dest"], "retry_of": job_id},
        device_id=job.device_id,
    )
    s.runner.wake()
    return {"job": job_json(request, retry)}
