"""Задания: список, одно, остановка."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from photoranker.i18n import tr
from photoranker.server import jobs
from photoranker.server.api import services
from photoranker.server.api.shoots import job_json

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
