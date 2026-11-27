"""Поток событий (SSE, docs/SERVER.md, раздел 8)."""

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from photoranker.server.api import services
from photoranker.server.app import principal

router = APIRouter(prefix="/api/v1", tags=["события"])  # i18n: нет


@router.get("/events")
def events(request: Request) -> StreamingResponse:
    header = request.headers.get("last-event-id", "")
    last = int(header) if header.isdigit() else None
    stream = services(request).events.stream(last, principal(request).device_id)
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
