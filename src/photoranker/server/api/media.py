"""Изображения кадров: превью, оригинал, карта резкости. Адрес — по содержимому (photo_id),
поэтому ответы кэшируются навсегда."""

from typing import Literal

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import FileResponse

from photoranker.domain.photo import ImageFormat
from photoranker.server.api import services
from photoranker.web.previews import PREVIEW_SIZES

router = APIRouter(prefix="/api/v1/photos", tags=["изображения"])
MEDIA = {ImageFormat.JPEG: "image/jpeg", ImageFormat.PNG: "image/png"}
FOREVER = {"Cache-Control": "private, max-age=31536000, immutable"}


@router.get("/{photo_id}/preview")
def preview(
    photo_id: str, request: Request, max: int = Query(default=1920, ge=16, le=PREVIEW_SIZES[-1])
) -> FileResponse:
    s = services(request)
    record, source = s.library.source(photo_id)
    return FileResponse(
        s.previews.get(record, source, max), media_type="image/jpeg", headers=FOREVER
    )


@router.get("/{photo_id}/original")
def original(photo_id: str, request: Request) -> FileResponse:
    record, source = services(request).library.source(photo_id)
    return FileResponse(source, media_type=MEDIA[record.format], headers=FOREVER)


@router.get("/{photo_id}/heatmap.png")
def heatmap(
    photo_id: str, request: Request, measure: Literal["log_ratio", "edge_sigma"] = "log_ratio"
) -> Response:
    png = services(request).library.heatmap_png(photo_id, measure)
    return Response(png, media_type="image/png", headers=FOREVER)  # адрес — с ?v=
