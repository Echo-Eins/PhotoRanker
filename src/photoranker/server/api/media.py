"""Изображения кадров: превью, оригинал, карта резкости. Адрес — по содержимому (photo_id),
поэтому ответы кэшируются навсегда."""

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from photoranker.domain.photo import ImageFormat
from photoranker.i18n import tr
from photoranker.server.api import services
from photoranker.web.previews import PREVIEW_SIZES

router = APIRouter(prefix="/api/v1/photos", tags=["изображения"])  # i18n: нет
MEDIA = {
    ImageFormat.JPEG: "image/jpeg",
    ImageFormat.PNG: "image/png",
    ImageFormat.AVIF: "image/avif",
}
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


class WarmIn(BaseModel):
    ids: list[str] = Field(max_length=2000)
    sizes: list[int] = Field(default_factory=lambda: [640], min_length=1, max_length=3)


@router.post("/warm", status_code=202)
def warm(body: WarmIn, request: Request) -> dict[str, int]:
    """Подготовить превью этих кадров фоном (по порядку; прежний такой запрос отменяется):
    группа, в которую вошли, соседи выбранного — к щелчку они уже готовы."""
    if any(not 16 <= s <= PREVIEW_SIZES[-1] for s in body.sizes):
        raise HTTPException(400, tr("размер — от 16 до {max}", max=PREVIEW_SIZES[-1]))
    warmer = services(request).warmer
    return {"queued": warmer.submit(body.ids, body.sizes) if warmer is not None else 0}


@router.get("/{photo_id}/original")
def original(photo_id: str, request: Request) -> FileResponse:
    """Сам файл, если браузер его покажет (JPEG, PNG, AVIF); HEIC и RAW — кадр целиком в
    JPEG (то, что анализировалось)."""
    s = services(request)
    record, source = s.library.source(photo_id)
    media = MEDIA.get(record.format)
    if media is None:
        return FileResponse(
            s.previews.full(record, source), media_type="image/jpeg", headers=FOREVER
        )
    return FileResponse(source, media_type=media, headers=FOREVER)


@router.get("/{photo_id}/heatmap.png")
def heatmap(
    photo_id: str, request: Request, measure: Literal["log_ratio", "edge_sigma"] = "log_ratio"
) -> Response:
    png = services(request).library.heatmap_png(photo_id, measure)
    return Response(png, media_type="image/png", headers=FOREVER)  # адрес — с ?v=
