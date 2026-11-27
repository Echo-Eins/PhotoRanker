"""Обновление приложения на ПК (docs/DESKTOP.md, раздел 10): только сопряжённым
устройствам и этому компьютеру."""

import re
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse

from photoranker.i18n import tr
from photoranker.server import app_updates
from photoranker.server.api import services

router = APIRouter(prefix="/api/v1/app/update", tags=["обновление приложения"])  # i18n: нет
# посредник приложения сообщает свой origin: адрес файла в ответе — через него
_PROXY_ORIGIN = re.compile(r"^http://127\.0\.0\.1:\d{1,5}$")


@router.get("/file/{name}")
def download(name: str, request: Request) -> FileResponse:
    path = app_updates.file_path(services(request).config.data.app_updates, name)
    if path is None:
        raise HTTPException(404, tr("нет такой сборки"))
    return FileResponse(path, media_type="application/octet-stream", filename=name)


@router.get("/{target}/{arch}/{version}", response_model=None)
def check(target: str, arch: str, version: str, request: Request) -> Response | dict[str, Any]:
    """Формат плагина обновлений Tauri: 204 — новее нет; иначе версия, подпись и адрес."""
    store = services(request).config.data.app_updates
    found = app_updates.offer(store, target, arch, version)
    if found is None:
        return Response(status_code=204)
    origin = request.headers.get("x-photoranker-origin", "")
    base = origin if _PROXY_ORIGIN.fullmatch(origin) else str(request.base_url).rstrip("/")
    return {
        "version": found.version,
        "notes": found.notes,
        "pub_date": found.pub_date,
        "url": f"{base}/api/v1/app/update/file/{found.file}",
        "signature": found.signature,
    }
