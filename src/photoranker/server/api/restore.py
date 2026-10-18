"""Восстановление резкости и шума нейросетью (docs/RESTORE.md): область кадра — задачей,
до/после — картинками, сохранение — новым файлом; ход — событием restore."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from photoranker.server.api import services
from photoranker.server.restore import RestoreError

router = APIRouter(prefix="/api/v1", tags=["восстановление"])


def _service(request: Request) -> Any:
    s = services(request).restore
    if s is None:
        raise HTTPException(503, "восстановление выключено")
    return s


@router.get("/restore")
def status(request: Request) -> dict[str, Any]:
    """Виды исправления (есть ли модель), предел области, устройство, подсказки по находкам."""
    out: dict[str, Any] = _service(request).status()
    return out


class RestoreIn(BaseModel):
    mode: str = Field(min_length=1, max_length=32)
    box: list[float] = Field(min_length=4, max_length=4, description="x0, y0, x1, y1 кадра, px")
    scale: int = Field(1, description="увеличение итога (только «Улучшить детали»): 1, 2 или 4")
    chain: str | None = Field(None, max_length=32, description="что убрать перед улучшением")


@router.post("/photos/{photo_id}/restore", status_code=202)
def submit(photo_id: str, body: RestoreIn, request: Request) -> dict[str, Any]:
    """Исправить область кадра (в пикселях канонического кадра: с учётом ориентации)."""
    s = services(request)
    record, source = s.library.source(photo_id)
    try:
        task = _service(request).submit(
            record,
            source,
            body.mode,
            (body.box[0], body.box[1], body.box[2], body.box[3]),
            source.name,
            scale=body.scale,
            chain=body.chain,
        )
    except (RestoreError, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    out: dict[str, Any] = task.json()
    return out


@router.get("/photos/{photo_id}/restore")
def of_photo(photo_id: str, request: Request) -> dict[str, Any]:
    """Задачи исправления кадра, новые первыми (идущие, готовые, с ошибкой, отменённые)."""
    return {"tasks": [t.json() for t in _service(request).of_photo(photo_id)]}


@router.get("/restore/{task_id}")
def get_task(task_id: str, request: Request) -> dict[str, Any]:
    try:
        out: dict[str, Any] = _service(request).get(task_id).json()
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    return out


@router.delete("/restore/{task_id}")
def cancel(task_id: str, request: Request) -> dict[str, Any]:
    try:
        out: dict[str, Any] = _service(request).cancel(task_id).json()
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    return out


@router.get("/restore/files/{name}")
def saved_file(name: str, request: Request) -> FileResponse:
    """Сохранённая копия (объявлен раньше /restore/{задача}/{вид}.jpg: «files» — не задача)."""
    try:
        path = _service(request).saved_file(name)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    return FileResponse(path, media_type="image/jpeg", filename=path.name)


@router.get("/restore/{task_id}/{which}.jpg")
def image(task_id: str, which: str, request: Request) -> FileResponse:
    """Область до и после (JPEG): страница кладёт их поверх снимка."""
    try:
        path = _service(request).result(task_id, which)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    return FileResponse(
        path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"}
    )


class SaveIn(BaseModel):
    strength: float = Field(1.0, ge=0.0, le=1.0)


@router.post("/restore/{task_id}/save")
def save(task_id: str, body: SaveIn, request: Request) -> dict[str, Any]:
    """Полный кадр с исправленной областью — новым файлом (исходник не меняется)."""
    try:
        out: dict[str, Any] = _service(request).save(task_id, body.strength)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    except RestoreError as e:
        raise HTTPException(400, str(e)) from e
    out["url"] = f"/api/v1/restore/files/{out['file']}"
    return out
