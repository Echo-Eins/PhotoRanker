"""Атлас (docs/ATLAS.md, раздел 2): данные области, раскладки, страницы миниатюр, виды."""

import gzip
import hashlib
import json
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from photoranker.atlas import data as atlas_data
from photoranker.atlas import layouts as L
from photoranker.atlas import textures as T
from photoranker.server import jobs
from photoranker.server.api import services
from photoranker.server.jobs import JobKind

router = APIRouter(prefix="/api/v1/atlas", tags=["Атлас"])
VIEWS_KEY = "atlas.views"
FOREVER = {"Cache-Control": "private, max-age=31536000, immutable"}
# готовые тела ответа по ETag: 20 000 кадров — 2 МБ JSON, собирать заново на каждый запрос
# незачем
_bodies: dict[tuple[str, bool], bytes] = {}


def _atlas(request: Request, scope: str) -> atlas_data.Atlas:
    s = services(request)
    try:
        return atlas_data.build(s.db.catalog(), s.library.display, scope, s.atlas.columns)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


def _ensure_job(request: Request) -> None:
    s = services(request)
    catalog = s.db.catalog()
    if jobs.active(catalog, JobKind.ATLAS, None) is None:
        jobs.submit(catalog, JobKind.ATLAS, None, {})
        s.runner.wake()


@router.get("")
def atlas(request: Request, scope: str = "library") -> Response:
    """Кадры области столбцами, группы, клетки миниатюр, страницы, раскладки."""
    s = services(request)
    a = _atlas(request, scope)
    st = s.atlas.stamp(s.db.catalog(), s.library.display, a)
    _, exact = s.atlas.similarity_positions(s.db.catalog(), s.library.display, a)
    cells, pages = s.atlas.page_info(a)
    if not exact or any(c < 0 for c in cells) or not all(p["ready"] for p in pages):
        _ensure_job(request)  # досчитать раскладку и миниатюры; страница пока — что есть
    cells_key = hashlib.blake2b(str(cells).encode(), digest_size=8).hexdigest()
    pages_key = "".join(f"{p['page']}{p['version']}" for p in pages)
    etag = f'"{a.revision}-{st.stamp}-{int(exact)}-{cells_key}-{pages_key[-16:]}"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    zipped = "gzip" in request.headers.get("accept-encoding", "")
    key = (etag, zipped)
    encoded = _bodies.get(key)
    if encoded is None:
        body = atlas_data.to_json(a, s.atlas.available(a))
        body["photos"]["cell"] = cells
        body["pages"] = pages
        body["texture"] = {"cell": T.CELL, "per_row": T.PER_ROW, "page": T.PAGE}
        body["vectors"] = st.role
        body["exact"] = exact
        encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        if zipped:
            encoded = gzip.compress(encoded, compresslevel=6)
        _bodies[key] = encoded
        while len(_bodies) > 8:
            _bodies.pop(next(iter(_bodies)))
    headers = {"ETag": etag, "Cache-Control": "no-cache", "Vary": "Accept-Encoding"}
    if zipped:
        headers["Content-Encoding"] = "gzip"
    return Response(encoded, media_type="application/json", headers=headers)


@router.get("/layout/{name}")
def layout(name: str, request: Request, scope: str = "library") -> Response:
    """Позиции кадров области (Float32 N×3, порядок — как `photos.id`); 404 — раскладки нет
    (людей нет, GPS нет)."""
    if name not in L.NAMES:
        raise HTTPException(404, f"нет раскладки {name}")
    s = services(request)
    a = _atlas(request, scope)
    pos, exact = s.atlas.layout(s.db.catalog(), s.library.display, a, name)
    if pos is None:
        why = {"people": "узнавание людей выключено или людей нет", "places": "у кадров нет GPS"}
        raise HTTPException(404, why.get(name, "раскладки нет"))
    data = pos.astype("<f4").tobytes()
    etag = f'"{name}-{hashlib.blake2b(data, digest_size=10).hexdigest()}"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    headers = {"ETag": etag, "Cache-Control": "no-cache", "X-Atlas-Exact": "1" if exact else "0"}
    return Response(data, media_type="application/octet-stream", headers=headers)


@router.get("/page/{page}")
def page(page: int, request: Request, v: str = Query(min_length=1, max_length=64)) -> FileResponse:
    path = services(request).atlas.page_file(page, v)
    if path is None:
        raise HTTPException(404, "страницы этой версии нет (ещё строится или устарела)")
    return FileResponse(path, media_type="image/jpeg", headers=FOREVER)


@router.post("/refresh")
def refresh(request: Request) -> dict[str, Any]:
    """Досчитать Атлас сейчас (раскладка, миниатюры)."""
    _ensure_job(request)
    return {"queued": True}


class View(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    hash: str = Field(min_length=1, max_length=4000)  # адрес вида: #/atlas?…


class Views(BaseModel):
    views: list[View] = Field(max_length=200)


@router.get("/views")
def get_views(request: Request) -> dict[str, Any]:
    """Сохранённые виды — на сервере: общие для всех устройств."""
    raw = services(request).db.catalog().setting(VIEWS_KEY)
    return {"views": json.loads(raw) if raw else []}


@router.put("/views")
def put_views(body: Views, request: Request) -> dict[str, Any]:
    views = [v.model_dump() for v in body.views]
    services(request).db.catalog().set_setting(VIEWS_KEY, json.dumps(views, ensure_ascii=False))
    return {"views": views}
