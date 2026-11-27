"""Атлас (docs/ATLAS.md, раздел 2): данные области, раскладки, страницы миниатюр, виды."""

import hashlib
import json
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from photoranker.atlas import data as atlas_data
from photoranker.atlas import layouts as L
from photoranker.i18n import tr
from photoranker.server import groups as G
from photoranker.server import jobs
from photoranker.server.api import services
from photoranker.server.jobs import JobKind

router = APIRouter(prefix="/api/v1/atlas", tags=["Атлас"])  # i18n: нет
VIEWS_KEY = "atlas.views"
FOREVER = {"Cache-Control": "private, max-age=31536000, immutable"}


def _snapshot(request: Request, scope: str) -> Any:
    s = services(request)
    try:
        scope = atlas_data.normalize_scope(scope)
        return s.atlas.snapshot(s.db.catalog(), s.library.display, scope)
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
def atlas(
    request: Request,
    scope: str = "library",
    since: int | None = Query(
        None,
        ge=0,
        description="seq снимка у клиента — тогда разница",  # i18n: нет
    ),
    base: str | None = Query(None, max_length=32, description="база снимка у клиента"),  # i18n: нет
) -> Response:
    """Кадры области столбцами, группы, клетки миниатюр, страницы, раскладки — из готового
    снимка (сразу; новый собирает фон и сообщает событием `atlas`). С `since` и `base` — только
    изменившиеся и новые строки (`delta.rows`), если тот снимок ещё помнится; иначе целиком."""
    s = services(request)
    snap = _snapshot(request, scope)
    if request.headers.get("if-none-match") == snap.etag:
        return Response(status_code=304, headers={"ETag": snap.etag})
    zipped = "gzip" in request.headers.get("accept-encoding", "")
    encoded = s.atlas.response(snap, since, base, zipped)
    headers = {"ETag": snap.etag, "Cache-Control": "no-cache", "Vary": "Accept-Encoding"}
    if zipped:
        headers["Content-Encoding"] = "gzip"
    return Response(encoded, media_type="application/json", headers=headers)


@router.get("/layout/{name}")
def layout(name: str, request: Request, scope: str = "library") -> Response:
    """Позиции кадров области (Float32 N×3, порядок — как `photos.id` снимка `X-Atlas-Seq`);
    404 — раскладки нет (людей нет, GPS нет)."""
    if name not in L.NAMES:
        raise HTTPException(404, tr("нет раскладки {name}", name=name))
    s = services(request)
    snap = _snapshot(request, scope)
    pos, exact = s.atlas.layout(s.db.catalog(), s.library.display, snap.atlas, name)
    if pos is None:
        why = {"people": "узнавание людей выключено или людей нет", "places": "у кадров нет GPS"}
        raise HTTPException(404, tr(why.get(name, "раскладки нет")))
    data = pos.astype("<f4").tobytes()
    etag = f'"{name}-{snap.base}-{hashlib.blake2b(data, digest_size=10).hexdigest()}"'
    headers = {
        "ETag": etag,
        "Cache-Control": "no-cache",
        "X-Atlas-Exact": "1" if exact else "0",
        "X-Atlas-Seq": str(snap.seq),
        "X-Atlas-Base": snap.base,
    }
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(data, media_type="application/octet-stream", headers=headers)


@router.get("/page/{page}")
def page(
    page: int,
    request: Request,
    v: str = Query(min_length=1, max_length=64),
    small: bool = Query(
        False,
        description="уменьшенная копия (клетка texture.small px)",  # i18n: нет
    ),
) -> FileResponse:
    path = services(request).atlas.page_file(page, v, small)
    if path is None:
        raise HTTPException(404, tr("страницы этой версии нет (ещё строится или устарела)"))
    return FileResponse(path, media_type="image/jpeg", headers=FOREVER)


@router.post("/refresh")
def refresh(request: Request) -> dict[str, Any]:
    """Досчитать Атлас сейчас (полный пересчёт «Сходства», все миниатюры) — заданием."""
    _ensure_job(request)
    services(request).atlas.mark_dirty()
    return {"queued": True}


@router.get("/scopes")
def scopes(request: Request) -> dict[str, Any]:
    """Из чего выбирать область Атласа: съёмки (кадров, первый и последний по часам камеры,
    обложка) и альбомы с коллекциями — прямыми запросами, без сводок съёмок."""
    catalog = services(request).db.catalog()
    rows = catalog.fetch(
        "SELECT s.id, s.name, COUNT(DISTINCT l.photo_id) AS photos,"
        " MIN(p.capture_sort) AS first, MAX(p.capture_sort) AS last, MIN(l.photo_id) AS cover"
        " FROM shoots AS s LEFT JOIN photo_locations AS l ON l.shoot_id = s.id"
        " LEFT JOIN photos AS p ON p.id = l.photo_id GROUP BY s.id ORDER BY s.created_at DESC"
    )
    shoots = [
        {
            "id": r["id"],
            "name": r["name"],
            "photos": r["photos"],
            "first": r["first"],
            "last": r["last"],
            "cover": r["cover"],
        }
        for r in rows
    ]
    collections = []
    for kind in (G.GroupKind.ALBUM, G.GroupKind.MANUAL):
        for g in G.groups(catalog, None, kind):
            size = len(g.members) if kind is G.GroupKind.MANUAL else None
            name = G.shown_name(g.name, g.name_source)
            collections.append({"id": g.id, "kind": kind.value, "name": name, "photos": size})
    return {"shoots": shoots, "collections": collections}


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
