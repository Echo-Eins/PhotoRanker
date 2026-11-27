"""Манифест съёмки и правка групп (docs/SERVER.md, раздел 7; PLATFORM, раздел 4).

Ответ кэшируется по ревизии и языку запроса (причины решений, имена групп и находки — на
языке страницы, docs/I18N.md): любая запись, меняющая манифест, поднимает ревизию съёмки, и
приложение, опрашивающее по ETag, получает 304, пока ничего не изменилось. JSON и CSV
сжимаются gzip, если клиент это принимает."""

import gzip
import json
import threading
from collections import OrderedDict
from functools import cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query, Request, Response

import photoranker
from photoranker.domain.photo import ShootId
from photoranker.i18n import lang, tr
from photoranker.pipeline.runner import code_version
from photoranker.server import manifest as mf
from photoranker.server.api import services
from photoranker.server.app import principal

router = APIRouter(prefix="/api/v1", tags=["манифест"])  # i18n: нет
SCHEMA_FILE = Path(__file__).parents[1] / "schemas" / "manifest-v1.json"
CACHE_SIZE = 16
GZIP_MIN_BYTES = 1024


@cache
def schema() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    return data


def validate(manifest: dict[str, Any]) -> None:
    """Проверка схемой; нарушение — ошибка сервера (500): клиенту не отдаётся то, что он
    не обязан понимать."""
    from jsonschema import Draft202012Validator

    errors = sorted(Draft202012Validator(schema()).iter_errors(manifest), key=lambda e: e.path)
    if errors:
        first = errors[0]
        where = "/".join(str(x) for x in first.absolute_path)
        raise RuntimeError(f"манифест не прошёл схему: {where}: {first.message}")  # i18n: нет


class _Cache:
    def __init__(self) -> None:
        self._items: OrderedDict[tuple[object, ...], bytes] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[object, ...]) -> bytes | None:
        with self._lock:
            body = self._items.get(key)
            if body is not None:
                self._items.move_to_end(key)
            return body

    def put(self, key: tuple[object, ...], body: bytes) -> None:
        with self._lock:
            self._items[key] = body
            while len(self._items) > CACHE_SIZE:
                self._items.popitem(last=False)


_cache = _Cache()


@router.get("/schemas/manifest-v1.json")
def manifest_schema() -> dict[str, Any]:
    return schema()


@router.get("/shoots/{shoot_id}/manifest")
def manifest(
    shoot_id: str,
    request: Request,
    format: Literal["json", "csv"] = "json",
    since: int | None = Query(default=None, ge=0),
) -> Response:
    """Манифест целиком или разница с ревизии since (?since=R)."""
    s = services(request)
    who = principal(request)
    catalog = s.db.catalog()
    shoot = catalog.shoot_by_id(ShootId(shoot_id))
    if shoot is None:
        raise HTTPException(404, tr("нет съёмки {id}", id=repr(shoot_id)))
    display = s.library.display
    shoot = mf.refresh(catalog, shoot, display)
    if who.device is not None:
        requester = mf.Requester(who.device.id, who.device.name, who.local)
    else:
        requester = mf.Requester("local", s.config.name, True)
    language = lang()
    etag = f'"{shoot.id}.{shoot.revision}.{since}.{format}.{requester.device_id}.{language}"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    key = (shoot.id, shoot.revision, since, format, requester, language)
    body = _cache.get(key)
    if body is None:
        data = mf.build(
            catalog,
            shoot,
            display=display,
            requester=requester,
            server={
                "name": s.config.name,
                "version": photoranker.__version__,
                "code": code_version(),
            },
            since=since,
        )
        if s.config.strict:
            validate(data)
        if format == "csv":
            body = mf.to_csv(data)
        else:
            body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        _cache.put(key, body)
    headers = {"ETag": etag, "Vary": "Accept-Encoding", "Cache-Control": "no-cache"}
    if format == "csv":
        media = "text/csv; charset=utf-8"
        name = f"{shoot.name}.csv"
        headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(name, safe='')}"
    else:
        media = "application/json"
    if len(body) >= GZIP_MIN_BYTES and "gzip" in request.headers.get("accept-encoding", ""):
        body = gzip.compress(body, compresslevel=6)
        headers["Content-Encoding"] = "gzip"
    return Response(body, media_type=media, headers=headers)
