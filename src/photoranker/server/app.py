"""Приложение сервера: API v1, страница, проверки доступа (docs/SERVER.md, раздел 9).

Кто спрашивает, решается по слушателю, принявшему запрос:
- локальный (127.0.0.1, HTTP) — браузер этой машины работает без сопряжения; заголовок Host
  — только адрес самого сервера (против подмены DNS), изменяющие запросы — только с
  заголовком X-PhotoRanker (его не пошлёт чужая страница в том же браузере: CORS сервер не
  даёт). Приложение рядом приходит с токеном;
- сеть (HTTPS) — без токена (Authorization: Bearer) или cookie сеанса любой запрос к API —
  401; открыты только здоровье, сопряжение и сама страница (она покажет вход). Запросы по
  cookie, меняющие данные, — тоже только с X-PhotoRanker.
Ошибки — {"error": текст} с подходящим кодом, на языке запроса (docs/I18N.md): тексты
обработчиков — через tr(), а текст исключения нижнего слоя, сохранённый по-русски (каталог,
хранилище), обработчики ошибок переводят ещё и через stored().
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.requests import ClientDisconnect

from photoranker.i18n import LanguageMiddleware, lang, stored, tr
from photoranker.pipeline.runner import code_version
from photoranker.server import auth
from photoranker.server.auth import Device
from photoranker.server.objects import Busy, ObjectError, WrongOffset
from photoranker.server.services import Services
from photoranker.server.uploads import Incomplete, UploadError
from photoranker.web import headers
from photoranker.web.library import NotFound
from photoranker.web.statics import RevalidatedStaticFiles

STATIC = Path(__file__).parents[1] / "web" / "static"
CSRF_HEADER = "x-photoranker"
SESSION_COOKIE = "pr_session"
_SAFE = frozenset({"GET", "HEAD", "OPTIONS"})
# без входа в сети: здоровье, сопряжение, страница и её файлы (она сама покажет вход)
_OPEN = frozenset({"/api/v1/health", "/api/v1/pair", "/", "/pair", "/about"})
# JSON-запросы: пакет на 100 000 файлов — около 30 МБ; куски объектов — свой предел
MAX_BODY_BYTES = 64 << 20


@dataclass(frozen=True, slots=True)
class Principal:
    local: bool  # запрос пришёл на локальный слушатель
    device: Device | None  # сопряжённое устройство (токен или cookie)
    cookie: bool = False

    @property
    def device_id(self) -> str | None:
        return None if self.device is None else self.device.id


def principal(request: Request) -> Principal:
    p: Principal = request.state.principal
    return p


def require_local(request: Request) -> Principal:
    """Только с этого компьютера: коды сопряжения, импорт по пути, список устройств."""
    p = principal(request)
    if not p.local:
        raise HTTPException(403, tr("только с компьютера, где запущен сервер"))
    return p


LocalOnly = Annotated[Principal, Depends(require_local)]


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _shown(detail: object) -> object:
    """Текст ошибки на языке запроса: русский текст нижнего слоя — по словарю и шаблонам."""
    return stored(detail) if isinstance(detail, str) else detail


def _too_large() -> JSONResponse:
    return _error(413, tr("тело запроса больше {mb} МБ", mb=MAX_BODY_BYTES >> 20))


def create_app(services: Services, *, local_hosts: Sequence[str]) -> FastAPI:
    config = services.config
    app = FastAPI(
        title="PhotoRanker API",
        version="1",
        docs_url=None,  # интерфейс документации тянет скрипты из сети; схема — openapi.json
        redoc_url=None,
        openapi_url="/api/v1/openapi.json",
    )
    app.state.services = services
    app.mount("/static", RevalidatedStaticFiles(directory=STATIC), name="static")
    hosts = {h.lower() for h in local_hosts}

    def is_network(request: Request) -> bool:
        server = request.scope.get("server")
        return bool(config.network and server and server[1] == config.network_port)

    @app.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = request.url.path
        if request.method not in _SAFE and not path.startswith("/api/v1/objects/"):
            declared = request.headers.get("content-length", "0")
            if not declared.isdigit() or int(declared) > MAX_BODY_BYTES:
                return _too_large()
        network = is_network(request)
        bearer = request.headers.get("authorization", "")
        token = bearer[7:].strip() if bearer.lower().startswith("bearer ") else ""
        cookie = request.cookies.get(SESSION_COOKIE, "") if network else ""
        device = None
        if token or cookie:
            device = auth.authenticate(services.db.catalog(), token or cookie)
            if device is None and path.startswith("/api/"):
                return _error(401, tr("устройство не сопряжено или отозвано"))
        if not network:
            if (request.headers.get("host") or "").lower() not in hosts:
                return _error(403, tr("неизвестный адрес сервера"))
            if request.method not in _SAFE and device is None and not _csrf(request):
                return _error(403, tr("нужен заголовок X-PhotoRanker"))
        else:
            exempt = path in _OPEN or path.startswith("/static/")
            if device is None and not exempt:
                return _error(401, tr("нужно сопряжение с сервером"))
            if cookie and not token and request.method not in _SAFE and not _csrf(request):
                return _error(403, tr("нужен заголовок X-PhotoRanker"))
        request.state.principal = Principal(not network, device, bool(cookie and not token))
        if request.method not in _SAFE and not path.startswith("/api/v1/objects/"):
            # Content-Length может отсутствовать (chunked) или быть недостоверным.
            # Ограничиваем реальные байты до JSON-декодирования; сначала проверен вход.
            chunks = []
            size = 0
            stream = request.stream()
            try:
                while True:
                    try:
                        chunk = await asyncio.wait_for(anext(stream), timeout=60)
                    except StopAsyncIteration:
                        break
                    size += len(chunk)
                    if size > MAX_BODY_BYTES:
                        return _too_large()
                    chunks.append(chunk)
            except TimeoutError:
                return _error(408, tr("истекло время ожидания тела запроса"))
            except ClientDisconnect:
                return _error(400, tr("запрос оборван"))
            # _CachedRequest передаёт сохранённое тело дальше без второго чтения сети.
            request._body = b"".join(chunks)
        return await call_next(request)

    headers.install(app)  # снаружи guard: заголовки и на его отказах

    @app.exception_handler(ObjectError)
    async def object_error(_: Request, exc: ObjectError) -> JSONResponse:
        headers = {"Upload-Offset": str(exc.received)} if isinstance(exc, WrongOffset) else None
        if isinstance(exc, Busy):
            headers = {"Retry-After": "5"}
        return JSONResponse({"error": _shown(str(exc))}, status_code=exc.status, headers=headers)

    @app.exception_handler(UploadError)
    async def upload_error(_: Request, exc: UploadError) -> JSONResponse:
        body: dict[str, object] = {"error": _shown(str(exc))}
        if isinstance(exc, Incomplete):
            body["missing"] = exc.missing
        return JSONResponse(body, status_code=exc.status)

    @app.exception_handler(NotFound)
    async def not_found(_: Request, exc: NotFound) -> JSONResponse:
        return _error(404, str(_shown(str(exc.args[0]))))

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            {"error": _shown(exc.detail)}, status_code=exc.status_code, headers=exc.headers
        )

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        detail = "; ".join(
            f"{'.'.join(str(x) for x in e.get('loc', ())[1:])}: {e.get('msg')}"
            for e in exc.errors()
        )
        return _error(422, detail or tr("неверный запрос"))

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> Response:
        # карта импортов страницы — встроенный скрипт: в политике — по хэшу
        return headers.page((STATIC / "ui" / "index.html").read_text(encoding="utf-8"))

    @app.get("/about", response_class=HTMLResponse, include_in_schema=False)
    def about() -> str:
        import html

        import photoranker

        source = Path(photoranker.__file__).resolve().parent
        title = html.escape(tr("О программе"))
        license_text = html.escape(
            tr(
                "Свободная программа: GNU Affero General Public License версии 3 или любой более"
                " поздней (AGPL-3.0-or-later). Вы можете изучать, изменять и распространять её на"
                " условиях этой лицензии; полный текст — в файле LICENSE."
            )
        )
        code = f"<code>{html.escape(str(source))}</code>"
        source_text = tr("Исходный код этой копии: {path}", path=code)
        back = html.escape(tr("← к библиотеке"))
        return (
            f"<!doctype html><html lang={lang()}><meta charset=utf-8><title>{title}</title>"
            "<body style='font:16px system-ui;max-width:42rem;margin:2rem auto;line-height:1.5'>"
            f"<h1>PhotoRanker {html.escape(code_version())}</h1>"
            f"<p>{license_text}</p><p>{source_text}</p><p><a href='/'>{back}</a></p>"
        )

    from photoranker.server.api import (
        app_updates,
        atlas,
        devices,
        events,
        folders,
        groups,
        jobs,
        manifest,
        media,
        restore,
        shoots,
        system,
        trace,
        uploads,
    )

    for module in (
        system, devices, shoots, jobs, media, events, uploads, manifest, groups, app_updates, atlas,
        restore, trace, folders,
    ):  # fmt: skip
        app.include_router(module.router)
    app.include_router(devices.page)
    # язык запроса — снаружи всего: и отказы guard выходят на языке страницы
    app.add_middleware(LanguageMiddleware)
    return app


def _csrf(request: Request) -> bool:
    return request.headers.get(CSRF_HEADER) == "1"
