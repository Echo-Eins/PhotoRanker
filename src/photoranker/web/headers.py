"""Заголовки безопасности страниц и API (docs/SERVER.md, раздел 10): защита в глубину —
страница и так не грузит ничего извне, а заголовки не дают сделать это и чужому коду.

- Content-Security-Policy: скрипты, стили, картинки и запросы — только со своего адреса
  (стили — и встроенные: шаблоны страниц ставят style=…; картинки — и data:, blob:
  для значков и холста); ipc: и http://ipc.localhost — мост окна приложения на ПК (Tauri)
  со страницы сервера; во фрейм страницу не вставить (frame-ancestors 'none').
- X-Content-Type-Options: тип ответа — как объявлен, без угадывания.
- X-Frame-Options: то же, что frame-ancestors, для старых браузеров.
- Referrer-Policy: адрес страницы (с hash кадра) не уходит на чужие адреса.
- Permissions-Policy: камера, микрофон и геолокация странице не нужны.
"""

from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response

CSP = "; ".join(
    (
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:",
        "media-src 'self' blob:",
        "font-src 'self'",
        "connect-src 'self' ipc: http://ipc.localhost",
        "worker-src 'self' blob:",
        "frame-ancestors 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "object-src 'none'",
    )
)

HEADERS: dict[str, str] = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


def apply(response: Response) -> Response:
    for name, value in HEADERS.items():
        response.headers.setdefault(name, value)
    return response


def install(app: FastAPI) -> None:
    """Заголовки на каждом ответе приложения, включая ошибки и файлы."""

    @app.middleware("http")
    async def security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        return apply(await call_next(request))
