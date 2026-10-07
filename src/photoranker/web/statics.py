"""Статика страниц: всегда перепроверяется у сервера.

Без Cache-Control браузер кэширует по эвристике (часть «возраста» файла) и после
обновления приложения может взять старые модули JS к новому серверу. no-cache — не «не
хранить», а «перед использованием спросить»: неизменный файл приходит ответом 304 по ETag.
"""

from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope


class RevalidatedStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response
