"""Локальный веб-интерфейс отбора (FastAPI): библиотека, сетка съёмки, просмотр кадра со
слоями анализа, сравнение, экспорт. Логика — в library.py и jobs.py, здесь — HTTP.

Маршруты:
    GET  /                                  страница (одностраничное приложение)
    GET  /api/env                           версия, что доступно для анализа
    GET  /api/shoots                        съёмки со сводкой анализа и отбора
    POST /api/shoots                        импорт папки (фоновая задача)
    GET  /api/shoots/{id}/photos            кадры съёмки: сводки для сетки
    GET  /api/shoots/{id}/photo?path=…      подробности кадра для слоёв
    PUT  /api/shoots/{id}/decisions         решения отбора (флаг, звёзды), пачкой
    POST /api/shoots/{id}/analyze           анализ (фоновая задача)
    POST /api/shoots/{id}/export            копирование отобранного (фоновая задача)
    GET  /api/shoots/{id}/export.txt        список отобранного — пути файлов
    GET  /api/jobs                          задачи
    POST /api/jobs/{id}/cancel              остановить задачу
    GET  /api/preview/{photo}?max=N         превью (по содержимому: кэшируется навсегда)
    GET  /api/original/{photo}              оригинал — для 100 %
    GET  /api/heatmap/{photo}.png?measure=  карта резкости: плитка — пиксель
    GET  /about                             версия, лицензия, исходный код (AGPL § 13)

Сервер локальный (127.0.0.1), но страницы других сайтов в том же браузере могут слать
ему запросы. Поэтому: заголовок Host — только адрес самого сервера (против подмены DNS),
а изменяющие запросы — только с заголовком X-PhotoRanker, который браузер не отправит
с чужой страницы без разрешения CORS (его сервер не даёт).
"""

import html
import threading
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

import photoranker
from photoranker.domain.decisions import MAX_RATING
from photoranker.domain.photo import ImageFormat
from photoranker.pipeline.runner import code_version
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.web.jobs import Jobs, analyze_task, export_task, ingest_task
from photoranker.web.library import Library, NotFound
from photoranker.web.previews import PREVIEW_SIZES, PreviewCache
from photoranker.web.statics import RevalidatedStaticFiles

STATIC = Path(__file__).parent / "static"
UI = STATIC / "ui"
_MEDIA = {ImageFormat.JPEG: "image/jpeg", ImageFormat.PNG: "image/png"}
CSRF_HEADER = "x-photoranker"
_SAFE = {"GET", "HEAD", "OPTIONS"}


class FolderIn(BaseModel):
    folder: str = Field(min_length=1, max_length=4096)
    name: str | None = Field(default=None, max_length=200)


class DecisionIn(BaseModel):
    path: str = Field(min_length=1, max_length=4096)
    flag: Literal["none", "pick", "reject"] | None = None
    rating: int | None = Field(default=None, ge=0, le=MAX_RATING)


class DecisionsIn(BaseModel):
    items: list[DecisionIn] = Field(min_length=1, max_length=100_000)


class AnalyzeIn(BaseModel):
    force: bool = False


class ExportIn(BaseModel):
    folder: str = Field(min_length=1, max_length=4096)
    which: Literal["picks", "not_rejected", "rated"] = "picks"
    minRating: int = Field(default=1, ge=1, le=MAX_RATING)


class Warmer:
    """Миниатюры открытой съёмки — заранее, в одном фоновом потоке; открытие другой
    съёмки останавливает прогрев прежней."""

    def __init__(self, previews: PreviewCache) -> None:
        self._previews = previews
        self._generation = 0
        self._lock = threading.Lock()

    def warm(self, items: Sequence[Any]) -> None:
        with self._lock:
            self._generation += 1
            generation = self._generation

        def run() -> None:
            for item in items:
                if self._generation != generation:
                    return
                try:
                    self._previews.get(item.record, item.path, PREVIEW_SIZES[0])
                except Exception:  # битый или исчезнувший файл покажется ошибкой на странице
                    continue

        threading.Thread(target=run, name="thumbnails", daemon=True).start()


def create_ui_app(
    library: Library,
    previews: PreviewCache,
    jobs: Jobs,
    setup: Callable[[], AnalysisSetup],
    *,
    allowed_hosts: Sequence[str],
    workers: int,
    warm_up: bool = True,
) -> FastAPI:
    app = FastAPI(title="PhotoRanker", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", RevalidatedStaticFiles(directory=STATIC), name="static")
    hosts = {h.lower() for h in allowed_hosts}
    warmer = Warmer(previews)

    @app.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        host = (request.headers.get("host") or "").lower()
        if host not in hosts:
            return PlainTextResponse("неизвестный адрес сервера", status_code=403)
        if request.method not in _SAFE and request.headers.get(CSRF_HEADER) != "1":
            return PlainTextResponse("нужен заголовок X-PhotoRanker", status_code=403)
        return await call_next(request)

    @app.exception_handler(NotFound)
    async def not_found(_: Request, exc: NotFound) -> JSONResponse:
        return JSONResponse({"error": exc.args[0]}, status_code=404)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (UI / "index.html").read_text(encoding="utf-8")

    @app.get("/api/env")
    def env() -> dict[str, Any]:
        s = setup()
        roles = [st.provides.name for st in s.pipeline.order]
        return {
            "version": code_version(),
            "models": {
                "gpu": s.runtime is not None,
                "faces": "faces" in roles,
                "focus": "focus" in roles,
            },
            "warnings": list(s.warnings),
            "workers": workers,
        }

    @app.get("/api/shoots")
    def shoots() -> dict[str, Any]:
        return {"shoots": library.shoots()}

    @app.post("/api/shoots")
    def add_shoot(body: FolderIn) -> dict[str, Any]:
        folder = Path(body.folder).expanduser()
        name = (body.name or "").strip() or None
        job = jobs.submit(
            "ingest",
            f"импорт {folder.name or folder}",
            None,
            ingest_task(library.catalog_path, folder, name),
            cancellable=False,
        )
        return {"job": job.json()}

    @app.get("/api/shoots/{shoot_id}/photos")
    def photos(shoot_id: str) -> dict[str, Any]:
        data = library.photos(shoot_id)
        if warm_up:
            warmer.warm(library.items(library.shoot(shoot_id)))
        return data

    @app.get("/api/shoots/{shoot_id}/photo")
    def photo(shoot_id: str, path: str = Query(min_length=1)) -> dict[str, Any]:
        return library.photo(shoot_id, path)

    @app.put("/api/shoots/{shoot_id}/decisions")
    def decisions(shoot_id: str, body: DecisionsIn) -> dict[str, Any]:
        return {"items": library.set_decisions(shoot_id, [i.model_dump() for i in body.items])}

    @app.post("/api/shoots/{shoot_id}/analyze")
    def analyze(shoot_id: str, body: AnalyzeIn) -> dict[str, Any]:
        shoot = library.shoot(shoot_id)
        running = jobs.active("analyze", shoot.id)
        if running is not None:
            return {"job": running.json()}
        job = jobs.submit(
            "analyze",
            f"анализ «{shoot.name}»",
            shoot.id,
            analyze_task(library.catalog_path, shoot.id, setup, workers=workers, force=body.force),
        )
        return {"job": job.json()}

    @app.post("/api/shoots/{shoot_id}/export")
    def export(shoot_id: str, body: ExportIn) -> dict[str, Any]:
        shoot = library.shoot(shoot_id)
        dest = Path(body.folder).expanduser()
        if not dest.is_absolute():
            raise HTTPException(422, "укажите полный путь папки")
        job = jobs.submit(
            "export",
            f"экспорт «{shoot.name}» → {dest}",
            shoot.id,
            export_task(library, shoot.id, body.which, body.minRating, dest),
        )
        return {"job": job.json()}

    @app.get("/api/shoots/{shoot_id}/export.txt")
    def export_list(
        shoot_id: str,
        which: Literal["picks", "not_rejected", "rated"] = "picks",
        minRating: int = Query(default=1, ge=1, le=MAX_RATING),
    ) -> PlainTextResponse:
        shoot = library.shoot(shoot_id)
        items = library.selection(shoot_id, which, minRating)
        text = "".join(f"{i.path}\n" for i in items)
        name = f"{shoot.name}-{which}.txt".replace('"', "")
        return PlainTextResponse(
            text,
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name, safe='')}"},
        )

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": jobs.list()}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: int) -> dict[str, Any]:
        try:
            return {"job": jobs.cancel(job_id).json()}
        except KeyError as e:
            raise HTTPException(404, e.args[0]) from e
        except ValueError as e:
            raise HTTPException(409, e.args[0]) from e

    @app.get("/api/preview/{photo_id}")
    def preview(
        photo_id: str, max: int = Query(default=1920, ge=16, le=PREVIEW_SIZES[-1])
    ) -> FileResponse:
        record, source = library.source(photo_id)
        path = previews.get(record, source, max)
        return FileResponse(
            path,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=31536000, immutable"},
        )

    @app.get("/api/original/{photo_id}")
    def original(photo_id: str) -> FileResponse:
        record, source = library.source(photo_id)
        return FileResponse(
            source,
            media_type=_MEDIA[record.format],
            headers={"Cache-Control": "private, max-age=31536000, immutable"},
        )

    @app.get("/api/heatmap/{photo_id}.png")
    def heatmap(
        photo_id: str, measure: Literal["log_ratio", "edge_sigma"] = "log_ratio"
    ) -> Response:
        return Response(
            library.heatmap_png(photo_id, measure),
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=31536000, immutable"},  # адрес с ?v=
        )

    @app.get("/about", response_class=HTMLResponse)
    def about() -> str:
        source = Path(photoranker.__file__).resolve().parent
        return (
            "<!doctype html><meta charset=utf-8><title>О программе</title>"
            "<body style='font:16px system-ui;max-width:42rem;margin:2rem auto;line-height:1.5'>"
            f"<h1>PhotoRanker {html.escape(code_version())}</h1>"
            "<p>Свободная программа: GNU Affero General Public License версии 3 или любой более "
            "поздней (AGPL-3.0-or-later). Вы можете изучать, изменять и распространять её "
            "на условиях этой лицензии; полный текст — в файле LICENSE.</p>"
            f"<p>Исходный код этой копии: <code>{html.escape(str(source))}</code></p>"
            "<p><a href='/'>← к библиотеке</a></p>"
        )

    return app
