"""Локальный веб-сервер страницы разметки (FastAPI).

Маршруты:
    GET  /                       страница
    GET  /static/…               скрипты и стили
    GET  /api/session            кадры, разметка, проверки, прогресс
    PUT  /api/labels             сохранить разметку целиком (с ревизией)
    GET  /api/preview/{i}?max=N  превью кадра i (N округляется до PREVIEW_SIZES)
    GET  /api/original/{i}       оригинал кадра i — для просмотра 100 %
    GET  /about                  версия, лицензия и где исходный код (AGPL § 13)
"""

import html
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

import photoranker
from photoranker.domain.photo import ImageFormat
from photoranker.pipeline.runner import code_version
from photoranker.web import headers
from photoranker.web.previews import PREVIEW_SIZES, PreviewCache
from photoranker.web.session import (
    MAX_COMMENT,
    InvalidLabelsError,
    LabelingSession,
    StaleRevisionError,
    issue_json,
)
from photoranker.web.statics import RevalidatedStaticFiles

STATIC = Path(__file__).parent / "static"
_MEDIA = {
    ImageFormat.JPEG: "image/jpeg",
    ImageFormat.PNG: "image/png",
    ImageFormat.AVIF: "image/avif",
}


class LabelIn(BaseModel):
    file: str
    series: int | None = Field(default=None, ge=1)
    grade: int | None = Field(default=None, ge=1, le=4)
    defects: dict[str, int] = Field(default_factory=dict)
    comment: str = Field(default="", max_length=MAX_COMMENT)


class LabelsIn(BaseModel):
    revision: int
    labels: list[LabelIn]


def create_app(
    session: LabelingSession, previews: PreviewCache, *, warm_up: bool = True
) -> FastAPI:
    app = FastAPI(title="PhotoRanker — разметка", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", RevalidatedStaticFiles(directory=STATIC), name="static")
    headers.install(app)

    def photo(index: int) -> Any:
        if not 0 <= index < len(session.photos):
            raise HTTPException(404, "нет такого кадра")
        return session.photos[index]

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/session")
    def get_session() -> dict[str, Any]:
        return session.snapshot()

    @app.put("/api/labels")
    def put_labels(body: LabelsIn) -> JSONResponse:
        try:
            revision = session.update(body.revision, [item.model_dump() for item in body.labels])
        except StaleRevisionError as e:
            return JSONResponse({"error": str(e), "revision": e.current}, status_code=409)
        except InvalidLabelsError as e:
            return JSONResponse({"error": str(e)}, status_code=422)
        return JSONResponse(
            {
                "revision": revision,
                "issues": [issue_json(i) for i in session.issues()],
                "progress": session.progress(),
            }
        )

    @app.get("/api/preview/{index}")
    def get_preview(
        index: int, max: int = Query(default=1920, ge=16, le=PREVIEW_SIZES[-1])
    ) -> FileResponse:
        p = photo(index)
        path = previews.get(p.record, p.path, max)
        return FileResponse(
            path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"}
        )

    @app.get("/api/original/{index}")
    def get_original(index: int) -> FileResponse:
        p = photo(index)
        if not p.path.exists():
            raise HTTPException(404, f"файл {p.location.rel_path} не найден: съёмку переместили?")
        media = _MEDIA.get(p.record.format)
        if media is None:  # HEIC, RAW — браузер их не покажет: кадр целиком в JPEG
            return FileResponse(
                previews.full(p.record, p.path),
                media_type="image/jpeg",
                headers={"Cache-Control": "private, max-age=3600"},
            )
        return FileResponse(
            p.path, media_type=media, headers={"Cache-Control": "private, max-age=3600"}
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
            "<p><a href='/'>← к разметке</a></p>"
        )

    if warm_up:
        # Миниатюры всей съёмки — заранее, в одном фоновом потоке: первая прокрутка ленты
        # не ждёт десятков декодирований.
        def warm() -> None:
            for p in session.photos:
                try:
                    previews.get(p.record, p.path, PREVIEW_SIZES[0])
                except Exception:  # битый файл покажется ошибкой на странице, не здесь
                    continue

        threading.Thread(target=warm, name="preview-warm-up", daemon=True).start()
    return app
