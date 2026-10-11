"""Съёмки, кадры, решения, анализ и экспорт (данные страницы отбора и клиентов)."""

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from photoranker.domain.decisions import MAX_RATING
from photoranker.domain.photo import ShootId
from photoranker.server import jobs
from photoranker.server.api import services
from photoranker.server.app import LocalOnly, principal
from photoranker.server.jobs import JobKind
from photoranker.web.library import Item
from photoranker.web.previews import PreviewCache

GRID_THUMB = 320  # миниатюра сетки отбора (shoot.js) — её и прогревать

router = APIRouter(prefix="/api/v1", tags=["съёмки"])


class PathShootIn(BaseModel):
    path: str = Field(min_length=1, max_length=4096)
    name: str | None = Field(default=None, max_length=200)


class DecisionIn(BaseModel):
    photo_id: str = Field(min_length=1, max_length=64)
    choice: Literal["best", "keep", "reject"] | None = None
    rating: int | None = Field(default=None, ge=0, le=MAX_RATING)
    color: Literal["red", "yellow", "green", "blue", "purple"] | None = None


class DecisionsIn(BaseModel):
    items: list[DecisionIn] = Field(min_length=1, max_length=100_000)


class AnalyzeIn(BaseModel):
    force: bool = False


Which = Literal["picks", "not_rejected", "rated"]


class ExportIn(BaseModel):
    folder: str = Field(min_length=1, max_length=4096)
    which: Which = "picks"
    min_rating: int = Field(default=1, ge=1, le=MAX_RATING)


class Warmer:
    """Миниатюры открытой съёмки — заранее, в одном фоновом потоке; открытие другой
    съёмки останавливает прогрев прежней."""

    def __init__(self) -> None:
        self._generation = 0
        self._lock = threading.Lock()

    def warm(self, previews: PreviewCache, items: Sequence[Item]) -> None:
        with self._lock:
            self._generation += 1
            generation = self._generation

        def run() -> None:
            for item in items:
                if self._generation != generation:
                    return
                try:
                    previews.get(item.record, item.path, GRID_THUMB)
                except Exception:  # битый или исчезнувший файл покажется ошибкой на странице
                    continue

        threading.Thread(target=run, name="thumbnails", daemon=True).start()


warmer = Warmer()


def _visible(request: Request, shoot: dict[str, Any]) -> dict[str, Any]:
    """Папки на диске сервера устройствам сети не показываются (docs/SERVER.md, раздел 9)."""
    return shoot if principal(request).local else {**shoot, "root": None}


@router.get("/shoots")
def list_shoots(request: Request) -> dict[str, Any]:
    return {"shoots": [_visible(request, s) for s in services(request).library.shoots()]}


@router.post("/shoots")
def add_path_shoot(body: PathShootIn, request: Request, _: LocalOnly) -> dict[str, Any]:
    """Режим «по пути»: импорт папки этого компьютера, без загрузки. Только локально: путь
    сервера устройствам сети не раскрывается."""
    s = services(request)
    folder = Path(body.path).expanduser()
    job = jobs.submit(
        s.db.catalog(),
        JobKind.INGEST,
        None,
        {"path": str(folder), "name": (body.name or "").strip() or None},
        device_id=principal(request).device_id,
    )
    s.runner.wake()
    return {"job": job_json(request, job)}


@router.get("/shoots/{shoot_id}/photos")
def photos(shoot_id: str, request: Request, warm: bool = True) -> dict[str, Any]:
    s = services(request)
    data = s.library.photos(shoot_id)
    data["shoot"] = _visible(request, data["shoot"])
    if warm:
        warmer.warm(s.previews, s.library.items(s.library.shoot(shoot_id)))
    return data


@router.get("/shoots/{shoot_id}/photos/{photo_id}")
def photo(shoot_id: str, photo_id: str, request: Request) -> dict[str, Any]:
    return services(request).library.photo(shoot_id, photo_id)


@router.put("/shoots/{shoot_id}/decisions")
def decisions(shoot_id: str, body: DecisionsIn, request: Request) -> dict[str, Any]:
    """Решения пачкой. Поле, которого нет в элементе, не меняется; choice: null — снять
    выбор, color: null — снять метку."""
    items = [i.model_dump(include=i.model_fields_set | {"photo_id"}) for i in body.items]
    s = services(request)
    written = s.library.set_decisions(shoot_id, items, device_id=principal(request).device_id)
    # ревизия после записи: страница по ней узнаёт своё же событие revision и не перечитывает
    return {"items": written, "revision": s.db.catalog().revision(ShootId(shoot_id))}


@router.post("/shoots/{shoot_id}/analyze")
def analyze(shoot_id: str, body: AnalyzeIn, request: Request) -> dict[str, Any]:
    s = services(request)
    shoot = s.library.shoot(shoot_id)
    job = jobs.submit(
        s.db.catalog(),
        JobKind.ANALYZE,
        shoot.id,
        {"force": body.force},
        device_id=principal(request).device_id,
    )
    s.runner.wake()
    return {"job": job_json(request, job)}


@router.post("/shoots/{shoot_id}/export")
def export(shoot_id: str, body: ExportIn, request: Request, _: LocalOnly) -> dict[str, Any]:
    """Копирование отобранного в папку этого компьютера — только локально."""
    s = services(request)
    shoot = s.library.shoot(shoot_id)
    dest = Path(body.folder).expanduser()
    if not dest.is_absolute():
        raise HTTPException(422, "укажите полный путь папки")
    job = jobs.submit(
        s.db.catalog(),
        JobKind.EXPORT,
        shoot.id,
        {"dest": str(dest), "which": body.which, "min_rating": body.min_rating},
    )
    s.runner.wake()
    return {"job": job_json(request, job)}


@router.get("/shoots/{shoot_id}/export.txt")
def export_list(
    shoot_id: str,
    request: Request,
    which: Which = "picks",
    min_rating: int = Query(default=1, ge=1, le=MAX_RATING),
) -> PlainTextResponse:
    library = services(request).library
    who = principal(request)
    shoot = library.shoot(shoot_id)
    items = library.selection(shoot_id, which, min_rating)
    if who.local:  # полные пути: список для скриптов на этом компьютере
        lines = [library.display_path(shoot, i) for i in items]
    else:  # устройству — имена, как при экспорте (путь сервера не раскрывается)
        lines = [f.name for f in library.export_files(shoot, items, device_id=who.device_id)]
    text = "".join(f"{line}\n" for line in lines)
    name = f"{shoot.name}-{which}.txt".replace('"', "")
    return PlainTextResponse(
        text,
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name, safe='')}"},
    )


def job_json(request: Request, job: jobs.Job) -> dict[str, Any]:
    """Задание для страницы: с заголовком словами (вид и съёмка)."""
    out = job.json()
    out["title"] = job_title(request, job)
    if not principal(request).local:  # пути на диске сервера — только этому компьютеру
        out["params"] = {k: v for k, v in out["params"].items() if k not in ("path", "dest")}
        if isinstance(out.get("result"), dict):
            out["result"] = {k: v for k, v in out["result"].items() if k != "dest"}
    return out


_KIND = {
    JobKind.INGEST: "импорт",
    JobKind.ANALYZE: "анализ",
    JobKind.EXPORT: "экспорт",
    JobKind.GC: "очистка хранилища",
    JobKind.GROUPS: "пересчёт групп",
    JobKind.ATLAS: "Атлас: раскладка и миниатюры",
}


def job_title(request: Request, job: jobs.Job) -> str:
    kind = _KIND[job.kind]
    if job.kind is JobKind.INGEST:
        return f"{kind} {Path(str(job.params.get('path', ''))).name}"
    if job.shoot_id is None:
        return kind
    shoot = services(request).db.catalog().shoot_by_id(job.shoot_id)  # type: ignore[arg-type]
    return f"{kind} «{shoot.name if shoot else 'удалённая съёмка'}»"
