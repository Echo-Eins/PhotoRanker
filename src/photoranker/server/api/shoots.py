"""Съёмки, кадры, решения, анализ и экспорт (данные страницы отбора и клиентов)."""

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from photoranker.domain.decisions import MAX_RATING, Disagreement
from photoranker.domain.photo import PhotoId, ShootId
from photoranker.i18n import tr
from photoranker.server import jobs
from photoranker.server.api import services
from photoranker.server.api.folders import clean_path
from photoranker.server.app import STATIC, LocalOnly, principal
from photoranker.server.jobs import JobKind
from photoranker.server.tasks import queue_assessment
from photoranker.storage.catalog import DecisionConflict
from photoranker.web.library import NoAssessment

GRID_THUMB = 320  # миниатюра сетки отбора (shoot.js) — её и прогревать

router = APIRouter(prefix="/api/v1", tags=["съёмки"])  # i18n: нет


class PathShootIn(BaseModel):
    path: str = Field(min_length=1, max_length=4096)
    name: str | None = Field(default=None, max_length=200)
    analyze: bool = False  # сразу за импортом — анализ съёмки


class DecisionFields(BaseModel):
    model_config = ConfigDict(extra="forbid")
    choice: Literal["best", "keep", "reject"] | None = None
    rating: int | None = Field(default=None, ge=0, le=MAX_RATING)
    color: Literal["red", "yellow", "green", "blue", "purple"] | None = None


class DecisionIn(DecisionFields):
    photo_id: str = Field(min_length=1, max_length=64)
    expected: DecisionFields | None = None


class CrossShootDecisionIn(DecisionIn):
    shoot_id: str = Field(min_length=1, max_length=64)


class CrossShootDecisionsIn(BaseModel):
    items: list[CrossShootDecisionIn] = Field(min_length=1, max_length=100_000)


class DecisionsIn(BaseModel):
    items: list[DecisionIn] = Field(min_length=1, max_length=100_000)


class DecisionKey(BaseModel):
    shoot_id: str = Field(min_length=1, max_length=64)
    photo_id: str = Field(min_length=1, max_length=64)


class DecisionKeys(BaseModel):
    items: list[DecisionKey] = Field(min_length=1, max_length=100_000)


class DecisionOut(DecisionFields):
    photo_id: str
    rating: int
    flag: Literal["none", "pick", "reject"]


class ShootDecisionOut(DecisionOut):
    shoot_id: str


class DecisionsOut(BaseModel):
    items: list[DecisionOut]
    revision: int


class ReadDecisionsOut(BaseModel):
    items: list[ShootDecisionOut]


class CrossShootDecisionsOut(ReadDecisionsOut):
    revisions: dict[str, int]


class FeedbackIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["prefer", "not_reject"]
    photo_id: str = Field(min_length=1, max_length=64)
    other_id: str | None = Field(default=None, min_length=1, max_length=64)


class AnalyzeIn(BaseModel):
    force: bool = False
    retry_failed: bool = True


Which = Literal["picks", "not_rejected", "rated"]


class ExportIn(BaseModel):
    folder: str = Field(min_length=1, max_length=4096)
    which: Which = "picks"
    min_rating: int = Field(default=1, ge=1, le=MAX_RATING)
    flat: bool = False  # всё в одну папку, без подпапок съёмки


class PhotosIn(BaseModel):
    """Выборка из Атласа: съёмка → её кадры."""

    photos: dict[str, list[str]] = Field(max_length=2000)
    flat: bool = False


class ExportPhotosIn(PhotosIn):
    folder: str = Field(min_length=1, max_length=4096)


class NamedSelection(PhotosIn):
    name: str = Field(min_length=1, max_length=160)


MAX_EXPORT_PHOTOS = 200_000


def _chosen(body: PhotosIn) -> dict[str, list[str]]:
    chosen = {sid: list(dict.fromkeys(ids)) for sid, ids in body.photos.items() if ids}
    if not chosen:
        raise HTTPException(422, tr("в выборке нет кадров"))
    if sum(len(ids) for ids in chosen.values()) > MAX_EXPORT_PHOTOS:
        raise HTTPException(422, tr("в выборке больше {n} кадров", n=MAX_EXPORT_PHOTOS))
    return chosen


def _visible(request: Request, shoot: dict[str, Any]) -> dict[str, Any]:
    """Папки на диске сервера устройствам сети не показываются (docs/SERVER.md, раздел 9)."""
    return shoot if principal(request).local else {**shoot, "root": None}


@router.get("/shoots")
def list_shoots(request: Request) -> dict[str, Any]:
    return {"shoots": [_visible(request, s) for s in services(request).library.shoots()]}


@router.post("/shoots/{shoot_id}/relocate")
def relocate_shoot(
    shoot_id: str, body: PathShootIn, request: Request, _: LocalOnly
) -> dict[str, Any]:
    s = services(request)
    shoot = s.library.shoot(shoot_id)
    folder = Path(clean_path(body.path)).expanduser()
    if not folder.is_absolute():
        raise HTTPException(422, tr("укажите полный путь папки"))
    job = jobs.submit(
        s.db.catalog(),
        JobKind.INGEST,
        shoot.id,
        {"path": str(folder), "name": shoot.name, "relocate": True},
    )
    s.runner.wake()
    return {"job": job_json(request, job)}


@router.get("/shoots/{shoot_id}/unavailable")
def unavailable(shoot_id: str, request: Request, _: LocalOnly, offset: int = 0) -> dict[str, Any]:
    s = services(request)
    shoot = s.library.shoot(shoot_id)
    rows = s.db.catalog().fetch(
        "SELECT rel_path FROM unavailable WHERE shoot_id=? ORDER BY rel_path, photo_id"
        " LIMIT 101 OFFSET ?",
        (shoot.id, max(0, offset)),
    )
    return {"paths": [r["rel_path"] for r in rows[:100]], "more": len(rows) > 100}


@router.get("/export/sets")
def list_sets(request: Request) -> dict[str, Any]:
    rows = services(request).db.catalog().fetch("SELECT id,name FROM export_sets ORDER BY name,id")
    return {"sets": [dict(row) for row in rows]}


@router.get("/export/sets/{set_id}")
def load_set(set_id: int, request: Request) -> dict[str, Any]:
    row = (
        services(request)
        .db.catalog()
        .fetch_one("SELECT photos FROM export_sets WHERE id=?", (set_id,))
    )
    if row is None:
        raise HTTPException(404, tr("выборка не найдена"))
    return {"photos": json.loads(row["photos"])}


@router.post("/export/sets", status_code=201)
def save_set(body: NamedSelection, request: Request) -> dict[str, Any]:
    chosen = _chosen(body)
    name = body.name.strip()
    if not name:
        raise HTTPException(422, tr("укажите название выборки"))
    try:
        with services(request).db.catalog().transaction() as conn:
            result = conn.execute(
                "INSERT INTO export_sets(name,photos) VALUES (?,?)", (name, json.dumps(chosen))
            )
    except sqlite3.IntegrityError as e:
        raise HTTPException(409, tr("выборка с таким названием уже есть")) from e
    return {"id": result.lastrowid, "name": name}


@router.post("/shoots")
def add_path_shoot(body: PathShootIn, request: Request, _: LocalOnly) -> dict[str, Any]:
    """Режим «по пути»: импорт папки этого компьютера, без загрузки. Только локально: путь
    сервера устройствам сети не раскрывается."""
    s = services(request)
    folder = Path(clean_path(body.path)).expanduser()
    if not folder.anchor:  # «/папка» в Windows — от корня текущего диска, не относительный
        raise HTTPException(422, tr("нужен полный путь папки"))
    params: dict[str, Any] = {"path": str(folder), "name": (body.name or "").strip() or None}
    if body.analyze:
        params["analyze"] = True
    job = jobs.submit(
        s.db.catalog(),
        JobKind.INGEST,
        None,
        params,
        device_id=principal(request).device_id,
    )
    s.runner.wake()
    return {"job": job_json(request, job)}


@router.get("/shoots/{shoot_id}/photos")
def photos(shoot_id: str, request: Request, warm: bool = True) -> dict[str, Any]:
    s = services(request)
    data = s.library.photos(shoot_id)
    data["shoot"] = _visible(request, data["shoot"])
    # оценка устарела после обновления — пересчёт без моделей; страница перечитает съёмку,
    # когда задание закончится
    if (
        data["assessment"] == "stale"
        and queue_assessment(s.db.catalog(), s.library, data["shoot"]["id"]) is not None
    ):
        s.runner.wake()
    if warm and s.warmer is not None:
        s.warmer.submit([p["id"] for p in data["photos"]], [GRID_THUMB])
    return data


@router.post("/demo")
def import_demo(request: Request, local: LocalOnly) -> dict[str, Any]:
    folder = STATIC / "demo"
    if not folder.is_dir():
        raise HTTPException(404, tr("нет такой папки: {path}", path=folder))
    body = PathShootIn(path=str(folder), name="Apolda · 2017", analyze=True)
    return add_path_shoot(body, request, local)


class LibraryChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pinned: bool | None = None
    archived: bool | None = None
    cover: str | None = Field(default=None, max_length=64)


@router.put("/shoots/{shoot_id}/library")
def library_change(shoot_id: str, body: LibraryChange, request: Request) -> dict[str, bool]:
    s = services(request)
    shoot = s.library.shoot(shoot_id)
    if body.cover and not any(i.record.id == body.cover for i in s.library.items(shoot)):
        raise HTTPException(404, tr("Кадр не найден в съёмке"))
    with s.db.catalog().transaction() as conn:
        for field, value in body.model_dump(exclude_unset=True).items():
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (f"library:{shoot.id}:{field}", "1" if value is True else str(value or "")),
            )
    return {"ok": True}


@router.get("/shoots/{shoot_id}/photos/{photo_id}")
def photo(shoot_id: str, photo_id: str, request: Request) -> dict[str, Any]:
    return services(request).library.photo(shoot_id, photo_id)


@router.put("/shoots/{shoot_id}/decisions", response_model=DecisionsOut)
def decisions(shoot_id: str, body: DecisionsIn, request: Request) -> dict[str, Any]:
    """Решения пачкой. Поле, которого нет в элементе, не меняется; choice: null — снять
    выбор, color: null — снять метку."""
    items = [{**i.model_dump(exclude_unset=True), "shoot_id": shoot_id} for i in body.items]
    result = _patch_decisions(items, request)
    return {
        "items": [{k: v for k, v in i.items() if k != "shoot_id"} for i in result["items"]],
        "revision": result["revisions"][shoot_id],
    }


def _patch_decisions(items: list[dict[str, Any]], request: Request) -> dict[str, Any]:
    try:
        return services(request).library.patch_decisions(
            items, device_id=principal(request).device_id
        )
    except DecisionConflict as e:
        raise HTTPException(409, str(e)) from e


class KeywordsIn(BaseModel):
    keywords: list[Annotated[str, Field(max_length=100)]] = Field(max_length=200)


@router.put("/shoots/{shoot_id}/photos/{photo_id}/keywords")
def set_keywords(
    shoot_id: str, photo_id: str, body: KeywordsIn, request: Request
) -> dict[str, Any]:
    """Ключевые слова кадра целиком (пустые и повторы отбрасываются); ответ — что записано и
    новая ревизия съёмки. Нет кадра в съёмке — 404."""
    catalog = services(request).db.catalog()
    try:
        revision = catalog.set_keywords(ShootId(shoot_id), PhotoId(photo_id), body.keywords)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    keywords = catalog.keywords(ShootId(shoot_id)).get(PhotoId(photo_id), ())
    return {"keywords": list(keywords), "revision": revision}


@router.get("/shoots/{shoot_id}/feedback")
def feedback(shoot_id: str, request: Request) -> dict[str, Any]:
    """Несогласия фотографа с оценкой системы (docs/CALIBRATION.md, раздел 6а)."""
    return {"items": services(request).library.feedback(shoot_id)}


@router.post("/shoots/{shoot_id}/feedback")
def add_feedback(shoot_id: str, body: FeedbackIn, request: Request) -> dict[str, Any]:
    """«Этот кадр лучше того, что система поставила выше» (prefer: photo_id лучше other_id)
    или «это не брак» (not_reject); то же самое заменяет прежнее."""
    try:
        item = services(request).library.add_feedback(
            shoot_id,
            Disagreement(body.kind),
            body.photo_id,
            body.other_id,
            device_id=principal(request).device_id,
        )
    except ValueError as e:
        raise HTTPException(409 if isinstance(e, NoAssessment) else 422, str(e)) from e
    return {"item": item}


@router.delete("/shoots/{shoot_id}/feedback/{feedback_id}")
def remove_feedback(shoot_id: str, feedback_id: int, request: Request) -> dict[str, Any]:
    services(request).library.remove_feedback(shoot_id, feedback_id)
    return {"ok": True}


@router.post("/decisions/read", response_model=ReadDecisionsOut)
def read_decisions(body: DecisionKeys, request: Request) -> dict[str, Any]:
    return {"items": services(request).library.read_decisions([i.model_dump() for i in body.items])}


@router.put("/decisions", response_model=CrossShootDecisionsOut)
def cross_shoot_decisions(body: CrossShootDecisionsIn, request: Request) -> dict[str, Any]:
    """Одно выделение Атласа: все съёмки принимаются или отклоняются вместе."""
    return _patch_decisions([i.model_dump(exclude_unset=True) for i in body.items], request)


@router.post("/shoots/{shoot_id}/analyze")
def analyze(shoot_id: str, body: AnalyzeIn, request: Request) -> dict[str, Any]:
    s = services(request)
    shoot = s.library.shoot(shoot_id)
    job = jobs.submit(
        s.db.catalog(),
        JobKind.ANALYZE,
        shoot.id,
        {"force": body.force, "retry_failed": body.retry_failed},
        device_id=principal(request).device_id,
    )
    s.runner.wake()
    return {"job": job_json(request, job)}


@router.post("/shoots/{shoot_id}/refine")
def refine(shoot_id: str, body: AnalyzeIn, request: Request) -> dict[str, Any]:
    """Спорные серии — модели VLM (выбор среди равноценных); force — спросить и там, где
    ответ на тот же состав уже есть. Модель не задана — 409."""
    s = services(request)
    shoot = s.library.shoot(shoot_id)
    if not s.config.vlm_model:
        raise HTTPException(409, tr("модель VLM не задана: photoranker serve --vlm-model ИМЯ"))
    job = jobs.submit(s.db.catalog(), JobKind.REFINE, shoot.id, {"force": body.force})
    s.runner.wake()
    return {"job": job_json(request, job)}


@router.post("/shoots/{shoot_id}/export")
def export(shoot_id: str, body: ExportIn, request: Request, _: LocalOnly) -> dict[str, Any]:
    """Копирование отобранного в папку этого компьютера — только локально."""
    s = services(request)
    shoot = s.library.shoot(shoot_id)
    dest = Path(clean_path(body.folder)).expanduser()
    if not dest.is_absolute():
        raise HTTPException(422, tr("укажите полный путь папки"))
    job = jobs.submit(
        s.db.catalog(),
        JobKind.EXPORT,
        shoot.id,
        {"dest": str(dest), "which": body.which, "min_rating": body.min_rating, "flat": body.flat},
    )
    s.runner.wake()
    return {"job": job_json(request, job)}


@router.post("/export/plan")
def export_plan(body: PhotosIn, request: Request) -> dict[str, Any]:
    """Что выйдет из выборки: кадров, файлов (с RAW), объём, первые имена — для окна экспорта."""
    s = services(request)
    who = principal(request)
    plan = s.library.export_photos(_chosen(body), device_id=who.device_id, flat=body.flat)
    size = 0
    for f in plan.files:
        with contextlib.suppress(OSError):
            size += f.source.stat().st_size
    return {
        "photos": plan.photos,
        "gone": plan.gone,
        "files": len(plan.files),
        "bytes": size,
        "names": [f.name for f in plan.files[:100]],
        "shoots": [{"id": sid, "name": name, "photos": n} for sid, name, n in plan.shoots],
    }


@router.post("/export")
def export_photos(body: ExportPhotosIn, request: Request, _: LocalOnly) -> dict[str, Any]:
    """Выборка из Атласа — в папку этого компьютера (только локально)."""
    s = services(request)
    chosen = _chosen(body)
    for sid in chosen:
        s.library.shoot(sid)  # нет съёмки — 404 сразу, а не ошибкой задания
    dest = Path(clean_path(body.folder)).expanduser()
    if not dest.is_absolute():
        raise HTTPException(422, tr("укажите полный путь папки"))
    job = jobs.submit(
        s.db.catalog(),
        JobKind.EXPORT,
        next(iter(chosen)) if len(chosen) == 1 else None,
        {"dest": str(dest), "photos": chosen, "flat": body.flat},
    )
    s.runner.wake()
    return {"job": job_json(request, job)}


@router.post("/export.txt")
def export_photos_list(body: PhotosIn, request: Request) -> PlainTextResponse:
    """Список выборки: на компьютере сервера — пути файлов, устройствам сети — имена."""
    s = services(request)
    who = principal(request)
    plan = s.library.export_photos(_chosen(body), device_id=who.device_id, flat=body.flat)
    local = who.local and all(
        s.library.shoot(sid).kind.value == "path" for sid in body.photos if body.photos[sid]
    )
    text = "".join(f"{f.source if local else f.name}\n" for f in plan.files)
    return PlainTextResponse(
        text,
        headers={"Content-Disposition": "attachment; filename=photoranker-export.txt"},
    )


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
    files = library.export_files(shoot, items, device_id=who.device_id)
    if who.local and shoot.kind.value == "path":
        lines = [str(f.source) for f in files]
    else:
        lines = [f.name for f in files]
    text = "".join(f"{line}\n" for line in lines)
    name = f"{shoot.name}-{which}.txt".replace('"', "")
    return PlainTextResponse(
        text,
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name, safe='')}"},
    )


def job_json(request: Request, job: jobs.Job) -> dict[str, Any]:
    """Задание для страницы: с заголовком словами (вид и съёмка); сообщение, ошибка и
    предупреждения — на языке запроса."""
    out = jobs.localized(job.json())
    out["title"] = job_title(request, job)
    if not principal(request).local:  # пути на диске сервера — только этому компьютеру
        out["params"] = {k: v for k, v in out["params"].items() if k not in ("path", "dest")}
        if isinstance(out.get("result"), dict):
            out["result"] = {k: v for k, v in out["result"].items() if k != "dest"}
    return out


# вид задания словами — ключи словаря (docs/I18N.md)
_KIND = {
    JobKind.INGEST: "импорт",
    JobKind.ANALYZE: "анализ",
    JobKind.ASSESS: "пересчёт оценки",
    JobKind.REFINE: "спорные серии — модели",
    JobKind.EXPORT: "экспорт",
    JobKind.GC: "очистка хранилища",
    JobKind.GROUPS: "пересчёт групп",
    JobKind.ATLAS: "Атлас: раскладка и миниатюры",
}


def job_title(request: Request, job: jobs.Job) -> str:
    kind = tr(_KIND[job.kind])
    if job.kind is JobKind.INGEST:
        return f"{kind} {Path(str(job.params.get('path', ''))).name}"
    if job.shoot_id is None:
        return kind
    shoot = services(request).db.catalog().shoot_by_id(job.shoot_id)  # type: ignore[arg-type]
    name = shoot.name if shoot else tr("удалённая съёмка")
    return tr("{kind} «{name}»", kind=kind, name=name)
