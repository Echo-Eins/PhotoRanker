"""Группы и правки пользователя (docs/GROUPS.md, разделы 3 и 9).

Правка вычисляемой группы (серия, событие, место, сгусток, человек) записывается связью
между кадрами и применяется при пересчёте: у серий — анализом съёмки (серии и выбор лучшего
пересчитываются по исправленной серии, кадры берутся из кэша), у видов библиотеки —
заданием пересчёта групп. Ответ — сразу; новый состав приходит событием revision."""

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from photoranker.domain.photo import ShootId
from photoranker.i18n import tr
from photoranker.server import albums, jobs
from photoranker.server import groups as G
from photoranker.server.api import services
from photoranker.server.app import LocalOnly, principal
from photoranker.server.groups import EditError, Group, GroupKind, shown_name
from photoranker.server.jobs import JobKind

router = APIRouter(prefix="/api/v1", tags=["группы"])  # i18n: нет


def group_json(g: Group) -> dict[str, Any]:
    return {
        "id": g.id,
        "kind": g.kind.value,
        "shoot_id": g.shoot_id,
        "name": shown_name(g.name, g.name_source),
        "name_source": g.name_source,
        "parent": g.parent,
        "size": len(g.members),
        "photos": list(g.members),
        "units": list(g.units) if g.kind is GroupKind.PERSON else None,
    }


def _group(request: Request, group_id: str) -> Group:
    g = G.group(services(request).db.catalog(), group_id)
    if g is None:
        raise HTTPException(404, tr("нет группы {id}", id=repr(group_id)))
    return g


def regroup(request: Request, g: Group) -> None:
    """Пересчитать вид группы после правки."""
    s = services(request)
    catalog = s.db.catalog()
    if g.kind is GroupKind.SERIES and g.shoot_id is not None:
        jobs.submit(catalog, JobKind.ANALYZE, ShootId(g.shoot_id), {}, merge_running=False)
    elif g.shoot_id is None:
        jobs.submit(catalog, JobKind.GROUPS, None, {}, merge_running=False)
    else:  # события съёмки — без моделей, тем же заданием групп
        jobs.submit(catalog, JobKind.GROUPS, ShootId(g.shoot_id), {}, merge_running=False)
    s.runner.wake()


@router.get("/groups")
def list_groups(
    request: Request, shoot_id: str | None = None, kind: GroupKind | None = None
) -> dict[str, Any]:
    """Группы съёмки (shoot_id) или библиотеки (без него). Группы съёмки сначала сверяются
    с последним расчётом серий и событий (как у манифеста): съёмка, посчитанная командной
    строкой, иначе осталась бы без групп, и правку серии было бы некуда записать."""
    s = services(request)
    catalog = s.db.catalog()
    shoot = None if shoot_id is None else ShootId(shoot_id)
    if shoot is not None and catalog.shoot_by_id(shoot) is not None:
        from photoranker.server.regroup import refresh_shoot

        refresh_shoot(catalog, shoot, s.library.display)
    return {"groups": [group_json(g) for g in G.groups(catalog, shoot, kind)]}


@router.get("/groups/{group_id}")
def get_group(group_id: str, request: Request) -> dict[str, Any]:
    """Группа и её кадры; у альбома состав вычисляется по всей библиотеке."""
    g = _group(request, group_id)
    out = group_json(g)
    if g.kind is GroupKind.ALBUM:
        s = services(request)
        photos = albums.evaluate(s.db.catalog(), s.library.display, str(g.extra.get("rule", "")))
        out |= {"photos": photos, "size": len(photos), "rule": g.extra.get("rule")}
    return {"group": out}


@router.get("/query")
def check_query(
    request: Request,
    q: str,
    limit: int = Query(
        500,
        ge=0,
        description="кадров в ответе; 0 — все (подсветка в Атласе)",  # i18n: нет
    ),
) -> dict[str, Any]:
    """Проверить запрос альбома: ошибка с местом или число найденных кадров библиотеки.
    Факты кадров — из кэша по ревизиям съёмок: запрос при наборе — миллисекунды."""
    from photoranker.server.query import QueryError

    s = services(request)
    try:
        photos = albums.evaluate(s.db.catalog(), s.library.display, q)
    except QueryError as e:
        return {"ok": False, "error": e.message, "position": e.position}
    return {"ok": True, "count": len(photos), "photos": photos[:limit] if limit else photos}


class GroupPatch(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    rule: str | None = Field(default=None, max_length=2000)


@router.patch("/groups/{group_id}")
def patch_group(group_id: str, body: GroupPatch, request: Request) -> dict[str, Any]:
    """Имя группы от пользователя (пустое — вернуть автоматическое); у альбома — запрос."""
    catalog = services(request).db.catalog()
    try:
        g = _group(request, group_id)
        if body.rule is not None:
            g = albums.set_rule(catalog, group_id, body.rule)
        if body.name is not None:
            g = G.rename(catalog, group_id, body.name)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    except EditError as e:
        raise HTTPException(400, str(e)) from e
    return {"group": group_json(g)}


class PhotosIn(BaseModel):
    add: list[str] = Field(default_factory=list, max_length=10_000)
    remove: list[str] = Field(default_factory=list, max_length=10_000)


@router.post("/groups/{group_id}/photos")
def edit_photos(group_id: str, body: PhotosIn, request: Request) -> dict[str, Any]:
    """Перенести кадры в группу и убрать из неё; у людей — единицы «photo_id#лицо». У ручной
    коллекции — просто её состав."""
    catalog = services(request).db.catalog()
    g = _group(request, group_id)
    device = principal(request).device_id
    try:
        if g.kind is GroupKind.MANUAL:
            return {
                "group": group_json(G.set_manual(catalog, g.id, add=body.add, remove=body.remove)),
                "edits": [],
            }
        ids = G.move_into(catalog, g, body.add, device_id=device) if body.add else []
        ids += G.remove_from(catalog, g, body.remove, device_id=device) if body.remove else []
    except EditError as e:
        raise HTTPException(400, str(e)) from e
    regroup(request, g)
    return {"group": group_json(g), "edits": ids}


class MergeIn(BaseModel):
    into: str = Field(min_length=1, max_length=64)


@router.post("/groups/{group_id}/merge")
def merge(group_id: str, body: MergeIn, request: Request) -> dict[str, Any]:
    g, target = _group(request, group_id), _group(request, body.into)
    try:
        ids = G.merge_into(
            services(request).db.catalog(), g, target, device_id=principal(request).device_id
        )
    except EditError as e:
        raise HTTPException(400, str(e)) from e
    regroup(request, target)
    return {"edits": ids}


class SplitIn(BaseModel):
    photos: list[str] = Field(min_length=1, max_length=10_000)


@router.post("/groups/{group_id}/split")
def split(group_id: str, body: SplitIn, request: Request) -> dict[str, Any]:
    g = _group(request, group_id)
    try:
        ids = G.split(
            services(request).db.catalog(), g, body.photos, device_id=principal(request).device_id
        )
    except EditError as e:
        raise HTTPException(400, str(e)) from e
    regroup(request, g)
    return {"edits": ids}


class CreateIn(BaseModel):
    kind: Literal["manual", "album"]
    name: str = Field(min_length=1, max_length=200)
    photos: list[str] = Field(default_factory=list, max_length=100_000)
    rule: str | None = Field(default=None, max_length=2000)


@router.post("/groups")
def create(body: CreateIn, request: Request) -> dict[str, Any]:
    """Ручная коллекция или умный альбом библиотеки."""
    catalog = services(request).db.catalog()
    try:
        if body.kind == "album":
            g = albums.create(catalog, body.name, body.rule or "")
        else:
            g = G.create_manual(catalog, body.name, body.photos)
    except EditError as e:
        raise HTTPException(400, str(e)) from e
    return {"group": group_json(g)}


@router.delete("/groups/{group_id}")
def delete(group_id: str, request: Request) -> dict[str, Any]:
    try:
        G.delete_group(services(request).db.catalog(), group_id)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    except EditError as e:
        raise HTTPException(400, str(e)) from e
    return {"deleted": group_id}


@router.get("/edits")
def list_edits(request: Request, scope: str, kind: GroupKind) -> dict[str, Any]:
    edits = services(request).db.catalog().edits(scope, kind.value)
    return {
        "edits": [
            {"id": e.id, "op": e.op.value, "unit": e.unit, "anchor": e.anchor, "at": e.at}
            for e in edits
        ]
    }


@router.delete("/edits/{edit_id}")
def undo_edit(edit_id: int, request: Request) -> dict[str, Any]:
    """Отменить правку: состав вернётся к автоматике при пересчёте."""
    catalog = services(request).db.catalog()
    found = catalog.delete_edit(edit_id)
    if found is None:
        raise HTTPException(404, tr("нет правки {id}", id=edit_id))
    scope, kind = found
    s = services(request)
    shoot = ShootId(scope.removeprefix("shoot:")) if scope.startswith("shoot:") else None
    if kind == GroupKind.SERIES and shoot is not None:
        jobs.submit(catalog, JobKind.ANALYZE, shoot, {}, merge_running=False)
    else:
        jobs.submit(catalog, JobKind.GROUPS, shoot, {}, merge_running=False)
    s.runner.wake()
    return {"deleted": edit_id}


class PeopleIn(BaseModel):
    enabled: bool


@router.get("/settings/people")
def people_settings(request: Request) -> dict[str, Any]:
    catalog = services(request).db.catalog()
    from photoranker.server.regroup import people_enabled

    faces = catalog.fetch_one(
        "SELECT count(*) FROM artifacts WHERE role = 'face_embeddings' AND status = 'ok'"
    )
    people = catalog.fetch_one(
        "SELECT count(*) FROM groups WHERE kind = 'person' AND deleted_at IS NULL"
    )
    return {
        "enabled": people_enabled(catalog),
        "photos_with_faces": int(faces[0]) if faces else 0,
        "people": int(people[0]) if people else 0,
    }


@router.put("/settings/people")
def set_people(body: PeopleIn, request: Request, _: LocalOnly) -> dict[str, Any]:
    """Узнавание людей — только с компьютера сервера. Включить — посчитать лица всех съёмок
    (анализ берёт готовое из кэша, считает только эмбеддинги лиц); выключить — стереть всё о
    лицах (раздел 5 GROUPS.md)."""
    from photoranker.server.regroup import PEOPLE_SETTING, erase_people

    s = services(request)
    catalog = s.db.catalog()
    if not body.enabled:
        erased = erase_people(catalog)
        return {"enabled": False, "erased": erased}
    catalog.set_setting(PEOPLE_SETTING, "1")
    for shoot in catalog.shoots():
        jobs.submit(catalog, JobKind.ANALYZE, shoot.id, {}, merge_running=False)
    jobs.submit(catalog, JobKind.GROUPS, None, {})
    s.runner.wake()
    return {"enabled": True}


@router.get("/graph")
def get_graph(
    request: Request,
    scope: str = "library",
    level: Literal["groups", "photos"] = "groups",
    kinds: str | None = None,
    edges: str | None = None,
    cursor: int = 0,
    limit: int = 500,
) -> dict[str, Any]:
    """Граф постранично (docs/GROUPS.md, раздел 7): kinds и edges — через запятую."""
    from photoranker.server.graph import GraphError, build

    if limit < 1 or limit > 5000 or cursor < 0:
        raise HTTPException(400, tr("limit — от 1 до 5000, cursor — не меньше 0"))
    try:
        return build(
            services(request).db.catalog(),
            scope=scope,
            level=level,
            kinds=set(kinds.split(",")) if kinds else None,
            edges=set(edges.split(",")) if edges else None,
            cursor=cursor,
            limit=limit,
        )
    except GraphError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/graph/neighbors")
def graph_neighbors(request: Request, node: str, hops: int = 1, limit: int = 60) -> dict[str, Any]:
    """Соседи кадра или группы на 1–2 шага — локальный граф Атласа."""
    from photoranker.server.graph import GraphError, neighbors

    if limit < 2 or limit > 400:
        raise HTTPException(400, tr("limit — от 2 до 400"))
    try:
        return neighbors(services(request).db.catalog(), node, hops=hops, limit=limit)
    except GraphError as e:
        raise HTTPException(400, str(e)) from e
