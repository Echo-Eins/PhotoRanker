"""Граф групп и кадров (docs/GROUPS.md, раздел 7; PLATFORM, раздел 5.2) — для Атласа (Ф4) и
клиентов: узлы и рёбра постранично и по уровню детализации. Весь граф библиотеки в 50 000
кадров браузеру не нужен: уровень «группы» — группы и связи между ними, уровень «кадры» —
кадры одной съёмки или одной группы.

Рёбра:
- group_similar — похожие группы (косинус центров, считается при пересчёте групп);
- cooccur — люди вместе на кадре (число общих кадров);
- contains — серия входит в событие;
- member — кадр состоит в группе;
- similar — кадры похожи (k ближайших по смыслу), duplicate — почти дубликат;
- time — соседние по времени кадры одного события (вес — 1 / (1 + пауза в минутах)).
"""

from collections.abc import Sequence
from datetime import datetime
from itertools import pairwise
from typing import Any

from photoranker.domain.photo import ShootId
from photoranker.server.groups import Group, GroupKind, group, groups, library_groups_for
from photoranker.storage.catalog import Catalog, capture_sort_key, shoot_scope

GROUP_EDGES = ("group_similar", "cooccur", "contains")
PHOTO_EDGES = ("member", "similar", "duplicate", "time")
KIND_ORDER = {
    k: i
    for i, k in enumerate(
        ("event", "place", "person", "visual", "animal", "series", "manual", "album")
    )
}


class GraphError(ValueError):
    pass


def _when(t: datetime | None, fallback: str) -> str:
    return t.isoformat() if t is not None else fallback


def _group_node(g: Group) -> dict[str, Any]:
    return {
        "id": g.id,
        "type": "group",
        "kind": g.kind.value,
        "name": g.name,
        "size": len(g.members),
        "cover": g.members[0] if g.members else None,
        "parent": g.parent,
    }


def _in(catalog: Catalog, sql: str, ids: Sequence[str], *params: object) -> list[Any]:
    out: list[Any] = []
    for i in range(0, len(ids), 400):
        chunk = list(ids[i : i + 400])
        out.extend(catalog.fetch(sql.format(",".join("?" * len(chunk))), (*params, *chunk)))
    return out


def build(
    catalog: Catalog,
    *,
    scope: str,
    level: str,
    kinds: set[str] | None = None,
    edges: set[str] | None = None,
    cursor: int = 0,
    limit: int = 500,
) -> dict[str, Any]:
    if level not in ("groups", "photos"):
        raise GraphError("уровень — groups или photos")
    if level == "groups":
        return _groups_level(catalog, scope, kinds, edges, cursor, limit)
    return _photos_level(catalog, scope, edges, cursor, limit)


def _scope_groups(catalog: Catalog, scope: str) -> list[Group]:
    if scope == "library":
        found = groups(catalog, None)
        for each in catalog.shoots():  # события всех съёмок — верхний уровень Атласа
            found += groups(catalog, each.id, GroupKind.EVENT)
        return found
    if scope.startswith("shoot:"):
        sid = ShootId(scope.removeprefix("shoot:"))
        if catalog.shoot_by_id(sid) is None:
            raise GraphError(f"нет съёмки {sid}")
        photos = [loc.photo for loc in catalog.locations(sid)]
        return groups(catalog, sid) + library_groups_for(catalog, photos)
    raise GraphError("область — library или shoot:<id>")


def _groups_level(
    catalog: Catalog,
    scope: str,
    kinds: set[str] | None,
    edges: set[str] | None,
    cursor: int,
    limit: int,
) -> dict[str, Any]:
    found = [
        g
        for g in _scope_groups(catalog, scope)
        if g.kind not in (GroupKind.FINDING, GroupKind.DECISION)
        and (kinds is None or g.kind.value in kinds)
    ]
    found.sort(key=lambda g: (KIND_ORDER.get(g.kind.value, 99), -len(g.members), g.id))
    page = found[cursor : cursor + limit]
    ids = {g.id for g in page}
    known = {g.id for g in found}
    wanted = set(GROUP_EDGES) if edges is None else edges & set(GROUP_EDGES)
    out_edges: list[dict[str, Any]] = []
    stored = [k for k in ("group_similar", "cooccur") if k in wanted]
    if stored and ids:
        rows = _in(
            catalog,
            "SELECT kind, a, b, weight FROM edges WHERE scope = 'library' AND kind IN ("
            + ",".join("?" * len(stored))
            + ") AND a IN ({})",
            sorted(ids),
            *stored,
        )
        out_edges += [
            {"a": r["a"], "b": r["b"], "kind": r["kind"], "weight": r["weight"]}
            for r in rows
            if r["b"] in known
        ]
    if "contains" in wanted:
        out_edges += [
            {"a": g.id, "b": g.parent, "kind": "contains", "weight": 1.0}
            for g in page
            if g.parent is not None and g.parent in known
        ]
    nxt = cursor + limit if cursor + limit < len(found) else None
    return {
        "nodes": [_group_node(g) for g in page],
        "edges": out_edges,
        "next": nxt,
        "total": len(found),
    }


def _photos_level(
    catalog: Catalog, scope: str, edges: set[str] | None, cursor: int, limit: int
) -> dict[str, Any]:
    wanted = set(PHOTO_EDGES) if edges is None else edges & set(PHOTO_EDGES)
    if scope.startswith("shoot:"):
        shoot = ShootId(scope.removeprefix("shoot:"))
        if catalog.shoot_by_id(shoot) is None:
            raise GraphError(f"нет съёмки {shoot}")
        records = {rec.id: rec for _, rec in catalog.shoot_photos(shoot)}
        context = groups(catalog, shoot, GroupKind.SERIES) + groups(catalog, shoot, GroupKind.EVENT)
        shoots = [shoot]
    elif scope.startswith("group:"):
        g = group(catalog, scope.removeprefix("group:"))
        if g is None:
            raise GraphError(f"нет группы {scope.removeprefix('group:')}")
        wanted_ids = set(g.members)
        records = {}
        for each in catalog.shoots():
            for _, rec in catalog.shoot_photos(each.id):
                if rec.id in wanted_ids:
                    records[rec.id] = rec
        context = [g]
        shoots = sorted(
            {
                ShootId(r["shoot_id"])
                for r in _in(
                    catalog,
                    "SELECT DISTINCT shoot_id FROM photo_locations WHERE photo_id IN ({})",
                    list(records),
                )
            }
        )
    else:
        raise GraphError("у уровня photos область — shoot:<id> или group:<id>")
    order = sorted(records, key=lambda p: (capture_sort_key(records[p].capture) or 0.0, p))
    page = order[cursor : cursor + limit]
    ids = set(page)
    nodes = [
        {
            "id": p,
            "type": "photo",
            "kind": "photo",
            "name": _when(records[p].capture.captured_at, p),
            "size": 1,
            "cover": p,
        }
        for p in page
    ]
    out_edges: list[dict[str, Any]] = []
    if "member" in wanted:
        out_edges += [
            {"a": p, "b": g.id, "kind": "member", "weight": 1.0}
            for g in context
            for p in g.members
            if p in ids
        ]
    stored = [k for k in ("similar", "duplicate") if k in wanted]
    if stored and ids:
        scopes = [shoot_scope(s) for s in shoots]
        found_edges = _in(
            catalog,
            "SELECT kind, a, b, weight FROM edges WHERE kind IN ("
            + ",".join("?" * len(stored))
            + ") AND scope IN ("
            + ",".join("?" * len(scopes))
            + ") AND a IN ({})",
            sorted(ids),
            *stored,
            *scopes,
        )
        out_edges += [
            {"a": r["a"], "b": r["b"], "kind": r["kind"], "weight": r["weight"]}
            for r in found_edges
            if r["b"] in records
        ]
    if "time" in wanted:
        for g in context:
            if g.kind is not GroupKind.EVENT:
                continue
            inside = set(g.members)
            ordered = [p for p in order if p in inside]
            for a, b in pairwise(ordered):
                if a not in ids:
                    continue
                ta, tb = capture_sort_key(records[a].capture), capture_sort_key(records[b].capture)
                gap = abs(tb - ta) if ta is not None and tb is not None else None
                weight = 1.0 / (1.0 + gap / 60.0) if gap is not None else 0.0
                out_edges.append({"a": a, "b": b, "kind": "time", "weight": round(weight, 4)})
    nxt = cursor + limit if cursor + limit < len(order) else None
    return {"nodes": nodes, "edges": out_edges, "next": nxt, "total": len(order)}
