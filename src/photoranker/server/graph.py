"""Граф групп и кадров (docs/GROUPS.md, раздел 7; PLATFORM, раздел 5.2) — для Атласа (Ф4) и
клиентов: узлы и рёбра постранично и по уровню детализации. Весь граф библиотеки в 50 000
кадров браузеру не нужен: уровень «группы» — группы и связи между ними, уровень «кадры» —
кадры одной съёмки или одной группы.

Рёбра:
- group_similar — похожие группы (косинус центров, считается при пересчёте групп);
- cooccur — люди вместе на кадре (число общих кадров);
- contains — серия входит в событие;
- member — кадр состоит в группе;
- similar — кадры похожи (k ближайших по DINOv2), duplicate — почти дубликат;
- time — соседние по времени кадры одного события (вес — 1 / (1 + пауза в минутах)).
"""

import threading
from collections import OrderedDict
from collections.abc import Sequence
from datetime import datetime
from itertools import pairwise
from typing import Any

from photoranker.domain.photo import PhotoId, ShootId
from photoranker.i18n import tr
from photoranker.server.groups import (
    Group,
    GroupKind,
    group,
    groups,
    groups_of_photo,
    library_groups_for,
    shown_name,
)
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
        "name": shown_name(g.name, g.name_source),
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
        raise GraphError(tr("уровень — groups или photos"))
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
            raise GraphError(tr("нет съёмки {id}", id=sid))
        photos = [loc.photo for loc in catalog.locations(sid)]
        return groups(catalog, sid) + library_groups_for(catalog, photos)
    raise GraphError(tr("область — library или shoot:<id>"))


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
            raise GraphError(tr("нет съёмки {id}", id=shoot))
        records = {rec.id: rec for _, rec in catalog.shoot_photos(shoot)}
        context = groups(catalog, shoot, GroupKind.SERIES) + groups(catalog, shoot, GroupKind.EVENT)
        shoots = [shoot]
    elif scope.startswith("group:"):
        g = group(catalog, scope.removeprefix("group:"))
        if g is None:
            raise GraphError(tr("нет группы {id}", id=scope.removeprefix("group:")))
        # только кадры группы, которые лежат в съёмках (убранный из всех съёмок — не узел)
        located = _in(
            catalog,
            "SELECT DISTINCT shoot_id, photo_id FROM photo_locations WHERE photo_id IN ({})",
            sorted(set(g.members)),
        )
        records = {
            rec.id: rec
            for pid in sorted({r["photo_id"] for r in located})
            if (rec := catalog.photo(PhotoId(pid))) is not None
        }
        context = [g]
        shoots = sorted({ShootId(r["shoot_id"]) for r in located})
    else:
        raise GraphError(tr("у уровня photos область — shoot:<id> или group:<id>"))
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


NEIGHBOR_KINDS = ("event", "series", "person", "place", "visual", "animal", "manual", "album")


def neighbors(catalog: Catalog, node: str, *, hops: int = 1, limit: int = 60) -> dict[str, Any]:
    """Локальный граф (PLATFORM, 6.4): соседи кадра или группы на 1–2 шага — для панели
    «граф выбранного» Атласа. Кадр: похожие, почти дубликаты, соседи по времени в событии
    и его группы; группа: её кадры (лучшие первыми), похожие группы, люди вместе на кадре,
    родитель."""
    if hops not in (1, 2):
        raise GraphError(tr("шагов — 1 или 2"))
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_edge(a: str, b: str, kind: str, weight: float) -> None:
        key = (min(a, b), max(a, b), kind)
        if key not in seen_edges and len(edges) < limit * 3:
            seen_edges.add(key)
            edges.append({"a": a, "b": b, "kind": kind, "weight": round(float(weight), 4)})

    def add_photo(pid: str) -> bool:
        if pid in nodes or len(nodes) >= limit:
            return pid in nodes
        nodes[pid] = {
            "id": pid,
            "type": "photo",
            "kind": "photo",
            "name": pid,
            "size": 1,
            "cover": pid,
        }
        return True

    def add_group(g: Group) -> bool:
        if g.id in nodes or len(nodes) >= limit:
            return g.id in nodes
        nodes[g.id] = {**_group_node(g)}
        return True

    def photo_hop(pid: str) -> list[str]:
        out: list[str] = []
        rows = catalog.fetch(
            "SELECT kind, a, b, weight FROM edges WHERE kind IN ('similar', 'duplicate')"
            " AND (a = ? OR b = ?) ORDER BY weight DESC LIMIT ?",
            (pid, pid, limit),
        )
        for r in rows:
            other = r["b"] if r["a"] == pid else r["a"]
            if add_photo(other):
                add_edge(pid, other, r["kind"], r["weight"])
                out.append(other)
        for g in library_groups_for(catalog, [pid]) + _shoot_groups_of(catalog, pid):
            if g.kind.value in NEIGHBOR_KINDS and add_group(g):
                add_edge(pid, g.id, "member", 1.0)
            if g.kind is GroupKind.EVENT:
                for other in _time_neighbours(catalog, g, pid):
                    if add_photo(other):
                        add_edge(pid, other, "time", 1.0)
                        out.append(other)
        return out

    g = group(catalog, node)
    if g is not None:
        add_group(g)
        # кадры группы — лучшие первыми (по решению системы нет: по порядку состава)
        for pid in g.members[: max(1, limit // 3)]:
            if add_photo(pid):
                add_edge(g.id, pid, "member", 1.0)
        rows = catalog.fetch(
            "SELECT kind, a, b, weight FROM edges WHERE scope = 'library'"
            " AND kind IN ('group_similar', 'cooccur') AND (a = ? OR b = ?)"
            " ORDER BY weight DESC LIMIT ?",
            (g.id, g.id, limit),
        )
        for r in rows:
            other = group(catalog, r["b"] if r["a"] == g.id else r["a"])
            if other is not None and add_group(other):
                add_edge(g.id, other.id, r["kind"], r["weight"])
        if g.parent:
            parent = group(catalog, g.parent)
            if parent is not None and add_group(parent):
                add_edge(g.id, parent.id, "contains", 1.0)
    elif catalog.photo(PhotoId(node)) is not None:
        add_photo(node)
        first = photo_hop(node)
        if hops == 2:
            for nxt in first:
                if len(nodes) >= limit:
                    break
                photo_hop(nxt)
    else:
        raise GraphError(tr("нет кадра или группы {id}", id=node))
    return {"nodes": list(nodes.values()), "edges": edges, "center": node}


def _shoot_groups_of(catalog: Catalog, photo: str) -> list[Group]:
    """Группы съёмок (события, серии), где есть кадр, — по индексу состава."""
    return groups_of_photo(catalog, photo, (GroupKind.EVENT, GroupKind.SERIES))


# порядок времени по группе — сортировка один раз, пока состав тот же (событие — десятки
# тысяч кадров, а соседи кадра нужны на каждое наведение в Атласе)
_ORDER: OrderedDict[tuple[str, str], tuple[int, list[str], dict[str, int]]] = OrderedDict()
_ORDER_LOCK = threading.Lock()


def _time_neighbours(catalog: Catalog, g: Group, photo: str) -> list[str]:
    """Предыдущий и следующий по времени кадр группы."""
    key = (str(catalog.path), g.id)
    stamp = hash(g.members)
    with _ORDER_LOCK:
        found = _ORDER.get(key)
        if found is not None and found[0] == stamp:
            _ORDER.move_to_end(key)
    if found is None or found[0] != stamp:
        ordered = _by_time(catalog, list(g.members))
        found = (stamp, ordered, {p: k for k, p in enumerate(ordered)})
        with _ORDER_LOCK:
            _ORDER[key] = found
            while len(_ORDER) > 64:
                _ORDER.popitem(last=False)
    _, ordered, where = found
    k = where.get(photo)
    if k is None:
        return []
    return [ordered[j] for j in (k - 1, k + 1) if 0 <= j < len(ordered)]


def _by_time(catalog: Catalog, ids: list[str]) -> list[str]:
    """Кадры по времени съёмки (без времени — в конце) одним запросом."""
    rows = _in(catalog, "SELECT id, capture_sort FROM photos WHERE id IN ({})", ids)
    when = {r["id"]: r["capture_sort"] for r in rows}
    return sorted(ids, key=lambda p: (when.get(p) is None, when.get(p) or 0.0, p))
