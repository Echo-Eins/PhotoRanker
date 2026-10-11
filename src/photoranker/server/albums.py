"""Умные альбомы (docs/GROUPS.md, раздел 6): группа библиотеки с сохранённым запросом; состав
не хранится, а вычисляется по фактам кадров — и меняется вместе с данными."""

import json
from datetime import UTC, datetime

from photoranker.domain.photo import PhotoId
from photoranker.pipeline.pipeline import Pipeline
from photoranker.server import manifest as mf
from photoranker.server.groups import EditError, Group, GroupKind, group, new_id
from photoranker.server.query import PhotoFacts, QueryError, parse
from photoranker.storage.catalog import Catalog


def check(rule: str) -> None:
    try:
        parse(rule)
    except QueryError as e:
        raise EditError(f"запрос: {e}") from e


def create(catalog: Catalog, name: str, rule: str) -> Group:
    name = name.strip()
    if not name:
        raise EditError("у альбома нужно имя")
    check(rule)
    gid = new_id(GroupKind.ALBUM)
    with catalog.transaction() as conn:
        conn.execute(
            "INSERT INTO groups (id, shoot_id, kind, name, name_source, parent, extra,"
            " created_at) VALUES (?, NULL, 'album', ?, 'user', NULL, ?, ?)",
            (
                gid,
                name,
                json.dumps({"rule": rule}, ensure_ascii=False),
                datetime.now(UTC).isoformat(),
            ),
        )
        _touch_all(catalog, conn, gid)
    found = group(catalog, gid)
    assert found is not None
    return found


def set_rule(catalog: Catalog, group_id: str, rule: str) -> Group:
    g = group(catalog, group_id)
    if g is None:
        raise KeyError(f"нет группы {group_id}")
    if g.kind is not GroupKind.ALBUM:
        raise EditError("запрос бывает только у альбома")
    check(rule)
    with catalog.transaction() as conn:
        conn.execute(
            "UPDATE groups SET extra = ? WHERE id = ?",
            (json.dumps({**g.extra, "rule": rule}, ensure_ascii=False), group_id),
        )
        _touch_all(catalog, conn, group_id)
    found = group(catalog, group_id)
    assert found is not None
    return found


def _touch_all(catalog: Catalog, conn: object, group_id: str) -> None:
    """Альбом новый или его запрос другой — у каждой съёмки манифест меняется."""
    for shoot in catalog.shoots():
        catalog.mark_changes(conn, shoot.id, groups=[group_id])  # type: ignore[arg-type]


def library_facts(catalog: Catalog, display: Pipeline) -> dict[PhotoId, PhotoFacts]:
    """Факты всех кадров библиотеки — через сборку манифеста каждой съёмки (тот же итог
    решений, те же группы)."""
    out: dict[PhotoId, PhotoFacts] = {}
    requester = mf.Requester("local", "", True)
    for shoot in catalog.shoots():
        fresh = mf.refresh(catalog, shoot, display)
        mf.build(catalog, fresh, display=display, requester=requester, server={}, facts_out=out)
    return out


def evaluate(catalog: Catalog, display: Pipeline, rule: str) -> list[PhotoId]:
    predicate = parse(rule)
    facts = library_facts(catalog, display)
    return [pid for pid, f in facts.items() if predicate(f)]
