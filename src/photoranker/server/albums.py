"""Умные альбомы (docs/GROUPS.md, раздел 6): группа библиотеки с сохранённым запросом; состав
не хранится, а вычисляется по фактам кадров — и меняется вместе с данными."""

import hashlib
import json
import threading
import weakref
from collections import OrderedDict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from photoranker.domain.photo import PhotoId
from photoranker.i18n import tr
from photoranker.pipeline.pipeline import Pipeline
from photoranker.server import manifest as mf
from photoranker.server.groups import EditError, Group, GroupKind, group, new_id
from photoranker.server.query import PhotoFacts, QueryError, parse
from photoranker.storage.catalog import Catalog


def check(rule: str) -> None:
    try:
        parse(rule)
    except QueryError as e:
        raise EditError(tr("запрос: {error}", error=e)) from e


def create(catalog: Catalog, name: str, rule: str) -> Group:
    name = name.strip()
    if not name:
        raise EditError(tr("у альбома нужно имя"))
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
        raise KeyError(tr("нет группы {id}", id=group_id))
    if g.kind is not GroupKind.ALBUM:
        raise EditError(tr("запрос бывает только у альбома"))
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


class _FactsCache:
    """Факты кадров съёмки по её ревизии: ревизия растёт при любом изменении того, из чего
    они собраны (решения, находки, группы кадров), — на этом же держится кэш манифеста.
    Проверка запроса при наборе и состав альбома не пересобирают манифесты всей библиотеки."""

    def __init__(self, size: int) -> None:
        self._items: OrderedDict[tuple[object, ...], dict[PhotoId, PhotoFacts]] = OrderedDict()
        self._lock = threading.Lock()
        self._size = size

    def get(self, key: tuple[object, ...]) -> dict[PhotoId, PhotoFacts] | None:
        with self._lock:
            found = self._items.get(key)
            if found is not None:
                self._items.move_to_end(key)
            return found

    def put(self, key: tuple[object, ...], facts: dict[PhotoId, PhotoFacts]) -> None:
        with self._lock:
            self._items[key] = facts
            while len(self._items) > self._size:
                self._items.popitem(last=False)


_facts = _FactsCache(512)
# состав фактов на диске: сменился — прежние файлы не читаются (2 — у автоматических имён
# групп ещё и английское, manifest.photo_facts)
FACTS_VERSION = "2"


def _display_key(display: Pipeline) -> tuple[str, ...]:
    return tuple(display.fingerprint(s.provides) for s in display.stages)


_facts_dir: Path | None = None
_building: weakref.WeakValueDictionary[str, threading.Lock] = weakref.WeakValueDictionary()
_building_guard = threading.Lock()


def _building_lock(shoot_id: str) -> threading.Lock:
    with _building_guard:
        found = _building.get(shoot_id)
        if found is None:
            found = threading.Lock()
            _building[shoot_id] = found
        return found


def set_facts_dir(path: Path | None) -> None:
    """Где хранить факты съёмок между запусками (сервер — рядом с кэшем Атласа): после
    перезапуска первый запрос не пересобирает манифесты всей библиотеки (20 000 кадров —
    минуты). None — только в памяти."""
    global _facts_dir
    _facts_dir = path


def library_facts(catalog: Catalog, display: Pipeline) -> dict[PhotoId, PhotoFacts]:
    """Факты всех кадров библиотеки — через сборку манифеста каждой съёмки (тот же итог
    решений, те же группы); собранное — из кэша по ревизии съёмки (память, затем диск)."""
    out: dict[PhotoId, PhotoFacts] = {}
    shown = _display_key(display)
    for shoot in catalog.shoots():
        out.update(_shoot_facts(catalog, shoot, display, shown))
    return out


def _shoot_facts(
    catalog: Catalog, shoot: Any, display: Pipeline, shown: tuple[str, ...]
) -> dict[PhotoId, PhotoFacts]:
    """Ревизия съёмки не менялась со сборки — refresh нечего обновлять (новые результаты и
    правки двигают ревизию), и он не вызывается: проверка групп съёмки — секунды на каждое
    нажатие клавиши в поиске."""
    before = (str(catalog.path), shoot.id, shoot.revision, shown)
    found = _facts.get(before)
    if found is not None:
        return found
    with _building_lock(str(shoot.id)):  # прогрев и запрос — одна сборка, а не две
        found = _facts.get(before)
        if found is not None:
            return found
        return _shoot_facts_locked(catalog, shoot, display, shown, before)


def _shoot_facts_locked(
    catalog: Catalog,
    shoot: Any,
    display: Pipeline,
    shown: tuple[str, ...],
    before: tuple[object, ...],
) -> dict[PhotoId, PhotoFacts]:
    found = _load_facts(shoot.id, shoot.revision, shown)
    if found is None:
        fresh = mf.refresh(catalog, shoot, display)
        after = (str(catalog.path), fresh.id, fresh.revision, shown)
        found = _facts.get(after)
        if found is None:
            found = {}
            requester = mf.Requester("local", "", True)
            mf.build(
                catalog, fresh, display=display, requester=requester, server={}, facts_out=found
            )
            remember_facts(catalog, fresh.id, fresh.revision, shown, found)
    _facts.put(before, found)
    return found


def remember_facts(
    catalog: Catalog,
    shoot_id: str,
    revision: int,
    shown: tuple[str, ...],
    facts: dict[PhotoId, PhotoFacts],
) -> None:
    """Факты, собранные вместе с манифестом (и столбцами Атласа, atlas/data.py), — в кэш:
    поиск по библиотеке прогревается сборкой Атласа без своей."""
    _facts.put((str(catalog.path), shoot_id, revision, shown), facts)
    _save_facts(shoot_id, revision, shown, facts)


def _facts_path(shoot_id: str, revision: int, shown: tuple[str, ...]) -> Path | None:
    if _facts_dir is None:
        return None
    digest = hashlib.sha256("|".join((FACTS_VERSION, *shown)).encode()).hexdigest()[:12]
    return _facts_dir / f"{shoot_id}-{revision}-{digest}.json"


def _save_facts(
    shoot_id: str, revision: int, shown: tuple[str, ...], facts: dict[PhotoId, PhotoFacts]
) -> None:
    path = _facts_path(shoot_id, revision, shown)
    if path is None:
        return
    rows = [
        {
            "photo_id": f.photo_id,
            "shoot": f.shoot,
            "decision": f.decision,
            "rating": f.rating,
            "color": f.color,
            "findings": list(f.findings),
            "day": f.day.isoformat() if f.day is not None else None,
            "camera": f.camera,
            "lens": f.lens,
            "keywords": list(f.keywords),
            "groups": {k: [list(g) for g in v] for k, v in f.groups.items()},
        }
        for f in facts.values()
    ]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        # прежние ревизии этой съёмки больше не нужны
        for old in path.parent.glob(f"{shoot_id}-*.json"):
            if old != path:
                old.unlink(missing_ok=True)
    except OSError:
        pass  # кэш — не обязательство: без него запрос соберёт заново


def _load_facts(
    shoot_id: str, revision: int, shown: tuple[str, ...]
) -> dict[PhotoId, PhotoFacts] | None:
    path = _facts_path(shoot_id, revision, shown)
    if path is None or not path.is_file():
        return None
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        return {
            PhotoId(r["photo_id"]): PhotoFacts(
                photo_id=r["photo_id"],
                shoot=r["shoot"],
                decision=r["decision"],
                rating=int(r["rating"]),
                color=r["color"],
                findings=tuple(r["findings"]),
                day=date.fromisoformat(r["day"]) if r["day"] else None,
                camera=r["camera"],
                lens=r["lens"],
                keywords=tuple(r["keywords"]),
                groups={k: tuple((g[0], g[1]) for g in v) for k, v in r["groups"].items()},
            )
            for r in rows
        }
    except OSError, ValueError, KeyError, TypeError:
        return None


def evaluate(catalog: Catalog, display: Pipeline, rule: str) -> list[PhotoId]:
    predicate = parse(rule)
    facts = library_facts(catalog, display)
    return [pid for pid, f in facts.items() if predicate(f)]
