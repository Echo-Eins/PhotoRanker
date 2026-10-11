"""Группы со стабильными id (PLATFORM, разделы 4.3 и 5; docs/SERVER.md, раздел 7).

Пересчёт серий даёт новые наборы кадров; папки на диске клиента не должны «прыгать» при
каждом обновлении. Поэтому новая серия наследует id и имя прежней группы, если их состав
совпадает не меньше чем наполовину (индекс Жаккара ≥ 0,5); пары подбираются жадно, от
самого похожего. Не нашедшая пары серия — новая группа, не нашедшая пары группа —
удалена (в манифесте — removed). Имя пользователя (name_source = user) не трогается
никогда; автоматическое — пересчитывается по составу.

В Ф1 группы — серии; события, места, сгустки, люди, находки и альбомы — Ф2, в той же
таблице и тем же сопоставлением.
"""

import json
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from photoranker.domain.photo import PhotoId, PhotoRecord, ShootId
from photoranker.domain.series import SeriesSet
from photoranker.storage.catalog import Catalog, StoredArtifact, capture_sort_key

JACCARD_MIN = 0.5


class GroupKind(StrEnum):
    EVENT = "event"
    SCENE = "scene"
    SERIES = "series"
    VISUAL = "visual"
    PERSON = "person"
    ANIMAL = "animal"
    PLACE = "place"
    FINDING = "finding"
    DECISION = "decision"
    ALBUM = "album"
    MANUAL = "manual"


PREFIX = {
    GroupKind.EVENT: "evt",
    GroupKind.SCENE: "scn",
    GroupKind.SERIES: "ser",
    GroupKind.VISUAL: "vis",
    GroupKind.PERSON: "per",
    GroupKind.ANIMAL: "ani",
    GroupKind.PLACE: "plc",
    GroupKind.FINDING: "fnd",
    GroupKind.DECISION: "dec",
    GroupKind.ALBUM: "alb",
    GroupKind.MANUAL: "man",
}


@dataclass(frozen=True, slots=True)
class Group:
    id: str
    shoot_id: str | None
    kind: GroupKind
    name: str
    name_source: str  # auto / user
    parent: str | None
    members: tuple[PhotoId, ...]  # по позиции
    extra: Mapping[str, object]


def new_id(kind: GroupKind) -> str:
    return f"{PREFIX[kind]}_{secrets.token_hex(8)}"


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def match(old: Mapping[str, frozenset[str]], new: Sequence[frozenset[str]]) -> dict[int, str]:
    """Новая группа (номер) → id прежней с Жаккаром ≥ JACCARD_MIN; жадно от лучшей пары,
    каждая прежняя — не больше одной новой. При равенстве — меньший номер новой и меньший
    id прежней: результат не зависит от порядка словаря."""
    pairs = sorted(
        (
            (-j, i, gid)
            for i, members in enumerate(new)
            for gid, before in old.items()
            if (j := jaccard(members, before)) >= JACCARD_MIN
        ),
    )
    taken_new: set[int] = set()
    taken_old: set[str] = set()
    out: dict[int, str] = {}
    for _, i, gid in pairs:
        if i in taken_new or gid in taken_old:
            continue
        out[i] = gid
        taken_new.add(i)
        taken_old.add(gid)
    return out


def _plural(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} кадр"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} кадра"
    return f"{n} кадров"


def series_name(members: Sequence[PhotoRecord], *, many_days: bool, number: int) -> str:
    """«14:03 · 6 кадров»; съёмка на несколько дней — «07.10 14:03 · 6 кадров»; без
    времени — «Серия 12 · 6 кадров». Событие и сцена в имени — с группами Ф2."""
    times = [r.capture.captured_at for r in members if r.capture.captured_at is not None]
    if not times:
        return f"Серия {number} · {_plural(len(members))}"
    first = min(times, key=lambda t: t.replace(tzinfo=None))
    clock = first.strftime("%d.%m %H:%M" if many_days else "%H:%M")
    return f"{clock} · {_plural(len(members))}"


def groups(catalog: Catalog, shoot: ShootId, kind: GroupKind | None = None) -> list[Group]:
    """Действующие группы съёмки с составом."""
    sql = "SELECT * FROM groups WHERE shoot_id = ? AND deleted_at IS NULL"
    params: list[object] = [shoot]
    if kind is not None:
        sql += " AND kind = ?"
        params.append(kind.value)
    rows = catalog.fetch(sql + " ORDER BY created_at, id", params)
    members: dict[str, list[PhotoId]] = {r["id"]: [] for r in rows}
    if rows:
        for m in catalog.fetch(
            "SELECT m.group_id, m.photo_id FROM group_members AS m JOIN groups AS g"
            " ON g.id = m.group_id WHERE g.shoot_id = ? AND g.deleted_at IS NULL"
            " ORDER BY m.group_id, m.position",
            (shoot,),
        ):
            if m["group_id"] in members:
                members[m["group_id"]].append(PhotoId(m["photo_id"]))
    return [
        Group(
            r["id"],
            r["shoot_id"],
            GroupKind(r["kind"]),
            r["name"],
            r["name_source"],
            r["parent"],
            tuple(members[r["id"]]),
            json.loads(r["extra"]) if r["extra"] else {},
        )
        for r in rows
    ]


def sync_series(catalog: Catalog, shoot: ShootId, artifact: StoredArtifact | None) -> bool:
    """Привести группы-серии съёмки к результату стадии серий. Один и тот же результат
    второй раз ничего не делает (метка в settings). True — группы изменились."""
    if artifact is None or artifact.status != "ok" or artifact.payload is None:
        return False
    from photoranker.storage.codec import decode

    marker_key = f"groups.series:{shoot}"
    marker = f"{artifact.fingerprint}@{artifact.created_at}"
    if catalog.setting(marker_key) == marker:
        return False
    series = decode(SeriesSet, artifact.payload)
    records = {rec.id: rec for _, rec in catalog.shoot_photos(shoot)}
    new = [
        tuple(p for p in s.photos if p in records)  # кадр могли убрать после расчёта серий
        for s in series.items
    ]
    new = [m for m in new if m]
    ordered = [tuple(sorted(m, key=lambda p: _time_key(records[p]))) for m in new]
    sets = [frozenset(m) for m in ordered]
    old = {g.id: g for g in groups(catalog, shoot, GroupKind.SERIES)}
    pairs = match({gid: frozenset(g.members) for gid, g in old.items()}, sets)
    days = {t.date() for rec in records.values() if (t := rec.capture.captured_at) is not None}
    now = datetime.now(UTC).isoformat()
    changed_groups: set[str] = set()
    changed_photos: set[str] = set()
    removed_groups: list[str] = []
    with catalog.transaction() as conn:
        for i, members in enumerate(ordered):
            name = series_name([records[p] for p in members], many_days=len(days) > 1, number=i + 1)
            gid = pairs.get(i)
            if gid is None:
                gid = new_id(GroupKind.SERIES)
                conn.execute(
                    "INSERT INTO groups (id, shoot_id, kind, name, name_source, parent, extra,"
                    " created_at) VALUES (?, ?, 'series', ?, 'auto', NULL, NULL, ?)",
                    (gid, shoot, name, now),
                )
                changed_groups.add(gid)
                changed_photos.update(members)
            else:
                before = old[gid]
                if before.members != members:
                    changed_groups.add(gid)
                    changed_photos.update(set(before.members) ^ set(members))
                    changed_photos.update(members)  # позиция и размер — у всех
                if before.name_source == "auto" and before.name != name:
                    conn.execute("UPDATE groups SET name = ? WHERE id = ?", (name, gid))
                    changed_groups.add(gid)
                if before.members == members:
                    continue
            conn.execute("DELETE FROM group_members WHERE group_id = ?", (gid,))
            conn.executemany(
                "INSERT INTO group_members (group_id, photo_id, position) VALUES (?, ?, ?)",
                [(gid, p, pos) for pos, p in enumerate(members)],
            )
        matched = set(pairs.values())
        for gid, g in old.items():
            if gid in matched:
                continue
            conn.execute("UPDATE groups SET deleted_at = ? WHERE id = ?", (now, gid))
            conn.execute("DELETE FROM group_members WHERE group_id = ?", (gid,))
            removed_groups.append(gid)
            changed_photos.update(g.members)
        catalog.mark_changes(
            conn,
            shoot,
            photos=changed_photos & set(records),
            groups=changed_groups,
            removed_groups=removed_groups,
        )
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?)"
            " ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (marker_key, marker),
        )
    return bool(changed_groups or removed_groups)


def _time_key(rec: PhotoRecord) -> tuple[int, float, str]:
    key = capture_sort_key(rec.capture)
    return (0, key, rec.id) if key is not None else (1, 0.0, rec.id)


def rename(catalog: Catalog, group_id: str, name: str) -> Group:
    """Имя пользователя: при пересчёте не перезаписывается; пустое — вернуть автоматическое
    (оно появится при следующем пересчёте)."""
    row = catalog.fetch_one("SELECT * FROM groups WHERE id = ? AND deleted_at IS NULL", (group_id,))
    if row is None:
        raise KeyError(f"нет группы {group_id}")
    name = name.strip()
    with catalog.transaction() as conn:
        if name:
            conn.execute(
                "UPDATE groups SET name = ?, name_source = 'user' WHERE id = ?", (name, group_id)
            )
        else:
            conn.execute("UPDATE groups SET name_source = 'auto' WHERE id = ?", (group_id,))
            if row["shoot_id"] is not None:  # имя пересчитает следующая синхронизация
                conn.execute(
                    "DELETE FROM settings WHERE key = ?", (f"groups.series:{row['shoot_id']}",)
                )
        if row["shoot_id"] is not None:
            catalog.mark_changes(conn, ShootId(row["shoot_id"]), groups=[group_id])
    (group,) = [g for g in groups(catalog, ShootId(row["shoot_id"])) if g.id == group_id]
    return group
