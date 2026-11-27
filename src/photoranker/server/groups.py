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
from typing import Any

from photoranker.domain.edits import EditOp
from photoranker.domain.photo import PhotoId, PhotoRecord, ShootId
from photoranker.domain.series import SeriesSet
from photoranker.i18n import plural, stored, tr, using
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
    members: tuple[PhotoId, ...]  # кадры по позиции
    extra: Mapping[str, object]
    units: tuple[str, ...] = ()  # единицы правок: кадры, у людей — «кадр#лицо»

    @property
    def scope(self) -> str:
        return "library" if self.shoot_id is None else f"shoot:{self.shoot_id}"


def shown_name(name: str, source: str | None) -> str:
    """Имя группы для показа: автоматическое хранится по-русски («Тема 3», «14:03 · 6 кадров»)
    и переводится на язык запроса (docs/I18N.md); имя от пользователя — как есть."""
    return stored(name) if source == "auto" else name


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
    """«6 кадров» — всегда по-русски: имя хранится и переводится при выдаче (shown_name)."""
    with using("ru"):
        return plural(n, "кадр", "кадра", "кадров")


def series_name(members: Sequence[PhotoRecord], *, many_days: bool, number: int) -> str:
    """«14:03 · 6 кадров»; съёмка на несколько дней — «07.10 14:03 · 6 кадров»; без
    времени — «Серия 12 · 6 кадров». Событие и сцена в имени — с группами Ф2. Хранится
    по-русски (en.PATTERNS переводит при выдаче)."""
    times = [r.capture.captured_at for r in members if r.capture.captured_at is not None]
    if not times:
        return f"Серия {number} · {_plural(len(members))}"  # i18n: нет — переводит stored()
    first = min(times, key=lambda t: t.replace(tzinfo=None))
    clock = first.strftime("%d.%m %H:%M" if many_days else "%H:%M")
    return f"{clock} · {_plural(len(members))}"


def groups(catalog: Catalog, shoot: ShootId | None, kind: GroupKind | None = None) -> list[Group]:
    """Действующие группы съёмки (shoot=None — библиотеки) с составом."""
    sql = "SELECT * FROM groups WHERE shoot_id IS ? AND deleted_at IS NULL"
    params: list[object] = [shoot]
    if kind is not None:
        sql += " AND kind = ?"
        params.append(kind.value)
    rows = catalog.fetch(sql + " ORDER BY created_at, id", params)
    return _build(catalog, rows)


def _build(catalog: Catalog, rows: Sequence[Any]) -> list[Group]:
    """Строки таблицы groups → группы с составом (состав — только этих групп)."""
    ids = [r["id"] for r in rows]
    members = _members(catalog, ids)
    faces = _faces(catalog, [r["id"] for r in rows if r["kind"] == GroupKind.PERSON])
    return [
        Group(
            r["id"],
            r["shoot_id"],
            GroupKind(r["kind"]),
            r["name"],
            r["name_source"],
            r["parent"],
            tuple(members.get(r["id"], ())),
            json.loads(r["extra"]) if r["extra"] else {},
            tuple(faces.get(r["id"], ())) or tuple(members.get(r["id"], ())),
        )
        for r in rows
    ]


def group(catalog: Catalog, group_id: str) -> Group | None:
    """Одна группа — одним запросом (а не все группы её вида в съёмке: серий — тысячи)."""
    rows = catalog.fetch("SELECT * FROM groups WHERE id = ? AND deleted_at IS NULL", (group_id,))
    built = _build(catalog, rows)
    return built[0] if built else None


def groups_of_photo(
    catalog: Catalog, photo: str, kinds: Sequence[GroupKind], *, shoot_level: bool = True
) -> list[Group]:
    """Действующие группы этих видов, где есть кадр, — по индексу состава (group_members_by_photo):
    соседям кадра в графе Атласа не нужно читать все серии съёмки."""
    if not kinds:
        return []
    marks = ",".join("?" * len(kinds))
    level = "g.shoot_id IS NOT NULL" if shoot_level else "g.shoot_id IS NULL"
    rows = catalog.fetch(
        f"SELECT g.* FROM group_members AS m JOIN groups AS g ON g.id = m.group_id"
        f" WHERE m.photo_id = ? AND g.deleted_at IS NULL AND g.kind IN ({marks}) AND {level}"
        " ORDER BY g.created_at, g.id",
        (photo, *(k.value for k in kinds)),
    )
    return _build(catalog, rows)


def _in(catalog: Catalog, sql: str, ids: Sequence[str]) -> list[Any]:
    out: list[Any] = []
    for i in range(0, len(ids), 500):
        chunk = list(ids[i : i + 500])
        out.extend(catalog.fetch(sql.format(",".join("?" * len(chunk))), chunk))
    return out


def _members(catalog: Catalog, ids: Sequence[str]) -> dict[str, list[PhotoId]]:
    out: dict[str, list[PhotoId]] = {}
    rows = _in(
        catalog,
        "SELECT group_id, photo_id FROM group_members WHERE group_id IN ({})"
        " ORDER BY group_id, position",
        ids,
    )
    for m in rows:
        out.setdefault(m["group_id"], []).append(PhotoId(m["photo_id"]))
    return out


def _faces(catalog: Catalog, ids: Sequence[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    rows = _in(
        catalog,
        "SELECT group_id, photo_id, face FROM face_members WHERE group_id IN ({})"
        " ORDER BY group_id, photo_id, face",
        ids,
    )
    for m in rows:
        out.setdefault(m["group_id"], []).append(f"{m['photo_id']}#{m['face']}")
    return out


def photo_of(unit: str) -> PhotoId:
    """Кадр единицы: у людей единица — «кадр#лицо»."""
    return PhotoId(unit.split("#", 1)[0])


@dataclass(frozen=True, slots=True)
class Planned:
    """Группа нового разбиения: единицы по позиции, имя (автоматическое), родитель, поля."""

    units: tuple[str, ...]
    name: str
    parent: str | None = None
    extra: Mapping[str, object] | None = None
    # id по смыслу, а не по составу (животное — по метке): сопоставление не нужно
    fixed_id: str | None = None


def sync(
    catalog: Catalog,
    *,
    shoot: ShootId | None,
    kind: GroupKind,
    planned: Sequence[Planned],
    marker: str | None = None,
) -> bool:
    """Привести группы вида kind области (съёмка или библиотека) к новому разбиению:
    сопоставление по Жаккару (раздел 2), имя пользователя не трогается, ревизии — у всех
    съёмок, где лежат затронутые кадры. marker — метка входов: тот же marker второй раз
    ничего не делает. True — группы изменились."""
    scope = "library" if shoot is None else f"shoot:{shoot}"
    marker_key = f"groups.{kind.value}:{scope}"
    if marker is not None and catalog.setting(marker_key) == marker:
        return False
    old = {g.id: g for g in groups(catalog, shoot, kind)}
    plans = [p for p in planned if p.units]
    fixed = {i: p.fixed_id for i, p in enumerate(plans) if p.fixed_id is not None}
    free = [i for i in range(len(plans)) if i not in fixed]
    loose = {gid: frozenset(g.units) for gid, g in old.items() if gid not in fixed.values()}
    pairs = {
        free[j]: gid for j, gid in match(loose, [frozenset(plans[i].units) for i in free]).items()
    }
    pairs.update({i: gid for i, gid in fixed.items() if gid in old})
    now = datetime.now(UTC).isoformat()
    changed_groups: set[str] = set()
    changed_photos: set[str] = set()
    removed: dict[str, set[str]] = {}  # удалённая группа → её кадры
    with catalog.transaction() as conn:
        for i, plan in enumerate(plans):
            photos = tuple(dict.fromkeys(photo_of(u) for u in plan.units))
            extra = json.dumps(dict(plan.extra), ensure_ascii=False) if plan.extra else None
            gid = pairs.get(i)
            if gid is None:
                gid = plan.fixed_id or new_id(kind)
                conn.execute(
                    "INSERT INTO groups (id, shoot_id, kind, name, name_source, parent, extra,"
                    " created_at) VALUES (?, ?, ?, ?, 'auto', ?, ?, ?)",
                    (gid, shoot, kind.value, plan.name, plan.parent, extra, now),
                )
                changed_groups.add(gid)
                changed_photos.update(photos)
            else:
                before = old[gid]
                same = before.units == plan.units and before.members == photos
                if not same:
                    changed_groups.add(gid)
                    changed_photos.update(set(before.members) ^ set(photos))
                    changed_photos.update(photos)  # позиция и размер — у всех
                if before.name_source == "auto" and before.name != plan.name:
                    conn.execute("UPDATE groups SET name = ? WHERE id = ?", (plan.name, gid))
                    changed_groups.add(gid)
                old_extra = dict(before.extra) or None
                if before.parent != plan.parent or old_extra != (
                    dict(plan.extra) if plan.extra else None
                ):
                    conn.execute(
                        "UPDATE groups SET parent = ?, extra = ? WHERE id = ?",
                        (plan.parent, extra, gid),
                    )
                    changed_groups.add(gid)
                if same:
                    continue
            conn.execute("DELETE FROM group_members WHERE group_id = ?", (gid,))
            conn.execute("DELETE FROM face_members WHERE group_id = ?", (gid,))
            conn.executemany(
                "INSERT INTO group_members (group_id, photo_id, position) VALUES (?, ?, ?)",
                [(gid, p, pos) for pos, p in enumerate(photos)],
            )
            if kind is GroupKind.PERSON:
                conn.executemany(
                    "INSERT INTO face_members (group_id, photo_id, face) VALUES (?, ?, ?)",
                    [(gid, *u.split("#", 1)) for u in plan.units],
                )
        matched = set(pairs.values())
        for gid, g in old.items():
            if gid in matched:
                continue
            conn.execute("UPDATE groups SET deleted_at = ? WHERE id = ?", (now, gid))
            conn.execute("DELETE FROM group_members WHERE group_id = ?", (gid,))
            conn.execute("DELETE FROM face_members WHERE group_id = ?", (gid,))
            removed[gid] = set(g.members)
            changed_photos.update(g.members)
        _mark(catalog, conn, shoot, changed_photos, changed_groups, removed)
        if marker is not None:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (marker_key, marker),
            )
    return bool(changed_groups or removed)


def _mark(
    catalog: Catalog,
    conn: Any,
    shoot: ShootId | None,
    photos: set[str],
    changed: set[str],
    removed: Mapping[str, set[str]],
) -> None:
    """Ревизии: у съёмки — её кадры и группы; у библиотеки — каждая съёмка, где лежат
    затронутые кадры, получает свои кадры и группы, у которых в ней есть кадры."""
    if shoot is not None:
        present = {
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT photo_id FROM photo_locations WHERE shoot_id = ?", (shoot,)
            )
        }
        catalog.mark_changes(
            conn, shoot, photos=photos & present, groups=changed, removed_groups=list(removed)
        )
        return
    group_photos: dict[str, set[str]] = {gid: set(ph) for gid, ph in removed.items()}
    ids = list(photos)
    shoots_of: dict[str, set[str]] = {}
    for i in range(0, len(ids), 500):
        chunk = ids[i : i + 500]
        for r in conn.execute(
            "SELECT DISTINCT shoot_id, photo_id FROM photo_locations"
            f" WHERE photo_id IN ({','.join('?' * len(chunk))})",
            chunk,
        ):
            shoots_of.setdefault(r[0], set()).add(r[1])
    members_now = _members(catalog, list(changed)) if changed else {}
    for sid, in_shoot in shoots_of.items():
        groups_here = {g for g, ms in members_now.items() if set(ms) & in_shoot}
        removed_here = [g for g, ms in group_photos.items() if ms & in_shoot]
        catalog.mark_changes(
            conn, ShootId(sid), photos=in_shoot, groups=groups_here, removed_groups=removed_here
        )


def sync_series(
    catalog: Catalog,
    shoot: ShootId,
    artifact: StoredArtifact | None,
    *,
    parents: Mapping[str, str] | None = None,
    parents_digest: str = "",
) -> bool:
    """Привести группы-серии съёмки к результату стадии серий (правки пользователя в нём
    уже учтены); parents — событие каждого кадра: родитель серии — событие её первого кадра.
    Тот же результат второй раз ничего не делает. True — группы изменились."""
    if artifact is None or artifact.status != "ok" or artifact.payload is None:
        return False
    from photoranker.storage.codec import decode

    created = str(artifact.created_at)
    marker = f"{created}|{artifact.fingerprint}|{parents_digest}"
    applied = catalog.setting(f"groups.series:shoot:{shoot}")
    if applied is not None:
        # только вперёд: результат не новее применённого (другой конвейер — показа или
        # старой версии — посчитал его раньше) не откатывает группы назад
        applied_at = applied.split("|", 1)[0] if "|" in applied else applied.rsplit("@", 1)[-1]
        if applied == marker or applied_at > created:
            return False
    series = decode(SeriesSet, artifact.payload)
    records = {rec.id: rec for _, rec in catalog.shoot_photos(shoot)}
    days = {t.date() for rec in records.values() if (t := rec.capture.captured_at) is not None}
    planned: list[Planned] = []
    for s in series.items:
        members = sorted((p for p in s.photos if p in records), key=lambda p: _time_key(records[p]))
        if not members:  # кадры могли убрать после расчёта серий
            continue
        name = series_name(
            [records[p] for p in members], many_days=len(days) > 1, number=len(planned) + 1
        )
        parent = None if parents is None else parents.get(members[0])
        planned.append(Planned(tuple(members), name, parent=parent, extra={"index": s.index}))
    return sync(catalog, shoot=shoot, kind=GroupKind.SERIES, planned=planned, marker=marker)


def _time_key(rec: PhotoRecord) -> tuple[int, float, str]:
    key = capture_sort_key(rec.capture)
    return (0, key, rec.id) if key is not None else (1, 0.0, rec.id)


def rename(catalog: Catalog, group_id: str, name: str) -> Group:
    """Имя пользователя: при пересчёте не перезаписывается; пустое — вернуть автоматическое
    (оно появится при следующем пересчёте)."""
    row = catalog.fetch_one("SELECT * FROM groups WHERE id = ? AND deleted_at IS NULL", (group_id,))
    if row is None:
        raise KeyError(tr("нет группы {id}", id=group_id))
    name = name.strip()
    if not name and row["kind"] in (GroupKind.MANUAL.value, GroupKind.ALBUM.value):
        raise EditError(tr("у коллекции и альбома автоматического имени нет — нужно имя"))
    with catalog.transaction() as conn:
        if name:
            conn.execute(
                "UPDATE groups SET name = ?, name_source = 'user' WHERE id = ?", (name, group_id)
            )
        else:
            conn.execute("UPDATE groups SET name_source = 'auto' WHERE id = ?", (group_id,))
            scope = "library" if row["shoot_id"] is None else f"shoot:{row['shoot_id']}"
            # имя пересчитает следующая синхронизация
            conn.execute("DELETE FROM settings WHERE key = ?", (f"groups.{row['kind']}:{scope}",))
        if row["shoot_id"] is not None:
            catalog.mark_changes(conn, ShootId(row["shoot_id"]), groups=[group_id])
        elif row["kind"] == GroupKind.ALBUM.value:
            # состав альбома не хранится — он есть в манифесте каждой съёмки
            for each in catalog.shoots():
                catalog.mark_changes(conn, each.id, groups=[group_id])
        else:
            for (sid,) in conn.execute(
                "SELECT DISTINCT l.shoot_id FROM group_members AS m JOIN photo_locations AS l"
                " ON l.photo_id = m.photo_id WHERE m.group_id = ?",
                (group_id,),
            ).fetchall():
                catalog.mark_changes(conn, ShootId(sid), groups=[group_id])
    found = group(catalog, group_id)
    assert found is not None
    return found


# --- правки (docs/GROUPS.md, раздел 3) ---------------------------------------------------

EDITABLE = frozenset(
    {GroupKind.SERIES, GroupKind.EVENT, GroupKind.PLACE, GroupKind.VISUAL, GroupKind.PERSON}
)


class EditError(ValueError):
    pass


def _anchor(g: Group, exclude: set[str]) -> str:
    """Опора правки — первая единица группы, которой правка не касается."""
    for u in g.units:
        if u not in exclude:
            return u
    raise EditError(tr("в группе не остаётся ни одного кадра, к которому привязать правку"))


def _check(g: Group, units: Sequence[str]) -> None:
    if g.kind not in EDITABLE:
        raise EditError(tr("группы вида {kind} не правятся (это вид на данные)", kind=g.kind.value))
    if not units:
        raise EditError(tr("не выбрано ни одного кадра"))


def move_into(
    catalog: Catalog, g: Group, units: Sequence[str], *, device_id: str | None = None
) -> list[int]:
    """Перенести единицы в группу g: together(u, опора g)."""
    _check(g, units)
    anchor = _anchor(g, set(units))
    return [
        catalog.add_edit(g.scope, g.kind.value, EditOp.TOGETHER, u, anchor, device_id=device_id)
        for u in units
        if u not in g.units
    ]


def remove_from(
    catalog: Catalog, g: Group, units: Sequence[str], *, device_id: str | None = None
) -> list[int]:
    """Убрать единицы из группы g («не из этой серии», «это не Анна»): apart(u, опора g)."""
    _check(g, units)
    anchor = _anchor(g, set(units))
    missing = [u for u in units if u not in g.units]
    if missing:
        raise EditError(tr("не в этой группе: {units}", units=", ".join(missing[:3])))
    return [
        catalog.add_edit(g.scope, g.kind.value, EditOp.APART, u, anchor, device_id=device_id)
        for u in units
    ]


def merge_into(
    catalog: Catalog, g: Group, target: Group, *, device_id: str | None = None
) -> list[int]:
    if g.kind is not target.kind or g.shoot_id != target.shoot_id:
        raise EditError(tr("объединяются группы одного вида и одной съёмки (или обе — библиотеки)"))
    if g.id == target.id:
        raise EditError(tr("группа объединяется сама с собой"))
    _check(g, g.units)
    edit = catalog.add_edit(
        g.scope, g.kind.value, EditOp.MERGE, g.units[0], target.units[0], device_id=device_id
    )
    return [edit]


def split(
    catalog: Catalog, g: Group, units: Sequence[str], *, device_id: str | None = None
) -> list[int]:
    """Выделенное — отдельной группой: together(s, s₀) и apart(s₀, опора остатка)."""
    _check(g, units)
    chosen = [u for u in g.units if u in set(units)]
    if len(chosen) != len(set(units)):
        raise EditError(tr("выделены кадры не из этой группы"))
    if len(chosen) == len(g.units):
        raise EditError(tr("выделено всё: разделять нечего"))
    head = chosen[0]
    ids = [
        catalog.add_edit(
            g.scope, g.kind.value, EditOp.APART, head, _anchor(g, set(chosen)), device_id=device_id
        )
    ]
    ids += [
        catalog.add_edit(g.scope, g.kind.value, EditOp.TOGETHER, u, head, device_id=device_id)
        for u in chosen[1:]
    ]
    return ids


# --- ручные коллекции ------------------------------------------------------------------


def create_manual(
    catalog: Catalog, name: str, photos: Sequence[str], *, shoot: ShootId | None = None
) -> Group:
    name = name.strip()
    if not name:
        raise EditError(tr("у коллекции нужно имя"))
    gid = new_id(GroupKind.MANUAL)
    with catalog.transaction() as conn:
        conn.execute(
            "INSERT INTO groups (id, shoot_id, kind, name, name_source, parent, extra,"
            " created_at) VALUES (?, ?, 'manual', ?, 'user', NULL, NULL, ?)",
            (gid, shoot, name, datetime.now(UTC).isoformat()),
        )
    set_manual(catalog, gid, add=photos)
    found = group(catalog, gid)
    assert found is not None
    return found


def set_manual(
    catalog: Catalog, group_id: str, *, add: Sequence[str] = (), remove: Sequence[str] = ()
) -> Group:
    """Состав ручной коллекции: добавить в конец, убрать."""
    g = group(catalog, group_id)
    if g is None:
        raise KeyError(tr("нет группы {id}", id=group_id))
    if g.kind is not GroupKind.MANUAL:
        raise EditError(tr("состав напрямую меняется только у ручной коллекции"))
    known = {r[0] for r in _in(catalog, "SELECT id FROM photos WHERE id IN ({})", list(add))}
    unknown = [p for p in add if p not in known]
    if unknown:
        raise EditError(tr("нет кадров: {ids}", ids=", ".join(unknown[:3])))
    members = [p for p in g.members if p not in set(remove)]
    members += [PhotoId(p) for p in dict.fromkeys(add) if p not in set(members)]
    changed = set(add) | set(remove)
    with catalog.transaction() as conn:
        conn.execute("DELETE FROM group_members WHERE group_id = ?", (group_id,))
        conn.executemany(
            "INSERT INTO group_members (group_id, photo_id, position) VALUES (?, ?, ?)",
            [(group_id, p, pos) for pos, p in enumerate(members)],
        )
        _mark(
            catalog,
            conn,
            None if g.shoot_id is None else ShootId(g.shoot_id),
            changed,
            {group_id},
            {},
        )
    found = group(catalog, group_id)
    assert found is not None
    return found


def delete_group(catalog: Catalog, group_id: str) -> None:
    """Удалить коллекцию или альбом (вычисляемые группы удаляет только пересчёт)."""
    g = group(catalog, group_id)
    if g is None:
        raise KeyError(tr("нет группы {id}", id=group_id))
    if g.kind not in (GroupKind.MANUAL, GroupKind.ALBUM):
        raise EditError(tr("удаляются только коллекции и альбомы"))
    with catalog.transaction() as conn:
        conn.execute(
            "UPDATE groups SET deleted_at = ? WHERE id = ?", (datetime.now(UTC).isoformat(), g.id)
        )
        conn.execute("DELETE FROM group_members WHERE group_id = ?", (g.id,))
        if g.kind is GroupKind.ALBUM:  # был в манифесте каждой съёмки — там и удалён
            for each in catalog.shoots():
                catalog.mark_changes(conn, each.id, removed_groups=[g.id])
            return
        shoot = None if g.shoot_id is None else ShootId(g.shoot_id)
        _mark(catalog, conn, shoot, set(g.members), set(), {g.id: set(g.members)})


def library_groups_for(catalog: Catalog, photos: Sequence[str]) -> list[Group]:
    """Группы библиотеки, у которых есть хоть один из этих кадров (для манифеста съёмки)."""
    ids = {
        r[0]
        for r in _in(
            catalog,
            "SELECT DISTINCT m.group_id FROM group_members AS m JOIN groups AS g"
            " ON g.id = m.group_id WHERE g.shoot_id IS NULL AND g.deleted_at IS NULL"
            " AND m.photo_id IN ({})",
            list(photos),
        )
    }
    if not ids:
        return []
    return [g for g in groups(catalog, None) if g.id in ids]
