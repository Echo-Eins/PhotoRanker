"""Пересчёт групп (docs/GROUPS.md, раздел 8): съёмки (серии, события) и библиотеки (места,
сгустки, люди, животные, рёбра). Каждый вид пересчитывается, только если изменились его
входы: метка входов — в settings, тот же вход второй раз ничего не делает."""

import hashlib
from collections.abc import Callable
from dataclasses import replace

from photoranker.domain.photo import CaptureInfo, PhotoId, ShootId
from photoranker.domain.subjects import SubjectCategory, Subjects
from photoranker.imaging.exif import HEADER_VERSION, read_header
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.sandbox import Sandbox
from photoranker.server.groups import GroupKind, Planned, sync, sync_series
from photoranker.storage.catalog import Catalog, shoot_scope
from photoranker.storage.codec import Encoded, decode

# метка детектора → имя группы (род. мн.: «Собаки», «Кошки»)
ANIMAL_NAMES = {
    "bird": "Птицы",
    "cat": "Кошки",
    "dog": "Собаки",
    "horse": "Лошади",
    "sheep": "Овцы",
    "cow": "Коровы",
    "elephant": "Слоны",
    "bear": "Медведи",
    "zebra": "Зебры",
    "giraffe": "Жирафы",
}


def refresh_shoot(catalog: Catalog, shoot: ShootId, display: Pipeline) -> bool:
    """Группы съёмки: серии (по результату стадии серий, правки в нём уже учтены)."""
    changed = False
    if display.has("series"):
        artifact = catalog.artifact(shoot_scope(shoot), "series", display.fingerprint("series"))
        changed |= sync_series(catalog, shoot, artifact)
    return changed


def refresh_headers(
    catalog: Catalog, sandbox: Sandbox, *, cancelled: Callable[[], bool] = lambda: False
) -> int:
    """Перечитать заголовки кадров, прочитанных прежней версией (GPS появился в Ф2), — в
    песочнице: файлы загрузок чужие, а RAW читают exiv2 и LibRaw. Время съёмки без EXIF
    (взятое когда-то из времени файла) не теряется."""
    stale = catalog.stale_headers(HEADER_VERSION)
    shoots = {s.id: s for s in catalog.shoots()}
    done: list[tuple[PhotoId, CaptureInfo]] = []
    for loc in stale:
        if cancelled():
            break
        shoot = shoots.get(loc.shoot)
        record = catalog.photo(loc.photo)
        if shoot is None or record is None:
            continue
        path = shoot.root / loc.rel_path
        try:
            header = sandbox.call(read_header, path)
        except Exception:  # нет файла или он не читается — останется прежняя запись
            continue
        fresh = header.capture
        if fresh.captured_at is None:
            fresh = replace(
                fresh,
                captured_at=record.capture.captured_at,
                time_source=record.capture.time_source,
            )
        done.append((loc.photo, fresh))
        if len(done) >= 256:
            catalog.update_captures(done, HEADER_VERSION)
            done.clear()
    catalog.update_captures(done, HEADER_VERSION)
    return len(stale)


def refresh_library(
    catalog: Catalog,
    display: Pipeline,
    *,
    sandbox: Sandbox | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> dict[str, bool]:
    """Группы библиотеки; результат — какой вид изменился."""
    out: dict[str, bool] = {}
    if sandbox is not None:
        out["headers"] = refresh_headers(catalog, sandbox, cancelled=cancelled) > 0
    if display.has("subjects") and not cancelled():
        out["animal"] = animals(catalog, display)
    return out


def animals(catalog: Catalog, display: Pipeline) -> bool:
    """Животное — группа на метку детектора по всей библиотеке; id — по метке."""
    fp = display.fingerprint("subjects")
    rows = catalog.fetch(
        "SELECT DISTINCT a.scope, a.created_at, a.body, a.arrays FROM artifacts AS a"
        " JOIN photo_locations AS l ON a.scope = 'photo:' || l.photo_id"
        " WHERE a.role = 'subjects' AND a.fingerprint = ? AND a.status = 'ok'",
        (fp,),
    )
    marker = hashlib.sha256(
        "|".join(sorted(f"{r['scope']}@{r['created_at']}" for r in rows)).encode()
    ).hexdigest()
    by_label: dict[str, list[PhotoId]] = {}
    for r in rows:
        subjects = decode(Subjects, Encoded(r["body"], r["arrays"]))
        pid = PhotoId(r["scope"].removeprefix("photo:"))
        for label in sorted(
            {s.label for s in subjects.items if s.category is SubjectCategory.ANIMAL}
        ):
            by_label.setdefault(label, []).append(pid)
    planned = [
        Planned(
            tuple(sorted(photos)),
            ANIMAL_NAMES.get(label, label.capitalize()),
            extra={"label": label},
            fixed_id=f"ani_{hashlib.sha256(label.encode()).hexdigest()[:16]}",
        )
        for label, photos in sorted(by_label.items())
    ]
    return sync(catalog, shoot=None, kind=GroupKind.ANIMAL, planned=planned, marker=marker)
