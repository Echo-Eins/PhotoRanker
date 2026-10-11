"""Пересчёт групп (docs/GROUPS.md, раздел 8): съёмки (серии, события) и библиотеки (места,
сгустки, люди, животные, рёбра). Каждый вид пересчитывается, только если изменились его
входы: метка входов — в settings, тот же вход второй раз ничего не делает."""

import hashlib
from collections.abc import Callable

from photoranker.domain.photo import PhotoId, ShootId
from photoranker.domain.subjects import SubjectCategory, Subjects
from photoranker.pipeline.pipeline import Pipeline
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


def refresh_library(
    catalog: Catalog, display: Pipeline, *, cancelled: Callable[[], bool] = lambda: False
) -> dict[str, bool]:
    """Группы библиотеки; результат — какой вид изменился."""
    out: dict[str, bool] = {}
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
