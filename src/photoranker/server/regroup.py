"""Пересчёт групп (docs/GROUPS.md, раздел 8): съёмки (серии, события) и библиотеки (места,
сгустки, люди, животные, рёбра). Каждый вид пересчитывается, только если изменились его
входы: метка входов — в settings, тот же вход второй раз ничего не делает."""

import hashlib
import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from photoranker.domain.edits import apply_edits
from photoranker.domain.photo import CaptureInfo, PhotoId, ShootId
from photoranker.domain.subjects import SubjectCategory, Subjects
from photoranker.geo import (
    EARTH_RADIUS_M,
    Gazetteer,
    centroid,
    coordinates_name,
    haversine_m,
    open_gazetteer,
)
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
    geo_dir: Path | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> dict[str, bool]:
    """Группы библиотеки; результат — какой вид изменился."""
    out: dict[str, bool] = {}
    if sandbox is not None:
        out["headers"] = refresh_headers(catalog, sandbox, cancelled=cancelled) > 0
    if display.has("subjects") and not cancelled():
        out["animal"] = animals(catalog, display)
    if not cancelled():
        out["place"] = places(catalog, open_gazetteer(geo_dir))
    return out


PLACE_RADIUS_M = 200.0


def places(catalog: Catalog, gazetteer: Gazetteer | None) -> bool:
    """Места библиотеки: кадры с GPS → DBSCAN (гаверсинус, 200 м, от двух кадров); кадр без
    соседей ближе 200 м — место из одного кадра. Правки пользователя (вид «место») — поверх.
    Имя — по справочнику GeoNames, без него — по координатам."""
    rows = catalog.fetch(
        "SELECT id, json_extract(capture, '$.gps.lat') AS lat,"
        " json_extract(capture, '$.gps.lon') AS lon, capture_sort FROM photos"
        " WHERE json_extract(capture, '$.gps.lat') IS NOT NULL"
        " AND id IN (SELECT photo_id FROM photo_locations) ORDER BY id"
    )
    edits = catalog.edits("library", GroupKind.PLACE.value)
    marker = hashlib.sha256(
        "|".join(
            [
                *(f"{r['id']}:{r['lat']:.7f}:{r['lon']:.7f}" for r in rows),
                catalog.edits_digest("library", GroupKind.PLACE.value),
                gazetteer.version if gazetteer else "-",
            ]
        ).encode()
    ).hexdigest()
    if catalog.setting(f"groups.{GroupKind.PLACE.value}:library") == marker:
        return False
    point = {r["id"]: (float(r["lat"]), float(r["lon"])) for r in rows}
    when = {r["id"]: r["capture_sort"] if r["capture_sort"] is not None else math.inf for r in rows}
    partition: list[list[str]] = []
    if rows:
        from sklearn.cluster import DBSCAN

        coords = np.radians(np.array([point[r["id"]] for r in rows]))
        labels = (
            DBSCAN(
                eps=PLACE_RADIUS_M / EARTH_RADIUS_M,
                min_samples=2,
                metric="haversine",
                algorithm="ball_tree",
            )
            .fit(coords)
            .labels_
        )
        clusters: dict[int, list[str]] = {}
        for r, label in zip(rows, labels, strict=True):
            if label < 0:
                partition.append([r["id"]])
            else:
                clusters.setdefault(int(label), []).append(r["id"])
        partition.extend(clusters.values())
    groups = apply_edits(partition, edits)
    planned: list[Planned] = []
    for members in groups:
        lat, lon = centroid(point[p] for p in members)
        radius = max(haversine_m(lat, lon, *point[p]) for p in members)
        info = gazetteer.name(lat, lon) if gazetteer is not None else None
        name = (
            info.short
            if info is not None and (info.city or info.region)
            else coordinates_name(lat, lon)
        )
        extra = {
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "radius_m": round(radius, 1),
            **(
                {
                    "city": info.city,
                    "district": info.district,
                    "region": info.region,
                    "country": info.country,
                    "country_code": info.country_code,
                }
                if info is not None
                else {}
            ),
        }
        ordered = tuple(sorted(members, key=lambda p: (when[p], p)))
        planned.append(Planned(ordered, name, extra=extra))
    # одинаковые имена (два места в одном городе) — различить: «Казань», «Казань (2)»…
    by_name: dict[str, list[int]] = {}
    for i, plan in enumerate(planned):
        by_name.setdefault(plan.name, []).append(i)
    for name, idx in by_name.items():
        if len(idx) > 1:
            for n, i in enumerate(sorted(idx, key=lambda i: -len(planned[i].units))[1:], start=2):
                planned[i] = replace(planned[i], name=f"{name} ({n})")
    return sync(catalog, shoot=None, kind=GroupKind.PLACE, planned=planned, marker=marker)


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
