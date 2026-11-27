"""Пересчёт групп (docs/GROUPS.md, раздел 8): съёмки (серии, события) и библиотеки (места,
сгустки, люди, животные, рёбра). Каждый вид пересчитывается, только если изменились его
входы: метка входов — в settings, тот же вход второй раз ничего не делает."""

import hashlib
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from photoranker.domain.edits import apply_edits
from photoranker.domain.photo import (
    CaptureInfo,
    PhotoId,
    PhotoLocation,
    PhotoRecord,
    ShootId,
    TimeSource,
)
from photoranker.domain.series import SeriesSet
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
from photoranker.server.groups import (
    Group,
    GroupKind,
    Planned,
    groups,
    library_groups_for,
    photo_of,
    sync,
    sync_series,
)
from photoranker.storage.catalog import Catalog, StoredArtifact, capture_sort_key, shoot_scope
from photoranker.storage.codec import Encoded, decode

log = logging.getLogger(__name__)

# Автоматические имена групп хранятся по-русски и переводятся при выдаче (groups.shown_name,
# i18n.stored): слова — в en.MESSAGES, составные имена («Тема 3», «7 октября, вечер · Казань»,
# «Человек 3 · 57 фото») — шаблонами en.PATTERNS.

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
    """Группы съёмки: события, затем серии (по результату стадии серий, правки в нём уже
    учтены) с родителем — событием; рёбра «почти дубликат» и «похож»."""
    rows = catalog.shoot_photos(shoot)  # одно чтение на события и рёбра
    artifact = (
        catalog.artifact(shoot_scope(shoot), "series", display.fingerprint("series"))
        if display.has("series")
        else None
    )
    changed, parents = events(catalog, shoot, rows, clock_offsets(artifact))
    if display.has("embedding"):
        changed |= shoot_edges(catalog, shoot, display, photos=rows)
    if display.has("series"):
        digest = hashlib.sha256(
            "|".join(f"{p}:{e}" for p, e in sorted(parents.items())).encode()
        ).hexdigest()
        changed |= sync_series(catalog, shoot, artifact, parents=parents, parents_digest=digest)
    return changed


# --- события ---------------------------------------------------------------------------

EVENT_MIN_GAP_S = 90 * 60
EVENT_MEDIAN_FACTOR = 20
MOVE_DISTANCE_M = 1_000
MOVE_MIN_GAP_S = 10 * 60
MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)  # fmt: skip


def part_of_day(hour: int) -> str:
    if 5 <= hour < 12:
        return "утро"
    if 12 <= hour < 17:
        return "день"
    if 17 <= hour < 23:
        return "вечер"
    return "ночь"


def event_name(first: datetime | None, last: datetime | None, place: str | None) -> str:
    """«7 октября, вечер · Казань»; несколько дней — «7–8 октября · Казань»; без времени —
    «Без даты»."""
    if first is None or last is None:
        when = "Без даты"
    elif first.date() == last.date():
        when = f"{first.day} {MONTHS[first.month - 1]}, {part_of_day(first.hour)}"
    elif first.month == last.month and first.year == last.year:
        when = f"{first.day}–{last.day} {MONTHS[first.month - 1]}"
    else:
        when = f"{first.day} {MONTHS[first.month - 1]} – {last.day} {MONTHS[last.month - 1]}"
    return f"{when} · {place}" if place else when


def split_events(
    frames: Sequence[tuple[str, float | None, tuple[float, float] | None]],
) -> list[list[str]]:
    """Кадры (id, время в секундах, GPS) по времени → события: граница — пауза больше
    max(90 мин, 20 × медиана пауз съёмки) или смена места (> 1 км при паузе > 10 мин).
    Кадры без времени — отдельным событием."""
    timed = sorted((f for f in frames if f[1] is not None), key=lambda f: (f[1], f[0]))
    untimed = [f[0] for f in frames if f[1] is None]
    out: list[list[str]] = []
    if timed:
        gaps = [b[1] - a[1] for a, b in pairwise(timed)]  # type: ignore[operator]
        positive = sorted(g for g in gaps if g > 0)
        median = positive[len(positive) // 2] if positive else 0.0
        limit = max(EVENT_MIN_GAP_S, EVENT_MEDIAN_FACTOR * median)
        current = [timed[0][0]]
        for (a, b), gap in zip(pairwise(timed), gaps, strict=True):
            moved = (
                a[2] is not None
                and b[2] is not None
                and gap > MOVE_MIN_GAP_S
                and haversine_m(*a[2], *b[2]) > MOVE_DISTANCE_M
            )
            if gap > limit or moved:
                out.append(current)
                current = []
            current.append(b[0])
        out.append(current)
    if untimed:
        out.append(sorted(untimed))
    return out


def _when(rec: PhotoRecord, pid: str) -> tuple[float, str]:
    key = capture_sort_key(rec.capture)
    return (math.inf if key is None else key, pid)


def clock_offsets(artifact: StoredArtifact | None) -> dict[str, float]:
    """Сдвиги часов камер из результата серий (analysis.clock): камера → секунды."""
    if artifact is None or artifact.status != "ok" or artifact.payload is None:
        return {}
    return {c.camera: c.offset_s for c in decode(SeriesSet, artifact.payload).clock}


def events(
    catalog: Catalog,
    shoot: ShootId,
    rows: Sequence[tuple[PhotoLocation, PhotoRecord]] | None = None,
    offsets: Mapping[str, float] | None = None,
) -> tuple[bool, dict[str, str]]:
    """События съёмки с правками пользователя (вид «событие»); результат — изменились ли
    группы и событие каждого кадра (родитель его серии). offsets — сдвиги часов камер: у
    второй камеры с отстающими часами её кадры иначе ушли бы в отдельное «событие»."""
    shift = offsets or {}
    if rows is None:
        rows = catalog.shoot_photos(shoot)
    records: dict[str, PhotoRecord] = {rec.id: rec for _, rec in rows}
    scope = shoot_scope(shoot)
    places: dict[str, Group] = {
        p: g
        for g in library_groups_for(catalog, list(records))
        if g.kind is GroupKind.PLACE
        for p in g.members
    }

    def when(rec: PhotoRecord) -> float | None:
        t = capture_sort_key(rec.capture)
        return None if t is None else t + shift.get(rec.capture.camera.key, 0.0)

    frames = [
        (
            rec.id,
            when(rec),
            (rec.capture.gps.lat, rec.capture.gps.lon) if rec.capture.gps else None,
        )
        for rec in records.values()
    ]
    place_of = {i: places[i].id if i in places else "" for i, _, _ in frames}
    named = sorted({f"{g.id}={g.name}" for g in places.values()})
    parts = [f"{i}:{t}:{g}:{place_of[i]}" for i, t, g in sorted(frames, key=str)]
    parts += [catalog.edits_digest(scope, GroupKind.EVENT.value), *named]
    marker = hashlib.sha256("|".join(parts).encode()).hexdigest()
    partition = apply_edits(split_events(frames), catalog.edits(scope, GroupKind.EVENT.value))
    planned: list[Planned] = []
    parents: dict[str, str] = {}
    for members in partition:
        ordered = sorted(
            members, key=lambda p: (capture_sort_key(records[p].capture) or math.inf, p)
        )
        times = [t for p in ordered if (t := records[p].capture.captured_at) is not None]
        clock = lambda t: t.replace(tzinfo=None)  # noqa: E731
        first = min(times, key=clock) if times else None
        last = max(times, key=clock) if times else None
        counts: dict[str, int] = {}
        for p in ordered:
            if p in places:
                counts[places[p].id] = counts.get(places[p].id, 0) + 1
        place_id = max(counts, key=lambda k: (counts[k], k)) if counts else None
        place_name = next((g.name for g in places.values() if g.id == place_id), None)
        extra = {
            "first": first.isoformat() if first else None,
            "last": last.isoformat() if last else None,
            "place": place_id,
        }
        planned.append(Planned(tuple(ordered), event_name(first, last, place_name), extra=extra))
    changed = sync(catalog, shoot=shoot, kind=GroupKind.EVENT, planned=planned, marker=marker)
    for g in groups(catalog, shoot, GroupKind.EVENT):
        for p in g.members:
            parents[p] = g.id
    return changed, parents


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
    models_dir: Path | None = None,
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
    if not cancelled():
        out["visual"] = visual(catalog, display, load_vocabulary(models_dir))
    if not cancelled() and people_enabled(catalog):
        out["person"] = persons(catalog, display)
    if not cancelled():
        out["group_similar"] = group_similarity(catalog, display)
    if not cancelled():  # имя события — по месту: места изменились — события тоже
        out["event"] = False
        for shoot in catalog.shoots():
            out["event"] |= refresh_shoot(catalog, shoot.id, display)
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


# --- рёбра съёмки: почти дубликаты и похожие ----------------------------------------------

DUPLICATE_SIMILARITY = 0.97
DUPLICATE_NO_EXIF_SIMILARITY = 0.985
SIMILAR_K = 8
SIMILAR_MIN = 0.75
_EXIF_TIMES = frozenset({TimeSource.EXIF_ORIGINAL, TimeSource.EXIF_DIGITIZED})


def _quality(rec: PhotoRecord) -> tuple[int, int, int, str]:
    """Какая версия кадра основная: больше пикселей, затем больше байт, затем с EXIF."""
    exif = 1 if rec.capture.time_source in _EXIF_TIMES else 0
    return (rec.size.area, rec.byte_size, exif, rec.id)


def same_moment_other_file(a: PhotoRecord, b: PhotoRecord, similarity: float) -> bool:
    """Другая версия того же снимка, а не соседний кадр серии: серия статичной сцены похожа
    так же сильно, но у её кадров те же размеры, формат и почти тот же объём."""
    ta, tb = a.capture.captured_at, b.capture.captured_at
    exif_a, exif_b = a.capture.time_source in _EXIF_TIMES, b.capture.time_source in _EXIF_TIMES
    if exif_a and exif_b:
        if ta is None or tb is None or similarity < DUPLICATE_SIMILARITY:
            return False
        if abs((ta.replace(tzinfo=None) - tb.replace(tzinfo=None)).total_seconds()) > 0.001:
            return False
        other_file = (
            a.size != b.size
            or a.format != b.format
            or abs(a.byte_size - b.byte_size) > 0.2 * max(a.byte_size, b.byte_size)
        )
        return other_file
    if exif_a != exif_b:  # одна версия без EXIF (пересохранена, отправлена мессенджером)
        ra, rb = a.size.width / a.size.height, b.size.width / b.size.height
        return similarity >= DUPLICATE_NO_EXIF_SIMILARITY and abs(ra - rb) <= 0.01 * max(ra, rb)
    return False


def shoot_edges(
    catalog: Catalog,
    shoot: ShootId,
    display: Pipeline,
    photos: Sequence[tuple[PhotoLocation, PhotoRecord]] | None = None,
) -> bool:
    """Рёбра съёмки по эмбеддингам DINOv2: «почти дубликат» (другая версия того же снимка →
    duplicate_of) и «похож» (k ближайших со сходством ≥ порога). Пересчёт — только если
    изменились эмбеддинги или состав."""
    from photoranker.domain.series import Embedding

    fp = display.fingerprint("embedding")
    # отпечаток входа — по метаданным результатов: тела (20 000 векторов съёмки — секунды)
    # читаются, только если пересчёт и правда нужен
    meta = catalog.shoot_artifacts(shoot, "embedding", fp, payload=False)
    if photos is None:
        photos = catalog.shoot_photos(shoot)
    records = {rec.id: rec for _, rec in photos}
    scope = shoot_scope(shoot)
    marker = hashlib.sha256(
        "|".join(
            sorted(f"{p}@{a.created_at}" for p, a in meta.items() if a.status == "ok")
            + sorted(records)
        ).encode()
    ).hexdigest()
    key = f"edges:{scope}"
    if catalog.setting(key) == marker:
        return False
    arts = catalog.shoot_artifacts(shoot, "embedding", fp)
    ids = sorted(p for p, a in arts.items() if a.status == "ok" and a.payload and p in records)
    vectors = (
        np.stack([decode(Embedding, arts[PhotoId(p)].payload).vector for p in ids])  # type: ignore[arg-type]
        if ids
        else np.zeros((0, 1), np.float32)
    )
    rows: list[tuple[str, str, str, str, float]] = []
    for start in range(0, len(ids), 512):
        sims = vectors[start : start + 512] @ vectors.T
        for i in range(sims.shape[0]):
            a = ids[start + i]
            row = sims[i]
            row[start + i] = -1.0  # не сам с собой
            order = np.argsort(-row)[:SIMILAR_K]
            for j in order:
                if row[j] < SIMILAR_MIN:
                    break
                b = ids[int(j)]
                lo, hi = (a, b) if a < b else (b, a)  # ребро без направления
                rows.append((scope, "similar", lo, hi, round(float(row[j]), 4)))
            for j in np.nonzero(row >= min(DUPLICATE_SIMILARITY, DUPLICATE_NO_EXIF_SIMILARITY))[0]:
                b = ids[int(j)]
                if a >= b:
                    continue
                sim = float(row[j])
                ra, rb = records[PhotoId(a)], records[PhotoId(b)]
                if same_moment_other_file(ra, rb, sim):
                    dup, main = (a, b) if _quality(ra) < _quality(rb) else (b, a)
                    rows.append((scope, "duplicate", dup, main, round(sim, 4)))
    unique = {(r[0], r[1], r[2], r[3]): r for r in rows}
    with catalog.transaction() as conn:
        before = {
            (r[0], r[1], r[2])
            for r in conn.execute(
                "SELECT kind, a, b FROM edges WHERE scope = ? AND kind IN ('similar', 'duplicate')",
                (scope,),
            )
        }
        after = {(r[1], r[2], r[3]) for r in unique.values()}
        conn.execute(
            "DELETE FROM edges WHERE scope = ? AND kind IN ('similar', 'duplicate')", (scope,)
        )
        conn.executemany("INSERT INTO edges VALUES (?, ?, ?, ?, ?)", list(unique.values()))
        dups_changed = {x for k, a, b in before ^ after if k == "duplicate" for x in (a, b)}
        if dups_changed:  # duplicate_of и итог — в записях кадров
            catalog.mark_changes(conn, shoot, photos=dups_changed)
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?)"
            " ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (key, marker),
        )
    return before != after


# --- тематические сгустки -----------------------------------------------------------------

VISUAL_MIN_CLUSTER = 5
VISUAL_PCA = 50
LABEL_MIN_PROBABILITY = 1e-3  # подпись словаря увереннее — имя, иначе «Тема N»
VISUAL_NAMES = "тема-1"  # i18n: нет — метка правила имён: сменилась — пересчёт переименует


@dataclass(frozen=True)
class Vocabulary:
    """Словарь тем: русские имена и векторы подсказок SigLIP 2 (siglip2-vocab-ru.npz)."""

    labels: tuple[str, ...]
    embeds: np.ndarray  # (N, D), нормированы
    logit_scale: float
    logit_bias: float
    version: str

    def best(self, vector: np.ndarray) -> tuple[str, float] | None:
        cos = self.embeds @ vector
        i = int(np.argmax(cos))
        p = 1.0 / (1.0 + math.exp(-(float(cos[i]) * self.logit_scale + self.logit_bias)))
        return (self.labels[i], p) if p >= LABEL_MIN_PROBABILITY else None


def load_vocabulary(models_dir: Path | None = None) -> Vocabulary | None:
    from photoranker.assets import SIGLIP_VOCABULARY
    from photoranker.pipeline.models import default_models_dir

    path = (models_dir or default_models_dir()) / SIGLIP_VOCABULARY
    if not path.is_file():
        return None
    with np.load(path) as z:
        return Vocabulary(
            tuple(str(x) for x in z["labels"]),
            z["embeds"].astype(np.float32),
            float(z["logit_scale"]),
            float(z["logit_bias"]),
            hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        )


def visual(catalog: Catalog, display: Pipeline, vocabulary: Vocabulary | None) -> bool:
    """Сгустки по смыслу кадра во всей библиотеке: HDBSCAN (PCA до 50 измерений), шум — без
    сгустка; правки «сгусток» поверх; имя — ближайшая тема словаря SigLIP 2 к среднему
    вектору сгустка. Без SigLIP — по эмбеддингу DINOv2 и без имён."""
    from photoranker.domain.series import Embedding

    role = "semantic" if display.has("semantic") else "embedding"
    if not display.has(role):
        return False
    fp = display.fingerprint(role)
    rows = catalog.fetch(
        "SELECT DISTINCT a.scope, a.created_at, a.body, a.arrays FROM artifacts AS a"
        " JOIN photo_locations AS l ON a.scope = 'photo:' || l.photo_id"
        " WHERE a.role = ? AND a.fingerprint = ? AND a.status = 'ok' ORDER BY a.scope",
        (role, fp),
    )
    named = vocabulary is not None and role == "semantic"
    marker = hashlib.sha256(
        "|".join(
            [role, fp, *(f"{r['scope']}@{r['created_at']}" for r in rows),
             catalog.edits_digest("library", GroupKind.VISUAL.value),
             vocabulary.version if named and vocabulary else "-", VISUAL_NAMES]
        ).encode()
    ).hexdigest()  # fmt: skip
    if catalog.setting(f"groups.{GroupKind.VISUAL.value}:library") == marker:
        return False
    ids = [r["scope"].removeprefix("photo:") for r in rows]
    partition: list[list[str]] = []
    vectors = np.zeros((0, 1), np.float32)
    if len(ids) >= VISUAL_MIN_CLUSTER:
        vectors = np.stack(
            [decode(Embedding, Encoded(r["body"], r["arrays"])).vector for r in rows]
        ).astype(np.float32)
        from sklearn.cluster import HDBSCAN
        from sklearn.decomposition import PCA

        dims = min(VISUAL_PCA, len(ids) - 1, vectors.shape[1])
        reduced = PCA(n_components=dims, svd_solver="full").fit_transform(vectors)
        labels = HDBSCAN(min_cluster_size=VISUAL_MIN_CLUSTER, copy=True).fit(reduced).labels_
        # шум — по одному кадру: правка «перенести в сгусток» может забрать его в группу
        partition = [[pid] for pid, label in zip(ids, labels, strict=True) if label < 0]
        clusters: dict[int, list[str]] = {}
        for pid, label in zip(ids, labels, strict=True):
            if label >= 0:
                clusters.setdefault(int(label), []).append(pid)
        partition += list(clusters.values())
        if named and vocabulary is not None and vocabulary.embeds.shape[1] != vectors.shape[1]:
            # словарь от другой модели (обновили одно без другого) — без имён, а не сбой
            log.warning(
                "словарь тем на %d измерений, смысловые векторы — на %d: сгустки без имён",
                vocabulary.embeds.shape[1],
                vectors.shape[1],
            )
            named = False
    edited = [
        g
        for g in apply_edits(partition, catalog.edits("library", GroupKind.VISUAL.value))
        if len(g) >= 2
    ]
    index = {pid: i for i, pid in enumerate(ids)}
    edited.sort(key=lambda g: (-len(g), min(g)))
    planned: list[Planned] = []
    for number, members in enumerate(edited, start=1):
        name = f"Тема {number}"  # i18n: нет — переводит stored()
        extra: dict[str, object] = {"embedding": role}
        if named and vocabulary is not None:
            centre = vectors[[index[p] for p in members]].mean(axis=0)
            centre /= max(float(np.linalg.norm(centre)), 1e-12)
            best = vocabulary.best(centre)
            if best is not None:
                name = best[0]
                extra |= {"label": best[0], "score": round(best[1], 4)}
        planned.append(Planned(tuple(sorted(members)), name, extra=extra))
    by_name: dict[str, list[int]] = {}
    for i, plan in enumerate(planned):
        by_name.setdefault(plan.name, []).append(i)
    for name, idx in by_name.items():
        for n, i in enumerate(idx[1:], start=2):  # уже по убыванию размера
            planned[i] = replace(planned[i], name=f"{name} ({n})")
    return sync(catalog, shoot=None, kind=GroupKind.VISUAL, planned=planned, marker=marker)


# --- люди ----------------------------------------------------------------------------------

PEOPLE_SETTING = "people.enabled"
PERSON_DISTANCE = 1.0 - 0.363  # косинус ≥ 0,363 — один человек (отправная точка OpenCV SFace)
PERSON_NEIGHBOURS = 30


def face_fingerprint(display: Pipeline) -> str:
    """Отпечаток эмбеддингов лиц — и когда в конвейере показа стадии нет (узнавание
    выключено: она не считается, но отпечаток тот же, что при включённом)."""
    from photoranker.stages.face_embeddings import FaceEmbeddingStage

    if display.has("face_embeddings"):
        return display.fingerprint("face_embeddings")
    return Pipeline((*display.stages, FaceEmbeddingStage())).fingerprint("face_embeddings")


def people_enabled(catalog: Catalog) -> bool:
    return catalog.setting(PEOPLE_SETTING) == "1"


def persons(catalog: Catalog, display: Pipeline) -> bool:
    """Люди библиотеки: лица (эмбеддинги SFace) → агломеративные сгустки по косинусу со
    средней связью, связность — 30 ближайших (масштабируется на десятки тысяч лиц); человек —
    от двух лиц. Правки «человек» — на уровне лица («кадр#лицо»). Имени нет, пока его не
    дал пользователь: «Человек 3 · 57 фото». Рёбра «вместе на кадре» — число общих кадров."""
    from photoranker.domain.people import FaceEmbeddings
    from photoranker.stages.face_embeddings import FaceEmbeddingStage

    fp = (
        Pipeline((*display.stages, FaceEmbeddingStage())).fingerprint("face_embeddings")
        if not display.has("face_embeddings")
        else display.fingerprint("face_embeddings")
    )
    rows = catalog.fetch(
        "SELECT DISTINCT a.scope, a.created_at, a.body, a.arrays FROM artifacts AS a"
        " JOIN photo_locations AS l ON a.scope = 'photo:' || l.photo_id"
        " WHERE a.role = 'face_embeddings' AND a.fingerprint = ? AND a.status = 'ok'"
        " ORDER BY a.scope",
        (fp,),
    )
    edits = catalog.edits("library", GroupKind.PERSON.value)
    marker = hashlib.sha256(
        "|".join(
            [fp, *(f"{r['scope']}@{r['created_at']}" for r in rows),
             catalog.edits_digest("library", GroupKind.PERSON.value)]
        ).encode()
    ).hexdigest()  # fmt: skip
    if catalog.setting(f"groups.{GroupKind.PERSON.value}:library") == marker:
        return False
    units: list[str] = []
    vectors: list[np.ndarray] = []
    for r in rows:
        pid = r["scope"].removeprefix("photo:")
        found = decode(FaceEmbeddings, Encoded(r["body"], r["arrays"]))
        for i, item in enumerate(found.items):
            if item is not None:
                units.append(f"{pid}#{i}")
                vectors.append(item.vector)
    partition: list[list[str]] = [[u] for u in units]
    if len(units) >= 2:
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.neighbors import kneighbors_graph

        x = np.stack(vectors)
        graph = kneighbors_graph(
            x, n_neighbors=min(PERSON_NEIGHBOURS, len(units) - 1), metric="cosine"
        )
        labels = (
            AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=PERSON_DISTANCE,
                connectivity=graph,
            )
            .fit(x)
            .labels_
        )
        clusters: dict[int, list[str]] = {}
        for u, label in zip(units, labels, strict=True):
            clusters.setdefault(int(label), []).append(u)
        partition = list(clusters.values())
    people = [g for g in apply_edits(partition, edits) if len(g) >= 2]
    people.sort(key=lambda g: (-len({photo_of(u) for u in g}), min(g)))
    planned = []
    for number, members in enumerate(people, start=1):
        photos = len({photo_of(u) for u in members})
        name = f"Человек {number} · {_photos(photos)}"  # i18n: нет — переводит stored()
        planned.append(Planned(tuple(sorted(members)), name))
    changed = sync(catalog, shoot=None, kind=GroupKind.PERSON, planned=planned, marker=marker)
    _cooccurrence(catalog)
    return changed


def _photos(n: int) -> str:
    return f"{n} фото"  # «фото» не склоняется; i18n: нет — переводит stored()


def _cooccurrence(catalog: Catalog) -> None:
    """Рёбра «вместе на кадре» между людьми: число общих кадров."""
    rows = catalog.fetch(
        "SELECT m.group_id, m.photo_id FROM group_members AS m JOIN groups AS g"
        " ON g.id = m.group_id WHERE g.kind = 'person' AND g.deleted_at IS NULL"
    )
    by_photo: dict[str, set[str]] = {}
    for r in rows:
        by_photo.setdefault(r["photo_id"], set()).add(r["group_id"])
    counts: dict[tuple[str, str], int] = {}
    for people in by_photo.values():
        for a in people:
            for b in people:
                if a < b:
                    counts[(a, b)] = counts.get((a, b), 0) + 1
    with catalog.transaction() as conn:
        conn.execute("DELETE FROM edges WHERE scope = 'library' AND kind = 'cooccur'")
        conn.executemany(
            "INSERT INTO edges VALUES ('library', 'cooccur', ?, ?, ?)",
            [(a, b, float(n)) for (a, b), n in sorted(counts.items())],
        )


def erase_people(catalog: Catalog) -> dict[str, int]:
    """Выключить узнавание и стереть всё, что известно о лицах: эмбеддинги, группы людей, их
    правки и рёбра; манифесты съёмок получают removed. Затем VACUUM: данные лиц не остаются
    в свободных страницах файла каталога."""
    people = catalog.fetch("SELECT id FROM groups WHERE kind = 'person'")
    ids = [r["id"] for r in people]
    with catalog.transaction() as conn:
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, '0')"
            " ON CONFLICT (key) DO UPDATE SET value = '0'",
            (PEOPLE_SETTING,),
        )
        shoots: dict[str, set[str]] = {}
        for gid in ids:
            for (sid,) in conn.execute(
                "SELECT DISTINCT l.shoot_id FROM group_members AS m JOIN photo_locations AS l"
                " ON l.photo_id = m.photo_id WHERE m.group_id = ?",
                (gid,),
            ).fetchall():
                shoots.setdefault(sid, set()).add(gid)
        affected_photos: dict[str, set[str]] = {}
        for sid, pid in conn.execute(
            "SELECT DISTINCT l.shoot_id, l.photo_id FROM face_members AS f"
            " JOIN photo_locations AS l ON l.photo_id = f.photo_id"
        ).fetchall():
            affected_photos.setdefault(sid, set()).add(pid)
        for sid in set(shoots) | set(affected_photos):
            catalog.mark_changes(
                conn,
                ShootId(sid),
                photos=affected_photos.get(sid, set()),
                removed_groups=sorted(shoots.get(sid, set())),
            )
        removed = {
            "embeddings": conn.execute(
                "DELETE FROM artifacts WHERE role = 'face_embeddings'"
            ).rowcount,
            "people": len(ids),
            "edits": conn.execute("DELETE FROM group_edits WHERE kind = 'person'").rowcount,
            "edges": conn.execute("DELETE FROM edges WHERE kind = 'cooccur'").rowcount,
        }
        conn.execute("DELETE FROM face_members")
        conn.execute(
            "DELETE FROM group_members"
            " WHERE group_id IN (SELECT id FROM groups WHERE kind = 'person')"
        )
        conn.execute("DELETE FROM groups WHERE kind = 'person'")
        conn.execute("DELETE FROM settings WHERE key LIKE 'groups.person:%'")
    catalog.vacuum()
    return removed


# --- похожие группы ------------------------------------------------------------------------

GROUP_SIMILAR_MIN = 0.8
SIMILAR_GROUP_KINDS = ("event", "place", "visual", "person", "animal", "manual")


def group_similarity(catalog: Catalog, display: Pipeline) -> bool:
    """Рёбра «похожие группы»: косинус средних смысловых векторов кадров (SigLIP 2, без него —
    DINOv2) не ниже GROUP_SIMILAR_MIN; группы от двух кадров. Пересчёт — при изменении
    состава групп или векторов."""
    from photoranker.domain.series import Embedding

    role = "semantic" if display.has("semantic") else "embedding"
    if not display.has(role):
        return False
    rows = catalog.fetch(
        "SELECT g.id, m.photo_id FROM groups AS g JOIN group_members AS m ON m.group_id = g.id"
        f" WHERE g.deleted_at IS NULL AND g.kind IN ({','.join('?' * len(SIMILAR_GROUP_KINDS))})"
        " ORDER BY g.id, m.photo_id",
        SIMILAR_GROUP_KINDS,
    )
    members: dict[str, list[str]] = {}
    for r in rows:
        members.setdefault(r["id"], []).append(r["photo_id"])
    members = {g: ps for g, ps in members.items() if len(ps) >= 2}
    fp = display.fingerprint(role)
    photos = sorted({p for ps in members.values() for p in ps})
    arts: dict[str, Any] = {}
    for i in range(0, len(photos), 500):
        chunk = [f"photo:{p}" for p in photos[i : i + 500]]
        marks = ",".join("?" * len(chunk))
        for r in catalog.fetch(
            "SELECT scope, created_at, body, arrays FROM artifacts WHERE role = ?"
            f" AND fingerprint = ? AND status = 'ok' AND scope IN ({marks})",
            (role, fp, *chunk),
        ):
            arts[r["scope"].removeprefix("photo:")] = r
    marker = hashlib.sha256(
        "|".join(
            [role, fp, *(f"{g}:{','.join(ps)}" for g, ps in sorted(members.items())),
             *(f"{p}@{arts[p]['created_at']}" for p in sorted(arts))]
        ).encode()
    ).hexdigest()  # fmt: skip
    if catalog.setting("edges:group_similar") == marker:
        return False
    vectors = {
        p: decode(Embedding, Encoded(a["body"], a["arrays"])).vector for p, a in arts.items()
    }
    ids, centres = [], []
    for g, ps in sorted(members.items()):
        vs = [vectors[p] for p in ps if p in vectors]
        if len(vs) < 2:
            continue
        c = np.mean(vs, axis=0)
        ids.append(g)
        centres.append(c / max(float(np.linalg.norm(c)), 1e-12))
    rows_out: list[tuple[str, str, float]] = []
    if centres:
        m = np.stack(centres) @ np.stack(centres).T
        rows_out = [
            (ids[i], ids[j], round(float(m[i, j]), 4))
            for i in range(len(ids))
            for j in range(i + 1, len(ids))
            if m[i, j] >= GROUP_SIMILAR_MIN
        ]
    with catalog.transaction() as conn:
        conn.execute("DELETE FROM edges WHERE scope = 'library' AND kind = 'group_similar'")
        conn.executemany("INSERT INTO edges VALUES ('library', 'group_similar', ?, ?, ?)", rows_out)
        conn.execute(
            "INSERT INTO settings (key, value) VALUES ('edges:group_similar', ?)"
            " ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (marker,),
        )
    return True
