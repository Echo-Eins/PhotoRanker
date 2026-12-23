"""Манифест v1 — «таблица ответа» сервера (PLATFORM, раздел 4; docs/SERVER.md, раздел 7).

Строится из каталога пакетно: по одному запросу на роль для всей съёмки, а не по кадру.
Решение кадра — итог двух голосов:
- система (ранжирование серий): лучший в серии и одиночный без брака — best; равноценные
  лучшему (Outcome.EQUAL: различия только при 100 %) — review; серия, где брак у всех, —
  наименьший из брака review (момент может быть неповторим, решать фотографу); брак —
  reject; запасные и слабые — keep; кадр без оценки (не проанализирован, серий нет) —
  review;
- пользователь (best / keep / reject / только звёзды). Его выбор главнее, а его best
  заменяет выбор системы во всей серии: лучшие системы без решения пользователя — keep.
Рейтинг: у брака −1 (так XMP понимают Lightroom и darktable), иначе звёзды пользователя,
а без них — предложенный системой по профилю съёмки (SYSTEM_RATING).

Разница ?since=R: кадры и группы, изменённые после ревизии R, целиком; id убранного — в
removed. Помеченное с запасом (вся серия кадра, чьё решение поменялось: итог соседей
зависит от него) — не ошибка: клиент просто перезаписывает запись.
"""

import csv
import io
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from photoranker.analysis import findings as rules
from photoranker.analysis import vlm
from photoranker.analysis.ranking import REJECT_CODES, WEIGHTS, RankingParams
from photoranker.domain.decisions import Choice, Decision
from photoranker.domain.exposure import ExposureReport
from photoranker.domain.findings import FEATURE_TEXT, FINDING_TEXT, Finding, FindingCode
from photoranker.domain.geometry import Box
from photoranker.domain.photo import (
    PhotoId,
    PhotoLocation,
    PhotoRecord,
    Shoot,
    ShootKind,
    TimeSource,
)
from photoranker.domain.ranking import Outcome, PhotoVerdict, SeriesRanking, ShootRanking
from photoranker.domain.sharpness import FocusReport
from photoranker.domain.subjects import Face, Faces, SubjectCategory, Subjects, TargetLevel
from photoranker.i18n import stored, tr, using
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.stage import PhotoStage
from photoranker.server.groups import (
    Group,
    GroupKind,
    groups,
    library_groups_for,
    shown_name,
)
from photoranker.server.query import PhotoFacts, QueryError, parse
from photoranker.server.regroup import refresh_shoot
from photoranker.storage.catalog import Catalog, shoot_scope
from photoranker.storage.codec import decode
from photoranker.web.library import camera_text

SCHEMA_ID = "photoranker.manifest/1"
SYSTEM_RATING = {"best": 4, "review": 3, "keep": 2, "reject": -1, "duplicate": 0}
DEFAULT_PRESET = {"name": "standard", "version": 1}
FINDING_RULES = rules.FindingParams()
RANKING = RankingParams()
_WEIGHT = dict(WEIGHTS)
_TIME_SOURCE = {
    TimeSource.EXIF_ORIGINAL: "exif",
    TimeSource.EXIF_DIGITIZED: "exif_digitized",
    TimeSource.EXIF_MODIFIED: "exif_modified",
    TimeSource.FILE_MTIME: "file_mtime",
    TimeSource.UNKNOWN: None,
}
_ROLE_ORDER = {"primary": 0, "copy": 1, "raw": 2}
CSV_COLUMNS = (
    "photo_id", "client_path", "raw_path", "time", "camera", "lens", "focal_mm", "f_number",
    "exposure_s", "iso", "decision", "decision_source", "rating", "color", "system_decision",
    "rank", "of", "score", "contested", "reason", "series", "event", "scene", "place",
    "persons", "animals", "findings", "keywords", "duplicate_of",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Requester:
    """Для кого манифест: client.files — пути этого устройства."""

    device_id: str  # «local» — этот компьютер без сопряжения
    device_name: str
    local: bool


@dataclass(frozen=True, slots=True)
class SystemVote:
    value: str
    rank: int | None
    of: int | None
    score: float | None
    contested: bool
    reason: str
    verdict: PhotoVerdict | None


def _r(x: float | None, digits: int = 3) -> float | None:
    return None if x is None else round(float(x), digits)


def _box(b: Box | None) -> list[int] | None:
    return None if b is None else [round(b.x0), round(b.y0), round(b.x1), round(b.y1)]


def _iso(t: datetime | None) -> str | None:
    return None if t is None else t.isoformat()


def _zone(t: datetime | None) -> str | None:
    if t is None or t.tzinfo is None:
        return None
    offset = t.utcoffset()
    if offset is None:
        return None
    minutes = int(offset.total_seconds() // 60)
    sign = "+" if minutes >= 0 else "-"
    return f"{sign}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


def effect(f: Finding, verdict: PhotoVerdict | None) -> str:
    """reject — из-за неё кадр в браке; warn — снижает балл; info — только пометка."""
    if (
        verdict is not None
        and verdict.rejected
        and f.code in REJECT_CODES
        and f.severity >= RANKING.reject_severity
    ):
        return "reject"
    return "warn" if _WEIGHT.get(f.code.value, 0.0) < 0 else "info"


def finding_text(f: Finding, subjects: Subjects | None) -> str:
    """Находка словами на языке запроса (словарь FINDING_TEXT — по-русски, как у страницы)."""
    text = tr(FINDING_TEXT.get(f.code, f.code.value))
    if f.subject is None:
        return text
    kind = None
    if subjects is not None:
        kind = next((s.category for s in subjects.items if s.index == f.subject), None)
    n = f.subject + 1
    if kind is SubjectCategory.PERSON:
        return tr("{finding} у человека №{n}", finding=text, n=n)
    if kind is SubjectCategory.ANIMAL:
        return tr("{finding} у животного №{n}", finding=text, n=n)
    return tr("{finding} у объекта №{n}", finding=text, n=n)


def _reject_texts(v: PhotoVerdict, subjects: Subjects | None) -> str:
    bad = [f for f in v.findings if effect(f, v) == "reject"] or list(v.findings)
    return ", ".join(finding_text(f, subjects) for f in bad[:3]) or tr("тяжёлые находки")


def system_votes(
    ranking: ShootRanking | None, subjects: Mapping[PhotoId, Subjects]
) -> dict[PhotoId, tuple[SystemVote, SeriesRanking]]:
    """Голос системы за каждый кадр; причина — на языке запроса."""
    out: dict[PhotoId, tuple[SystemVote, SeriesRanking]] = {}
    if ranking is None:
        return out
    for s in ranking.items:
        size = len(s.verdicts)
        equal = sum(v.outcome is Outcome.EQUAL for v in s.verdicts)
        for v in s.verdicts:
            subj = subjects.get(v.photo)
            if not v.analyzed:
                value, reason = "review", tr("Кадр ещё не проанализирован")
            elif v.rank == 1 and v.rejected and size > 1:
                value = "review"
                reason = tr(
                    "Брак у всех кадров серии; этот — наименьший: {findings}",
                    findings=_reject_texts(v, subj),
                )
            elif v.rejected:
                value, reason = "reject", tr("Брак: {findings}", findings=_reject_texts(v, subj))
            elif v.rank == 1:
                value = "best"
                reason = (
                    tr("Одиночный кадр без брака")
                    if size == 1
                    else tr("Лучший в серии из {n}", n=size)
                )
                if equal and v.note:
                    # заметка — ответ модели как есть
                    reason = tr(
                        "{reason}; из {n} равноценных выбрала модель: {note}",
                        reason=reason,
                        n=equal + 1,
                        note=v.note,
                    )
                elif equal:
                    reason = tr(
                        "{reason}; равноценных ему — {n}: выбор за вами", reason=reason, n=equal
                    )
            elif v.outcome is Outcome.EQUAL:
                value, reason = "review", tr("Равноценен лучшему: различия только при 100 %")
            else:
                value = "keep"
                worst = sorted(
                    (f for f in v.findings if effect(f, v) == "warn"), key=lambda f: -f.severity
                )
                rel = {c.feature: c.value for c in v.contributions}
                if worst:
                    detail = finding_text(worst[0], subj)
                elif rel.get("focus.visible") and v.sharpness is not None:
                    detail = tr(
                        "мягче лучшего на экране: резкость {pct} %", pct=round(100 * v.sharpness)
                    )
                elif v.sharpness is not None and v.sharpness < 0.95:
                    detail = tr(
                        "резкость при 100 % — {pct} % от лучшего", pct=round(100 * v.sharpness)
                    )
                else:
                    detail = tr("ниже лучшего по баллу")
                kind = tr("запасной") if v.outcome is Outcome.SPARE else tr("слабее лучшего")
                reason = tr(
                    "{rank}-й из {n}, {kind}: {detail}",
                    rank=v.rank,
                    n=size,
                    kind=kind,
                    detail=detail,
                )
            vote = SystemVote(
                value,
                v.rank if v.analyzed else None,
                size,
                _r(v.score) if v.analyzed else None,
                s.disputed,
                reason,
                v,
            )
            out[v.photo] = (vote, s)
    return out


def _no_vote(reason: str) -> SystemVote:
    return SystemVote("review", None, None, None, False, reason, None)


def duplicates(catalog: Catalog, shoot: Shoot, present: set[PhotoId]) -> dict[PhotoId, PhotoId]:
    """Неосновная версия → основная (рёбра «почти дубликат»; цепочки — до основной)."""
    edges = {
        PhotoId(r["a"]): PhotoId(r["b"])
        for r in catalog.fetch(
            "SELECT a, b FROM edges WHERE scope = ? AND kind = 'duplicate'",
            (shoot_scope(shoot.id),),
        )
        if r["a"] in present and r["b"] in present
    }
    out: dict[PhotoId, PhotoId] = {}
    for dup in edges:
        main, seen = edges[dup], {dup}
        while main in edges and main not in seen:
            seen.add(main)
            main = edges[main]
        out[dup] = main
    return out


def with_duplicates(
    votes: Mapping[PhotoId, SystemVote], duplicate_of: Mapping[PhotoId, PhotoId]
) -> dict[PhotoId, SystemVote]:
    """Неосновные версии — duplicate; если лучшим в серии вышла неосновная версия, лучший —
    её основная (тот же снимок лучшего качества)."""
    from dataclasses import replace as _replace

    out = dict(votes)
    for dup, main in duplicate_of.items():
        if out[dup].value == "best" and out[main].value in ("keep", "review"):
            out[main] = _replace(out[main], value="best", reason=out[dup].reason)
        out[dup] = _replace(
            out[dup],
            value="duplicate",
            reason=tr("Другая версия того же снимка: основная — больше пикселей или байт"),
        )
    return out


def final_values(
    votes: Mapping[PhotoId, SystemVote],
    user: Mapping[PhotoId, Decision],
    series_of: Mapping[PhotoId, Sequence[PhotoId]],
) -> dict[PhotoId, str]:
    """Итог: выбор пользователя, иначе системы; best пользователя в серии снимает лучших
    системы без своего решения (они — keep)."""
    out: dict[PhotoId, str] = {}
    for pid, vote in votes.items():
        mine = user.get(pid, Decision()).choice
        if mine is not None:
            out[pid] = mine.value
            continue
        value = vote.value
        mates = series_of.get(pid, ())
        if value == "best" and any(
            user.get(m, Decision()).choice is Choice.BEST for m in mates if m != pid
        ):
            value = "keep"
        out[pid] = value
    return out


def _load[T](
    catalog: Catalog, shoot: Shoot, display: Pipeline, role: str, tp: type[T]
) -> dict[PhotoId, T]:
    if not display.has(role):
        return {}
    return catalog.shoot_results(shoot.id, role, display.fingerprint(role), tp)


def _shoot_artifact[T](
    catalog: Catalog, shoot: Shoot, display: Pipeline, role: str, tp: type[T]
) -> T | None:
    if not display.has(role):
        return None
    a = catalog.artifact(shoot_scope(shoot.id), role, display.fingerprint(role))
    if a is None or a.status != "ok" or a.payload is None:
        return None
    return decode(tp, a.payload)


def pipeline_digest(display: Pipeline) -> str:
    import hashlib

    roles = sorted(s.provides.name for s in display.order)
    joined = "|".join(f"{r}={display.fingerprint(r)}" for r in roles)
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


def refresh(catalog: Catalog, shoot: Shoot, display: Pipeline) -> Shoot:
    """Группы-серии — по последнему расчёту серий (если он новее), и свежая ревизия."""
    refresh_shoot(catalog, shoot.id, display)
    fresh = catalog.shoot_by_id(shoot.id)
    if fresh is None:
        raise KeyError(tr("нет съёмки {id}", id=shoot.id))
    return fresh


def build(
    catalog: Catalog,
    shoot: Shoot,
    *,
    display: Pipeline,
    requester: Requester,
    server: Mapping[str, Any],
    since: int | None = None,
    facts_out: dict[PhotoId, PhotoFacts] | None = None,
) -> dict[str, Any]:
    """shoot — после refresh: группы приведены к сериям, ревизия свежая."""
    revision = shoot.revision
    base = since if since is not None and 0 <= since <= revision else None

    rows = catalog.shoot_photos(shoot.id)
    locations: dict[PhotoId, list[PhotoLocation]] = {}
    records: dict[PhotoId, PhotoRecord] = {}
    for loc, rec in rows:
        locations.setdefault(rec.id, []).append(loc)
        records[rec.id] = rec
    order = sorted(records, key=lambda p: _time_order(records[p]))

    subjects = _load(catalog, shoot, display, "subjects", Subjects)
    focus = _load(catalog, shoot, display, "focus", FocusReport)
    faces = _load(catalog, shoot, display, "faces", Faces)
    exposure = _load(catalog, shoot, display, "exposure", ExposureReport)
    photo_roles = [s.provides.name for s in display.order if isinstance(s, PhotoStage)]
    statuses = catalog.shoot_statuses(
        shoot.id, [(role, display.fingerprint(role)) for role in photo_roles]
    )
    ranking = _shoot_artifact(catalog, shoot, display, "ranking", ShootRanking)
    if ranking is not None:  # выбор модели среди равноценных — как на странице
        ranking = vlm.apply(ranking, catalog.vlm_choices(shoot.id))
    voted = system_votes(ranking, subjects)
    no_ranking = (
        tr("Оценки нет: модели не установлены")
        if not display.has("ranking")
        else tr("Оценки ещё нет: кадр не попал в расчёт серий")
    )
    votes = {p: voted[p][0] if p in voted else _no_vote(no_ranking) for p in records}
    duplicate_of = duplicates(catalog, shoot, set(records))
    votes = with_duplicates(votes, duplicate_of)
    series_ranked = {p: voted[p][1].verdicts for p in voted}
    mates = {p: tuple(v.photo for v in vs) for p, vs in series_ranked.items()}
    user = catalog.decisions(shoot.id)
    times = catalog.decision_times(shoot.id)
    final = final_values(votes, user, mates)
    keywords = catalog.keywords(shoot.id)

    # группы съёмки любого вида и группы библиотеки, у которых есть кадры этой съёмки
    all_groups = groups(catalog, shoot.id) + library_groups_for(catalog, list(records))
    series_groups = [g for g in all_groups if g.kind is GroupKind.SERIES]
    member_of: dict[PhotoId, list[Group]] = {}
    for g in all_groups:
        for pid in g.members:
            if pid in records:
                member_of.setdefault(pid, []).append(g)
    # выводимые группы: решения и находки (набор постоянный, пустая — размер 0) и альбомы —
    # по фактам кадров этой съёмки
    derived = derived_groups(shoot, order, final, votes)
    for g in derived:
        for pid in g.members:
            member_of.setdefault(pid, []).append(g)
    facts = {
        pid: photo_facts(pid, shoot, records[pid], final[pid], user.get(pid), votes[pid],
                         keywords.get(pid, ()), member_of.get(pid, []))
        for pid in order
    }  # fmt: skip
    if facts_out is not None:  # для альбомов по всей библиотеке
        facts_out.update(facts)
    albums = album_groups(catalog, order, facts)
    for g in albums:
        for pid in g.members:
            member_of.setdefault(pid, []).append(g)
    derived += albums
    all_groups = all_groups + derived

    revisions: dict[tuple[str, str], int] = {
        (c.entity, c.entity_id): c.revision for c in catalog.changes(shoot.id)
    }
    if base is not None:
        changed = catalog.changes(shoot.id, base)
        photo_ids = {PhotoId(c.entity_id) for c in changed if c.entity == "photo"}
        # итог соседей по серии зависит от решения кадра — их тоже
        for pid in list(photo_ids):
            photo_ids.update(mates.get(pid, ()))
            for g in member_of.get(pid, ()):
                photo_ids.update(g.members)
        group_ids = {c.entity_id for c in changed if c.entity == "group" and not c.deleted}
        group_ids.update(g.id for pid in photo_ids for g in member_of.get(pid, ()))
        removed_photos = sorted(
            c.entity_id for c in changed if c.entity == "photo" and c.entity_id not in records
        )
        removed_groups = sorted(
            c.entity_id
            for c in changed
            if c.entity == "group" and c.deleted and c.entity_id not in {g.id for g in all_groups}
        )
        selected = [p for p in order if p in photo_ids]
        # выводимые группы зависят от решений и находок кадров: в разнице — если изменился
        # хоть один кадр; без изменений разница пустая (на ней держится опрос клиентов)
        shown_groups = [
            g for g in all_groups if g.id in group_ids or (g in derived and bool(photo_ids))
        ]
    else:
        removed_photos, removed_groups = [], []
        selected = order
        shown_groups = all_groups

    person_of = _persons(catalog, list(records))
    files = _client_files(catalog, shoot, requester, locations)
    errors: list[dict[str, Any]] = []
    analysis: dict[PhotoId, dict[str, Any]] = {}
    for pid in order:
        missing = [r for r in photo_roles if pid not in statuses[r]]
        failed = [r for r in photo_roles if (a := statuses[r].get(pid)) and a.status == "error"]
        errors.extend(
            {"photo_id": pid, "stage": role, "message": statuses[role][pid].error or ""}
            for role in failed
        )
        status = "error" if failed else "partial" if missing else "done"
        analysis[pid] = {"status": status, "missing": missing}

    group_records = [_group(g, shoot, records, final, revisions) for g in shown_groups]
    photos = [
        _photo(
            pid,
            shoot,
            records[pid],
            locations[pid],
            votes[pid],
            final[pid],
            user.get(pid),
            times.get(pid),
            member_of.get(pid, []),
            final,
            analysis[pid],
            files.get(pid),
            subjects.get(pid),
            focus.get(pid),
            faces.get(pid),
            exposure.get(pid),
            keywords.get(pid, ()),
            revisions.get(("photo", pid), 0),
            duplicate_of.get(pid),
            person_of,
        )
        for pid in selected
    ]
    times_known = [t for r in records.values() if (t := r.capture.captured_at) is not None]
    camera_clock = lambda t: t.replace(tzinfo=None)  # noqa: E731 — пояс есть не у всех кадров
    counts = {
        v: sum(1 for p in order if final[p] == v) for v in ("best", "keep", "review", "reject")
    }
    return {
        "schema": SCHEMA_ID,
        "generated_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "revision": revision,
        "base_revision": base,
        "server": dict(server) | {"pipeline": pipeline_digest(display)},
        "shoot": {
            "id": shoot.id,
            "name": shoot.name,
            "kind": shoot.kind.value,
            "first": _iso(min(times_known, key=camera_clock)) if times_known else None,
            "last": _iso(max(times_known, key=camera_clock)) if times_known else None,
        },
        "device": {"id": requester.device_id, "name": requester.device_name},
        "preset": dict(DEFAULT_PRESET),
        "summary": {
            "photos": len(order),
            "analyzed": sum(1 for p in order if analysis[p]["status"] == "done"),
            "series": len(series_groups),
            **counts,
            "duplicates": sum(1 for p in order if final[p] == "duplicate"),
            "errors": len({e["photo_id"] for e in errors}),
        },
        "groups": group_records,
        "photos": photos,
        "removed": {"photos": removed_photos, "groups": removed_groups},
        "errors": errors,
    }


def _time_order(rec: PhotoRecord) -> tuple[int, float, str]:
    from photoranker.storage.catalog import capture_sort_key

    key = capture_sort_key(rec.capture)
    return (0, key, rec.id) if key is not None else (1, 0.0, rec.id)


def _client_files(
    catalog: Catalog,
    shoot: Shoot,
    requester: Requester,
    locations: Mapping[PhotoId, Sequence[PhotoLocation]],
) -> dict[PhotoId, list[dict[str, Any]]]:
    """Файлы кадров у запросившего устройства. У папки на диске сервера «устройство» —
    этот компьютер: пути относительно папки съёмки, только для локального запроса."""
    out: dict[PhotoId, list[dict[str, Any]]] = {}
    if shoot.kind is ShootKind.PATH:
        if not requester.local:
            return out
        raws = catalog.fetch(
            "SELECT photo_id, client_path, byte_size, mtime FROM client_files"
            " WHERE shoot_id = ? AND device_id = 'local' AND role = 'raw' ORDER BY client_path",
            (shoot.id,),
        )
        for pid, locs in locations.items():
            for i, loc in enumerate(sorted(locs, key=lambda x: x.rel_path)):
                mtime = datetime.fromtimestamp(loc.mtime_ns / 1e9).astimezone()
                out.setdefault(pid, []).append(
                    {
                        "path": loc.rel_path,
                        "role": "primary" if i == 0 else "copy",
                        "size": loc.byte_size,
                        "mtime": mtime.isoformat(timespec="seconds"),
                    }
                )
        for r in raws:  # RAW-спутники JPEG (ingest.split_raw)
            if PhotoId(r["photo_id"]) in out:
                out[PhotoId(r["photo_id"])].append(
                    {
                        "path": r["client_path"],
                        "role": "raw",
                        "size": r["byte_size"],
                        "mtime": r["mtime"],
                    }
                )
        return out
    rows = catalog.fetch(
        "SELECT photo_id, client_path, role, byte_size, mtime FROM client_files"
        " WHERE shoot_id = ? AND device_id = ?",
        (shoot.id, requester.device_id),
    )
    for r in sorted(rows, key=lambda r: (_ROLE_ORDER.get(r["role"], 9), r["client_path"])):
        out.setdefault(PhotoId(r["photo_id"]), []).append(
            {
                "path": r["client_path"],
                "role": r["role"],
                "size": r["byte_size"],
                "mtime": r["mtime"],
            }
        )
    return out


def _photo(
    pid: PhotoId,
    shoot: Shoot,
    rec: PhotoRecord,
    locs: Sequence[PhotoLocation],
    vote: SystemVote,
    value: str,
    user: Decision | None,
    when: tuple[str, str | None] | None,
    member_of: Sequence[Group],
    final: Mapping[PhotoId, str],
    analysis: Mapping[str, Any],
    files: list[dict[str, Any]] | None,
    subjects: Subjects | None,
    focus: FocusReport | None,
    faces: Faces | None,
    exposure: ExposureReport | None,
    keywords: Iterable[str],
    revision: int,
    duplicate_of: str | None,
    person_of: Mapping[tuple[str, int], str],
) -> dict[str, Any]:
    c = rec.capture
    v = vote.verdict
    u = user if user is not None and not user.is_default else None
    rating = final_rating(value, u)
    rel = min(loc.rel_path for loc in locs)
    stored = rel.rsplit("/", 1)[-1]
    source = "raw_preview" if shoot.kind is ShootKind.UPLOAD and stored != pid else "file"
    series = None
    in_series = [g for g in member_of if g.kind is GroupKind.SERIES]
    if in_series:
        g = in_series[0]
        series = {
            "id": g.id,
            "position": g.members.index(pid) + 1,
            "size": len(g.members),
            "best": [m for m in g.members if final.get(m) == "best"],
        }
    return {
        "photo_id": pid,
        "revision": revision,
        "client": None if not files else {"files": files},
        "image": {
            "format": rec.format.value,
            "source": source,
            "width": rec.size.width,
            "height": rec.size.height,
        },
        "capture": {
            "time": _iso(c.captured_at),
            "time_zone": _zone(c.captured_at),
            "time_source": _TIME_SOURCE.get(c.time_source),
            "camera": camera_text(c) or None,
            "lens": c.lens,
            "focal_mm": _r(c.focal_length_mm, 1),
            "f_number": _r(c.f_number, 1),
            "exposure_s": _r(c.exposure_time_s, 6),
            "iso": c.iso,
            "gps": None
            if c.gps is None
            else {
                "lat": c.gps.lat,
                "lon": c.gps.lon,
                "source": "exif",
                "altitude_m": _r(c.gps.altitude_m, 1),
                "direction_deg": _r(c.gps.direction_deg, 1),
            },
        },
        "analysis": dict(analysis),
        "decision": {
            "value": value,
            "rating": rating,
            "color": u.color.value if u and u.color else None,
            "source": "user" if u else "system",
            "system": {
                "value": vote.value,
                "rating": SYSTEM_RATING[vote.value],
                "color": None,
                "rank": vote.rank,
                "of": vote.of,
                "score": vote.score,
                "contested": vote.contested,
                "reason": vote.reason,
            },
            "user": None
            if u is None
            else {
                "value": u.choice.value if u.choice else None,
                "rating": u.rating,
                "color": u.color.value if u.color else None,
                "at": when[0] if when else None,
            },
        },
        "series": series,
        "main": _main(focus, subjects, v),
        "findings": []
        if v is None
        else [
            {
                "code": f.code.value,
                "effect": effect(f, v),
                "severity": _r(f.severity, 2),
                "confidence": _r(f.confidence, 2),
                "subject": f.subject,
                "region": _box(f.region),
                "text": finding_text(f, subjects),
                "evidence": {k: _r(x) for k, x in f.evidence.items()},
            }
            for f in v.findings
        ],
        "contributions": []
        if v is None
        else [
            {
                "code": x.feature,
                "value": _r(x.value),
                "weight": x.weight,
                "amount": _r(x.amount),
                "text": tr(FEATURE_TEXT.get(x.feature, x.feature)),
            }
            for x in v.contributions
        ],
        "subjects": None
        if subjects is None
        else [
            {
                "index": s.index,
                "kind": s.category.value,
                "label": s.label,
                "box": _box(s.box),
                "score": _r(s.score),
                "prominence": _r(s.prominence),
                "face": _box(s.face.box) if s.face is not None else None,
                "person": _person(pid, s.face, faces, person_of),
            }
            for s in subjects.items
        ],
        "people": _people(subjects, faces),
        "animals": None
        if subjects is None
        else {
            "count": sum(s.category is SubjectCategory.ANIMAL for s in subjects.items),
            "labels": sorted(
                {s.label for s in subjects.items if s.category is SubjectCategory.ANIMAL}
            ),
        },
        "exposure": _exposure(exposure, v),
        "keywords": list(keywords),
        "groups": [g.id for g in member_of],
        "duplicate_of": duplicate_of,
        "place": next(
            (
                {"id": g.id, "name": shown_name(g.name, g.name_source)}
                for g in member_of
                if g.kind is GroupKind.PLACE
            ),
            None,
        ),
        "ui_path": f"/#/s/{shoot.id}/p/{pid}",
    }


# имена выводимых групп — автоматические: хранятся по-русски, переводятся при выдаче (_group)
DECISION_GROUPS = {
    "best": "Лучшие",
    "keep": "Оставить",
    "review": "На проверку",
    "reject": "Брак",
    "duplicate": "Дубликаты",
}
FINDING_GROUPS = {
    FindingCode.FOCUS_MISSED: "Фокус мимо",
    FindingCode.SOFT_OVERALL: "Мягкие кадры",
    FindingCode.CAMERA_SHAKE: "Шевелёнка",
    FindingCode.SUBJECT_MOTION: "Смаз объекта",
    FindingCode.EYES_CLOSED: "Закрытые глаза",
    FindingCode.EYES_HALF_CLOSED: "Полузакрытые глаза",
    FindingCode.HIGHLIGHTS_CLIPPED: "Выбитые света",
    FindingCode.SHADOWS_CRUSHED: "Проваленные тени",
    FindingCode.SUBJECT_UNDEREXPOSED: "Недодержка",
    FindingCode.SUBJECT_OVEREXPOSED: "Пересвет",
    FindingCode.SUBJECT_CUT: "Срезанные лица",
    FindingCode.CUT_AT_JOINT: "Край по суставу",
}


def _derived_id(prefix: str, shoot: Shoot, key: str) -> str:
    import hashlib

    return f"{prefix}_{hashlib.sha256(f'{shoot.id}|{key}'.encode()).hexdigest()[:16]}"


def final_rating(value: str, user: Decision | None) -> int:
    """Итоговые звёзды: у брака −1, иначе звёзды пользователя, без них — системы."""
    if value == "reject":
        return -1
    return user.rating if user is not None and user.rating else SYSTEM_RATING[value]


def derived_groups(
    shoot: Shoot,
    order: Sequence[PhotoId],
    final: Mapping[PhotoId, str],
    votes: Mapping[PhotoId, SystemVote],
) -> list[Group]:
    """Решения и находки как группы съёмки: id детерминирован (съёмка + значение), набор
    постоянный — группа без кадров есть с размером 0, а не исчезает."""
    out = [
        Group(
            _derived_id("dec", shoot, value),
            shoot.id,
            GroupKind.DECISION,
            name,
            "auto",
            None,
            tuple(p for p in order if final[p] == value),
            {"value": value},
        )
        for value, name in DECISION_GROUPS.items()
    ]
    for code, name in FINDING_GROUPS.items():
        members = tuple(
            p
            for p in order
            if (v := votes[p].verdict) is not None
            and any(f.code is code and effect(f, v) != "info" for f in v.findings)
        )
        out.append(
            Group(
                _derived_id("fnd", shoot, code.value),
                shoot.id,
                GroupKind.FINDING,
                name,
                "auto",
                None,
                members,
                {"code": code.value},
            )
        )
    return out


def photo_facts(
    pid: PhotoId,
    shoot: Shoot,
    rec: PhotoRecord,
    value: str,
    user: Decision | None,
    vote: SystemVote,
    keywords: Iterable[str],
    member_of: Sequence[Group],
) -> PhotoFacts:
    u = user if user is not None and not user.is_default else None
    v = vote.verdict
    by_kind: dict[str, list[tuple[str, str]]] = {}
    for g in member_of:
        by_kind.setdefault(g.kind.value, []).append((g.id, g.name))
        if g.name_source == "auto":
            # запрос находит автоматическое имя на обоих языках: «тема:Закаты», «theme:Sunsets»
            with using("en"):
                english = stored(g.name)
            if english != g.name:
                by_kind[g.kind.value].append((g.id, english))
    t = rec.capture.captured_at
    return PhotoFacts(
        pid,
        shoot.name,
        value,
        final_rating(value, u),
        u.color.value if u and u.color else None,
        () if v is None else tuple(f.code.value for f in v.findings if effect(f, v) != "info"),
        None if t is None else t.date(),
        camera_text(rec.capture) or None,
        rec.capture.lens,
        tuple(keywords),
        {k: tuple(items) for k, items in by_kind.items()},
    )


def album_groups(
    catalog: Catalog, order: Sequence[PhotoId], facts: Mapping[PhotoId, PhotoFacts]
) -> list[Group]:
    """Умные альбомы библиотеки с составом по этой съёмке. Альбом с испорченным запросом
    (сохранён до изменения языка) — пустой, а не ошибка манифеста."""
    from dataclasses import replace as _replace

    out = []
    for album in groups(catalog, None, GroupKind.ALBUM):
        try:
            predicate = parse(str(album.extra.get("rule", "")))
        except QueryError:
            out.append(_replace(album, members=()))
            continue
        out.append(_replace(album, members=tuple(p for p in order if predicate(facts[p]))))
    return out


def _persons(catalog: Catalog, photos: Sequence[str]) -> dict[tuple[str, int], str]:
    """(кадр, номер лица) → человек; пусто, если узнавание выключено."""
    out: dict[tuple[str, int], str] = {}
    for i in range(0, len(photos), 500):
        chunk = list(photos[i : i + 500])
        rows = catalog.fetch(
            "SELECT f.group_id, f.photo_id, f.face FROM face_members AS f JOIN groups AS g"
            " ON g.id = f.group_id WHERE g.deleted_at IS NULL"
            f" AND f.photo_id IN ({','.join('?' * len(chunk))})",
            chunk,
        )
        for r in rows:
            out[(r["photo_id"], int(r["face"]))] = r["group_id"]
    return out


def _person(
    pid: str,
    face: Face | None,
    faces: Faces | None,
    person_of: Mapping[tuple[str, int], str],
) -> str | None:
    """Человек объекта: его лицо — одно из лиц кадра (та же рамка)."""
    if face is None or faces is None or not person_of:
        return None
    for i, f in enumerate(faces.items):
        if f.box == face.box:
            return person_of.get((pid, i))
    return None


def _main(
    report: FocusReport | None, subjects: Subjects | None, v: PhotoVerdict | None
) -> dict[str, Any] | None:
    if report is None:
        return None
    if v is not None and v.analyzed:
        subject = v.main_subject
    else:
        subject = rules.main_subject(report, FINDING_RULES, subjects)
    targets = rules.subject_targets(report, subject, FINDING_RULES)
    found = None
    if subject is not None and subjects is not None:
        found = next((s for s in subjects.items if s.index == subject), None)
    t = targets[0] if targets else None
    rel = None if v is None else v.sharpness
    return {
        "kind": found.category.value if found is not None else "scene",
        "label": found.label if found is not None else None,
        "subject": subject,
        "target": (t.target.level if t is not None else TargetLevel.FRAME).name.lower(),
        "sharpness": {
            "sigma": _r(t.edge_sigma_frame if t is not None else report.frame_sigma_frame),
            "vs_best": _r(rel),
        },
    }


def _people(subjects: Subjects | None, faces: Faces | None) -> dict[str, Any] | None:
    if subjects is None and faces is None:
        return None
    count = None
    if subjects is not None:
        count = sum(s.category is SubjectCategory.PERSON for s in subjects.items)
    closed = smiling = opened = None
    if faces is not None:
        states = [rules.face_eyes_state(f, FINDING_RULES) for f in faces.items]
        closed = states.count("closed")
        opened = states.count("open")
        smiling = sum(rules.smiling(f, FINDING_RULES) for f in faces.items)
        count = max(count or 0, len(faces.items))
    return {"count": count, "eyes_closed": closed, "eyes_open": opened, "smiling": smiling}


def _exposure(r: ExposureReport | None, v: PhotoVerdict | None) -> dict[str, Any] | None:
    if r is None:
        return None
    median = None
    main = v.main_subject if v is not None else None
    for s in r.subjects:
        if s.subject == main:
            tones = s.face or s.body
            median = None if tones is None else tones.p50
    return {
        "subject_median": _r(median),
        "clipped_high": _r(r.frame.clipped),
        "clipped_low": _r(r.frame.crushed),
    }


def _group(
    g: Group,
    shoot: Shoot,
    records: Mapping[PhotoId, PhotoRecord],
    final: Mapping[PhotoId, str],
    revisions: Mapping[tuple[str, str], int],
) -> dict[str, Any]:
    members = [m for m in g.members if m in records]
    times = [t for m in members if (t := records[m].capture.captured_at) is not None]
    clock = lambda t: t.replace(tzinfo=None)  # noqa: E731
    best = [m for m in members if final.get(m) == "best"]
    cover = best[0] if best else (members[0] if members else None)
    return {
        "id": g.id,
        "revision": revisions.get(("group", g.id), 0),
        "kind": g.kind.value,
        "name": shown_name(g.name, g.name_source),
        "name_source": g.name_source,
        "parent": g.parent,
        "size": len(members),
        **(
            {"library_size": len(g.members)}
            if g.shoot_id is None and g.kind is not GroupKind.ALBUM
            else {}
        ),
        "cover": cover,
        "time": {
            "first": _iso(min(times, key=clock)) if times else None,
            "last": _iso(max(times, key=clock)) if times else None,
        },
        "stats": {
            v: sum(1 for m in members if final.get(m) == v)
            for v in ("best", "keep", "review", "reject", "duplicate")
        },
        "geo": {k: g.extra[k] for k in ("lat", "lon", "radius_m")}
        if g.kind is GroupKind.PLACE and "lat" in g.extra
        else None,
        "rule": g.extra.get("rule") if g.kind is GroupKind.ALBUM else None,
        "ui_path": f"/#/s/{shoot.id}/p/{cover}" if cover else f"/#/s/{shoot.id}",
    }


def to_csv(manifest: Mapping[str, Any]) -> bytes:
    """Одна строка — один кадр (PLATFORM, раздел 4.4); UTF-8 с BOM — так его открывает
    Excel; списки — через «; », группы — по именам."""
    names = {g["id"]: g["name"] for g in manifest["groups"]}
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(CSV_COLUMNS)
    for p in manifest["photos"]:
        files = (p["client"] or {}).get("files", [])
        primary = next((f["path"] for f in files if f["role"] == "primary"), "")
        raw = "; ".join(f["path"] for f in files if f["role"] == "raw")
        c, d, s = p["capture"], p["decision"], p["decision"]["system"]
        series = p["series"]["id"] if p["series"] else None
        w.writerow(
            [
                p["photo_id"], primary, raw, c["time"] or "", c["camera"] or "", c["lens"] or "",
                _cell(c["focal_mm"]), _cell(c["f_number"]), _cell(c["exposure_s"]), _cell(c["iso"]),
                d["value"], d["source"], d["rating"], d["color"] or "", s["value"],
                _cell(s["rank"]), _cell(s["of"]), _cell(s["score"]),
                tr("да") if s["contested"] else "", s["reason"],
                names.get(series, "") if series else "", "", "", "",
                "", "; ".join((p["animals"] or {}).get("labels", [])),
                "; ".join(f["code"] for f in p["findings"]), "; ".join(p["keywords"]),
                p["duplicate_of"] or "",
            ]
        )  # fmt: skip
    return "﻿".encode() + buf.getvalue().encode("utf-8")


def _cell(x: object) -> str:
    return "" if x is None else str(x)


__all__ = ["CSV_COLUMNS", "SCHEMA_ID", "FindingCode", "Requester", "build", "refresh", "to_csv"]
