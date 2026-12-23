"""Данные Атласа (docs/ATLAS.md, раздел 2): кадры области столбцами и группы.

Столбцы извлекаются из манифестов съёмок — тот же итог решений (с правками
пользователя), те же группы, что видят клиенты, — и кэшируются по ревизии каждой съёмки:
манифест целиком в памяти не держится (на 20 000 кадров это сотни мегабайт объектов),
только его столбцы. Манифест для столбцов собирается по-русски (имена групп — как хранятся,
с name_source): кэш общий для всех языков, имена переводит ответ Атласа (service.response).
"""

import contextlib
import hashlib
import json
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from photoranker.domain.photo import ShootId
from photoranker.i18n import tr, using
from photoranker.pipeline.pipeline import Pipeline
from photoranker.server import albums
from photoranker.server import manifest as mf
from photoranker.storage.catalog import Catalog

DECISIONS = ("best", "keep", "review", "reject", "duplicate")
# состав столбцов: сменился — кэш на диске прежнего состава не читается
COLUMNS_VERSION = "5"
# виды групп Атласа: находки и решения — фильтры по столбцам, а не узлы
KINDS = ("event", "series", "place", "visual", "person", "animal", "manual", "album")


@dataclass(slots=True)
class Columns:
    """Кадры съёмки столбцами (порядок — как в манифесте)."""

    ids: list[str] = field(default_factory=list)
    t: list[float | None] = field(default_factory=list)  # секунды по часам камеры
    decision: list[int] = field(default_factory=list)  # индекс в DECISIONS
    rating: list[int] = field(default_factory=list)
    # оставлен человеком (P: «лучший» или «оставить») — как флаг pick страницы отбора
    pick: list[int] = field(default_factory=list)
    people: list[tuple[int | None, ...]] = field(default_factory=list)
    score: list[float | None] = field(default_factory=list)
    sharpness: list[float | None] = field(default_factory=list)  # резкость цели к лучшим серии
    # ширина размытия края цели, пиксели кадра анализа (абсолютная: больше — мягче); у серии из
    # одного кадра «к лучшим серии» всегда 1, а это — нет
    blur: list[float | None] = field(default_factory=list)
    exposure: list[float | None] = field(default_factory=list)  # медиана яркости объекта
    w: list[int] = field(default_factory=list)
    h: list[int] = field(default_factory=list)
    gps: list[tuple[float, float] | None] = field(default_factory=list)
    groups: list[list[str]] = field(default_factory=list)  # id групп видов KINDS
    findings: list[list[str]] = field(default_factory=list)
    group_info: dict[str, dict[str, Any]] = field(default_factory=dict)


def _time(s: str | None) -> float | None:
    if not s:
        return None
    try:
        t = datetime.fromisoformat(s)
    except ValueError:
        return None
    # часы камеры без пояса: секунды «как на часах», одинаково для всех кадров
    return t.replace(tzinfo=None).timestamp() if t.tzinfo is None else t.timestamp()


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and math.isfinite(v) else None


def columns(manifest: dict[str, Any]) -> Columns:
    c = Columns()
    for g in manifest["groups"]:
        if g["kind"] in KINDS:
            c.group_info[g["id"]] = {
                "id": g["id"],
                "kind": g["kind"],
                "name": g["name"],
                "name_source": g.get("name_source"),  # auto — имя переводится при выдаче
                "parent": g.get("parent"),
                "cover": g.get("cover"),
            }
    for p in manifest["photos"]:
        c.ids.append(p["photo_id"])
        c.t.append(_time(p["capture"]["time"]))
        d = p["decision"]
        c.decision.append(DECISIONS.index(d["value"]) if d["value"] in DECISIONS else 1)
        c.rating.append(int(d["rating"]))
        c.pick.append(int((d.get("user") or {}).get("value") in ("best", "keep")))
        people = p.get("people") or {}
        c.people.append(
            (
                people.get("count"),
                people.get("eyes_open"),
                people.get("eyes_closed"),
                people.get("smiling"),
            )
        )
        c.score.append(_num(d["system"].get("score")))
        main = p.get("main") or {}
        c.sharpness.append(_num((main.get("sharpness") or {}).get("vs_best")))
        c.blur.append(_num((main.get("sharpness") or {}).get("sigma")))
        c.exposure.append(_num((p.get("exposure") or {}).get("subject_median")))
        c.w.append(int(p["image"]["width"]))
        c.h.append(int(p["image"]["height"]))
        gps = p["capture"].get("gps")
        c.gps.append((float(gps["lat"]), float(gps["lon"])) if gps else None)
        c.groups.append([g for g in p["groups"] if g in c.group_info])
        c.findings.append([f["code"] for f in p["findings"] if f["effect"] != "info"])
    return c


class _Cache:
    def __init__(self, size: int) -> None:
        self._items: OrderedDict[tuple[object, ...], Columns] = OrderedDict()
        self._lock = threading.Lock()
        self._size = size

    def get(self, key: tuple[object, ...]) -> Columns | None:
        with self._lock:
            found = self._items.get(key)
            if found is not None:
                self._items.move_to_end(key)
            return found

    def put(self, key: tuple[object, ...], value: Columns) -> None:
        with self._lock:
            self._items[key] = value
            while len(self._items) > self._size:
                self._items.popitem(last=False)


_cache = _Cache(256)


def display_key(display: Pipeline) -> tuple[str, ...]:
    return tuple(display.fingerprint(s.provides) for s in display.stages)


def _disk_path(cache_dir: Path, shoot_id: str, revision: int, shown: tuple[str, ...]) -> Path:
    digest = hashlib.sha256("|".join((COLUMNS_VERSION, *shown)).encode()).hexdigest()[:12]
    return cache_dir / f"{shoot_id}-{revision}-{digest}.json"


def _load_disk(path: Path) -> Columns | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    c = Columns(**{k: v for k, v in raw.items() if k != "gps"})
    c.gps = [None if g is None else (g[0], g[1]) for g in raw["gps"]]
    return c


def _save_disk(path: Path, c: Columns) -> None:
    """Кэш на диске — по возможности: одну съёмку собирают разом запрос Атласа и его
    фоновая служба, а в Windows файл, который сейчас читают, нельзя ни заменить, ни удалить.
    Не записалось — в следующий раз соберётся заново."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # своё временное имя у каждого писателя: общее рвали бы друг у друга посреди записи
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(asdict(c), ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        return
    # прежние ревизии этой съёмки больше не нужны
    for old in path.parent.glob(f"{path.name.split('-')[0]}-*.json"):
        if old != path:
            with contextlib.suppress(OSError):  # Windows: её сейчас читают — уберётся потом
                old.unlink(missing_ok=True)


def shoot_columns(
    catalog: Catalog, shoot: Any, display: Pipeline, cache_dir: Path | None = None
) -> Columns:
    """Столбцы съёмки. Ревизия съёмки не менялась со сборки — `refresh` нечего обновлять
    (новые результаты анализа и правки двигают ревизию), и он не вызывается вовсе.
    `cache_dir` — кэш на диске по ревизии: после перезапуска сервера Атлас открывается
    сразу (задание Атласа прогревает его после каждого изменения)."""
    shown = display_key(display)
    before = (str(catalog.path), shoot.id, shoot.revision, shown)
    found = _cache.get(before)
    if found is not None:
        return found
    if cache_dir is not None:
        found = _load_disk(_disk_path(cache_dir, shoot.id, shoot.revision, shown))
        if found is not None:
            _cache.put(before, found)
            return found
    fresh = mf.refresh(catalog, shoot, display)
    after = (str(catalog.path), fresh.id, fresh.revision, shown)
    found = _cache.get(after)
    if found is None:
        requester = mf.Requester("local", "", True)
        facts: dict[Any, Any] = {}
        with using("ru"):  # хранимые имена групп и тексты — кэш один на все языки
            built = mf.build(
                catalog, fresh, display=display, requester=requester, server={}, facts_out=facts
            )
        found = columns(built)
        # тот же манифест — факты поиска по библиотеке (язык запросов): прогрев без своей сборки
        albums.remember_facts(catalog, fresh.id, fresh.revision, shown, facts)
        _cache.put(after, found)
        if cache_dir is not None:
            _save_disk(_disk_path(cache_dir, fresh.id, fresh.revision, shown), found)
    _cache.put(before, found)
    return found


def parse_scope(scope: str) -> tuple[list[str], list[str]] | None:
    """Область Атласа: library — вся библиотека; иначе через запятую съёмки и группы
    (альбомы, коллекции, любые группы): «shoot:<id>,shoot:<id>,group:<id>». None — вся."""
    if scope in ("", "library"):
        return None
    shoots: list[str] = []
    groups: list[str] = []
    for item in scope.split(","):
        kind, _, ident = item.partition(":")
        if not ident or kind not in ("shoot", "group"):
            raise ValueError(tr("область — library или через запятую shoot:<id> и group:<id>"))
        (shoots if kind == "shoot" else groups).append(ident)
    if len(shoots) + len(groups) > 500:
        raise ValueError(tr("в области больше 500 съёмок и групп"))
    return sorted(set(shoots)), sorted(set(groups))


def normalize_scope(scope: str) -> str:
    """Одна и та же область — одна строка (снимки и кэши — по ней)."""
    parsed = parse_scope(scope)
    if parsed is None:
        return "library"
    shoots, groups = parsed
    return ",".join([*(f"shoot:{s}" for s in shoots), *(f"group:{g}" for g in groups)])


def scope_shoots(catalog: Catalog, scope: str) -> list[Any]:
    """Съёмки области: названные и — если в области группы — все (кадры альбома и коллекции
    бывают в любой съёмке; лишние отсекает build по составу групп)."""
    parsed = parse_scope(scope)
    if parsed is None:
        return list(catalog.shoots())
    shoot_ids, group_ids = parsed
    out = []
    for sid in shoot_ids:
        s = catalog.shoot_by_id(ShootId(sid))
        if s is None:
            raise KeyError(tr("нет съёмки {id}", id=f"shoot:{sid}"))
        out.append(s)
    if group_ids:
        known = {
            r["id"]
            for r in catalog.fetch(
                "SELECT id FROM groups WHERE deleted_at IS NULL AND id IN "
                f"({','.join('?' * len(group_ids))})",
                group_ids,
            )
        }
        missing = [g for g in group_ids if g not in known]
        if missing:
            raise KeyError(tr("нет группы {id}", id=f"group:{missing[0]}"))
        named = {s.id for s in out}
        out += [s for s in catalog.shoots() if s.id not in named]
    return out


def revision_key(catalog: Catalog, scope: str) -> str:
    """Ревизии съёмок области — меняется при любом изменении её кадров и групп."""
    import hashlib

    parts = [f"{s.id}:{s.revision}" for s in scope_shoots(catalog, scope)]
    return hashlib.sha256("|".join(sorted(parts)).encode()).hexdigest()[:16]


@dataclass(slots=True)
class Atlas:
    """Кадры области в порядке Атласа (по времени, затем по id) и её группы."""

    ids: list[str]
    shoot: list[int]
    shoots: list[dict[str, str]]
    cols: dict[str, list[Any]]
    groups: list[dict[str, Any]]
    photo_groups: list[list[int]]
    revision: str
    scope: str = "library"  # нормализованная область (normalize_scope)


def build(catalog: Catalog, display: Pipeline, scope: str, cache_dir: Path | None = None) -> Atlas:
    shoots = scope_shoots(catalog, scope)
    parsed = parse_scope(scope)
    # группы области: кадр в области, если он в названной съёмке или в одной из этих групп
    named = set(parsed[0]) if parsed else set()
    wanted = set(parsed[1]) if parsed else set()
    rows: dict[str, tuple[int, int, Columns]] = {}  # кадр → (номер съёмки, строка, столбцы)
    group_info: dict[str, dict[str, Any]] = {}
    for si, s in enumerate(shoots):
        c = shoot_columns(catalog, s, display, cache_dir)
        whole = parsed is None or s.id in named
        for i, pid in enumerate(c.ids):
            if not whole and not wanted.intersection(c.groups[i]):
                continue
            rows.setdefault(pid, (si, i, c))  # кадр в двух съёмках — по первой
        for gid, info in c.group_info.items():
            group_info.setdefault(gid, info)

    def key(pid: str) -> tuple[float, str]:
        _, i, c = rows[pid]
        t = c.t[i]
        return (t if t is not None else math.inf, pid)

    if wanted:
        # съёмки области с группами — названные и те, где лежат её кадры (а не все)
        used = {si for si, _, _ in rows.values()} | {
            si for si, s in enumerate(shoots) if s.id in named
        }
        remap = {si: k for k, si in enumerate(sorted(used))}
        shoots = [s for si, s in enumerate(shoots) if si in remap]
        rows = {pid: (remap[si], i, c) for pid, (si, i, c) in rows.items()}
    order = sorted(rows, key=key)
    names = (
        "t",
        "decision",
        "rating",
        "pick",
        "people",
        "score",
        "sharpness",
        "blur",
        "exposure",
        "w",
        "h",
        "gps",
        "findings",
    )
    cols: dict[str, list[Any]] = {n: [] for n in names}
    member_lists: list[list[str]] = []
    shoot_of: list[int] = []
    for pid in order:
        si, i, c = rows[pid]
        shoot_of.append(si)
        for n in names:
            cols[n].append(getattr(c, n)[i])
        member_lists.append(c.groups[i])
    # группы: только с кадрами области; размер — в области
    counts: dict[str, int] = {}
    for gs in member_lists:
        for g in gs:
            counts[g] = counts.get(g, 0) + 1
    gids = sorted(
        (g for g in counts if g in group_info),
        key=lambda g: (KINDS.index(group_info[g]["kind"]), -counts[g], g),
    )
    index = {g: i for i, g in enumerate(gids)}
    groups = [{**group_info[g], "size": counts[g]} for g in gids]
    for info in groups:
        info["parent"] = index.get(info["parent"]) if info.get("parent") else None
    photo_groups = [[index[g] for g in gs if g in index] for gs in member_lists]
    return Atlas(
        ids=order,
        shoot=shoot_of,
        shoots=[{"id": s.id, "name": s.name} for s in shoots],
        cols=cols,
        groups=groups,
        photo_groups=photo_groups,
        revision=revision_key(catalog, scope),
        scope=normalize_scope(scope),
    )


def to_json(a: Atlas, layouts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Столбцами: на 20 000 кадров — около мегабайта до сжатия."""

    def rounded(xs: list[float | None], nd: int = 4) -> list[float | None]:
        return [None if x is None else round(x, nd) for x in xs]

    return {
        "revision": a.revision,
        "shoots": a.shoots,
        "decisions": list(DECISIONS),
        "photos": {
            "id": a.ids,
            "shoot": a.shoot,
            "t": [None if t is None else int(t) for t in a.cols["t"]],
            "decision": a.cols["decision"],
            "rating": a.cols["rating"],
            "pick": a.cols["pick"],
            "people": a.cols["people"],
            "score": rounded(a.cols["score"]),
            "sharpness": rounded(a.cols["sharpness"]),
            "exposure": rounded(a.cols["exposure"]),
            "w": a.cols["w"],
            "h": a.cols["h"],
            "gps": [None if g is None else [round(g[0], 5), round(g[1], 5)] for g in a.cols["gps"]],
            "groups": a.photo_groups,
            "findings": a.cols["findings"],
        },
        "groups": a.groups,
        "layouts": list(layouts),
    }
