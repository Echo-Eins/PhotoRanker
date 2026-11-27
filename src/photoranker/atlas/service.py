"""Служба Атласа на сервере (docs/ATLAS.md): данные области, раскладки, страницы миниатюр.

Запросы отдают готовый снимок (`snapshots.py`), а фон службы собирает новый, когда ревизии
изменились, — не чаще, чем позволяет цена сборки, — и обслуживает пространство порциями:
клетки, миниатюры и страницы новых кадров, `transform` новых векторов в «Сходство». Поэтому
Атлас пополняется, пока идёт долгий анализ (поток заданий один, и задание Атласа ждало бы
его конца). Полный пересчёт UMAP — по-прежнему задание `atlas`.

Раскладки и страницы — одни на библиотеку: в области съёмки — те же координаты и клетки
её кадров. Пространство запоминается: съёмка в Атласе стоит там же, где в библиотеке.
"""

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from photoranker.atlas import data as atlas_data
from photoranker.atlas import layouts as L
from photoranker.atlas import snapshots as S
from photoranker.atlas import textures as T
from photoranker.domain.photo import PhotoId, ShootId
from photoranker.domain.series import Embedding
from photoranker.i18n import lang, stored, tr
from photoranker.pipeline.pipeline import Pipeline
from photoranker.server import albums
from photoranker.storage.catalog import Catalog
from photoranker.storage.codec import decode

log = logging.getLogger(__name__)
# SigLIP — если посчитан почти у всех кадров; иначе DINOv2 (раскладка не должна
# перескакивать, пока смысл досчитывается у последних кадров)
SEMANTIC_SHARE = 0.9
# фон: пауза между сборками — не меньше MIN_INTERVAL_S и не меньше LOAD_FACTOR цен сборки
# (сборка держит GIL: остальным запросам сервера — большая часть времени)
MIN_INTERVAL_S = 3.0
LOAD_FACTOR = 3.0
IDLE_S = 30.0  # без событий — проверка раз в столько (миниатюры, страницы)
WATCHED_S = 600.0  # область обслуживается фоном, пока её открывали за это время
THUMB_BUDGET = 400  # миниатюр за цикл фона: страница пополняется порциями, сервер не встаёт
BULK_THUMBS = 3000  # недостающих больше — заданием (пул процессов), а не фоном
HISTORY = 16  # снимков на область помнится для разниц


@dataclass
class Stamp:
    """Какие векторы раскладка берёт и отпечаток её входа — без тел результатов (быстро)."""

    role: str
    fingerprint: str
    have: frozenset[str]  # кадры с вектором
    stamp: str  # роль, отпечаток стадии, кадры и время их векторов


@dataclass
class Vectors:
    stamp: Stamp
    ids: list[str]  # порядок Атласа; у кого вектора нет — нулевой вектор и mask False
    matrix: L.F32
    mask: np.ndarray


@dataclass
class Positions:
    """Сохранённые позиции «Сходства» (npz; модель UMAP — отдельно, только для задания)."""

    ids: list[str]
    positions: L.F32
    fingerprint: str
    mtime: float
    space: str = ""  # пространство векторов («роль:отпечаток»); пусто — сохранено до его учёта


class _LRU:
    def __init__(self, size: int) -> None:
        self.items: OrderedDict[tuple[object, ...], Any] = OrderedDict()
        self.size = size
        self.lock = threading.Lock()

    def get(self, key: tuple[object, ...]) -> Any:
        with self.lock:
            v = self.items.get(key)
            if v is not None:
                self.items.move_to_end(key)
            return v

    def put(self, key: tuple[object, ...], value: Any) -> None:
        with self.lock:
            self.items[key] = value
            while len(self.items) > self.size:
                self.items.popitem(last=False)


def _shown(body: dict[str, Any]) -> dict[str, Any]:
    """Тело ответа на языке запроса: снимок общий для всех языков и хранит автоматические
    имена групп («Тема 3», «14:03 · 6 кадров») и пояснения раскладок по-русски."""
    if lang() == "ru":
        return body
    groups = [
        {**g, "name": stored(g["name"])} if g.get("name_source") == "auto" else g
        for g in body["groups"]
    ]
    layouts = [
        {**x, "why": stored(x["why"])} if isinstance(x.get("why"), str) else x
        for x in body.get("layouts", [])
    ]
    return {**body, "groups": groups, "layouts": layouts}


class AtlasService:
    def __init__(self, root: Path) -> None:
        self.root = root  # <каталог данных>/atlas
        self.textures = root  # thumbs/ и pages/ — здесь же
        self.columns = root / "columns"  # столбцы съёмок по ревизиям (data.shoot_columns)
        self.cells = T.Cells(root / "cells.json")
        self._layouts = _LRU(32)
        self._stamps = _LRU(8)
        self._fallback = _LRU(2)
        self._positions: Positions | None = None
        self._lock = threading.Lock()
        # снимки областей, история отпечатков строк для разниц, последнее открытие области
        self._snaps: dict[str, S.Snapshot] = {}
        self._history: dict[str, OrderedDict[int, np.ndarray]] = {}
        self._used: dict[str, float] = {}
        self._scope_locks: dict[str, threading.Lock] = {}
        self._seq = 0
        self._meta = threading.Lock()
        # обслуживание (клетки, миниатюры, страницы, «Сходство») — фон и задание по очереди
        self._maint = threading.RLock()
        self._model: tuple[float, Any, list[str], str] | None = (
            None  # mtime, UMAP, обучение, пространство
        )
        self._dirty = threading.Event()
        self._urgent = False  # следующий проход фона — без паузы
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- векторы ---------------------------------------------------------------------

    def stamp(self, catalog: Catalog, display: Pipeline, a: atlas_data.Atlas) -> Stamp:
        """SigLIP — если посчитан почти у всех кадров, иначе DINOv2; по метаданным
        результатов, без их тел: запрос Атласа не раскодирует 20 000 векторов."""
        key = (str(catalog.path), a.revision, atlas_data.display_key(display))
        found: Stamp | None = self._stamps.get(key)
        if found is not None:
            return found
        shoots = {s["id"] for s in a.shoots}
        meta: dict[str, tuple[str, dict[str, str]]] = {}
        roles = [(r, display.fingerprint(r)) for r in ("semantic", "embedding") if display.has(r)]
        for role, fp in roles:
            meta[role] = (fp, {})
        for sid in shoots:
            statuses = catalog.shoot_statuses(ShootId(sid), roles)
            for role, _ in roles:
                created = meta[role][1]
                for photo, st in statuses[role].items():
                    if st.status == "ok":
                        created[str(photo)] = st.created_at
        role = "embedding"
        if "semantic" in meta and len(meta["semantic"][1]) >= SEMANTIC_SHARE * len(a.ids):
            role = "semantic"
        fp, created = meta.get(role, ("", {}))
        # от порядка кадров не зависит: задание строит область по времени, а снимок держит
        # устойчивый порядок (новые — в конец)
        stamp = L.fingerprint(
            role, fp, *sorted(f"{pid}@{created[pid]}" for pid in a.ids if pid in created)
        )
        out = Stamp(role, fp, frozenset(pid for pid in a.ids if pid in created), stamp)
        self._stamps.put(key, out)
        return out

    def vectors(self, catalog: Catalog, display: Pipeline, a: atlas_data.Atlas) -> Vectors:
        """Сами векторы (дорого: тела результатов) — заданию и временной раскладке PCA."""
        st = self.stamp(catalog, display, a)
        arts: dict[str, Any] = {}  # кадр → результат с телом
        for sid in {s["id"] for s in a.shoots}:
            for photo, art in catalog.shoot_artifacts(sid, st.role, st.fingerprint).items():  # type: ignore[arg-type]
                if art.status == "ok" and art.payload is not None:
                    arts[str(photo)] = art
        rows: list[L.F32 | None] = []
        dim = 0
        for pid in a.ids:
            found = arts.get(pid)
            v = L.semantic_vector(decode(Embedding, found.payload).vector) if found else None
            rows.append(v)
            if v is not None:
                dim = len(v)
        matrix = np.zeros((len(a.ids), max(dim, 1)), np.float32)
        mask = np.zeros(len(a.ids), bool)
        for i, v in enumerate(rows):
            if v is not None:
                matrix[i] = v
                mask[i] = True
        return Vectors(st, list(a.ids), matrix, mask)

    # --- «Сходство» ------------------------------------------------------------------

    @property
    def similarity_path(self) -> Path:
        return self.root / "layouts" / "library-similarity.pkl"

    @property
    def positions_path(self) -> Path:
        return self.root / "layouts" / "library-similarity.npz"

    def stored_positions(self) -> Positions | None:
        path = self.positions_path
        if not path.is_file():
            return None
        mtime = path.stat().st_mtime
        with self._lock:
            if self._positions is None or self._positions.mtime != mtime:
                with np.load(path, allow_pickle=False) as z:
                    self._positions = Positions(
                        [str(x) for x in z["ids"]],
                        z["positions"].astype(np.float32),
                        str(z["fingerprint"]),
                        mtime,
                        str(z["space"]) if "space" in z.files else "",
                    )
            return self._positions

    def similarity_positions(
        self, catalog: Catalog, display: Pipeline, a: atlas_data.Atlas
    ) -> tuple[L.F32, bool]:
        """Позиции «Сходства» для кадров области; False — раскладка неточная (UMAP ещё
        считается): кадры без сохранённых позиций — у соседей по времени; раскладки ещё нет
        вовсе — PCA векторов."""
        st = self.stamp(catalog, display, a)
        stored = self.stored_positions()
        n = len(a.ids)
        if stored is None:
            key = (str(catalog.path), a.revision, st.stamp)
            found: L.F32 | None = self._fallback.get(key)
            if found is None:
                found = L.pca3(self.vectors(catalog, display, a).matrix)
                self._fallback.put(key, found)
            return found, False
        index = {pid: i for i, pid in enumerate(stored.ids)}
        pos = np.zeros((n, 3), np.float32)
        missing = []
        for i, pid in enumerate(a.ids):
            j = index.get(pid)
            if j is None:
                missing.append(i)
            else:
                pos[i] = stored.positions[j]
        # недостающие — рядом с ближайшим по порядку (времени) известным кадром
        absent = set(missing)
        known = [i for i in range(n) if i not in absent]
        if missing and known:
            known_arr = np.asarray(known)
            for i in missing:
                k = known_arr[np.argmin(np.abs(known_arr - i))]
                jitter = np.random.default_rng(i).standard_normal(3).astype(np.float32)
                pos[i] = pos[k] + np.float32(0.5) * jitter
        # раскладка считается по всей библиотеке: у части библиотеки (съёмки, альбома)
        # отпечаток сверяется с библиотечным, а не со своим (тот другой всегда)
        target = st.stamp if a.scope == "library" else self._library_stamp(catalog, display)
        # кадр без вектора и не должен быть в раскладке — он не «недостающий»
        exact = (
            all(a.ids[i] not in st.have for i in missing)
            and stored.fingerprint == target
            and stored.space == space_of(st)
        )
        return pos, exact

    def _library_stamp(self, catalog: Catalog, display: Pipeline) -> str | None:
        """Отпечаток векторов всей библиотеки по её свежему снимку; снимок устарел — None
        (фон соберёт его первым и пересоберёт части библиотеки)."""
        lib = self._snaps.get("library")
        if lib is None or lib.revision != atlas_data.revision_key(catalog, "library"):
            return None
        return self.stamp(catalog, display, lib.atlas).stamp

    def update_similarity(self, vec: Vectors, say: Callable[[str], None]) -> bool:
        """Задание: досчитать «Сходство» (transform новых или полный пересчёт)."""
        with self._maint:
            stored = self.stored_positions()
            current = stored is not None and stored.space == space_of(vec.stamp)
            if current and stored is not None and stored.fingerprint == vec.stamp.stamp:
                return False
            previous = self._current_similarity()
            ok = vec.mask
            ids = [pid for pid, m in zip(vec.ids, ok, strict=True) if m]
            result = L.similarity(
                ids, vec.matrix[ok], vec.stamp.stamp, previous, space=space_of(vec.stamp), say=say
            )
            L.save_similarity(self.similarity_path, result)
            L.save_positions(self.positions_path, result)
            self._model = None
            self.mark_dirty()
            return True

    def _current_similarity(self) -> L.Similarity | None:
        """Сохранённые позиции (npz — с кадрами, добавленными фоном) с моделью UMAP из pickle:
        transform идёт от того, что видят клиенты."""
        path = self.similarity_path
        if not path.is_file():
            return None
        mtime = path.stat().st_mtime
        if self._model is None or self._model[0] != mtime:
            loaded = L.load_similarity(path)
            if loaded is None:
                return None
            self._model = (mtime, loaded.model, loaded.train_ids, loaded.space)
        stored = self.stored_positions()
        if stored is None:
            return None
        _, model, train_ids, space = self._model
        return L.Similarity(
            list(stored.ids), stored.positions, model, stored.fingerprint, train_ids, space
        )

    def vectors_for(self, catalog: Catalog, st: Stamp, ids: Sequence[str]) -> dict[str, L.F32]:
        """Векторы только этих кадров (новых для transform) — без тел остальных."""
        out: dict[str, L.F32] = {}
        for pid in ids:
            art = catalog.artifact(f"photo:{pid}", st.role, st.fingerprint)
            if art is not None and art.status == "ok" and art.payload is not None:
                out[pid] = L.semantic_vector(decode(Embedding, art.payload).vector)
        return out

    # --- все раскладки ---------------------------------------------------------------

    def layout(
        self, catalog: Catalog, display: Pipeline, a: atlas_data.Atlas, name: str
    ) -> tuple[L.F32 | None, bool]:
        if name not in L.NAMES:
            raise KeyError(name)
        st = self.stamp(catalog, display, a)
        sim, exact = self.similarity_positions(catalog, display, a)
        key = (str(catalog.path), a.revision, name, st.stamp, exact)
        cached: tuple[L.F32 | None, bool] | None = self._layouts.get(key)
        if cached is not None:
            return cached
        if name == "similarity":
            pos: L.F32 | None = sim
        elif name == "time":
            events = [self._first_of_kind(a, gs, "event") for gs in a.photo_groups]
            pos = L.time_layout(a.cols["t"], events, sim)
        elif name == "people":
            persons = [g for g in range(len(a.groups)) if a.groups[g]["kind"] == "person"]
            remap = {g: i for i, g in enumerate(persons)}
            people = [[remap[g] for g in gs if g in remap] for gs in a.photo_groups]
            pos = L.people_layout(people, len(persons), sim)
        elif name == "places":
            pos = L.places_layout(a.cols["gps"], a.cols["t"], sim)
        else:
            pos = L.quality_layout(a.cols["sharpness"], a.cols["exposure"], self._scores(a))
        self._layouts.put(key, (pos, exact))
        return pos, exact

    @staticmethod
    def _first_of_kind(a: atlas_data.Atlas, gs: list[int], kind: str) -> int:
        return next((g for g in gs if a.groups[g]["kind"] == kind), -1)

    @staticmethod
    def _scores(a: atlas_data.Atlas) -> list[float | None]:
        return list(a.cols["score"])

    def available(self, a: atlas_data.Atlas) -> list[dict[str, Any]]:
        """Раскладки области; почему нет — по-русски (снимок общий): переводит response."""
        has_people = any(g["kind"] == "person" for g in a.groups)
        has_gps = any(g is not None for g in a.cols["gps"])
        out = []
        for name in L.NAMES:
            ok = {"people": has_people, "places": has_gps}.get(name, True)
            why = {
                "people": "узнавание людей выключено или людей нет",
                "places": "у кадров нет GPS",
            }.get(name)
            out.append({"name": name, "available": ok, **({} if ok else {"why": why})})
        return out

    # --- страницы миниатюр -----------------------------------------------------------

    def page_info(self, a: atlas_data.Atlas) -> tuple[list[int], list[dict[str, Any]]]:
        """Клетки кадров области (−1 — ещё нет) и страницы с версиями."""
        cells = [self.cells.index.get(pid, -1) for pid in a.ids]
        built = T.read_index(self.textures)
        pages = []
        for p in range(self.cells.pages()):
            version = built.get(p, "")
            ready = bool(version) and T.page_path(self.textures, p, version).is_file()
            pages.append({"page": p, "version": version, "ready": ready})
        return cells, pages

    def page_file(self, page: int, version: str, small: bool = False) -> Path | None:
        p = T.page_path(self.textures, page, version, small=small)
        return p if p.is_file() else None

    # --- снимки и фон ----------------------------------------------------------------

    def mark_dirty(self) -> None:
        """Ревизия съёмки изменилась, страницы пересобраны — снимок пора обновить."""
        self._dirty.set()

    def _scope_lock(self, scope: str) -> threading.Lock:
        with self._meta:
            return self._scope_locks.setdefault(scope, threading.Lock())

    def snapshot(self, catalog: Catalog, display: Pipeline, scope: str) -> S.Snapshot:
        """Готовый снимок области — сразу; первый раз — собирается (дальше обновляет фон)."""
        atlas_data.scope_shoots(catalog, scope)  # нет такой области — KeyError/ValueError сразу
        now = time.monotonic()
        watched = now - self._used.get(scope, -WATCHED_S) < WATCHED_S
        self._used[scope] = now
        snap = self._snaps.get(scope)
        if snap is None:
            snap = self.rebuild(catalog, display, scope)
            watched = False  # фон: проверить миниатюры и «Сходство» новой области
        if not watched:
            # область не обслуживалась (её не открывали): снимок мог устареть — отдаём его
            # сразу, а фон собирает свежий без паузы; клиент получит его событием atlas
            self._urgent = True
            self._dirty.set()
        return snap

    def rebuild(self, catalog: Catalog, display: Pipeline, scope: str) -> S.Snapshot:
        """Собрать снимок; ничего не изменилось — остаётся прежний (тот же seq)."""
        with self._scope_lock(scope):
            prev = self._snaps.get(scope)
            started = time.perf_counter()
            fresh = atlas_data.build(catalog, display, scope, self.columns)
            a, base, gids = S.stabilize(fresh, prev)
            # раскладки кэшируются по этой строке: порядок в базе определён числом кадров
            a.revision = f"{base}:{len(a.ids)}:{fresh.revision}"
            st = self.stamp(catalog, display, a)
            _, exact = self.similarity_positions(catalog, display, a)
            cells, pages = self.page_info(a)
            rows = S.row_hashes(a, cells)
            extra = {
                "hub_edges": self.hub_edges(catalog, gids),
                "texture": {"cell": T.CELL, "per_row": T.PER_ROW, "page": T.PAGE, "small": T.SMALL},
                "vectors": st.role,
                "exact": exact,
                "layouts": self.available(a),
            }
            if (
                prev is not None
                and prev.base == base
                and len(prev.rows) == len(rows)
                and bool(np.array_equal(prev.rows, rows))
                and prev.pages == pages
                and prev.extra == extra
                and prev.atlas.groups == a.groups
                and prev.atlas.shoots == a.shoots
            ):
                return prev
            with self._meta:
                self._seq += 1
                seq = self._seq
            cost = time.perf_counter() - started
            snap = S.Snapshot(
                scope, base, seq, fresh.revision, a, gids, rows, cells, pages, extra, cost
            )
            history = self._history.setdefault(scope, OrderedDict())
            if prev is None or prev.base != base:
                history.clear()
            history[seq] = rows
            while len(history) > HISTORY:
                history.popitem(last=False)
            self._snaps[scope] = snap
            log.debug("снимок Атласа %s #%d: %d кадров за %.2f с", scope, seq, len(a.ids), cost)
            return snap

    @staticmethod
    def hub_edges(catalog: Catalog, gids: Sequence[str]) -> list[list[Any]]:
        """Связи групп снимка (сходство сгустков, люди вместе) — номерами групп снимка: узлам
        графа Атласа не нужен отдельный запрос (общий граф во время задания — секунды)."""
        index = {g: k for k, g in enumerate(gids)}
        out: list[list[Any]] = []
        for r in catalog.fetch(
            "SELECT kind, a, b, weight FROM edges WHERE scope = 'library'"
            " AND kind IN ('group_similar', 'cooccur')"
        ):
            a = index.get(r["a"])
            b = index.get(r["b"])
            if a is not None and b is not None and a != b:
                out.append([a, b, round(float(r["weight"]), 4), r["kind"]])
        out.sort()
        return out

    def response(
        self, snap: S.Snapshot, since: int | None, base: str | None, zipped: bool
    ) -> bytes:
        """Тело ответа: разница с `since` (тот же base, снимок помнится) или снимок целиком."""
        import gzip
        import json

        rows: list[int] | None = None
        if since is not None and base == snap.base and since != snap.seq:
            history = self._history.get(snap.scope)
            old = history.get(since) if history is not None else None
            if old is not None:
                rows = S.changed_rows(old, snap.rows)
        key = (since if rows is not None else None, zipped, lang())
        found = snap.bodies.get(key)
        if found is None:
            data = _shown(S.body(snap, rows, since if rows is not None else None))
            found = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
            if zipped:
                found = gzip.compress(found, compresslevel=6)
            snap.bodies[key] = found
            while len(snap.bodies) > 8:
                snap.bodies.pop(next(iter(snap.bodies)))
        return found

    def start(
        self,
        catalog: Callable[[], Catalog],
        display: Pipeline,
        sources: Callable[[str], tuple[Path, int] | None],
        publish: Callable[[str, dict[str, Any]], Any],
        refit: Callable[[], None],
    ) -> None:
        """Фон службы: снимки открытых областей и обслуживание пространства."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop,
            args=(catalog, display, sources, publish, refit),
            name="atlas",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._dirty.set()
        if self._thread is not None:
            self._thread.join()

    def _loop(
        self,
        catalog: Callable[[], Catalog],
        display: Pipeline,
        sources: Callable[[str], tuple[Path, int] | None],
        publish: Callable[[str, dict[str, Any]], Any],
        refit: Callable[[], None],
    ) -> None:
        next_at = 0.0
        # прогрев: снимок библиотеки — сразу после запуска (первое открытие Атласа не ждёт
        # сборки 20 000 кадров; заодно прогреваются кэши манифестов для сетки)
        try:
            first = catalog()
            if first.shoots() and "library" not in self._snaps:
                self.rebuild(first, display, "library")
            # и факты поиска по библиотеке (язык запросов): обычно — с диска за доли секунды;
            # столбцы Атласа на диске есть, а фактов нет (их ещё не писали) — сборка один раз
            if first.shoots():
                albums.library_facts(first, display)
        except Exception:
            log.exception("прогрев Атласа")
        while not self._stop.is_set():
            self._dirty.wait(IDLE_S)
            if self._stop.is_set():
                break
            delay = next_at - time.monotonic()
            if delay > 0 and not self._urgent and self._stop.wait(delay):
                break
            self._urgent = False
            self._dirty.clear()
            started = time.perf_counter()
            try:
                self.cycle(catalog(), display, sources, publish, refit)
            except Exception:
                log.exception("фон Атласа")
            cost = time.perf_counter() - started
            next_at = time.monotonic() + max(MIN_INTERVAL_S, LOAD_FACTOR * cost)

    def cycle(
        self,
        catalog: Catalog,
        display: Pipeline,
        sources: Callable[[str], tuple[Path, int] | None],
        publish: Callable[[str, dict[str, Any]], Any],
        refit: Callable[[], None],
    ) -> None:
        """Один проход фона (и проверок): обслуживание, затем снимки открытых областей."""
        now = time.monotonic()
        watched = [scope for scope, t in list(self._used.items()) if now - t < WATCHED_S]
        if not watched:
            return
        # прежние снимки — до любой сборки: событие atlas — о том, что изменилось за проход
        before = {scope: self._snaps.get(scope) for scope in watched}
        # обслуживание — по всей библиотеке, даже когда открыта только её часть: свежий снимок
        library = self._snaps.get("library")
        if library is None or library.revision != atlas_data.revision_key(catalog, "library"):
            library = self.rebuild(catalog, display, "library")
        if self.maintain(catalog, display, library, sources, refit):
            self._dirty.set()  # пополнилось — следующий проход соберёт снова (после паузы)
        for scope in watched:
            try:
                snap = self.rebuild(catalog, display, scope)
            except KeyError, ValueError:  # область удалили
                self._used.pop(scope, None)
                self._snaps.pop(scope, None)
                continue
            if snap is not before[scope]:
                publish("atlas", {"scope": scope, "seq": snap.seq, "base": snap.base})

    def maintain(
        self,
        catalog: Catalog,
        display: Pipeline,
        snap: S.Snapshot,
        sources: Callable[[str], tuple[Path, int] | None],
        refit: Callable[[], None],
    ) -> bool:
        """Порция обслуживания пространства библиотеки; True — что-то изменилось."""
        a = snap.atlas
        changed = False
        with self._maint:
            if self.cells.assign(a.ids):
                changed = True
            missing = [
                i for i, pid in enumerate(a.ids) if not T.thumb_path(self.textures, pid).is_file()
            ]
            if len(missing) > BULK_THUMBS:
                refit()  # тысячи миниатюр — заданием, пулом процессов и с ходом в шапке
                missing = []
            todo = []
            for i in missing:
                src = sources(a.ids[i])
                if src is not None:
                    todo.append((a.ids[i], str(src[0]), src[1], a.cols["w"][i], a.cols["h"][i]))
                if len(todo) >= THUMB_BUDGET:
                    break
            if todo and T.ensure_thumbs(self.textures, todo, workers=1):
                changed = True
            changed = self._pages(only_changed=True) or changed
            moved = self._extend_similarity(catalog, display, a)
            if moved is None:
                refit()
            changed = changed or bool(moved)
        return changed

    def _pages(self, *, only_changed: bool) -> bool:
        """Страницы с изменившимся составом или миниатюрами (и уменьшенные копии)."""
        index = T.read_index(self.textures)
        built = False
        for p in range(self.cells.pages()):
            members = self.cells.page_members(p)
            version = T.page_version(self.textures, members)
            if (
                only_changed
                and index.get(p) == version
                and T.page_path(self.textures, p, version, small=True).is_file()
            ):
                continue
            _, index[p] = T.build_page(self.textures, p, members)
            built = True
        for stale in [k for k in index if k >= self.cells.pages()]:
            del index[stale]
            built = True
        if built:
            T.write_index(self.textures, index)
        return built

    def _extend_similarity(
        self, catalog: Catalog, display: Pipeline, a: atlas_data.Atlas
    ) -> bool | None:
        """Новые векторы — transform в сохранённое «Сходство»: True — позиции дополнены,
        False — нечего, None — нужен полный пересчёт (задание)."""
        st = self.stamp(catalog, display, a)
        if not st.have:
            return False
        stored = self.stored_positions()
        if stored is not None and stored.fingerprint == st.stamp and stored.space == space_of(st):
            return False
        previous = self._current_similarity()
        if previous is None:
            return None
        ids = [pid for pid in a.ids if pid in st.have]
        known = set(previous.ids)
        new = self.vectors_for(catalog, st, [pid for pid in ids if pid not in known])
        result = L.extend(previous, ids, new, st.stamp, space_of(st))
        if result is None:
            return None
        L.save_positions(self.positions_path, result)
        return True

    def update_pages(
        self,
        catalog: Catalog,
        a: atlas_data.Atlas,
        sources: Callable[[str], tuple[Path, int] | None],
        *,
        workers: int,
        say: Callable[[str], None],
        progress: Callable[[int, int], None],
        cancelled: Callable[[], bool],
    ) -> int:
        """Задание: клетки новым кадрам, миниатюры, страницы с изменившимся составом."""
        with self._maint:
            built = self._update_pages(
                a, sources, workers=workers, say=say, progress=progress, cancelled=cancelled
            )
        self.mark_dirty()
        return built

    def _update_pages(
        self,
        a: atlas_data.Atlas,
        sources: Callable[[str], tuple[Path, int] | None],
        *,
        workers: int,
        say: Callable[[str], None],
        progress: Callable[[int, int], None],
        cancelled: Callable[[], bool],
    ) -> int:
        self.cells.assign(a.ids)
        items = []
        for i, pid in enumerate(a.ids):
            if T.thumb_path(self.textures, pid).is_file():
                continue
            src = sources(pid)
            if src is not None:
                items.append((pid, str(src[0]), src[1], a.cols["w"][i], a.cols["h"][i]))
        if items:
            say(tr("миниатюры Атласа: {n}", n=len(items)))
            T.ensure_thumbs(
                self.textures, items, workers=workers, progress=progress, cancelled=cancelled
            )
        built = 0
        index = T.read_index(self.textures)
        for p in range(self.cells.pages()):
            members = self.cells.page_members(p)
            version = T.page_version(self.textures, members)
            if not T.page_path(self.textures, p, version).is_file():
                say(tr("страница миниатюр {n}", n=p + 1))
                built += 1
            _, index[p] = T.build_page(self.textures, p, members)
        for stale in [k for k in index if k >= self.cells.pages()]:
            del index[stale]
        T.write_index(self.textures, index)
        return built


def space_of(st: Stamp) -> str:
    """Пространство векторов «Сходства»: роль и отпечаток её стадии."""
    return f"{st.role}:{st.fingerprint}"


def photo_source(library: Any) -> Callable[[str], tuple[Path, int] | None]:
    """Исходный файл и ориентация кадра (для миниатюр)."""

    def get(pid: str) -> tuple[Path, int] | None:
        try:
            record, source = library.source(PhotoId(pid))
        except Exception:
            return None
        return Path(source), int(record.orientation)

    return get
