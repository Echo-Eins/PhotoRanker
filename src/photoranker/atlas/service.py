"""Служба Атласа на сервере (docs/ATLAS.md): данные области, раскладки, страницы миниатюр;
задание `atlas` считает дорогое (UMAP, миниатюры), остальное — по запросу с кэшем.

Раскладки и страницы — одни на библиотеку: в области съёмки — те же координаты и клетки
её кадров. Пространство запоминается: съёмка в Атласе стоит там же, где в библиотеке.
"""

import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from photoranker.atlas import data as atlas_data
from photoranker.atlas import layouts as L
from photoranker.atlas import textures as T
from photoranker.domain.photo import PhotoId
from photoranker.domain.series import Embedding
from photoranker.pipeline.pipeline import Pipeline
from photoranker.storage.catalog import Catalog
from photoranker.storage.codec import decode

# SigLIP — если посчитан почти у всех кадров; иначе DINOv2 (раскладка не должна
# перескакивать, пока смысл досчитывается у последних кадров)
SEMANTIC_SHARE = 0.9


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
        for role in ("semantic", "embedding"):
            if not display.has(role):
                continue
            fp = display.fingerprint(role)
            created: dict[str, str] = {}
            for sid in shoots:
                arts = catalog.shoot_artifacts(sid, role, fp, payload=False)  # type: ignore[arg-type]
                for photo, art in arts.items():
                    if art.status == "ok":
                        created[str(photo)] = art.created_at or ""
            meta[role] = (fp, created)
        role = "embedding"
        if "semantic" in meta and len(meta["semantic"][1]) >= SEMANTIC_SHARE * len(a.ids):
            role = "semantic"
        fp, created = meta.get(role, ("", {}))
        stamp = L.fingerprint(
            role, fp, *(f"{pid}@{created[pid]}" for pid in a.ids if pid in created)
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
        # кадр без вектора и не должен быть в раскладке — он не «недостающий»
        exact = all(a.ids[i] not in st.have for i in missing) and stored.fingerprint == st.stamp
        return pos, exact

    def update_similarity(self, vec: Vectors, say: Callable[[str], None]) -> bool:
        """Задание: досчитать «Сходство» (transform новых или полный пересчёт)."""
        stored = self.stored_positions()
        if stored is not None and stored.fingerprint == vec.stamp.stamp:
            return False
        model = L.load_similarity(self.similarity_path)  # с моделью UMAP — для transform
        ok = vec.mask
        ids = [pid for pid, m in zip(vec.ids, ok, strict=True) if m]
        result = L.similarity(ids, vec.matrix[ok], vec.stamp.stamp, model, say=say)
        L.save_similarity(self.similarity_path, result)
        L.save_positions(self.positions_path, result)
        return True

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
        self.cells.assign(a.ids)
        items = []
        for i, pid in enumerate(a.ids):
            if T.thumb_path(self.textures, pid).is_file():
                continue
            src = sources(pid)
            if src is not None:
                items.append((pid, str(src[0]), src[1], a.cols["w"][i], a.cols["h"][i]))
        if items:
            say(f"миниатюры Атласа: {len(items)}")
            T.ensure_thumbs(
                self.textures, items, workers=workers, progress=progress, cancelled=cancelled
            )
        built = 0
        index = T.read_index(self.textures)
        for p in range(self.cells.pages()):
            members = self.cells.page_members(p)
            if not T.page_path(self.textures, p, T.page_version(self.textures, members)).is_file():
                say(f"страница миниатюр {p + 1}")
                built += 1
            _, index[p] = T.build_page(self.textures, p, members)
        for stale in [k for k in index if k >= self.cells.pages()]:
            del index[stale]
        T.write_index(self.textures, index)
        return built

    def page_file(self, page: int, version: str) -> Path | None:
        p = T.page_path(self.textures, page, version)
        return p if p.is_file() else None


def photo_source(library: Any) -> Callable[[str], tuple[Path, int] | None]:
    """Исходный файл и ориентация кадра (для миниатюр)."""

    def get(pid: str) -> tuple[Path, int] | None:
        try:
            record, source = library.source(PhotoId(pid))
        except Exception:
            return None
        return Path(source), int(record.orientation)

    return get
