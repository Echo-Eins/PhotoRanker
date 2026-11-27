"""Раскладки пространства Атласа (docs/ATLAS.md, раздел 3; F0.md, раздел б).

Все раскладки — в одном порядке кадров (порядок Атласа) и масштабе: 98-й перцентиль
расстояния от центра ≈ RADIUS единиц сцены. Две обязанности: детерминированность (тот же
вход — те же координаты: зёрна фиксированы, UMAP — в одном потоке) и устойчивость (новые
кадры встают рядом с похожими, не переставляя остальное).
"""

import hashlib
import logging
import math
import pickle
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from photoranker.i18n import tr

log = logging.getLogger(__name__)

RADIUS = 60.0
SEED = 20261011
UMAP_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
# новых кадров больше этой доли — полный пересчёт (с совмещением), а не transform
REFIT_FRACTION = 0.25
UMAP_MIN_FRAMES = 50
NAMES = ("similarity", "time", "people", "places", "quality")

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
Real = npt.NDArray[np.floating[Any]]


def semantic_vector(v: npt.NDArray[Any]) -> F32:
    """Вектор для смысла кадра: сетка DINOv2 (9 клеток × 768) — усреднённая (F0, а, вывод
    6: сетка чувствительна к компоновке), SigLIP — как есть; нормирован."""
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    if v.size > 1024 and v.size % 768 == 0:
        v = v.reshape(-1, 768).mean(axis=0)
    n = float(np.linalg.norm(v))
    out: F32 = (v / n if n > 0 else v).astype(np.float32)
    return out


def normalize(pos: npt.NDArray[Any], radius: float = RADIUS) -> F32:
    """Центр — в ноль, 98-й перцентиль радиуса — radius."""
    p = np.asarray(pos, dtype=np.float64)
    if len(p) == 0:
        return p.astype(np.float32).reshape(0, 3)
    p = p - np.median(p, axis=0)
    r = float(np.percentile(np.linalg.norm(p, axis=1), 98)) if len(p) > 1 else 1.0
    out: F32 = (p * (radius / r if r > 1e-9 else 1.0)).astype(np.float32)
    return out


def procrustes(source: Real, target: Real) -> tuple[F64, float, F64, F64]:
    """Поворот R, масштаб s и сдвиги, совмещающие source с target (одни и те же кадры):
    `(x − μs)·R·s + μt`."""
    src, dst = np.asarray(source, np.float64), np.asarray(target, np.float64)
    ms, mt = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - mt
    u, sigma, vt = np.linalg.svd(a.T @ b)
    r = u @ vt
    if np.linalg.det(r) < 0:  # без отражения: мир не должен выворачиваться
        u[:, -1] *= -1
        r = u @ vt
        sigma[-1] *= -1
    s = float(sigma.sum() / max(float((a * a).sum()), 1e-12))
    return r, s, ms, mt


def align(new: F32, old: F32, new_common: Sequence[int], old_common: Sequence[int]) -> F32:
    """Совместить новую раскладку с прежней по общим кадрам."""
    r, s, ms, mt = procrustes(new[list(new_common)], old[list(old_common)])
    out: F32 = ((new - ms) @ r * s + mt).astype(np.float32)
    return out


@dataclass
class Similarity:
    ids: list[str]
    positions: F32
    model: Any  # umap.UMAP — для transform новых кадров
    fingerprint: str
    # на каких кадрах модель обучалась (её embedding_ — в этом порядке): по ним координаты
    # модели совмещаются с сохранёнными позициями
    train_ids: list[str]
    # пространство векторов модели («роль:отпечаток», например semantic:… — SigLIP 2):
    # transform векторами другого пространства (другой размерности) невозможен — тогда пересчёт
    space: str = ""


def fit_umap(vectors: F32, init: F32 | None = None) -> tuple[F32, Any]:
    """UMAP 3D; `init` — начальные позиции (тёплый старт от прежней раскладки: сгустки
    остаются на своих местах, а не расставляются заново)."""
    import umap  # type: ignore[import-untyped]

    n = len(vectors)
    if n < UMAP_MIN_FRAMES:  # на горстке кадров UMAP бессмыслен (и ругается): главные оси
        return pca3(vectors) if n else np.zeros((0, 3), np.float32), None
    model = umap.UMAP(
        n_components=3,
        n_neighbors=min(UMAP_NEIGHBORS, n - 1),
        min_dist=UMAP_MIN_DIST,
        metric="cosine",
        random_state=SEED,  # детерминированно (и в одном потоке)
        transform_seed=SEED,
        low_memory=True,
        init=init if init is not None else "spectral",
    )
    with warnings.catch_warnings():
        # «n_jobs overridden by setting random_state»: один поток — и есть цена детерминизма
        warnings.filterwarnings("ignore", message="n_jobs value", category=UserWarning)
        pos = model.fit_transform(vectors).astype(np.float32)
    return pos, model


def warm_start(ids: Sequence[str], vectors: F32, previous: Similarity) -> F32:
    """Начальные позиции для полного пересчёта: прежние кадры — с прежних мест (в масштабе
    UMAP, ±10), новые — у ближайшего по смыслу прежнего кадра с малым смещением."""
    old_index = {pid: i for i, pid in enumerate(previous.ids)}
    known = [i for i, pid in enumerate(ids) if pid in old_index]
    init = np.zeros((len(ids), 3), np.float64)
    scale = 10.0 / RADIUS
    for i in known:
        init[i] = previous.positions[old_index[ids[i]]] * scale
    new = [i for i in range(len(ids)) if ids[i] not in old_index]
    if new and known:
        kv = vectors[known]
        rng = np.random.default_rng(SEED)
        for chunk in range(0, len(new), 2048):
            rows = new[chunk : chunk + 2048]
            nearest = np.argmax(vectors[rows] @ kv.T, axis=1)  # векторы нормированы: косинус
            init[rows] = init[[known[k] for k in nearest]] + rng.normal(0, 0.05, (len(rows), 3))
    return init.astype(np.float32)


def extend(
    previous: Similarity | None,
    ids: Sequence[str],
    new_vectors: Mapping[str, F32],
    fingerprint: str,
    space: str,
) -> Similarity | None:
    """Новые кадры — `transform` прежней модели, старые на своих местах; None — так нельзя
    (модели нет, другое пространство векторов, новых больше REFIT_FRACTION): нужен пересчёт.
    Векторы нужны только новым кадрам — фону Атласа не читать тела всех 20 000."""
    # пространство неизвестно (сохранено до его учёта) или другое — только пересчёт: у
    # DINOv2 и SigLIP 2 размерность одна (768), и transform «прошёл» бы молча и неверно
    if previous is None or previous.model is None or previous.space != space:
        return None
    old_index = {pid: i for i, pid in enumerate(previous.ids)}
    new_ids = [pid for pid in ids if pid not in old_index]
    kept = [pid for pid in ids if pid in old_index]
    if not kept or len(new_ids) > REFIT_FRACTION * len(kept):
        return None
    if any(pid not in new_vectors for pid in new_ids):
        return None
    pos = np.zeros((len(ids), 3), np.float32)
    where = {pid: i for i, pid in enumerate(ids)}
    for pid in kept:
        pos[where[pid]] = previous.positions[old_index[pid]]
    if new_ids:
        matrix = np.stack([new_vectors[pid] for pid in new_ids]).astype(np.float32)
        trained = getattr(getattr(previous.model, "_raw_data", None), "shape", None)
        if trained is None or trained[1] != matrix.shape[1]:  # другая размерность — пересчёт
            return None
        placed = previous.model.transform(matrix).astype(np.float64)
        # transform даёт координаты модели, а сохранённые позиции нормированы (и совмещены):
        # то же преобразование находится по обучающим кадрам
        train_index = {pid: i for i, pid in enumerate(previous.train_ids)}
        both = [pid for pid in previous.train_ids if pid in old_index]
        raw = np.asarray(previous.model.embedding_, np.float64)[[train_index[p] for p in both]]
        saved = previous.positions[[old_index[p] for p in both]].astype(np.float64)
        r, sc, ms, mt = procrustes(raw, saved)
        pos[[where[pid] for pid in new_ids]] = ((placed - ms) @ r * sc + mt).astype(np.float32)
    return Similarity(list(ids), pos, previous.model, fingerprint, previous.train_ids, space)


def similarity(
    ids: Sequence[str],
    vectors: F32,
    fingerprint: str,
    previous: Similarity | None,
    *,
    space: str = "",
    say: Any = None,
) -> Similarity:
    """Раскладка «Сходство». Прежняя есть, того же пространства векторов, и новых немного —
    новые кладутся `transform` прежней модели (`extend`), старые не двигаются; иначе —
    полный пересчёт, совмещённый с прежней Прокрустом (узлы перетекают на несколько
    процентов поперечника)."""
    say = say or (lambda _msg: None)
    if previous is not None:
        old = {pid for pid in previous.ids}
        new = {pid: vectors[i] for i, pid in enumerate(ids) if pid not in old}
        done = extend(previous, ids, new, fingerprint, space)
        if done is not None:
            if new:
                say(tr("новых кадров: {n} — к соседям", n=len(new)))
            return done
    say(tr("раскладка по сходству: UMAP на {n} кадрах", n=len(ids)))
    shared = previous is not None and sum(1 for pid in ids if pid in set(previous.ids)) >= 4
    init = warm_start(ids, vectors, previous) if previous is not None and shared else None
    raw, model = fit_umap(vectors, init)
    pos = normalize(raw)
    if previous is not None:
        old_index = {pid: i for i, pid in enumerate(previous.ids)}
        common = [i for i, pid in enumerate(ids) if pid in old_index]
        if len(common) >= 4:
            pos = align(pos, previous.positions, common, [old_index[ids[i]] for i in common])
    return Similarity(list(ids), pos, model, fingerprint, list(ids), space)


def save_similarity(path: Path, s: Similarity) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(
            {
                "ids": s.ids,
                "positions": s.positions,
                "model": s.model,
                "fingerprint": s.fingerprint,
                "train_ids": s.train_ids,
                "space": s.space,
            },
            f,
        )
    tmp.replace(path)


def save_positions(path: Path, s: Similarity) -> None:
    """Позиции отдельно от модели: запросу Атласа не нужно распаковывать UMAP (с numba)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(
        tmp,
        ids=np.asarray(s.ids),
        positions=s.positions,
        fingerprint=np.asarray(s.fingerprint),
        space=np.asarray(s.space),  # точность позиций проверяется и по пространству векторов
    )
    tmp.replace(path)


# pickle исполняет при чтении то, что записано: файл раскладки лежит в каталоге данных, и
# каталог из чужой копии (резервная копия, перенесённая библиотека) не должен исполнять
# ничего. Разрешены только классы модели UMAP и массивов; остальное — отказ и пересчёт.
_SAFE_MODULES = frozenset(
    {"numpy", "scipy", "umap", "pynndescent", "sklearn", "numba", "collections", "copyreg"}
)
_SAFE_BUILTINS = frozenset(
    {"set", "frozenset", "slice", "range", "bytearray", "complex", "object",
     "tuple", "list", "dict", "int", "float", "bool", "str", "bytes"}
)  # fmt: skip


class _LayoutUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "builtins" and name in _SAFE_BUILTINS:
            return super().find_class(module, name)
        if module.partition(".")[0] in _SAFE_MODULES:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"в файле раскладки не разрешён {module}.{name}")  # i18n: нет


def load_similarity(path: Path) -> Similarity | None:
    """Своя раскладка в своём каталоге данных (pickle — модель UMAP иначе не сохранить);
    читается ограниченно (_LayoutUnpickler): чужое содержимое — None, раскладка считается
    заново."""
    if not path.is_file():
        return None
    try:
        with path.open("rb") as f:
            d = _LayoutUnpickler(f).load()
        return Similarity(
            d["ids"],
            np.asarray(d["positions"], np.float32),
            d["model"],
            d["fingerprint"],
            d.get("train_ids", d["ids"]),
            d.get("space", ""),
        )
    except pickle.UnpicklingError as e:
        log.warning("раскладка %s не прочитана: %s", path.name, e)
        return None
    except Exception:
        return None


def pca3(vectors: F32) -> F32:
    """Быстрая замена UMAP, пока он считается: три главные компоненты."""
    if len(vectors) < 2:
        return np.zeros((len(vectors), 3), np.float32)
    x = vectors - vectors.mean(axis=0)
    _, _, vt = np.linalg.svd(x[: min(len(x), 5000)], full_matrices=False)
    comps = vt[:3]
    if comps.shape[0] < 3:
        comps = np.vstack([comps, np.zeros((3 - comps.shape[0], x.shape[1]))])
    return normalize(x @ comps.T)


# --- время -------------------------------------------------------------------------------

PERIODS = (86400.0, 7 * 86400.0, 30.44 * 86400.0, 365.25 * 86400.0)
MAX_TURNS = 40


def time_layout(t: Sequence[float | None], event: Sequence[int], sim: F32) -> F32:
    """Лента времени по винтовой линии: виток — день (неделя, месяц, год — чтобы витков было
    не больше MAX_TURNS); события вдоль линии, внутри события — кадры по сходству в
    плоскости поперёк линии, радиус ∝ √размера. Кадры без времени — облако у основания."""
    n = len(t)
    pos = np.zeros((n, 3), np.float32)
    times = [x for x in t if x is not None]
    if not times:
        return normalize(sim * 0.5)
    t0, t1 = min(times), max(times)
    span = max(t1 - t0, 1.0)
    period = next((p for p in PERIODS if span / p <= MAX_TURNS), PERIODS[-1])
    # центр события — по его среднему времени
    groups: dict[int, list[int]] = {}
    for i, e in enumerate(event):
        groups.setdefault(e if t[i] is not None else -2, []).append(i)
    radius = 40.0

    def helix(x: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        angle = 2 * math.pi * (x - t0) / period
        y = -55.0 + 110.0 * (x - t0) / span
        c = np.array([radius * math.cos(angle), y, radius * math.sin(angle)])
        radial = np.array([math.cos(angle), 0.0, math.sin(angle)])
        up = np.array([0.0, 1.0, 0.0])
        return c, radial, up

    for e, members in groups.items():
        idx = np.asarray(members)
        if e == -2:  # без времени
            local = sim[idx] - sim[idx].mean(axis=0) if len(idx) else sim[idx]
            pos[idx] = (local * 0.15 + np.array([0.0, -70.0, 0.0])).astype(np.float32)
            continue
        ts: list[float] = [x for i in members if (x := t[i]) is not None]
        centre, radial, up = helix(sum(ts) / len(ts))
        if e < 0:  # кадр вне событий — на линии в своё время
            for i in members:
                c, _, _ = helix(t[i])  # type: ignore[arg-type]
                pos[i] = c
            continue
        local = sim[idx].astype(np.float64)
        local -= local.mean(axis=0)
        if len(idx) >= 3:
            _, _, vt = np.linalg.svd(local, full_matrices=False)
            plane = local @ vt[:2].T
        else:
            plane = local[:, :2]
        scale = float(np.percentile(np.linalg.norm(plane, axis=1), 95)) if len(idx) > 1 else 1.0
        r_e = 1.5 + 0.9 * math.sqrt(len(idx))
        plane = plane * (r_e / scale if scale > 1e-9 else 0.0)
        pos[idx] = (centre + np.outer(plane[:, 0], radial) + np.outer(plane[:, 1], up)).astype(
            np.float32
        )
    return pos


# --- люди --------------------------------------------------------------------------------


def fibonacci_sphere(n: int, r: float) -> npt.NDArray[np.float64]:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / max(n, 1))
    theta = math.pi * (1 + 5**0.5) * i
    return (
        np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], axis=1)
        * r
    )


def people_layout(people: Sequence[Sequence[int]], n_people: int, sim: F32) -> F32 | None:
    """Люди — центры на сфере; соседи по сфере — те, кто часто вместе (спектральный порядок
    графа «вместе на кадре»). Кадр — среднее центров его людей плюс малое смещение по
    сходству; кадры без людей — внешняя оболочка по направлению своего сходства."""
    if n_people == 0:
        return None
    co = np.zeros((n_people, n_people))
    for ps in people:
        for a in ps:
            for b in ps:
                if a != b:
                    co[a, b] += 1
    if n_people >= 3:
        deg = co.sum(axis=1)
        lap = np.diag(deg) - co
        _, vecs = np.linalg.eigh(lap)
        order = np.argsort(vecs[:, 1] + 1e-9 * np.arange(n_people))  # вектор Фидлера
    else:
        order = np.arange(n_people)
    sphere = fibonacci_sphere(n_people, 35.0)
    centre = np.zeros((n_people, 3))
    for slot, person in enumerate(order):
        centre[person] = sphere[slot]
    jitter = sim.astype(np.float64) * 0.06
    pos = np.zeros((len(people), 3))
    for i, ps in enumerate(people):
        if ps:
            pos[i] = centre[list(ps)].mean(axis=0) + jitter[i]
        else:
            d = sim[i].astype(np.float64)
            norm = float(np.linalg.norm(d))
            pos[i] = (d / norm if norm > 1e-9 else np.array([0.0, 1.0, 0.0])) * (62.0 + 0.1 * norm)
    return pos.astype(np.float32)


# --- места -------------------------------------------------------------------------------


def places_layout(
    gps: Sequence[tuple[float, float] | None], t: Sequence[float | None], sim: F32
) -> F32 | None:
    """Плоскость карты: азимутальная проекция от медианы, расстояние сжато логарифмом (город
    и другая страна — в одном кадре); высота — время; без GPS — облако под плоскостью."""
    known = [g for g in gps if g is not None]
    if not known:
        return None
    lat0 = float(np.median([g[0] for g in known]))
    lon0 = float(np.median([g[1] for g in known]))
    times = [x for x in t if x is not None]
    t0, t1 = (min(times), max(times)) if times else (0.0, 1.0)
    span = max(t1 - t0, 1.0)
    pos = np.zeros((len(gps), 3), np.float32)
    k = math.cos(math.radians(lat0))
    for i, g in enumerate(gps):
        if g is None:
            pos[i] = sim[i] * 0.2 + np.array([0.0, -60.0, 0.0])
            continue
        east = (g[1] - lon0) * 111.32 * k
        north = (g[0] - lat0) * 110.57
        dist = math.hypot(east, north)
        rho = 12.0 * math.log1p(dist / 0.5)
        ang = math.atan2(east, north)
        ti = t[i]
        y = -40.0 + 80.0 * ((ti - t0) / span if ti is not None else 0.5)
        pos[i] = (rho * math.sin(ang), y, -rho * math.cos(ang))
    return pos


# --- качество ----------------------------------------------------------------------------


def quantile_axis(values: Sequence[float | None]) -> npt.NDArray[np.float64]:
    """Ось по квантилям 2–98 % в [−50, 50]; неизвестное — −58 (у края, видно, что «нет»)."""
    x = np.array([np.nan if v is None else v for v in values], dtype=np.float64)
    ok = np.isfinite(x)
    out = np.full(len(x), -58.0)
    if ok.sum() >= 2:
        lo, hi = np.percentile(x[ok], [2, 98])
        span = hi - lo if hi > lo else 1.0
        out[ok] = np.clip((x[ok] - lo) / span, 0, 1) * 100 - 50
    elif ok.any():
        out[ok] = 0.0
    return out


def quality_layout(
    sharpness: Sequence[float | None],
    exposure: Sequence[float | None],
    score: Sequence[float | None],
) -> F32:
    return np.stack(
        [quantile_axis(sharpness), quantile_axis(exposure), quantile_axis(score)], axis=1
    ).astype(np.float32)


def fingerprint(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:24]
