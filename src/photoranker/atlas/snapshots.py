"""Снимки данных Атласа (docs/ATLAS.md, раздел 2): готовое к отдаче состояние области.

Запрос Атласа не собирает данные сам: он отдаёт последний снимок сразу, а новый собирает фон
(`service.AtlasService`), когда ревизии съёмок изменились, — не чаще, чем позволяет цена
сборки. Во время анализа ревизия съёмки растёт с каждой порцией результатов (несколько раз в
секунду); собирать на каждый запрос 20 000 кадров заново — это минута ожидания.

Порядок кадров в снимках одной «базы» стабилен: новые кадры — в конец, номера прежних не
меняются; так же группы и съёмки. Поэтому клиенту хватает разницы — изменившихся строк и
новых в конце, — а его выделение, поиск и рёбра остаются верными. Удаление кадров или
съёмок (номера сдвинулись бы) начинает новую базу: клиент берёт снимок целиком.
"""

import hashlib
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from photoranker.atlas import data as atlas_data
from photoranker.i18n import lang

ROW_COLUMNS = (
    "t", "decision", "rating", "pick", "people", "score", "sharpness", "blur", "exposure",
    "w", "h", "gps", "findings",
)  # fmt: skip
# ушедших групп (размер 0, номер занят) больше этой доли — новая база: список не пухнет
GONE_SHARE = 0.5


@dataclass(slots=True)
class Snapshot:
    scope: str
    base: str  # номера кадров и групп верны в пределах базы
    seq: int  # растёт с каждой сборкой (в пределах процесса сервера)
    revision: str  # ревизии съёмок области на момент сборки
    atlas: atlas_data.Atlas  # порядок стабильный; atlas.revision — «база:seq»
    group_ids: list[str]
    rows: np.ndarray  # отпечаток каждой строки (int64) — для разницы
    cells: list[int]
    pages: list[dict[str, Any]]
    extra: dict[str, Any]  # vectors, exact, layouts, texture — целиком в каждом ответе
    cost_s: float
    bodies: dict[tuple[int | None, bool, str], bytes] = field(default_factory=dict)

    @property
    def etag(self) -> str:
        """С языком запроса: имена групп и пояснения в теле переводятся (docs/I18N.md), и
        после смены языка старый ответ не должен прийти как 304."""
        return f'"{self.base}-{self.seq}-{lang()}"'


def stabilize(
    fresh: atlas_data.Atlas, prev: Snapshot | None
) -> tuple[atlas_data.Atlas, str, list[str]]:
    """Свежие данные (по времени) — в порядке прежнего снимка той же базы; новое — в конец.
    Возвращает данные, базу и id групп по их номерам."""
    base, order, shoots, gids = "", list(fresh.ids), list(fresh.shoots), []
    prev_groups: dict[str, dict[str, Any]] = {}
    if prev is not None:
        fresh_ids = set(fresh.ids)
        fresh_shoots = {s["id"] for s in fresh.shoots}
        kept_groups = {g["id"] for g in fresh.groups}
        gone = sum(1 for g in prev.group_ids if g not in kept_groups)
        same = (
            all(pid in fresh_ids for pid in prev.atlas.ids)
            and all(s["id"] in fresh_shoots for s in prev.atlas.shoots)
            and gone <= GONE_SHARE * max(len(prev.group_ids), 1)
        )
        if same:
            base = prev.base
            known = set(prev.atlas.ids)
            order = list(prev.atlas.ids) + [pid for pid in fresh.ids if pid not in known]
            known_shoots = {s["id"] for s in prev.atlas.shoots}
            shoots = list(prev.atlas.shoots) + [
                s for s in fresh.shoots if s["id"] not in known_shoots
            ]
            gids = list(prev.group_ids)
            prev_groups = {g: prev.atlas.groups[i] for i, g in enumerate(prev.group_ids)}
    if not base:
        base = uuid.uuid4().hex[:12]
    known_g = set(gids)
    gids += [g["id"] for g in fresh.groups if g["id"] not in known_g]

    where = {pid: i for i, pid in enumerate(fresh.ids)}
    perm = [where[pid] for pid in order]
    shoot_index = {s["id"]: i for i, s in enumerate(shoots)}
    shoot_map = [shoot_index[s["id"]] for s in fresh.shoots]
    g_index = {g: i for i, g in enumerate(gids)}
    g_map = [g_index[g["id"]] for g in fresh.groups]
    fresh_by_id = {g["id"]: g for g in fresh.groups}
    groups: list[dict[str, Any]] = []
    for g in gids:
        if g in fresh_by_id:
            info = dict(fresh_by_id[g])
            parent = info.get("parent")
            info["parent"] = g_map[parent] if parent is not None else None
        else:  # ушла: номер остаётся занятым, клиент её не показывает
            info = {**prev_groups[g], "size": 0, "gone": True, "parent": None}
        groups.append(info)
    stable = atlas_data.Atlas(
        ids=order,
        shoot=[shoot_map[fresh.shoot[j]] for j in perm],
        shoots=shoots,
        cols={n: [fresh.cols[n][j] for j in perm] for n in fresh.cols},
        groups=groups,
        photo_groups=[[g_map[k] for k in fresh.photo_groups[j]] for j in perm],
        revision=fresh.revision,
        scope=fresh.scope,
    )
    return stable, base, gids


def _hashable(v: Any) -> Any:
    if isinstance(v, list):
        return tuple(_hashable(x) for x in v)
    return v


def row_hashes(a: atlas_data.Atlas, cells: Sequence[int]) -> np.ndarray:
    """Отпечаток строки кадра: всё, что о нём уходит клиенту."""
    out = np.empty(len(a.ids), np.int64)
    for i in range(len(a.ids)):
        row = (
            a.shoot[i],
            tuple(_hashable(a.cols[n][i]) for n in ROW_COLUMNS),
            tuple(a.photo_groups[i]),
            cells[i],
        )
        out[i] = hash(row)
    return out


def changed_rows(old: np.ndarray, new: np.ndarray) -> list[int]:
    """Номера строк, изменившихся с прежнего снимка той же базы, и новых в конце."""
    n_old = len(old)
    common = min(n_old, len(new))
    diff: list[int] = [int(i) for i in np.nonzero(old[:common] != new[:common])[0]]
    return diff + list(range(n_old, len(new)))


def photos_json(
    a: atlas_data.Atlas, cells: Sequence[int], rows: Sequence[int] | None
) -> dict[str, Any]:
    """Столбцы кадров — всех или только строк `rows` (разница)."""
    idx = range(len(a.ids)) if rows is None else rows

    def col(name: str) -> list[Any]:
        values = a.cols[name]
        return [values[i] for i in idx]

    def rounded(xs: list[float | None], nd: int = 4) -> list[float | None]:
        return [None if x is None else round(x, nd) for x in xs]

    return {
        "id": [a.ids[i] for i in idx],
        "shoot": [a.shoot[i] for i in idx],
        "t": [None if t is None else int(t) for t in col("t")],
        "decision": col("decision"),
        "rating": col("rating"),
        "pick": col("pick"),
        "people": col("people"),
        "score": rounded(col("score")),
        "sharpness": rounded(col("sharpness")),
        "blur": rounded(col("blur"), 3),
        "exposure": rounded(col("exposure")),
        "w": col("w"),
        "h": col("h"),
        "gps": [None if g is None else [round(g[0], 5), round(g[1], 5)] for g in col("gps")],
        "groups": [a.photo_groups[i] for i in idx],
        "findings": col("findings"),
        "cell": [cells[i] for i in idx],
    }


def body(snap: Snapshot, rows: Sequence[int] | None, since: int | None) -> dict[str, Any]:
    """Ответ: снимок целиком или разница с `since` (rows — изменившиеся и новые строки)."""
    out: dict[str, Any] = {
        "base": snap.base,
        "seq": snap.seq,
        "revision": snap.revision,
        "n": len(snap.atlas.ids),
        "shoots": snap.atlas.shoots,
        "decisions": list(atlas_data.DECISIONS),
        "photos": photos_json(snap.atlas, snap.cells, rows),
        "groups": snap.atlas.groups,
        "pages": snap.pages,
        **snap.extra,
    }
    if rows is not None:
        out["delta"] = {"since": since, "rows": list(rows)}
    return out


def stamp_text(*parts: object) -> str:
    return hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).hexdigest()
