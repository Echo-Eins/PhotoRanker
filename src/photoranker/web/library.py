"""Сервисный слой интерфейса отбора — без HTTP.

Читает каталог, собирает сводки кадров для сетки и подробности кадра для слоёв поверх
снимка, пишет решения отбора, готовит экспорт. HTTP-обёртка — web/ui.py, фоновые
задачи (импорт, анализ, копирование) — web/jobs.py.

Результаты анализа ищутся по отпечаткам конвейера по умолчанию (как у `photoranker
analyze` без параметров): отпечаток — функция настроек стадии, поэтому полный конвейер
даёт верные отпечатки, даже если на этой машине моделей нет и считать его нельзя.

Что интерфейс показывает «предварительно» (пороги — до разметки, см. константы ниже):
закрытые глаза и смаз. Резкость главной цели сравнивается браузером относительно
лучших кадров серии, а не по абсолютному порогу.
"""

import io
import math
import os
import shutil
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from photoranker.analysis.sharpness.render import tile_rgba
from photoranker.domain.decisions import MAX_RATING, Decision, Flag
from photoranker.domain.geometry import Box, BoxMask, Disk, Region
from photoranker.domain.photo import (
    CaptureInfo,
    PhotoId,
    PhotoLocation,
    PhotoRecord,
    Shoot,
    ShootId,
)
from photoranker.domain.series import SeriesSet
from photoranker.domain.sharpness import FocusReport, RegionSharpness, SharpnessMap, TargetSharpness
from photoranker.domain.subjects import (
    EyeObservation,
    Face,
    Faces,
    Keypoints,
    Subjects,
    TargetLevel,
)
from photoranker.ingest import content_id
from photoranker.pipeline.pipeline import Pipeline
from photoranker.storage.catalog import Catalog, capture_sort_key, photo_scope, shoot_scope
from photoranker.storage.codec import decode

# Предварительные пороги, до разметки. Замеры 2026-10-07 (~25 лиц, docs/MODELS.md):
# закрытые глаза — открытость 0,14–0,63 и просвет век 0,01–0,20; открытые — 0,68–0,98 и
# 0,20–0,33 (в очках просвет до 0,6). Закрытым считается глаз, у которого низки обе меры.
EYE_CLOSED_OPENNESS = 0.6
EYE_CLOSED_APERTURE = 0.15
MIN_EYE_SUPPORT = 20.0  # краевых точек в круге глаза: у лица ~120 px их 2–12 — не мерится
MIN_TARGET_SUPPORT = 10.0
# Смаз — по лицу, голове или телу, не по глазу: в маленькой области направление краёв
# задаёт сам предмет (ресницы). Замер 2026-10-07: σ вдоль / поперёк у резких и равномерно
# размытых кадров — глаз 1,25–1,87, лицо 1,14–1,52, тело до 1,75; смаз 9 px — лицо 2,91
# (направление верное), а глаза 2,0–2,5 с неверным направлением.
MOTION_RATIO = 2.0
MOTION_MIN_SUPPORT = 1000.0
MOTION_LEVELS = (TargetLevel.FACE, TargetLevel.HEAD, TargetLevel.BODY, TargetLevel.OBJECT)

DISPLAY_ROLES = (
    "sharpness_map",
    "faces",
    "face_probes",
    "detections",
    "poses",
    "subjects",
    "focus",
)
STATUS_ROLES = ("sharpness_map", "faces", "detections", "focus")  # «проанализирован ли кадр»

type Which = Literal["picks", "not_rejected", "rated"]


class NotFound(KeyError):
    pass


# ---- чистые функции: из доменных типов в данные для страницы ----------------------------


def shutter_text(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:g} с"
    return f"1/{round(1 / seconds)} с"


def exposure_text(c: CaptureInfo) -> str:
    parts = []
    if c.exposure_time_s:
        parts.append(shutter_text(c.exposure_time_s))
    if c.f_number:
        parts.append(f"f/{c.f_number:g}".replace(".", ","))
    if c.iso:
        parts.append(f"ISO {c.iso}")
    if c.focal_length_mm:
        parts.append(f"{c.focal_length_mm:g} мм".replace(".", ","))
    return " · ".join(parts)


def camera_text(c: CaptureInfo) -> str:
    make, model = (c.camera.make or "").strip(), (c.camera.model or "").strip()
    if make and model.lower().startswith(make.lower()):
        return model
    return " ".join(p for p in (make, model) if p)


def eye_closed(e: EyeObservation) -> bool | None:
    """Предварительно: закрыт, если низки и оценка модели, и просвет век. None — не мерился."""
    if e.openness is None or e.aperture is None:
        return None
    return e.openness < EYE_CLOSED_OPENNESS and e.aperture < EYE_CLOSED_APERTURE


def face_eyes_state(face: Face) -> Literal["open", "closed", "unknown"]:
    states = [eye_closed(e) for e in (face.eye_right, face.eye_left) if e is not None]
    if any(s is True for s in states):
        return "closed"  # подмигивание тоже
    if len(states) == 2 and all(s is False for s in states):
        return "open"
    return "unknown"


def _usable(t: TargetSharpness) -> bool:
    sh = t.sharpness
    need = MIN_EYE_SUPPORT if t.target.level is TargetLevel.EYE else MIN_TARGET_SUPPORT
    return sh.edge_sigma is not None and sh.edge_support >= need


def main_target(report: FocusReport) -> TargetSharpness | None:
    """Главная цель кадра — до выбора главного объекта по серии: самый заметный живой
    объект (у людей и животных есть цели уровня тела и выше), иначе самый заметный
    предмет; у него — самая важная цель, которую можно измерить, а из двух глаз — более
    резкий (фокусируют на ближний)."""
    subjects = sorted({t.target.subject for t in report.targets if t.target.subject is not None})
    living = [
        s
        for s in subjects
        if any(t.target.subject == s and t.target.level <= TargetLevel.BODY for t in report.targets)
    ]
    for subject in living or subjects:
        own = [t for t in report.targets if t.target.subject == subject and _usable(t)]
        if not own:
            continue
        level = min(t.target.level for t in own)
        same = [t for t in own if t.target.level == level]
        return min(same, key=lambda t: t.edge_sigma_frame or math.inf)
    return None


def subject_motion(report: FocusReport, subject: int | None) -> dict[str, Any] | None:
    """Смаз объекта — по самой важной его цели из лица, головы, тела, предмета."""
    own = sorted(
        (
            t
            for t in report.targets
            if t.target.subject == subject and t.target.level in MOTION_LEVELS
        ),
        key=lambda t: t.target.level,
    )
    for t in own:
        m = motion_blur(t.sharpness)
        if m is not None:
            return {"level": t.target.level.name.lower(), **m}
    return None


def motion_blur(sh: RegionSharpness) -> dict[str, float] | None:
    """Предварительно: смаз, если края вдоль одного направления заметно шире остальных.
    Только для крупных областей (MOTION_MIN_SUPPORT краёв)."""
    d = sh.directional
    if d is None or sh.edge_support < MOTION_MIN_SUPPORT or d.sigma_across <= 0:
        return None
    ratio = d.sigma_along / d.sigma_across
    if ratio < MOTION_RATIO:
        return None
    return {"angle": round(math.degrees(d.angle), 1), "ratio": round(ratio, 2)}


def _num(v: float | None, digits: int = 3) -> float | None:
    return None if v is None or not math.isfinite(v) else round(v, digits)


def target_json(t: TargetSharpness) -> dict[str, Any]:
    sh = t.sharpness
    return {
        "subject": t.target.subject,
        "level": t.target.level.name.lower(),
        "region": region_json(t.target.region),
        "sigma": _num(t.edge_sigma_frame),
        "logRatio": _num(sh.log_ratio),
        "support": round(sh.edge_support, 1),
        "probe": t.probe,
        "scale": round(t.scale, 4),
        "motion": None if t.target.level not in MOTION_LEVELS else motion_blur(sh),
    }


def mask_json(mask: BoxMask) -> dict[str, Any]:
    grid = np.ascontiguousarray(mask.grid)
    return {
        "box": box_json(mask.box),
        "w": int(grid.shape[1]),
        "h": int(grid.shape[0]),
        "bits": np.packbits(grid, bitorder="big").tobytes().hex(),
    }


def box_json(b: Box) -> list[float]:
    return [round(b.x0, 2), round(b.y0, 2), round(b.x1, 2), round(b.y1, 2)]


def region_json(r: Region) -> dict[str, Any]:
    match r:
        case Box():
            return {"type": "box", "box": box_json(r)}
        case Disk():
            return {
                "type": "disk",
                "x": round(r.center.x, 2),
                "y": round(r.center.y, 2),
                "r": round(r.radius, 2),
            }
        case BoxMask():
            return {"type": "mask", **mask_json(r)}


def keypoints_json(kp: Keypoints) -> dict[str, Any]:
    return {
        "schema": kp.schema.name,
        "roles": [r.value for r in kp.schema.roles],
        "points": [
            [round(float(x), 1), round(float(y), 1), round(float(c), 3)]
            for (x, y), c in zip(kp.xy, kp.confidence, strict=True)
        ],
    }


def eye_json(side: str, e: EyeObservation) -> dict[str, Any]:
    return {
        "side": side,
        "x": round(e.center.x, 2),
        "y": round(e.center.y, 2),
        "r": round(e.radius, 2),
        "openness": _num(e.openness),
        "aperture": _num(e.aperture),
        "confidence": round(e.confidence, 3),
        "closed": eye_closed(e),
    }


def face_json(face: Face) -> dict[str, Any]:
    eyes = [
        eye_json(side, e)
        for side, e in (("right", face.eye_right), ("left", face.eye_left))
        if e is not None
    ]
    return {
        "box": box_json(face.box),
        "score": round(face.score, 3),
        "eyes": eyes,
        "state": face_eyes_state(face),
    }


def heatmap_extent(m: SharpnessMap) -> list[float]:
    """Где в кадре лежит сетка плиток: [x0, y0, x1, y1] канонического кадра. Последние
    плитки бывают неполными, поэтому сетка может выходить за край кадра."""
    rows, cols = m.grid
    sx, sy = m.window.width / m.size.width, m.window.height / m.size.height
    return [
        m.window.x0,
        m.window.y0,
        m.window.x0 + cols * m.tile * sx,
        m.window.y0 + rows * m.tile * sy,
    ]


@dataclass(frozen=True, slots=True)
class Item:
    """Кадр съёмки: файл и запись каталога."""

    location: PhotoLocation
    record: PhotoRecord
    path: Path


# ---- библиотека ---------------------------------------------------------------------------


class Library:
    """Каталог глазами интерфейса. Потокобезопасна: запросы сервера идут из пула потоков,
    обращения к соединению каталога — под замком. Фоновые задачи пишут в каталог своими
    соединениями (WAL: читатели им не мешают)."""

    def __init__(self, catalog_path: Path, display: Pipeline) -> None:
        self.catalog_path = catalog_path
        self._catalog = Catalog(catalog_path)  # заодно миграции
        self._lock = threading.RLock()
        self._fp = {role: display.fingerprint(role) for role in DISPLAY_ROLES}
        # серий может не быть в конвейере (нет эмбеддера) — тогда страница группирует по паузам
        self._series_fp = display.fingerprint("series") if display.has("series") else None
        self._series_cache: dict[ShootId, tuple[str | None, tuple[int, dict[PhotoId, int]]]] = {}
        self._summaries: dict[tuple[PhotoId, str | None, str | None], dict[str, Any]] = {}

    def close(self) -> None:
        with self._lock:
            self._catalog.close()

    # -- съёмки --

    def shoot(self, shoot_id: str) -> Shoot:
        with self._lock:
            shoot = self._catalog.shoot_by_id(ShootId(shoot_id))
        if shoot is None:
            raise NotFound(f"нет съёмки {shoot_id}")
        return shoot

    def items(self, shoot: Shoot) -> list[Item]:
        with self._lock:
            rows = self._catalog.shoot_photos(shoot.id)
        return [Item(loc, rec, shoot.root / loc.rel_path) for loc, rec in rows]

    def shoots(self) -> list[dict[str, Any]]:
        out = []
        with self._lock:
            shoots = self._catalog.shoots()
        for shoot in reversed(shoots):  # новые сверху
            items = self.items(shoot)
            with self._lock:
                decisions = self._catalog.decisions(shoot.id)
                done = {
                    role: self._catalog.shoot_artifacts(
                        shoot.id, role, self._fp[role], payload=False
                    )
                    for role in STATUS_ROLES
                }
            times = [t for i in items if (t := i.record.capture.captured_at) is not None]
            out.append(
                {
                    "id": shoot.id,
                    "name": shoot.name,
                    "root": str(shoot.root),
                    "rootExists": shoot.root.is_dir(),
                    "photos": len(items),
                    "first": min(times).isoformat() if times else None,
                    "last": max(times).isoformat() if times else None,
                    "analyzed": {
                        role: sum(a.status == "ok" for a in arts.values())
                        for role, arts in done.items()
                    },
                    "errors": sum(
                        a.status == "error" for arts in done.values() for a in arts.values()
                    ),
                    "picks": sum(d.flag is Flag.PICK for d in decisions.values()),
                    "rejects": sum(d.flag is Flag.REJECT for d in decisions.values()),
                    "rated": sum(d.rating > 0 for d in decisions.values()),
                    "cover": items[len(items) // 2].record.id if items else None,
                }
            )
        return out

    # -- кадры съёмки --

    def photos(self, shoot_id: str) -> dict[str, Any]:
        shoot = self.shoot(shoot_id)
        items = self.items(shoot)
        with self._lock:
            decisions = self._catalog.decisions(shoot.id)
            statuses = {
                role: self._catalog.shoot_artifacts(shoot.id, role, self._fp[role], payload=False)
                for role in DISPLAY_ROLES
            }
        series = self._series(shoot.id)
        photos = []
        for item in items:
            pid = item.record.id
            d = decisions.get(item.location.rel_path, Decision())
            st = {role: statuses[role].get(pid) for role in DISPLAY_ROLES}
            photos.append(
                {
                    **self._base(item),
                    "flag": d.flag.value,
                    "rating": d.rating,
                    "analysis": _analysis_state([st[r] for r in STATUS_ROLES]),
                    "series": None if series is None else series[1].get(pid),
                    **self._summary(pid, st["focus"], st["faces"]),
                }
            )
        return {
            "shoot": {"id": shoot.id, "name": shoot.name, "root": str(shoot.root)},
            "photos": photos,
            "series": None if series is None else {"count": series[0]},
            "thresholds": {
                "eyeClosedOpenness": EYE_CLOSED_OPENNESS,
                "eyeClosedAperture": EYE_CLOSED_APERTURE,
                "motionRatio": MOTION_RATIO,
            },
        }

    @staticmethod
    def _base(item: Item) -> dict[str, Any]:
        rec = item.record
        c = rec.capture
        return {
            "path": item.location.rel_path,
            "id": rec.id,
            "w": rec.size.width,
            "h": rec.size.height,
            "time": c.captured_at.isoformat() if c.captured_at else None,
            "ts": capture_sort_key(c),
            "camera": camera_text(c),
            "exposure": exposure_text(c),
        }

    def _summary(self, pid: PhotoId, focus: Any, faces: Any) -> dict[str, Any]:
        """Сводка анализа для сетки; кэш — по времени записи результатов, поэтому пересчёт
        (в том числе `analyze --force` из терминала) виден сразу."""
        key = (
            pid,
            focus.created_at if focus is not None and focus.status == "ok" else None,
            faces.created_at if faces is not None and faces.status == "ok" else None,
        )
        cached = self._summaries.get(key)
        if cached is not None:
            return cached
        summary: dict[str, Any] = {
            "faces": None,
            "closed": None,
            "eyes": None,
            "main": None,
            "frameSigma": None,
        }
        if key[2] is not None:
            f = self._load(pid, "faces", Faces)
            if f is not None:
                states = [face_eyes_state(face) for face in f.items]
                summary["faces"] = len(f.items)
                summary["closed"] = states.count("closed")
                summary["eyes"] = states[0] if states else None  # самое уверенное лицо
        if key[1] is not None:
            r = self._load(pid, "focus", FocusReport)
            if r is not None:
                summary["frameSigma"] = _num(r.frame.edge_sigma)
                t = main_target(r)
                if t is not None:
                    summary["main"] = target_json(t) | {
                        "region": None,
                        "motion": subject_motion(r, t.target.subject),
                    }
        self._summaries[key] = summary
        return summary

    def _series(self, shoot_id: ShootId) -> tuple[int, dict[PhotoId, int]] | None:
        """Серии по сходству: число серий и номер серии каждого кадра; None — серий нет
        (не считались или нет эмбеддера). Кадры, импортированные после расчёта, в них не
        входят — у них номер отсутствует, страница покажет их отдельно."""
        if self._series_fp is None:
            return None
        with self._lock:
            a = self._catalog.artifact(shoot_scope(shoot_id), "series", self._series_fp)
        if a is None or a.status != "ok" or a.payload is None:
            return None
        cached = self._series_cache.get(shoot_id)
        if cached is not None and cached[0] == a.created_at:
            return cached[1]
        ss = decode(SeriesSet, a.payload)
        value = (len(ss.items), {pid: s.index for s in ss.items for pid in s.photos})
        self._series_cache[shoot_id] = (a.created_at, value)
        return value

    def _load[T](self, pid: PhotoId, role: str, tp: type[T]) -> T | None:
        with self._lock:
            a = self._catalog.artifact(photo_scope(pid), role, self._fp[role])
        if a is None or a.payload is None:
            return None
        return decode(tp, a.payload)

    # -- один кадр --

    def item(self, shoot_id: str, rel_path: str) -> Item:
        shoot = self.shoot(shoot_id)
        with self._lock:
            found = self._catalog.shoot_photo(shoot.id, rel_path)
        if found is None:
            raise NotFound(f"в съёмке нет файла {rel_path!r}")
        loc, rec = found
        return Item(loc, rec, shoot.root / loc.rel_path)

    def photo(self, shoot_id: str, rel_path: str) -> dict[str, Any]:
        item = self.item(shoot_id, rel_path)
        pid = item.record.id
        with self._lock:
            decision = self._catalog.decisions(ShootId(shoot_id)).get(rel_path, Decision())
            stored = {
                r: self._catalog.artifact(photo_scope(pid), r, self._fp[r]) for r in DISPLAY_ROLES
            }
        roles = {
            r: None if a is None else {"status": a.status, "error": a.error}
            for r, a in stored.items()
        }
        out: dict[str, Any] = {
            **self._base(item),
            "flag": decision.flag.value,
            "rating": decision.rating,
            "file": {
                "exists": item.path.exists(),
                "bytes": item.record.byte_size,
                "format": item.record.format.value,
                "lens": item.record.capture.lens,
                "iso": item.record.capture.iso,
                "flash": item.record.capture.flash_fired,
            },
            "roles": roles,
            "heatmap": None,
            "frame": None,
            "subjects": [],
            "faces": [],
            "targets": [],
            "main": None,
            "motion": None,
        }
        map_artifact = stored["sharpness_map"]
        m = self._decoded(map_artifact, SharpnessMap)
        if m is not None and map_artifact is not None:
            out["heatmap"] = {
                "extent": [round(v, 2) for v in heatmap_extent(m)],
                "grid": list(m.grid),
                "version": map_artifact.created_at,  # для адреса: пересчёт — новый
            }
        faces = self._decoded(stored["faces"], Faces)
        if faces is not None:
            out["faces"] = [face_json(f) for f in faces.items]
        subjects = self._decoded(stored["subjects"], Subjects)
        if subjects is not None:
            out["subjects"] = [
                {
                    "index": s.index,
                    "category": s.category.value,
                    "label": s.label,
                    "score": round(s.score, 3),
                    "prominence": round(s.prominence, 3),
                    "box": box_json(s.box),
                    "mask": None if s.mask is None else mask_json(s.mask),
                    "keypoints": None if s.keypoints is None else keypoints_json(s.keypoints),
                    "face": None if s.face is None else face_json(s.face),
                }
                for s in subjects.items
            ]
        report = self._decoded(stored["focus"], FocusReport)
        if report is not None:
            out["frame"] = {
                "sigma": _num(report.frame.edge_sigma),
                "logRatio": _num(report.frame.log_ratio),
                "support": round(report.frame.edge_support, 1),
                "motion": motion_blur(report.frame),
            }
            out["targets"] = [target_json(t) for t in report.targets]
            main = main_target(report)
            if main is not None:
                out["main"] = target_json(main)
                out["motion"] = subject_motion(report, main.target.subject)
        return out

    @staticmethod
    def _decoded[T](a: Any, tp: type[T]) -> T | None:
        return None if a is None or a.payload is None else decode(tp, a.payload)

    def heatmap_png(self, photo_id: str, measure: Literal["log_ratio", "edge_sigma"]) -> bytes:
        m = self._load(PhotoId(photo_id), "sharpness_map", SharpnessMap)
        if m is None:
            raise NotFound("карты резкости для кадра нет")
        buf = io.BytesIO()
        Image.fromarray(tile_rgba(m, measure), "RGBA").save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    def source(self, photo_id: str) -> tuple[PhotoRecord, Path]:
        """Запись и существующий файл фотографии — из любой съёмки, где она есть."""
        pid = PhotoId(photo_id)
        with self._lock:
            record = self._catalog.photo(pid)
            paths = self._catalog.paths_of(pid)
        if record is None:
            raise NotFound("нет такой фотографии")
        for path in paths:
            if path.exists():
                return record, path
        raise NotFound("файл не найден: съёмку переместили или удалили?")

    # -- решения --

    def set_decisions(
        self, shoot_id: str, changes: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """changes: [{path, flag?, rating?}] — недостающее берётся из текущего решения."""
        shoot = self.shoot(shoot_id)
        with self._lock:
            current = self._catalog.decisions(shoot.id)
            updated = []
            for c in changes:
                old = current.get(c["path"], Decision())
                flag = Flag(c["flag"]) if c.get("flag") is not None else old.flag
                rating = int(c["rating"]) if c.get("rating") is not None else old.rating
                updated.append((str(c["path"]), Decision(flag, rating)))
            try:
                self._catalog.set_decisions(shoot.id, updated)
            except KeyError as e:
                raise NotFound(e.args[0]) from e
        return [{"path": p, "flag": d.flag.value, "rating": d.rating} for p, d in updated]

    # -- экспорт --

    def selection(self, shoot_id: str, which: Which, min_rating: int = 1) -> list[Item]:
        shoot = self.shoot(shoot_id)
        with self._lock:
            decisions = self._catalog.decisions(shoot.id)

        def chosen(d: Decision) -> bool:
            match which:
                case "picks":
                    return d.flag is Flag.PICK
                case "not_rejected":
                    return d.flag is not Flag.REJECT
                case "rated":
                    return d.rating >= max(1, min(min_rating, MAX_RATING))

        return [
            i for i in self.items(shoot) if chosen(decisions.get(i.location.rel_path, Decision()))
        ]


def _analysis_state(arts: Iterable[Any]) -> Literal["none", "partial", "done", "error"]:
    statuses = [None if a is None else a.status for a in arts]
    if any(s == "error" for s in statuses):
        return "error"
    if all(s == "ok" for s in statuses):
        return "done"
    return "none" if all(s is None for s in statuses) else "partial"


@dataclass(slots=True)
class CopyReport:
    copied: int = 0
    same: int = 0  # такой файл уже лежит в папке назначения
    conflicts: list[str] | None = None  # там лежит другой файл с тем же именем — не тронут
    missing: list[str] | None = None  # исходного файла нет

    def as_json(self) -> dict[str, Any]:
        return {
            "copied": self.copied,
            "same": self.same,
            "conflicts": self.conflicts or [],
            "missing": self.missing or [],
        }


def copy_selection(
    items: Sequence[Item],
    shoot_root: Path,
    dest: Path,
    *,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> CopyReport:
    """Скопировать файлы в dest с теми же относительными путями. Ничего не перезаписывает:
    такой же файл (по содержимому) пропускается, другой с тем же именем — в conflicts.
    Копия пишется во временный файл и переименовывается: оборванное копирование не
    оставляет полфайла под настоящим именем."""
    dest = dest.expanduser().resolve()
    root = shoot_root.resolve()
    if dest == root or root in dest.parents:
        raise ValueError("папка экспорта не может лежать внутри съёмки")
    report = CopyReport(conflicts=[], missing=[])
    assert report.conflicts is not None and report.missing is not None
    for n, item in enumerate(items):
        if cancelled():
            break
        target = dest / item.location.rel_path
        if not item.path.exists():
            report.missing.append(item.location.rel_path)
        elif target.exists():
            if (
                target.stat().st_size == item.record.byte_size
                and content_id(target) == item.record.id
            ):
                report.same += 1
            else:
                report.conflicts.append(item.location.rel_path)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f".{target.name}.part")
            shutil.copy2(item.path, tmp)
            os.replace(tmp, target)
            report.copied += 1
        if progress is not None:
            progress(n + 1, len(items))
    return report
