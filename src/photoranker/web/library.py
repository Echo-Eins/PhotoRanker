"""Сервисный слой интерфейса отбора — без HTTP.

Читает каталог, собирает сводки кадров для сетки и подробности кадра для слоёв поверх
снимка, пишет решения отбора, готовит экспорт. HTTP — API v1 сервера
(photoranker.server.api), фоновые задания (импорт, анализ, копирование) — server.jobs.

Результаты анализа ищутся по отпечаткам конвейера по умолчанию (как у `photoranker
analyze` без параметров): отпечаток — функция настроек стадии, поэтому полный конвейер
даёт верные отпечатки, даже если на этой машине моделей нет и считать его нельзя.

Что интерфейс показывает «предварительно» (пороги — до разметки, см. константы ниже):
закрытые глаза и смаз. Резкость главной цели сравнивается браузером относительно
лучших кадров серии, а не по абсолютному порогу.
"""

import io
import math
import re
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from photoranker.analysis import findings, vlm
from photoranker.analysis.findings import FindingParams
from photoranker.analysis.series import SeriesParams
from photoranker.analysis.sharpness.render import tile_rgba
from photoranker.domain.decisions import MAX_RATING, Choice, Decision, Disagreement, Feedback
from photoranker.domain.exposure import ExposureReport, Tones
from photoranker.domain.geometry import Box, BoxMask, Disk, Region
from photoranker.domain.photo import (
    CaptureInfo,
    PhotoId,
    PhotoLocation,
    PhotoRecord,
    Shoot,
    ShootId,
    ShootKind,
)
from photoranker.domain.ranking import PhotoVerdict, ShootRanking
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
from photoranker.i18n import decimal, tr
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.stage import PhotoStage
from photoranker.storage.catalog import Catalog, capture_sort_key, photo_scope, shoot_scope
from photoranker.storage.codec import decode
from photoranker.storage.files import SourceChangedError, copy_verified
from photoranker.storage.objects import object_relative

# Правила и пороги — общие с ранжированием (analysis.findings), предварительные до разметки.
RULES = FindingParams()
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
type Assessment = Literal["ok", "stale", "analysis", "error", "none"]


def decision_json(d: Decision) -> dict[str, Any]:
    """Решение для страницы: выбор, звёзды, метка и флаг P / X / U, производный от выбора."""
    return {
        "choice": None if d.choice is None else d.choice.value,
        "rating": d.rating,
        "color": None if d.color is None else d.color.value,
        "flag": flag_of(d),
    }


def flag_of(d: Decision) -> str:
    """Флаг страницы отбора (P / X / U, как в Lightroom): лучший и «оставить» — pick."""
    if d.choice is Choice.REJECT:
        return "reject"
    return "pick" if d.choice in (Choice.BEST, Choice.KEEP) else "none"


class NotFound(KeyError):
    pass


class NoAssessment(ValueError):
    """Оценки съёмки нет: несогласию не с чем спорить (409)."""


# ---- чистые функции: из доменных типов в данные для страницы ----------------------------


def shutter_text(seconds: float) -> str:
    if seconds >= 1:
        return tr("{n} с", n=f"{seconds:g}")
    return tr("{n} с", n=f"1/{round(1 / seconds)}")


def exposure_text(c: CaptureInfo) -> str:
    """Выдержка, диафрагма, ISO, фокусное — на языке запроса (единицы и дробная часть)."""
    parts = []
    if c.exposure_time_s:
        parts.append(shutter_text(c.exposure_time_s))
    if c.f_number:
        parts.append(f"f/{decimal(f'{c.f_number:g}')}")
    if c.iso:
        parts.append(f"ISO {c.iso}")
    if c.focal_length_mm:
        parts.append(tr("{n} мм", n=decimal(f"{c.focal_length_mm:g}")))
    return " · ".join(parts)


def camera_text(c: CaptureInfo) -> str:
    make, model = (c.camera.make or "").strip(), (c.camera.model or "").strip()
    if make and model.lower().startswith(make.lower()):
        return model
    return " ".join(p for p in (make, model) if p)


def main_target(report: FocusReport) -> TargetSharpness | None:
    return findings.main_target(report, RULES)


def motion_json(m: findings.Motion | None) -> dict[str, Any] | None:
    if m is None:
        return None
    out: dict[str, Any] = {"angle": round(m.degrees, 1), "ratio": round(m.ratio, 2)}
    if m.level is not None:
        out = {"level": m.level.name.lower(), **out}
    return out


def subject_motion(report: FocusReport, subject: int | None) -> dict[str, Any] | None:
    return motion_json(findings.subject_motion(report, subject, RULES))


def motion_blur(sh: RegionSharpness) -> dict[str, Any] | None:
    return motion_json(findings.motion_blur(sh, RULES))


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


def eye_json(side: str, e: EyeObservation, state: findings.EyeState | None) -> dict[str, Any]:
    return {
        "side": side,
        "x": round(e.center.x, 2),
        "y": round(e.center.y, 2),
        "r": round(e.radius, 2),
        "openness": _num(e.openness),
        "aperture": _num(e.aperture),
        "confidence": round(e.confidence, 3),
        "state": state,  # open, half, closed; None — не оценить
    }


def tones_json(t: Tones | None) -> dict[str, Any] | None:
    if t is None:
        return None
    return {
        "p05": round(t.p05, 3),
        "p50": round(t.p50, 3),
        "p95": round(t.p95, 3),
        "clipped": round(t.clipped, 4),
        "crushed": round(t.crushed, 4),
    }


def exposure_json(r: ExposureReport) -> dict[str, Any]:
    return {
        "frame": tones_json(r.frame),
        "background": tones_json(r.background),
        "subjects": [
            {"index": s.subject, "face": tones_json(s.face), "body": tones_json(s.body)}
            for s in r.subjects
        ],
    }


def face_json(face: Face) -> dict[str, Any]:
    closed = findings.eye_states(face, RULES)
    eyes = [
        eye_json(side, e, c)
        for side, e, c in (("right", face.eye_right, closed[0]), ("left", face.eye_left, closed[1]))
        if e is not None
    ]
    return {
        "box": box_json(face.box),
        "score": round(face.score, 3),
        "smile": _num(face.smile),
        "yaw": None if face.head_pose is None else round(face.head_pose.yaw, 1),
        "eyes": eyes,
        "state": findings.face_eyes_state(face, RULES),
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
class Placed:
    """Оценка кадра и его место: в какой серии, сколько в ней кадров, спорная ли она."""

    verdict: PhotoVerdict
    series: int
    size: int
    disputed: bool

    @property
    def best(self) -> bool:
        """Лучший кадр серии — его оставляют. Одиночный кадр без брака тоже: по LABELING у
        одиночного только два исхода — оставить или брак."""
        v = self.verdict
        return v.rank == 1 and v.analyzed and not v.rejected

    @property
    def least_bad(self) -> bool:
        """Серия, где брак у всех кадров (большая группа — в каждом кто-то моргнул): кадр с
        наименьшим браком. Его предлагают, но не отбирают сами: оставить лучший из брака —
        решение фотографа, когда момент неповторим (LABELING, раздел 5)."""
        v = self.verdict
        return v.rank == 1 and v.analyzed and v.rejected and self.size > 1


@dataclass(frozen=True, slots=True)
class Ranked:
    model: str
    by_photo: Mapping[PhotoId, Placed]
    disputed: int  # спорных серий

    @staticmethod
    def of(r: ShootRanking) -> Ranked:
        by_photo = {
            v.photo: Placed(v, s.series, len(s.verdicts), s.disputed)
            for s in r.items
            for v in s.verdicts
        }
        return Ranked(r.model, by_photo, sum(s.disputed for s in r.items))

    def get(self, pid: PhotoId) -> Placed | None:
        return self.by_photo.get(pid)


def verdict_summary(p: Placed | None) -> dict[str, Any] | None:
    """Для сетки: место, лучший или брак, находки (код и тяжесть)."""
    if p is None:
        return None
    v = p.verdict
    return {
        "rank": v.rank,
        "of": p.size,
        "best": p.best,
        "leastBad": p.least_bad,
        "rejected": v.rejected,
        "analyzed": v.analyzed,
        "score": round(v.score, 3),
        "outcome": None if v.outcome is None else v.outcome.value,
        "sharpness": None if v.sharpness is None else round(v.sharpness, 3),
        "disputed": p.disputed,
        # насколько кадр на экране мягче лучшего в серии, в долях порога видимости (0 —
        # разницы на экране нет: она только при 100 %) — точка резкости в сетке
        "visible": round(
            next((c.value for c in v.contributions if c.feature == "focus.visible"), 0.0), 2
        ),
        "note": v.note,  # выбор модели среди равноценных: её причина
        "findings": [[f.code.value, round(f.severity, 2)] for f in v.findings],
    }


def verdict_json(p: Placed | None) -> dict[str, Any] | None:
    """Для панели кадра: всё из сводки плюс вклады признаков (объяснение) и доказательства."""
    summary = verdict_summary(p)
    if p is None or summary is None:
        return None
    v = p.verdict
    return {
        **summary,
        "findings": [
            {
                "code": f.code.value,
                "severity": round(f.severity, 2),
                "confidence": round(f.confidence, 2),
                "subject": f.subject,
                "evidence": {k: _num(x) for k, x in f.evidence.items()},
            }
            for f in v.findings
        ],
        "contributions": [
            {
                "feature": c.feature,
                "value": _num(c.value),
                "weight": c.weight,
                "amount": _num(c.amount),
            }
            for c in v.contributions
        ],
        "mainSubject": v.main_subject,
    }


@dataclass(frozen=True, slots=True)
class Item:
    """Кадр съёмки: файл и запись каталога."""

    location: PhotoLocation
    record: PhotoRecord
    path: Path


# Граница серии сомнительна, если решение было близко к порогу: сходство — в пределах
# SIMILARITY_DOUBT от порога, крупность — в пределах SCALE_DOUBT (во столько раз) от
# предела правила 3. Такие места страница предлагает проверить первыми: ошибка серии —
# это и ошибка выбора лучшего кадра.
SIMILARITY_DOUBT = 0.05
SCALE_DOUBT = 1.1


@dataclass(frozen=True)
class SeriesView:
    index: dict[PhotoId, int]
    items: tuple[dict[str, Any], ...]

    @staticmethod
    def of(
        ss: SeriesSet, p: SeriesParams, cameras: Mapping[PhotoId, str] | None = None
    ) -> SeriesView:
        """cameras — камера кадра (CameraId.key): у серии камеры с поправленными часами —
        сдвиг (clock), чтобы страница объяснила её место."""
        shifted = {c.camera: c for c in ss.clock}
        items = []
        for s in ss.items:
            camera = None if cameras is None else cameras.get(s.photos[0])
            shift = shifted.get(camera) if camera is not None else None
            b = s.boundary
            threshold = p.similarity if s.threshold is None else s.threshold  # порог съёмки
            join = b is not None and (
                (b.cut == "similarity" and b.similarity is not None
                 and b.similarity >= threshold - SIMILARITY_DOUBT)
                or (b.cut == "scale" and b.scale is not None
                    and abs(math.log(b.scale)) <= math.log(p.scale_ratio * SCALE_DOUBT))
            )  # fmt: skip
            split = s.weakest is not None and s.weakest < threshold + SIMILARITY_DOUBT
            items.append(
                {
                    "index": s.index,
                    "size": len(s.photos),
                    "cut": None if b is None else b.cut,
                    "similarity": None if b is None else b.similarity,
                    "scale": None if b is None else b.scale,
                    "weakest": s.weakest,
                    # граница сомнительна: возможно, это одна серия с предыдущей
                    "joinDoubt": join,
                    # внутри есть кадр, едва похожий на серию: возможно, серий две
                    "splitDoubt": split,
                    # часы камеры поправлены: серия стоит по поправленному времени
                    "clock": None
                    if shift is None
                    else {"offset": shift.offset_s, "pairs": shift.pairs},
                }
            )
        return SeriesView({pid: s.index for s in ss.items for pid in s.photos}, tuple(items))

    def json(self) -> dict[str, Any]:
        return {"count": len(self.items), "items": list(self.items)}


# ---- библиотека ---------------------------------------------------------------------------


def feedback_json(f: Feedback) -> dict[str, Any]:
    return {
        "id": f.id,
        "kind": f.kind.value,
        "photo_id": f.photo,
        "other_id": f.other,
        "model": f.model,
        "at": f.created_at,
    }


class Library:
    """Каталог глазами интерфейса. Потокобезопасна: запросы сервера идут из пула потоков,
    обращения к соединению каталога — под замком. Фоновые задачи пишут в каталог своими
    соединениями (WAL: читатели им не мешают)."""

    def __init__(self, catalog_path: Path, display: Pipeline) -> None:
        self.catalog_path = catalog_path
        self.display = display
        self._catalog = Catalog(catalog_path)  # заодно миграции
        self._lock = threading.RLock()
        # чтение для превью и миниатюр — своим соединением потока: замок общего соединения
        # держат сводки съёмки (решения и результаты 20 000 кадров), а превью ждать не должно
        self._local = threading.local()
        self._readers: list[Catalog] = []
        self._readers_lock = threading.Lock()
        self._fp = {role: display.fingerprint(role) for role in DISPLAY_ROLES}
        # серий может не быть в конвейере (нет эмбеддера) — тогда страница группирует по паузам
        self._series_fp = display.fingerprint("series") if display.has("series") else None
        self._series_cache: dict[ShootId, tuple[str | None, SeriesView]] = {}
        self._ranking_fp = display.fingerprint("ranking") if display.has("ranking") else None
        self._exposure_fp = display.fingerprint("exposure") if display.has("exposure") else None
        self._ranking_cache: dict[ShootId, tuple[object, Ranked]] = {}
        self._summaries: dict[tuple[PhotoId, str | None, str | None], dict[str, Any]] = {}

    def close(self) -> None:
        with self._lock:
            self._catalog.close()
        with self._readers_lock:
            for reader in self._readers:
                reader.close()
            self._readers.clear()

    def _reader(self) -> Catalog:
        found: Catalog | None = getattr(self._local, "catalog", None)
        if found is None:
            found = Catalog(self.catalog_path, readonly=True)
            self._local.catalog = found
            with self._readers_lock:
                self._readers.append(found)
        return found

    # -- съёмки --

    def shoot(self, shoot_id: str) -> Shoot:
        with self._lock:
            shoot = self._catalog.shoot_by_id(ShootId(shoot_id))
        if shoot is None:
            raise NotFound(tr("нет съёмки {id}", id=shoot_id))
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
                key = f"library:{shoot.id}:"
                cover = self._catalog.setting(key + "cover")
                pinned = self._catalog.setting(key + "pinned") == "1"
                archived = self._catalog.setting(key + "archived") == "1"
                unavailable = self._catalog.fetch_one(
                    "SELECT count(*) FROM unavailable WHERE shoot_id=?", (shoot.id,)
                )
                done = self._catalog.shoot_statuses(
                    shoot.id, [(role, self._fp[role]) for role in STATUS_ROLES]
                )
            times = [t for i in items if (t := i.record.capture.captured_at) is not None]
            camera_clock = partial(datetime.replace, tzinfo=None)  # пояс есть не у всех кадров
            out.append(
                {
                    "id": shoot.id,
                    "name": shoot.name,
                    "kind": shoot.kind.value,
                    "root": str(shoot.root),
                    "rootExists": shoot.root.is_dir(),
                    "unavailable": unavailable[0] if unavailable else 0,
                    "photos": len(items),
                    "first": min(times, key=camera_clock).isoformat() if times else None,
                    "last": max(times, key=camera_clock).isoformat() if times else None,
                    "analyzed": {
                        role: sum(a.status == "ok" for a in arts.values())
                        for role, arts in done.items()
                    },
                    "errors": sum(
                        a.status == "error" for arts in done.values() for a in arts.values()
                    ),
                    "picks": sum(flag_of(d) == "pick" for d in decisions.values()),
                    "rejects": sum(flag_of(d) == "reject" for d in decisions.values()),
                    "rated": sum(d.rating > 0 for d in decisions.values()),
                    "pinned": pinned,
                    "archived": archived,
                    "cover": cover
                    if cover and any(i.record.id == cover for i in items)
                    else items[len(items) // 2].record.id
                    if items
                    else None,
                    "samples": [
                        items[k * len(items) // min(5, len(items))].record.id
                        for k in range(min(5, len(items)))
                    ],
                    "assessment": self.assessment(shoot.id),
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
        ranked = self._ranking(shoot.id)
        names = self.client_names(shoot)
        photos = []
        for item in items:
            pid = item.record.id
            d = decisions.get(pid, Decision())
            st = {role: statuses[role].get(pid) for role in DISPLAY_ROLES}
            photos.append(
                {
                    **self._base(item, names.get(pid)),
                    **decision_json(d),
                    "analysis": _analysis_state([st[r] for r in STATUS_ROLES]),
                    "series": None if series is None else series.index.get(pid),
                    "verdict": None if ranked is None else verdict_summary(ranked.get(pid)),
                    **self._summary(pid, st["focus"], st["faces"]),
                }
            )
        return {
            "shoot": {
                "id": shoot.id,
                "name": shoot.name,
                "kind": shoot.kind.value,
                "root": str(shoot.root),
                "revision": shoot.revision,
            },
            "photos": photos,
            "series": None if series is None else series.json(),
            "ranking": None
            if ranked is None
            else {"model": ranked.model, "disputed": ranked.disputed},
            "assessment": "ok" if ranked is not None else self.assessment(shoot.id),
            "thresholds": {
                "eyeClosedOpenness": RULES.eye_closed_openness,
                "eyeClosedAperture": RULES.eye_closed_aperture,
                "eyeMinFace": RULES.eye_min_face,
                "eyeProfileYaw": RULES.eye_profile_yaw,
                "motionRatio": RULES.motion_ratio,
            },
        }

    def client_names(self, shoot: Shoot) -> dict[PhotoId, str]:
        """Пути кадров загруженной съёмки у клиента (первый по алфавиту файл primary): адрес
        объекта в хранилище человеку ничего не говорит."""
        if shoot.kind is ShootKind.PATH:
            return {}
        with self._lock:
            rows = self._catalog.fetch(
                "SELECT photo_id, min(client_path) AS path FROM client_files"
                " WHERE shoot_id = ? AND role = 'primary' GROUP BY photo_id",
                (shoot.id,),
            )
        names: dict[PhotoId, str] = {}
        taken: set[str] = set()
        # пути с разных устройств совпадают («DCIM/100/IMG_0001.JPG» у двух телефонов), а
        # страница различает кадры по пути — повтор получает « (2)», как при экспорте
        for r in sorted(rows, key=lambda r: (r["path"], r["photo_id"])):
            name = r["path"]
            stem, dot, suffix = name.rpartition(".")
            n = 2
            while name in taken:
                name = f"{stem} ({n}).{suffix}" if dot else f"{r['path']} ({n})"
                n += 1
            taken.add(name)
            names[PhotoId(r["photo_id"])] = name
        return names

    @staticmethod
    def _base(item: Item, name: str | None = None) -> dict[str, Any]:
        rec = item.record
        c = rec.capture
        return {
            "path": name or item.location.rel_path,
            "id": rec.id,
            "w": rec.size.width,
            "h": rec.size.height,
            "time": c.captured_at.isoformat() if c.captured_at else None,
            "ts": capture_sort_key(c),
            "camera": camera_text(c),
            "exposure": exposure_text(c),
            "bytes": rec.byte_size,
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
                states = [findings.face_eyes_state(face, RULES) for face in f.items]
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

    def assessment(self, shoot_id: ShootId) -> Assessment:
        """Оценка съёмки: ok — посчитана этой версией конвейера; stale — устарела (новая
        версия оценки или серий), но все результаты кадров на месте — пересчёт без моделей,
        секунды; analysis — для оценки нужен анализ кадров; error — оценка упала; none —
        оценивать нечего (нет кадров или оценки в конвейере)."""
        if self._ranking_fp is None:
            return "none"
        stages = [s for s in self.display.closure(["ranking"]) if isinstance(s, PhotoStage)]
        with self._lock:
            own = self._catalog.artifact_statuses(
                "ranking", self._ranking_fp, [shoot_scope(shoot_id)]
            )
            if own:
                return "ok" if "ok" in own.values() else "error"
            photos = [
                PhotoId(r["photo_id"])
                for r in self._catalog.fetch(
                    "SELECT DISTINCT photo_id FROM photo_locations WHERE shoot_id = ?", (shoot_id,)
                )
            ]
            done = self._catalog.shoot_statuses(
                shoot_id,
                [(s.provides.name, self.display.fingerprint(s.provides.name)) for s in stages],
            )
        if not photos:
            return "none"
        for pid in photos:
            # как исполнитель: роль, вход которой упал, не считается и не ждёт
            state: dict[str, str] = {}
            for s in stages:
                name = s.provides.name
                if any(state.get(d.name) in ("error", "blocked") for d in s.requires):
                    state[name] = "blocked"
                    continue
                have = done[name].get(pid)
                if have is None:
                    return "analysis"
                state[name] = have.status
        return "stale"

    def _series(self, shoot_id: ShootId) -> SeriesView | None:
        """Серии по сходству: номер серии каждого кадра и описание серий; None — серий нет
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
        stage = self.display.stage("series")
        settings = getattr(stage, "settings", SeriesParams())
        ss = decode(SeriesSet, a.payload)
        cameras = None
        if ss.clock:
            with self._lock:
                rows = self._catalog.shoot_photos(shoot_id)
            cameras = {rec.id: rec.capture.camera.key for _, rec in rows}
        value = SeriesView.of(ss, settings, cameras)
        self._series_cache[shoot_id] = (a.created_at, value)
        return value

    def _ranking(self, shoot_id: ShootId) -> Ranked | None:
        """Оценки кадров по сериям с выбором модели VLM среди равноценных (analysis.vlm.apply);
        None — ранжирования нет (не считалось или нет моделей). Кэш — по времени записи и
        ответам модели: пересчёт и новый выбор видны сразу."""
        if self._ranking_fp is None:
            return None
        with self._lock:
            a = self._catalog.artifact(shoot_scope(shoot_id), "ranking", self._ranking_fp)
            choices = self._catalog.vlm_choices(shoot_id) if a is not None else []
        if a is None or a.status != "ok" or a.payload is None:
            return None
        stamp = (a.created_at, tuple((c.key, c.model, c.best) for c in choices))
        cached = self._ranking_cache.get(shoot_id)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        value = Ranked.of(vlm.apply(decode(ShootRanking, a.payload), choices))
        self._ranking_cache[shoot_id] = (stamp, value)
        return value

    def _load[T](self, pid: PhotoId, role: str, tp: type[T]) -> T | None:
        with self._lock:
            a = self._catalog.artifact(photo_scope(pid), role, self._fp[role])
        if a is None or a.payload is None:
            return None
        return decode(tp, a.payload)

    # -- один кадр --

    def item(self, shoot_id: str, photo_id: str) -> Item:
        """Кадр съёмки по photo_id; у побайтных копий — первый по пути файл."""
        shoot = self.shoot(shoot_id)
        with self._lock:
            found = self._catalog.shoot_photo_by_id(shoot.id, PhotoId(photo_id))
        if found is None:
            raise NotFound(tr("в съёмке нет кадра {id}", id=repr(photo_id)))
        loc, rec = found
        return Item(loc, rec, shoot.root / loc.rel_path)

    def display_path(self, shoot: Shoot, item: Item) -> str:
        """Путь, понятный человеку: у папки — файл на диске; у загруженной съёмки — путь у
        клиента (адрес объекта в хранилище ничего не говорит)."""
        if shoot.kind is ShootKind.PATH:
            return str(item.path)
        with self._lock:
            row = self._catalog.fetch_one(
                "SELECT client_path FROM client_files WHERE shoot_id = ? AND photo_id = ?"
                " AND role = 'primary' ORDER BY client_path LIMIT 1",
                (shoot.id, item.record.id),
            )
        return str(row["client_path"]) if row is not None else item.location.rel_path

    def export_files(
        self,
        shoot: Shoot,
        items: Sequence[Item],
        *,
        device_id: str | None = None,
        flat: bool = False,
    ) -> list[ExportFile]:
        """Что и под какими именами копировать. Папка — те же относительные пути. Загруженная
        съёмка — пути у клиента (сначала устройства, которое просит, затем любого), без
        «..» и корня; совпавшие имена разных кадров получают « (2)», « (3)»… flat — всё в одну
        папку (flatten)."""
        files = self._export_files(shoot, items, device_id)
        return flatten(files) if flat else files

    def export_photos(
        self,
        chosen: Mapping[str, Sequence[str]],
        *,
        device_id: str | None = None,
        flat: bool = False,
    ) -> PhotoExport:
        """Выборка из Атласа: кадры любых съёмок (съёмка → её кадры). Кадры одной съёмки —
        как в export_files; из нескольких — каждая в своей папке по имени съёмки (совпавшие
        имена — « (2)»…). flat — всё в одну папку. Кадров, которых в съёмке больше нет, — в
        gone: выборка живёт на устройстве и может пережить удаление."""
        shoots = [self.shoot(sid) for sid, ids in chosen.items() if ids]
        many = len(shoots) > 1
        folders: set[str] = set()
        files: list[ExportFile] = []
        gone = 0
        found: list[tuple[str, str, int]] = []
        for shoot in shoots:
            wanted = set(chosen[shoot.id])
            items = [i for i in self.items(shoot) if i.record.id in wanted]
            gone += len(wanted) - len(items)
            found.append((shoot.id, shoot.name, len(items)))
            part = self._export_files(shoot, items, device_id)
            if many:
                folder = _unique(safe_relative(shoot.name).replace("/", " ") or shoot.id, folders)
                part = [ExportFile(f.source, f"{folder}/{f.name}", f.content) for f in part]
            files += part
        return PhotoExport(
            files=flatten(files) if flat else files,
            roots=[s.root for s in shoots],
            photos=sum(n for _, _, n in found),
            gone=gone,
            shoots=found,
        )

    def _export_files(
        self, shoot: Shoot, items: Sequence[Item], device_id: str | None
    ) -> list[ExportFile]:
        with self._lock:
            rows = self._catalog.fetch(
                "SELECT photo_id, device_id, client_path, content_id, role FROM client_files"
                " WHERE shoot_id = ? AND role IN ('primary', 'raw') ORDER BY client_path",
                (shoot.id,),
            )
        selected = {i.record.id for i in items}
        rows = [r for r in rows if r["photo_id"] in selected]
        if shoot.kind is ShootKind.PATH:
            return [ExportFile(i.path, i.location.rel_path, i.record.id) for i in items] + [
                ExportFile(shoot.root / r["client_path"], r["client_path"], r["content_id"] or None)
                for r in rows
                if r["role"] == "raw" and r["device_id"] == "local"
            ]
        # По одному имени для основного кадра и каждого RAW-спутника; своё устройство
        # имеет приоритет. Превью RAW не является оригиналом и не получает расширение RAW.
        preferred: dict[tuple[str, str, str], Any] = {}
        for row in rows:
            key = (row["photo_id"], row["role"], row["content_id"] if row["role"] == "raw" else "")
            old = preferred.get(key)
            if old is None or (row["device_id"] == device_id and old["device_id"] != device_id):
                preferred[key] = row
        raw_by_photo: dict[str, list[Any]] = {}
        for (pid, role, _), raw in preferred.items():
            if role == "raw":
                raw_by_photo.setdefault(pid, []).append(raw)
        taken: set[str] = set()
        out = []

        def add(source: Path, name: str, content: str) -> None:
            stem, dot, suffix = name.rpartition(".")
            if not dot:
                stem, suffix = name, ""
            n = 2
            while name.casefold() in taken:
                name = f"{stem} ({n}).{suffix}" if suffix else f"{stem} ({n})"
                n += 1
            taken.add(name.casefold())
            out.append(ExportFile(source, name, content))

        for item in items:
            primary = preferred.get((item.record.id, "primary", ""))
            content = primary["content_id"] if primary else item.path.name
            ext = ".png" if item.record.format.value == "png" else ".jpg"
            name = (
                safe_relative(primary["client_path"] if primary else "") or f"{item.record.id}{ext}"
            )
            add(shoot.root / object_relative(content), name, content)
            for raw in raw_by_photo.get(item.record.id, []):
                content = raw["content_id"]
                name = safe_relative(raw["client_path"]) or f"{content}.raw"
                add(shoot.root / object_relative(content), name, content)
        return out

    def photo(self, shoot_id: str, photo_id: str) -> dict[str, Any]:
        item = self.item(shoot_id, photo_id)
        pid = item.record.id
        name = self.client_names(self.shoot(shoot_id)).get(pid)
        with self._lock:
            decision = self._catalog.decisions(ShootId(shoot_id)).get(pid, Decision())
            stored = {
                r: self._catalog.artifact(photo_scope(pid), r, self._fp[r]) for r in DISPLAY_ROLES
            }
            exposure_artifact = (
                None
                if self._exposure_fp is None
                else self._catalog.artifact(photo_scope(pid), "exposure", self._exposure_fp)
            )
        roles = {
            r: None if a is None else {"status": a.status, "error": a.error}
            for r, a in stored.items()
        }
        out: dict[str, Any] = {
            **self._base(item, name),
            **decision_json(decision),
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
        exposure = self._decoded(exposure_artifact, ExposureReport)
        out["exposure"] = None if exposure is None else exposure_json(exposure)
        ranked = self._ranking(ShootId(shoot_id))
        out["verdict"] = None if ranked is None else verdict_json(ranked.get(pid))
        return out

    @staticmethod
    def _decoded[T](a: Any, tp: type[T]) -> T | None:
        return None if a is None or a.payload is None else decode(tp, a.payload)

    def heatmap_png(self, photo_id: str, measure: Literal["log_ratio", "edge_sigma"]) -> bytes:
        m = self._load(PhotoId(photo_id), "sharpness_map", SharpnessMap)
        if m is None:
            raise NotFound(tr("карты резкости для кадра нет"))
        buf = io.BytesIO()
        Image.fromarray(tile_rgba(m, measure), "RGBA").save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    def source(self, photo_id: str) -> tuple[PhotoRecord, Path]:
        """Запись и существующий файл фотографии — из любой съёмки, где она есть."""
        pid = PhotoId(photo_id)
        reader = self._reader()
        record = reader.photo(pid)
        paths = reader.fetch(
            "SELECT s.root, l.rel_path, l.byte_size, l.mtime_ns FROM photo_locations AS l"
            " JOIN shoots AS s ON s.id = l.shoot_id WHERE l.photo_id = ?"
            " ORDER BY s.created_at, l.rel_path",
            (pid,),
        )
        if record is None:
            raise NotFound(tr("нет такой фотографии"))
        changed = False
        for row in paths:
            path = Path(row["root"]) / row["rel_path"]
            try:
                stat = path.stat()
            except OSError:
                continue
            if (stat.st_size, stat.st_mtime_ns) != (row["byte_size"], row["mtime_ns"]):
                changed = True
                continue
            return record, path
        if changed:
            raise NotFound(tr("исходный файл изменился: запустите проверку новых файлов съёмки"))
        raise NotFound(tr("файл не найден: съёмку переместили или удалили?"))

    # -- решения --

    def read_decisions(self, keys: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
        """Только нужные пользовательские решения, без декодирования результатов анализа."""
        out = []
        grouped: dict[str, list[str]] = {}
        for key in keys:
            grouped.setdefault(key["shoot_id"], []).append(key["photo_id"])
        with self._lock:
            for sid, ids in grouped.items():
                shoot = self.shoot(sid)
                current = self._catalog.decisions(shoot.id)
                members = {
                    r[0]
                    for r in self._catalog.fetch(
                        "SELECT DISTINCT photo_id FROM photo_locations WHERE shoot_id = ?",
                        (sid,),
                    )
                }
                for photo_id in ids:
                    pid = PhotoId(photo_id)
                    if pid not in members:
                        raise NotFound(tr("в съёмке нет кадра {id}", id=repr(pid)))
                    out.append(
                        {
                            "shoot_id": sid,
                            "photo_id": pid,
                            **decision_json(current.get(pid, Decision())),
                        }
                    )
        return out

    def set_decisions(
        self,
        shoot_id: str,
        changes: Sequence[Mapping[str, Any]],
        *,
        device_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """changes: [{photo_id, choice?, rating?, color?}] — чего нет в изменении, берётся из
        текущего решения; choice: null — снять выбор."""
        result = self.patch_decisions(
            [{**c, "shoot_id": shoot_id} for c in changes],
            device_id=device_id,
        )
        return [{k: v for k, v in item.items() if k != "shoot_id"} for item in result["items"]]

    # -- несогласия с оценкой --

    def feedback(self, shoot_id: str) -> list[dict[str, Any]]:
        shoot = self.shoot(shoot_id)
        with self._lock:
            return [feedback_json(f) for f in self._catalog.feedback(shoot.id)]

    def add_feedback(
        self,
        shoot_id: str,
        kind: Disagreement,
        photo: str,
        other: str | None,
        *,
        device_id: str | None = None,
    ) -> dict[str, Any]:
        """Несогласие с нынешней оценкой съёмки; оценки нет — NoAssessment: не с чем спорить."""
        shoot = self.shoot(shoot_id)
        ranked = self._ranking(shoot.id)
        if ranked is None:
            raise NoAssessment(tr("оценки съёмки нет: несогласие не с чем сравнить"))
        with self._lock:
            try:
                f = self._catalog.add_feedback(
                    shoot.id,
                    kind,
                    PhotoId(photo),
                    None if other is None else PhotoId(other),
                    ranked.model,
                    device_id=device_id,
                )
            except KeyError as e:
                raise NotFound(e.args[0]) from e
        return feedback_json(f)

    def remove_feedback(self, shoot_id: str, feedback_id: int) -> None:
        shoot = self.shoot(shoot_id)
        with self._lock:
            if not self._catalog.remove_feedback(shoot.id, feedback_id):
                raise NotFound(tr("нет несогласия {id}", id=feedback_id))

    def patch_decisions(
        self,
        changes: Sequence[Mapping[str, Any]],
        *,
        device_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            for sid in {str(c["shoot_id"]) for c in changes}:
                self.shoot(sid)
            try:
                updated, revisions = self._catalog.patch_decisions(changes, device_id=device_id)
            except KeyError as e:
                raise NotFound(e.args[0]) from e
        return {
            "items": [
                {"shoot_id": sid, "photo_id": pid, **decision_json(d)} for sid, pid, d in updated
            ],
            "revisions": revisions,
        }

    # -- экспорт --

    def selection(self, shoot_id: str, which: Which, min_rating: int = 1) -> list[Item]:
        shoot = self.shoot(shoot_id)
        with self._lock:
            decisions = self._catalog.decisions(shoot.id)

        def chosen(d: Decision) -> bool:
            match which:
                case "picks":
                    return flag_of(d) == "pick"
                case "not_rejected":
                    return flag_of(d) != "reject"
                case "rated":
                    return d.rating >= max(1, min(min_rating, MAX_RATING))

        return [i for i in self.items(shoot) if chosen(decisions.get(i.record.id, Decision()))]


def _analysis_state(arts: Iterable[Any]) -> Literal["none", "partial", "done", "error"]:
    statuses = [None if a is None else a.status for a in arts]
    if any(s == "error" for s in statuses):
        return "error"
    if all(s == "ok" for s in statuses):
        return "done"
    return "none" if all(s is None for s in statuses) else "partial"


@dataclass(frozen=True, slots=True)
class ExportFile:
    source: Path
    name: str  # путь в папке назначения: относительный, через «/», без «..»
    content: str | None  # None — RAW-спутник; хэш вычисляется при копировании


@dataclass(frozen=True, slots=True)
class PhotoExport:
    files: list[ExportFile]
    roots: list[Path]  # папки съёмок: копировать внутрь них нельзя
    photos: int  # кадров найдено
    gone: int  # кадров выборки, которых в съёмках больше нет
    shoots: list[tuple[str, str, int]]  # (съёмка, имя, кадров найдено)


def _unique(name: str, taken: set[str]) -> str:
    new, n = name, 2
    while new.casefold() in taken:
        new = f"{name} ({n})"
        n += 1
    taken.add(new.casefold())
    return new


def flatten(files: Sequence[ExportFile]) -> list[ExportFile]:
    """Всё в одну папку: имя без подпапок. Совпавшие имена из разных подпапок получают
    « (2)», « (3)»…; RAW-спутник и его JPEG (одна подпапка, одно имя без расширения) —
    один и тот же номер, чтобы пара осталась парой."""
    stems: dict[tuple[str, str], str] = {}  # (подпапка, имя без расширения) → новое имя
    taken: set[str] = set()
    out = []
    for f in files:
        folder, _, base = f.name.rpartition("/")
        stem, dot, suffix = base.rpartition(".")
        if not dot:
            stem, suffix = base, ""
        key = (folder.casefold(), stem.casefold())
        if key not in stems:
            stems[key] = _unique(stem, taken)
        name = f"{stems[key]}.{suffix}" if suffix else stems[key]
        out.append(ExportFile(f.source, name, f.content))
    return out


_WINDOWS_RESERVED = re.compile(r'[<>:"|?*\x00-\x1f\x7f]')


def safe_relative(client_path: str) -> str:
    """Путь клиента → безопасный относительный путь в папке экспорта: без корня, диска,
    «.», «..» и знаков, которые не примет Windows. Путь приходит из сети — из него
    нельзя позволить выйти за папку назначения."""
    parts = [p for p in re.split(r"[\\/]+", client_path) if p not in ("", ".", "..")]
    if parts and re.fullmatch(r"[A-Za-z]:", parts[0]):
        parts = parts[1:]
    clean = [_WINDOWS_RESERVED.sub("_", p).rstrip(" .") or "_" for p in parts]
    reserved = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)", re.IGNORECASE)
    return "/".join(f"_{p}" if reserved.match(p) else p for p in clean)


@dataclass(slots=True)
class CopyReport:
    copied: int = 0
    same: int = 0  # такой файл уже лежит в папке назначения
    conflicts: list[str] | None = None  # там лежит другой файл с тем же именем — не тронут
    missing: list[str] | None = None  # исходного файла нет
    changed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return {
            "copied": self.copied,
            "same": self.same,
            "conflicts": self.conflicts or [],
            "missing": self.missing or [],
            "changed": self.changed,
            "errors": self.errors,
        }


def copy_selection(
    files: Sequence[ExportFile],
    shoot_root: Path | Sequence[Path],
    dest: Path,
    *,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] = lambda: False,
    recorded: Callable[[int, str], None] | None = None,
) -> CopyReport:
    """Скопировать файлы в dest под их именами. Ничего не перезаписывает: такой же файл (по
    содержимому) пропускается, другой с тем же именем — в conflicts. Копия пишется во
    временный файл и переименовывается: оборванное копирование не оставляет полфайла под
    настоящим именем."""
    dest = dest.expanduser().resolve()
    for root in [shoot_root] if isinstance(shoot_root, Path) else shoot_root:
        root = root.resolve()
        if dest == root or root in dest.parents:
            raise ValueError(tr("папка экспорта не может лежать внутри съёмки"))
    report = CopyReport(conflicts=[], missing=[])
    assert report.conflicts is not None and report.missing is not None
    for n, f in enumerate(files):
        if cancelled():
            break
        try:
            outcome = copy_verified(f.source, dest, f.name, f.content)
        except SourceChangedError:
            status = "changed"
            report.changed.append(f.name)
        except FileNotFoundError:
            status = "missing"
            report.missing.append(f.name)
        except OSError:
            status = "error"
            report.errors.append(f.name)
        else:
            status = outcome
            if outcome == "copied":
                report.copied += 1
            elif outcome == "same":
                report.same += 1
            else:
                report.conflicts.append(f.name)
        if recorded is not None:
            recorded(n, status)
        if progress is not None:
            progress(n + 1, len(files))
    return report
