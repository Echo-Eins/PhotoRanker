"""Проверка поиска людей на MS COCO val2017 (ROADMAP, п. 10): полнота по размеру и в толпе,
точность, точки позы. Снимков в репозитории нет: val2017 и аннотации — в
~/.cache/photoranker/datasets/coco (images.cocodataset.org), каталог анализа — в
~/.cache/photoranker/bench/coco/lib.db.

    photoranker --library ~/.cache/photoranker/bench/coco/lib.db \\
        ingest ~/.cache/photoranker/datasets/coco/val2017 --shoot coco-val2017
    photoranker --library ~/.cache/photoranker/bench/coco/lib.db \\
        analyze coco-val2017 --role subjects --device cuda
    .venv/bin/python tools/coco_bench.py

Сопоставление — как у COCO: по убыванию уверенности, IoU рамок ≥ 0,5; рамки «толпа»
(iscrowd) не нужно находить, а детекции на них не считаются лишними. Размер человека —
площадь его маски в COCO: малые < 32², крупные > 96². Лишние детекции — не обязательно
ошибки: мелких людей и отражения COCO размечает не всегда.

YOLO26 учился на COCO train2017, поэтому это проверка нашего слияния масштабов (640 и
1280), сборки объектов и порогов, а не обобщения модели на новые снимки.
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from photoranker.domain.geometry import Box
from photoranker.domain.subjects import (
    COCO17,
    Detections,
    Keypoints,
    SubjectCategory,
    Subjects,
)
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import DETECTIONS, SUBJECTS, Role
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode

HOME = Path.home() / ".cache" / "photoranker"
# Стандартные σ точек COCO (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles).
SIGMAS = np.array(
    [.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]
) / 10  # fmt: skip
SHOULDERS = (5, 6)
SIZES = (("малые", 0, 32**2), ("средние", 32**2, 96**2), ("крупные", 96**2, float("inf")))
CROWDS = (("1", 1, 2), ("2–5", 2, 6), ("6–10", 6, 11), ("11+", 11, float("inf")))


@dataclass(frozen=True)
class Truth:
    box: Box
    area: float
    crowd: bool
    keypoints: np.ndarray  # (17, 3): x, y, видимость 0/1/2


@dataclass(frozen=True)
class Found:
    box: Box
    score: float
    keypoints: np.ndarray | None  # (17, 3): x, y, уверенность — в порядке COCO


def iou(a: Box, b: Box) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (a.area + b.area - inter)


def inside(a: Box, crowd: Box) -> float:
    """Доля рамки a внутри области толпы (так COCO считает IoU с iscrowd)."""
    w = min(a.x1, crowd.x1) - max(a.x0, crowd.x0)
    h = min(a.y1, crowd.y1) - max(a.y0, crowd.y0)
    return 0.0 if w <= 0 or h <= 0 else w * h / a.area


def load_truth(path: Path) -> tuple[dict[str, list[Truth]], dict[str, tuple[int, int]]]:
    data = json.loads(path.read_text())
    names = {im["id"]: im["file_name"] for im in data["images"]}
    sizes = {im["file_name"]: (im["width"], im["height"]) for im in data["images"]}
    out: dict[str, list[Truth]] = {name: [] for name in names.values()}
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        if w < 1 or h < 1:
            continue
        kp = np.asarray(a["keypoints"], np.float64).reshape(17, 3)
        out[names[a["image_id"]]].append(
            Truth(Box(x, y, x + w, y + h), a["area"], bool(a["iscrowd"]), kp)
        )
    return out, sizes


def to_coco(kp: Keypoints | None) -> np.ndarray | None:
    if kp is None or kp.schema != COCO17:  # после чтения из каталога — равная копия схемы
        return None
    return np.concatenate([kp.xy, kp.confidence[:, None]], axis=1).astype(np.float64)


def people_from_subjects(s: Subjects) -> list[Found]:
    return [
        Found(x.box, x.score, to_coco(x.keypoints))
        for x in s.items
        if x.category is SubjectCategory.PERSON
    ]


def people_from_detections(d: Detections) -> list[Found]:
    return [Found(x.box, x.score, None) for x in d.items if x.label == "person"]


@dataclass
class Tally:
    truth: Counter[str]
    hit: Counter[str]
    found: int = 0
    extra: int = 0
    oks: list[float] | None = None
    shoulders: list[float] | None = None


def match(truth: Sequence[Truth], found: Sequence[Found]) -> tuple[dict[int, int], int]:
    """Жадно по уверенности: {номер истинного: номер найденного}, число лишних."""
    real = [i for i, t in enumerate(truth) if not t.crowd]
    crowds = [t.box for t in truth if t.crowd]
    taken: dict[int, int] = {}
    extra = 0
    for j in sorted(range(len(found)), key=lambda j: -found[j].score):
        best, best_iou = None, 0.5
        for i in real:
            if i in taken:
                continue
            v = iou(truth[i].box, found[j].box)
            if v >= best_iou:
                best, best_iou = i, v
        if best is not None:
            taken[best] = j
        elif not any(inside(found[j].box, c) >= 0.5 for c in crowds):
            extra += 1
    return taken, extra


def keypoint_similarity(t: Truth, f: Found) -> np.ndarray | None:
    """OKS по каждой видимой размеченной точке (COCO: exp(−d²/2s²k²), s² — площадь)."""
    if f.keypoints is None:
        return None
    visible = t.keypoints[:, 2] > 0
    if not visible.any() or t.area <= 0:
        return None
    d2 = ((f.keypoints[:, :2] - t.keypoints[:, :2]) ** 2).sum(axis=1)
    ks = np.exp(-d2 / (2 * t.area * (2 * SIGMAS) ** 2))
    return np.where(visible, ks, np.nan)


def bucket(value: float, table: Sequence[tuple[str, float, float]]) -> str:
    return next(name for name, lo, hi in table if lo <= value < hi)


def evaluate(
    truth: dict[str, list[Truth]],
    results: dict[str, list[Found]],
    keypoints: bool,
) -> tuple[Tally, Tally]:
    by_size = Tally(Counter(), Counter(), oks=[], shoulders=[])
    by_crowd = Tally(Counter(), Counter())
    for name, found in results.items():
        people = truth[name]
        real = [t for t in people if not t.crowd]
        taken, extra = match(people, found)
        by_size.found += len(found)
        by_size.extra += extra
        crowd = bucket(len(real), CROWDS) if real else None
        for i, t in enumerate(people):
            if t.crowd:
                continue
            size = bucket(t.area, SIZES)
            by_size.truth[size] += 1
            assert crowd is not None
            by_crowd.truth[crowd] += 1
            if i in taken:
                by_size.hit[size] += 1
                by_crowd.hit[crowd] += 1
                if keypoints and (ks := keypoint_similarity(t, found[taken[i]])) is not None:
                    assert by_size.oks is not None and by_size.shoulders is not None
                    if t.keypoints[:, 2].astype(bool).sum() >= 5:  # как у COCO: не по 1–2 точкам
                        by_size.oks.append(float(np.nanmean(ks)))
                    by_size.shoulders.extend(float(ks[k]) for k in SHOULDERS if not np.isnan(ks[k]))
    return by_size, by_crowd


def report(title: str, by_size: Tally, by_crowd: Tally) -> None:
    def line(label: str, hit: int, total: int) -> str:
        return f"  {label:<10} {hit:>5} / {total:<5} {hit / max(total, 1):6.1%}"

    print(title)
    total, hit = sum(by_size.truth.values()), sum(by_size.hit.values())
    print(line("все", hit, total))
    for name, _, _ in SIZES:
        print(line(name, by_size.hit[name], by_size.truth[name]))
    print("  по числу людей в кадре:")
    for name, _, _ in CROWDS:
        print(line(name, by_crowd.hit[name], by_crowd.truth[name]))
    precision = 1 - by_size.extra / max(by_size.found, 1)
    print(f"  найдено {by_size.found}, лишних {by_size.extra}: точность {precision:.1%}")
    if by_size.oks:
        oks = np.asarray(by_size.oks)
        sh = np.asarray(by_size.shoulders)
        print(
            f"  точки (людей ≥ 5 размеченных точек: {len(oks)}): OKS медиана {np.median(oks):.3f},"
            f" ≥ 0,5 — {np.mean(oks >= 0.5):.1%}, ≥ 0,75 — {np.mean(oks >= 0.75):.1%}"
        )
        print(
            f"  плечи ({len(sh)}): сходство медиана {np.median(sh):.3f},"
            f" ≥ 0,5 — {np.mean(sh >= 0.5):.1%}"
        )


def load_role[T](catalog: Catalog, pipeline: Pipeline, role: Role[T], photo: object) -> T | None:
    stored = catalog.artifact(photo_scope(photo), role.name, pipeline.fingerprint(role))  # type: ignore[arg-type]
    if stored is None or stored.payload is None:
        return None
    value: T = decode(role.output, stored.payload)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--library", type=Path, default=HOME / "bench" / "coco" / "lib.db")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=HOME / "datasets" / "coco" / "annotations" / "person_keypoints_val2017.json",
    )
    parser.add_argument("--shoot", default="coco-val2017")
    parser.add_argument("--misses", type=int, default=0, help="показать столько пропусков")
    args = parser.parse_args()

    truth, sizes = load_truth(args.annotations)
    pipeline = default_pipeline()
    subjects: dict[str, list[Found]] = {}
    detections: dict[str, list[Found]] = {}
    rotated = 0
    with Catalog(args.library) as catalog:
        (shoot,) = [s for s in catalog.shoots() if s.name == args.shoot]
        for loc, rec in catalog.shoot_photos(shoot.id):
            name = loc.rel_path
            if (rec.size.width, rec.size.height) != sizes[name]:
                rotated += 1  # EXIF-поворот: разметка COCO — в сыром кадре
                continue
            s = load_role(catalog, pipeline, SUBJECTS, rec.id)
            d = load_role(catalog, pipeline, DETECTIONS, rec.id)
            if d is not None:
                detections[name] = people_from_detections(d)
            if s is not None:
                subjects[name] = people_from_subjects(s)
    print(
        f"кадров: детекции {len(detections)}, объекты {len(subjects)}; повёрнутых по EXIF {rotated}"
    )
    report("Детектор (слияние 640 и 1280), люди:", *evaluate(truth, detections, False))
    report("Объекты кадра (детекция + поза + лица), люди:", *evaluate(truth, subjects, True))

    if args.misses:
        shown = 0
        by_reason: defaultdict[str, int] = defaultdict(int)
        for name, found in sorted(subjects.items()):
            taken, _ = match(truth[name], found)
            for i, t in enumerate(truth[name]):
                if t.crowd or i in taken or t.area < 32**2:
                    continue
                by_reason[bucket(t.area, SIZES)] += 1
                if shown < args.misses:
                    b = t.box
                    print(f"  пропуск {name} ({b.x0:.0f},{b.y0:.0f},{b.x1:.0f},{b.y1:.0f})")
                    shown += 1
        print("  пропусков средних и крупных:", dict(by_reason))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
