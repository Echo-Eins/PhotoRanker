"""Бенчмарк серий: съёмки с Wikimedia Commons, размеченные по docs/LABELING.md (раздел 4).

Определение съёмки — bench/series/<имя>.json: файлы Commons по времени съёмки, номер серии
у каждого кадра, автор и лицензия. Самих снимков в репозитории нет: превью 500 px
скачиваются в ~/.cache/photoranker/bench/<имя>/frames (или $PHOTORANKER_BENCH_DIR).

    .venv/bin/python tools/series_bench.py init ИМЯ --prefix "2017-06-07 Der Parthenon"
    .venv/bin/python tools/series_bench.py fetch bench/series/*.json
    .venv/bin/python tools/series_bench.py sheets bench/series/ИМЯ.json   # листы для разметки
    .venv/bin/python tools/series_bench.py eval bench/series/*.json [--weights dinov2-base]

init пишет заготовку с "series": null у каждого кадра — номера ставит разметчик. eval
считает то, что нужно сериям, настоящим конвейером (превью импортируются в каталог
бенчмарка bench.db, Runner берёт готовое из кэша по отпечаткам) и печатает Pairwise F1
разбивки analysis.series: параметры по умолчанию, лучшие по сетке и перенос параметров с
одной съёмки на другие.
Сеть нужна только init и fetch; на частые запросы Commons отвечает 429 — ждём Retry-After.
"""

import argparse
import http.client
import itertools
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from photoranker.analysis.people import align, composition_changed, frame_people
from photoranker.analysis.series import Frame, SeriesParams, find_series, same_orientation
from photoranker.domain.geometry import Size
from photoranker.domain.photo import PhotoId
from photoranker.domain.series import Embedding
from photoranker.domain.subjects import Subjects
from photoranker.eval.metrics import pairwise_scores
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime, default_models_dir
from photoranker.pipeline.pipeline import AnyStage, Pipeline
from photoranker.pipeline.roles import EMBEDDING, SUBJECTS, Role
from photoranker.pipeline.runner import Runner
from photoranker.stages.animals import AnimalStage
from photoranker.stages.detection import YoloDetectionStage
from photoranker.stages.embedding import EmbeddingStage
from photoranker.stages.faces import FaceDetectionStage, FaceStage
from photoranker.stages.pose import YoloPoseStage
from photoranker.stages.subjects import SubjectsStage
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "PhotoRankerBench/0.1 (series benchmark, local research; python-urllib)"}
THUMB_WIDTH = 500  # стандартная ширина превью Commons: берётся из кэша, а не считается заново


def bench_dir() -> Path:
    env = os.environ.get("PHOTORANKER_BENCH_DIR")
    return Path(env) if env else Path.home() / ".cache" / "photoranker" / "bench"


# ---- сеть ---------------------------------------------------------------------------------


def get(url: str, *, attempts: int = 8) -> bytes:
    """GET с паузой по Retry-After на 429 и повтором при обрывах сети."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=60) as response:
                data: bytes = response.read()
                return data
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                raise
            wait = min(120, int(e.headers.get("Retry-After") or 10) + 1)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
            # HTTPException — и обрыв посреди передачи (IncompleteRead): загрузка оригиналов
            # 2026-10-09 падала на нём целиком
            wait = min(60, 5 * 2**attempt)
        print(f"  повтор через {wait} с", file=sys.stderr)
        time.sleep(wait)
    raise SystemExit(f"не удалось скачать {url}")


def api(params: dict[str, Any]) -> dict[str, Any]:
    time.sleep(1.0)  # не чаще раза в секунду
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    result: dict[str, Any] = json.loads(get(f"{API}?{query}"))
    return result


def exif_time(metadata: list[dict[str, Any]] | None) -> str | None:
    """Время съёмки из EXIF оригинала с долями секунды: "2017-05-14T14:44:27.52"."""
    md = {m["name"]: m["value"] for m in metadata or []}
    raw = md.get("DateTimeOriginal")
    if not isinstance(raw, str):
        return None
    try:
        t = datetime.strptime(raw.strip(), "%Y:%m:%d %H:%M:%S").isoformat()
    except ValueError:
        return None
    sub = str(md.get("SubSecTimeOriginal") or "").strip()
    return f"{t}.{sub}" if sub.isdigit() else t


def image_infos(titles: Sequence[str]) -> dict[str, dict[str, Any]]:
    """imageinfo по названиям файлов (без «File:»): превью, размер, EXIF, лицензия."""
    out: dict[str, dict[str, Any]] = {}
    for i in range(0, len(titles), 50):
        chunk = titles[i : i + 50]
        r = api(
            {
                "action": "query",
                "titles": "|".join(f"File:{t}" for t in chunk),
                "prop": "imageinfo",
                "iiprop": "url|size|metadata|extmetadata",
                "iiurlwidth": THUMB_WIDTH,
                "iiextmetadatafilter": "LicenseShortName|Artist",
            }
        )
        for page in r["query"]["pages"]:
            if "imageinfo" in page:
                out[page["title"].removeprefix("File:")] = page["imageinfo"][0]
    return out


# ---- определение съёмки ----------------------------------------------------------------


@dataclass(frozen=True)
class Shoot:
    path: Path
    data: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.data["name"])

    @property
    def frames(self) -> list[dict[str, Any]]:
        frames: list[dict[str, Any]] = self.data["frames"]
        return frames

    @property
    def cache(self) -> Path:
        return bench_dir() / self.name

    @property
    def frames_dir(self) -> Path:
        """Только превью кадров: эту папку импортирует каталог бенчмарка как съёмку."""
        return self.cache / "frames"

    def thumb(self, frame: dict[str, Any]) -> Path:
        return self.frames_dir / thumb_name(frame)

    @property
    def originals_dir(self) -> Path:
        """Оригиналы в полном разрешении: на превью 500 px резкость не проверить — оно
        уменьшено и уже «резкое», а краёв на карте кадра единицы."""
        return self.cache / "originals"

    def original(self, frame: dict[str, Any]) -> Path:
        return self.originals_dir / thumb_name(frame)

    def labels(self) -> list[int]:
        series = [f.get("series") for f in self.frames]
        if any(not isinstance(s, int) for s in series):
            raise SystemExit(f"{self.path}: не у всех кадров стоит номер серии")
        return [int(s) for s in series if isinstance(s, int)]


def thumb_name(frame: dict[str, Any]) -> str:
    return re.sub(r"[^\w.-]+", "_", frame["file"])


def load_shoot(path: Path) -> Shoot:
    shoot = Shoot(path, json.loads(path.read_text(encoding="utf-8")))
    times = [f["time"] for f in shoot.frames]
    if times != sorted(times):
        raise SystemExit(f"{path}: кадры должны идти по времени съёмки")
    return shoot


def write_shoot(path: Path, data: dict[str, Any]) -> None:
    """JSON, где каждый кадр и каждое спорное место — одной строкой: файл удобно читать и
    сравнивать в git."""

    def value(v: Any) -> str:
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            return "[\n  " + ",\n  ".join(json.dumps(x, ensure_ascii=False) for x in v) + "\n ]"
        return json.dumps(v, ensure_ascii=False)

    body = ",\n".join(f" {json.dumps(k, ensure_ascii=False)}: {value(v)}" for k, v in data.items())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{\n" + body + "\n}\n", encoding="utf-8")


def seconds(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def cmd_init(args: argparse.Namespace) -> int:
    titles: list[str] = []
    params: dict[str, Any] = {
        "action": "query",
        "list": "allimages",
        "aiprefix": args.prefix,
        "ailimit": 500,
    }
    while True:
        r = api(params)
        titles += [im["name"].replace("_", " ") for im in r["query"]["allimages"]]
        if "continue" not in r:
            break
        params = {**params, **r["continue"]}
    infos = image_infos(titles)
    frames, untimed = [], []
    for title in titles:
        t = exif_time(infos.get(title, {}).get("metadata"))
        if t is None:
            untimed.append(title)
        else:
            frames.append({"file": title, "time": t, "series": None})
    frames.sort(key=lambda f: (f["time"], f["file"]))
    meta = next(iter(infos.values()), {}).get("extmetadata", {})
    out = {
        "name": args.name,
        "title": args.prefix,
        "author": re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip(),
        "license": meta.get("LicenseShortName", {}).get("value", ""),
        "source": "https://commons.wikimedia.org/w/index.php?"
        + urllib.parse.urlencode(
            {"title": "Special:PrefixIndex", "prefix": args.prefix, "namespace": 6}
        ),
        "labeled": None,
        "disputed": [],
        "frames": frames,
    }
    path = Path(args.out or f"bench/series/{args.name}.json")
    write_shoot(path, out)
    print(f"{path}: {len(frames)} кадров; без времени съёмки пропущено {len(untimed)}")
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    for shoot in map(load_shoot, args.bench):
        target = shoot.original if args.originals else shoot.thumb
        target(shoot.frames[0]).parent.mkdir(parents=True, exist_ok=True)
        need = [f for f in shoot.frames if not target(f).is_file()]
        print(f"{shoot.name}: нужно скачать {len(need)} из {len(shoot.frames)}")
        infos = image_infos([f["file"] for f in need]) if need else {}
        for k, frame in enumerate(need, 1):
            info = infos.get(frame["file"])
            if info is None:
                raise SystemExit(f"на Commons нет файла {frame['file']!r}")
            data = get(info["url"] if args.originals else info["thumburl"])
            if data[:3] != b"\xff\xd8\xff":
                raise SystemExit(f"{frame['file']}: пришёл не JPEG")
            part = target(frame).with_suffix(".part")
            part.write_bytes(data)
            part.replace(target(frame))
            print(f"  {k}/{len(need)} {frame['file']}", flush=True)
            time.sleep(1.0)
    return 0


def cmd_sheets(args: argparse.Namespace) -> int:
    """Контактные листы по 36 кадров: номер, время, пауза, номер серии (если размечен)."""
    from PIL import ImageDraw

    shoot = load_shoot(args.bench)
    cols, cw, ch, per = 6, 300, 230, 36
    for k in range(0, len(shoot.frames), per):
        part = shoot.frames[k : k + per]
        sheet = Image.new("RGB", (cw * cols, ch * ((len(part) + cols - 1) // cols)), (30, 30, 30))
        draw = ImageDraw.Draw(sheet)
        for i, frame in enumerate(part):
            n = k + i
            with Image.open(shoot.thumb(frame)) as src:
                im = ImageOps.exif_transpose(src).convert("RGB")
            im.thumbnail((cw - 8, ch - 34))
            x, y = (i % cols) * cw, (i // cols) * ch
            sheet.paste(im, (x + 4, y + 4))
            gap = seconds(frame["time"]) - seconds(shoot.frames[n - 1]["time"]) if n else 0.0
            series = frame.get("series")
            text = f"#{n} {frame['time'][11:22]} +{gap:.1f}s" + (f"  S{series}" if series else "")
            draw.text(
                (x + 4, y + ch - 26), text, fill=(255, 255, 0) if gap > 30 else (255, 255, 255)
            )
        out = shoot.cache / "sheets" / f"sheet_{k // per:02d}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out, quality=85)
        print(out)
    return 0


# ---- оценка -------------------------------------------------------------------------------


def bench_pipeline(embedding: EmbeddingStage) -> Pipeline:
    """Стадии, которые нужны сериям: эмбеддинг и объекты кадра (с детекцией, позой, лицами)."""
    stages: tuple[AnyStage, ...] = (
        FaceDetectionStage(),
        FaceStage(),
        YoloDetectionStage(),
        YoloPoseStage(),
        AnimalStage(),
        SubjectsStage(),
        embedding,
    )
    return Pipeline(stages)


@dataclass(frozen=True)
class Analyzed:
    embedding: Embedding
    subjects: Subjects
    width: int  # канонический кадр
    height: int


def analyze(
    shoots: Sequence[Shoot], pipeline: Pipeline, device: str = "auto"
) -> list[list[Analyzed]]:
    """Превью каждой съёмки — съёмка каталога бенчмарка; считается недостающее, результаты
    кадров — в порядке определения съёмки."""
    runtime = ModelRuntime(models_dir=default_models_dir(), device=device)
    out = []
    with Catalog(bench_dir() / "bench.db") as catalog:
        for shoot in shoots:
            record, _ = ingest_directory(catalog, shoot.frames_dir, shoot.name)
            report = Runner(catalog, pipeline, workers=2, models=runtime).run(record)
            if report.failed:
                raise SystemExit(f"{shoot.name}: ошибки анализа {report.failures[:3]}")
            by_name = {loc.rel_path: rec for loc, rec in catalog.shoot_photos(record.id)}
            rows = []
            for frame in shoot.frames:
                rec = by_name[thumb_name(frame)]
                emb = load(catalog, pipeline, EMBEDDING, rec.id)
                subjects = load(catalog, pipeline, SUBJECTS, rec.id)
                rows.append(Analyzed(emb, subjects, rec.size.width, rec.size.height))
            out.append(rows)
    return out


def load[T](catalog: Catalog, pipeline: Pipeline, role: Role[T], photo: PhotoId) -> T:
    stored = catalog.artifact(photo_scope(photo), role.name, pipeline.fingerprint(role))
    if stored is None or stored.payload is None:
        raise SystemExit(f"нет результата {role.name} кадра {photo}")
    value: T = decode(role.output, stored.payload)
    return value


@dataclass(frozen=True)
class Prepared:
    shoot: Shoot
    frames: list[Frame]
    reference: list[int]
    analyzed: list[Analyzed]


def prepare(shoot: Shoot, analyzed: list[Analyzed]) -> Prepared:
    """Кадры для analysis.series — как их собирает SeriesStage: эмбеддинг и люди кадра."""
    frames = [
        Frame(
            PhotoId(str(i)),
            seconds(f["time"]),
            "bench",
            a.width,
            a.height,
            a.embedding.vector,
            frame_people(a.subjects, Size(a.width, a.height), SeriesParams().people),
        )
        for i, (f, a) in enumerate(zip(shoot.frames, analyzed, strict=True))
    ]
    return Prepared(shoot, frames, shoot.labels(), analyzed)


def predict(p: Prepared, params: SeriesParams) -> list[int]:
    out = [0] * len(p.frames)
    for k, segment in enumerate(find_series(p.frames, params)):
        for f in segment.frames:
            out[int(f.photo)] = k
    return out


def predict_by_pause(p: Prepared, gap: float) -> list[int]:
    """Прежняя группировка интерфейса: новая серия после паузы больше gap секунд (и при
    смене ориентации — её правила знают и паузы)."""
    out, k = [0], 0
    tolerance = SeriesParams().square_tolerance
    for i in range(1, len(p.frames)):
        a, b = p.frames[i - 1], p.frames[i]
        pause = (b.time or 0.0) - (a.time or 0.0)
        k += pause > gap or not same_orientation(a, b, tolerance)
        out.append(k)
    return out


type Predictor = Callable[[Prepared], list[int]]


def shoot_f1(p: Prepared, predictor: Predictor) -> float:
    return pairwise_scores(p.reference, predictor(p)).f1


def mean_f1(prepared: Sequence[Prepared], predictor: Predictor) -> float:
    """Среднее Pairwise F1 по съёмкам: каждая весит одинаково, а не по числу своих пар —
    иначе подбор подгоняет пороги под съёмку с длинными сериями."""
    return float(np.mean([shoot_f1(p, predictor) for p in prepared]))


def by_params(params: SeriesParams) -> Predictor:
    return lambda p: predict(p, params)


def by_pause(gap: float) -> Predictor:
    return lambda p: predict_by_pause(p, gap)


def grid(base: SeriesParams) -> list[SeriesParams]:
    return [
        replace(base, similarity=round(float(sim), 3), lookback=back)
        for sim, back in itertools.product(np.arange(0.6, 0.951, 0.025), (1, 2, 3))
    ]


def best(
    prepared: Sequence[Prepared], candidates: Sequence[SeriesParams]
) -> tuple[float, SeriesParams]:
    scored = [(mean_f1(prepared, by_params(c)), c) for c in candidates]
    return max(scored, key=lambda x: x[0])


def show(params: SeriesParams) -> str:
    return (
        f"порог {params.similarity:g}, назад {params.lookback}, крупность ×{params.scale_ratio:g}"
    )


def neighbour_auc(prepared: Sequence[Prepared]) -> tuple[float, int, int]:
    """Насколько сходство соседних кадров одной ориентации отделяет «та же серия» от
    «новая серия»: AUC (вероятность, что пара из одной серии похожее пары с границей),
    число пар обоих видов. Не зависит от порогов — для выбора эмбеддера."""
    same: list[float] = []
    other: list[float] = []
    for p in prepared:
        for i in range(1, len(p.frames)):
            a, b = p.frames[i - 1], p.frames[i]
            if not same_orientation(a, b, SeriesParams().square_tolerance):
                continue
            (same if p.reference[i] == p.reference[i - 1] else other).append(
                float(a.vector @ b.vector)
            )
    if not same or not other:
        return float("nan"), len(same), len(other)
    x, y = np.array(same)[:, None], np.array(other)[None, :]
    auc = float(((x > y).sum() + 0.5 * (x == y).sum()) / (x.size * y.size))
    return auc, len(same), len(other)


def print_errors(p: Prepared, params: SeriesParams) -> None:
    """Где разбивка разошлась с разметкой: лишний разрыв или лишняя склейка между соседними
    кадрами, с паузой и сходством соседей (по нему видно, какой порог виноват)."""
    pred = predict(p, params)
    for i in range(1, len(p.frames)):
        same_ref = p.reference[i] == p.reference[i - 1]
        if same_ref == (pred[i] == pred[i - 1]):
            continue
        a, b = p.frames[i - 1], p.frames[i]
        gap = (b.time or 0.0) - (a.time or 0.0)
        kind = "лишний разрыв" if same_ref else "лишняя склейка"
        people = "—"
        if a.people is not None and b.people is not None:
            al = align(a.people, b.people, params.people)
            if al is not None:
                changed = composition_changed(a.people, b.people, al, params.people)
                state = "сменился" if changed else "тот же"
                people = f"лица ×{al.scale:.2f}, пар {len(al.pairs)}, состав {state}"
        print(
            f"    #{i - 1}→#{i} {kind}: пауза {gap:.1f} с, сходство "
            f"{float(a.vector @ b.vector):.3f}, люди: {people}, "
            f"серии {p.reference[i - 1]}→{p.reference[i]}"
        )


def cmd_eval(args: argparse.Namespace) -> int:
    shoots = [load_shoot(p) for p in args.bench]
    for s in shoots:
        missing = [f["file"] for f in s.frames if not s.thumb(f).is_file()]
        if missing:
            raise SystemExit(f"{s.name}: нет {len(missing)} превью; сначала fetch")
        s.labels()
    stage = EmbeddingStage(weights=args.weights, pool=args.pool, short_side=args.short_side)
    print(f"эмбеддинг: {stage.weights}, свёртка {stage.pool}, короткая сторона {stage.short_side}")
    analyzed = analyze(shoots, bench_pipeline(stage), args.device)
    prepared = [prepare(s, a) for s, a in zip(shoots, analyzed, strict=True)]
    for p in prepared:
        n, k = len(p.frames), len(set(p.reference))
        print(f"{p.shoot.name}: {n} кадров, {k} серий")

    def report(title: str, ps: Sequence[Prepared], predictor: Predictor) -> None:
        each = "".join(f"  {p.shoot.name} {shoot_f1(p, predictor):.3f}" for p in ps)
        print(f"  {title}: среднее {mean_f1(ps, predictor):.3f}{each}")

    print("Pairwise F1 (среднее по съёмкам и каждая):")
    print(" только паузы (прежняя группировка):")
    for gap in (1.0, 2.0, 3.0, 5.0, 10.0):
        report(f"пауза ≤ {gap:g} с", prepared, by_pause(gap))
    print(" по сходству:")
    defaults = SeriesParams()
    report(f"по умолчанию ({show(defaults)})", prepared, by_params(defaults))
    no_composition = replace(defaults, composition=False)
    report("  то же без состава (правило 2)", prepared, by_params(no_composition))
    no_people = replace(no_composition, scale_ratio=math.inf)
    report("  то же без людей (правила 2 и 3)", prepared, by_params(no_people))
    candidates = grid(defaults)
    _, tuned = best(prepared, candidates)
    report(f"лучшие ({show(tuned)})", prepared, by_params(tuned))
    if len(prepared) > 1:
        print(" перенос — параметры, лучшие на одной съёмке, на остальных:")
        for p in prepared:
            others = [q for q in prepared if q is not p]
            _, own = best([p], candidates)
            report(f"с {p.shoot.name} ({show(own)})", others, by_params(own))
    auc, n_same, n_other = neighbour_auc(prepared)
    each = "".join(f"  {p.shoot.name} {neighbour_auc([p])[0]:.3f}" for p in prepared)
    print(f"Соседние кадры: AUC {auc:.3f} ({n_same} пар в серии, {n_other} на границе){each}")
    if args.errors:
        for title, chosen in (("по умолчанию", defaults), ("лучших", tuned)):
            print(f"Ошибки при параметрах {title} ({show(chosen)}):")
            for p in prepared:
                print(f"  {p.shoot.name}:")
                print_errors(p, chosen)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("init", help="заготовка съёмки по префиксу названий файлов Commons")
    p.add_argument("name")
    p.add_argument("--prefix", required=True)
    p.add_argument("--out")
    p.set_defaults(func=cmd_init)
    p = sub.add_parser("fetch", help="скачать превью (или оригиналы) в кэш")
    p.add_argument("bench", nargs="+", type=Path)
    p.add_argument("--originals", action="store_true", help="оригиналы в полном разрешении")
    p.set_defaults(func=cmd_fetch)
    p = sub.add_parser("sheets", help="контактные листы для разметки")
    p.add_argument("bench", type=Path)
    p.set_defaults(func=cmd_sheets)
    p = sub.add_parser("eval", help="Pairwise F1 серий по сходству")
    p.add_argument("bench", nargs="+", type=Path)
    p.add_argument(
        "--weights", default=EmbeddingStage().weights, help="папка весов в каталоге моделей"
    )
    p.add_argument("--pool", default=EmbeddingStage().pool, help="cls, mean, gridG, cls+gridG")
    p.add_argument("--short-side", type=int, default=EmbeddingStage().short_side)
    p.add_argument("--errors", action="store_true", help="разобрать ошибки разбивки")
    p.add_argument("--device", default="auto", help="модели: auto, cpu, cuda, dml")
    p.set_defaults(func=cmd_eval)
    args = parser.parse_args()
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
