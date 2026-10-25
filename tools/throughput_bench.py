#!/usr/bin/env python3
"""Замер скорости анализа — цель презентации «5000 кадров ≤ 60 минут» (docs/ROADMAP.md,
раздел 8; docs/MODELS.md, «Скорость»).

Папка кадров импортируется во временный каталог и анализируется целиком тем же
конвейером, что у `photoranker analyze` (модели этой машины, analysis_setup), — по
времени на стене, а не по сумме шагов. Печатается время на кадр, пересчёт на 5000 кадров
и где узкое место: сколько времени стадии потратили на кадры (сумма по кадрам, в
процессах параллельно — поэтому больше времени на стене).

    .venv/bin/python tools/throughput_bench.py ПАПКА [--workers N] [--device auto]
                     [--place sharpness_map=gpu --place face_detections=cpu]
    .venv/bin/python tools/throughput_bench.py ~/.cache/photoranker/bench/nrw-2017-05-14/originals

Кадры — настоящие снимки с камеры (размер, лица и сюжет влияют на время): копии одного
файла каталог считает одним кадром. Мало снимков — --replicate N: N кадров из имеющихся
(кадрирование 85–100 %, отражение, шум ±2 уровня, своё время съёмки) — размер и содержание
как у снимков, а байты у каждого свои.
"""

import argparse
import json
import statistics
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from photoranker.analysis.sharpness import DEFAULT_MAX_MEGAPIXELS  # noqa: E402
from photoranker.ingest import ingest_directory  # noqa: E402
from photoranker.pipeline.runner import Runner  # noqa: E402
from photoranker.pipeline.setup import analysis_setup  # noqa: E402
from photoranker.pipeline.stage import Resource  # noqa: E402
from photoranker.storage.catalog import Catalog  # noqa: E402

TARGET_FRAMES = 5000
TARGET_MINUTES = 60.0


def replicate(sources: list[Path], n: int, out: Path, seed: int = 0) -> None:
    """n кадров из немногих настоящих снимков, у каждого свои байты (иначе каталог склеит
    копии в один кадр) и своё время съёмки — по 3 с, как в репортаже."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    t0 = datetime(2026, 10, 24, 10, 0, 0)
    for i in range(n):
        with Image.open(sources[i % len(sources)]) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = img.size
        s = float(rng.uniform(0.85, 1.0))
        cw, ch = int(w * s), int(h * s)
        x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
        crop = img.crop((x, y, x + cw, y + ch))
        if rng.random() < 0.5:
            crop = ImageOps.mirror(crop)
        noisy = np.asarray(crop, np.int16) + rng.integers(-2, 3, size=(ch, cw, 3), dtype=np.int16)
        frame = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
        exif = Image.Exif()
        exif[0x010F], exif[0x0110] = "Bench", "Replica"
        sub = exif.get_ifd(ExifTags.IFD.Exif)
        sub[0x9003] = (t0 + timedelta(seconds=3 * i)).strftime("%Y:%m:%d %H:%M:%S")
        frame.save(out / f"r{i:05d}.jpg", quality=92, exif=exif)


def measure(
    folder: Path,
    workers: int | None,
    device: str,
    library: Path,
    placement: dict[str, Resource] | None = None,
) -> dict[str, object]:
    """workers, placement — None: как решит аппаратный планировщик (pipeline.scheduler; цен
    этой машины во временном каталоге нет — по замерам из PRIORS)."""
    setup = analysis_setup(sharpness_mp=DEFAULT_MAX_MEGAPIXELS, device=device)
    with Catalog(library) as catalog:
        shoot, _ = ingest_directory(catalog, folder, "замер")
        items = catalog.shoot_photos(shoot.id)
        megapixels = [rec.size.width * rec.size.height / 1e6 for _, rec in items]
        runner = Runner(
            catalog,
            setup.pipeline,
            workers=workers,
            models=setup.runtime,
            auto=True,
            placement=placement,
        )
        started = time.perf_counter()
        report = runner.run(shoot)
        wall = time.perf_counter() - started
        rows = catalog.fetch(
            "SELECT role, SUM(elapsed_s) AS s, COUNT(*) AS n FROM artifacts"
            " WHERE scope LIKE 'photo:%' GROUP BY role ORDER BY s DESC"
        )
    frames = len(items)
    per_frame = wall / frames if frames else float("nan")
    estimate = per_frame * TARGET_FRAMES / 60
    return {
        "frames": frames,
        "megapixels_median": round(statistics.median(megapixels), 1) if megapixels else None,
        "workers": None if report.plan is None else report.plan["workers"],
        "plan": report.plan,
        "device": report.model_device,
        "warnings": list(setup.warnings),
        "failed": report.failed,
        "wall_s": round(wall, 1),
        "per_frame_s": round(per_frame, 3),
        "estimate_5000_min": round(estimate, 1),
        "meets_target": estimate <= TARGET_MINUTES,
        "stages_s": {r["role"]: round(r["s"], 1) for r in rows},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, help="процессов; по умолчанию — по машине")
    parser.add_argument(
        "--place",
        action="append",
        default=[],
        metavar="РОЛЬ=cpu|gpu",
        help="где считать стадию с двумя исполнениями (sharpness_map, face_detections)",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0, dml:0")
    parser.add_argument("--json", action="store_true", help="только JSON")
    parser.add_argument("--replicate", type=int, help="столько кадров из снимков папки")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = args.folder
        if args.replicate:
            sources = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
            if not sources:
                raise SystemExit(f"в {folder} нет JPEG")
            folder = Path(tmp) / "frames"
            started = time.perf_counter()
            replicate(sources, args.replicate, folder)
            spent = time.perf_counter() - started
            print(f"кадров {args.replicate} из {len(sources)} снимков — {spent:.0f} с")
        placement = {
            role: Resource(where) for role, _, where in (p.partition("=") for p in args.place)
        }
        result = measure(
            folder, args.workers, args.device, Path(tmp) / "bench.db", placement or None
        )
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return 0
    for w in result["warnings"]:  # type: ignore[attr-defined]
        print(f"предупреждение: {w}")
    print(
        f"кадров {result['frames']} (медиана {result['megapixels_median']} Мп), процессов "
        f"{result['workers']}, модели на {result['device']}, ошибок {result['failed']}"
    )
    plan = result["plan"]
    if isinstance(plan, dict):
        print(f"план: {plan['reason']}")
    print(
        f"на стене {result['wall_s']} с — {result['per_frame_s']} с на кадр; 5000 кадров — "
        f"≈ {result['estimate_5000_min']} мин (цель ≤ {TARGET_MINUTES:.0f}: "
        f"{'укладывается' if result['meets_target'] else 'не укладывается'})"
    )
    print("стадии — время на кадры (сумма по кадрам, в процессах параллельно):")
    for role, s in result["stages_s"].items():  # type: ignore[attr-defined]
        print(f"  {role:<16} {s:>8.1f} с")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
