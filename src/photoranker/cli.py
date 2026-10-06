"""Командная строка: импорт съёмки, анализ, просмотр карты резкости одного файла."""

import argparse
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from photoranker.analysis.sharpness import (
    DEFAULT_MAX_MEGAPIXELS,
    SharpnessParams,
    frame_map,
    frame_sharpness,
)
from photoranker.analysis.sharpness.render import render_overlay
from photoranker.imaging.decode import load_rgb
from photoranker.imaging.exif import read_header
from photoranker.ingest import ingest_directory
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.runner import Runner, default_workers
from photoranker.storage.catalog import Catalog


def default_library() -> Path:
    if env := os.environ.get("PHOTORANKER_LIBRARY"):
        return Path(env)
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(data_home) / "photoranker" / "library.db"


def megapixels(value: str) -> float | None:
    """Разрешение анализа: любое положительное число мегапикселей или full — полное."""
    if value.strip().lower() == "full":
        return None
    try:
        mp = float(value.replace(",", "."))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"ожидалось число мегапикселей или full: {value!r}"
        ) from None
    if not (math.isfinite(mp) and mp > 0):
        raise argparse.ArgumentTypeError(f"число мегапикселей должно быть положительным: {value!r}")
    return mp


def _progress(label: str) -> Callable[[int, int], None]:
    def report(done: int, total: int) -> None:
        end = "\n" if done == total else ""
        print(f"\r{label}: {done}/{total}", end=end, file=sys.stderr, flush=True)

    return report


def cmd_ingest(args: argparse.Namespace) -> int:
    with Catalog(args.library) as catalog:
        shoot, report = ingest_directory(
            catalog, args.folder, args.shoot, progress=_progress("импорт")
        )
    print(
        f"съёмка {shoot.name!r}: новых {report.added}, без изменений {report.unchanged}, "
        f"убрано {report.removed}, ошибок {len(report.failed)}"
    )
    for rel, reason in report.failed:
        print(f"  {rel}: {reason}")
    return 1 if report.failed else 0


def cmd_analyze(args: argparse.Namespace) -> int:
    with Catalog(args.library) as catalog:
        shoot = catalog.shoot_by_name(args.shoot)
        if shoot is None:
            print(f"нет съёмки {args.shoot!r}; сначала: photoranker ingest ПАПКА", file=sys.stderr)
            return 2
        pipeline = default_pipeline(sharpness_max_megapixels=args.sharpness_mp)
        runner = Runner(catalog, pipeline, workers=args.workers)
        report = runner.run(
            shoot,
            args.role or None,
            force=args.force,
            retry_failed=args.retry_failed,
            progress=_progress("анализ"),
        )
    print(
        f"посчитано {report.computed}, из кэша {report.cached}, ошибок {report.failed}, "
        f"пропущено {report.skipped}, {report.elapsed_s:.1f} с"
    )
    for scope, role, error in report.failures[:20]:
        print(f"  {scope} {role}: {error}")
    return 1 if report.failed else 0


def cmd_shoots(args: argparse.Namespace) -> int:
    with Catalog(args.library) as catalog:
        for shoot in catalog.shoots():
            count = len(catalog.locations(shoot.id))
            print(f"{shoot.name}\t{count} фото\t{shoot.root}")
    return 0


def cmd_sharpness(args: argparse.Namespace) -> int:
    """Карта резкости одного файла без каталога: проверить алгоритм на своих снимках."""
    header = read_header(args.file)
    rgb = load_rgb(args.file, header.orientation)
    params = SharpnessParams(tile=args.tile)
    m = frame_map(rgb, params, args.max_mp)
    f = frame_sharpness(m)

    def fmt(v: float | None, spec: str) -> str:
        return "—" if v is None else format(v, spec)

    print(
        f"{args.file.name}: {m.frame.width}×{m.frame.height}, карта {m.size.width}×"
        f"{m.size.height} ({m.size.area / 1e6:.1f} Мп), плитка {m.tile}, "
        f"σ шума {m.noise_sigma:.4f}"
    )
    print(f"  спектральный показатель (p90): {fmt(f.log_ratio, '.3f')}")
    print(f"  σ краёв (p25), px:             {fmt(f.edge_sigma, '.3f')}")
    print(f"  информативных плиток:          {f.support:.1f} из {m.grid[0] * m.grid[1]}")
    if f.directional is not None:
        d = f.directional
        print(
            f"  σ краёв вдоль/поперёк {math.degrees(d.angle):.0f}°: "
            f"{d.sigma_along:.2f} / {d.sigma_across:.2f} px"
        )
    if args.out is not None:
        overlay = render_overlay(rgb, m, measure=args.measure)
        Image.fromarray(np.ascontiguousarray(overlay)).save(args.out)
        print(f"  наложение ({args.measure}): {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="photoranker", description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        default=default_library(),
        help="файл каталога (по умолчанию $PHOTORANKER_LIBRARY или "
        "~/.local/share/photoranker/library.db)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="импортировать папку как съёмку")
    p.add_argument("folder", type=Path)
    p.add_argument("--shoot", help="имя съёмки (по умолчанию — имя папки)")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("analyze", help="посчитать недостающие результаты для съёмки")
    p.add_argument("shoot")
    p.add_argument("--role", action="append", help="только эти роли (и их зависимости)")
    p.add_argument(
        "--workers", type=int, default=default_workers(), help="процессов (0 — в главном процессе)"
    )
    p.add_argument("--force", action="store_true", help="пересчитать даже готовое")
    p.add_argument("--retry-failed", action="store_true", help="повторить завершившиеся ошибкой")
    p.add_argument(
        "--sharpness-mp",
        type=megapixels,
        default=DEFAULT_MAX_MEGAPIXELS,
        help="разрешение карты резкости: мегапиксели (любое число) или full "
        f"(по умолчанию {DEFAULT_MAX_MEGAPIXELS:g})",
    )
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("shoots", help="список съёмок")
    p.set_defaults(func=cmd_shoots)

    p = sub.add_parser("sharpness", help="карта резкости одного файла")
    p.add_argument("file", type=Path)
    p.add_argument("-o", "--out", type=Path, help="сохранить наложение карты (PNG/JPEG)")
    p.add_argument(
        "--measure",
        default="edge_sigma",
        choices=["edge_sigma", "log_ratio", "confidence", "directional"],
    )
    p.add_argument("--tile", type=int, default=64)
    p.add_argument(
        "--max-mp",
        type=megapixels,
        default=DEFAULT_MAX_MEGAPIXELS,
        help="разрешение карты: мегапиксели (любое число) или full",
    )
    p.set_defaults(func=cmd_sharpness)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\nпрервано; готовое сохранено, повторный запуск продолжит", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
