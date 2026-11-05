#!/usr/bin/env python3
"""Замер выбора среди равноценных моделью VLM (docs/ROADMAP.md, раздел 7; refine).

В спорных сериях (у лучшего есть равноценные) приборы ничего не различают, и решает момент.
Окупается ли модель — по разметке: в скольких спорных сериях лучший по разметке совпал с
выбором модели против первого места системы и случайного кадра из кандидатов. В счёт идут
серии, где лучший по разметке среди кандидатов (иначе выбирать его не из чего).

    .venv/bin/python tools/vlm_bench.py s01_fashion=data/labels/s01_fashion/final.csv … \\
        --vlm-model google/gemma-4-26b-a4b [--vlm-url http://127.0.0.1:1234/v1] \\
        [--vlm-min-vram 22] [--force] [--library data/library.db]

Модель спрашивается через refine (ответы — в каталог, повторный запуск их берёт); нужна
свободная видеокарта: модель целиком в видеопамяти, без вытеснения в оперативную.
"""

import argparse
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from photoranker.analysis.vlm import candidates_key, disputed  # noqa: E402
from photoranker.cli import _record_and_path  # noqa: E402
from photoranker.labels.csvio import read_labels  # noqa: E402
from photoranker.labels.model import Grade  # noqa: E402
from photoranker.pipeline.defaults import default_pipeline  # noqa: E402
from photoranker.refine import (  # noqa: E402
    DEFAULT_URL,
    RefineError,
    VlmEndpoint,
    current_ranking,
    refine_shoot,
)
from photoranker.storage.catalog import Catalog  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("items", nargs="+", metavar="СЪЁМКА=РАЗМЕТКА")
    ap.add_argument("--library", type=Path, default=ROOT / "data" / "library.db")
    ap.add_argument("--vlm-url", default=DEFAULT_URL)
    ap.add_argument("--vlm-model", required=True)
    ap.add_argument("--vlm-min-vram", type=float, default=None)
    ap.add_argument("--vlm-allow-remote", action="store_true")
    ap.add_argument("--force", action="store_true", help="спросить заново, даже если ответ есть")
    ap.add_argument("--prompt", choices=("ru", "en"), default="ru", help="язык вопроса")
    ap.add_argument("--no-crops", action="store_true", help="без лица главного крупно")
    ap.add_argument("--no-double-check", action="store_true", help="без проверки обратным порядком")
    args = ap.parse_args()
    endpoint = VlmEndpoint(
        args.vlm_url,
        args.vlm_model,
        allow_remote=args.vlm_allow_remote,
        min_free_vram=args.vlm_min_vram,
        language="en" if args.prompt == "en" else "ru",
        crops=not args.no_crops,
        double_check=not args.no_double_check,
    )
    pipeline = default_pipeline()
    total = system = model = undecided = 0
    chance = seconds = 0.0
    asked = 0
    with Catalog(args.library) as catalog:
        for item in args.items:
            name, _, path = item.partition("=")
            labels, _ = read_labels(Path(path), name)
            shoot = catalog.shoot_by_name(name)
            if labels is None or shoot is None:
                print(f"{name}: нет разметки или съёмки", file=sys.stderr)
                return 1
            items = catalog.shoot_photos(shoot.id)
            files = {str(rec.id): loc.rel_path for loc, rec in items}
            source = partial(
                _record_and_path,
                {rec.id: rec for _, rec in items},
                {rec.id: shoot.root / loc.rel_path for loc, rec in items},
            )
            try:
                report = refine_shoot(
                    catalog, shoot.id, pipeline, endpoint, source, force=args.force
                )
            except RefineError as e:
                print(e, file=sys.stderr)
                return 1
            ranking = current_ranking(catalog, shoot.id, pipeline)
            chosen = {c.key: c for c in catalog.vlm_choices(shoot.id) if c.model == args.vlm_model}
            label = labels.by_file()
            seen = 0
            for _, group in disputed(ranking):
                ids = [str(p) for p in group]
                best = {
                    f
                    for f in (files[i] for i in ids)
                    if f in label and label[f].grade is Grade.BEST
                }
                c = chosen.get(candidates_key(ids))
                if not best or c is None:
                    continue
                seen += 1
                total += 1
                system += files[ids[0]] in best
                # не определилась — остаётся первое место системы (apply ничего не меняет)
                model += files[c.best if c.agreed else ids[0]] in best
                undecided += not c.agreed
                chance += len(best) / len(ids)
            asked += report.asked
            seconds += report.seconds
            print(
                f"{name}: спорных серий {report.series} (спрошено {report.asked}, ответ уже был "
                f"{report.cached}, не разобрано {report.failed}, не определилась "
                f"{report.undecided}); в счёт — {seen}"
            )
    if not total:
        print("спорных серий с лучшим по разметке среди кандидатов нет")
        return 0

    def pct(n: float) -> str:
        return f"{100 * n / total:.0f} %"

    per_series = f"; {seconds / asked:.1f} с на серию" if asked else ""
    print(
        f"\nЛучший по разметке — выбор модели: {model} из {total} ({pct(model)}); первое место "
        f"системы: {system} ({pct(system)}); наугад из кандидатов: {pct(chance)}; "
        f"не определилась: {undecided}{per_series}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
