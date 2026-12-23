"""Командная строка: импорт съёмки, анализ, просмотр карты резкости одного файла."""

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from photoranker import paths
from photoranker.analysis.ranking import MODEL
from photoranker.analysis.sharpness import (
    DEFAULT_MAX_MEGAPIXELS,
    SharpnessParams,
    frame_map,
    frame_sharpness,
)
from photoranker.analysis.sharpness.render import render_overlay
from photoranker.assets import ALL_ASSETS, AssetError, fetch, optional
from photoranker.domain.decisions import Disagreement
from photoranker.domain.photo import PhotoId, PhotoRecord
from photoranker.eval.bootstrap import Summary, bootstrap
from photoranker.eval.calibrate import (
    STEPS,
    Bench,
    CalibrationError,
    Disputed,
    Profile,
    calibrate,
    disputed_of,
    format_calibration,
    load_shoot,
)
from photoranker.eval.decisions import (
    decision_labels,
    decision_report,
    false_rejects,
    format_decisions,
    format_false_rejects,
)
from photoranker.eval.system import system_outputs
from photoranker.imaging.decode import load_rgb
from photoranker.imaging.exif import read_header
from photoranker.ingest import ingest_directory
from photoranker.labels.agreement import compare, format_report
from photoranker.labels.check import check_labels
from photoranker.labels.csvio import read_labels, template_rows, write_rows
from photoranker.labels.model import RULES_VERSION, Issue, ShootLabels
from photoranker.labels.split import DEFAULT_SPLIT, SplitError, draw, read_split, write_split
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.limits import parse_size
from photoranker.pipeline.models import (
    ModelsUnavailableError,
    WorkerDiedError,
    default_models_dir,
)
from photoranker.pipeline.runner import Runner
from photoranker.pipeline.setup import analysis_setup
from photoranker.server.config import ServerConfig
from photoranker.server.datadir import DataDir
from photoranker.storage.catalog import Catalog, shoot_scope


def default_library() -> Path:
    """$PHOTORANKER_LIBRARY, иначе library.db в каталоге данных — том же, что у сервера
    приложения на ПК (photoranker.paths)."""
    if env := os.environ.get("PHOTORANKER_LIBRARY"):
        return Path(env)
    return paths.data_dir() / "library.db"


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
    """В терминале — строка, которая обновляется на месте; в журнале — только итог."""
    interactive = sys.stderr.isatty()

    def report(done: int, total: int) -> None:
        if interactive:
            end = "\n" if done == total else ""
            print(f"\r{label}: {done}/{total}", end=end, file=sys.stderr, flush=True)
        elif done == total:
            print(f"{label}: {done}/{total}", file=sys.stderr)

    return report


def cmd_ingest(args: argparse.Namespace) -> int:
    with Catalog(args.library) as catalog:
        try:
            shoot, report = ingest_directory(
                catalog, args.folder, args.shoot, progress=_progress("импорт")
            )
        except PermissionError as e:
            # неполный обход не повод удалять кадры непрочитанной папки: импорт — целиком или никак
            print(
                f"папка не читается: {e.filename or args.folder} — импорт остановлен, "
                "каталог не изменён",
                file=sys.stderr,
            )
            return 1
    print(
        f"съёмка {shoot.name!r}: новых {report.added}, без изменений {report.unchanged}, "
        f"убрано {report.removed}, ошибок {len(report.failed)}"
    )
    for rel, reason in report.failed:
        print(f"  {rel}: {reason}")
    return 1 if report.failed else 0


def cmd_analyze(args: argparse.Namespace) -> int:
    if args.models_dir:
        # стадии на CPU (лица) ищут файлы моделей сами — в том числе в рабочих процессах
        os.environ["PHOTORANKER_MODELS_DIR"] = str(args.models_dir)
    with Catalog(args.library) as catalog:
        shoot = catalog.shoot_by_name(args.shoot)
        if shoot is None:
            print(f"нет съёмки {args.shoot!r}; сначала: photoranker ingest ПАПКА", file=sys.stderr)
            return 2
        setup = analysis_setup(
            sharpness_mp=args.sharpness_mp,
            models_dir=args.models_dir,
            device=args.device,
            no_models=args.no_models,
        )
        for warning in (*setup.warnings, *setup.notes):
            print(warning, file=sys.stderr)
        pipeline, runtime, roles = setup.pipeline, setup.runtime, args.role or None
        runner = Runner(catalog, pipeline, workers=args.workers, models=runtime, auto=True)
        try:
            report = runner.run(
                shoot,
                roles,
                force=args.force,
                retry_failed=args.retry_failed,
                progress=_progress("анализ"),
            )
        except (ModelsUnavailableError, WorkerDiedError) as e:
            print(f"модели: {e}", file=sys.stderr)
            return 2
    device = f", модели на {report.model_device}" if report.model_device else ""
    print(
        f"посчитано {report.computed}, из кэша {report.cached}, ошибок {report.failed}, "
        f"пропущено {report.skipped}, {report.elapsed_s:.1f} с{device}"
    )
    if report.plan is not None:
        print(f"план: процессов {report.plan['workers']}, {report.plan['reason']}")
    for scope, role, error in report.failures[:20]:
        print(f"  {scope} {role}: {error}")
    return 1 if report.failed else 0


def cmd_fetch_models(args: argparse.Namespace) -> int:
    models_dir = args.models_dir or default_models_dir()
    try:
        unavailable = fetch(
            ALL_ASSETS, models_dir, force=args.force, source=args.source, own_build=args.own_build
        )
    except (OSError, AssetError) as e:
        print(f"не удалось: {e}", file=sys.stderr)
        return 1
    for asset in ALL_ASSETS:
        if asset not in unavailable:
            print(f"  {asset.name}: {asset.source}; лицензия {asset.license}")
    needed = [a.name for a in unavailable if not optional(a)]
    faster = [a.name for a in unavailable if optional(a)]
    if needed:
        print(
            f"не установлены (места публикации нет — нужен каталог сборки, --from): "
            f"{', '.join(needed)}; без них не считается то, что от них зависит "
            "(photoranker analyze предупредит)",
            file=sys.stderr,
        )
    if faster:
        print(
            f"без ускорения на видеокарте (fp16 нет — берётся fp32): {', '.join(faster)}",
            file=sys.stderr,
        )
    return 0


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


def cmd_labels_template(args: argparse.Namespace) -> int:
    out: Path = args.out or Path("data") / "labels" / args.shoot / f"{args.annotator}.csv"
    if out.exists() and not args.force:
        print(f"{out} уже есть; чтобы перезаписать, добавьте --force", file=sys.stderr)
        return 2
    with Catalog(args.library) as catalog:
        shoot = catalog.shoot_by_name(args.shoot)
        if shoot is None:
            print(f"нет съёмки {args.shoot!r}; сначала: photoranker ingest ПАПКА", file=sys.stderr)
            return 2
        rows = template_rows(catalog, shoot.id)
    write_rows(out, rows)
    print(f"шаблон разметки (правила {RULES_VERSION}): {out}, кадров {len(rows)}")
    return 0


def _expected_files(library: Path, shoot_name: str) -> list[str] | None:
    if not library.exists():
        return None
    with Catalog(library, readonly=True) as catalog:
        shoot = catalog.shoot_by_name(shoot_name)
        if shoot is None:
            return None
        return [loc.rel_path for loc, _ in catalog.shoot_photos(shoot.id)]


def _print_issues(issues: list[Issue]) -> int:
    errors = sum(i.severity == "error" for i in issues)
    for issue in sorted(issues, key=lambda i: (i.severity != "error", i.row or 0)):
        print(f"  {issue}")
    print(f"ошибок {errors}, предупреждений {len(issues) - errors}")
    return 1 if errors else 0


def cmd_labels_check(args: argparse.Namespace) -> int:
    shoot = args.shoot or args.file.parent.name
    labels, issues = read_labels(args.file, shoot)
    expected = _expected_files(args.library, shoot)
    if expected is None:
        print(f"съёмки {shoot!r} нет в каталоге: полнота разметки не проверена")
    if labels is not None:
        issues += check_labels(labels, expected)
        print(f"{args.file}: кадров {len(labels.photos)}, серий {len(labels.series())}")
    return _print_issues(issues)


def cmd_labels_agree(args: argparse.Namespace) -> int:
    shoot = args.shoot or args.first.parent.name
    a, issues_a = read_labels(args.first, shoot)
    b, issues_b = read_labels(args.second, shoot)
    errors = [i for i in issues_a + issues_b if i.severity == "error"]
    if errors or a is None or b is None:
        print("файлы с ошибками, сначала: photoranker labels check", file=sys.stderr)
        return _print_issues(errors)
    print(format_report(compare(a, b), details=args.details))
    return 0


def _labeled(items: list[str]) -> list[tuple[str, Path]]:
    """СЪЁМКА=РАЗМЕТКА…; одна пара — можно и прежним видом «СЪЁМКА РАЗМЕТКА»."""
    if len(items) == 2 and "=" not in items[0]:
        return [(items[0], Path(items[1]))]
    out = []
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"ожидалось СЪЁМКА=ФАЙЛ_РАЗМЕТКИ, получено {item!r}")
        out.append((name, Path(path)))
    return out


def _read_all(pairs: list[tuple[str, Path]]) -> list[ShootLabels] | None:
    out = []
    for name, path in pairs:
        labels, issues = read_labels(path, name)
        errors = [i for i in issues if i.severity == "error"]
        if errors or labels is None:
            print(
                f"{path}: разметка с ошибками, сначала: photoranker labels check", file=sys.stderr
            )
            _print_issues(errors)
            return None
        out.append(labels)
    return out


def _load_bench(library: Path, all_labels: list[ShootLabels]) -> Bench | None:
    """Съёмки в памяти: покадровые результаты анализа из каталога (eval.calibrate)."""
    if not library.exists():
        print(f"каталога {library} нет", file=sys.stderr)
        return None
    pipeline = default_pipeline()
    try:
        with Catalog(library, readonly=True) as catalog:
            shoots = [load_shoot(catalog, pipeline, labels) for labels in all_labels]
    except CalibrationError as e:
        print(e, file=sys.stderr)
        return None
    return Bench(shoots, pipeline)


def _test_shoots(names: list[str], split_path: Path) -> tuple[list[str], bool]:
    """Тестовые съёмки среди names по жребию; второе — был ли жребий."""
    try:
        split = read_split(split_path)
    except SplitError as e:
        raise SystemExit(str(e)) from e
    if split is None:
        return [], False
    return [n for n in names if split.is_test(n)], True


def _read_profile(path: Path | None) -> Profile:
    """Профиль — из отчёта калибровки (поле profile) или сам по себе."""
    if path is None:
        return Profile()
    data = json.loads(path.read_text(encoding="utf-8"))
    return Profile.from_json(data.get("profile", data))


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}".replace(".", ",")


def cmd_eval(args: argparse.Namespace) -> int:
    """Система против разметки команды: метрики из презентации теми же функциями, что и
    согласие разметчиков (photoranker labels agree). Серии и ранжирование исполняются
    заново по покадровым результатам: оценивается система с параметрами кода (или профиля
    калибровки), без правок серий пользователем."""
    if args.from_decisions:
        return _eval_decisions(args)
    pairs = _labeled(args.items)
    test, _ = _test_shoots([n for n, _ in pairs], args.split)
    if test and not args.final:
        print(
            f"тестовые съёмки по жребию ({args.split}): {', '.join(test)} — их не смотрят до "
            "финального замера (docs/LABELING.md, раздел 10); финальный замер — с --final",
            file=sys.stderr,
        )
        return 2
    all_labels = _read_all(pairs)
    if all_labels is None:
        return 1
    bench = _load_bench(args.library, all_labels)
    if bench is None:
        return 1
    profile = _read_profile(args.profile)
    model = MODEL if args.profile is None else f"{MODEL} + профиль {args.profile.name}"
    results = []
    for shoot in bench.shoots:
        r = bench.agreement(shoot, profile, model)
        results.append(r)
        print(f"Эталон — разметка {shoot.labels.annotator}, проверяемый — система {model}")
        print(format_report(r, details=args.details))
    disputed = sum((disputed_of(bench, sh, profile) for sh in bench.shoots), Disputed(0, 0, 0, 0))
    if disputed.series:

        def pct(v: float | None) -> str:
            return "—" if v is None else f"{100 * v:.0f} %"

        print(
            f"\nСпорные серии (у лучшего есть равноценные): {disputed.disputed} из "
            f"{disputed.series} ({pct(disputed.share)}); лучший кадр системы — лучший и по "
            f"разметке: в спорных {pct(disputed.rate(True))}, в остальных "
            f"{pct(disputed.rate(False))} — основание решать о VLM для спорных "
            "(docs/ROADMAP.md, раздел 7)"
        )
    if len(results) > 1:
        s = Summary.of(results)
        print(
            f"\nВсего съёмок {len(results)}: Pairwise F1 (среднее) {_fmt(s.series_f1)}, "
            f"Macro-F1 {_fmt(s.macro_f1)}, предпочтения {_fmt(s.preference)}, "
            f"лучший кадр {_fmt(s.best)}"
            + (
                ""
                if s.top is None
                else f", лучший среди рекомендованных {_fmt(s.top)} "
                f"(в серии в среднем {_fmt(s.top_size)})"
            )
        )
    if args.ci:
        parts = [(sh.labels, bench.outputs(sh, profile)) for sh in bench.shoots]
        intervals = bootstrap(parts, profile.visible, rounds=args.rounds)
        print(f"\n95 % интервалы (бутстреп по сериям разметки, {args.rounds} выборок):")
        for name, title in (
            ("series_f1", "Pairwise F1"),
            ("macro_f1", "Macro-F1"),
            ("preference", "предпочтения"),
            ("best", "лучший кадр"),
        ):
            i = intervals[name]
            print(f"  {title:<14} {_fmt(i.value)}  [{_fmt(i.low)} … {_fmt(i.high)}]")
    return 0


def _eval_decisions(args: argparse.Namespace) -> int:
    """Выбор системы против решений фотографа в приложении (eval.decisions)."""
    if not args.library.exists():
        print(f"каталога {args.library} нет", file=sys.stderr)
        return 1
    pipeline = default_pipeline()
    with Catalog(args.library, readonly=True) as catalog:
        for name in args.items:
            shoot = catalog.shoot_by_name(name)
            if shoot is None:
                print(f"съёмки {name!r} нет в каталоге", file=sys.stderr)
                return 1
            got = system_outputs(catalog, shoot.id, pipeline)
            if got is None:
                print(f"оценок системы нет: сначала photoranker analyze {name}", file=sys.stderr)
                return 1
            files = {rec.id: loc.rel_path for loc, rec in catalog.shoot_photos(shoot.id)}
            decisions = {
                files[pid]: d for pid, d in catalog.decisions(shoot.id).items() if pid in files
            }
            edits = len(catalog.edits(shoot_scope(shoot.id), "series"))
            times = [
                datetime.fromisoformat(at) for at, _ in catalog.decision_times(shoot.id).values()
            ]
            print(format_decisions(decision_report(name, got[1], decisions, edits, times)))
            feedback = catalog.feedback(shoot.id)
            not_reject = {
                files[PhotoId(f.photo)]
                for f in feedback
                if f.kind is Disagreement.NOT_REJECT and PhotoId(f.photo) in files
            }
            prefer = sum(f.kind is Disagreement.PREFER for f in feedback)
            print(f"Несогласий с оценкой: «этот лучше» — {prefer}, «не брак» — {len(not_reject)}")
            print(format_false_rejects(name, *false_rejects(got[1], decisions, not_reject)))
    return 0


def _decision_bench(library: Path, names: list[str]) -> tuple[Bench, list[str]] | None:
    """Съёмки в памяти с разметкой из решений и несогласий фотографа (eval.decisions) и
    строки о браке системы, который он оставил."""
    if not library.exists():
        print(f"каталога {library} нет", file=sys.stderr)
        return None
    pipeline = default_pipeline()
    shoots, notes = [], []
    with Catalog(library, readonly=True) as catalog:
        for name in names:
            shoot = catalog.shoot_by_name(name)
            if shoot is None:
                print(f"съёмки {name!r} нет в каталоге", file=sys.stderr)
                return None
            got = system_outputs(catalog, shoot.id, pipeline)
            if got is None:
                print(f"оценок системы нет: сначала photoranker analyze {name}", file=sys.stderr)
                return None
            files = {rec.id: loc.rel_path for loc, rec in catalog.shoot_photos(shoot.id)}
            decisions = {
                files[pid]: d for pid, d in catalog.decisions(shoot.id).items() if pid in files
            }
            got_files = {str(pid): f for pid, f in files.items()}
            dl = decision_labels(name, got[1], decisions, catalog.feedback(shoot.id), got_files)
            if not dl.labels.photos:
                print(f"{name}: решений нет — сначала отбор в приложении", file=sys.stderr)
                return None
            try:
                dev = load_shoot(catalog, pipeline, dl.labels)
            except CalibrationError as e:
                print(e, file=sys.stderr)
                return None
            dev.series_of, dev.extra_pairs = dl.series_of, dl.pairs
            shoots.append(dev)
            notes.append(
                f"{name}: решений {len(dl.labels.photos)}, несогласий {dl.feedback}, "
                f"пар сверх выбора {len(dl.pairs)}"
            )
            wrong = false_rejects(got[1], decisions, dl.not_reject)
            notes.append(format_false_rejects(name, *wrong))
    return Bench(shoots, pipeline), notes


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Подбор параметров по разметке съёмок разработки (eval.calibrate, docs/CALIBRATION.md)."""
    if args.from_decisions:
        return _calibrate_decisions(args)
    pairs = _labeled(args.items)
    test, drawn = _test_shoots([n for n, _ in pairs], args.split)
    if test:
        print(
            f"тестовые съёмки по жребию ({args.split}): {', '.join(test)} — на них не "
            "настраивают (docs/LABELING.md, раздел 10)",
            file=sys.stderr,
        )
        return 2
    if not drawn:
        print(
            f"жребия тестовых съёмок нет ({args.split}): сначала photoranker labels split — "
            "иначе тест не отделён от настройки",
            file=sys.stderr,
        )
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        print(f"нет шагов {', '.join(unknown)}; шаги: {', '.join(STEPS)}", file=sys.stderr)
        return 2
    all_labels = _read_all(pairs)
    if all_labels is None:
        return 1
    bench = _load_bench(args.library, all_labels)
    if bench is None:
        return 1
    c = calibrate(
        bench, steps, transfer=not args.no_transfer, log=lambda m: print(m, file=sys.stderr)
    )
    print(format_calibration(c, bench.shoots))
    report = {
        "rules": RULES_VERSION,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "labels": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in pairs},
        "profile": c.profile.to_json(),
        "tuned": c.tuned.to_json(),
        "steps": [{"step": r.step, "accepted": r.accepted, "reason": r.reason} for r in c.steps],
        "metrics": {
            "default": asdict(c.default),
            "fitted": asdict(c.fitted),
            "transfer_default": None if c.transfer_default is None else asdict(c.transfer_default),
            "transfer_fitted": None if c.transfer_fitted is None else asdict(c.transfer_fitted),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nпрофиль и замеры: {args.out}")
    print(
        "проверка на тесте (один раз, в конце): photoranker eval СЪЁМКА=final.csv … "
        f"--profile {args.out} --final --ci"
    )
    return 0


def _calibrate_decisions(args: argparse.Namespace) -> int:
    """Веса порядка по обычному отбору: решения видели подсказки системы, поэтому это
    подстройка под фотографа, а не итоговые метрики; брак по решениям не подбирается."""
    got = _decision_bench(args.library, list(args.items))
    if got is None:
        return 1
    bench, notes = got
    print("\n".join(notes), end="\n\n")
    c = calibrate(
        bench, ["weights"], transfer=not args.no_transfer, log=lambda m: print(m, file=sys.stderr)
    )
    print(format_calibration(c, bench.shoots))
    print(
        "\nВнимание: фотограф видел подсказки системы — согласие с ней завышено. Профиль —"
        " подстройка порядка под этого фотографа; итоговые метрики — по независимой разметке."
    )
    report = {
        "rules": RULES_VERSION,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "decisions",
        "shoots": list(args.items),
        "profile": c.profile.to_json(),
        "tuned": c.tuned.to_json(),
        "steps": [{"step": r.step, "accepted": r.accepted, "reason": r.reason} for r in c.steps],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nпрофиль: {args.out}")
    return 0


def cmd_labels_split(args: argparse.Namespace) -> int:
    try:
        split = draw(args.shoots, args.test, args.seed)
        write_split(args.out, split)
    except SplitError as e:
        print(e, file=sys.stderr)
        return 2
    print(f"разработка: {', '.join(split.dev)}")
    print(f"тест:       {', '.join(split.test)}")
    print(
        f"зерно {split.seed}; записано в {args.out} — внесите жребий в docs/LABELING.md, раздел 10"
    )
    return 0


def cmd_label(args: argparse.Namespace) -> int:
    """Страница разметки в браузере: локальный сервер, файл разметки CSV как источник истины."""
    import socket
    import webbrowser

    import uvicorn

    from photoranker.web.app import create_app
    from photoranker.web.previews import PreviewCache, default_cache_dir
    from photoranker.web.session import InvalidLabelsError, LabelingSession

    if not args.library.exists():
        print(f"каталога {args.library} нет; сначала: photoranker ingest ПАПКА", file=sys.stderr)
        return 2
    try:
        with Catalog(args.library, readonly=True) as catalog:
            session = LabelingSession.open(catalog, args.shoot, args.annotator, args.file)
    except (KeyError, InvalidLabelsError) as e:
        print(e.args[0], file=sys.stderr)
        return 2
    with socket.socket() as probe:
        if probe.connect_ex((args.host, args.port)) == 0:
            print(f"порт {args.port} занят; укажите другой: --port", file=sys.stderr)
            return 2
    app = create_app(session, PreviewCache(args.cache or default_cache_dir()))
    url = f"http://{args.host}:{args.port}/"
    print(f"разметка {args.shoot!r} ({args.annotator}): {url}")
    print(f"файл разметки: {session.labels_path}; остановить — Ctrl+C")
    if not args.no_browser:
        webbrowser.open(url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def data_dir(args: argparse.Namespace) -> DataDir:
    # Каталог данных — рядом с каталогом съёмок (--library), если не задан явно (--data).
    if args.data is not None:
        return DataDir(args.data, args.library if args.library_explicit else None)
    return DataDir(args.library.parent, args.library)


def server_config(args: argparse.Namespace, *, network: bool) -> ServerConfig:
    data = data_dir(args)
    extra = {"name": args.name} if getattr(args, "name", None) else {}
    return ServerConfig(
        data=data,
        host=args.host,
        port=args.port,
        network=network,
        network_port=getattr(args, "network_port", 8767),
        workers=args.workers,
        sharpness_mp=args.sharpness_mp,
        models_dir=args.models_dir,
        device=args.device,
        no_models=args.no_models,
        torch_python=getattr(args, "torch_python", None),
        vlm_url=args.vlm_url,
        vlm_model=args.vlm_model,
        vlm_allow_remote=args.vlm_allow_remote,
        vlm_min_vram=args.vlm_min_vram,
        vlm_prompt=args.vlm_prompt,
        vlm_crops=not args.vlm_no_crops,
        vlm_double_check=not args.vlm_no_double_check,
        worker_memory_bytes=args.worker_memory,
        strict=getattr(args, "strict", False),
        stop_on_stdin_eof=getattr(args, "stop_on_stdin_eof", False),
        **extra,
    )


def _vlm_arguments(p: argparse.ArgumentParser) -> None:
    from photoranker.refine import DEFAULT_URL

    p.add_argument(
        "--vlm-url",
        default=os.environ.get("PHOTORANKER_VLM_URL", DEFAULT_URL),
        help="сервер модели VLM, совместимый с OpenAI (LM Studio, llama.cpp, Ollama)",
    )
    p.add_argument(
        "--vlm-model",
        default=os.environ.get("PHOTORANKER_VLM_MODEL", ""),
        help="модель для спорных серий; без неё уточнение выключено",
    )
    p.add_argument(
        "--vlm-allow-remote",
        action="store_true",
        help="разрешить адрес модели не на этом компьютере (на снимках люди)",
    )
    p.add_argument(
        "--vlm-min-vram",
        type=float,
        default=None,
        help="ГБ свободной видеопамяти, без которых не начинать (модель целиком в ней)",
    )
    p.add_argument(
        "--vlm-prompt",
        choices=("ru", "en"),
        default=os.environ.get("PHOTORANKER_VLM_PROMPT", "ru"),
        help="язык вопроса модели (причина — всегда по-русски)",
    )
    p.add_argument(
        "--vlm-no-crops",
        action="store_true",
        help="без лица главного человека крупно: только кадры целиком",
    )
    p.add_argument(
        "--vlm-no-double-check",
        action="store_true",
        help="спрашивать один раз, без проверки обратным порядком кадров",
    )


def _record_and_path(
    records: Mapping[PhotoId, PhotoRecord], paths: Mapping[PhotoId, Path], pid: PhotoId
) -> tuple[PhotoRecord, Path]:
    return records[pid], paths[pid]


def cmd_refine(args: argparse.Namespace) -> int:
    """Спорные серии съёмок — модели VLM: выбор среди равноценных и причина (refine)."""
    from photoranker.refine import RefineError, VlmEndpoint, refine_shoot

    endpoint = VlmEndpoint(
        args.vlm_url,
        args.vlm_model,
        allow_remote=args.vlm_allow_remote,
        min_free_vram=args.vlm_min_vram,
        language="en" if args.vlm_prompt == "en" else "ru",
        crops=not args.vlm_no_crops,
        double_check=not args.vlm_no_double_check,
    )
    pipeline = default_pipeline()
    with Catalog(args.library) as catalog:
        for name in args.shoots:
            shoot = catalog.shoot_by_name(name)
            if shoot is None:
                print(f"съёмки {name!r} нет в каталоге", file=sys.stderr)
                return 1
            files = {rec.id: loc.rel_path for loc, rec in catalog.shoot_photos(shoot.id)}
            paths = {pid: shoot.root / rel for pid, rel in files.items()}
            records = {rec.id: rec for _, rec in catalog.shoot_photos(shoot.id)}
            try:
                report = refine_shoot(
                    catalog,
                    shoot.id,
                    pipeline,
                    endpoint,
                    partial(_record_and_path, records, paths),
                    force=args.force,
                )
            except RefineError as e:
                print(e, file=sys.stderr)
                return 1
            per_series = report.seconds / report.asked if report.asked else 0.0
            print(
                f"{name}: спорных серий {report.series}, спрошено {report.asked}, ответ уже был "
                f"{report.cached}, не разобрано {report.failed}, не определилась "
                f"{report.undecided}; {per_series:.1f} с на серию"
            )
            for c in report.choices:
                tail = c.reason if c.agreed else "не определилась (обратный порядок — другой)"
                print(f"  {files[PhotoId(c.best)]} из {len(c.candidates)}: {tail}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Служба: API v1, страница отбора, задания; с --network — HTTPS и сопряжение в сети."""
    import webbrowser

    from photoranker.server.main import port_busy, serve

    if args.models_dir:
        os.environ["PHOTORANKER_MODELS_DIR"] = str(args.models_dir)
    if getattr(args, "models_python", None):
        os.environ["PHOTORANKER_MODELS_PYTHON"] = str(args.models_python)
    network = bool(getattr(args, "network", False))
    try:
        config = server_config(args, network=network)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    for host, port in [(config.host, config.port)] + (
        [(config.network_host, config.network_port)] if network else []
    ):
        if port_busy(host, port):
            print(f"порт {port} занят; укажите другой (--port, --network-port)", file=sys.stderr)
            return 2
    url = f"http://{config.host}:{config.port}/"
    print(f"PhotoRanker: {url} (каталог {config.data.catalog}); остановить — Ctrl+C")
    if network:
        print(f"сеть: https://<адрес>:{config.network_port}/ — устройства входят кодом сопряжения")
    if not args.no_browser:
        webbrowser.open(url)
    serve(config)
    return 0


def cmd_devices(args: argparse.Namespace) -> int:
    from photoranker.server import auth

    with Catalog(args.library) as catalog:
        match args.action:
            case "list":
                for d in auth.devices(catalog):
                    state = f"отозвано {d.revoked_at[:16]}" if d.revoked_at else "действует"
                    seen = d.last_seen_at[:16] if d.last_seen_at else "—"
                    print(f"{d.id}  {d.kind.value:<7}  {d.name}  вход {seen}  {state}")
            case "pair":
                pairing = auth.create_pairing(catalog)
                print(f"код сопряжения: {pairing.code} (действует 5 минут)")
            case "revoke":
                try:
                    auth.revoke(catalog, args.id)
                except KeyError as e:
                    print(e.args[0], file=sys.stderr)
                    return 1
                print(f"{args.id} отозвано")
    return 0


def cmd_gc(args: argparse.Namespace) -> int:
    """Очистка хранилища объектов. Можно и при работающем сервере: убирается только то, на
    что не ссылается ни съёмка, ни открытый пакет, и куски старше недели."""
    from photoranker.server.objects import ObjectStore

    data = data_dir(args).ensure()
    store = ObjectStore(data, max_object_bytes=1 << 30, max_chunk_bytes=64 << 20)
    with Catalog(data.catalog, backup_dir=data.backups) as catalog:
        r = store.collect_garbage(catalog)
    print(
        f"удалено объектов: {r['objects']}, кусков: {r['parts']}, лишних файлов: {r['strays']},"
        f" освобождено {r['bytes'] / 2**20:.1f} МБ; брошенных пакетов закрыто:"
        f" {r['abandoned_batches']}"
    )
    return 0


def cmd_fetch_geo(args: argparse.Namespace) -> int:
    """Справочник мест GeoNames для имён мест без интернета (docs/GROUPS.md, раздел 5)."""
    from photoranker import geo

    db = geo.fetch(args.dir, source=args.source or geo.SOURCE)
    g = geo.Gazetteer(db)
    print(f"справочник мест: {db} ({len(g._rows)} населённых пунктов, {g.version})")
    return 0


def cmd_backup(args: argparse.Namespace) -> int:
    """Онлайн-копия каталога (решения, разметка, устройства) — и при работающем сервере."""
    import sqlite3
    from datetime import datetime

    from photoranker.storage.catalog import SCHEMA_VERSION

    data = data_dir(args)
    if not data.catalog.exists():
        print(f"нет каталога {data.catalog}", file=sys.stderr)
        return 1
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.with_originals:
        from photoranker.server.backup import portable_backup

        target = args.to or data.backups / f"library-{stamp}"
        try:
            portable_backup(data, target)
        except (OSError, ValueError, sqlite3.Error) as e:
            print(e, file=sys.stderr)
            return 1
        print(f"копия библиотеки: {target}")
        return 0
    target = args.to or data.backups / f"catalog-v{SCHEMA_VERSION}-{stamp}.db"
    with Catalog(data.catalog, backup_dir=data.backups) as catalog:
        catalog.backup(target)
    print(f"копия каталога: {target}")
    return 0


def cmd_restore_backup(args: argparse.Namespace) -> int:
    import sqlite3

    from photoranker.server.backup import restore_backup

    try:
        restore_backup(args.source, args.to)
    except (OSError, ValueError, KeyError, sqlite3.Error) as e:
        print(e, file=sys.stderr)
        return 1
    print(f"библиотека восстановлена: {args.to}")
    return 0


def cmd_app_update(args: argparse.Namespace) -> int:
    """Опубликовать подписанные сборки приложения на ПК: сервер раздаст их устройствам."""
    from photoranker import __version__
    from photoranker.server.app_updates import UpdateError, publish

    data = data_dir(args).ensure()
    try:
        latest = publish(
            data.app_updates, args.bundle, version=args.version or __version__, notes=args.notes
        )
    except UpdateError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"опубликовано {latest['version']}: {', '.join(sorted(latest['platforms']))}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Вывод в файл или трубу — в кодировке системы (русская Windows — cp1251), а в сообщениях
    # есть знаки вне неё (σ, ×): такой знак становится «?», а не UnicodeEncodeError посреди
    # команды. В консоли и в UTF-8 ничего не меняется.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="photoranker", description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        default=None,
        help="файл каталога (по умолчанию $PHOTORANKER_LIBRARY или "
        "~/.local/share/photoranker/library.db, Windows — %%LOCALAPPDATA%%\\PhotoRanker)",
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
        "--workers",
        type=int,
        default=None,
        help="процессов (0 — в главном процессе; по умолчанию — по машине, pipeline.scheduler)",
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
    p.add_argument(
        "--models-dir", type=Path, help="каталог весов (по умолчанию models в кэше программы)"
    )
    p.add_argument("--device", default="auto", help="auto, cpu, cuda[:N] или dml[:N] (Windows)")
    p.add_argument(
        "--no-models", action="store_true", help="без процесса моделей: только стадии OpenCV"
    )
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser(
        "fetch-models", help="установить закреплённые версии всех моделей (сверка sha256)"
    )
    p.add_argument(
        "--models-dir", type=Path, help="каталог моделей (по умолчанию models в кэше программы)"
    )
    p.add_argument(
        "--from",
        dest="source",
        type=Path,
        help="взять файлы из этого каталога (сборка tools/export_onnx.py), а не из сети",
    )
    p.add_argument("--force", action="store_true", help="заменить, даже если файлы на месте")
    p.add_argument(
        "--own-build",
        action="store_true",
        help="принять свою сборку (--from): другой torch даёт другие байты — файл принимается, "
        "если собран из закреплённых весов закреплёнными инструментами (docs/MODELS.md)",
    )
    p.set_defaults(func=cmd_fetch_models)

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

    p = sub.add_parser("label", help="разметка съёмки в браузере (docs/LABELING.md)")
    p.add_argument("shoot")
    p.add_argument("--annotator", required=True, help="имя разметчика: оно станет именем файла")
    p.add_argument("--file", type=Path, help="по умолчанию data/labels/СЪЁМКА/РАЗМЕТЧИК.csv")
    p.add_argument("--host", default="127.0.0.1", help="по умолчанию только этот компьютер")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--cache", type=Path, help="кэш превью (по умолчанию previews в кэше)")
    p.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    p.set_defaults(func=cmd_label)

    for command, helptext in (
        ("serve", "служба: API v1 и страница отбора (с --network — устройства в сети)"),
        ("ui", "страница отбора в браузере — то же, что serve без сети"),
    ):
        p = sub.add_parser(command, help=helptext)
        p.add_argument(
            "--data", type=Path, help="каталог данных сервера (по умолчанию рядом с --library)"
        )
        p.add_argument(
            "--host",
            default="127.0.0.1",
            help="локальный слушатель — только адрес петли этого компьютера; сеть — --network",
        )
        p.add_argument("--port", type=int, default=8766)
        if command == "serve":
            p.add_argument(
                "--network", action="store_true", help="слушатель сети: HTTPS и сопряжение"
            )
            p.add_argument("--network-port", type=int, default=8767)
            p.add_argument("--name", help="имя сервера в сети (по умолчанию — имя компьютера)")
            p.add_argument("--strict", action="store_true", help="проверять каждый манифест схемой")
        p.add_argument("--no-browser", action="store_true", help="не открывать браузер")
        _vlm_arguments(p)
        p.add_argument(
            "--workers",
            type=int,
            default=None,
            help="процессов анализа (0 — в сервере; по умолчанию — по машине)",
        )
        p.add_argument(
            "--sharpness-mp",
            type=megapixels,
            default=DEFAULT_MAX_MEGAPIXELS,
            help="разрешение карты резкости для анализа и показа (по умолчанию 8)",
        )
        p.add_argument("--models-dir", type=Path, help="каталог моделей")
        p.add_argument("--device", default="auto", help="auto, cpu, cuda[:N] или dml[:N] (Windows)")
        p.add_argument("--no-models", action="store_true", help="без процесса моделей")
        p.add_argument(
            "--torch-python",
            type=Path,
            help="Python среды с torch для «Улучшить детали» (OSEDiff); по умолчанию "
            "$PHOTORANKER_TORCH_PYTHON или .venv-models рядом с исходниками",
        )
        p.add_argument(
            "--models-python",
            type=Path,
            help="Python процесса моделей (по умолчанию этот же; иначе $PHOTORANKER_MODELS_PYTHON)"
            " — например среда с onnxruntime-gpu (компонент CUDA приложения на ПК)",
        )
        p.add_argument(
            "--worker-memory",
            type=parse_size,
            default=12 << 30,
            help="предел памяти процесса анализа сверх его библиотек (Linux, macOS), например 12G",
        )
        if command == "serve":
            p.add_argument(
                "--stop-on-stdin-eof",
                action="store_true",
                help="плавно остановиться, когда закроется stdin (сервер, запущенный приложением "
                "на ПК: в Windows нет SIGTERM, а упавшее приложение закрывает трубу само)",
            )
        p.set_defaults(func=cmd_serve)

    p = sub.add_parser("fetch-geo", help="справочник мест GeoNames (имена мест без интернета)")
    p.add_argument("--dir", type=Path, help="куда (по умолчанию geo в кэше: ~/.cache/photoranker)")
    p.add_argument("--source", help="папка с выгрузками GeoNames вместо скачивания")
    p.set_defaults(func=cmd_fetch_geo)

    p = sub.add_parser("gc", help="очистка хранилища загруженных объектов")
    p.add_argument(
        "--data", type=Path, help="каталог данных сервера (по умолчанию рядом с --library)"
    )
    p.set_defaults(func=cmd_gc)

    p = sub.add_parser("backup", help="копия каталога (решения, разметка, устройства)")
    p.add_argument(
        "--data", type=Path, help="каталог данных сервера (по умолчанию рядом с --library)"
    )
    p.add_argument("--to", type=Path, help="файл копии (по умолчанию — в backups/ каталога данных)")
    p.set_defaults(func=cmd_backup)
    p.add_argument(
        "--with-originals",
        action="store_true",
        help="переносимая папка с каталогом и загруженными оригиналами",
    )

    p = sub.add_parser("restore-backup", help="восстановить переносимую копию в новую папку")
    p.add_argument("source", type=Path)
    p.add_argument("--to", type=Path, required=True)
    p.set_defaults(func=cmd_restore_backup)

    p = sub.add_parser("app-update", help="обновления приложения на ПК, которые раздаёт сервер")
    p.add_argument("action", choices=["publish"])
    p.add_argument(
        "bundle", type=Path, nargs="+",
        help="папки сборок: desktop/target-docker/release/bundle (Linux), "
        "desktop/target-docker/x86_64-pc-windows-msvc/release/bundle (Windows)",
    )  # fmt: skip
    p.add_argument("--version", help="версия (по умолчанию — версия пакета)")
    p.add_argument("--notes", default="", help="что нового")
    p.add_argument(
        "--data", type=Path, help="каталог данных сервера (по умолчанию рядом с --library)"
    )
    p.set_defaults(func=cmd_app_update)

    p = sub.add_parser("devices", help="устройства сервера: список, код сопряжения, отзыв")
    dsub = p.add_subparsers(dest="action", required=True)
    dsub.add_parser("list", help="сопряжённые устройства")
    dsub.add_parser("pair", help="новый код сопряжения (5 минут)")
    revoke = dsub.add_parser("revoke", help="отозвать устройство")
    revoke.add_argument("id")
    p.set_defaults(func=cmd_devices)

    p = sub.add_parser("eval", help="система против разметки команды: метрики из презентации")
    p.add_argument(
        "items",
        nargs="+",
        metavar="СЪЁМКА=РАЗМЕТКА",
        help="съёмки и их разметка (обычно сведённый final.csv); с --from-decisions — "
        "только имена съёмок",
    )
    p.add_argument("--details", action="store_true", help="по каждой колонке дефектов")
    p.add_argument("--profile", type=Path, help="параметры из калибровки (calibration.json)")
    p.add_argument("--ci", action="store_true", help="95 %% интервалы: бутстреп по сериям")
    p.add_argument("--rounds", type=int, default=1000, help="выборок бутстрепа")
    p.add_argument("--final", action="store_true", help="финальный замер: тестовые съёмки")
    p.add_argument("--split", type=Path, default=DEFAULT_SPLIT, help="файл жребия")
    p.add_argument(
        "--from-decisions",
        action="store_true",
        help="против решений фотографа в приложении, без разметки (завышено: он видел "
        "подсказки системы)",
    )
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("refine", help="спорные серии — выбор моделью VLM среди равноценных")
    p.add_argument("shoots", nargs="+", metavar="СЪЁМКА")
    _vlm_arguments(p)
    p.add_argument("--force", action="store_true", help="спросить и там, где ответ уже есть")
    p.set_defaults(func=cmd_refine)

    p = sub.add_parser("calibrate", help="подбор порогов и весов по разметке съёмок разработки")
    p.add_argument("items", nargs="+", metavar="СЪЁМКА=РАЗМЕТКА")
    p.add_argument(
        "--steps",
        default=",".join(STEPS),
        help=f"шаги через запятую (по умолчанию все: {','.join(STEPS)})",
    )
    p.add_argument(
        "--no-transfer",
        action="store_true",
        help="без проверки переносом (быстрее, но тогда не принимается ничего)",
    )
    p.add_argument("--split", type=Path, default=DEFAULT_SPLIT, help="файл жребия")
    p.add_argument(
        "--from-decisions",
        action="store_true",
        help="разметка — решения и несогласия фотографа в приложении (СЪЁМКА без файла): "
        "подбираются только веса порядка; подстройка под фотографа, не итоговые метрики",
    )
    p.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("data") / "labels" / "calibration.json",
        help="профиль и замеры",
    )
    p.set_defaults(func=cmd_calibrate)

    labels = sub.add_parser(
        "labels", help="разметка: шаблон, проверка, согласие (docs/LABELING.md)"
    )
    lsub = labels.add_subparsers(dest="labels_command", required=True)
    p = lsub.add_parser("template", help="шаблон файла разметки для съёмки")
    p.add_argument("shoot")
    p.add_argument("--annotator", required=True, help="имя разметчика: оно станет именем файла")
    p.add_argument("-o", "--out", type=Path, help="по умолчанию data/labels/СЪЁМКА/РАЗМЕТЧИК.csv")
    p.add_argument("--force", action="store_true", help="перезаписать существующий файл")
    p.set_defaults(func=cmd_labels_template)
    p = lsub.add_parser("check", help="проверить файл разметки")
    p.add_argument("file", type=Path)
    p.add_argument("--shoot", help="по умолчанию — имя папки файла")
    p.set_defaults(func=cmd_labels_check)
    p = lsub.add_parser("agree", help="согласие двух разметчиков на одной съёмке")
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--shoot", help="по умолчанию — имя папки первого файла")
    p.add_argument("--details", action="store_true", help="согласие по каждой колонке дефектов")
    p.set_defaults(func=cmd_labels_agree)
    p = lsub.add_parser("split", help="жребий: какие съёмки — тест (один раз, до настройки)")
    p.add_argument("shoots", nargs="+", help="все размеченные съёмки, кроме пилотной")
    p.add_argument("--test", type=int, default=4, help="сколько съёмок в тест (по умолчанию 4)")
    p.add_argument("--seed", type=int, help="зерно жребия (по умолчанию — случайное)")
    p.add_argument("-o", "--out", type=Path, default=DEFAULT_SPLIT)
    p.set_defaults(func=cmd_labels_split)

    args = parser.parse_args(argv)
    args.library_explicit = args.library is not None or "PHOTORANKER_LIBRARY" in os.environ
    args.library = args.library or default_library()
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\nпрервано; готовое сохранено, повторный запуск продолжит", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
