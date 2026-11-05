#!/usr/bin/env python3
"""Проверка страниц типами (TypeScript поверх JS, jsconfig.json) с храповиком: ошибок не
больше, чем записано здесь, иначе — список новых. Типы у страниц не объявлены (JSDoc —
по мере аннотирования), поэтому ноль недостижим сразу: почти всё — обращения к DOM через
EventTarget и Element без приведения типа. Снижая число, обновляйте BASELINE.

    tools/js_types.py            # сравнить с BASELINE
    tools/js_types.py --list     # все ошибки
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TYPESCRIPT = "typescript@5.9.3"
BASELINE = 169  # 2026-11-05: 149 — свойства DOM (TS2339), остальное — арифметика с bool
_ERROR = re.compile(r"^(?P<file>[^(]+)\((?P<line>\d+),\d+\): error (?P<code>TS\d+): (?P<text>.*)$")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="показать все ошибки")
    args = parser.parse_args()
    npx = shutil.which("npx")
    if npx is None:
        print("нужен Node.js (npx) в PATH", file=sys.stderr)
        return 2
    run = subprocess.run(
        [npx, "--yes", "-p", TYPESCRIPT, "tsc", "-p", "jsconfig.json"],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    errors = [m for line in run.stdout.splitlines() if (m := _ERROR.match(line.strip()))]
    if run.returncode not in (0, 1, 2) or (run.returncode and not errors):
        print(run.stdout[-2000:], run.stderr[-2000:], file=sys.stderr)
        return 2
    by_code: dict[str, int] = {}
    for m in errors:
        by_code[m["code"]] = by_code.get(m["code"], 0) + 1
    print(
        f"ошибок типов: {len(errors)} (храповик {BASELINE}); "
        + ", ".join(f"{c} — {n}" for c, n in sorted(by_code.items(), key=lambda x: -x[1]))
    )
    if args.list or len(errors) > BASELINE:
        for m in errors:
            print(f"  {m['file']}:{m['line']} {m['code']} {m['text'][:140]}")
    if len(errors) > BASELINE:
        print(f"стало больше, чем {BASELINE}: новые ошибки — выше", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
