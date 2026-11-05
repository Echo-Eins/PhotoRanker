#!/usr/bin/env python3
"""Единый локальный прогон проверок; --e2e добавляет браузерные сценарии и восстановление."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.browser import find_chrome  # noqa: E402 — поиск Chrome — один с тестами


def run(*args: str, cwd: Path = ROOT) -> None:
    print(f"\n> {' '.join(args)}", flush=True)
    subprocess.run(args, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2e", action="store_true", help="нужен Chrome/Chromium")
    parser.add_argument(
        "--types", action="store_true", help="страницы типами (tools/js_types.py, нужен npx)"
    )
    args = parser.parse_args()
    node, cargo = shutil.which("node"), shutil.which("cargo")
    if node is None or cargo is None:
        parser.error("нужны Node.js >=22 и Rust из desktop/Cargo.toml в PATH")
    if args.e2e and find_chrome() is None:
        parser.error("для --e2e нужен Chrome/Chromium (PATH, обычное место, $PHOTORANKER_CHROME)")
    run(sys.executable, "--version")
    run(node, "--version")
    run(cargo, "--version")
    run(sys.executable, "-m", "ruff", "check", ".")
    run(sys.executable, "-m", "ruff", "format", "--check", ".")
    run(sys.executable, "-m", "mypy")
    scripts = sorted((ROOT / "src/photoranker/web/static/ui").rglob("*.js"))
    for script in scripts:
        run(node, "--check", str(script.relative_to(ROOT)))
    tests = sorted((ROOT / "tests/web").glob("*.test.mjs"))
    tests.append(ROOT / "tests/web/graphlayout_test.mjs")
    run(node, "--test", "--test-reporter=tap", *(str(p.relative_to(ROOT)) for p in tests))
    if args.types:
        run(sys.executable, str(ROOT / "tools" / "js_types.py"))
    run(sys.executable, "-m", "pytest", "-q")
    run(cargo, "fmt", "--all", "--check", cwd=ROOT / "desktop")
    run(cargo, "test", "--locked", "-p", "photoranker-desktop", cwd=ROOT / "desktop")
    run(
        cargo,
        "clippy",
        "--locked",
        "-p",
        "photoranker-desktop",
        "--all-targets",
        "--",
        "-D",
        "warnings",
        cwd=ROOT / "desktop",
    )
    if args.e2e:
        run(
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-m",
            "slow",
            "tests/test_ui_regressions.py",
            "tests/test_ui_design.py",
            "tests/test_ui_e2e.py",
            "tests/test_series_edit_e2e.py",
            "tests/test_web_e2e.py",
            "tests/test_atlas_e2e.py",
            "tests/test_atlas_live.py",
            "tests/test_restore.py",
        )


if __name__ == "__main__":
    main()
