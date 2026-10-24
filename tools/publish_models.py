#!/usr/bin/env python3
"""Публикация моделей сборки в релиз GitHub (docs/MODELS.md, «Публикация»): после неё
`photoranker fetch-models` ставит YOLO26, DINOv2, SigLIP 2 и Restormer без каталога сборки.

    .venv/bin/python tools/publish_models.py check КАТАЛОГ_СБОРКИ
    .venv/bin/python tools/publish_models.py release КАТАЛОГ_СБОРКИ --tag models-2026-10 \
        [--repin] [--yes]

check — что из моделей сборки есть в каталоге и годится ли: совпадает с закреплённым
хэшем (pinned), своя сборка из закреплённых весов и инструментов (own — публикуется только
с --repin: тогда закреплённым становится её хэш) или не годится. release без --yes —
только план; с --yes — релиз через GitHub CLI (gh, `gh auth login`), затем ссылки и (при
--repin) новые хэши — в src/photoranker/assets.py: их остаётся проверить и закоммитить.

Лицензии весов в описании релиза: YOLO26 — AGPL-3.0 (Ultralytics), DINOv2 и SigLIP 2 —
Apache-2.0 (Meta, Google), Restormer — MIT; проект — AGPL-3.0.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from photoranker.assets import (  # noqa: E402
    ALL_ASSETS,
    Asset,
    AssetError,
    check_own_build,
    sha256_of,
)

ASSETS_PY = ROOT / "src" / "photoranker" / "assets.py"


@dataclass(frozen=True)
class Item:
    asset: Asset
    path: Path | None
    status: str  # pinned | own | foreign | absent
    digest: str | None
    note: str = ""


def plan(folder: Path) -> list[Item]:
    out = []
    for asset in (a for a in ALL_ASSETS if a.built_from is not None):
        path = folder / asset.name
        if not path.is_file():
            out.append(Item(asset, None, "absent", None))
            continue
        digest = sha256_of(path)
        if digest == asset.sha256:
            out.append(Item(asset, path, "pinned", digest))
            continue
        if not asset.name.endswith(".onnx"):
            # словарь тем — вместе с моделью тех же весов из этого же каталога
            twin = next(
                (i for i in out if i.asset.built_from == asset.built_from and i.status in GOOD),
                None,
            )
            if twin is None:
                out.append(Item(asset, path, "foreign", digest, "нет годной модели тех же весов"))
            else:
                out.append(Item(asset, path, "own", digest, f"вместе с {twin.asset.name}"))
            continue
        try:
            record = check_own_build(asset, path, folder)
        except AssetError as e:
            out.append(Item(asset, path, "foreign", digest, str(e)))
            continue
        out.append(Item(asset, path, "own", digest, f"torch {record.get('torch', '—')}"))
    return out


GOOD = ("pinned", "own")


def rewrite_assets(text: str, release: str, published: set[str], repins: dict[str, str]) -> str:
    """Ссылка на релиз, что в нём есть, и новые закреплённые хэши (при --repin)."""
    text = re.sub(
        r"^_RELEASE: str \| None = .*$", f'_RELEASE: str | None = "{release}"', text, flags=re.M
    )
    names = ", ".join(f'"{n}"' for n in sorted(published))
    text = re.sub(
        r"^_PUBLISHED: frozenset\[str\] = .*$",
        f"_PUBLISHED: frozenset[str] = frozenset({{{names}}})",
        text,
        flags=re.M,
    )
    for old, new in repins.items():
        if text.count(old) != 1:
            raise SystemExit(f"закреплённый хэш {old[:16]}… в assets.py не один — правьте руками")
        text = text.replace(old, new)
    return text


def notes(items: list[Item]) -> str:
    rows = "\n".join(
        f"| `{i.asset.name}` | {i.asset.license} | `{i.digest}` | {i.asset.source} |" for i in items
    )
    return (
        "Модели сборки PhotoRanker (tools/export_onnx.py) из закреплённых исходных весов; "
        "ставятся `photoranker fetch-models`, хэши — в src/photoranker/assets.py.\n\n"
        "| Файл | Лицензия | sha256 | Что это |\n|---|---|---|---|\n" + rows + "\n\n"
        "YOLO26 — AGPL-3.0 (Ultralytics), DINOv2 и SigLIP 2 — Apache-2.0 (Meta AI, Google), "
        "Restormer — MIT (Zamir и др.). Проект — AGPL-3.0.\n"
    )


def repository() -> str:
    url = subprocess.run(
        ["git", "-C", str(ROOT), "remote", "get-url", "origin"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    m = re.search(r"github\.com[/:]([^/]+/[^/.]+)", url)
    if not m:
        raise SystemExit(f"origin — не GitHub: {url}; укажите --repo ВЛАДЕЛЕЦ/ИМЯ")
    return m.group(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check")
    p.add_argument("folder", type=Path)
    p = sub.add_parser("release")
    p.add_argument("folder", type=Path)
    p.add_argument("--tag", required=True)
    p.add_argument("--repo", help="ВЛАДЕЛЕЦ/ИМЯ; по умолчанию — origin")
    p.add_argument("--repin", action="store_true", help="своя сборка становится закреплённой")
    p.add_argument("--yes", action="store_true", help="выпустить релиз (без — только план)")
    args = parser.parse_args()

    items = plan(args.folder)
    for i in items:
        extra = f" — {i.note}" if i.note else ""
        print(f"  {i.status:<8} {i.asset.name}{extra}")
    if args.command == "check":
        return 0
    ready = [i for i in items if i.status == "pinned" or (i.status == "own" and args.repin)]
    blocked = [i for i in items if i.status == "foreign" or (i.status == "own" and not args.repin)]
    if blocked:
        names = ", ".join(i.asset.name for i in blocked)
        print(f"не публикуются: {names} (своя сборка — только с --repin)", file=sys.stderr)
    if not ready:
        print("публиковать нечего", file=sys.stderr)
        return 1
    repo = args.repo or repository()
    release = f"https://github.com/{repo}/releases/download/{args.tag}"
    repins = {i.asset.sha256: i.digest for i in ready if i.status == "own" and i.digest}
    print(f"релиз {args.tag} в {repo}: {len(ready)} файлов; ссылки — {release}/…")
    if repins:
        print(f"новые закреплённые хэши: {len(repins)} (своя сборка становится сборкой проекта)")
    if not args.yes:
        print("план; выпустить — с --yes")
        return 0
    gh = shutil.which("gh")
    if gh is None:
        raise SystemExit("нужен GitHub CLI: https://cli.github.com, затем gh auth login")
    with tempfile.TemporaryDirectory() as tmp:
        body = Path(tmp) / "notes.md"
        body.write_text(notes(ready), encoding="utf-8")
        files = [str(i.path) for i in ready if i.path is not None]
        subprocess.run(
            [gh, "release", "create", args.tag, "--repo", repo, "--title",
             f"Модели {args.tag}", "--notes-file", str(body), *files],
            check=True,
        )  # fmt: skip
    text = ASSETS_PY.read_text(encoding="utf-8")
    ASSETS_PY.write_text(
        rewrite_assets(text, release, {i.asset.name for i in ready}, repins), encoding="utf-8"
    )
    print(f"ссылки{' и хэши' if repins else ''} — в {ASSETS_PY}: проверьте и закоммитьте")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
