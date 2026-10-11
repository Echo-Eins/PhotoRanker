"""Обновление приложения на ПК через свой сервер (docs/DESKTOP.md, раздел 10): без
интернета. Сборки подписаны ключом выпуска (minisign плагина обновлений Tauri; открытый
ключ — в самом приложении), сервер их только хранит и раздаёт сопряжённым устройствам.

    photoranker app-update publish desktop/target-docker/release/bundle \\
        desktop/target-docker/x86_64-pc-windows-msvc/release/bundle --notes "…"

кладёт в `<каталог данных>/app-updates/` файлы установщиков и `latest.json`:
`{version, notes, pub_date, platforms: {"linux-x86_64": {signature, file}, …}}`.
"""

import json
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

LATEST = "latest.json"
# какой файл сборки — для какой системы (Tauri: {{target}}-{{arch}})
BUNDLES = {
    "linux-x86_64": ("appimage", ".AppImage"),
    "windows-x86_64": ("nsis", "-setup.exe"),
}
_NAME = re.compile(r"^[\w.\-]+$")


class UpdateError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Offer:
    version: str
    notes: str
    pub_date: str
    file: str
    signature: str


def publish(
    store: Path, bundle_dirs: Path | list[Path], *, version: str, notes: str = ""
) -> dict[str, Any]:
    """Скопировать подписанные сборки (`*.sig` рядом) и записать `latest.json`. Неподписанная
    сборка не публикуется: приложение такую всё равно не поставит."""
    try:
        Version(version)
    except InvalidVersion as e:
        raise UpdateError(f"версия {version!r} не разобрать") from e
    store.mkdir(parents=True, exist_ok=True)
    dirs = [bundle_dirs] if isinstance(bundle_dirs, Path) else list(bundle_dirs)
    platforms: dict[str, dict[str, str]] = {}
    for platform, (sub, suffix) in BUNDLES.items():
        found = [
            f
            for d in dirs
            if (d / sub).is_dir()
            for f in sorted((d / sub).glob(f"*{version}*{suffix}"))
        ]
        for f in found:
            sig = f.with_name(f.name + ".sig")
            if not sig.is_file():
                raise UpdateError(f"{f.name}: нет подписи {sig.name} — сборка без ключа выпуска")
            shutil.copy2(f, store / f.name)
            platforms[platform] = {"signature": sig.read_text().strip(), "file": f.name}
    if not platforms:
        where = ", ".join(str(d) for d in dirs)
        raise UpdateError(f"в {where} нет сборок версии {version} (appimage, nsis)")
    latest = {
        "version": version,
        "notes": notes,
        "pub_date": datetime.now(UTC).isoformat(timespec="seconds"),
        "platforms": platforms,
    }
    tmp = store / (LATEST + ".tmp")
    tmp.write_text(json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(store / LATEST)
    return latest


def offer(store: Path, target: str, arch: str, current: str) -> Offer | None:
    """Новее ли опубликованная версия, чем у устройства, — для его системы."""
    path = store / LATEST
    if not path.is_file():
        return None
    latest = json.loads(path.read_text(encoding="utf-8"))
    entry = latest.get("platforms", {}).get(f"{target}-{arch}")
    if entry is None:
        return None
    try:
        if Version(latest["version"]) <= Version(current):
            return None
    except InvalidVersion:
        return None
    return Offer(
        latest["version"],
        latest.get("notes", ""),
        latest["pub_date"],
        entry["file"],
        entry["signature"],
    )


def file_path(store: Path, name: str) -> Path | None:
    """Файл сборки по имени — только опубликованный, без путей."""
    if not _NAME.fullmatch(name) or name == LATEST:
        return None
    p = store / name
    return p if p.is_file() else None
