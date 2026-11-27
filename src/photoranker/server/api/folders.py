"""Папки этого компьютера — выбрать, что импортировать и куда экспортировать, без ввода пути
(docs/SERVER.md, раздел 11). Только локально: устройствам сети диск сервера не показывается.
"""

import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from photoranker.i18n import tr
from photoranker.ingest import SUPPORTED_SUFFIXES
from photoranker.server.app import LocalOnly

router = APIRouter(prefix="/api/v1", tags=["папки"])  # i18n: нет

MAX_ENTRIES = 20_000  # папка на сотни тысяч файлов не должна держать запрос


def clean_path(text: str) -> str:
    """Путь, как его вставляют: «Копировать как путь» Проводника берёт его в кавычки."""
    return text.strip().strip('"').strip("'").strip()


def _hidden(entry: os.DirEntry[str]) -> bool:
    if entry.name.startswith((".", "$")):
        return True
    if sys.platform == "win32":
        try:
            attrs = entry.stat(follow_symlinks=False).st_file_attributes
        except OSError:
            return True
        return bool(attrs & (stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM))
    return False


def places() -> list[dict[str, str]]:
    """С чего начать: папки снимков пользователя и диски (карты памяти — тоже диски). kind —
    вид места для кода страницы (pictures, desktop, downloads, home, drive, mount, root): имя
    переведено на язык запроса, сравнивать его нельзя."""
    home = Path.home()
    named = [
        ("pictures", tr("Изображения"), home / "Pictures"),
        ("pictures", tr("Изображения"), home / "Изображения"),  # i18n: нет — папка на диске
        ("pictures", tr("Изображения (OneDrive)"), home / "OneDrive" / "Pictures"),
        ("desktop", tr("Рабочий стол"), home / "Desktop"),
        ("downloads", tr("Загрузки"), home / "Downloads"),
        ("home", tr("Домашняя папка"), home),
    ]
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for kind, name, path in named:
        if path.is_dir() and str(path) not in seen:
            seen.add(str(path))
            out.append({"kind": kind, "name": name, "path": str(path)})
    if sys.platform == "win32":
        out.extend(
            {"kind": "drive", "name": tr("Диск {name}", name=d.rstrip(os.sep)), "path": d}
            for d in os.listdrives()
        )
    else:
        user = os.environ.get("USER", "")
        for base in (Path("/media") / user, Path("/run/media") / user, Path("/Volumes")):
            if base.is_dir():
                mounts = sorted(m for m in base.iterdir() if m.is_dir())
                out.extend({"kind": "mount", "name": m.name, "path": str(m)} for m in mounts)
        out.append({"kind": "root", "name": tr("Корень диска"), "path": "/"})
    return out


@router.get("/folders")
def folders(_: LocalOnly, path: str = "") -> dict[str, Any]:
    """Вложенные папки и число снимков прямо в папке; без пути — только места."""
    if not clean_path(path):
        return {"path": None, "parent": None, "folders": [], "images": 0, "places": places()}
    folder = Path(clean_path(path)).expanduser()
    if not folder.is_absolute():
        raise HTTPException(422, tr("нужен полный путь папки"))
    if not folder.is_dir():
        raise HTTPException(404, tr("нет такой папки: {path}", path=folder))
    names: list[str] = []
    images = 0
    truncated = False
    try:
        with os.scandir(folder) as entries:
            for k, entry in enumerate(entries):
                if k >= MAX_ENTRIES:
                    truncated = True
                    break
                if _hidden(entry):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=True):
                        names.append(entry.name)
                    elif Path(entry.name).suffix.lower() in SUPPORTED_SUFFIXES:
                        images += 1
                except OSError:
                    continue
    except PermissionError as e:
        raise HTTPException(403, tr("нет доступа к папке {path}", path=folder)) from e
    except OSError as e:
        raise HTTPException(422, tr("папка не читается: {error}", error=e.strerror or e)) from e
    names.sort(key=str.casefold)
    parent = folder.parent if folder.parent != folder else None
    return {
        "path": str(folder),
        "parent": None if parent is None else str(parent),
        "folders": [{"name": n, "path": str(folder / n)} for n in names],
        "images": images,
        "truncated": truncated,
        "places": places(),
    }


class RevealIn(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


@router.post("/folders/reveal")
def reveal(body: RevealIn, _: LocalOnly) -> dict[str, Any]:
    """Открыть папку в Проводнике (Finder, файловом менеджере) этого компьютера — после
    экспорта: страница браузера сама папку открыть не может."""
    folder = Path(clean_path(body.path)).expanduser()
    if not folder.is_dir():
        raise HTTPException(404, tr("нет такой папки: {path}", path=folder))
    if sys.platform == "win32":
        os.startfile(folder)  # папка этого компьютера, по запросу его владельца
    else:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen([opener, str(folder)], start_new_session=True)
    return {"ok": True}
