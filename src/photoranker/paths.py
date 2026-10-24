"""Где программа хранит своё: данные (каталог съёмок, хранилище загрузок, решения людей —
не кэш) и кэш (превью, модели, справочник мест — восстановимое).

Linux и macOS — каталоги XDG: $XDG_DATA_HOME/photoranker (~/.local/share/photoranker) и
$XDG_CACHE_HOME/photoranker (~/.cache/photoranker). Windows — %LOCALAPPDATA%\\PhotoRanker и
его Cache: там же держит свой сервер приложение на ПК, и сервер, запущенный руками, видит
те же съёмки. Прежние места Windows (~\\.local\\share\\photoranker, ~\\.cache\\photoranker —
до 2026-10-24) читаются, пока на новом месте ничего нет: каталог и скачанные модели не
теряются."""

import os
from pathlib import Path

APP = "PhotoRanker"


def _windows_root() -> Path | None:
    """%LOCALAPPDATA%\\PhotoRanker; не Windows — None."""
    if os.name != "nt":
        return None
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / APP if local else None


def _xdg(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable) or default) / "photoranker"


def data_dir() -> Path:
    """Каталог данных: $PHOTORANKER_DATA, иначе место системы (см. модуль)."""
    if env := os.environ.get("PHOTORANKER_DATA"):
        return Path(env)
    xdg = _xdg("XDG_DATA_HOME", Path.home() / ".local" / "share")
    root = _windows_root()
    if root is None:
        return xdg
    if not (root / "library.db").exists() and (xdg / "library.db").exists():
        return xdg  # прежнее место Windows: каталог там, на новом месте его ещё нет
    return root


def cache_dir(name: str) -> Path:
    """Подкаталог кэша: previews, models, geo."""
    xdg = _xdg("XDG_CACHE_HOME", Path.home() / ".cache") / name
    root = _windows_root()
    if root is None:
        return xdg
    new = root / "Cache" / name
    return xdg if not new.exists() and xdg.is_dir() else new
