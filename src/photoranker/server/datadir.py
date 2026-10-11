"""Каталог данных сервера (docs/SERVER.md, раздел 2): каталог SQLite, хранилище объектов,
резервные копии, сертификат сети, журналы. В нём решения людей — это не кэш; права — 0700."""

import os
from dataclasses import dataclass
from pathlib import Path


def default_data_dir() -> Path:
    """$PHOTORANKER_DATA, иначе $XDG_DATA_HOME/photoranker (~/.local/share/photoranker);
    в Windows — %LOCALAPPDATA%\\PhotoRanker."""
    if env := os.environ.get("PHOTORANKER_DATA"):
        return Path(env)
    if os.name == "nt" and (local := os.environ.get("LOCALAPPDATA")):
        return Path(local) / "PhotoRanker"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "photoranker"


@dataclass(frozen=True, slots=True)
class DataDir:
    root: Path
    # Каталог — тот же файл, что у команд photoranker (--library, library.db по умолчанию):
    # сервер и командная строка видят одни и те же съёмки.
    catalog_path: Path | None = None

    @property
    def catalog(self) -> Path:
        return self.catalog_path or self.root / "library.db"

    @property
    def objects(self) -> Path:
        return self.root / "objects"

    @property
    def parts(self) -> Path:
        return self.objects / ".parts"

    @property
    def backups(self) -> Path:
        return self.root / "backups"

    @property
    def tls(self) -> Path:
        return self.root / "tls"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def atlas(self) -> Path:
        """Атлас: раскладки пространства, клетки и страницы миниатюр (docs/ATLAS.md)."""
        return self.root / "atlas"

    @property
    def app_updates(self) -> Path:
        """Подписанные сборки приложения на ПК — сервер раздаёт их сопряжённым устройствам."""
        return self.root / "app-updates"

    def ensure(self) -> DataDir:
        """Создать недостающее; каталог данных и ключи — только для владельца."""
        for path in (self.root, self.objects, self.parts, self.backups, self.tls, self.logs):
            path.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            for path in (self.root, self.tls):
                path.chmod(0o700)
        return self
