"""Журналы сервера: файл с ротацией (10 МБ × 5) и stderr. Токенов, кодов и путей клиента в
журнале нет — их не пишет ни один модуль сервера."""

import logging
import logging.handlers
from pathlib import Path

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup(directory: Path, *, level: int = logging.INFO) -> logging.Handler:
    directory.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        directory / "server.log", maxBytes=10 << 20, backupCount=5, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter(FORMAT))
    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(handler)
    if not any(isinstance(h, logging.StreamHandler) and h is not handler for h in root.handlers):
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        console.setLevel(logging.WARNING)
        root.addHandler(console)
    return handler
