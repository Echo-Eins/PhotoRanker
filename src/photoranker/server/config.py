"""Настройки службы (docs/SERVER.md): слушатели, сеть, пределы загрузки, анализ."""

import socket
from dataclasses import dataclass, field
from pathlib import Path

from photoranker.analysis.sharpness import DEFAULT_MAX_MEGAPIXELS
from photoranker.imaging import MAX_PIXELS
from photoranker.server.datadir import DataDir, default_data_dir

LOCAL_PORT = 8766
NETWORK_PORT = 8767


@dataclass(frozen=True, slots=True)
class ServerConfig:
    data: DataDir = field(default_factory=lambda: DataDir(default_data_dir()))
    name: str = field(default_factory=lambda: socket.gethostname() or "PhotoRanker")
    host: str = "127.0.0.1"  # локальный слушатель — всегда только этот компьютер
    port: int = LOCAL_PORT
    network: bool = False  # слушатель сети (HTTPS) — только явно
    network_host: str = "0.0.0.0"
    network_port: int = NETWORK_PORT
    strict: bool = False  # каждый манифест проверяется схемой перед ответом (отладка клиентов)
    # пределы загрузки (недоверенный ввод, docs/SERVER.md, раздел 6)
    max_object_bytes: int = 1 << 30
    max_chunk_bytes: int = 64 << 20
    max_batch_files: int = 100_000
    max_pixels: int = MAX_PIXELS
    preview_cache_bytes: int = 4 << 30
    min_free_bytes: int = 1 << 30  # запас на диске: забитый диск роняет и каталог
    # предел адресного пространства процесса, проверяющего загруженные файлы (Linux, macOS),
    # сверх занятого библиотеками (pipeline.limits): декодирование кадра 400 Мп — 1,2 ГБ, с
    # переводом цвета через Pillow — вдвое больше
    sandbox_memory_bytes: int = 4 << 30
    # анализ: рабочие процессы читают и загруженные по сети кадры — с пределом адресного
    # пространства сверх библиотек (кадр 96 Мп — пик 3,5 ГиБ, 400 Мп — с запасом) и сроком на кадр
    worker_memory_bytes: int | None = 12 << 30
    task_timeout_s: float | None = 600.0
    workers: int = 2
    sharpness_mp: float | None = DEFAULT_MAX_MEGAPIXELS
    models_dir: Path | None = None
    geo_dir: Path | None = None  # справочник мест (fetch-geo); None — ~/.cache/photoranker/geo
    device: str = "auto"
    no_models: bool = False
    # интерпретатор среды с torch для OSEDiff («Улучшить детали», docs/RESTORE.md); None —
    # $PHOTORANKER_TORCH_PYTHON или .venv-models рядом с исходниками, если есть
    torch_python: Path | None = None
    # остановиться, когда закроется stdin: так останавливает сервер приложение на ПК (в
    # Windows нет SIGTERM), и так же он уходит, если приложение упало
    stop_on_stdin_eof: bool = False
