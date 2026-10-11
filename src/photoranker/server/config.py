"""Настройки службы (docs/SERVER.md): слушатели, сеть, пределы загрузки, анализ."""

import socket
from dataclasses import dataclass, field
from pathlib import Path

from photoranker.analysis.sharpness import DEFAULT_MAX_MEGAPIXELS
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
    # пределы загрузки (недоверенный ввод, docs/SERVER.md, раздел 6)
    max_object_bytes: int = 1 << 30
    max_chunk_bytes: int = 64 << 20
    max_batch_files: int = 100_000
    # анализ
    workers: int = 2
    sharpness_mp: float | None = DEFAULT_MAX_MEGAPIXELS
    models_dir: Path | None = None
    device: str = "auto"
    no_models: bool = False
