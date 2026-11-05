"""Настройки службы (docs/SERVER.md): слушатели, сеть, пределы загрузки, анализ."""

import ipaddress
import socket
from dataclasses import dataclass, field
from pathlib import Path

from photoranker.analysis.sharpness import DEFAULT_MAX_MEGAPIXELS
from photoranker.imaging import MAX_PIXELS
from photoranker.server.datadir import DataDir, default_data_dir

LOCAL_PORT = 8766
NETWORK_PORT = 8767


def is_loopback(host: str) -> bool:
    """Адрес петли: 127.0.0.0/8, ::1 или localhost."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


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
    workers: int | None = None  # None — по машине (pipeline.scheduler)
    sharpness_mp: float | None = DEFAULT_MAX_MEGAPIXELS
    models_dir: Path | None = None
    geo_dir: Path | None = None  # справочник мест (fetch-geo); None — geo в кэше (paths)
    device: str = "auto"
    no_models: bool = False
    # интерпретатор среды с torch для OSEDiff («Улучшить детали», docs/RESTORE.md); None —
    # $PHOTORANKER_TORCH_PYTHON или .venv-models рядом с исходниками, если есть
    torch_python: Path | None = None
    # уточнение спорных серий моделью VLM (refine): сервер, совместимый с OpenAI; без модели —
    # выключено. Адрес не этого компьютера — только с vlm_allow_remote (на снимках люди);
    # vlm_min_vram — ГБ свободной видеопамяти, без которых не начинать (модель целиком в ней)
    vlm_url: str = "http://127.0.0.1:1234/v1"
    vlm_model: str = ""
    vlm_allow_remote: bool = False
    vlm_min_vram: float | None = None
    vlm_prompt: str = "ru"  # язык вопроса: ru или en (причина — всегда по-русски)
    vlm_crops: bool = True  # к кадрам — лицо главного человека крупно
    vlm_double_check: bool = True  # тот же вопрос в обратном порядке кадров; расхождение — ничья
    # остановиться, когда закроется stdin: так останавливает сервер приложение на ПК (в
    # Windows нет SIGTERM), и так же он уходит, если приложение упало
    stop_on_stdin_eof: bool = False

    def __post_init__(self) -> None:
        # Запрос на локальный слушатель — владелец без сопряжения, а заголовок Host (защита от
        # подмены DNS в браузере) подделает любой клиент: слушатель на сетевом адресе отдал бы
        # всей сети коды сопряжения, пути и решения.
        if not is_loopback(self.host):
            raise ValueError(
                f"локальный слушатель — только этот компьютер (127.0.0.1, ::1, localhost), а не "
                f"{self.host}: на нём входят без сопряжения. Устройствам сети — --network "
                "(HTTPS и вход кодом сопряжения)"
            )
