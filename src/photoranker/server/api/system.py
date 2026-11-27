"""Здоровье, сведения о сервере, состояние (docs/SERVER.md, раздел 10)."""

import shutil
import subprocess
import time
from typing import Any

from fastapi import APIRouter, Request

from photoranker.i18n import stored
from photoranker.pipeline.runner import code_version
from photoranker.server import jobs
from photoranker.server.api import services
from photoranker.server.app import LocalOnly, principal

router = APIRouter(prefix="/api/v1", tags=["система"])  # i18n: нет


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    """Без входа: жив ли сервер и какой версии."""
    return {"status": "ok", "version": code_version(), "name": services(request).config.name}


@router.get("/server")
def server(request: Request) -> dict[str, Any]:
    s = services(request)
    p = principal(request)
    cert = s.certificate
    return {
        "name": s.config.name,
        "version": code_version(),
        "server_id": s.db.catalog().setting("server_id"),
        "local": p.local,
        "device": None if p.device is None else {"id": p.device.id, "name": p.device.name},
        "network": {
            "enabled": s.config.network,
            "port": s.config.network_port if s.config.network else None,
            "fingerprint": None if cert is None else cert.fingerprint,
        },
    }


@router.get("/env")
def env(request: Request) -> dict[str, Any]:
    """Что доступно для анализа на этой машине — для страницы."""
    s = services(request)
    setup = s.setup()
    roles = [st.provides.name for st in setup.pipeline.order]
    return {
        "version": code_version(),
        "models": {
            "available": setup.runtime is not None,
            # None: наличие файлов моделей не доказывает готовность GPU. Проверка
            # исполнителя происходит в изолированном процессе при запуске анализа.
            "gpu": False if setup.runtime is None or setup.runtime.device == "cpu" else None,
            "device_requested": setup.runtime.device if setup.runtime else None,
            "faces": "faces" in roles,
            "focus": "focus" in roles,
        },
        # пишет настройка анализа по-русски (без языка запроса) — перевод при выдаче
        "warnings": [stored(w) for w in setup.warnings],
        "notes": [stored(n) for n in setup.notes],
        "workers": s.config.workers,
        "capabilities": {
            "path_import": principal(request).local,
            "copy_export": principal(request).local,
            "vlm": bool(s.config.vlm_model),  # уточнение спорных серий моделью
        },
    }


def _gpu() -> list[dict[str, Any]]:
    """Видеопамять по nvidia-smi; нет NVIDIA — пусто."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout
    except subprocess.SubprocessError, OSError:
        return []

    def number(value: str) -> int | None:
        try:
            parsed = int(value)
        except ValueError:
            return None
        return parsed if parsed >= 0 else None

    gpus = []
    for line in out.strip().splitlines():
        fields = [x.strip() for x in line.rsplit(",", 3)]
        if len(fields) != 4:
            continue
        name, used, total, util = fields
        usage = number(util)
        gpus.append({"name": name, "memory_used_mb": number(used), "memory_total_mb": number(total),
                     "utilization": usage if usage is None or usage <= 100 else None})  # fmt: skip
    return gpus


@router.get("/status")
def status(request: Request) -> dict[str, Any]:
    """Страница «Состояние»: очередь, видеокарта, место, размеры, последние ошибки."""
    from photoranker.server.api.shoots import job_json

    s = services(request)
    data = s.config.data
    catalog = s.db.catalog()
    disk = shutil.disk_usage(data.root)
    recent = jobs.recent(catalog, 50)
    setup = s.setup()

    def one(sql: str) -> int:
        row = catalog.fetch_one(sql)
        return int(row[0]) if row is not None else 0

    return {
        "uptime_s": round(time.time() - s.started_at),
        "version": code_version(),
        "jobs": {
            "queued": sum(j.state is jobs.JobState.QUEUED for j in recent),
            "running": [job_json(request, j) for j in recent if j.state is jobs.JobState.RUNNING],
            "failed": [job_json(request, j) for j in recent if j.state is jobs.JobState.FAILED][
                :20
            ],
        },
        "models": {
            "available": setup.runtime is not None,
            "warnings": [stored(w) for w in setup.warnings],
            "notes": [stored(n) for n in setup.notes],
        },
        "gpu": _gpu(),
        "disk": {
            "path": str(data.root) if principal(request).local else None,
            "free_bytes": disk.free,
            "total_bytes": disk.total,
            "reserve_bytes": s.objects.min_free_bytes,
        },
        "sizes": {
            "catalog_bytes": data.catalog.stat().st_size if data.catalog.exists() else 0,
            # по каталогу, а не обходом диска: объектов бывают десятки тысяч
            "objects_bytes": one("SELECT coalesce(sum(byte_size), 0) FROM objects"),
            "parts_bytes": one("SELECT coalesce(sum(received), 0) FROM object_parts"),
        },
        "uploads": {
            "objects": one("SELECT count(*) FROM objects"),
            "unreadable": one("SELECT count(*) FROM objects WHERE error IS NOT NULL"),
            "open_batches": one("SELECT count(*) FROM batches WHERE state = 'open'"),
        },
        "events": {"last_id": s.events.last_id},
    }


@router.post("/gc")
def collect_garbage(request: Request, _: LocalOnly) -> dict[str, Any]:
    """Очистка хранилища объектов — заданием (по одному с анализом: обе работы — диск)."""
    from photoranker.server.api.shoots import job_json

    s = services(request)
    job = jobs.submit(s.db.catalog(), jobs.JobKind.GC, None, {})
    s.runner.wake()
    return {"job": job_json(request, job)}
