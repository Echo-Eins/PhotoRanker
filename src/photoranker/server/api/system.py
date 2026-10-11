"""Здоровье, сведения о сервере, состояние (docs/SERVER.md, раздел 10)."""

import shutil
import subprocess
import time
from typing import Any

from fastapi import APIRouter, Request

from photoranker.pipeline.runner import code_version
from photoranker.server import jobs
from photoranker.server.api import services
from photoranker.server.app import principal

router = APIRouter(prefix="/api/v1", tags=["система"])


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
            "gpu": setup.runtime is not None,
            "faces": "faces" in roles,
            "focus": "focus" in roles,
        },
        "warnings": list(setup.warnings),
        "workers": s.config.workers,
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
    gpus = []
    for line in out.strip().splitlines():
        name, used, total, util = (x.strip() for x in line.split(","))
        gpus.append({"name": name, "memory_used_mb": int(used), "memory_total_mb": int(total),
                     "utilization": int(util)})  # fmt: skip
    return gpus


@router.get("/status")
def status(request: Request) -> dict[str, Any]:
    """Страница «Состояние»: очередь, видеокарта, место, размеры, последние ошибки."""
    s = services(request)
    data = s.config.data
    catalog = s.db.catalog()
    disk = shutil.disk_usage(data.root)
    recent = jobs.recent(catalog, 50)
    setup = s.setup()
    return {
        "uptime_s": round(time.time() - s.started_at),
        "version": code_version(),
        "jobs": {
            "queued": sum(j.state is jobs.JobState.QUEUED for j in recent),
            "running": [j.json() for j in recent if j.state is jobs.JobState.RUNNING],
            "failed": [j.json() for j in recent if j.state is jobs.JobState.FAILED][:20],
        },
        "models": {"available": setup.runtime is not None, "warnings": list(setup.warnings)},
        "gpu": _gpu(),
        "disk": {"path": str(data.root), "free_bytes": disk.free, "total_bytes": disk.total},
        "sizes": {
            "catalog_bytes": data.catalog.stat().st_size if data.catalog.exists() else 0,
            # по каталогу, а не обходом диска: объектов бывают десятки тысяч
            "objects_bytes": int(
                (catalog.fetch_one("SELECT coalesce(sum(byte_size), 0) FROM objects") or [0])[0]
            ),
        },
        "events": {"last_id": s.events.last_id},
    }
