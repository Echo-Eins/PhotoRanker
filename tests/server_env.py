"""Сервер для тестов: временный каталог данных, свой конвейер анализа, клиент TestClient.

Локальный слушатель — base_url http://testserver (Host — testserver); слушатель сети —
https://testserver:8767: приложение различает их по порту, как настоящий сервер."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.server.app import create_app
from photoranker.server.config import NETWORK_PORT, ServerConfig
from photoranker.server.datadir import DataDir
from photoranker.server.services import Services, start

H = {"X-PhotoRanker": "1"}
NETWORK_URL = f"https://testserver:{NETWORK_PORT}"


@contextmanager
def server(
    root: Path,
    setup: Callable[[], AnalysisSetup] | None = None,
    *,
    catalog: Path | None = None,
    network: bool = False,
    workers: int = 0,
    display: Pipeline | None = None,
    **overrides: Any,
) -> Iterator[tuple[Services, TestClient]]:
    """overrides — поля ServerConfig (пределы загрузки и прочее)."""
    config = ServerConfig(
        data=DataDir(root / "data", catalog),
        network=network,
        workers=workers,
        name="Тест-ПК",
        **overrides,
    )
    services = start(config, setup=setup, previews_dir=root / "previews", display=display)
    app = create_app(services, local_hosts=["testserver"])
    try:
        with TestClient(app) as client:
            yield services, client
    finally:
        services.close()


@contextmanager
def live_server(
    root: Path, setup: Callable[[], AnalysisSetup] | None = None
) -> Iterator[tuple[Services, str]]:
    """Настоящий uvicorn на свободном порту — для того, что TestClient не умеет: потоки
    событий с разрывом соединения, обрыв загрузки посреди куска."""
    import socket
    import threading
    import time

    import httpx
    import uvicorn

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = ServerConfig(data=DataDir(root / "data"), port=port, workers=0, name="Тест-ПК")
    services = start(config, setup=setup, previews_dir=root / "previews")
    app = create_app(services, local_hosts=[f"127.0.0.1:{port}"])
    uv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10
    while True:
        try:
            if httpx.get(f"{url}/api/v1/health", timeout=1).status_code == 200:
                break
        except httpx.TransportError:
            pass
        if time.monotonic() > deadline:
            raise RuntimeError("сервер не поднялся")
        time.sleep(0.05)
    try:
        yield services, url
    finally:
        uv.should_exit = True
        thread.join(10)
        services.close()
