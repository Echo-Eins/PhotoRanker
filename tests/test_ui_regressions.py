"""Гонки интерфейса и сетевые отказы в настоящем браузере, без моделей анализа."""

import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest
import uvicorn

from photoranker.ingest import ingest_directory
from photoranker.server.app import create_app
from photoranker.server.config import ServerConfig
from photoranker.server.datadir import DataDir
from photoranker.server.services import start
from photoranker.storage.catalog import Catalog
from tests.conftest import real_rgb, write_jpeg
from tests.test_web_e2e import CHROME, NODE, free_port, wait_http

pytestmark = pytest.mark.slow


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_ui_races_and_network_failures(tmp_path: Path) -> None:
    source = tmp_path / "photos"
    write_jpeg(source / "small.jpg", real_rgb("astronaut")[::4, ::4])
    write_jpeg(source / "portrait.jpg", np.tile(real_rgb("astronaut"), (6, 1, 1)))
    other = tmp_path / "other"
    write_jpeg(other / "coffee.jpg", real_rgb("coffee"))
    path = tmp_path / "catalog.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, source)
        ingest_directory(catalog, other)
    port, debug_port = free_port(), free_port()
    services = start(
        ServerConfig(data=DataDir(tmp_path / "data", path), port=port, no_models=True),
        run_jobs=False,
        previews_dir=tmp_path / "previews",
    )
    app = create_app(services, local_hosts=[f"127.0.0.1:{port}"])
    host = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=host.run, daemon=True)
    thread.start()
    assert CHROME is not None and NODE is not None
    chrome = subprocess.Popen(
        [
            CHROME,
            "--headless=new",
            "--lang=ru-RU",
            "--accept-lang=ru-RU,ru",
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={tmp_path / 'chrome'}",
            "--no-first-run",
            "--disable-gpu",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_http(f"http://127.0.0.1:{port}/")
        wait_http(f"http://127.0.0.1:{debug_port}/json/version")
        result = subprocess.run(
            [
                NODE,
                str(Path(__file__).parent / "web/e2e_ui_regressions.mjs"),
                str(debug_port),
                f"http://127.0.0.1:{port}/",
                str(shoot.id),
            ],
            capture_output=True,
            encoding="utf-8",
            timeout=90,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        chrome.terminate()
        chrome.wait(timeout=15)
        host.should_exit = True
        thread.join(15)
        services.close()
