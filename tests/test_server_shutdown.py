"""Остановка службы при открытом потоке событий (docs/SERVER.md, раздел 8): окно приложения
и страницы держат SSE постоянно; остановка обязана пройти за секунды, а не ждать, пока
клиенты сами отключатся (раньше — ждала вечно, и не доходила до заданий). Останавливают
SIGTERM, а в Windows, где его нет, — закрытие stdin (так останавливает свой сервер приложение
на ПК); оба пути ведут в одну и ту же плавную остановку."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from tests.test_web_e2e import free_port

BY_STDIN = os.name == "nt"


def test_graceful_stop_with_open_event_stream(tmp_path: Path) -> None:
    port = free_port()
    cmd = [
        sys.executable, "-m", "photoranker.cli", "--library", str(tmp_path / "lib.db"),
        "serve", "--data", str(tmp_path / "data"), "--port", str(port), "--no-browser",
        "--no-models", "--workers", "0", *(["--stop-on-stdin-eof"] if BY_STDIN else []),
    ]  # fmt: skip
    server = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if BY_STDIN else None,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 60
        while True:
            try:
                if httpx.get(f"{base}/api/v1/health", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            assert server.poll() is None, server.stderr.read().decode() if server.stderr else ""
            assert time.monotonic() < deadline, "сервер не поднялся"
            time.sleep(0.2)
        opened = threading.Event()
        ended = threading.Event()

        def listen() -> None:
            try:
                with httpx.stream("GET", f"{base}/api/v1/events", timeout=None) as r:
                    for _ in r.iter_raw():
                        opened.set()
            except httpx.HTTPError:
                pass
            ended.set()

        threading.Thread(target=listen, daemon=True).start()
        assert opened.wait(10), "поток событий не открылся"
        started = time.monotonic()
        if BY_STDIN:
            assert server.stdin is not None
            server.stdin.close()
        else:
            server.send_signal(signal.SIGTERM)
        server.wait(timeout=30)
        assert time.monotonic() - started < 15, "остановка ждала клиентов"
        assert server.returncode == 0
        assert ended.wait(5), "поток событий не закрыт сервером"
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()
