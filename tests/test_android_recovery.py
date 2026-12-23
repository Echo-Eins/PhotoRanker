"""Опциональная проверка на выделенном тестовом эмуляторе с установленным debug APK."""

import json
import os
import shlex
import subprocess
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlencode

import pytest
import uvicorn

from photoranker.server.app import create_app
from tests.server_env import H, server
from tests.test_server_upload import SHARPNESS_ONLY, h, jpeg
from tests.test_web_e2e import free_port


@pytest.mark.slow
def test_android_restores_interrupted_upload(tmp_path: Path) -> None:
    serial = os.environ.get("PHOTORANKER_TEST_EMULATOR", "")
    if not serial.startswith("emulator-"):
        pytest.skip("нужен выделенный PHOTORANKER_TEST_EMULATOR с debug APK")
    pkg = "org.photoranker.app"

    def adb(*args: str, data: bytes | None = None, check: bool = True) -> bytes:
        return subprocess.run(
            ["adb", "-s", serial, *args], input=data, capture_output=True, check=check, timeout=30
        ).stdout

    def shell(*args: str, data: bytes | None = None, check: bool = True) -> bytes:
        return adb("shell", shlex.join(args), data=data, check=check)

    def read(name: str) -> bytes:
        return shell("run-as", pkg, "cat", "files/" + name, check=False)

    def write(name: str, body: bytes) -> None:
        shell("run-as", pkg, "sh", "-c", "cat > files/" + name, data=body)

    def launch() -> None:
        shell("am", "start", "-n", pkg + "/.MainActivity")

    if read("imports.json").startswith(b"{"):
        pytest.fail("для проверки нужен чистый тестовый профиль без сохранённых отправок")
    port = free_port()
    photo = jpeg(tmp_path, "recover.jpg", "coffee")
    with server(tmp_path, lambda: SHARPNESS_ONLY, network=True, network_port=port) as (s, client):
        cert = s.certificate
        assert cert is not None
        listener = uvicorn.Server(
            uvicorn.Config(
                create_app(s, local_hosts=["127.0.0.1"]),
                host="127.0.0.1",
                port=port,
                ssl_certfile=str(cert.cert),
                ssl_keyfile=str(cert.key),
                lifespan="off",
                log_level="warning",
            )
        )
        thread = threading.Thread(target=listener.run, daemon=True)
        thread.start()
        try:
            adb("reverse", f"tcp:{port}", f"tcp:{port}")
            pair = client.post("/api/v1/pairings", headers=H).json()
            query = urlencode(
                {
                    "code": pair["code"],
                    "fp": cert.fingerprint,
                    "name": "QA",
                    "port": port,
                    "hosts": "127.0.0.1",
                }
            )
            shell(
                "am",
                "start",
                "-n",
                pkg + "/.MainActivity",
                "-a",
                "android.intent.action.VIEW",
                "-d",
                "photoranker://pair?" + query,
            )
            sid = s.db.catalog().setting("server_id")
            assert sid
            deadline = time.monotonic() + 55
            while sid.encode() not in read("servers.json"):
                assert time.monotonic() < deadline, "эмулятор не сопряжён"
                time.sleep(0.5)
            shell("am", "force-stop", pkg)
            # adb shell на Windows может оборвать бинарный stdin на первом Ctrl+Z.
            staged = "/data/local/tmp/photoranker-" + uuid.uuid4().hex + ".jpg"
            original = tmp_path / "device-input.jpg"
            original.write_bytes(photo)
            adb("push", str(original), staged)
            try:
                # shell читает файл из своей папки, run-as пишет в папку приложения.
                adb("shell", f"cat {staged} | run-as {pkg} sh -c 'cat > files/recover.jpg'")
            finally:
                shell("rm", staged)
            spec = {
                "id": uuid.uuid4().hex,
                "serverId": sid,
                "shootName": "Recovery",
                "shootId": None,
                "sourceLabel": "QA",
                "createdAt": "2026-01-01T10:00:00Z",
                "items": [
                    {
                        "uri": f"file:///data/data/{pkg}/files/recover.jpg",
                        "clientPath": "DCIM/recover.jpg",
                        "size": len(photo),
                        "mtime": None,
                    }
                ],
            }
            write(
                "imports.json",
                json.dumps({"imports": [{"spec": spec, "state": "RUNNING"}]}).encode(),
            )
            launch()
            deadline = time.monotonic() + 75
            while True:
                (record,) = json.loads(read("imports.json"))["imports"]
                if record["state"] == "DONE":
                    break
                assert record["state"] in ("QUEUED", "RUNNING") and time.monotonic() < deadline, (
                    record
                )
                time.sleep(0.5)
            assert record["report"]["shootId"]
            assert record["report"]["errors"] == []
            assert s.objects.path(h(photo)).read_bytes() == photo
        finally:
            shell("am", "force-stop", pkg, check=False)
            adb("reverse", "--remove", f"tcp:{port}", check=False)
            s.events.close()
            listener.should_exit = True
            thread.join(10)
