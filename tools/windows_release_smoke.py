"""Проверка установленного runtime. Запускается его python.exe из windows_release.ps1."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import photoranker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("seed", "verify"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    runtime = Path(sys.executable).parent.parent
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    data = args.work / "data"
    dest = args.work / "export"
    source = args.work / "source"
    env = dict(
        os.environ,
        PHOTORANKER_DATA=str(data),
        PHOTORANKER_MODELS_DIR=str(runtime / "models"),
        PHOTORANKER_GEO_DIR=str(runtime / "geo"),
        PHOTORANKER_CACHE=str(args.work / "cache"),
    )
    cmd = [
        sys.executable,
        "-m",
        "photoranker",
        "--library",
        str(data / "library.db"),
        "serve",
        "--data",
        str(data),
        "--port",
        str(port),
        "--no-browser",
        "--stop-on-stdin-eof",
        "--workers",
        "1",
    ]

    def api(path: str, body: object = None, method: str | None = None) -> Any:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v1/{path}",
            data=None if body is None else json.dumps(body).encode(),
            method=method,
            headers={"Content-Type": "application/json", "X-PhotoRanker": "1"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)

    def wait(job_id: int) -> Any:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            job = api(f"jobs/{job_id}")["job"]
            if job["state"] == "done":
                return job["result"]
            if job["state"] not in ("queued", "running"):
                raise RuntimeError(job)
            time.sleep(0.5)
        raise TimeoutError(job_id)

    with (args.work / (args.phase + ".log")).open("wb") as log:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, env=env
        )
        try:
            deadline = time.monotonic() + 90
            while True:
                try:
                    api("health")
                    break
                except OSError:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise
                    time.sleep(0.25)
            if args.phase == "seed":
                imported = wait(api("shoots", {"name": "Smoke", "path": str(source)})["job"]["id"])
                if imported["added"] != 1 or imported["failed_total"]:
                    raise RuntimeError(imported)
            (shoot,) = api("shoots")["shoots"]
            endpoint = f"shoots/{shoot['id']}"
            (photo,) = api(endpoint + "/photos?warm=false")["photos"]
            if args.phase == "seed":
                api(
                    endpoint + "/decisions",
                    {"items": [{"photo_id": photo["id"], "choice": "keep", "rating": 5}]},
                    "PUT",
                )
            else:
                if (photo["choice"], photo["rating"]) != ("keep", 5):
                    raise RuntimeError("пропал отбор после обновления")
                wait(api(endpoint + "/analyze", {})["job"]["id"])
                (photo,) = api(endpoint + "/photos?warm=false")["photos"]
                if photo["analysis"] != "done":
                    raise RuntimeError(f"анализ кадра: {photo['analysis']}")
                result = wait(api(endpoint + "/export", {"folder": str(dest)})["job"]["id"])
                if result["copied"] != 2 or result.get("partial"):
                    raise RuntimeError(result)
                for original in source.iterdir():
                    with original.open("rb") as a, (dest / original.name).open("rb") as b:
                        if (
                            hashlib.file_digest(a, "sha256").digest()
                            != hashlib.file_digest(b, "sha256").digest()
                        ):
                            raise RuntimeError(f"не совпадает файл: {original.name}")
        finally:
            assert proc.stdin is not None
            proc.stdin.close()
            try:
                status = proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
        if status:
            raise RuntimeError(f"сервер завершился с кодом {status}")
    print(f"{args.phase}: PhotoRanker {photoranker.__version__} OK")


if __name__ == "__main__":
    main()
