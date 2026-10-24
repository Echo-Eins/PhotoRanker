"""Учения загрузки (приёмка Ф1, docs/SERVER.md, раздел 11): N кадров по сети с обрывами.

Поднимает настоящий `photoranker serve` во временном каталоге данных и TCP-прокси перед
ним, который рвёт соединения посреди передачи (как Wi-Fi телефона). Клиент — как
приложение: объявляет пакет, грузит недостающее кусками в несколько потоков, после обрыва
спрашивает HEAD, с какого байта продолжать, закрывает пакет. Затем проверяет:
- все кадры в съёмке, анализ закончен, манифест проходит схему;
- повторное объявление той же «карты» — ни одного байта (все present).

    .venv/bin/python tools/upload_drill.py --frames 3000 --drop-every-mb 2
    .venv/bin/python tools/upload_drill.py --folder ~/Фото/съёмка --no-analysis
    # с ноутбука на сервер в сети (кабель можно выдернуть посреди загрузки):
    .venv/bin/python tools/upload_drill.py --server https://192.168.1.20:8767 \\
        --pair-code КОД --fingerprint ОТПЕЧАТОК --frames 3000

Печатает отчёт JSON. Нагрузка — сервер с --workers 2 и nice; кадры по умолчанию небольшие
(960×640), чтобы проверялся протокол, а не диск.
"""

import argparse
import asyncio
import hashlib
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

H = {"X-PhotoRanker": "1"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def blake(path: Path) -> str:
    d = hashlib.blake2b(digest_size=16)
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            d.update(block)
    return d.hexdigest()


def make_frames(folder: Path, n: int, width: int, height: int) -> list[Path]:
    """N разных JPEG: реальные снимки skimage с шумом и сдвигом — у каждого свой хэш."""
    import cv2
    import numpy as np
    from skimage import data

    sources = [data.astronaut(), data.coffee(), data.chelsea(), data.rocket()]
    rng = np.random.default_rng(20261011)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        base = cv2.resize(sources[i % len(sources)], (width, height))
        shift = np.roll(base, int(rng.integers(0, 40)), axis=1)
        noisy = cv2.add(shift, rng.integers(0, 8, shift.shape, dtype=np.uint8))
        path = folder / f"DCIM/{100 + i // 999:03}CANON/IMG_{i % 9999:04}.JPG"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(path), cv2.cvtColor(noisy, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
        out.append(path)
    return out


@dataclass
class Proxy:
    """TCP-прокси, который рвёт соединение посреди потока клиента в случайный момент: в
    среднем раз в every_bytes переданного (экспоненциальное распределение на каждое
    соединение) — обрыв посреди куска, а не между запросами. every_bytes = 0 — без обрывов.
    first_drop > 0 — первое же соединение, передавшее от клиента столько байт, рвётся наверняка
    (если раньше не порвалось само): и при малом объёме обрыв — не вероятность, а факт."""

    target: int
    every_bytes: int
    port: int = field(default_factory=free_port)
    first_drop: int = 0
    drops: int = 0
    _loop: asyncio.AbstractEventLoop | None = None

    def start(self) -> None:
        ready = threading.Event()

        def run() -> None:
            self._loop = asyncio.new_event_loop()
            server = self._loop.run_until_complete(
                asyncio.start_server(self._client, "127.0.0.1", self.port)
            )
            ready.set()
            try:
                self._loop.run_forever()
            finally:
                server.close()

        threading.Thread(target=run, daemon=True).start()
        ready.wait(10)

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            up_r, up_w = await asyncio.open_connection("127.0.0.1", self.target)
        except OSError:
            writer.close()
            return
        cut = int(random.expovariate(1 / self.every_bytes)) + 1 if self.every_bytes else None

        async def pump(src: asyncio.StreamReader, dst: asyncio.StreamWriter, client: bool) -> None:
            sent = 0
            try:
                while block := await src.read(65536):
                    # свой случайный обрыв соединения или обещанный первый — что раньше
                    limit = min(filter(None, (cut, self.first_drop)), default=None)
                    if client and limit is not None and sent + len(block) >= limit:
                        self.drops += 1
                        self.first_drop = 0
                        for w in (writer, up_w):
                            w.transport.abort()  # RST, как пропавшая сеть
                        return
                    dst.write(block)
                    await dst.drain()
                    sent += len(block)
            except (ConnectionError, OSError):
                pass
            finally:
                dst.close()

        await asyncio.gather(pump(reader, up_w, True), pump(up_r, writer, False))


def pinned_context(url: str, fingerprint: str | None) -> Any:
    """TLS к самоподписанному сертификату сервера: сертификат берётся с сервера, сверяется с
    отпечатком (sha256 DER, как на странице «Сервер») и становится единственным доверенным."""
    import ssl
    from urllib.parse import urlsplit

    if not fingerprint:
        raise SystemExit("для https нужен --fingerprint со страницы «Сервер»")
    parts = urlsplit(url)
    pem = ssl.get_server_certificate((parts.hostname or "", parts.port or 443))
    der = ssl.PEM_cert_to_DER_cert(pem)
    got = hashlib.sha256(der).hexdigest()
    if got != fingerprint.replace(" ", "").replace(":", "").lower():
        raise SystemExit(f"отпечаток сертификата не совпал: {got}")
    ctx = ssl.create_default_context(cadata=pem)
    ctx.check_hostname = False  # адрес в сети меняется; подлинность — по приколотому сертификату
    return ctx


@dataclass
class Stats:
    puts: int = 0
    bytes_sent: int = 0
    retries: int = 0
    resumed_from_offset: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, **kw: int) -> None:
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, getattr(self, k) + v)


def with_retry(fn: Any, stats: Stats, attempts: int = 30) -> Any:
    for attempt in range(attempts):
        try:
            return fn()
        except (httpx.TransportError, httpx.RemoteProtocolError):
            stats.add(retries=1)
            time.sleep(min(2.0, 0.05 * 2**attempt))
    raise RuntimeError("не удалось после многих попыток")


def upload(client: httpx.Client, path: Path, oid: str, size: int, chunk: int, stats: Stats) -> None:
    """Объект кусками; обрыв — HEAD (с какого байта), затем дальше. 409 «уже принимается» —
    прежнее соединение ещё не отпущено сервером: подождать."""
    offset = 0
    with path.open("rb") as f:
        while offset < size:
            f.seek(offset)
            body = f.read(min(chunk, size - offset))
            end = offset + len(body) - 1
            try:
                r = client.put(
                    f"/api/v1/objects/{oid}",
                    content=body,
                    headers={**H, "Content-Range": f"bytes {offset}-{end}/{size}"},
                )
                stats.add(puts=1, bytes_sent=len(body))
            except (httpx.TransportError, httpx.RemoteProtocolError):
                stats.add(retries=1, bytes_sent=len(body))
                head = with_retry(lambda: client.head(f"/api/v1/objects/{oid}"), stats)
                new = int(head.headers["Upload-Offset"])
                if new:
                    stats.add(resumed_from_offset=1)
                offset = new
                continue
            if r.status_code == 409 and "Upload-Offset" in r.headers:
                offset = int(r.headers["Upload-Offset"])
                continue
            if r.status_code == 409:
                time.sleep(float(r.headers.get("Retry-After", "1")) / 5)
                continue
            r.raise_for_status()
            state = r.json()["object"]
            if state["state"] == "present":
                return
            offset = int(state["offset"])


def _terminate(signum: int, frame: Any) -> None:
    raise SystemExit(128 + signum)  # чтобы finally погасил сервер учений


def main() -> int:
    signal.signal(signal.SIGTERM, _terminate)
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--folder", type=Path, help="свои файлы вместо созданных")
    ap.add_argument("--size", default="960x640", help="размер создаваемых кадров")
    ap.add_argument(
        "--drop-every-mb",
        type=float,
        default=2.0,
        help="обрыв в среднем раз в столько МБ (0 — нет)",
    )
    ap.add_argument("--chunk", type=int, default=64 << 10, help="кусок, байт")
    ap.add_argument("--threads", type=int, default=4, help="одновременных загрузок")
    ap.add_argument("--workers", type=int, default=2, help="процессов анализа сервера")
    ap.add_argument("--no-analysis", action="store_true", help="не ждать анализа")
    ap.add_argument("--keep", action="store_true", help="не удалять временный каталог")
    ap.add_argument("--server", help="настоящий сервер, например https://192.168.1.20:8767")
    ap.add_argument("--token", help="токен уже сопряжённого устройства")
    ap.add_argument("--pair-code", help="или код сопряжения со страницы «Сервер»")
    ap.add_argument("--fingerprint", help="отпечаток сертификата со страницы «Сервер»")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="photoranker-drill-"))
    report: dict[str, Any] = {"tmp": str(tmp)}
    server = None
    try:
        t0 = time.monotonic()
        if args.folder:
            from photoranker.ingest import SUPPORTED_SUFFIXES

            files = sorted(
                p for p in args.folder.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES
            )
            root = args.folder
        else:
            w, h = (int(x) for x in args.size.split("x"))
            root = tmp / "card"
            files = make_frames(root, args.frames, w, h)
        report["frames"] = len(files)
        report["bytes"] = sum(p.stat().st_size for p in files)
        report["prepare_s"] = round(time.monotonic() - t0, 1)

        stats = Stats()
        if args.server:
            # настоящий сервер по сети: обрывы — настоящие (выдернутый кабель), сертификат —
            # приколотый по отпечатку со страницы «Сервер»
            verify = (
                pinned_context(args.server, args.fingerprint)
                if args.server.startswith("https")
                else True
            )
            token = args.token
            if args.pair_code:  # войти кодом со страницы «Сервер», как приложение
                r = httpx.post(
                    f"{args.server}/api/v1/pair",
                    json={"code": args.pair_code, "name": "Учения загрузки", "kind": "app"},
                    verify=verify,
                    timeout=30,
                )
                r.raise_for_status()
                token = r.json()["token"]
            auth = {"Authorization": f"Bearer {token}"} if token else {}
            direct = httpx.Client(base_url=args.server, headers=auth, timeout=120, verify=verify)
            client = httpx.Client(base_url=args.server, headers=auth, timeout=60, verify=verify)
            direct.get("/api/v1/health").raise_for_status()
            proxy = None
        else:
            port = free_port()
            data = tmp / "data"
            cmd = [
                sys.executable, "-m", "photoranker.cli", "--library", str(data / "library.db"),
                "serve", "--port", str(port), "--no-browser", "--no-models",
                "--workers", str(args.workers),
            ]  # fmt: skip
            server = subprocess.Popen(
                ["nice", "-n", "10", *cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )  # fmt: skip
            direct = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120)
            deadline = time.monotonic() + 60
            while True:
                try:
                    if direct.get("/api/v1/health", timeout=1).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                if time.monotonic() > deadline or server.poll() is not None:
                    raise RuntimeError("сервер не поднялся")
                time.sleep(0.2)
            proxy = Proxy(port, int(args.drop_every_mb * 2**20))
            proxy.start()
            # Host — адрес самого сервера: проверка Host не пустит чужой адрес
            client = httpx.Client(
                base_url=f"http://127.0.0.1:{proxy.port}",
                headers={"Host": f"127.0.0.1:{port}"},
                timeout=60,
            )

        t1 = time.monotonic()
        with ThreadPoolExecutor(max_workers=8) as pool:
            hashes = list(pool.map(blake, files))
        report["hash_s"] = round(time.monotonic() - t1, 1)
        decl = [
            {
                "client_path": p.relative_to(root).as_posix(),
                "size": p.stat().st_size,
                "mtime": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(p.stat().st_mtime)),
                "blake2b": oid,
                "role": "primary",
            }
            for p, oid in zip(files, hashes, strict=True)
        ]

        def declare() -> httpx.Response:
            body = {"shoot": {"name": "Учения"}, "files": decl}
            return client.post("/api/v1/batches", json=body, headers=H)

        batch = with_retry(declare, stats).json()["batch"]
        needed = [
            (p, oid)
            for p, oid in zip(files, hashes, strict=True)
            if batch["objects"][oid]["state"] != "present"
        ]

        t2 = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            list(
                pool.map(
                    lambda x: upload(client, x[0], x[1], x[0].stat().st_size, args.chunk, stats),
                    needed,
                )
            )
        upload_s = time.monotonic() - t2
        commit = with_retry(
            lambda: client.post(f"/api/v1/batches/{batch['id']}/commit", headers=H), stats
        )
        committed = commit.json()
        report.update(
            upload_s=round(upload_s, 1),
            mb_per_s=round(report["bytes"] / 2**20 / max(upload_s, 1e-9), 1),
            puts=stats.puts,
            bytes_sent=stats.bytes_sent,
            overhead=round(stats.bytes_sent / report["bytes"] - 1, 3),
            drops=proxy.drops if proxy else None,
            retries=stats.retries,
            resumed_mid_object=stats.resumed_from_offset,
            committed=committed.get("batch", {}).get("state"),
            imported=committed.get("batch", {}).get("imported"),
            failed=len(committed.get("batch", {}).get("failed", [])),
        )
        shoot_id = batch["shoot_id"]

        if not args.no_analysis:
            t3 = time.monotonic()
            while True:
                active = [
                    j for j in direct.get("/api/v1/jobs").json()["jobs"]
                    if j["state"] in ("queued", "running")
                ]  # fmt: skip
                if not active:
                    break
                time.sleep(1)
            report["analysis_after_upload_s"] = round(time.monotonic() - t3, 1)

        manifest = direct.get(f"/api/v1/shoots/{shoot_id}/manifest").json()
        from jsonschema import Draft202012Validator

        schema_path = Path(__file__).parents[1] / "src/photoranker/server/schemas/manifest-v1.json"
        errors = list(
            Draft202012Validator(json.loads(schema_path.read_text())).iter_errors(manifest)
        )
        report.update(
            manifest_photos=manifest["summary"]["photos"],
            # без моделей полного анализа нет (analyzed — по всем стадиям); карта резкости —
            # то, что сервер с --no-models считает
            manifest_sharpness_done=sum(
                "sharpness_map" not in p["analysis"]["missing"] for p in manifest["photos"]
            ),
            manifest_schema_errors=len(errors),
        )

        # та же карта ещё раз — ни байта
        before = stats.puts
        again = with_retry(declare, stats).json()["batch"]
        report.update(
            redeclare_bytes_needed=again["bytes_needed"],
            redeclare_puts=stats.puts - before,
            redeclare_all_present=all(o["state"] == "present" for o in again["objects"].values()),
        )
        with_retry(lambda: client.post(f"/api/v1/batches/{again['id']}/commit", headers=H), stats)
        report["ok"] = bool(
            report["committed"] == "committed"
            and report["imported"] == len(files)
            and report["manifest_photos"] == len(files)
            and (args.no_analysis or report["manifest_sharpness_done"] == len(files))
            and report["manifest_schema_errors"] == 0
            and report["redeclare_bytes_needed"] == 0
            and report["redeclare_all_present"]
        )
    finally:
        if server is not None and server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
