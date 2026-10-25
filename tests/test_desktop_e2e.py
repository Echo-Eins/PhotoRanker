"""Приложение на ПК (Ф3; docs/DESKTOP.md, раздел 13): ядро приложения на Rust
(`photoranker-desktop`) против настоящего сервера `photoranker serve --network` — как у
пользователя, без окна.

Сценарий A от карты до Lightroom: «карта» с DCIM (JPEG, RAW + JPEG, RAW без пары, побайтная
копия) → сопряжение кодом по HTTPS с приколотым сертификатом → загрузка через посредника,
который рвёт соединения посреди кусков → анализ → манифест (строгая схема) → раскладка
«Библиотека + виды» → XMP читается exiv2 (рейтинг, метка, слова, иерархия — то, что видит
Lightroom) → повторная вставка той же карты — ни байта → отмена раскладки — дерево бит в
бит → выход отзывает устройство.
"""

import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import real_rgb, write_jpeg
from tests.test_server_manifest import check

ROOT = Path(__file__).parents[1]
DESKTOP = ROOT / "desktop"
BIN = DESKTOP / "target" / "debug" / "photoranker-desktop"
# пониже приоритетом, где есть nice; в Windows nice из Git — отдельный процесс: terminate()
# остановил бы его, а сервер остался бы жить
NICE = ["nice", "-n", "10"] if os.name != "nt" and shutil.which("nice") else []
RAW_SAMPLE = (
    Path.home()
    / ".cache/photoranker/datasets/raw/Canon__EOS_R6__Canon_EOS_R6_CRAW_ISO_100_crop_nodual.CR3"
)
H = {"X-PhotoRanker": "1"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def desktop_bin() -> Path:
    if shutil.which("cargo") is None:
        pytest.skip("нет cargo: ядро приложения не собрать")
    r = subprocess.run(
        [*NICE, "cargo", "build", "-q", "--bin", "photoranker-desktop"],
        cwd=DESKTOP,
        env={**os.environ, "CARGO_BUILD_JOBS": "4"},
        capture_output=True,
        encoding="utf-8",
        timeout=1800,
    )
    assert r.returncode == 0, r.stderr
    return BIN


def drill_proxy() -> Any:
    spec = importlib.util.spec_from_file_location("upload_drill", ROOT / "tools/upload_drill.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["upload_drill"] = module
    spec.loader.exec_module(module)
    return module.Proxy


def snapshot(root: Path) -> dict[str, tuple[str, int, str, int]]:
    out = {}
    for p in sorted(root.rglob("*")):
        st = p.lstat()
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            out[rel] = ("link", 0, os.readlink(p), 0)
        elif p.is_dir():
            out[rel] = ("dir", 0, "", 0)
        else:
            digest = hashlib.blake2b(p.read_bytes(), digest_size=16).hexdigest()
            out[rel] = ("file", st.st_size, digest, st.st_mtime_ns)
    return out


class App:
    """Командная строка ядра с отдельным состоянием и хранилищем секретов."""

    def __init__(self, binary: Path, root: Path) -> None:
        self.binary = binary
        self.data = root / "app"
        self.env = {
            **os.environ,
            "PHOTORANKER_DESKTOP_SECRETS": f"file:{root / 'secrets.json'}",
            "PHOTORANKER_DESKTOP_DATA": str(self.data),
        }

    def run(
        self, *args: str, ok: bool = True, timeout: float = 180
    ) -> subprocess.CompletedProcess[str]:
        try:
            r = subprocess.run(
                [str(self.binary), "--data", str(self.data), *args],
                env=self.env,
                capture_output=True,
                encoding="utf-8",  # ядро пишет UTF-8, а не в кодировке системы (cp1251)
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = (e.stderr or b"").decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
            raise AssertionError(
                f"{args}: не уложилось в {timeout} с\n{out[-3000:]}\n{err[-3000:]}"
            ) from e
        if ok:
            assert r.returncode == 0, f"{args}: {r.stderr}"
        return r

    def json(self, *args: str) -> Any:
        return json.loads(self.run(*args).stdout.strip().splitlines()[-1])


def make_card(card: Path) -> None:
    """DCIM: JPEG, пара RAW + JPEG, побайтная копия в другой папке, RAW без пары."""
    t = datetime(2026, 10, 7, 14, 3, 0)
    d = card / "DCIM" / "100CANON"
    write_jpeg(d / "IMG_0001.JPG", real_rgb("astronaut"), taken=t)
    (d / "IMG_0001.CR3").write_bytes(b"companion-raw-" + os.urandom(64 * 1024))
    write_jpeg(d / "IMG_0002.JPG", real_rgb("coffee"), taken=t.replace(second=2))
    write_jpeg(d / "IMG_0003.JPG", real_rgb("chelsea"), taken=t.replace(minute=40))
    (card / "DCIM" / "101CANON").mkdir(parents=True)
    shutil.copy2(d / "IMG_0002.JPG", card / "DCIM" / "101CANON" / "IMG_0002.JPG")
    if RAW_SAMPLE.is_file():
        shutil.copy2(RAW_SAMPLE, d / "IMG_0004.CR3")
    (card / "MISC").mkdir()
    (card / "MISC" / "junk.jpg").write_bytes(b"not a frame")


@pytest.fixture
def served(tmp_path: Path) -> Any:
    port, net = free_port(), free_port()
    cmd = [
        sys.executable, "-m", "photoranker.cli", "--library", str(tmp_path / "lib.db"),
        "serve", "--data", str(tmp_path / "data"), "--port", str(port), "--network",
        "--network-port", str(net), "--name", "Тест-ПК", "--no-browser", "--no-models",
        "--workers", "1", "--strict",
    ]  # fmt: skip
    server = subprocess.Popen(
        [*NICE, *cmd], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        start_new_session=True,
    )  # fmt: skip
    local = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60)
    deadline = time.monotonic() + 90
    while True:
        try:
            if local.get("/api/v1/health", timeout=1).status_code == 200:
                break
        except httpx.TransportError:
            pass
        assert server.poll() is None, server.stderr.read().decode() if server.stderr else ""
        assert time.monotonic() < deadline, "сервер не поднялся"
        time.sleep(0.2)
    try:
        yield local, net
    finally:
        server.terminate()
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
        local.close()


def wait_jobs(local: httpx.Client) -> None:
    deadline = time.monotonic() + 300
    while any(
        j["state"] in ("queued", "running") for j in local.get("/api/v1/jobs").json()["jobs"]
    ):
        assert time.monotonic() < deadline, "анализ не закончился"
        time.sleep(0.3)


def test_scenario_a_card_to_lightroom(tmp_path: Path, desktop_bin: Path, served: Any) -> None:
    import exiv2

    local, net = served
    app = App(desktop_bin, tmp_path)
    card = tmp_path / "card"
    make_card(card)
    scan = app.json("scan", str(card))
    raw_alone = 1 if RAW_SAMPLE.is_file() else 0
    # MISC — служебная папка камеры; RAW рядом с JPEG — спутник, а не кадр
    assert scan == {
        "files": 5 + raw_alone, "frames": 4 + raw_alone, "raw_pairs": 1,
        "raw_alone": raw_alone, "bytes": scan["bytes"],
    }  # fmt: skip

    # сопряжение: отпечаток — со страницы сервера; чужой отпечаток — отказ, а не запрос
    pairing = local.post("/api/v1/pairings", headers=H).json()
    fp = pairing["uri"].split("fp=")[1].split("&")[0]
    probe = app.run("probe", f"https://127.0.0.1:{net}").stdout.splitlines()
    assert probe[0].startswith("Тест-ПК") and probe[1].replace(" ", "") == fp
    Proxy = drill_proxy()
    proxy = Proxy(net, 0)
    proxy.start()
    url = f"https://127.0.0.1:{proxy.port}"
    bad = app.run("pair", url, "--code", pairing["code"], "--fingerprint", "0" * 64, ok=False)
    assert bad.returncode != 0 and "сертификат" in bad.stderr
    server = app.json(
        "pair", url, "--code", pairing["code"], "--fingerprint", fp, "--name", "Ноутбук"
    )
    assert server["name"] == "Тест-ПК" and server["fingerprint"] == fp
    devices = local.get("/api/v1/devices").json()["devices"]
    assert [d["name"] for d in devices if d["kind"] == "app"] == ["Ноутбук"]

    # загрузка через посредника, который рвёт соединения посреди кусков: в среднем раз в 256 КБ
    # (вчетверо больше наименьшего куска — 64 КБ: кусок проходит в трёх попытках из четырёх), а
    # первое соединение — наверняка, посреди первого же JPEG. Без RAW-образца в ~/.cache на
    # сервер уходят только три JPEG (~250 КБ; RAW-спутник остаётся на карте), и одних случайных
    # обрывов не было примерно в трети прогонов
    proxy.every_bytes, proxy.first_drop = 256 * 1024, 32 * 1024
    report = app.json("import", server["id"], str(card), "--shoot", "Свадьба Ани и Пети", "--json")[
        "report"
    ]
    proxy.every_bytes = proxy.first_drop = 0  # дальше проверяется не связь: без обрывов
    assert report["errors"] == [], report
    assert report["files"] == 5 + raw_alone and report["frames"] == 4 + raw_alone
    assert report["uploaded_bytes"] > 0 and proxy.drops > 0, (report, proxy.drops)
    shoot = report["shoot_id"]
    wait_jobs(local)

    # манифест через приложение — строгая схема, файлы карты с ролями
    manifest = check(json.loads(app.run("manifest", server["id"], shoot).stdout))
    files = {f["path"]: f["role"] for p in manifest["photos"] for f in p["client"]["files"]}
    assert files["card/DCIM/100CANON/IMG_0001.JPG"] == "primary"
    assert files["card/DCIM/100CANON/IMG_0001.CR3"] == "raw"
    assert files["card/DCIM/101CANON/IMG_0002.JPG"] == "copy"
    if raw_alone:
        assert files["card/DCIM/100CANON/IMG_0004.CR3"] == "primary"
    assert len(manifest["photos"]) == 3 + raw_alone  # копия — тот же кадр

    # та же карта снова — ни байта
    again = app.json("import", server["id"], str(card), "--shoot", "Свадьба Ани и Пети")["report"]
    assert again["uploaded_bytes"] == 0 and again["skipped_imported"] == report["files"], again

    # раскладка «Библиотека + виды» и XMP, как его видит Lightroom (exiv2)
    target = tmp_path / "Фото"
    target.mkdir()
    before = (snapshot(target), snapshot(card))
    applied = json.loads(
        app.run("layout", "apply", server["id"], shoot, str(target), "--source", str(card)).stdout
    )
    assert applied["error"] is None, applied
    root = Path(applied["root"])
    assert root.name.endswith("Свадьба Ани и Пети") and (root / "Оригиналы").is_dir()
    by_name = {
        p["client"]["files"][0]["path"].rsplit("/", 1)[-1]: p
        for p in manifest["photos"]
        if p["client"]["files"][0]["role"] == "primary"
    }
    for name, photo in by_name.items():
        side = root / "Оригиналы" / f"{name}.xmp"
        assert side.is_file(), side
        image = exiv2.ImageFactory.open(str(side))
        image.readMetadata()
        xmp = {d.key(): d.toString() for d in image.xmpData()}
        assert xmp["Xmp.xmp.Rating"] == str(photo["decision"]["rating"]), (name, xmp)
        assert "PhotoRanker" in xmp["Xmp.dc.subject"]
        assert "PhotoRanker|Решение|" in xmp["Xmp.lr.hierarchicalSubject"]
    # RAW-спутник — рядом с JPEG под тем же именем, и XMP для Lightroom по имени без расширения
    assert (root / "Оригиналы" / "IMG_0001.CR3").is_file()
    assert (root / "Оригиналы" / "IMG_0001.xmp").is_file()
    assert (root / "_PhotoRanker" / "index.html").is_file()
    assert (root / "_PhotoRanker" / "отбор.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    listed = json.loads(app.run("layout", "list", str(target)).stdout)
    assert [e["shoot_id"] for e in listed] == [shoot] and listed[0]["complete"]

    # отмена — дерево бит в бит, карта не тронута
    undone = json.loads(app.run("layout", "undo", str(root)).stdout)
    assert undone["kept_changed"] == [], undone
    assert (snapshot(target), snapshot(card)) == before

    # выход: устройство отозвано на сервере, токен забыт
    app.run("forget", server["id"])
    devices = local.get("/api/v1/devices").json()["devices"]
    assert all(d["revoked_at"] for d in devices if d["kind"] == "app")
    assert json.loads(app.run("servers").stdout) == []
