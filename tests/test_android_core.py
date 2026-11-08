"""Приложение для телефона (docs/ANDROID.md, раздел 7): ядро на Kotlin (`photoranker-core`)
против настоящего сервера `photoranker serve --network` — как с телефона, без телефона.

Сопряжение кодом по HTTPS с приколотым сертификатом → отправка папки (JPEG, пара
RAW + JPEG, побайтная копия, служебная папка) → анализ → манифест (строгая схема) и порядок
показа → повторная отправка той же папки — ни байта. Образец манифеста из тестов ядра —
по схеме сервера.

Медленный: сборка Gradle (первая — минуты, качает зависимости) и сервер без моделей.
Нужны JDK 17+ (JAVA_HOME или java в PATH) и доступ к Maven Central.
"""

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

pytestmark = pytest.mark.slow

ROOT = Path(__file__).parents[1]
ANDROID = ROOT / "android"
GRADLEW = ANDROID / ("gradlew.bat" if os.name == "nt" else "gradlew")
BIN = (
    ANDROID
    / "core"
    / "build"
    / "install"
    / "photoranker-core"
    / "bin"
    / ("photoranker-core.bat" if os.name == "nt" else "photoranker-core")
)
H = {"X-PhotoRanker": "1"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def java_ok() -> bool:
    java = os.environ.get("JAVA_HOME")
    exe = Path(java) / "bin" / "java" if java else shutil.which("java")
    return exe is not None and (Path(str(exe)).exists() or shutil.which(str(exe)) is not None)


@pytest.fixture(scope="module")
def core_bin() -> Path:
    if not java_ok():
        pytest.skip("нет Java: ядро приложения не собрать")
    r = subprocess.run(
        [str(GRADLEW), "-q", "--console=plain", ":core:installDist"],
        cwd=ANDROID,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert BIN.exists(), BIN
    return BIN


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
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True
    )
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


def make_folder(folder: Path) -> None:
    """Как галерея телефона: JPEG, пара RAW + JPEG, побайтная копия, служебная папка."""
    t = datetime(2026, 10, 7, 14, 3, 0)
    d = folder / "DCIM" / "Camera"
    write_jpeg(d / "IMG_0001.jpg", real_rgb("astronaut"), taken=t)
    (d / "IMG_0001.dng").write_bytes(b"companion-raw-" + os.urandom(64 * 1024))
    write_jpeg(d / "IMG_0002.jpg", real_rgb("coffee"), taken=t.replace(second=2))
    write_jpeg(d / "IMG_0003.jpg", real_rgb("chelsea"), taken=t.replace(minute=40))
    (folder / "Download").mkdir(parents=True)
    shutil.copy2(d / "IMG_0002.jpg", folder / "Download" / "IMG_0002.jpg")
    (folder / "MISC").mkdir()
    (folder / "MISC" / "junk.jpg").write_bytes(b"not a frame")


def run(
    binary: Path, *args: str, env: dict[str, str] | None = None, timeout: int = 600
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(binary), *args],
        cwd=ANDROID,
        env={**os.environ, **(env or {})},
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def wait_jobs(local: httpx.Client) -> None:
    deadline = time.monotonic() + 300
    while any(
        j["state"] in ("queued", "running") for j in local.get("/api/v1/jobs").json()["jobs"]
    ):
        assert time.monotonic() < deadline, "анализ не закончился"
        time.sleep(0.3)


def test_manifest_sample_matches_schema() -> None:
    """Образец для тестов ядра (ManifestTest.kt) — по схеме сервера."""
    sample = json.loads(
        (ANDROID / "core/src/test/resources/manifest-sample.json").read_text(encoding="utf-8")
    )
    check(sample)


def test_phone_core_against_real_server(tmp_path: Path, core_bin: Path, served: Any) -> None:
    local, net = served
    url = f"https://127.0.0.1:{net}"

    # отпечаток без сопряжения — то, что приложение показывает человеку для сверки
    probe = run(core_bin, "probe", url)
    assert probe.returncode == 0, probe.stderr
    fingerprint = local.get("/api/v1/server").json()["network"]["fingerprint"]
    assert fingerprint.replace(" ", "") in probe.stdout.replace(" ", "")

    # сопряжение кодом с экрана сервера
    pairing = local.post("/api/v1/pairings", headers=H).json()
    bad = run(core_bin, "pair", url, "0" * 64, pairing["code"], "Телефон")
    assert bad.returncode != 0 and "сертификат" in bad.stderr, "чужой отпечаток — отказ прикола"
    paired = run(core_bin, "pair", url, fingerprint, pairing["code"], "Телефон")
    assert paired.returncode == 0, paired.stderr
    out = json.loads(paired.stdout)
    token = out["token"]
    assert out["server"]["name"] == "Тест-ПК"
    devices = local.get("/api/v1/devices").json()["devices"]
    assert any(d["name"] == "Телефон" and d["kind"] == "app" for d in devices)
    env = {"PHOTORANKER_TOKEN": token, "PHOTORANKER_FINGERPRINT": fingerprint}

    # отправка папки: 3 кадра, спутник RAW, копия; MISC — служебная папка
    folder = tmp_path / "phone"
    make_folder(folder)
    sent = run(core_bin, "import", url, str(folder), "Прогулка", env=env)
    assert sent.returncode == 0, sent.stderr + sent.stdout
    report = json.loads(sent.stdout)
    assert report["errors"] == [] and not report["cancelled"]
    assert report["frames"] == 5, report  # 3 JPEG + DNG-спутник + копия
    assert report["presentBefore"] == 0
    shoot_id = report["shootId"]
    wait_jobs(local)

    # манифест строгой схемой: кадры, роли файлов, разметка. Файлы устройства (client.files)
    # сервер отдаёт только самому устройству — запрос по HTTPS с его токеном
    with httpx.Client(
        base_url=url, verify=False, headers={"Authorization": f"Bearer {token}"}, timeout=60
    ) as device:
        m = device.get(f"/api/v1/shoots/{shoot_id}/manifest").json()
    check(m)
    assert m["shoot"]["name"] == "Прогулка"
    assert len(m["photos"]) == 3
    by_name = {}
    for p in m["photos"]:
        files = p["client"]["files"] if p["client"] else []
        for f in files:
            by_name[f["path"]] = (f["role"], p["photo_id"])
    assert by_name["phone/DCIM/Camera/IMG_0001.dng"][0] == "raw"
    assert (
        by_name["phone/DCIM/Camera/IMG_0001.dng"][1] == by_name["phone/DCIM/Camera/IMG_0001.jpg"][1]
    )
    assert by_name["phone/Download/IMG_0002.jpg"][0] == "copy"
    assert "phone/MISC/junk.jpg" not in by_name
    shown = run(core_bin, "manifest", url, shoot_id, env=env)
    assert shown.returncode == 0, shown.stderr
    assert "IMG_0001.jpg" in shown.stdout and "кадров 3" in shown.stdout

    # журнал решений (режим разработчика): шаги кадра с исполнителями и хроника съёмки
    first = by_name["phone/DCIM/Camera/IMG_0001.jpg"][1]
    traced = run(core_bin, "trace", url, shoot_id, first, env=env)
    assert traced.returncode == 0, traced.stderr
    assert "IMG_0001" in traced.stdout.splitlines()[0] and "human" in traced.stdout
    chronicle = run(core_bin, "journal", url, shoot_id, env=env)
    assert chronicle.returncode == 0, chronicle.stderr
    assert chronicle.stdout.startswith("кадров 3") and "Сервер" in chronicle.stdout

    # та же папка ещё раз — ни байта
    again = run(core_bin, "import", url, str(folder), "Прогулка", env=env)
    assert again.returncode == 0, again.stderr
    report2 = json.loads(again.stdout)
    assert report2["uploadedBytes"] == 0 and report2["presentBefore"] == 3, report2
    assert report2["shootId"] == shoot_id or report2["shootId"] is not None
