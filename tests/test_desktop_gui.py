"""Окно приложения (Ф3; docs/DESKTOP.md, раздел 13): настоящее окно Tauri (WebKitGTK) в
контейнере под Xvfb, tauri-driver — против настоящего сервера на этой машине. Стартовая
страница → сверка отпечатка → сопряжение кодом → интерфейс сервера через посредника →
мост к диску (и только он: команды стартовой страницы со страницы сервера запрещены) →
посредник без cookie — 403 → импорт папки из окна.

Медленная (сборка окна в контейнере): `pytest -m slow tests/test_desktop_gui.py`.
"""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.test_desktop_e2e import H, make_card, served  # noqa: F401 — фикстура сервера

ROOT = Path(__file__).parents[1]
BUILD = ROOT / "desktop" / "build.sh"
IMAGE = "photoranker-desktop-build:1"


def docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    r = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    return r.returncode == 0


@pytest.mark.slow
@pytest.mark.skipif(
    not docker_ready(), reason=f"нет Docker или образа {IMAGE} (desktop/build.sh image)"
)
def test_window_pairs_and_bridges(tmp_path: Path, served: Any) -> None:  # noqa: F811
    local, net = served
    r = subprocess.run([str(BUILD), "bin"], capture_output=True, text=True, timeout=3600)
    assert r.returncode == 0, r.stderr[-3000:]
    make_card(tmp_path / "card")
    pairing = local.post("/api/v1/pairings", headers=H).json()
    fp_text = pairing["fingerprint"]  # группами по 4, как на экране сервера
    app = "/src/desktop/target-docker/release/photoranker-app"
    url = f"https://127.0.0.1:{net}"
    fp = fp_text.replace(" ", "")
    run = subprocess.run(
        [str(BUILD), "gui-check", str(tmp_path), app, url, pairing["code"], fp, "/data/card"],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert run.returncode == 0, f"{run.stdout[-3000:]}\n{run.stderr[-5000:]}"
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["start_title"] == "PhotoRanker"
    assert out["fingerprint"] == fp_text  # человек сверяет то же, что на экране сервера
    assert out["fingerprint_matches"]
    assert out["ui_url"].startswith("http://127.0.0.1:"), out
    assert out["app_info"]["ok"]["server"]["name"] == "Тест-ПК"
    assert "err" in out["denied"], "команды стартовой страницы со страницы сервера запрещены"
    assert out["server_via_proxy"]["device"]["name"] == "Окно"
    assert out["proxy_without_cookie"] == 403
    assert out["scan"]["ok"]["frames"] >= 4
    assert "ok" in out["import_start"], out["import_start"]
    assert "Из окна" in out["shoots"]
    devices = local.get("/api/v1/devices").json()["devices"]
    assert any(d["name"] == "Окно" and d["kind"] == "app" for d in devices)
