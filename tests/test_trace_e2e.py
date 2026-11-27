"""Журнал решений в настоящем браузере (режим разработчика): журнал съёмки со сводкой цикла
и хроникой, новый анализ дописывается по событиям, панель «Как решала система» в кадре —
наблюдатели, серия, судья, его сомнение, консультант, человек, итог. Съёмка — одна спорная
серия из трёх одинаковых кадров (tests/vlm_env), конвейер — подделки без моделей."""

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from photoranker.pipeline.models import ModelRuntime
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.server.app import create_app
from photoranker.server.config import ServerConfig
from photoranker.server.datadir import DataDir
from photoranker.server.services import start
from tests.test_server_manifest import stages
from tests.test_web_e2e import CHROME, NODE, free_port, wait_http
from tests.vlm_env import analyzed_disputed

pytestmark = pytest.mark.slow
SCRIPT = Path(__file__).parent / "web" / "e2e_trace.mjs"


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_decision_journal_in_the_browser(tmp_path: Path, photo_factory: Any) -> None:
    catalog, shoot, display, _ = analyzed_disputed(tmp_path, photo_factory)
    library = catalog.path
    catalog.close()
    analysis, _ = stages()
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    port, debug_port = free_port(), free_port()
    services = start(
        ServerConfig(data=DataDir(tmp_path / "data", library), port=port, workers=0),
        setup=lambda: AnalysisSetup(analysis, runtime, ()),
        previews_dir=tmp_path / "previews",
        display=display,
    )
    app = create_app(services, local_hosts=[f"127.0.0.1:{port}"])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    assert CHROME is not None and NODE is not None
    chrome = subprocess.Popen(
        [
            CHROME, "--headless=new", f"--remote-debugging-port={debug_port}",
            "--lang=ru-RU", "--accept-lang=ru-RU,ru",
            f"--user-data-dir={tmp_path / 'chrome-profile'}", "--no-first-run",
            "--no-default-browser-check", "--disable-gpu", "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )  # fmt: skip
    base = f"http://127.0.0.1:{port}"
    try:
        wait_http(f"{base}/")
        wait_http(f"http://127.0.0.1:{debug_port}/json/version")
        run = subprocess.run(
            [
                NODE,
                str(SCRIPT),
                str(debug_port),
                f"{base}/#/s/{shoot}",
                str(tmp_path / "screens"),  # снимки экрана — для просмотра глазами
                f"{base}/api/v1/shoots/{shoot}/analyze",
            ],
            capture_output=True,
            encoding="utf-8",
            timeout=240,
            check=False,
        )
        assert run.returncode == 0, run.stdout + run.stderr
        report = json.loads(run.stdout.strip().splitlines()[-1])
    finally:
        chrome.terminate()
        chrome.wait(timeout=15)
        server.should_exit = True
        thread.join(timeout=15)
        services.close()

    assert report["errors"] == [], report
    assert not report["devButtonBefore"] and report["devMode"] and report["devButton"]
    assert report["gridGivesWay"] and report["liveAppended"]
    assert any("1 сомнений" in c for c in report["cards"]), report["cards"]
    assert {"Судья", "Серии"} <= set(report["actors"]), report["actors"]
    assert report["doubt"] and "сам не решаю" in report["doubt"][0]
    assert report["panelVisible"] and report["photoClear"], report
    assert report["groups"][0].startswith("Наблюдатели") and any(
        g.startswith("Судья") for g in report["groups"]
    )
    actors = [s["actor"] for s in report["steps"]]
    assert {"Судья", "Консультант", "Человек"} <= set(actors), actors
    doubt = next(s for s in report["steps"] if "сомневаюсь" in s["summary"])
    assert doubt["actor"] == "Судья" and doubt["status"] == "ok"
    assert report["members"] == 3 and report["switched"]
    assert [c.split(":")[0] for c in report["cycle"]] == [
        "Видят", "Решает", "Сомневается", "Спрашивает", "Человек",
    ]  # fmt: skip
    assert report["hiddenByJ"] and report["devOff"]
