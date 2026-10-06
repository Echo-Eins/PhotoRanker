"""Страница разметки в настоящем браузере: сервер, Chrome без окна, разметка клавишами,
итоговый CSV. Медленный: pytest -m slow; без Chrome или Node пропускается."""

import json
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest
import uvicorn

from photoranker.ingest import ingest_directory
from photoranker.labels.csvio import read_labels
from photoranker.labels.model import Defect, Grade, Level
from photoranker.storage.catalog import Catalog
from photoranker.web.app import create_app
from photoranker.web.previews import PreviewCache
from photoranker.web.session import LabelingSession

pytestmark = pytest.mark.slow

CHROME = next(
    (
        p
        for name in ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser")
        if (p := shutil.which(name))
    ),
    None,
)
NODE = shutil.which("node")
SCRIPT = Path(__file__).parent / "web" / "e2e_labeling.mjs"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_http(url: str, timeout: float = 15.0) -> None:
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        try:
            urllib.request.urlopen(url, timeout=1).close()
            return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(url)


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_labeling_page_end_to_end(tmp_path: Path, photo_factory: Callable[..., Path]) -> None:
    plan = [
        ("astronaut", None),
        ("astronaut", None),
        ("coffee", None),
        ("coffee", None),
        ("chelsea", None),
        ("camera", 6),
    ]
    for i, (name, orientation) in enumerate(plan):
        photo_factory(
            f"IMG_{i}.jpg",
            name,
            taken=datetime(2026, 9, 14, 15, 2, 10 + i),
            orientation=orientation,
        )
    with Catalog(tmp_path / "lib.db") as catalog:
        ingest_directory(catalog, tmp_path / "shoot", "s1")
        session = LabelingSession.open(catalog, "s1", "anna", tmp_path / "labels" / "anna.csv")
    app = create_app(session, PreviewCache(tmp_path / "cache"), warm_up=False)

    port, debug_port = free_port(), free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    assert CHROME is not None and NODE is not None
    chrome = subprocess.Popen(
        [
            CHROME,
            "--headless=new",
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={tmp_path / 'chrome-profile'}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_http(f"http://127.0.0.1:{port}/")
        wait_http(f"http://127.0.0.1:{debug_port}/json/version")
        run = subprocess.run(
            [NODE, str(SCRIPT), str(debug_port), f"http://127.0.0.1:{port}/"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert run.returncode == 0, run.stdout + run.stderr
        report = json.loads(run.stdout.strip().splitlines()[-1])
    finally:
        chrome.terminate()
        chrome.wait(timeout=15)
        server.should_exit = True
        thread.join(timeout=15)

    assert report["errors"] == []
    assert report["startTitle"].startswith("Серия 1 из 4")  # оценки — с первого кадра
    canonical = session.photos[5].record.size
    assert report["zoom"]["natural"] == [canonical.width, canonical.height]  # вертикальный
    assert report["layout"]["scroll"] is False and report["layout"]["stage"] > 300

    labels, issues = read_labels(session.labels_path, "s1")
    assert issues == [] and labels is not None
    got = [(p.series, p.grade, dict(p.defects)) for p in labels.photos]
    assert got == [
        (1, Grade.BEST, {}),
        (1, Grade.SPARE, {Defect.EYES: Level.MINOR}),
        (2, Grade.BEST, {}),
        (2, Grade.REJECT, {Defect.FOCUS_SOFT: Level.VISIBLE}),
        (3, Grade.BEST, {}),
        (4, Grade.BEST, {Defect.CUT: Level.MINOR}),
    ]
