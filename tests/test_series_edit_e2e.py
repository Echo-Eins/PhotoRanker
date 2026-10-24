"""Исправление серий из сетки в настоящем браузере: правка уходит на сервер, серии и выбор
лучшего пересчитываются заданием анализа, сетка показывает новый состав, «Отменить» в
уведомлении возвращает прежний. Конвейер — подделки без моделей (tests/test_calibrate):
сцены A и B похожи на 0,80 и по порогу 0,75 склеены — внутри серии «две?», сцена C
похожа на B на 0,72 — её граница тоже под вопросом."""

import json
import subprocess
import threading
from pathlib import Path

import pytest
import uvicorn

from photoranker.ingest import ingest_directory
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.runner import Runner
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.server.app import create_app
from photoranker.server.config import ServerConfig
from photoranker.server.datadir import DataDir
from photoranker.server.services import start
from photoranker.stages.embedding import EmbeddingStage
from photoranker.stages.focus import FocusStage
from photoranker.stages.subjects import SubjectsStage
from photoranker.storage.catalog import Catalog
from tests.test_calibrate import PIPELINE, AngleEmbedding, make_shoot
from tests.test_ranking import GrayFocus
from tests.test_series_stage import SquareFace
from tests.test_web_e2e import CHROME, NODE, free_port, wait_http

pytestmark = pytest.mark.slow
SCRIPT = Path(__file__).parent / "web" / "e2e_series.mjs"


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_series_edits_from_the_grid(tmp_path: Path) -> None:
    make_shoot(tmp_path, "shoot")
    library = tmp_path / "lib.db"
    with Catalog(library) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Сцены")
        assert Runner(catalog, PIPELINE, workers=0).run(shoot).failed == 0

    # показ — стадии по умолчанию с теми же подделками: отпечатки серий и оценок совпадают
    fakes = {EmbeddingStage: AngleEmbedding(), SubjectsStage: SquareFace(), FocusStage: GrayFocus()}
    display = Pipeline(tuple(fakes.get(type(s), s) for s in default_pipeline().stages))
    assert display.fingerprint("ranking") == PIPELINE.fingerprint("ranking")
    port, debug_port = free_port(), free_port()
    services = start(
        ServerConfig(data=DataDir(tmp_path / "data", library), port=port, workers=0),
        setup=lambda: AnalysisSetup(PIPELINE, None, ()),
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
            f"--user-data-dir={tmp_path / 'chrome-profile'}", "--no-first-run",
            "--no-default-browser-check", "--disable-gpu", "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        wait_http(f"http://127.0.0.1:{port}/")
        wait_http(f"http://127.0.0.1:{debug_port}/json/version")
        run = subprocess.run(
            [
                NODE,
                str(SCRIPT),
                str(debug_port),
                f"http://127.0.0.1:{port}/#/s/{shoot.id}",
                str(tmp_path / "screens"),  # снимки экрана — для просмотра глазами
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
    first, last = report["initial"]
    assert first["doubt"] == "две?" and "6 кадров" in first["text"]  # A и B склеены
    # C похожа на B на 0,72 — в пределах 0,05 от порога: граница тоже сомнительна
    assert last["doubt"] == "граница?" and "другой сюжет" in last["title"]
    assert report["boundariesFilter"] == 2
    assert report["splitToast"].startswith("С этого кадра — новая серия (3 кадра)")
    assert [h["text"].split()[0] for h in report["afterSplit"]] == ["3", "3", "2"]
    assert "так разделили вы" in report["afterSplit"][1]["title"]
    assert report["undoClicked"] is True
    assert "8 кадров" in report["afterMerge"][0]["text"]
    assert [h["text"].split()[0] for h in report["afterSelection"]] == ["4", "2", "2"]
    assert report["firstFrameToast"].startswith("Кадр первый в серии")
    # A: лучший — 03, нерешённые 01 и 04 — брак, запасной 02 не тронут; следующая серия
    # без решения — 05 и 06, предложение системы — 06 (светлее — резче по подделке)
    assert report["acceptToast"].startswith("Лучший в серии — 03.jpg, в брак — 2 кадра")
    first = {f: report["afterAccept"][f] for f in ("01.jpg", "02.jpg", "03.jpg", "04.jpg")}
    assert first == {"01.jpg": "reject", "02.jpg": "keep", "03.jpg": "best", "04.jpg": "reject"}
    assert report["focusAfterAccept"] == "06.jpg"
    assert [report["afterAcceptUndo"][f] for f in ("01.jpg", "03.jpg", "04.jpg")] == [None] * 3
    assert report["afterAcceptUndo"]["02.jpg"] == "keep"  # P — отдельный шаг, не отменён
    assert report["focusAfterNext"] == "08.jpg"  # N: следующая серия — 07 и 08
    why = dict(report["compareWhy"])
    assert why["08.jpg"] == "лучший из сравниваемых"
    # у 07 — свои дефекты (мягче лучшего); пересвет у 08 (яркость 245) — у порога доли
    # выбитого, и зависит от декодера JPEG: в Windows он есть, в Linux — нет
    assert why["07.jpg"].startswith("ниже лучшего: ") and "резкость главного ниже" in why["07.jpg"]
    # слепой отбор: подсказки скрыты целиком, серии и их границы — остаются
    assert report["adviceBefore"] > 0
    off = report["adviceOff"]
    assert off["body"] == "off" and off["verdicts"] == off["dots"] == off["pickBest"] == 0
    assert off["boundaries"] == ["Границы серий"]
    assert report["adviceBack"] == report["adviceBefore"]
    # правки — в каталоге: осталась одна (выделенные кадры), отменённые удалены
    with Catalog(library, readonly=True) as catalog:
        edits = catalog.edits(f"shoot:{shoot.id}", "series")
    assert {e.op.value for e in edits} <= {"together", "apart"} and edits
