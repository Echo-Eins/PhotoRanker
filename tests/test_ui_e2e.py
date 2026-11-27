"""Интерфейс отбора в настоящем браузере: Chrome без окна, сценарий клавишами и мышью,
итог — в каталоге и на диске. Медленный: pytest -m slow; без Chrome, Node или моделей
лиц пропускается (модели GPU — поддельные: тест не зависит от видеокарты)."""

import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

import cv2
import pytest
import uvicorn

from photoranker.assets import FACE_ASSETS, missing
from photoranker.domain.decisions import Choice, Decision
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime, default_models_dir
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.runner import Runner
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.server.app import create_app
from photoranker.server.config import ServerConfig
from photoranker.server.datadir import DataDir
from photoranker.server.services import start
from photoranker.stages.animals import AnimalStage
from photoranker.stages.exposure import ExposureStage
from photoranker.stages.faces import FaceDetectionStage, FaceStage
from photoranker.stages.focus import FocusStage
from photoranker.stages.probes import FaceProbeStage
from photoranker.stages.ranking import RankingStage
from photoranker.stages.series import SeriesStage
from photoranker.stages.sharpness import SharpnessMapStage
from photoranker.stages.subjects import SubjectsStage
from photoranker.storage.catalog import Catalog
from tests.conftest import real_rgb, write_jpeg
from tests.test_series_stage import FakeEmbedding, NoDetections, NoPoses
from tests.test_web_e2e import CHROME, NODE, free_port, wait_http

pytestmark = pytest.mark.slow
SCRIPT = Path(__file__).parent / "web" / "e2e_ui.mjs"
DATA = Path(__file__).parent / "data" / "faces"


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
@pytest.mark.skipif(bool(missing(FACE_ASSETS, default_models_dir())), reason="нет моделей лиц")
def test_interface_end_to_end(tmp_path: Path) -> None:
    shoot_dir = tmp_path / "shoot"
    astronaut = cv2.resize(real_rgb("astronaut"), (1536, 1536), interpolation=cv2.INTER_LANCZOS4)
    plan = [
        ("astro_1.jpg", astronaut, (12, 0, 0)),
        ("astro_2.jpg", cv2.GaussianBlur(astronaut, (0, 0), 1.5), (12, 0, 1)),  # та же серия
        (
            "wink.jpg",
            cv2.cvtColor(cv2.imread(str(DATA / "wink.jpg")), cv2.COLOR_BGR2RGB),
            (12, 1, 0),
        ),
        (
            "closed.jpg",
            cv2.cvtColor(cv2.imread(str(DATA / "closed_eyes.jpg")), cv2.COLOR_BGR2RGB),
            (12, 2, 0),
        ),
        (
            "upside.jpg",
            cv2.cvtColor(cv2.imread(str(DATA / "upside_down.jpg")), cv2.COLOR_BGR2RGB),
            (12, 3, 0),
        ),
        ("coffee.jpg", real_rgb("coffee"), (12, 4, 0)),
    ]
    for name, rgb, (h, m, s) in plan:
        write_jpeg(shoot_dir / name, rgb, taken=datetime(2026, 10, 7, h, m, s))
    second = tmp_path / "second"
    write_jpeg(second / "x.jpg", real_rgb("camera"), taken=datetime(2026, 10, 7, 13))

    # детектора людей нет: человек — по лицу, и он же главный объект (поддельный детектор
    # ставил «человека» посреди кадра мимо лица, и моргнувший становился не-главным — а у
    # не-главного закрытые глаза не брак)
    stages = (
        SharpnessMapStage(),
        FaceDetectionStage(),
        FaceStage(),
        FaceProbeStage(),
        NoDetections(),
        NoPoses(),
    )
    ranking = (ExposureStage(), FakeEmbedding(), SeriesStage(), RankingStage())
    pipeline = Pipeline((*stages, AnimalStage(), SubjectsStage(), FocusStage(), *ranking))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, shoot_dir, "Портреты")
        runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
        assert Runner(catalog, pipeline, workers=0, models=runtime).run(shoot).failed == 0

    port, debug_port = free_port(), free_port()
    services = start(
        ServerConfig(data=DataDir(tmp_path / "data", path), port=port, workers=0),
        setup=lambda: AnalysisSetup(Pipeline((SharpnessMapStage(),)), None, ()),
        previews_dir=tmp_path / "previews",
        display=pipeline,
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
    export = tmp_path / "export"
    try:
        wait_http(f"http://127.0.0.1:{port}/")
        wait_http(f"http://127.0.0.1:{debug_port}/json/version")
        run = subprocess.run(
            [
                NODE,
                str(SCRIPT),
                str(debug_port),
                f"http://127.0.0.1:{port}/",
                str(second),
                str(export),
            ],
            capture_output=True,
            encoding="utf-8",
            timeout=180,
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
    assert (report["cardsBefore"], report["cardsAfter"]) == (1, 2)  # импорт через диалог
    assert report["cells"] == 6 and report["groups"] == 5  # пара астронавтов — одна серия
    expected = {
        "astro_1.jpg": ["pick", 0],
        "astro_2.jpg": ["reject", 0],
        "wink.jpg": ["none", 0],  # звёзды отменены Ctrl+Z
        "closed.jpg": ["none", 0],
        "upside.jpg": ["none", 2],  # Shift+→ и 2 — двум выделенным
        "coffee.jpg": ["none", 2],
    }
    # оценки: лучший в серии астронавтов — резкий; закрытые глаза — брак; одиночные — без значка
    badges = report["verdictBadges"]
    assert (badges["astro_1.jpg"], badges["astro_2.jpg"], badges["closed.jpg"]) == (
        "лучший",
        None,
        "брак",
    )
    assert all(badges[p] != "лучший" for p in ("wink.jpg", "upside.jpg", "coffee.jpg"))
    # «Лучшие» — лучший в серии и одиночные кадры без брака (по LABELING у одиночного —
    # оставить или брак); кадр с закрытыми глазами — брак, его отбор не трогает
    singles = ["wink.jpg", "upside.jpg", "coffee.jpg"]
    assert report["bestShown"] == ["astro_1.jpg", *singles]
    assert report["rejectedShown"] == ["closed.jpg"]
    assert "лучший кадр в 1 серии и 3 одиночных кадра без брака" in report["pickBestDialog"]
    untouched = {p: ["none", 0] for p in expected}
    picked = {p: ["pick", 0] for p in ["astro_1.jpg", *singles]}
    assert report["afterPickBest"] == {**untouched, **picked}
    assert report["afterPickBestUndo"] == untouched  # Ctrl+Z снимает весь отбор одним шагом
    assert report["verdictSection"].startswith(
        "РЕКОМЕНДАЦИЯ СИСТЕМЫ\nОЦЕНКА В СЕРИИ\nместо 1 из 2\nлучший в серии"
    )
    assert report["afterKeys"] == expected
    assert "выделено 2" in report["status"]
    assert report["picksShown"] == ["astro_1.jpg"]
    # резкость — относительно лучшего в серии, а не пиксели (σ — в строке «σ края»)
    assert "лучший" in report["mainMetric"] or "%" in report["mainMetric"]
    assert report["layersTargets"] > 0 and report["layersEyes"] >= 2
    assert report["zoomed"] == ["100 %"] and report["zoomedNext"] == ["100 %"]  # место сохранилось
    assert report["position"] == "2 из 6" and report["fitBack"] != ["100 %"]
    assert report["panes"] == 2 and report["compareZoom"] == ["100 %", "100 %"]
    assert report["compare4Fitted"] == [True] * 4  # панели сжались после появления — вписаны заново
    assert report["compare4Zoom"] == ["100 %"] * 4
    assert report["help"] == "Клавиши"
    assert "скопировано 1" in report["exportToast"]
    # первый экспорт предлагает место сам: …/PhotoRanker/<съёмка> в папке снимков пользователя
    assert Path(report["exportDefault"]).parent.name == "PhotoRanker", report["exportDefault"]

    with Catalog(path, readonly=True) as catalog:
        by_photo = catalog.decisions(shoot.id)
        stored = {loc.rel_path: by_photo[loc.photo] for loc in catalog.locations(shoot.id)
                  if loc.photo in by_photo}  # fmt: skip
    assert stored == {
        "astro_1.jpg": Decision(Choice.KEEP, 0),
        "astro_2.jpg": Decision(Choice.REJECT, 0),
        "upside.jpg": Decision(None, 2),
        "coffee.jpg": Decision(None, 2),
    }
    assert (export / "astro_1.jpg").read_bytes() == (shoot_dir / "astro_1.jpg").read_bytes()
    assert sorted(p.name for p in export.iterdir()) == ["astro_1.jpg"]


SERVER_SCRIPT = Path(__file__).parent / "web" / "e2e_server.mjs"


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_server_page_end_to_end(tmp_path: Path) -> None:
    """Страница «Сервер»: состояние, код сопряжения с QR, устройство входит кодом, его
    отзывают диалогом — и токен сразу перестаёт работать."""
    port, debug_port = free_port(), free_port()
    services = start(
        ServerConfig(data=DataDir(tmp_path / "data"), port=port, workers=0, network=True),
        previews_dir=tmp_path / "previews",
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
    shot = os.environ.get("PHOTORANKER_E2E_SHOT", "")
    try:
        wait_http(f"http://127.0.0.1:{port}/")
        wait_http(f"http://127.0.0.1:{debug_port}/json/version")
        run = subprocess.run(
            [
                NODE,
                str(SERVER_SCRIPT),
                str(debug_port),
                f"http://127.0.0.1:{port}/",
                shot,
                shot.replace(".png", "-pair.png") if shot else "",
            ],
            capture_output=True,
            encoding="utf-8",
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
        services.close()
    assert report["errors"] == [], report
    assert report["statusHasDisk"] and report["qr"] and len(report["code"]) == 6
    assert report["left"].startswith(("5:00", "4:5"))
    assert report["listed"] == ["Ноутбук Ани"] and report["deviceName"] == "Ноутбук Ани"
    assert report["revokedStatus"] == 401
