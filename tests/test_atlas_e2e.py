"""Атлас в настоящем браузере (Ф4; docs/ATLAS.md, раздел 8): Chrome без окна, один и тот же
сценарий в графе и в плоском режиме — «плоский режим умеет всё то же»: поиск и перелёт одной
клавишей, рамка и решение, граф, экскурсия, уровень вверх, лента времени, мини-карта,
раскладка с перетеканием, адрес вида после перезагрузки, сохранённый вид.

Медленный: `pytest -m slow tests/test_atlas_e2e.py`; без Chrome или Node пропускается. Граф —
на программном WebGL (SwiftShader): проверяется поведение, а не скорость (скорость —
tools/atlas_bench.mjs)."""

import json
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import uvicorn

from photoranker.ingest import ingest_directory
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.models import ModelRuntime
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.server import jobs
from photoranker.server.app import create_app
from photoranker.server.config import ServerConfig
from photoranker.server.datadir import DataDir
from photoranker.server.services import start
from photoranker.stages.embedding import EmbeddingStage
from photoranker.stages.exposure import ExposureStage
from photoranker.stages.focus import FocusStage
from photoranker.stages.ranking import RankingStage
from photoranker.stages.semantic import SemanticStage
from photoranker.stages.series import SeriesStage
from photoranker.stages.subjects import SubjectsStage
from photoranker.storage.catalog import Catalog
from tests.conftest import write_jpeg
from tests.test_series_stage import FakeEmbedding, NoSubjects
from tests.test_server_manifest import GrayFrameFocus
from tests.test_visual import ColorMeaning
from tests.test_web_e2e import CHROME, NODE, free_port, wait_http

pytestmark = pytest.mark.slow
SCRIPT = Path(__file__).parent / "web" / "e2e_atlas.mjs"
LIVE = Path(__file__).parent / "web" / "e2e_atlas_live.mjs"
GRAPH = Path(__file__).parent / "web" / "e2e_atlas_graph.mjs"
COLORS = {"red": (200, 40, 40), "green": (40, 180, 60), "blue": (40, 60, 200)}


def library(folder: Path) -> None:
    """Три события (утро, день, вечер), в каждом — серии похожих кадров одного цвета."""
    rng = np.random.default_rng(5)
    for hour, color in ((9, "red"), (13, "green"), (19, "blue")):
        for i in range(9):
            img = np.full((96, 128, 3), COLORS[color], np.uint8)
            img = np.clip(img.astype(int) + rng.integers(-25, 25, img.shape), 0, 255).astype(
                np.uint8
            )
            img[: 20 + i * 5, : 30 + i * 3] = 255 - img[: 20 + i * 5, : 30 + i * 3]  # различимы
            write_jpeg(
                folder / f"{color}_{i}.jpg",
                img,
                taken=datetime(2026, 10, 7, hour, i // 3 * 20, i % 3),
            )


@dataclass
class Served:
    services: Any
    port: int
    debug_port: int
    shoot: Any
    folder: Path
    path: Path

    def idle(self, limit: float = 180) -> None:
        deadline = time.monotonic() + limit
        while any(
            j.state.value in ("queued", "running") for j in jobs.recent(self.services.db.catalog())
        ):
            assert time.monotonic() < deadline, "задания не закончились"
            time.sleep(0.2)
        failed = [
            j.json() for j in jobs.recent(self.services.db.catalog()) if j.state.value == "failed"
        ]
        assert not failed, failed

    def analyze(self) -> None:
        jobs.submit(self.services.db.catalog(), jobs.JobKind.ANALYZE, self.shoot.id, {})
        self.services.runner.wake()


@contextmanager
def served(tmp_path: Path) -> Iterator[Served]:
    """Сервер с разобранной съёмкой (три события) и Chrome без окна с программным WebGL."""
    library(tmp_path / "shoot")
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "День")
    analysis = Pipeline(
        (
            FakeEmbedding(),
            NoSubjects(),
            GrayFrameFocus(),
            ExposureStage(),
            ColorMeaning(),
            SeriesStage(),
            RankingStage(),
        )
    )
    fakes = {
        EmbeddingStage: FakeEmbedding(),
        SubjectsStage: NoSubjects(),
        FocusStage: GrayFrameFocus(),
        SemanticStage: ColorMeaning(),
    }
    display = Pipeline(tuple(fakes.get(type(s), s) for s in default_pipeline().stages))
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    port, debug_port = free_port(), free_port()
    services = start(
        ServerConfig(
            data=DataDir(tmp_path / "data", path),
            port=port,
            workers=0,
            models_dir=tmp_path / "models",
        ),
        setup=lambda: AnalysisSetup(analysis, runtime, ()),
        previews_dir=tmp_path / "previews",
        display=display,
    )
    app = create_app(services, local_hosts=[f"127.0.0.1:{port}"])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    chrome = None
    try:
        wait_http(f"http://127.0.0.1:{port}/")
        it = Served(services, port, debug_port, shoot, tmp_path / "shoot", path)
        it.analyze()
        it.idle()
        assert CHROME is not None and NODE is not None
        chrome = subprocess.Popen(
            [
                CHROME, "--headless=new", f"--remote-debugging-port={debug_port}",
                "--lang=ru-RU", "--accept-lang=ru-RU,ru",
                f"--user-data-dir={tmp_path / 'chrome-profile'}", "--no-first-run",
                "--no-default-browser-check", "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader", "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )  # fmt: skip
        wait_http(f"http://127.0.0.1:{debug_port}/json/version")
        yield it
    finally:
        if chrome is not None:
            chrome.terminate()
            chrome.wait(timeout=15)
        server.should_exit = True
        thread.join(timeout=15)
        services.close()


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_atlas_in_browser(tmp_path: Path) -> None:
    import httpx

    with served(tmp_path) as it:
        port, debug_port, shoot = it.port, it.debug_port, it.shoot
        atlas = httpx.get(f"http://127.0.0.1:{port}/api/v1/atlas").json()
        deadline = time.monotonic() + 60  # пространство досчитывают фон и задание atlas
        while not (atlas["exact"] and all(p["ready"] for p in atlas["pages"])):
            assert time.monotonic() < deadline, atlas["exact"]
            time.sleep(0.3)
            atlas = httpx.get(f"http://127.0.0.1:{port}/api/v1/atlas").json()
        events = sorted(
            (g for g in atlas["groups"] if g["kind"] == "event"), key=lambda g: g["name"]
        )
        assert len(events) == 3, [g["name"] for g in atlas["groups"]]
        target = events[0]["name"]
        assert NODE is not None
        reports = {}
        for mode in ("graph", "2d"):
            run = subprocess.run(
                [NODE, str(SCRIPT), str(debug_port), f"http://127.0.0.1:{port}", mode, target],
                capture_output=True,
                encoding="utf-8",
                timeout=240,
                check=False,
            )
            assert run.returncode == 0, run.stdout + run.stderr
            reports[mode] = json.loads(run.stdout.strip().splitlines()[-1])
        decided = httpx.get(f"http://127.0.0.1:{port}/api/v1/shoots/{shoot.id}/manifest").json()

    (tmp_path / "atlas-report.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2))
    for mode, r in reports.items():
        assert "failure" not in r, (
            f"{mode}: {r.get('failure')}\n{json.dumps(r, ensure_ascii=False)[:2000]}"
        )
        assert r["errors"] == [], (mode, r["errors"])
        assert r["n"] == 27
        # поиск → Enter: фокус на событии, крошки, камера — у группы, видны её кадры
        assert r["focus"] == target and r["crumbs"] == ["Библиотека", target], (mode, r)
        assert r["flyDistance"] < max(1.0, r["groupRadius"]), (mode, r)
        assert r["visibleInFocus"] == 9
        # рамка выделила кадры события, P — решение на сервере
        assert r["selected"] == 9, (mode, r)
        assert r["layoutAfterRating"] == "similarity" and r["ratingsInModel"] == [4] * 9, (mode, r)
        assert r["graphNodes"] > 1
        kinds = {k for k, _ in r["edges"]}
        assert "time" in kinds and r["edgesDrawn"], (mode, r["edges"])
        assert all(forward for k, forward in r["edges"] if k == "time")  # пунктир — в будущее
        assert target in r["tourCaption"] and r["tourStopped"]
        assert r["focusAfterUp"] is None
        assert r["timeRange"] is not None and r["visibleAfterTime"] < 27 and r["timeCleared"]
        assert r["minimapMoved"], (mode, r)
        assert r["layout"] == "time" and r["layoutButton"] == "time"
        assert r["hashHasLayout"] and r["camRestored"], (mode, r)
        assert f"Проверка {mode}" in r["views"]
    kept = {p["photo_id"] for p in decided["photos"] if p["decision"]["value"] == "keep"}
    assert set(reports["graph"]["selectedIds"]) <= kept  # P записал «оставить» на сервер
    rated = {p["photo_id"] for p in decided["photos"] if p["decision"]["rating"] == 4}
    assert set(reports["graph"]["selectedIds"]) <= rated  # Shift + 4 — рейтинг на сервере


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_atlas_fills_live_in_browser(tmp_path: Path) -> None:
    """Страница открыта — съёмка пополняется (как загрузка с телефона): новые кадры появляются
    в пространстве сами, без перезагрузки; выделение и камера — те же. В графе и в 2D."""
    import httpx

    with served(tmp_path) as it:
        assert NODE is not None
        extra = 0
        for mode in ("graph", "2d"):
            proc = subprocess.Popen(
                [NODE, str(LIVE), str(it.debug_port), f"http://127.0.0.1:{it.port}", mode],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
            )
            assert proc.stdout is not None
            first = proc.stdout.readline().strip()
            assert first == "ready", first + (proc.stderr.read() if proc.stderr else "")
            # пополнение: три новых кадра того же утра — анализ, фон Атласа
            for i in range(3):
                # своё содержимое в каждой фазе: id кадра — хэш содержимого
                tint = {"graph": 40, "2d": 160}[mode]
                img = np.full((96, 128, 3), (180 + 20 * i, tint, 30), np.uint8)
                img[: 30 + 10 * i, :40] = 20
                write_jpeg(
                    it.folder / f"new_{mode}_{i}.jpg", img, taken=datetime(2026, 10, 7, 9, 50, i)
                )
            with Catalog(it.path) as catalog:
                ingest_directory(catalog, it.folder, "День")
            it.analyze()
            extra += 3
            out, err = proc.communicate(timeout=240)
            r = json.loads(out.strip().splitlines()[-1])
            server = httpx.get(f"http://127.0.0.1:{it.port}/api/v1/atlas").json()
            states = [(j.kind.value, j.state.value) for j in jobs.recent(it.services.db.catalog())]
            atlas_events = [e.data for e in list(it.services.events._buffer) if e.type == "atlas"]
            assert "failure" not in r, (
                f"{mode}: {r.get('failure')}\nсервер: n={server['n']} seq={server['seq']} "
                f"задания {states[:6]} события {atlas_events[-4:]}\n{err[-2000:]}"
            )
            assert r["errors"] == [], (mode, r["errors"])
            n = httpx.get(f"http://127.0.0.1:{it.port}/api/v1/atlas").json()["n"]
            assert r["n1"] > r["n0"] and r["n1"] <= n == 27 + extra, (mode, r, n)
            assert r["selected1"] == r["selected0"], mode  # выделение — те же кадры
            assert r["cam1"] == r["cam0"], mode  # вид не прыгнул
            assert r["drawn"] == r["n1"], mode  # новые кадры — в сцене
            assert r["visible"] == r["n1"], mode
            assert "пополнилось" in r["status"] or r["n1"] == r["n0"], (mode, r["status"])


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_graph_view_in_browser(tmp_path: Path) -> None:
    """Граф (основной вид Атласа): без наложений на любом масштабе, масштаб колесом не вязнет,
    крупный кадр — превью не мельче экранного размера, подписи — над своими кадрами, цвет и
    размер — с легендой и заметной разницей, экскурсия показывает снимок; вид группы — её
    кадры разделами по порядку, ← → — по нему; вход значком — окно выбора области."""
    import httpx

    with served(tmp_path) as it:
        assert NODE is not None
        # коллекция из четырёх кадров — второй вариант области (выбирать есть из чего)
        some = httpx.get(f"http://127.0.0.1:{it.port}/api/v1/atlas").json()["photos"]["id"][:4]
        made = httpx.post(
            f"http://127.0.0.1:{it.port}/api/v1/groups",
            json={"kind": "manual", "name": "Отбор", "photos": some},
            headers={"X-PhotoRanker": "1"},
        )
        assert made.status_code == 200, made.text
        collection = made.json()["group"]["id"]
        run = subprocess.run(
            [NODE, str(GRAPH), str(it.debug_port), f"http://127.0.0.1:{it.port}", collection],
            capture_output=True,
            encoding="utf-8",
            timeout=240,
            check=False,
        )
        assert run.returncode == 0, run.stdout + run.stderr
        r = json.loads(run.stdout.strip().splitlines()[-1])
        (tmp_path / "graph-report.json").write_text(json.dumps(r, ensure_ascii=False, indent=2))
    assert "failure" not in r, f"{r.get('failure')}\n{json.dumps(r, ensure_ascii=False)[:3000]}"
    assert r["errors"] == [], r["errors"]
    for view in ("overview", "middle", "close"):
        assert r[view]["shown"] > 0 and r[view]["hits"] == 0, (view, r[view])
    # подписи: вплотную над верхним рядом своих кадров и по ширине — над ними
    assert len(r["labels"]) == 3, r["labels"]
    for lab in r["labels"]:
        assert -2 <= lab["gap"] <= 30, lab
        assert lab["x0"] - 40 <= lab["centre"] <= lab["x1"] + 40, lab
    # колесо: каждый шаг — то же умножение (не мельчает у цели), предел достигается
    assert r["zoom"]["minRatio"] > 1.1, (
        r["zoom"],
        r["wheelTarget"],
    )  # каждый шаг заметно ближе
    assert r["zoom"]["last"] == r["zoom"]["max"], r["zoom"]
    # крупно: превью не мельче экранного размера снимка (и не больше оригинала: крупнее
    # его превью не бывает), с допуском на ступени размеров
    assert r["sharp"] and all(
        s["have"] >= min(s["need"], s["original"], 1280) * 0.8 for s in r["sharp"]
    ), r["sharp"]
    assert any(s["need"] > 64 * 1.5 for s in r["sharp"])  # и правда крупнее миниатюры атласа
    # легенда решений и подсветка по щелчку
    assert len(r["legend"]) == 5 and r["legend"][0].startswith("лучший"), r["legend"]
    assert r["highlighted"] and r["highlighted"] > 0
    assert r["sizes"][0] < 0.8 < r["sizes"][1] + 1e-6, r["sizes"]  # размер по баллу — заметно
    # пункт без данных (людей нет) — недоступен и объясняет почему, а не «ничего не меняет»
    assert r["personOption"][0] and "людей нет" in r["personOption"][1], r["personOption"]
    assert isinstance(r["hoverDim"], list) and min(r["hoverDim"]) < 1 <= max(r["hoverDim"])
    # вид группы: все кадры события, разделы «брак сверху» — по решениям, без наложений
    f = r["focus"]
    assert f["mode"] == "focus" and f["laid"] == f["size"] and f["orderShown"], f
    titles = [name for name, _ in f["sections"]]
    rank = {"Брак": 0, "Проверить": 1, "Дубликаты": 2, "Остальные — по качеству": 3}
    assert all(t in rank for t in titles) and titles == sorted(titles, key=rank.get), titles
    for name, decs in f["sections"]:
        want = {"Брак": {"reject"}, "Проверить": {"review"}, "Дубликаты": {"duplicate"}}
        assert set(decs) <= want.get(name, {"best", "keep"}), (name, decs)
    assert any(lab.startswith(titles[0]) for lab in f["labels"]), f["labels"]
    assert r["focusOverlaps"]["shown"] == f["size"] and r["focusOverlaps"]["hits"] == 0
    assert r["steps"] == [0, 1, 2, 1], r["steps"]
    # башня: открыта поверх графа, этажи — разделы, щелчок, ← →, колесо, превью вблизи, Esc
    t = r["tower"]
    assert t["opened"] and t["override"] and t["frames"] > 0 and t["seq"], t
    assert t["floors"] == t["sections"] and t["label"] and t["url"], t
    assert r["towerClick"] == [1, True], r["towerClick"]
    assert r["towerSteps"] == [2, 2], r["towerSteps"]
    assert r["towerWheel"] > 2, r["towerWheel"]
    assert r["towerHi"]["shown"] > 0, r["towerHi"]
    assert r["towerClosed"] == {"tower": None, "override": None, "hidden": True, "mode": "focus"}, (
        r["towerClosed"]
    )
    # башня не прячется в свёрнутом навигаторе: кнопка — в панели группы, она же закрывает
    assert r["towerButton"] == {
        "visible": True,
        "opened": True,
        "label": "✕ закрыть башню",
        "shut": True,
    }, r["towerButton"]
    # ползунок места тянется мышью: посередине — середина порядка, внизу — конец
    n = r["trackEnd"][1]
    assert abs(r["trackMid"] - (n - 1) / 2) <= 1, (r["trackMid"], n)
    assert r["trackEnd"][0] == n - 1, r["trackEnd"]
    # скорость проезда — ×4 после двух «быстрее», запомнена
    assert r["towerSpeed"] == [4, 4, "×4"], r["towerSpeed"]
    # листание: заглушка, пока листают (чёткий — не сразу), в движении превью ≤ 640; встали —
    # чёткий снимок выбранного
    assert all(d == ["CANVAS", None] for d in r["flip"]["during"]), r["flip"]
    assert all(t <= 640 for t in r["flip"]["tiers"]), r["flip"]
    assert r["flip"]["after"] == ["IMG", "1", True], r["flip"]
    # связи выбранного: панель крупная, кадры — миниатюрами не меньше 40 px, фильтр видов,
    # размеры, свернуть, щелчок мимо узлов не трогает выбор, щелчок по кадру — выбрать, назад
    rel = r["rel"]
    assert rel["w"] >= 480 and rel["h"] >= 380 and rel["nodes"] > 1 and rel["edges"] > 0, rel
    assert rel["minPhoto"] >= 40 and rel["kinds"], rel
    assert r["relFilter"] == [True, True], r["relFilter"]
    sz = r["relSizes"]
    assert sz["s0"] < sz["s1"] < sz["s2"] and sz["back"] == sz["s0"] and sz["min"] < 60, sz
    assert r["relKeepsSelection"], r
    assert r.get("relPick") == [True, True, True] and r.get("relBack"), (
        r.get("relPick"),
        r.get("relBack"),
    )
    assert r["relClosed"], r
    # цвет внутри группы — только её события: одно событие на все её кадры
    sl = r["scopedLegend"]
    assert sl["events"] > 1 and sl["legend"] == [[sl["legend"][0][0], sl["size"]]], sl
    # выбор: в панели сразу снимок (заглушка или готовый); сосед — чёткий без ожидания
    assert r["instant"]["one"]["first"] in ("CANVAS", "IMG"), r["instant"]
    assert r["instant"]["next"]["first"] == "IMG" and r["instant"]["next"]["ms"] < 100, r["instant"]
    assert r["timeOrder"] == {"order": "time", "sorted": True, "sections": 1, "url": True}, r[
        "timeOrder"
    ]
    # вход значком — без окна, прежняя область; кнопка «Съёмки» — список: съёмка и коллекция
    assert r["scopeEntry"] == {"dialog": False, "scope": "library"}, r["scopeEntry"]
    assert {kind for kind, _, _ in r["scope"]["rows"]} == {"shoot", "group"}, r["scope"]
    assert r["scope"]["expanded"] == "true", r["scope"]
    # отмечена только коллекция — её кадры; список остался открытым у новой кнопки, Esc — закрыт
    assert r["scoped"]["n"] == 4 and r["scoped"]["scope"] == f"group:{collection}", r["scoped"]
    assert r["scoped"]["button"] == "Отбор" and "scope=group" in r["scoped"]["hash"], r["scoped"]
    assert r["scoped"]["popOpen"] and r["scoped"]["expanded"] == "true", r["scoped"]
    assert r["scopeClosed"], r
    # экскурсия: снимок на экране — крупно, но не растянут больше натуральной величины
    assert r["tour"]["w"] >= min(300, r["tour"]["natural"]) - 1 and "из" in r["tour"]["text"], r[
        "tour"
    ]


EXPORT = Path(__file__).parent / "web" / "e2e_atlas_export.mjs"


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_export_from_atlas_in_browser(tmp_path: Path) -> None:
    """Экспорт из Атласа: «Экспорт» съёмки — её карта в режиме отбора; щелчок — в выборку и
    обратно (отметка доходит до шейдера), двойной щелчок открывает кадр и выборку не меняет,
    рамка добавляет и убирает, «Без брака» — разом; выборка переживает перезагрузку; без режима
    щелчок — выбор; копия выборки «в одну папку» — файлы на диске."""
    dest = tmp_path / "export"
    with served(tmp_path) as it:
        assert NODE is not None
        run = subprocess.run(
            [NODE, str(EXPORT), str(it.debug_port), f"http://127.0.0.1:{it.port}", str(it.shoot.id),
             str(dest)],
            capture_output=True, encoding="utf-8", timeout=300, check=False,
        )  # fmt: skip
        assert run.returncode == 0, run.stdout + run.stderr
        r = json.loads(run.stdout.strip().splitlines()[-1])
        (tmp_path / "export-report.json").write_text(json.dumps(r, ensure_ascii=False, indent=2))
        it.idle()
    assert "failure" not in r, f"{r.get('failure')}\n{json.dumps(r, ensure_ascii=False)[:3000]}"
    assert r["errors"] == [], r["errors"]
    assert r["entry"] == {
        "scope": True, "pressed": "true", "collecting": True, "hint": True, "count": 0,
    }, r["entry"]  # fmt: skip
    group = r["groupSize"]
    assert r["clickOne"] == {"count": 1, "shader": 2, "selected": 0, "thumbs": 1, "button": "1"}
    assert r["clickTwice"] == {"count": 0, "shader": 0, "thumbs": 0}, r["clickTwice"]
    assert r["dblclick"] == 0 and r["back"] == {"collecting": True, "count": 0}, r
    assert r["rect"] == group and r["rectRemove"] == 0, r
    good = int(r["quickLabel"].lstrip("+"))
    assert 0 < good <= group and r["quick"] == {"count": good, "after": True}, r
    assert r["reload"] == {"count": good, "before": good, "button": str(good)}, r["reload"]
    assert r["plainClick"] == {"count": good, "selected": 1, "panel": False, "url": False}, r
    assert r["dialog"]["total"] == str(good) and r["dialog"]["names"] == good, r["dialog"]
    assert r["dialog"]["wide"] <= 0, r["dialog"]
    assert f"скопировано {good}" in r["toast"], r["toast"]
    copied = sorted(p.name for p in dest.iterdir())
    assert len(copied) == good and all(p.is_file() for p in dest.iterdir()), copied
