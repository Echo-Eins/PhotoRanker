"""Система не падает на грязной папке (выход в production): настоящий сервер по HTTP, модели —
подделки (tests/test_atlas_e2e.py). В папке рядом с нормальными кадрами — пустой файл, обрезанный
JPEG, текст под видом JPEG, PNG с размером 60 000 × 60 000 в заголовке, кадр 1 × 1, PNG с
прозрачностью, длинное имя с эмодзи, одинаковые имена в подпапках, скрытый и неподдерживаемый
файлы. После импорта один кадр удалён, другой переписан. Импорт, анализ, манифест (на обоих
языках), Атлас, журнал решений и экспорт отвечают, задания не падают, плохие файлы названы в
отчётах, а не роняют обработку остальных."""

import io
import struct
import sys
import threading
import time
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn
from PIL import Image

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
from tests.conftest import write_jpeg
from tests.test_series_stage import FakeEmbedding, NoSubjects
from tests.test_server_manifest import GrayFrameFocus
from tests.test_visual import ColorMeaning
from tests.test_web_e2e import free_port, wait_http

H = {"X-PhotoRanker": "1"}
LONG = "Свадьба 🎉 Анна и Пётр — первый танец, " * 2


def png_claiming(width: int, height: int) -> bytes:
    """PNG с огромным размером в заголовке и почти без данных: «бомба» распаковки."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"\x00" * 64))
        + chunk(b"IEND", b"")
    )


def dirty_folder(root: Path) -> None:
    rng = np.random.default_rng(3)
    for k in range(6):  # две серии нормальных кадров
        img = np.full((96, 128, 3), (200, 60, 40) if k < 3 else (40, 90, 200), np.uint8)
        img = np.clip(img.astype(int) + rng.integers(-20, 20, img.shape), 0, 255).astype(np.uint8)
        write_jpeg(root / f"good_{k}.jpg", img, taken=datetime(2026, 10, 7, 10, k // 3 * 30, k % 3))
    write_jpeg(
        root / "day2" / "good_0.jpg",
        np.full((96, 128, 3), 120, np.uint8),
        taken=datetime(2026, 10, 8, 9),
    )
    write_jpeg(
        root / f"{LONG}.jpg", np.full((96, 128, 3), 90, np.uint8), taken=datetime(2026, 10, 7, 11)
    )
    write_jpeg(root / "tiny.jpg", np.full((1, 1, 3), 200, np.uint8))
    (root / "empty.jpg").write_bytes(b"")
    whole = (root / "good_0.jpg").read_bytes()
    (root / "truncated.jpg").write_bytes(whole[:300])
    (root / "text.jpg").write_text("это не снимок", encoding="utf-8")
    (root / "huge.png").write_bytes(png_claiming(60000, 60000))
    buf = io.BytesIO()
    Image.new("RGBA", (64, 48), (10, 200, 10, 90)).save(buf, "PNG")
    (root / "alpha.png").write_bytes(buf.getvalue())
    (root / ".hidden.jpg").write_bytes(whole)
    (root / "notes.txt").write_text("заметки", encoding="utf-8")


@contextmanager
def server(tmp_path: Path) -> Iterator[tuple[str, Any]]:
    fakes = {
        EmbeddingStage: FakeEmbedding(),
        SubjectsStage: NoSubjects(),
        FocusStage: GrayFrameFocus(),
        SemanticStage: ColorMeaning(),
    }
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
    display = Pipeline(tuple(fakes.get(type(s), s) for s in default_pipeline().stages))
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    port = free_port()
    services = start(
        ServerConfig(
            data=DataDir(tmp_path / "data"), port=port, workers=0, models_dir=tmp_path / "models"
        ),
        setup=lambda: AnalysisSetup(analysis, runtime, ()),
        previews_dir=tmp_path / "previews",
        display=display,
    )
    app = create_app(services, local_hosts=[f"127.0.0.1:{port}"])
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    try:
        wait_http(f"http://127.0.0.1:{port}/")
        yield f"http://127.0.0.1:{port}", services
    finally:
        srv.should_exit = True
        thread.join(timeout=15)
        services.close()


def idle(services: Any, limit: float = 120) -> list[dict[str, Any]]:
    """Все задания закончились; ни одно не упало. Возвращает их (новые — первыми)."""
    deadline = time.monotonic() + limit
    while any(j.state.value in ("queued", "running") for j in jobs.recent(services.db.catalog())):
        assert time.monotonic() < deadline, "задания не закончились"
        time.sleep(0.2)
    done = [j.json() for j in jobs.recent(services.db.catalog())]
    assert not [j for j in done if j["state"] == "failed"], done
    return done


def last(done: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    """Последнее задание этого вида (за импортом сервер сам ставит группы и Атлас)."""
    return next(j for j in done if j["kind"] == kind)


def test_dirty_folder_does_not_break_anything(tmp_path: Path) -> None:
    folder = tmp_path / "card"
    dirty_folder(folder)
    with (
        server(tmp_path) as (base, services),
        httpx.Client(base_url=base, headers=H, timeout=60) as c,
    ):
        r = c.post("/api/v1/shoots", json={"path": str(folder), "name": "Грязная папка"})
        assert r.status_code == 200, r.text
        ingest = last(idle(services), "ingest")
        result = ingest["result"]
        # плохие файлы названы, а не уронили импорт; скрытый и .txt не считаются
        assert result["added"] >= 8, result
        unread = " ".join(str(f) for f in result.get("failed", []))
        assert "empty.jpg" in unread and "text.jpg" in unread, result
        assert ".hidden" not in unread and "notes.txt" not in unread
        shoot = c.get("/api/v1/shoots").json()["shoots"][0]
        # после импорта: один кадр удалён, другой переписан
        (folder / "good_5.jpg").unlink()
        write_jpeg(folder / "good_4.jpg", np.zeros((96, 128, 3), np.uint8))

        r = c.post(f"/api/v1/shoots/{shoot['id']}/analyze", json={})
        assert r.status_code == 200, r.text
        idle(services)

        photos = c.get(f"/api/v1/shoots/{shoot['id']}/photos").json()["photos"]
        assert len(photos) >= 8
        # удалённый до анализа кадр анализ сам убрал из съёмки (проверка файлов)
        assert "good_5.jpg" not in {p["path"] for p in photos}
        for lang in ("ru", "en"):
            c.cookies.set("photoranker_lang", lang)
            m = c.get(f"/api/v1/shoots/{shoot['id']}/manifest")
            assert m.status_code == 200, m.text
            csv = c.get(
                f"/api/v1/shoots/{shoot['id']}/manifest",
                params={"format": "csv"},
            )
            assert csv.status_code == 200, csv.text
        good = next(p for p in photos if p["path"] == "good_0.jpg")
        trace = c.get(f"/api/v1/shoots/{shoot['id']}/photos/{good['id']}/trace")
        assert "judge" in trace.text.lower() or trace.json(), trace.text[:200]
        assert trace.status_code == 200, trace.text
        long = next(p for p in photos if p["path"].startswith("Свадьба"))
        assert c.get(f"/api/v1/photos/{long['id']}/preview", params={"max": 320}).status_code == 200

        # Атлас библиотеки собирается и с битыми кадрами
        deadline = time.monotonic() + 60
        while (a := c.get("/api/v1/atlas")).status_code != 200 or a.json()["n"] < 8:
            assert time.monotonic() < deadline, a.text[:300]
            time.sleep(0.5)

        # экспорт всего, кроме брака: удалённый после анализа — в отчёте, остальное скопировано
        (folder / "good_3.jpg").unlink()
        for flat in (False, True):
            dest = tmp_path / f"export-{flat}"
            r = c.post(
                f"/api/v1/shoots/{shoot['id']}/export",
                json={"folder": str(dest), "which": "not_rejected", "flat": flat},
            )
            assert r.status_code == 200, r.text
            export = last(idle(services), "export")
            res = export["result"]
            assert res["copied"] >= 6 and any("good_3" in m for m in res["missing"]), res
            names = [p.name for p in dest.rglob("*") if p.is_file()]
            assert not any(n.endswith(".tmp") or n.startswith(".") for n in names), names
            if flat:
                assert all(p.parent == dest for p in dest.rglob("*") if p.is_file())
                assert "good_0 (2).jpg" in names or "good_0 (2).JPG" in names, names

        # выборка из Атласа: план (кадры, файлы, имена), список, копия; кадра нет — в gone
        pick = [p["id"] for p in photos if p["path"] in ("good_0.jpg", "day2/good_0.jpg")]
        body = {"photos": {shoot["id"]: [*pick, "нет-такого"]}, "flat": True}
        plan = c.post("/api/v1/export/plan", json=body).json()
        assert (plan["photos"], plan["gone"], plan["files"]) == (2, 1, 2), plan
        assert sorted(plan["names"]) == ["good_0 (2).jpg", "good_0.jpg"], plan
        assert plan["bytes"] > 0
        assert plan["shoots"] == [{"id": shoot["id"], "name": shoot["name"], "photos": 2}], plan
        listing = c.post("/api/v1/export.txt", json=body)
        assert listing.status_code == 200 and len(listing.text.splitlines()) == 2, listing.text
        assert c.post("/api/v1/export/plan", json={"photos": {}}).status_code == 422
        assert c.post("/api/v1/export/plan", json={"photos": {"нет": ["x"]}}).status_code == 404
        dest = tmp_path / "export-selection"
        r = c.post("/api/v1/export", json={**body, "folder": str(dest)})
        assert r.status_code == 200, r.text
        res = last(idle(services), "export")["result"]
        assert (res["copied"], res["gone"]) == (2, 1), res
        assert sorted(p.name for p in dest.iterdir()) == ["good_0 (2).jpg", "good_0.jpg"]
