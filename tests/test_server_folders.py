"""Выбор папки без ввода пути (docs/SERVER.md, раздел 11): папки этого компьютера — только с
него самого; путь, вставленный в кавычках; импорт сразу с анализом; сведения о своей сборке
моделей не попадают в предупреждения итога анализа."""

import time
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.server.api.folders import clean_path
from photoranker.stages.sharpness import SharpnessMapStage
from tests.conftest import real_rgb, write_jpeg
from tests.server_env import NETWORK_URL, H, server

SETUP = AnalysisSetup(Pipeline((SharpnessMapStage(),)), None, (), ("модели x.onnx — своя сборка",))


def wait(client: TestClient, job_id: int, timeout: float = 60) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        job = client.get(f"/api/v1/jobs/{job_id}").json()["job"]
        if job["state"] not in ("queued", "running"):
            return job
        assert time.monotonic() < deadline, job
        time.sleep(0.02)


def test_clean_path() -> None:
    assert clean_path('  "C:\\Фото\\Свадьба"  ') == "C:\\Фото\\Свадьба"
    assert clean_path("'/home/u/Фото'") == "/home/u/Фото"
    assert clean_path("/home/u") == "/home/u"


def test_folders_list_places_and_count_photos(tmp_path: Path) -> None:
    shoot = tmp_path / "Съёмка"
    write_jpeg(shoot / "a.jpg", real_rgb("camera"))
    write_jpeg(shoot / "b.JPG", real_rgb("coffee"))
    (shoot / "notes.txt").write_text("x")
    (shoot / "Б день").mkdir()
    (shoot / "а утро").mkdir()
    (shoot / ".скрытая").mkdir()
    with server(tmp_path / "srv", network=True) as (_, client):
        start = client.get("/api/v1/folders").json()
        assert start["path"] is None and start["places"], start
        assert all(Path(p["path"]).is_dir() for p in start["places"])

        r = client.get("/api/v1/folders", params={"path": f'"{shoot}"'})  # «Копировать как путь»
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["path"] == str(shoot) and d["parent"] == str(tmp_path)
        assert [f["name"] for f in d["folders"]] == ["а утро", "Б день"]  # без скрытых, по алфавиту
        assert d["images"] == 2 and d["truncated"] is False

        assert (
            client.get("/api/v1/folders", params={"path": str(tmp_path / "нет")}).status_code == 404
        )
        assert client.get("/api/v1/folders", params={"path": "отн/путь"}).status_code == 422
        assert (
            client.post(
                "/api/v1/folders/reveal", json={"path": str(tmp_path / "нет")}, headers=H
            ).status_code
            == 404
        )

        # устройствам сети диск сервера не показывается
        code = client.post("/api/v1/pairings", headers=H).json()["code"]
        token = client.post(
            f"{NETWORK_URL}/api/v1/pair", json={"code": code, "kind": "app"}
        ).json()["token"]
        auth = {"Authorization": f"Bearer {token}"}
        assert client.get(f"{NETWORK_URL}/api/v1/folders", headers=auth).status_code == 403
        r = client.post(
            f"{NETWORK_URL}/api/v1/folders/reveal", json={"path": str(shoot)}, headers={**auth, **H}
        )
        assert r.status_code == 403


def test_import_with_analysis_and_quoted_path(tmp_path: Path) -> None:
    folder = tmp_path / "Съёмка 7 октября"
    write_jpeg(folder / "x.jpg", real_rgb("camera"), taken=datetime(2026, 10, 7, 13))
    with server(tmp_path / "srv", lambda: SETUP) as (_, client):
        r = client.post("/api/v1/shoots", json={"path": f'"{folder}"', "analyze": True}, headers=H)
        assert r.status_code == 200, r.text
        imported = wait(client, r.json()["job"]["id"])
        assert imported["state"] == "done" and imported["result"]["added"] == 1, imported
        analysis = wait(client, imported["result"]["analyze_job_id"])
        assert analysis["kind"] == "analyze" and analysis["state"] == "done", analysis
        assert analysis["shoot_id"] == imported["result"]["shoot_id"]
        assert analysis["result"]["computed"] == 1
        # сведения о своей сборке — не предупреждение: в итоге анализа их нет, на «Сервере» есть
        assert analysis["result"]["warnings"] == []
        env = client.get("/api/v1/env").json()
        assert env["warnings"] == [] and env["notes"] == list(SETUP.notes)
        assert client.get("/api/v1/status").json()["models"]["notes"] == list(SETUP.notes)

        # без analyze — только импорт, как раньше
        plain = wait(
            client,
            client.post("/api/v1/shoots", json={"path": str(folder)}, headers=H).json()["job"][
                "id"
            ],
        )
        assert plain["state"] == "done" and plain["result"]["analyze_job_id"] is None
        assert (
            client.post("/api/v1/shoots", json={"path": "отн/путь"}, headers=H).status_code == 422
        )
