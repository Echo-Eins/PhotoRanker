"""Журнал решений по API (docs/SERVER.md, раздел 11): кадр без анализа — наблюдатели ещё не
смотрели, решение за человеком; хроника съёмки со сводкой; чужой кадр и съёмка — 404."""

from pathlib import Path
from typing import Any

from photoranker.ingest import ingest_directory
from tests.server_env import server


def test_trace_and_journal_routes(tmp_path: Path, photo_factory: Any) -> None:
    photo_factory("1.jpg", "coffee")
    with server(tmp_path) as (services, client):
        shoot, _ = ingest_directory(services.db.catalog(), tmp_path / "shoot", "Съёмка")
        (pid,) = {loc.photo for loc in services.db.catalog().locations(shoot.id)}

        r = client.get(f"/api/v1/shoots/{shoot.id}/photos/{pid}/trace")
        assert r.status_code == 200, r.text
        t = r.json()
        assert t["photo"] == pid and t["name"] == "1.jpg" and t["jobs"] == []
        stages = [s["stage"] for s in t["steps"]]
        assert stages[0] == "perception" and stages[-1] == "human" and t["final"] is None
        seen = [s for s in t["steps"] if s["stage"] == "perception"]
        assert seen and all(s["status"] == "pending" for s in seen)
        assert {s["kind"] for s in seen} <= {"model", "measure", "rule"}
        assert all(s["actor"] and s["what"] for s in t["steps"])

        r = client.get(f"/api/v1/shoots/{shoot.id}/journal", params={"limit": 50})
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["summary"]["photos"] == 1 and j["summary"]["perceived"] == 0
        assert j["revision"] == t["revision"]

        assert client.get(f"/api/v1/shoots/{shoot.id}/photos/{'0' * 32}/trace").status_code == 404
        assert client.get(f"/api/v1/shoots/{'0' * 32}/journal").status_code == 404
        assert client.get(f"/api/v1/shoots/{shoot.id}/journal?limit=0").status_code == 422
