"""Ключевые слова кадра по API (для телефона: docs/ANDROID.md, раздел 5): запись целиком,
чистка пустых и повторов, ревизия растёт, манифест отдаёт слова, чужой кадр — 404."""

from pathlib import Path
from typing import Any

from photoranker.ingest import ingest_directory
from tests.server_env import H, server


def test_keywords_roundtrip(tmp_path: Path, photo_factory: Any) -> None:
    photo_factory("1.jpg", "coffee")
    with server(tmp_path) as (services, client):
        shoot, _ = ingest_directory(services.db.catalog(), tmp_path / "shoot", "Съёмка")
        (pid,) = {loc.photo for loc in services.db.catalog().locations(shoot.id)}
        before = client.get(f"/api/v1/shoots/{shoot.id}/manifest").json()["revision"]

        r = client.put(
            f"/api/v1/shoots/{shoot.id}/photos/{pid}/keywords",
            json={"keywords": ["кофе", " утро ", "", "кофе"]},
            headers=H,
        )
        assert r.status_code == 200, r.text
        assert r.json()["keywords"] == ["кофе", "утро"]
        assert r.json()["revision"] > before

        m = client.get(f"/api/v1/shoots/{shoot.id}/manifest").json()
        assert m["photos"][0]["keywords"] == ["кофе", "утро"]
        assert m["revision"] == r.json()["revision"]

        r = client.put(
            f"/api/v1/shoots/{shoot.id}/photos/{pid}/keywords", json={"keywords": []}, headers=H
        )
        assert r.status_code == 200 and r.json()["keywords"] == []

        r = client.put(
            f"/api/v1/shoots/{shoot.id}/photos/{'0' * 32}/keywords",
            json={"keywords": ["x"]},
            headers=H,
        )
        assert r.status_code == 404
