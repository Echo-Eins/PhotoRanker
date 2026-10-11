"""Поиск по библиотеке языком альбомов (docs/ATLAS.md, раздел 7): факты кадров — из кэша по
ревизии съёмки (при той же ревизии группы не проверяются заново), на диске между запусками,
прогреваются сборкой Атласа (тот же манифест); изменение съёмки — пересборка; подсветке
Атласа — все совпадения."""

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from photoranker.server import albums
from photoranker.server import manifest as mf


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Сколько раз проверялись группы съёмки и собирался манифест."""
    calls = {"refresh": 0, "build": 0}
    refresh, build = mf.refresh, mf.build

    def spy_refresh(*a: Any, **k: Any) -> Any:
        calls["refresh"] += 1
        return refresh(*a, **k)

    def spy_build(*a: Any, **k: Any) -> Any:
        calls["build"] += 1
        return build(*a, **k)

    monkeypatch.setattr(mf, "refresh", spy_refresh)
    monkeypatch.setattr(mf, "build", spy_build)
    return calls


def test_query_facts_cached_by_revision_and_on_disk(
    tmp_path: Path, photo_factory: Any, counted: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    from photoranker.ingest import ingest_directory
    from photoranker.pipeline.models import ModelRuntime
    from photoranker.pipeline.setup import AnalysisSetup
    from photoranker.server import jobs
    from photoranker.storage.catalog import Catalog
    from tests.server_env import H, server
    from tests.test_server_manifest import stages

    for i, name in enumerate(["astronaut", "coffee", "chelsea", "rocket"]):
        photo_factory(f"s/{i}.jpg", name, taken=datetime(2026, 10, 7, 12, i * 10, 0))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Съёмка")
    analysis, display = stages()
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    with server(
        tmp_path, lambda: AnalysisSetup(analysis, runtime, ()), catalog=path, display=display
    ) as (s, client):
        client.post(f"/api/v1/shoots/{shoot.id}/analyze", json={}, headers=H)
        deadline = time.monotonic() + 120
        while any(j.state.value in ("queued", "running") for j in jobs.recent(s.db.catalog())):
            assert time.monotonic() < deadline
            time.sleep(0.1)
        catalog = s.db.catalog()
        ids = sorted(str(loc.photo) for loc in catalog.locations(shoot.id))

        def query(q: str, **params: Any) -> dict[str, Any]:
            r = client.get("/api/v1/query", params={"q": q, **params})
            assert r.status_code == 200, r.text
            out: dict[str, Any] = r.json()
            return out

        assert sorted(query("рейтинг>=0", limit=0)["photos"]) == ids
        assert (
            query("рейтинг>=0", limit=2)["count"] == 4
            and len(query("рейтинг>=0", limit=2)["photos"]) == 2
        )
        # набор запроса — ни проверки групп, ни сборки: ревизия съёмки та же
        counted.update(refresh=0, build=0)
        for q in ("решение:брак", "рейтинг>=1", "решение:лучший или решение:оставить"):
            assert query(q)["ok"]
        assert counted == {"refresh": 0, "build": 0}, counted
        # факты — на диске: после «перезапуска» (память пуста) — с диска, без сборки
        files = list((s.config.data.atlas / "facts").glob(f"{shoot.id}-*.json"))
        assert len(files) == 1, files
        monkeypatch.setattr(albums, "_facts", albums._FactsCache(512))
        assert sorted(query("рейтинг>=0", limit=0)["photos"]) == ids
        assert counted == {"refresh": 0, "build": 0}, counted
        # изменение съёмки (решение) — новая ревизия: собирается заново и находит новое
        pid = ids[0]
        r = client.put(
            f"/api/v1/shoots/{shoot.id}/decisions",
            json={"items": [{"photo_id": pid, "choice": "reject"}]},
            headers=H,
        )
        assert r.status_code == 200, r.text
        assert pid in query("решение:брак", limit=0)["photos"]
        assert counted["build"] == 1, counted
        # прежняя ревизия на диске не копится
        assert len(list((s.config.data.atlas / "facts").glob(f"{shoot.id}-*.json"))) == 1


def test_atlas_build_warms_query_facts(
    tmp_path: Path, photo_factory: Any, counted: dict[str, int]
) -> None:
    """Сборка столбцов Атласа отдаёт факты того же манифеста — запросу своя сборка не нужна."""
    from photoranker.atlas import data as D
    from photoranker.ingest import ingest_directory
    from photoranker.storage.catalog import Catalog
    from tests.test_server_manifest import stages

    for i, name in enumerate(["astronaut", "coffee"]):
        photo_factory(f"s/{i}.jpg", name, taken=datetime(2026, 10, 7, 12, i, 0))
    _, display = stages()
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Съёмка")
        D.shoot_columns(catalog, catalog.shoot_by_id(shoot.id), display)
        assert counted["build"] == 1
        found = albums.evaluate(catalog, display, "рейтинг>=0")
        assert len(found) == 2 and counted["build"] == 1, counted
