"""Область Атласа (docs/ATLAS.md, раздел 2): вся библиотека, одна или несколько съёмок,
альбомы и коллекции — строкой через запятую; одна область — одна строка; у части библиотеки
раскладка «Сходства» окончательная (отпечаток сверяется с библиотечным); связи групп — в
самом снимке; список для выбора — /atlas/scopes."""

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from photoranker.atlas import data as D


def test_scope_parsing() -> None:
    assert D.parse_scope("library") is None and D.parse_scope("") is None
    assert D.parse_scope("shoot:b,group:g,shoot:a,shoot:b") == (["a", "b"], ["g"])
    # одна область — одна строка: порядок и повторы не важны
    assert D.normalize_scope("group:g,shoot:b,shoot:a") == "shoot:a,shoot:b,group:g"
    assert D.normalize_scope("shoot:a,shoot:a") == "shoot:a"
    assert D.normalize_scope("library") == "library"
    for bad in ("shoot:", "foo:1", "shoot", "shoot:a,,shoot:b"):
        with pytest.raises(ValueError):
            D.parse_scope(bad)
    with pytest.raises(ValueError):
        D.parse_scope(",".join(f"shoot:{i}" for i in range(501)))


def test_column_cache_survives_concurrent_writers(tmp_path: Path) -> None:
    """Столбцы одной съёмки собирают разом запрос Атласа и его фоновая служба. Запись кэша
    на диске не роняет ни одну из них (общее временное имя давало FileNotFoundError в Linux
    и PermissionError в Windows — ответ 500 на /api/v1/atlas), кэш читается целым, временных
    файлов не остаётся."""
    import threading

    c = D.Columns(ids=[f"p{i}" for i in range(2000)], rating=[3] * 2000)
    path = tmp_path / "shoot-9-abc.json"
    errors: list[BaseException] = []

    def write() -> None:
        try:
            for _ in range(200):
                D._save_disk(path, c)
        except Exception as e:
            errors.append(e)

    writers = [threading.Thread(target=write) for _ in range(2)]
    for w in writers:
        w.start()
    for w in writers:
        w.join()
    assert errors == []
    loaded = D._load_disk(path)
    assert loaded is not None and loaded.ids == c.ids and loaded.rating == c.rating
    assert list(tmp_path.glob(".*.tmp")) == []


def test_atlas_scopes_end_to_end(tmp_path: Path, photo_factory: Any) -> None:
    from photoranker.ingest import ingest_directory
    from photoranker.pipeline.models import ModelRuntime
    from photoranker.pipeline.setup import AnalysisSetup
    from photoranker.server import jobs
    from photoranker.storage.catalog import Catalog
    from tests.server_env import H, server
    from tests.test_server_manifest import stages

    for i, name in enumerate(["astronaut", "coffee", "chelsea", "rocket"]):
        photo_factory(f"a/{i}.jpg", name, taken=datetime(2026, 10, 7, 12, i * 10, 0))
    for i, name in enumerate(["camera", "astronaut", "coffee"]):
        photo_factory(f"b/{i}.jpg", name, taken=datetime(2026, 10, 9, 18, i * 10, 0))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        a, _ = ingest_directory(catalog, tmp_path / "shoot" / "a", "Утро")
        b, _ = ingest_directory(catalog, tmp_path / "shoot" / "b", "Вечер")
    analysis, display = stages()
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    with server(
        tmp_path, lambda: AnalysisSetup(analysis, runtime, ()), catalog=path, display=display
    ) as (s, client):
        for shoot in (a, b):
            client.post(f"/api/v1/shoots/{shoot.id}/analyze", json={}, headers=H)

        def idle() -> None:
            deadline = time.monotonic() + 120
            while any(j.state.value in ("queued", "running") for j in jobs.recent(s.db.catalog())):
                assert time.monotonic() < deadline
                time.sleep(0.1)

        def settled(scope: str) -> dict[str, Any]:
            """Снимок области после заданий и фона: раскладка окончательная, клетки есть."""
            deadline = time.monotonic() + 60
            while True:
                idle()
                body: dict[str, Any] = client.get("/api/v1/atlas", params={"scope": scope}).json()
                if body["exact"] and min(body["photos"]["cell"]) >= 0:
                    return body
                assert time.monotonic() < deadline, (scope, body["exact"])
                time.sleep(0.3)

        idle()
        lib = settled("library")
        ids = lib["photos"]["id"]
        assert len(ids) == 7
        assert isinstance(lib["hub_edges"], list)
        for x, y, w, kind in lib["hub_edges"]:  # номера групп снимка
            assert 0 <= x < len(lib["groups"]) and 0 <= y < len(lib["groups"]) and x != y
            assert kind in ("group_similar", "cooccur") and w >= 0

        # одна съёмка — часть библиотеки: раскладка окончательная (отпечаток — библиотечный)
        only_a = settled(f"shoot:{a.id}")
        assert len(only_a["photos"]["id"]) == 4 and [x["id"] for x in only_a["shoots"]] == [a.id]
        # обе съёмки в любом порядке — одна область (один снимок) и те же кадры, что у библиотеки
        ab = client.get("/api/v1/atlas", params={"scope": f"shoot:{b.id},shoot:{a.id}"})
        ba = client.get(
            "/api/v1/atlas", params={"scope": f"shoot:{a.id},shoot:{b.id},shoot:{a.id}"}
        )
        assert ab.headers["etag"] == ba.headers["etag"]
        assert sorted(ab.json()["photos"]["id"]) == sorted(ids)

        # коллекция из кадров обеих съёмок; область — только она; съёмки — где её кадры
        a_ids = only_a["photos"]["id"]
        b_ids = [p for p in ids if p not in a_ids]
        r = client.post(
            "/api/v1/groups",
            json={"kind": "manual", "name": "Отбор", "photos": [a_ids[0], b_ids[0]]},
            headers=H,
        )
        assert r.status_code == 200, r.text
        coll = r.json()["group"]["id"]
        only_b_pick = client.post(
            "/api/v1/groups",
            json={"kind": "manual", "name": "Вечер-1", "photos": [b_ids[1]]},
            headers=H,
        ).json()["group"]["id"]
        idle()
        body = settled(f"group:{coll}")
        assert sorted(body["photos"]["id"]) == sorted([a_ids[0], b_ids[0]])
        assert {x["id"] for x in body["shoots"]} == {a.id, b.id}
        body = settled(f"group:{only_b_pick}")
        assert body["photos"]["id"] == [b_ids[1]]
        assert [x["id"] for x in body["shoots"]] == [b.id]  # не все съёмки библиотеки
        # съёмка и коллекция вместе — объединение
        body = settled(f"shoot:{a.id},group:{only_b_pick}")
        assert sorted(body["photos"]["id"]) == sorted([*a_ids, b_ids[1]])

        # список для выбора: съёмки с числом кадров и временем, коллекции и альбомы
        r = client.post(
            "/api/v1/groups",
            json={"kind": "album", "name": "Утренние", "rule": "съёмка:Утро"},
            headers=H,
        )
        assert r.status_code == 200, r.text
        album = r.json()["group"]["id"]
        scopes = client.get("/api/v1/atlas/scopes").json()
        shoots = {x["id"]: x for x in scopes["shoots"]}
        assert shoots[a.id]["photos"] == 4 and shoots[b.id]["photos"] == 3
        assert shoots[a.id]["first"] < shoots[a.id]["last"] < shoots[b.id]["first"]
        assert shoots[a.id]["cover"] in a_ids
        coll_row = {x["id"]: x for x in scopes["collections"]}
        assert coll_row[coll] == {"id": coll, "kind": "manual", "name": "Отбор", "photos": 2}
        assert coll_row[album]["kind"] == "album" and coll_row[album]["photos"] is None
        # умный альбом — состав по запросу (в манифестах), область — его кадры
        idle()
        body = settled(f"group:{album}")
        assert sorted(body["photos"]["id"]) == sorted(a_ids)

        # ошибки области
        assert client.get("/api/v1/atlas", params={"scope": "shoot:нет"}).status_code == 404
        assert client.get("/api/v1/atlas", params={"scope": "group:нет"}).status_code == 404
        assert client.get("/api/v1/atlas", params={"scope": "foo:1"}).status_code == 400
        assert (
            client.get(
                "/api/v1/atlas/layout/similarity", params={"scope": f"group:{coll}"}
            ).status_code
            == 200
        )
