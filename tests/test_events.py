"""События съёмки (docs/GROUPS.md, раздел 5): границы по паузам и смене места, имена,
серии внутри событий, правки пользователя."""

import os
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from photoranker.ingest import ingest_directory
from photoranker.server import groups as G
from photoranker.server import jobs
from photoranker.server.groups import GroupKind
from photoranker.server.regroup import event_name, part_of_day, refresh_shoot, split_events
from photoranker.storage.catalog import Catalog
from tests.server_env import H, server
from tests.test_gps import with_gps
from tests.test_server_manifest import check, stages


def test_split_by_pause_and_place() -> None:
    h = 3600.0
    # съёмка каждые 30 с; пауза 2 ч — граница (порог max(90 мин, 20 × 30 с))
    frames = [(f"a{i}", 10 * h + 30 * i, None) for i in range(10)]
    frames += [(f"b{i}", 13 * h + 30 * i, None) for i in range(5)]
    assert [len(e) for e in split_events(frames)] == [10, 5]
    # пауза 80 мин — не граница; та же пауза при смене места на 5 км — граница
    near = [("x", 0.0, (55.79, 49.12)), ("y", 80 * 60.0, (55.79, 49.12))]
    far = [("x", 0.0, (55.79, 49.12)), ("y", 80 * 60.0, (55.83, 49.12))]
    assert len(split_events(near)) == 1 and len(split_events(far)) == 2
    # смена места без паузы (снимали с машины) — не граница
    moving = [("x", 0.0, (55.79, 49.12)), ("y", 60.0, (55.83, 49.12))]
    assert len(split_events(moving)) == 1
    # редкая съёмка: медиана паузы 10 мин → порог 200 мин, пауза 2 ч — не граница
    sparse = [(f"s{i}", i * 600.0, None) for i in range(6)] + [("t", 5 * 600.0 + 2 * h, None)]
    assert len(split_events(sparse)) == 1
    # без времени — отдельно
    assert split_events([("a", 1.0, None), ("n", None, None)]) == [["a"], ["n"]]


def test_event_names() -> None:
    d = datetime(2026, 10, 7, 18, 30)
    assert event_name(d, d, "Казань") == "7 октября, вечер · Казань"
    assert event_name(d, datetime(2026, 10, 8, 1), None) == "7–8 октября"
    assert event_name(datetime(2026, 10, 31, 9), datetime(2026, 11, 1, 9), "Москва") == (
        "31 октября – 1 ноября · Москва"
    )
    assert event_name(None, None, "Казань") == "Без даты · Казань"
    assert [part_of_day(h) for h in (5, 11, 12, 16, 17, 22, 23, 4)] == [
        "утро", "утро", "день", "день", "вечер", "вечер", "ночь", "ночь",
    ]  # fmt: skip


def test_events_in_manifest_with_series_parents_and_edits(
    tmp_path: Path, photo_factory: Callable[..., Path]
) -> None:
    for i in range(3):
        photo_factory(f"m/{i}.jpg", "astronaut", taken=datetime(2026, 10, 7, 10, 0, i))
    for i in range(2):
        photo_factory(f"d/{i}.jpg", "coffee", taken=datetime(2026, 10, 7, 14, 0, i))
    # без времени в EXIF — время файла (вечер того же дня): своё событие по паузе
    g = with_gps(tmp_path / "shoot" / "g.jpg", 55.79, 49.12)
    evening = datetime(2026, 10, 7, 20, 0).timestamp()
    os.utime(g, (evening, evening))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        refresh_shoot(catalog, shoot.id, stages()[1])
        evts = sorted(
            (g.name, len(g.members)) for g in G.groups(catalog, shoot.id, GroupKind.EVENT)
        )
        assert evts == [("7 октября, вечер", 1), ("7 октября, день", 2), ("7 октября, утро", 3)]
        assert not refresh_shoot(catalog, shoot.id, stages()[1])  # то же — без изменений
    analysis, display = stages()
    import sys

    from photoranker.pipeline.models import ModelRuntime
    from photoranker.pipeline.setup import AnalysisSetup

    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    with server(
        tmp_path, lambda: AnalysisSetup(analysis, runtime, ()), catalog=path, display=display
    ) as (services, client):
        client.post(f"/api/v1/shoots/{shoot.id}/analyze", json={}, headers=H)

        def wait() -> None:
            deadline = time.monotonic() + 60
            while any(
                j.state.value in ("queued", "running") for j in jobs.recent(services.db.catalog())
            ):
                assert time.monotonic() < deadline
                time.sleep(0.05)

        wait()
        m = check(client.get(f"/api/v1/shoots/{shoot.id}/manifest").json())
        events = {g["id"]: g for g in m["groups"] if g["kind"] == "event"}
        series = [g for g in m["groups"] if g["kind"] == "series"]
        assert len(events) == 3 and all(g["parent"] in events for g in series)
        morning = next(g for g in events.values() if g["name"] == "7 октября, утро")
        assert morning["time"]["first"] == "2026-10-07T10:00:00"
        path_of = {p["photo_id"]: p["client"]["files"][0]["path"] for p in m["photos"]}
        day_frame = next(p for p, rel in path_of.items() if rel == "d/0.jpg")
        # правка: кадр дня — «это утро»
        r = client.post(
            f"/api/v1/groups/{morning['id']}/photos", json={"add": [day_frame]}, headers=H
        )
        assert r.status_code == 200
        wait()
        m = check(client.get(f"/api/v1/shoots/{shoot.id}/manifest").json())
        (morning,) = [g for g in m["groups"] if g["id"] == morning["id"]]
        assert morning["size"] == 4
        frame = next(p for p in m["photos"] if p["photo_id"] == day_frame)
        assert morning["id"] in frame["groups"]
