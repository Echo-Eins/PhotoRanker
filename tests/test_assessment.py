"""Оценка, устаревшая после обновления: сервер пересчитывает серии и оценку сам, без моделей
и анализа кадров, — при открытии съёмки и при запуске; страница и библиотека знают, в каком
она состоянии (docs/SERVER.md, раздел 5)."""

import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from photoranker.domain.photo import ShootId
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime
from photoranker.pipeline.runner import Runner
from photoranker.server import jobs
from photoranker.server.jobs import JobKind
from photoranker.server.services import Services
from photoranker.storage.catalog import Catalog
from tests.server_env import server
from tests.test_server_manifest import Env, stages
from tests.test_server_manifest import env as env  # фикстура: съёмка на сервере


def wait_jobs(services: Services) -> list[jobs.Job]:
    deadline = time.monotonic() + 60
    while True:
        recent = jobs.recent(services.db.catalog())
        if not any(j.state.value in ("queued", "running") for j in recent):
            return recent
        assert time.monotonic() < deadline
        time.sleep(0.05)


def drop(catalog: Catalog, role: str, *, one: bool = False) -> None:
    """Результат роли «посчитан прежней версией»: под нынешним отпечатком его нет."""
    with catalog.transaction() as conn:
        if one:
            conn.execute(
                "DELETE FROM artifacts WHERE rowid = (SELECT min(rowid) FROM artifacts"
                " WHERE role = ?)",
                (role,),
            )
        else:
            conn.execute("DELETE FROM artifacts WHERE role = ?", (role,))


def test_stale_assessment_is_recomputed_when_the_shoot_is_opened(env: Env) -> None:
    library, shoot = env.services.library, ShootId(env.shoot)
    assert library.assessment(shoot) == "ok"
    drop(env.services.db.catalog(), "ranking")
    assert library.assessment(shoot) == "stale"
    card = next(s for s in env.client.get("/api/v1/shoots").json()["shoots"] if s["id"] == shoot)
    assert card["assessment"] == "stale"
    # страница открыла съёмку: оценки нет, задание поставлено — пересчёт без моделей
    data = env.client.get(f"/api/v1/shoots/{shoot}/photos").json()
    assert data["assessment"] == "stale" and data["ranking"] is None
    done = [j for j in wait_jobs(env.services) if j.kind is JobKind.ASSESS]
    assert len(done) == 1 and done[0].state.value == "done", done
    assert done[0].result is not None and done[0].result["computed"] >= 1
    data = env.client.get(f"/api/v1/shoots/{shoot}/photos").json()
    assert data["assessment"] == "ok" and data["ranking"] is not None
    assert all(p["verdict"] is not None for p in data["photos"])
    # видна ли мягкость на экране (focus.visible) — по ней точка резкости в сетке
    assert all(p["verdict"]["visible"] >= 0 for p in data["photos"])
    # кадру снова нужен анализ: без него оценку не пересчитать — задание не ставится
    drop(env.services.db.catalog(), "ranking")
    drop(env.services.db.catalog(), "focus", one=True)
    data = env.client.get(f"/api/v1/shoots/{shoot}/photos").json()
    assert data["assessment"] == "analysis"
    assert [j for j in wait_jobs(env.services) if j.kind is JobKind.ASSESS] == done


def test_server_start_recomputes_stale_assessments(
    tmp_path: Path, photo_factory: Callable[..., Path]
) -> None:
    for i in range(3):
        photo_factory(f"{i}.jpg", "astronaut", taken=datetime(2026, 10, 7, 12, 0, i))
    path = tmp_path / "lib.db"
    analysis, display = stages()
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        Runner(catalog, analysis, workers=0, models=runtime).run(shoot)
        drop(catalog, "ranking")
        drop(catalog, "series")
    with server(tmp_path, catalog=path, display=display) as (services, _):
        deadline = time.monotonic() + 30
        while not jobs.recent(services.db.catalog()):  # проверка при запуске идёт потоком
            assert time.monotonic() < deadline
            time.sleep(0.05)
        (job,) = [j for j in wait_jobs(services) if j.kind is JobKind.ASSESS]  # и группы
        assert (job.state.value, job.shoot_id) == ("done", shoot.id)
        assert services.library.assessment(shoot.id) == "ok"


def test_runner_needs_no_models_when_model_results_are_cached(
    tmp_path: Path, photo_factory: Callable[..., Path]
) -> None:
    photo_factory("1.jpg", "astronaut", taken=datetime(2026, 10, 7, 12, 0, 0))
    analysis, _ = stages()
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        Runner(catalog, analysis, workers=0, models=runtime).run(shoot)
        drop(catalog, "ranking")
        report = Runner(catalog, analysis, workers=0).run(shoot, ["ranking"])
        assert report.computed == 1 and report.failed == 0
