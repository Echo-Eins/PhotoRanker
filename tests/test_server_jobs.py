"""Задания сервера в каталоге: очередь, отмена, падение, остановка и продолжение после
перезапуска (docs/SERVER.md, раздел 5)."""

import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from photoranker.server import jobs
from photoranker.server.db import Database
from photoranker.server.jobs import JobContext, JobKind, JobRunner, JobState


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Database]:
    database = Database(tmp_path / "catalog.db").open()
    yield database
    database.close()


def wait_for(predicate: Any, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("не дождались")
        time.sleep(0.02)


def state(db: Database, job_id: int) -> JobState:
    job = jobs.get(db.catalog(), job_id)
    assert job is not None
    return job.state


def test_submit_reuses_an_active_job(db: Database) -> None:
    c = db.catalog()
    a = jobs.submit(c, JobKind.GC, None)
    assert jobs.submit(c, JobKind.GC, None).id == a.id  # тот же вид, та же съёмка — то же задание
    e1 = jobs.submit(c, JobKind.EXPORT, None, {"dest": "/a"})
    e2 = jobs.submit(c, JobKind.EXPORT, None, {"dest": "/b"})
    assert e1.id != e2.id  # экспорты разные по смыслу — не склеиваются
    assert [j.id for j in jobs.recent(c)] == [e2.id, e1.id, a.id]


def test_job_deduplication_keeps_different_sources_and_parameters(db: Database) -> None:
    c = db.catalog()
    a = jobs.submit(c, JobKind.INGEST, None, {"path": "/photos/a"})
    b = jobs.submit(c, JobKind.INGEST, None, {"path": "/photos/b"})
    same = jobs.submit(c, JobKind.INGEST, None, {"path": "/photos/a/../a"})
    assert a.id != b.id and same.id == a.id
    first = jobs.submit(c, JobKind.ANALYZE, None, {"force": False})
    forced = jobs.submit(c, JobKind.ANALYZE, None, {"force": True})
    assert first.id != forced.id


def test_runner_runs_reports_and_finishes(db: Database) -> None:
    seen: list[tuple[JobState, int]] = []

    def work(ctx: JobContext) -> dict[str, Any]:
        for i in range(3):
            ctx.progress(i + 1, 3)
        ctx.say("готово")
        return {"n": 3}

    runner = JobRunner(db, {JobKind.GC: work}, notify=lambda j: seen.append((j.state, j.done)))
    job = jobs.submit(db.catalog(), JobKind.GC, None)
    runner.start()
    wait_for(lambda: state(db, job.id) is JobState.DONE)
    runner.stop()
    final = jobs.get(db.catalog(), job.id)
    assert final is not None and final.result == {"n": 3} and final.message == "готово"
    assert final.done == 3 and seen[0][0] is JobState.RUNNING and seen[-1][0] is JobState.DONE


def test_cancel_queued_and_running(db: Database) -> None:
    started = threading.Event()

    def slow(ctx: JobContext) -> dict[str, Any]:
        started.set()
        while True:
            ctx.check()
            time.sleep(0.01)

    c = db.catalog()
    running = jobs.submit(c, JobKind.ANALYZE, None)
    queued = jobs.submit(c, JobKind.GC, None)
    assert jobs.request_cancel(c, queued.id).state is JobState.CANCELLED  # в очереди — сразу
    runner = JobRunner(db, {JobKind.ANALYZE: slow, JobKind.GC: slow})
    runner.start()
    assert started.wait(5)
    assert jobs.request_cancel(c, running.id).cancel_requested
    wait_for(lambda: state(db, running.id) is JobState.CANCELLED)
    runner.stop()
    ingest = jobs.submit(c, JobKind.INGEST, None, {"path": "/x"})
    with pytest.raises(ValueError, match="импорт"):
        jobs.request_cancel(c, ingest.id)


def test_failure_is_recorded(db: Database) -> None:
    def boom(ctx: JobContext) -> dict[str, Any]:
        raise RuntimeError("модели не загрузились")

    job = jobs.submit(db.catalog(), JobKind.ANALYZE, None)
    runner = JobRunner(db, {JobKind.ANALYZE: boom}).start()
    wait_for(lambda: state(db, job.id) is JobState.FAILED)
    runner.stop()
    final = jobs.get(db.catalog(), job.id)
    assert final is not None and final.error == "модели не загрузились"


def test_stopped_server_resumes_the_job(db: Database) -> None:
    """Остановка сервера посреди задания — не отмена: при следующем запуске задание снова в
    очереди и доделывается. Обработанное в первом запуске второй раз не делается."""
    done: list[int] = []
    started = threading.Event()

    def resumable(ctx: JobContext) -> dict[str, Any]:
        for i in range(100):
            if i in done:
                continue  # как анализ: посчитанное лежит в каталоге
            ctx.check()
            done.append(i)
            if i == 10:
                started.set()
            time.sleep(0.005)
        return {"done": len(done)}

    job = jobs.submit(db.catalog(), JobKind.ANALYZE, None)
    first = JobRunner(db, {JobKind.ANALYZE: resumable}).start()
    assert started.wait(5)
    first.stop()
    assert state(db, job.id) is JobState.RUNNING  # как после падения посреди работы
    second = JobRunner(db, {JobKind.ANALYZE: resumable}).start()
    wait_for(lambda: state(db, job.id) is JobState.DONE)
    second.stop()
    assert sorted(done) == list(range(100)) and len(done) == 100


def test_export_resumes_original_plan_after_shutdown(
    db: Database, tmp_path: Path, photo_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from photoranker.domain.decisions import Choice, Decision
    from photoranker.ingest import ingest_directory
    from photoranker.pipeline.defaults import default_pipeline
    from photoranker.server.tasks import export
    from photoranker.web import library as lib

    for name in ("coffee", "astronaut"):
        photo_factory(name + ".jpg", name)
    catalog = db.catalog()
    shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
    ids = [loc.photo for loc in catalog.locations(shoot.id)]
    catalog.set_decisions(shoot.id, [(pid, Decision(Choice.KEEP)) for pid in ids])
    library = lib.Library(db.path, default_pipeline())
    job = jobs.submit(catalog, JobKind.EXPORT, shoot.id, {"dest": str(tmp_path / "out")})
    copied = threading.Event()
    release = threading.Event()
    original = lib.copy_verified

    def gated(*args: Any) -> Any:
        result = original(*args)
        copied.set()
        assert release.wait(10)
        return result

    runner = JobRunner(db, {JobKind.EXPORT: export(library)})
    try:
        with monkeypatch.context() as patch:
            patch.setattr(lib, "copy_verified", gated)
            runner.start()
            assert copied.wait(10)
            stop = threading.Thread(target=runner.stop)
            stop.start()
            wait_for(lambda: runner._current is not None and runner._current.cancel_event.is_set())
            release.set()
            stop.join(10)
        assert state(db, job.id) is JobState.RUNNING
        catalog.set_decisions(shoot.id, [(pid, Decision()) for pid in ids])
        runner = JobRunner(db, {JobKind.EXPORT: export(library)}).start()
        wait_for(lambda: state(db, job.id) is JobState.DONE)
        result = jobs.get(catalog, job.id)
        assert result and result.result and result.result["copied"] == 2
        assert len(list((tmp_path / "out").glob("*.jpg"))) == 2
    finally:
        release.set()
        runner.stop()
        library.close()


def test_cancel_requested_before_a_crash_stays_cancelled(db: Database) -> None:
    c = db.catalog()
    job = jobs.submit(c, JobKind.ANALYZE, None)
    with c.transaction() as conn:
        conn.execute(
            "UPDATE jobs SET state = 'running', cancel_requested = 1 WHERE id = ?", (job.id,)
        )
    assert jobs.recover(c) == [] and state(db, job.id) is JobState.CANCELLED


def test_unknown_kind_fails_cleanly(db: Database) -> None:
    job = jobs.submit(db.catalog(), JobKind.EXPORT, None)
    runner = JobRunner(db, {}).start()
    wait_for(lambda: state(db, job.id) is JobState.FAILED)
    runner.stop()


@pytest.mark.slow
def test_server_killed_mid_analysis_resumes_without_recomputing(tmp_path: Path) -> None:
    """Приёмка Ф1: процесс сервера убит SIGKILL посреди анализа (с рабочими процессами) →
    новый запуск → задание доделано, а сохранённое до убийства не пересчитано."""
    import os
    import signal
    import socket
    import subprocess
    import sys

    import cv2
    import httpx
    import numpy as np

    from photoranker.ingest import ingest_directory
    from photoranker.storage.catalog import Catalog
    from tests.conftest import real_rgb, write_jpeg

    rng = np.random.default_rng(7)
    base = cv2.resize(real_rgb("astronaut"), (3000, 2000), interpolation=cv2.INTER_CUBIC)
    for i in range(24):  # 6 Мп: карта резкости — доли секунды на кадр
        noise = rng.integers(0, 6, base.shape, dtype=np.uint8)
        write_jpeg(tmp_path / "shoot" / f"{i:02}.jpg", cv2.add(base, noise))
    library = tmp_path / "data" / "library.db"
    library.parent.mkdir()
    with Catalog(library) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        sys.executable, "-m", "photoranker.cli", "--library", str(library), "serve",
        "--port", str(port), "--no-browser", "--no-models", "--workers", "1",
    ]  # fmt: skip

    def launch() -> subprocess.Popen[bytes]:
        proc = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,  # своя группа: убить вместе с рабочими процессами
        )
        deadline = time.monotonic() + 30
        while True:
            try:
                if httpx.get(f"{url}/api/v1/health", timeout=1).status_code == 200:
                    return proc
            except httpx.TransportError:
                pass
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.1)

    def job_state(job_id: int) -> dict[str, Any]:
        r = httpx.get(f"{url}/api/v1/jobs/{job_id}", timeout=5)
        return dict(r.json()["job"])

    def kill_tree(proc: subprocess.Popen[bytes]) -> None:
        """Как обесточили: ни одного обработчика — сервер вместе с рабочими процессами."""
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGKILL)

    proc = launch()
    try:
        r = httpx.post(
            f"{url}/api/v1/shoots/{shoot.id}/analyze",
            json={},
            headers={"X-PhotoRanker": "1"},
            timeout=5,
        )
        job_id = r.json()["job"]["id"]
        deadline = time.monotonic() + 120
        while job_state(job_id)["done"] < 8:
            assert time.monotonic() < deadline
            time.sleep(0.1)
        kill_tree(proc)
        proc.wait(10)
    finally:
        if proc.poll() is None:
            kill_tree(proc)
    with Catalog(library) as catalog:
        before = {
            (r["scope"], r["role"]): r["created_at"]
            for r in catalog.fetch("SELECT scope, role, created_at FROM artifacts")
        }
        killed = catalog.fetch_one("SELECT state FROM jobs WHERE id = ?", (job_id,))
    assert killed is not None and killed["state"] == "running"  # остался «идущим»
    assert len(before) >= 8  # сохранено не реже раза в секунду

    proc = launch()  # при старте «идущее» возвращается в очередь и доделывается
    try:
        deadline = time.monotonic() + 300
        while (state := job_state(job_id))["state"] in ("queued", "running"):
            assert time.monotonic() < deadline
            time.sleep(0.2)
        assert state["state"] == "done", state
        result = state["result"]
    finally:
        if os.name == "nt":
            kill_tree(proc)  # SIGTERM в Windows нет, а проверка уже прошла
        else:
            proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            kill_tree(proc)
    with Catalog(library) as catalog:
        after = {
            (r["scope"], r["role"]): r["created_at"]
            for r in catalog.fetch("SELECT scope, role, created_at FROM artifacts")
        }
        sharpness = catalog.fetch(
            "SELECT count(*) FROM artifacts WHERE role = 'sharpness_map' AND status = 'ok'"
        )[0][0]
    assert sharpness == 24  # все кадры посчитаны
    assert {k: after[k] for k in before} == before  # сохранённое до убийства не тронуто
    assert result["cached"] == len(before) and result["failed"] == 0


def test_server_stops_when_its_stdin_closes(tmp_path: Path) -> None:
    """Приложение на ПК останавливает свой сервер, закрывая ему stdin (в Windows нет SIGTERM;
    упавшее приложение закрывает трубу само): сервер останавливается плавно и сам."""
    import socket
    import subprocess
    import sys

    import httpx

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    data = tmp_path / "data"
    command = [
        sys.executable, "-m", "photoranker.cli", "--library", str(tmp_path / "library.db"),
        "serve", "--data", str(data), "--port", str(port), "--no-browser", "--no-models",
        "--workers", "0", "--stop-on-stdin-eof",
    ]  # fmt: skip
    proc = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                if httpx.get(f"{url}/api/v1/health", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.1)
        time.sleep(0.5)
        assert proc.poll() is None  # пока труба открыта — работает
        assert proc.stdin is not None
        proc.stdin.close()
        assert proc.wait(timeout=20) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    log = (data / "logs" / "server.log").read_text(encoding="utf-8")
    assert "stdin закрыт" in log and "сервер остановлен" in log, log[-500:]


def test_models_python_from_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Процесс моделей — интерпретатор из $PHOTORANKER_MODELS_PYTHON (компонент CUDA
    приложения на ПК), иначе этот же."""
    import sys

    from photoranker.pipeline.models import ModelRuntime

    monkeypatch.delenv("PHOTORANKER_MODELS_PYTHON", raising=False)
    assert ModelRuntime().python == Path(sys.executable)
    monkeypatch.setenv("PHOTORANKER_MODELS_PYTHON", str(tmp_path / "cuda" / "python.exe"))
    assert ModelRuntime().python == tmp_path / "cuda" / "python.exe"


@pytest.mark.skipif(not Path("/proc/self/fd/0").exists(), reason="нужен /proc (Linux)")
def test_children_do_not_inherit_the_app_pipe(tmp_path: Path) -> None:
    """Сервер забирает трубу stdin приложения себе: дочерние процессы (git, процесс моделей)
    получают пустой ввод — в Windows наследование трубы, из которой читает поток, вешало бы
    каждый их запуск. Своя копия по-прежнему видит данные и закрытие трубы."""
    import subprocess
    import sys

    code = (
        "import subprocess\n"
        "from photoranker.server.main import private_stdin\n"
        "pipe = private_stdin()\n"
        "child = subprocess.run(['readlink', '/proc/self/fd/0'], capture_output=True, text=True)\n"
        "print('child', child.stdout.strip())\n"
        "print('read', pipe.read().decode())\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], input=b"hello", capture_output=True, timeout=30, check=True
    ).stdout.decode()
    assert "child /dev/null" in out and "read hello" in out, out
