"""Загрузка по сети (docs/SERVER.md, раздел 6; приёмка Ф1): пакеты, куски с продолжением,
проверка типа и хэша, повторная загрузка без единого байта, обрыв посреди куска, кадры в
съёмке по мере загрузки, анализ потоком, очистка."""

import hashlib
import io
import os
import socket
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.sandbox import Sandbox, SandboxError
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.server import tasks
from photoranker.server.api import uploads as uploads_api
from photoranker.server.objects import Busy, Kind, sniff
from photoranker.server.services import Services
from photoranker.server.uploads import FileDecl, Role
from photoranker.stages.sharpness import SharpnessMapStage
from tests.conftest import real_rgb, write_jpeg
from tests.server_env import NETWORK_URL, H, live_server, server

SHARPNESS_ONLY = AnalysisSetup(Pipeline((SharpnessMapStage(),)), None, ())


def h(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def jpeg(tmp: Path, name: str, image: str = "astronaut", **kw: Any) -> bytes:
    return write_jpeg(tmp / "src" / name, real_rgb(image), **kw).read_bytes()


def file(path: str, data: bytes, role: str = "primary", **kw: Any) -> dict[str, Any]:
    return {"client_path": path, "size": len(data), "blake2b": h(data), "role": role, **kw}


def put(
    client: TestClient, data: bytes, start: int = 0, end: int | None = None, **kw: Any
) -> httpx.Response:
    end = len(data) - 1 if end is None else end
    return client.put(
        f"/api/v1/objects/{h(data)}",
        content=data[start : end + 1],
        headers={**H, "Content-Range": f"bytes {start}-{end}/{len(data)}", **kw},
    )


def span(start: int, data: bytes) -> str:
    return f"bytes {start}-{len(data) - 1}/{len(data)}"


def raw_put(oid: str, host: str, start: int, total: int) -> bytes:
    """Заголовки PUT куска от start до конца — для запросов через голый сокет."""
    return (
        f"PUT /api/v1/objects/{oid} HTTP/1.1\r\nHost: {host}\r\nX-PhotoRanker: 1\r\n"
        f"Content-Range: bytes {start}-{total - 1}/{total}\r\n"
        f"Content-Length: {total - start}\r\n\r\n"
    ).encode()


def declare(client: TestClient, files: list[dict[str, Any]], **shoot: str) -> dict[str, Any]:
    r = client.post("/api/v1/batches", json={"shoot": shoot, "files": files}, headers=H)
    assert r.status_code == 200, r.text
    return r.json()["batch"]


def wait_jobs(services: Services, timeout: float = 60) -> None:
    from photoranker.server import jobs

    deadline = time.monotonic() + timeout
    while any(j.state.value in ("queued", "running") for j in jobs.recent(services.db.catalog())):
        assert time.monotonic() < deadline
        time.sleep(0.05)


@pytest.fixture
def env(tmp_path: Path) -> Iterator[tuple[Services, TestClient]]:
    with server(tmp_path, lambda: SHARPNESS_ONLY) as pair:
        yield pair


def test_sniff_by_first_bytes() -> None:
    assert sniff(b"\xff\xd8\xff\xe1....") is Kind.JPEG
    assert sniff(b"\x89PNG\r\n\x1a\n....") is Kind.PNG
    assert sniff(b"\x00\x00\x00\x18ftypheic....") is Kind.HEIF
    assert sniff(b"\x00\x00\x00\x18ftypmif1....") is Kind.HEIF
    assert sniff(b"\x00\x00\x00\x18ftypcrx ....") is Kind.RAW_CR3
    assert sniff(b"\x00\x00\x00\x18ftypisom....") is None  # видео MP4 — не снимок
    assert sniff(b"FUJIFILMCCD-RAW 0201") is Kind.RAW_RAF
    assert sniff(b"IIRO\x08\x00\x00\x00") is Kind.RAW_ORF
    assert sniff(b"IIU\x00\x08\x00\x00\x00") is Kind.RAW_RW2
    assert sniff(b"II*\x00\x08\x00\x00\x00") is Kind.RAW_TIFF
    assert sniff(b"MM\x00*\x00\x00\x00\x08") is Kind.RAW_TIFF
    for other in (b"PK\x03\x04", b"<!doctype html>", b"%PDF-1.7", b"", b"\xff\xd8"):
        assert sniff(other) is None


def test_upload_flow_frames_appear_as_objects_arrive(
    env: tuple[Services, TestClient], tmp_path: Path
) -> None:
    services, client = env
    one = jpeg(tmp_path, "1.jpg", taken=datetime(2026, 10, 7, 12, 0, 0))
    two = jpeg(tmp_path, "2.jpg", "coffee")  # без времени в EXIF — время файла у клиента
    raw = b"II*\x00" + os.urandom(2000)  # RAW рядом с JPEG — не загружается
    files = [
        file("DCIM/100/IMG_1.JPG", one, mtime="2026-10-07T12:00:00+03:00"),
        file("DCIM/100/IMG_2.JPG", two, mtime="2026-10-07T12:05:00+03:00"),
        file("DCIM/100/IMG_2.CR2", raw, role="raw", photo=h(two)),
        file("Backup/IMG_1.JPG", one, role="copy"),
    ]
    batch = declare(client, files, name="Телефон")
    assert batch["state"] == "open" and batch["files"] == 4
    assert batch["objects"] == {
        h(one): {"state": "needed", "offset": 0, "size": len(one)},
        h(two): {"state": "needed", "offset": 0, "size": len(two)},
    }
    assert batch["bytes_needed"] == len(one) + len(two)
    # первый — двумя кусками; между ними HEAD говорит, откуда продолжать
    half = len(one) // 2
    first = put(client, one, 0, half - 1)
    assert first.status_code == 200 and first.json()["object"]["state"] == "partial"
    head = client.head(f"/api/v1/objects/{h(one)}")
    assert head.headers["Upload-Offset"] == str(half) and head.headers["Upload-State"] == "partial"
    assert put(client, one, half).json()["object"] == {
        "id": h(one),
        "state": "present",
        "offset": len(one),
        "size": len(one),
    }
    shoot_id = batch["shoot_id"]
    photos = client.get(f"/api/v1/shoots/{shoot_id}/photos", params={"warm": False}).json()
    assert [p["id"] for p in photos["photos"]] == [h(one)]  # кадр — сразу, до конца пакета
    assert put(client, two).json()["object"]["state"] == "present"
    done = client.post(f"/api/v1/batches/{batch['id']}/commit", headers=H)
    assert done.status_code == 200 and done.json()["batch"]["state"] == "committed"
    assert done.json()["batch"]["imported"] == 2 and done.json()["batch"]["failed"] == []
    wait_jobs(services)
    photos = client.get(f"/api/v1/shoots/{shoot_id}/photos", params={"warm": False}).json()
    by_id = {p["id"]: p for p in photos["photos"]}
    assert set(by_id) == {h(one), h(two)}
    (shoot,) = client.get("/api/v1/shoots").json()["shoots"]
    assert shoot["analyzed"]["sharpness_map"] == 2  # анализ шёл потоком и досчитал всё
    # кадр без времени в EXIF берёт время файла у клиента — с его поясом
    assert by_id[h(two)]["time"] == "2026-10-07T12:05:00+03:00"
    # на диске сервера — только объекты по хэшу; пути клиента — данные
    stored = services.objects.path(h(one))
    assert (
        stored.read_bytes() == one and stored.parent.parent.parent == services.objects.data.objects
    )
    rows = services.db.catalog().fetch(
        "SELECT client_path, role, photo_id FROM client_files WHERE shoot_id = ? ORDER BY 1",
        (shoot_id,),
    )
    assert [tuple(r) for r in rows] == [
        ("Backup/IMG_1.JPG", "copy", h(one)),
        ("DCIM/100/IMG_1.JPG", "primary", h(one)),
        ("DCIM/100/IMG_2.CR2", "raw", h(two)),
        ("DCIM/100/IMG_2.JPG", "primary", h(two)),
    ]
    # оригинал отдаётся по кадру
    original = client.get(f"/api/v1/photos/{h(one)}/original")
    assert original.status_code == 200 and original.content == one

    # та же карта ещё раз — ни байта: всё present, пакет закрывается сразу
    again = declare(client, files, id=shoot_id)
    assert again["bytes_needed"] == 0 and again["imported"] == 2
    assert {o["state"] for o in again["objects"].values()} == {"present"}
    assert client.post(f"/api/v1/batches/{again['id']}/commit", headers=H).status_code == 200


def test_refusals(env: tuple[Services, TestClient], tmp_path: Path) -> None:
    services, client = env
    one = jpeg(tmp_path, "1.jpg")
    batch = declare(client, [file("a.jpg", one)], name="s")
    oid = h(one)
    # не с принятого места — 409 и откуда продолжать
    wrong = put(client, one, 100)
    assert wrong.status_code == 409 and wrong.headers["Upload-Offset"] == "0"
    # не снимок — 415 на первом куске, ничего не сохранено
    html = b"<!doctype html>" + b"x" * 100
    declare(client, [file("x.html", html)], name="s")
    bad_type = put(client, html)
    assert bad_type.status_code == 415
    assert client.head(f"/api/v1/objects/{h(html)}").headers["Upload-State"] == "needed"
    # содержимое не совпало с адресом — 422, кусок удалён
    fake = b"\xff\xd8\xff" + os.urandom(500)
    declare(client, [file("f.jpg", fake)], name="s")
    tampered = fake[:-1] + bytes([fake[-1] ^ 1])
    r = client.put(
        f"/api/v1/objects/{h(fake)}",
        content=tampered,
        headers={**H, "Content-Range": f"bytes 0-{len(fake) - 1}/{len(fake)}"},
    )
    assert r.status_code == 422 and "BLAKE2b" in r.json()["error"]
    assert client.head(f"/api/v1/objects/{h(fake)}").headers["Upload-State"] == "needed"
    # необъявленное не принимается
    stray = b"\xff\xd8\xff" + os.urandom(100)
    assert put(client, stray).status_code == 409
    # размер не тот, что в пакете; нет Content-Range; кривой адрес
    r = client.put(
        f"/api/v1/objects/{oid}",
        content=one[:10],
        headers={**H, "Content-Range": f"bytes 0-9/{len(one) + 1}"},
    )
    assert r.status_code == 400 and "объявлен размер" in r.json()["error"]
    assert client.put(f"/api/v1/objects/{oid}", content=one, headers=H).status_code == 400
    assert client.head("/api/v1/objects/zz").status_code == 400
    # закрыть, пока не всё загружено, — 409 со списком
    r = client.post(f"/api/v1/batches/{batch['id']}/commit", headers=H)
    assert r.status_code == 409 and [m["id"] for m in r.json()["missing"]] == [oid]
    # роли: raw без кадра, copy чужого кадра, путь с управляющими знаками
    for files in (
        [file("r.cr2", b"II*\x00", role="raw")],
        [file("c.jpg", stray, role="copy")],
        [file("a\nb.jpg", one)],
        [file("a.jpg", one), file("a.jpg", one, role="copy")],
    ):
        assert client.post(
            "/api/v1/batches", json={"shoot": {"name": "s"}, "files": files}, headers=H
        ).status_code in (400, 422)
    # в съёмку «по пути» не загружают
    folder = tmp_path / "folder"
    write_jpeg(folder / "x.jpg", real_rgb("camera"))
    from photoranker.ingest import ingest_directory

    ingest_directory(services.db.catalog(), folder, "папка")
    r = client.post(
        "/api/v1/batches",
        json={"shoot": {"name": "папка"}, "files": [file("a.jpg", one)]},
        headers=H,
    )
    assert r.status_code == 409


def test_limits(tmp_path: Path) -> None:
    from photoranker.server.app import create_app
    from photoranker.server.config import ServerConfig
    from photoranker.server.datadir import DataDir
    from photoranker.server.services import start

    config = ServerConfig(
        data=DataDir(tmp_path / "data"), max_chunk_bytes=1000, max_object_bytes=5000, workers=0
    )
    services = start(config, run_jobs=False, previews_dir=tmp_path / "p")
    try:
        with TestClient(create_app(services, local_hosts=["testserver"])) as client:
            big = b"\xff\xd8\xff" + os.urandom(6000)
            r = client.post(
                "/api/v1/batches",
                json={"shoot": {"name": "s"}, "files": [file("b.jpg", big)]},
                headers=H,
            )
            assert r.status_code == 400 and "предела" in r.json()["error"]
            ok = b"\xff\xd8\xff" + os.urandom(3000)
            declare(client, [file("o.jpg", ok)], name="s")
            assert put(client, ok, 0, 1499).status_code == 413  # кусок больше предела
            assert put(client, ok, 0, 999).status_code == 200
            # места нет — 507, а не забитый диск
            services.objects.min_free_bytes = 1 << 62
            assert put(client, ok, 1000, 1999).status_code == 507
    finally:
        services.close()


def test_broken_file_is_reported_not_fatal(
    env: tuple[Services, TestClient], tmp_path: Path
) -> None:
    """JPEG, оборванный на заголовке, — верный хэш, неверный снимок: объект принят, кадр не
    создан, пакет сообщает ошибку, сервер работает."""
    _, client = env
    good = jpeg(tmp_path, "g.jpg")
    broken = b"\xff\xd8\xff\xe0\x00\x10JFIF" + os.urandom(64)
    batch = declare(client, [file("g.jpg", good), file("b.jpg", broken)], name="s")
    assert put(client, good).status_code == 200
    assert put(client, broken).status_code == 200
    done = client.post(f"/api/v1/batches/{batch['id']}/commit", headers=H).json()["batch"]
    assert done["imported"] == 1
    (failure,) = done["failed"]
    assert failure["client_path"] == "b.jpg" and failure["object_id"] == h(broken)
    assert failure["error"]


def test_other_device_cannot_close_my_batch(tmp_path: Path) -> None:
    with server(tmp_path, lambda: SHARPNESS_ONLY, network=True) as (_, client):
        tokens = []
        for name in ("первый", "второй"):
            code = client.post("/api/v1/pairings", headers=H).json()["code"]
            r = client.post(
                f"{NETWORK_URL}/api/v1/pair", json={"code": code, "name": name, "kind": "app"}
            )
            tokens.append({"Authorization": f"Bearer {r.json()['token']}"})
        one = jpeg(tmp_path, "1.jpg")
        r = client.post(
            f"{NETWORK_URL}/api/v1/batches",
            json={"shoot": {"name": "s"}, "files": [file("a.jpg", one)]},
            headers=tokens[0],
        )
        batch = r.json()["batch"]
        assert (
            client.post(
                f"{NETWORK_URL}/api/v1/batches/{batch['id']}/commit", headers=tokens[1]
            ).status_code
            == 403
        )
        listed = client.get(f"{NETWORK_URL}/api/v1/batches", headers=tokens[1]).json()["batches"]
        assert listed == []
        mine = client.get(f"{NETWORK_URL}/api/v1/batches", headers=tokens[0]).json()["batches"]
        assert [b["id"] for b in mine] == [batch["id"]]
        r = client.put(
            f"{NETWORK_URL}/api/v1/objects/{h(one)}",
            content=one,
            headers={**tokens[0], "Content-Range": f"bytes 0-{len(one) - 1}/{len(one)}"},
        )
        assert r.status_code == 200  # приложение с токеном — без X-PhotoRanker
        assert (
            client.post(
                f"{NETWORK_URL}/api/v1/batches/{batch['id']}/commit", headers=tokens[0]
            ).status_code
            == 200
        )


def test_connection_dropped_mid_chunk_resumes(tmp_path: Path) -> None:
    """Приёмка: обрыв TCP посреди куска — принятое не изменилось, HEAD говорит, откуда
    продолжать, повтор куска доводит объект до конца."""
    data = jpeg(tmp_path, "big.jpg", "astronaut")
    oid = h(data)
    with live_server(tmp_path) as (services, url):
        httpx.post(
            f"{url}/api/v1/batches",
            json={"shoot": {"name": "s"}, "files": [file("big.jpg", data)]},
            headers=H,
        ).raise_for_status()
        half = len(data) // 2
        r = httpx.put(
            f"{url}/api/v1/objects/{oid}",
            content=data[:half],
            headers={**H, "Content-Range": f"bytes 0-{half - 1}/{len(data)}"},
        )
        assert r.json()["object"]["offset"] == half
        # второй кусок: заголовки и треть тела — и соединение рвётся
        host, port = url.removeprefix("http://").split(":")
        rest = data[half:]
        with socket.create_connection((host, int(port))) as sock:
            sock.sendall(raw_put(oid, f"{host}:{port}", half, len(data)) + rest[: len(rest) // 3])
            time.sleep(0.3)
            sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00"
            )
        deadline = time.monotonic() + 10
        while True:  # сервер замечает обрыв и отпускает объект
            head = httpx.head(f"{url}/api/v1/objects/{oid}")
            retry = httpx.put(
                f"{url}/api/v1/objects/{oid}",
                content=rest,
                headers={**H, "Content-Range": span(int(head.headers["Upload-Offset"]), data)},
            )
            if retry.status_code != 409 or "уже принимается" not in retry.text:
                break
            assert time.monotonic() < deadline
            time.sleep(0.1)
        assert head.headers["Upload-Offset"] == str(half)  # оборванный кусок не засчитан
        assert retry.status_code == 200 and retry.json()["object"]["state"] == "present"
        assert services.objects.path(oid).read_bytes() == data


def test_stalled_body_releases_the_object(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uploads_api, "BLOCK_TIMEOUT_S", 1.0)
    data = jpeg(tmp_path, "x.jpg")
    oid = h(data)
    with live_server(tmp_path) as (_, url):
        httpx.post(
            f"{url}/api/v1/batches",
            json={"shoot": {"name": "s"}, "files": [file("x.jpg", data)]},
            headers=H,
        ).raise_for_status()
        host, port = url.removeprefix("http://").split(":")
        with socket.create_connection((host, int(port))) as sock:
            sock.sendall(raw_put(oid, f"{host}:{port}", 0, len(data)) + data[:100])
            sock.settimeout(10)
            reply = sock.recv(4096).decode()
        assert reply.startswith("HTTP/1.1 408")
        r = httpx.put(
            f"{url}/api/v1/objects/{oid}",
            content=data,
            headers={**H, "Content-Range": f"bytes 0-{len(data) - 1}/{len(data)}"},
        )
        assert r.status_code == 200 and r.json()["object"]["state"] == "present"


def test_parallel_chunk_of_the_same_object_is_busy(
    env: tuple[Services, TestClient], tmp_path: Path
) -> None:
    services, client = env
    data = jpeg(tmp_path, "x.jpg")
    declare(client, [file("x.jpg", data)], name="s")
    writer = services.objects.begin(services.db.catalog(), h(data), 0, len(data), len(data))
    assert not isinstance(writer, type(None))
    try:
        r = put(client, data)
        assert r.status_code == 409 and r.headers["Retry-After"] == "5"
        with pytest.raises(Busy):
            services.objects.begin(services.db.catalog(), h(data), 0, len(data), len(data))
    finally:
        writer.close()  # type: ignore[union-attr]
    assert put(client, data).status_code == 200


def test_analysis_waits_for_open_batch_and_stops_on_silence(
    env: tuple[Services, TestClient], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Анализ ждёт новых кадров, пока пакет открыт; молчащий пакет не держит очередь."""
    from photoranker.server import jobs

    services, client = env
    monkeypatch.setattr(tasks, "IDLE_POLL_S", 0.05)
    monkeypatch.setattr(tasks, "PORTION_WAIT_S", 0.2)
    one, two = jpeg(tmp_path, "1.jpg"), jpeg(tmp_path, "2.jpg", "coffee")
    batch = declare(client, [file("1.jpg", one), file("2.jpg", two)], name="s")
    put(client, one)
    deadline = time.monotonic() + 30
    while True:
        (job,) = [j for j in jobs.recent(services.db.catalog()) if j.kind.value == "analyze"][:1]
        if job.message == "ждёт новых кадров":
            break
        assert time.monotonic() < deadline, job
        time.sleep(0.05)
    assert job.state.value == "running"
    monkeypatch.setattr(tasks, "BATCH_IDLE_S", 0.0)  # пакет замолчал
    wait_jobs(services)
    first = jobs.get(services.db.catalog(), job.id)
    assert first is not None and first.state.value == "done" and first.result
    assert first.result["computed"] >= 1
    monkeypatch.setattr(tasks, "BATCH_IDLE_S", 120.0)
    put(client, two)  # загрузка продолжилась — анализ снова в очереди
    client.post(f"/api/v1/batches/{batch['id']}/commit", headers=H)
    wait_jobs(services)
    photos = client.get(f"/api/v1/shoots/{batch['shoot_id']}/photos", params={"warm": False}).json()
    assert len(photos["photos"]) == 2
    (shoot,) = client.get("/api/v1/shoots").json()["shoots"]
    assert shoot["analyzed"]["sharpness_map"] == 2


def test_garbage_collection(env: tuple[Services, TestClient], tmp_path: Path) -> None:
    services, client = env
    catalog = services.db.catalog()
    kept, dropped = jpeg(tmp_path, "k.jpg"), jpeg(tmp_path, "d.jpg", "coffee")
    batch = declare(client, [file("k.jpg", kept), file("d.jpg", dropped)], name="s")
    put(client, kept)
    half = len(dropped) // 2
    put(client, dropped, 0, half - 1)
    # пакет брошен неделю назад: закрывается, недогруженный кусок убирается
    old = (datetime.now(UTC) - timedelta(days=8)).isoformat()
    with catalog.transaction() as conn:
        conn.execute("UPDATE batches SET updated_at = ?", (old,))
        conn.execute("UPDATE object_parts SET updated_at = ?", (old,))
    # объект без ссылок (съёмку удалили) и файл без записи
    orphan = b"\xff\xd8\xff" + os.urandom(300)
    path = services.objects.path(h(orphan))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orphan)
    os.utime(path, (time.time() - 3 * 86400,) * 2)
    report = services.objects.collect_garbage(catalog)
    assert report["abandoned_batches"] == 1 and report["parts"] == 1 and report["strays"] == 1
    assert report["objects"] == 0  # загруженный кадр — в съёмке: остаётся
    assert services.objects.path(h(kept)).is_file() and not path.exists()
    assert client.get(f"/api/v1/batches/{batch['id']}").json()["batch"]["state"] == "aborted"
    # съёмка удалена — её объекты больше не нужны
    with catalog.transaction() as conn:
        conn.execute("DELETE FROM shoots WHERE id = ?", (batch["shoot_id"],))
    report = services.objects.collect_garbage(catalog)
    assert report["objects"] == 1 and report["bytes"] == len(kept)
    assert not services.objects.path(h(kept)).exists()


def test_sandbox_survives_crash_hang_and_memory_bomb() -> None:
    """Падение, зависание, перерасход памяти — ошибка вызова, а следующий вызов идёт в новом
    процессе. Срок на запуск процесса под нагрузкой (весь набор тестов) — щедрый; короткий
    — только у проверки зависания. Перерасход памяти — там, где есть RLIMIT_AS: в Windows
    предела адресного пространства нет (pipeline.limits)."""
    from tests.sandbox_targets import crash, double, hang, hog

    sandbox = Sandbox(max_memory=1 << 30, timeout_s=60)
    quick = Sandbox(max_memory=1 << 30, timeout_s=3)
    cases = [(sandbox, crash, "упал"), (quick, hang, "не уложилось")]
    if os.name != "nt":
        cases.append((sandbox, hog, "памяти"))
    try:
        assert sandbox.call(double, 21) == 42
        for box, fn, text in cases:
            with pytest.raises(SandboxError, match=text):
                box.call(fn)
            assert sandbox.call(double, 2) == 4  # следующий вызов — в новом процессе
    finally:
        sandbox.close()
        quick.close()


def test_sandbox_limit_is_headroom_over_loaded_libraries() -> None:
    """Предел — сверх библиотек: пулы потоков OpenBLAS (в OpenCV и в numpy) резервируют
    адресное пространство по числу ядер — на 24 потоках 4,1 ГиБ до чтения файла, и
    абсолютные 4 ГиБ роняли там каждую проверку загруженного файла. Малый предел пропускает
    чтение в его пределах и останавливает то, что за ним. В Windows то же через Job Object
    (предел выделенной памяти процесса, pipeline.limits)."""
    from tests.sandbox_targets import with_opencv

    sandbox = Sandbox(max_memory=512 << 20, timeout_s=60)
    try:
        assert sandbox.call(with_opencv, 256 << 20) == 256 << 20
        with pytest.raises(SandboxError, match="памяти"):
            sandbox.call(with_opencv, 2 << 30)
        assert sandbox.call(with_opencv, 1 << 20) == 1 << 20  # и снова — в новом процессе
    finally:
        sandbox.close()


def test_png_upload_and_pixel_limit(tmp_path: Path) -> None:
    """Предел пикселей проверяется в процессе песочницы до того, как файл станет кадром."""
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "red").save(buf, "PNG")
    png = buf.getvalue()
    small = io.BytesIO()
    Image.new("RGB", (16, 16), "blue").save(small, "PNG")
    tiny = small.getvalue()
    with server(tmp_path, lambda: SHARPNESS_ONLY, max_pixels=1000) as (_, client):
        batch = declare(client, [file("p.png", png), file("t.png", tiny)], name="s")
        put(client, png)
        put(client, tiny)
        done = client.post(f"/api/v1/batches/{batch['id']}/commit", headers=H).json()["batch"]
        assert done["imported"] == 1
        (failed,) = done["failed"]
        assert failed["client_path"] == "p.png" and failed["error"] == "кадр больше 0,001 Мп"


def test_safe_relative_names() -> None:
    from photoranker.web.library import safe_relative

    assert safe_relative("DCIM/100CANON/IMG_0412.JPG") == "DCIM/100CANON/IMG_0412.JPG"
    assert safe_relative("../../etc/passwd.jpg") == "etc/passwd.jpg"
    assert safe_relative("/home/user/a.jpg") == "home/user/a.jpg"
    assert safe_relative("D:\\Card\\DCIM\\IMG_1.JPG") == "Card/DCIM/IMG_1.JPG"
    assert safe_relative('a/b:c?"<>|*.jpg') == "a/b_c______.jpg"
    assert safe_relative("dir. /file.jpg") == "dir/file.jpg"  # Windows не любит точку в конце
    assert safe_relative("..") == "" and safe_relative("") == ""


def test_export_of_uploaded_shoot_uses_client_names(
    env: tuple[Services, TestClient], tmp_path: Path
) -> None:
    services, client = env
    one, two, three, other = (
        jpeg(tmp_path, f"{n}.jpg", image, taken=datetime(2026, 10, 7, 12, n))
        for n, image in ((1, "astronaut"), (2, "coffee"), (3, "chelsea"), (4, "camera"))
    )
    batch = declare(
        client,
        [
            file("DCIM/100/IMG_1.JPG", one),
            file("../../etc/passwd.jpg", two),
            file("D:\\Card\\IMG_3.JPG", three),
        ],
        name="Телефон",
    )
    # второе устройство: под тем же именем — другой кадр
    second = services.uploads.declare(
        [FileDecl("DCIM/100/IMG_1.JPG", len(other), None, h(other), Role.PRIMARY)],
        shoot_id=batch["shoot_id"],
        device_id="dev2",
    )
    for data in (one, two, three, other):
        assert put(client, data).status_code == 200
    for b in (batch["id"], second["id"]):
        client.post(f"/api/v1/batches/{b}/commit", headers=H).raise_for_status()
    wait_jobs(services)
    photos = client.get(f"/api/v1/shoots/{batch['shoot_id']}/photos", params={"warm": False})
    shown = sorted(p["path"] for p in photos.json()["photos"])
    # странице нужны разные имена: совпавшее со второго устройства — « (2)»
    assert shown == sorted(
        [
            "DCIM/100/IMG_1.JPG",
            "../../etc/passwd.jpg",
            "D:\\Card\\IMG_3.JPG",
            "DCIM/100/IMG_1 (2).JPG",
        ]
    )
    items = [{"photo_id": h(d), "choice": "keep"} for d in (one, two, three, other)]
    client.put(f"/api/v1/shoots/{batch['shoot_id']}/decisions", json={"items": items}, headers=H)
    dest = tmp_path / "export"
    job = client.post(
        f"/api/v1/shoots/{batch['shoot_id']}/export", json={"folder": str(dest)}, headers=H
    ).json()["job"]
    wait_jobs(services)
    from photoranker.server import jobs

    done = jobs.get(services.db.catalog(), job["id"])
    assert done is not None and done.state.value == "done", done
    got = {p.relative_to(dest).as_posix(): p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    assert set(got) == {
        "DCIM/100/IMG_1.JPG",
        "DCIM/100/IMG_1 (2).JPG",
        "etc/passwd.jpg",
        "Card/IMG_3.JPG",
    }
    assert {got["DCIM/100/IMG_1.JPG"], got["DCIM/100/IMG_1 (2).JPG"]} == {one, other}
    assert got["etc/passwd.jpg"] == two and not (tmp_path / "etc").exists()
    # повтор — ничего не копирует: те же файлы на месте
    again = client.post(
        f"/api/v1/shoots/{batch['shoot_id']}/export", json={"folder": str(dest)}, headers=H
    ).json()["job"]
    wait_jobs(services)
    result = jobs.get(services.db.catalog(), again["id"])
    assert result is not None and result.result is not None
    assert result.result["copied"] == 0 and result.result["same"] == 4


def test_network_sees_no_server_paths(tmp_path: Path) -> None:
    from photoranker.ingest import ingest_directory

    folder = tmp_path / "Отпуск"
    write_jpeg(folder / "a.jpg", real_rgb("coffee"))
    with server(tmp_path, lambda: SHARPNESS_ONLY, network=True) as (services, client):
        shoot, _ = ingest_directory(services.db.catalog(), folder, "Отпуск")
        code = client.post("/api/v1/pairings", headers=H).json()["code"]
        token = client.post(
            f"{NETWORK_URL}/api/v1/pair", json={"code": code, "kind": "app"}
        ).json()["token"]
        auth = {"Authorization": f"Bearer {token}"}
        (listed,) = client.get(f"{NETWORK_URL}/api/v1/shoots", headers=auth).json()["shoots"]
        assert listed["root"] is None and listed["kind"] == "path"
        assert client.get("/api/v1/shoots").json()["shoots"][0]["root"] == str(
            folder
        )  # локально — видно
        photos = client.get(
            f"{NETWORK_URL}/api/v1/shoots/{shoot.id}/photos", headers=auth, params={"warm": False}
        ).json()
        assert photos["shoot"]["root"] is None
        pid = photos["photos"][0]["id"]
        saved = client.post(
            "/api/v1/export/sets", headers=H, json={"name": "Album", "photos": {shoot.id: [pid]}}
        )
        saved.raise_for_status()
        entry = saved.json()
        assert entry in client.get(f"{NETWORK_URL}/api/v1/export/sets", headers=auth).json()["sets"]
        shared = client.get(f"{NETWORK_URL}/api/v1/export/sets/{entry['id']}", headers=auth)
        assert shared.json()["photos"] == {shoot.id: [pid]}
        remote_shoot = f"{NETWORK_URL}/api/v1/shoots/{shoot.id}"
        assert client.get(f"{remote_shoot}/unavailable", headers=auth).status_code == 403
        assert (
            client.post(
                f"{remote_shoot}/relocate", headers=auth, json={"path": str(folder)}
            ).status_code
            == 403
        )
        assert client.post(f"{NETWORK_URL}/api/v1/jobs/1/retry", headers=auth).status_code == 403
        client.put(
            f"{NETWORK_URL}/api/v1/shoots/{shoot.id}/decisions",
            json={"items": [{"photo_id": pid, "choice": "keep"}]},
            headers=auth,
        )
        text = client.get(f"{NETWORK_URL}/api/v1/shoots/{shoot.id}/export.txt", headers=auth).text
        assert text == "a.jpg\n"
        assert client.get(f"/api/v1/shoots/{shoot.id}/export.txt").text == f"{folder / 'a.jpg'}\n"
        client.post("/api/v1/shoots", json={"path": str(folder)}, headers=H)
        wait_jobs(services)
        (job,) = [
            j
            for j in client.get(f"{NETWORK_URL}/api/v1/jobs", headers=auth).json()["jobs"]
            if j["kind"] == "ingest"
        ]
        assert "path" not in job["params"] and str(folder) not in str(job)


def test_gc_job_and_status(env: tuple[Services, TestClient], tmp_path: Path) -> None:
    from photoranker.server import jobs

    services, client = env
    data = jpeg(tmp_path, "x.jpg")
    batch = declare(client, [file("x.jpg", data)], name="s")
    put(client, data, 0, 999)
    status = client.get("/api/v1/status").json()
    assert status["uploads"] == {"objects": 0, "unreadable": 0, "open_batches": 1}
    assert status["sizes"]["parts_bytes"] == 1000 and status["disk"]["path"]
    job = client.post("/api/v1/gc", headers=H).json()["job"]
    wait_jobs(services)
    done = jobs.get(services.db.catalog(), job["id"])
    assert done is not None and done.state.value == "done" and done.result is not None
    assert done.result["parts"] == 0  # открытый пакет: кусок нужен, его докачают
    assert (
        client.get(f"/api/v1/batches/{batch['id']}").json()["batch"]["objects"][h(data)]["offset"]
        == 1000
    )


def test_export_never_substitutes_raw_preview_for_original(
    env: tuple[Services, TestClient],
    tmp_path: Path,
) -> None:
    from photoranker.web.library import copy_selection

    services, client = env
    preview = jpeg(tmp_path, "preview.jpg")
    raw = b"II*\x00" + os.urandom(2000)
    batch = declare(
        client,
        [file("IMG.DNG", raw, preview={"blake2b": h(preview), "size": len(preview)})],
        name="raw",
    )
    assert put(client, preview).status_code == 200
    shoot = services.library.shoot(batch["shoot_id"])
    files = services.library.export_files(shoot, services.library.items(shoot))
    assert len(files) == 1 and files[0].name == "IMG.DNG"
    assert files[0].content == h(raw)
    assert files[0].source != services.objects.path(h(preview))
    report = copy_selection(files, shoot.root, tmp_path / "export")
    assert report.copied == 0 and report.missing == ["IMG.DNG"]
    assert not (tmp_path / "export/IMG.DNG").exists()
