"""Приложение сервера: доступ по слушателям, сопряжение через API, отзыв, здоровье,
состояние, события (docs/SERVER.md, разделы 8–10)."""

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from photoranker.server.services import Services
from tests.server_env import NETWORK_URL, H, live_server, server


@pytest.fixture
def net(tmp_path: Path) -> Iterator[tuple[Services, TestClient]]:
    with server(tmp_path, network=True) as env:
        yield env


def pair_app(client: TestClient, name: str = "Ноутбук") -> dict[str, Any]:
    code = client.post("/api/v1/pairings", headers=H).json()["code"]  # с этого компьютера
    r = client.post(f"{NETWORK_URL}/api/v1/pair", json={"code": code, "name": name, "kind": "app"})
    assert r.status_code == 200, r.text
    return r.json()


def test_network_needs_a_token(net: tuple[Services, TestClient]) -> None:
    _, client = net
    assert client.get(f"{NETWORK_URL}/api/v1/shoots").status_code == 401
    assert (
        client.get(
            f"{NETWORK_URL}/api/v1/shoots", headers={"Authorization": "Bearer x"}
        ).status_code
        == 401
    )
    health = client.get(f"{NETWORK_URL}/api/v1/health")
    assert health.status_code == 200 and health.json()["name"] == "Тест-ПК"
    assert client.get(f"{NETWORK_URL}/pair").status_code == 200  # вход открыт
    assert client.get(f"{NETWORK_URL}/").status_code == 200  # страница сама покажет вход
    paired = pair_app(client)
    auth = {"Authorization": f"Bearer {paired['token']}"}
    assert client.get(f"{NETWORK_URL}/api/v1/shoots", headers=auth).status_code == 200
    me = client.get(f"{NETWORK_URL}/api/v1/devices/me", headers=auth).json()
    assert me["local"] is False and me["device"]["name"] == "Ноутбук"


def test_pairing_codes_only_from_the_server_machine(net: tuple[Services, TestClient]) -> None:
    _, client = net
    token = pair_app(client)["token"]
    auth = {"Authorization": f"Bearer {token}"}
    assert client.post(f"{NETWORK_URL}/api/v1/pairings", headers=auth).status_code == 403
    assert client.get(f"{NETWORK_URL}/api/v1/devices", headers=auth).status_code == 403
    created = client.post("/api/v1/pairings", headers=H).json()
    assert created["uri"].startswith("photoranker://pair?code=") and "fp=" in created["uri"]
    assert "hosts=" in created["uri"]  # адреса сервера — приложение подключится без поиска
    assert created["qr_svg"].startswith("<svg") and created["network"] is True
    assert len(created["fingerprint"].split()) == 16


def test_wrong_codes_are_refused_and_locked(net: tuple[Services, TestClient]) -> None:
    _, client = net
    client.post("/api/v1/pairings", headers=H)
    statuses = [
        client.post(f"{NETWORK_URL}/api/v1/pair", json={"code": "000001"}).status_code
        for _ in range(20)
    ]
    assert set(statuses) == {403}
    locked = client.post(f"{NETWORK_URL}/api/v1/pair", json={"code": "000001"})
    assert locked.status_code == 429


def test_browser_session_cookie_needs_csrf_header(net: tuple[Services, TestClient]) -> None:
    services, client = net
    code = client.post("/api/v1/pairings", headers=H).json()["code"]
    r = client.post(f"{NETWORK_URL}/api/v1/pair", json={"code": code, "kind": "browser"})
    assert r.status_code == 200 and "token" not in r.json()
    cookie = r.headers["set-cookie"]
    assert "HttpOnly" in cookie and "Secure" in cookie and "samesite=strict" in cookie.lower()
    assert client.get(f"{NETWORK_URL}/api/v1/shoots").status_code == 200  # cookie у клиента
    pid = "0" * 32
    body = {"items": [{"photo_id": pid, "choice": "keep"}]}
    assert client.put(f"{NETWORK_URL}/api/v1/shoots/x/decisions", json=body).status_code == 403
    assert (
        client.put(f"{NETWORK_URL}/api/v1/shoots/x/decisions", json=body, headers=H).status_code
        == 404
    )
    # путь сервера по сети не раскрывается: импорт папки — только локально
    path_shoot = client.post(f"{NETWORK_URL}/api/v1/shoots", json={"path": "/etc"}, headers=H)
    assert path_shoot.status_code == 403
    _ = services


def test_revoked_device_is_out_at_once(net: tuple[Services, TestClient]) -> None:
    _, client = net
    first, second = pair_app(client, "первый"), pair_app(client, "второй")
    a1 = {"Authorization": f"Bearer {first['token']}"}
    a2 = {"Authorization": f"Bearer {second['token']}"}
    other = client.delete(f"{NETWORK_URL}/api/v1/devices/{second['device']['id']}", headers=a1)
    assert other.status_code == 403  # чужое — только на компьютере сервера
    own = client.delete(f"{NETWORK_URL}/api/v1/devices/{first['device']['id']}", headers=a1)
    assert own.status_code == 200 and own.json()["device"]["revoked_at"]
    assert client.get(f"{NETWORK_URL}/api/v1/shoots", headers=a1).status_code == 401
    assert client.delete(f"/api/v1/devices/{second['device']['id']}", headers=H).status_code == 200
    assert client.get(f"{NETWORK_URL}/api/v1/shoots", headers=a2).status_code == 401
    names = [d["name"] for d in client.get("/api/v1/devices").json()["devices"]]
    assert names == ["первый", "второй"]


def test_local_listener_rules(tmp_path: Path) -> None:
    with server(tmp_path) as (_, client):
        assert client.get("/api/v1/shoots").status_code == 200  # браузер этой машины — без входа
        assert client.post("/api/v1/pairings").status_code == 403  # изменение без X-PhotoRanker
        assert client.get("/api/v1/shoots", headers={"host": "evil.example"}).status_code == 403
        bad_token = client.get("/api/v1/shoots", headers={"Authorization": "Bearer nope"})
        assert bad_token.status_code == 401  # предъявленный неверный токен — не «местный»
        info = client.get("/api/v1/server").json()
        assert info["local"] and info["network"] == {
            "enabled": False,
            "port": None,
            "fingerprint": None,
        }
        status = client.get("/api/v1/status").json()
        assert status["jobs"]["queued"] == 0 and status["disk"]["free_bytes"] > 0
        assert status["sizes"]["objects_bytes"] == 0
        schema = client.get("/api/v1/openapi.json").json()
        assert "/api/v1/shoots/{shoot_id}/decisions" in schema["paths"]
        assert client.get("/api/v1/nope").status_code == 404
        # заголовки безопасности — на странице, в API, на файлах и на отказах guard
        for r in (
            client.get("/"),
            client.get("/api/v1/shoots"),
            client.get("/static/app.js"),
            client.get("/api/v1/shoots", headers={"host": "evil.example"}),
        ):
            csp = r.headers["content-security-policy"]
            assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
            assert r.headers["x-frame-options"] == "DENY"
            assert r.headers["x-content-type-options"] == "nosniff"
        # карта импортов страницы — встроенный скрипт, разрешённый по хэшу содержимого
        page = client.get("/")
        assert "script-src 'self' 'sha256-" in page.headers["content-security-policy"]
        assert "'sha256-" not in client.get("/api/v1/shoots").headers["content-security-policy"]


def read_events(url: str, last_id: int | None, until: str, timeout: float = 10) -> list[str]:
    """Строки потока SSE до строки, содержащей until; соединение рвёт клиент."""
    headers = {} if last_id is None else {"Last-Event-ID": str(last_id)}
    lines: list[str] = []
    with (
        httpx.Client(timeout=timeout) as c,
        c.stream("GET", f"{url}/api/v1/events", headers=headers) as r,
    ):
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            lines.append(line)
            if until in line:
                break
    return lines


def test_events_stream_jobs_and_revisions(tmp_path: Path) -> None:
    """Задание и изменение съёмки приходят событиями; Last-Event-ID отдаёт пропущенное."""
    with live_server(tmp_path) as (services, url):
        bus = services.events
        first = bus.publish("job", {"id": 1, "state": "queued"})
        bus.publish("job", {"id": 1, "state": "done"})
        got: list[str] = []
        thread = threading.Thread(
            target=lambda: got.extend(read_events(url, first.id, '"revision"')), daemon=True
        )
        thread.start()
        time.sleep(0.5)  # поток подключился и отдал пропущенное
        bus.publish("revision", {"shoot_id": "s", "revision": 3})
        thread.join(10)
        assert not thread.is_alive()
        events = [json.loads(g[5:]) for g in got if g.startswith("data:")]
        assert events == [{"id": 1, "state": "done"}, {"shoot_id": "s", "revision": 3}]
        assert f"id: {first.id + 1}" in got and "event: job" in got


def test_lost_events_mean_reset(tmp_path: Path) -> None:
    with live_server(tmp_path) as (services, url):
        for i in range(1100):  # больше буфера
            services.events.publish("job", {"i": i})
        lines = read_events(url, 1, "data:")
        assert "event: reset" in lines


def test_revision_watcher_announces_changes(tmp_path: Path, photo_factory: Any) -> None:
    """Изменение съёмки из другого соединения (команда photoranker) — событие revision."""
    from photoranker.domain.decisions import Choice, Decision
    from photoranker.ingest import ingest_directory
    from photoranker.storage.catalog import Catalog

    photo_factory("1.jpg", "coffee")
    with live_server(tmp_path) as (services, url):
        with Catalog(services.config.data.catalog) as other:
            shoot, _ = ingest_directory(other, tmp_path / "shoot", "s")
            got: list[str] = []
            thread = threading.Thread(
                target=lambda: got.extend(
                    read_events(url, services.events.last_id, '"revision":2')
                ),
                daemon=True,
            )
            thread.start()
            time.sleep(0.3)
            (pid,) = {loc.photo for loc in other.locations(shoot.id)}
            other.set_decisions(shoot.id, [(pid, Decision(Choice.KEEP))])
            thread.join(10)
        data = [json.loads(g[5:]) for g in got if g.startswith("data:")]
        assert {"shoot_id": shoot.id, "revision": 2} in data


def test_only_physical_interfaces_are_announced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Мосты контейнеров, туннели VPN и адаптеры виртуальных машин не объявляются: их адреса
    устройствам домашней сети недоступны."""
    import ifaddr

    from photoranker.server import discovery

    def adapter(name: str, *ips: str | tuple[str, int, int]) -> ifaddr.Adapter:
        return ifaddr.Adapter(name, name, [ifaddr.IP(ip, 24, name) for ip in ips])

    fake = [
        adapter("lo", "127.0.0.1"),
        adapter("wlan0", "192.168.1.20", ("fe80::1", 0, 2)),
        adapter("docker0", "172.17.0.1"),
        adapter("br-9b5fce8b2720", "172.19.0.1"),
        adapter("tun0", "172.18.0.1"),
        adapter("vEthernet (WSL)", "172.30.0.1"),
        adapter("Ethernet", "10.0.0.5", "169.254.3.3"),
    ]
    monkeypatch.setattr(ifaddr, "get_adapters", lambda: fake)
    assert [str(a) for a in discovery.lan_addresses()] == ["192.168.1.20", "10.0.0.5"]


def test_chunked_json_limit_counts_actual_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from photoranker.server import app

    monkeypatch.setattr(app, "MAX_BODY_BYTES", 32)
    with live_server(tmp_path) as (_, url):
        headers = {**H, "Content-Type": "application/json"}
        # httpx sends an iterator without Content-Length as actual chunked HTTP.
        oversized = iter([b'{"path":"', b"a" * 100, b'"}'])
        r = httpx.post(f"{url}/api/v1/shoots", content=oversized, headers=headers)
        assert r.status_code == 413
        small = iter([b'{"path":', b'"/missing"}'])
        r = httpx.post(f"{url}/api/v1/shoots", content=small, headers=headers)
        assert r.status_code == 200, r.text  # body is replayed correctly to the JSON parser


def test_gpu_unavailable_fields_do_not_fail_status(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from photoranker.server.api import system

    monkeypatch.setattr(system.shutil, "which", lambda _: "/nvidia-smi")
    monkeypatch.setattr(
        system.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            stdout="GPU, [N/A], 16384, [Not Supported]\nmalformed\nGPU 2, 100, 200, 101\n"
        ),
    )
    assert system._gpu() == [
        {"name": "GPU", "memory_used_mb": None, "memory_total_mb": 16384, "utilization": None},
        {"name": "GPU 2", "memory_used_mb": 100, "memory_total_mb": 200, "utilization": None},
    ]


def test_events_reset_after_restart_and_bound_slow_subscriber() -> None:
    import asyncio

    from photoranker.server.events import BUFFER, EventBus

    async def scenario() -> None:
        old = EventBus()
        new = EventBus()
        for last in (old.last_id, new.last_id + 1000):
            stream = new.stream(last, None)
            assert "retry:" in await anext(stream)
            assert "event: reset" in await anext(stream)
            await stream.aclose()
        stream = new.stream(None, None)
        await anext(stream)
        sub = new._subscribers[0]
        for i in range(BUFFER * 3):
            new.publish("job", {"i": i})
        assert len(sub.pending) <= BUFFER
        await asyncio.sleep(0)
        assert sub.queue.qsize() <= BUFFER
        assert "event: reset" in await anext(stream)
        new.close()
        await stream.aclose()

    asyncio.run(scenario())
