"""Обновление приложения на ПК через свой сервер (docs/DESKTOP.md, раздел 10)."""

from pathlib import Path

import pytest

from photoranker.server import app_updates
from photoranker.server.app_updates import UpdateError
from tests.server_env import server


def bundle(root: Path, version: str, *, signed: bool = True) -> Path:
    for sub, name in (
        ("appimage", f"PhotoRanker_{version}_amd64.AppImage"),
        ("nsis", f"PhotoRanker_{version}_x64-setup.exe"),
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)
        (root / sub / name).write_bytes(b"build-" + name.encode())
        if signed:
            (root / sub / f"{name}.sig").write_text(f"sig-{name}\n")
    return root


def test_publish_offer_and_download(tmp_path: Path) -> None:
    store = tmp_path / "data" / "app-updates"
    with pytest.raises(UpdateError, match="нет подписи"):
        app_updates.publish(
            store, bundle(tmp_path / "unsigned", "0.2.0", signed=False), version="0.2.0"
        )
    latest = app_updates.publish(
        store, bundle(tmp_path / "b", "0.2.0"), version="0.2.0", notes="серии быстрее"
    )
    assert set(latest["platforms"]) == {"linux-x86_64", "windows-x86_64"}
    assert app_updates.offer(store, "linux", "x86_64", "0.2.0") is None  # уже эта
    assert app_updates.offer(store, "linux", "aarch64", "0.1.0") is None  # нет сборки
    found = app_updates.offer(store, "linux", "x86_64", "0.1.0")
    assert found is not None and found.signature == "sig-PhotoRanker_0.2.0_amd64.AppImage"
    assert app_updates.file_path(store, "../library.db") is None
    assert app_updates.file_path(store, app_updates.LATEST) is None

    with server(tmp_path, catalog=tmp_path / "lib.db") as (_, client):
        assert client.get("/api/v1/app/update/linux/x86_64/0.2.0").status_code == 204
        r = client.get(
            "/api/v1/app/update/windows/x86_64/0.1.0",
            headers={"X-PhotoRanker-Origin": "http://127.0.0.1:41234"},
        )
        body = r.json()
        assert body["version"] == "0.2.0" and body["notes"] == "серии быстрее"
        assert (
            body["url"]
            == "http://127.0.0.1:41234/api/v1/app/update/file/PhotoRanker_0.2.0_x64-setup.exe"
        )
        # чужой origin в заголовке не подставляется
        evil = client.get(
            "/api/v1/app/update/windows/x86_64/0.1.0",
            headers={"X-PhotoRanker-Origin": "http://evil.example"},
        )
        assert evil.json()["url"].startswith("http://testserver/")
        f = client.get("/api/v1/app/update/file/PhotoRanker_0.2.0_amd64.AppImage")
        assert f.status_code == 200 and f.content == b"build-PhotoRanker_0.2.0_amd64.AppImage"
        assert client.get("/api/v1/app/update/file/latest.json").status_code == 404
