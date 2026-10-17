"""Скорость превью (docs/ATLAS.md, раздел 5.5): меньший размер — из готового большего, у
дорогого исходника — основа фоном, один кадр — одно декодирование за раз; превью заранее —
очередь последнего запроса фоном; файл кадра ищется без замка общего соединения."""

import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from photoranker.domain.geometry import Size
from photoranker.domain.photo import (
    CameraId,
    CaptureInfo,
    ImageFormat,
    Orientation,
    PhotoId,
    PhotoRecord,
    TimeSource,
)
from photoranker.server.warm import PreviewWarmer
from photoranker.web import previews as P
from tests.conftest import real_rgb, write_jpeg


def record(pid: str, w: int, h: int, orientation: Orientation = Orientation.NORMAL) -> PhotoRecord:
    capture = CaptureInfo(datetime(2026, 10, 7, 12), TimeSource.EXIF_ORIGINAL, CameraId("A", "B"))
    return PhotoRecord(PhotoId(pid), ImageFormat.JPEG, 1, Size(w, h), orientation, capture)


@pytest.fixture
def source(tmp_path: Path) -> tuple[PhotoRecord, Path]:
    rgb = np.ascontiguousarray(np.tile(real_rgb("astronaut"), (2, 3, 1)))  # 1536×1024
    path = write_jpeg(tmp_path / "src.jpg", rgb)
    return record("p" * 64, 1536, 1024), path


def counting(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Сколько раз декодировался исходник (и каким размером)."""
    calls: list[int] = []
    real = P.render_preview

    def spy(src: Path, orientation: Orientation, max_side: int) -> Image.Image:
        calls.append(max_side)
        return real(src, orientation, max_side)

    monkeypatch.setattr(P, "render_preview", spy)
    return calls


def test_smaller_sizes_derive_from_larger(
    tmp_path: Path, source: tuple[PhotoRecord, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, path = source
    calls = counting(monkeypatch)
    cache = P.PreviewCache(tmp_path / "cache", background=False)
    big = cache.get(rec, path, 1280)
    assert calls == [1280]
    for size in (640, 256, 128):
        out = cache.get(rec, path, size)
        with Image.open(out) as img:
            assert max(img.size) == size and img.size[0] > img.size[1]
    assert calls == [1280], "меньшие — из готового 1280, исходник не декодируется"
    # уменьшенное из большего — то же, что из исходника (ориентация и кадр не теряются)
    direct = np.asarray(P.render_preview(path, rec.orientation, 640), dtype=np.float32)
    with Image.open(cache.path_for(rec, 640)) as img:
        derived = np.asarray(img.convert("RGB"), dtype=np.float32)
    assert derived.shape == direct.shape and np.abs(derived - direct).mean() < 4.0
    assert big.exists()


def test_expensive_source_builds_base_in_background(
    tmp_path: Path, source: tuple[PhotoRecord, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, path = source
    monkeypatch.setattr(P, "EXPENSIVE_PIXELS", 1000)  # исходник 1,5 Мп — «дорогой»
    calls = counting(monkeypatch)
    cache = P.PreviewCache(tmp_path / "cache")
    try:
        cache.get(rec, path, 640)  # ответ — сразу из исходника, основа — фоном
        deadline = time.monotonic() + 20
        while not cache.path_for(rec, P.BASE).exists():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        while rec.id in cache._pending:
            time.sleep(0.01)
        assert sorted(calls) == [640, P.BASE]
        for size in (128, 256, 1280):  # дальше — только из основы
            cache.get(rec, path, size)
        assert sorted(calls) == [640, P.BASE]
    finally:
        cache.close()
    # дешёвый исходник основы не ставит
    calls.clear()
    monkeypatch.setattr(P, "EXPENSIVE_PIXELS", 10**9)
    cheap = P.PreviewCache(tmp_path / "cheap", background=True)
    try:
        cheap.get(rec, path, 256)
        time.sleep(0.3)
        assert calls == [256] and not cheap.path_for(rec, P.BASE).exists()
    finally:
        cheap.close()


def test_background_goes_through_base(
    tmp_path: Path, source: tuple[PhotoRecord, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Фон (превью заранее): у дорогого исходника — одно декодирование, сразу в основу, а
    нужный размер — из неё; у дешёвого — как обычно, без основы."""
    rec, path = source
    monkeypatch.setattr(P, "EXPENSIVE_PIXELS", 1000)
    calls = counting(monkeypatch)
    cache = P.PreviewCache(tmp_path / "cache", background=False)
    cache.get(rec, path, 640, via_base=True)
    cache.get(rec, path, 256, via_base=True)
    assert calls == [P.BASE] and cache.path_for(rec, 640).exists()
    monkeypatch.setattr(P, "EXPENSIVE_PIXELS", 10**9)
    calls.clear()
    cheap = P.PreviewCache(tmp_path / "cheap", background=False)
    cheap.get(rec, path, 640, via_base=True)
    assert calls == [640] and not cheap.path_for(rec, P.BASE).exists()


def test_one_photo_is_decoded_once_at_a_time(
    tmp_path: Path, source: tuple[PhotoRecord, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, path = source
    calls = counting(monkeypatch)
    cache = P.PreviewCache(tmp_path / "cache", background=False)
    start = threading.Barrier(6)
    errors: list[BaseException] = []

    def ask() -> None:
        try:
            start.wait()
            cache.get(rec, path, 640)
        except BaseException as e:  # показать в утверждении
            errors.append(e)

    threads = [threading.Thread(target=ask) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and calls == [640]
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_warmer_prepares_latest_request(
    tmp_path: Path, source: tuple[PhotoRecord, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, path = source
    cache = P.PreviewCache(tmp_path / "cache", background=False)
    other = record("q" * 64, 1536, 1024)
    seen: list[str] = []
    gate = threading.Event()

    def lookup(pid: str) -> tuple[PhotoRecord, Path]:
        seen.append(pid)
        gate.wait(5)
        if pid == "нет":
            raise KeyError(pid)
        return (rec if pid == rec.id else other), path

    warmer = PreviewWarmer(cache, lookup, nice=0)
    try:
        assert warmer.submit(["нет", rec.id, rec.id, other.id], [640, 256, 300]) == 9
        # новый запрос заменяет прежний: из старого — разве что кадр, что уже в работе
        assert warmer.submit([other.id], [640]) == 1
        gate.set()
        deadline = time.monotonic() + 20
        while warmer.pending() or not cache.path_for(other, 640).exists():
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert seen.count(other.id) == 1 and len(seen) <= 2, seen
        assert not cache.path_for(rec, 256).exists()  # отменённое не готовилось
    finally:
        warmer.close()


def test_warm_api_and_lock_free_source(tmp_path: Path, photo_factory: Any) -> None:
    from photoranker.ingest import ingest_directory
    from photoranker.storage.catalog import Catalog
    from tests.server_env import H, server

    for i, name in enumerate(["astronaut", "coffee", "chelsea"]):
        photo_factory(f"s/{i}.jpg", name, taken=datetime(2026, 10, 7, 12, i, 0))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Съёмка")
        ids = [loc.photo for loc in catalog.locations(shoot.id)]
    with server(tmp_path, catalog=path) as (s, client):
        # пока общий замок библиотеки занят (сводка съёмки), превью отвечает
        with s.library._lock:
            done: list[int] = []
            t = threading.Thread(
                target=lambda: done.append(
                    client.get(f"/api/v1/photos/{ids[0]}/preview", params={"max": 256}).status_code
                )
            )
            t.start()
            t.join(10)
            assert done == [200], "превью ждало замка общего соединения"
        r = client.post("/api/v1/photos/warm", json={"ids": ids, "sizes": [640]}, headers=H)
        assert r.status_code == 202 and r.json() == {"queued": 3}
        deadline = time.monotonic() + 20
        while not all(s.previews.path_for(s.library.source(p)[0], 640).exists() for p in ids):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        bad = client.post("/api/v1/photos/warm", json={"ids": ids, "sizes": [9999]}, headers=H)
        assert bad.status_code == 400
        assert client.post("/api/v1/photos/warm", json={"ids": ids}, headers=H).status_code == 202


def test_heavy_sources_decoded_at_most_two_at_once(
    tmp_path: Path, source: tuple[PhotoRecord, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Быстрое листание: шесть разных дорогих кадров разом — декодируются не больше двух
    одновременно (остальные ждут), а не все ядра сразу."""
    _, path = source
    monkeypatch.setattr(P, "EXPENSIVE_PIXELS", 1000)
    now = [0]
    peak = [0]
    guard = threading.Lock()
    real = P.render_preview

    def slow(src: Path, orientation: Orientation, max_side: int) -> Image.Image:
        with guard:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        try:
            time.sleep(0.15)
            return real(src, orientation, max_side)
        finally:
            with guard:
                now[0] -= 1

    monkeypatch.setattr(P, "render_preview", slow)
    cache = P.PreviewCache(tmp_path / "cache", background=False)
    recs = [record(str(k) * 64, 1536, 1024) for k in range(6)]
    threads = [threading.Thread(target=cache.get, args=(r, path, 640)) for r in recs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == P.HEAVY_AT_ONCE, peak
    assert all(cache.path_for(r, 640).exists() for r in recs)


def test_disk_cache_prunes_old_files_and_preserves_recent_responses(tmp_path: Path) -> None:
    import os

    root = tmp_path / "cache"
    folder = root / "ab"
    folder.mkdir(parents=True)
    old, recent = folder / "old.jpg", folder / "recent.jpg"
    old.write_bytes(b"a" * 100)
    recent.write_bytes(b"b" * 100)
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    orphan = folder / ".failed.tmp"
    orphan.write_bytes(b"partial")
    os.utime(orphan, (time.time() - 7200, time.time() - 7200))
    cache = P.PreviewCache(root, background=False, max_bytes=100, reserve_bytes=0)
    try:
        assert cache.prune() == 100
        assert not old.exists() and not orphan.exists()
        assert recent.read_bytes() == b"b" * 100
    finally:
        cache.close()


def test_pruning_does_not_delete_preview_while_deriving_another_size(
    tmp_path: Path, source: tuple[PhotoRecord, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    rec, path = source
    cache = P.PreviewCache(tmp_path / "cache", background=False, max_bytes=0, reserve_bytes=0)
    try:
        big = cache.get(rec, path, 1280)
        os.utime(big, (time.time() - 3600, time.time() - 3600))
        derive = P.derive_preview

        def during_pruning(src: Path, size: int) -> Image.Image:
            cache.prune(grace_seconds=0)
            return derive(src, size)

        monkeypatch.setattr(P, "derive_preview", during_pruning)
        small = cache.get(rec, path, 640)
        with Image.open(small) as image:
            assert max(image.size) == 640
        assert big.exists()
        assert cache.prune(grace_seconds=0) > 0
        assert not big.exists() and not small.exists()
    finally:
        cache.close()


def test_full_preview_is_generated_once_and_failed_write_is_cleaned(
    tmp_path: Path,
    source: tuple[PhotoRecord, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec, path = source
    cache = P.PreviewCache(tmp_path / "cache", background=False)
    calls = []
    original = P.load_rgb

    def decode(*args: Any) -> Any:
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(P, "load_rgb", decode)
    from concurrent.futures import ThreadPoolExecutor

    try:
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: cache.full(rec, path), range(4)))
        assert len(calls) == 1 and all(p.exists() for p in results)
        old_save = Image.Image.save

        def broken(img: Any, dest: Path, **kwargs: Any) -> None:
            dest.write_bytes(b"partial")
            raise OSError("disk full")

        monkeypatch.setattr(Image.Image, "save", broken)
        with pytest.raises(OSError, match="disk full"):
            cache.get(rec, path, 320)
        assert not list(cache.root.rglob("*.tmp"))
        monkeypatch.setattr(Image.Image, "save", old_save)
        assert cache.get(rec, path, 320).exists()
    finally:
        cache.close()


def test_pruning_skips_a_file_windows_will_not_delete_and_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """В Windows превью, которое сейчас отдаётся ответом, удалить нельзя (PermissionError):
    уборка пропускает его и убирает остальное, а не бросается целиком."""
    import os

    root = tmp_path / "cache"
    folder = root / "ab"
    folder.mkdir(parents=True)
    busy, other = folder / "aaa-640.jpg", folder / "bbb-640.jpg"
    for f in (busy, other):
        f.write_bytes(b"x" * 100)
        os.utime(f, (time.time() - 3600, time.time() - 3600))
    real_unlink = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self == busy:
            raise PermissionError(32, "файл занят другим процессом", str(self))
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    cache = P.PreviewCache(root, background=False, max_bytes=0, reserve_bytes=0)
    try:
        assert cache.prune(grace_seconds=0) == 100
        assert busy.exists() and not other.exists()
    finally:
        cache.close()
