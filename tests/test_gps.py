"""GPS из EXIF (docs/GROUPS.md, раздел 4): чтение, миграция прежних записей, перечитывание
заголовков новой версией без хэширования — импортом и заданием групп."""

import sqlite3
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

from photoranker.domain.photo import GeoPoint
from photoranker.imaging.exif import HEADER_VERSION, gps_point, read_header
from photoranker.ingest import ingest_directory
from photoranker.storage.catalog import _MIGRATIONS, Catalog
from tests.conftest import real_rgb, write_jpeg


def with_gps(path: Path, lat: float, lon: float, *, alt: float | None = None) -> Path:
    """JPEG с GPS в EXIF, как от телефона."""

    def dms(x: float) -> tuple[float, float, float]:
        x = abs(x)
        d = int(x)
        m = int((x - d) * 60)
        return (float(d), float(m), round(((x - d) * 60 - m) * 60, 4))

    exif = Image.Exif()
    exif[0x0110] = "Pixel 7"
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2] = ("N" if lat >= 0 else "S"), dms(lat)
    gps[3], gps[4] = ("E" if lon >= 0 else "W"), dms(lon)
    if alt is not None:
        gps[5], gps[6] = (b"\x00" if alt >= 0 else b"\x01"), abs(alt)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(real_rgb("coffee")).save(path, "JPEG", exif=exif.tobytes())
    return path


def test_gps_read_with_hemispheres(tmp_path: Path) -> None:
    kazan = read_header(with_gps(tmp_path / "k.jpg", 55.7963, 49.1088, alt=60.0)).capture.gps
    assert kazan is not None and kazan.lat == pytest.approx(55.7963, abs=1e-5)
    assert kazan.lon == pytest.approx(49.1088, abs=1e-5) and kazan.altitude_m == pytest.approx(60)
    rio = read_header(with_gps(tmp_path / "r.jpg", -22.9068, -43.1729)).capture.gps
    assert rio is not None and rio.lat < 0 and rio.lon < 0
    assert read_header(with_gps(tmp_path / "z.jpg", 0.0, 0.0)).capture.gps is None  # пустые поля
    assert gps_point({}) is None
    assert gps_point({1: "N", 2: (91.0, 0.0, 0.0), 3: "E", 4: (10.0, 0.0, 0.0)}) is None
    with pytest.raises(ValueError):
        GeoPoint(100.0, 0.0)


def test_old_catalog_gets_gps_on_reingest_without_rehashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Каталог прежней схемы: у записей нет gps (миграция дописывает null), версия чтения
    0 — повторный импорт перечитывает заголовок, но не хэширует файл заново."""
    from photoranker import ingest

    with_gps(tmp_path / "shoot" / "a.jpg", 55.7963, 49.1088)
    write_jpeg(tmp_path / "shoot" / "b.jpg", real_rgb("astronaut"), taken=datetime(2026, 10, 7, 12))
    path = tmp_path / "lib.db"
    seed = tmp_path / "imported.db"
    with Catalog(seed) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
    # Создать настоящую схему 6 и перенести в неё кадры тестовой съёмки.
    with sqlite3.connect(path) as conn:
        for script in _MIGRATIONS[:6]:
            conn.executescript(script)
        conn.execute("ATTACH DATABASE ? AS seed", (str(seed),))
        for table in ("shoots", "photos", "photo_locations"):
            columns = ", ".join(r[1] for r in conn.execute(f"PRAGMA main.table_info({table})"))
            conn.execute(f"INSERT INTO main.{table} ({columns}) SELECT {columns} FROM seed.{table}")
        conn.execute(
            "UPDATE photos SET header_version = 0, capture = json_remove(capture, '$.gps')"
        )
        conn.execute("PRAGMA user_version = 6")
    hashed: list[Path] = []
    real = ingest.content_id
    monkeypatch.setattr(ingest, "content_id", lambda p: hashed.append(p) or real(p))
    with Catalog(path) as catalog:  # миграция 7: gps → null
        records = {r.id: r for _, r in catalog.shoot_photos(shoot.id)}
        assert all(r.capture.gps is None for r in records.values())
        rev = catalog.revision(shoot.id)
        _, report = ingest_directory(catalog, tmp_path / "shoot", "s")
        assert report.reread == 2 and report.added == 0 and hashed == []
        records = {r.id: r for _, r in catalog.shoot_photos(shoot.id)}
        gps = [r.capture.gps for r in records.values() if r.capture.gps is not None]
        assert len(gps) == 1 and gps[0].lat == pytest.approx(55.7963, abs=1e-5)
        assert catalog.revision(shoot.id) > rev  # манифест увидит координаты
        assert catalog.stale_headers(HEADER_VERSION) == []
        _, again = ingest_directory(catalog, tmp_path / "shoot", "s")
        assert again.reread == 0


def test_groups_job_rereads_uploaded_headers(tmp_path: Path) -> None:
    from photoranker.pipeline.sandbox import Sandbox
    from photoranker.server.regroup import refresh_headers

    with_gps(tmp_path / "shoot" / "a.jpg", 59.9343, 30.3351)
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        catalog.update_captures(
            [
                (r.id, r.capture.__class__(None, r.capture.time_source, r.capture.camera))
                for _, r in catalog.shoot_photos(shoot.id)
            ],
            0,
        )
        sandbox = Sandbox(max_memory=4 << 30)
        try:
            assert refresh_headers(catalog, sandbox) == 1
        finally:
            sandbox.close()
        ((_, rec),) = catalog.shoot_photos(shoot.id)
        assert rec.capture.gps is not None and rec.capture.gps.lat == pytest.approx(
            59.9343, abs=1e-5
        )
        assert catalog.stale_headers(HEADER_VERSION) == []
