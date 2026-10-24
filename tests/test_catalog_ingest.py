import os
import shutil
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from photoranker.domain.photo import PhotoId
from photoranker.ingest import ShootRootMismatchError, content_id, ingest_directory
from photoranker.storage.catalog import (
    SCHEMA_VERSION,
    Catalog,
    SchemaMismatchError,
    StoredArtifact,
    photo_scope,
)
from photoranker.storage.codec import Encoded


@pytest.fixture
def catalog(tmp_path: Path) -> Catalog:
    return Catalog(tmp_path / "lib" / "library.db")


def test_schema_created_and_readonly_open(tmp_path: Path) -> None:
    path = tmp_path / "library.db"
    Catalog(path).close()
    with Catalog(path, readonly=True) as ro:
        assert ro._conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        with pytest.raises(sqlite3.OperationalError):
            ro.create_shoot("x", tmp_path)


def test_newer_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "library.db"
    Catalog(path).close()
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(SchemaMismatchError):
        Catalog(path)


def test_ingest_scan_dedupe_and_incremental(
    catalog: Catalog, photo_factory: Callable[..., Path]
) -> None:
    a = photo_factory("a.jpg", "astronaut", taken=datetime(2026, 10, 6, 12, 0, 2))
    photo_factory("b.jpg", "coffee", taken=datetime(2026, 10, 6, 12, 0, 1))
    c = photo_factory("sub/c.JPEG", "chelsea")  # без EXIF: время возьмётся из mtime
    c_time = datetime(2026, 10, 6, 13, 0, 0).timestamp()
    os.utime(c, (c_time, c_time))
    root = a.parent
    shutil.copy(a, root / "sub" / "a_copy.jpg")  # то же содержимое под другим путём
    photo_factory(".hidden/x.jpg", "rocket")
    (root / "notes.txt").write_text("не фото")
    (root / "broken.jpg").write_bytes(b"\xff\xd8 broken")

    shoot, report = ingest_directory(catalog, root, "s1")
    assert report.added == 4 and report.unchanged == 0
    assert [rel for rel, _ in report.failed] == ["broken.jpg"]
    photos = catalog.shoot_photos(shoot.id)
    # Копия — та же фотография: в списке съёмки она одна, анализ не повторится.
    assert [loc.rel_path for loc, _ in photos] == ["b.jpg", "a.jpg", "sub/c.JPEG"]
    assert photos[1][1].id == content_id(root / "sub" / "a_copy.jpg")

    _, again = ingest_directory(catalog, root, "s1")
    assert (again.added, again.unchanged, again.removed) == (0, 4, 0)

    os.remove(root / "b.jpg")
    # Тот же путь, другое содержимое и время съёмки.
    photo_factory("a.jpg", "camera", taken=datetime(2026, 10, 6, 14, 0, 0))
    _, third = ingest_directory(catalog, root, "s1")
    assert (third.added, third.removed) == (1, 1)
    assert [loc.rel_path for loc, _ in catalog.shoot_photos(shoot.id)] == [
        "sub/a_copy.jpg",
        "sub/c.JPEG",
        "a.jpg",
    ]


def test_shoot_name_bound_to_folder(
    catalog: Catalog, photo_factory: Callable[..., Path], tmp_path: Path
) -> None:
    root = photo_factory("a.jpg").parent
    ingest_directory(catalog, root, "s")
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ShootRootMismatchError):
        ingest_directory(catalog, other, "s")


def test_unreadable_scan_keeps_photos_decisions_and_revision(
    catalog: Catalog, photo_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from photoranker.domain.decisions import Choice, Decision

    source = photo_factory("sub/a.jpg")
    shoot, _ = ingest_directory(catalog, source.parent.parent, "s")
    photo = catalog.locations(shoot.id)[0].photo
    decision = Decision(Choice.KEEP, 5)
    catalog.set_decisions(shoot.id, [(photo, decision)])
    revision = catalog.revision(shoot.id)
    walk = os.walk

    def denied(root: Path, *, onerror: Callable[[OSError], None]) -> object:
        onerror(PermissionError(13, "отказано в доступе", str(source.parent)))
        return walk(root)

    monkeypatch.setattr(os, "walk", denied)
    with pytest.raises(PermissionError):
        ingest_directory(catalog, source.parent.parent, "s")
    assert len(catalog.locations(shoot.id)) == 1
    assert catalog.decisions(shoot.id) == {photo: decision}
    assert catalog.revision(shoot.id) == revision


def test_filesystem_service_folders_are_not_walked(
    catalog: Catalog, photo_factory: Callable[..., Path]
) -> None:
    """Корень диска: lost+found (ext4, читает только root), System Volume Information и
    $RECYCLE.BIN (NTFS) — не кадры, и обычному пользователю они нечитаемы: импорт корня
    внешнего диска падал на них с PermissionError."""
    source = photo_factory("DCIM/a.jpg")
    root = source.parent.parent
    photo_factory("System Volume Information/b.jpg")
    photo_factory("$RECYCLE.BIN/c.jpg")
    locked = root / "lost+found"
    locked.mkdir()
    locked.chmod(0)
    try:
        shoot, report = ingest_directory(catalog, root, "disk")
    finally:
        locked.chmod(0o755)
    assert [loc.rel_path for loc in catalog.locations(shoot.id)] == ["DCIM/a.jpg"]
    assert report.failed == []


def test_cli_names_an_unreadable_folder_instead_of_a_traceback(
    tmp_path: Path,
    photo_factory: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from photoranker import cli

    source = photo_factory("sub/a.jpg")
    walk = os.walk

    def denied(root: Path, *, onerror: Callable[[OSError], None]) -> object:
        onerror(PermissionError(13, "отказано в доступе", str(source.parent)))
        return walk(root)

    monkeypatch.setattr(os, "walk", denied)
    library = tmp_path / "lib.db"
    assert cli.main(["--library", str(library), "ingest", str(source.parent.parent)]) == 1
    err = capsys.readouterr().err
    assert "не читается" in err and str(source.parent) in err


def test_source_changed_while_hashing_is_not_registered(
    catalog: Catalog, photo_factory: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from photoranker import ingest

    source = photo_factory("a.jpg")
    original = ingest.content_id

    def change(path: Path) -> PhotoId:
        hashed = original(path)
        path.write_bytes(path.read_bytes() + b"changed")
        return hashed

    monkeypatch.setattr(ingest, "content_id", change)
    shoot, report = ingest_directory(catalog, source.parent, "s")
    assert not catalog.locations(shoot.id)
    assert len(report.failed) == 1 and "изменился" in report.failed[0][1]


def test_artifacts_store_ok_and_error(catalog: Catalog) -> None:
    scope = photo_scope(PhotoId("0" * 32))
    ok = StoredArtifact(scope, "r", "fp1", "impl", "ok", Encoded("{}", b"blob"), None, 0.1)
    err = StoredArtifact(scope, "r", "fp2", "impl", "error", None, "ValueError: x", 0.2)
    catalog.put_artifacts([ok, err])
    got_ok, got_err = catalog.artifact(scope, "r", "fp1"), catalog.artifact(scope, "r", "fp2")
    assert got_ok is not None and got_err is not None
    assert got_ok.created_at and got_err.created_at  # время записи — для кэшей интерфейса
    assert replace(got_ok, created_at=None) == ok and replace(got_err, created_at=None) == err
    assert catalog.artifact(scope, "r", "fp3") is None
    assert catalog.artifact_statuses("r", "fp1", [scope, "photo:other"]) == {scope: "ok"}
    with pytest.raises(sqlite3.IntegrityError):  # ошибка не может нести результат
        catalog.put_artifacts(
            [StoredArtifact(scope, "r", "fp4", "i", "error", Encoded("{}", None), "e", 0)]
        )


def test_cancelled_scan_does_not_mutate_catalog(catalog: Catalog, tmp_path: Path) -> None:
    from tests.conftest import real_rgb, write_jpeg

    root = tmp_path / "photos"
    write_jpeg(root / "a.jpg", real_rgb("astronaut"))
    shoot, _ = ingest_directory(catalog, root)
    revision = catalog.revision(shoot.id)

    def stop() -> None:
        raise InterruptedError("shutdown")

    with pytest.raises(InterruptedError, match="shutdown"):
        ingest_directory(catalog, root, check=stop)
    assert catalog.revision(shoot.id) == revision
    assert len(catalog.locations(shoot.id)) == 1
