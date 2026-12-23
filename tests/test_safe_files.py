"""Экспорт не меняет чужие файлы, даже при ссылках и гонке за именем назначения."""

import os
from pathlib import Path

import pytest

from photoranker.ingest import content_id
from photoranker.storage import files
from photoranker.web.library import ExportFile, copy_selection


def test_copy_reports_changed_source_and_finishes_remaining_files(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    first, second = source / "1.jpg", source / "2.jpg"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    plan = [ExportFile(p, p.name, content_id(p)) for p in (first, second)]
    first.write_bytes(b"modified")
    dest = tmp_path / "out"
    report = copy_selection(plan, source, dest)
    assert report.changed == ["1.jpg"] and report.copied == 1
    assert not (dest / "1.jpg").exists()
    assert (dest / "2.jpg").read_bytes() == b"second"


def test_copy_preserves_bytes_time_and_conflicts(tmp_path: Path) -> None:
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"photo")
    os.utime(source, ns=(1234567890000000000, 1234567890000000000))
    target = tmp_path / "export"
    for outcome in ("copied", "same"):
        assert files.copy_verified(source, target, "sub/photo.jpg", content_id(source)) == outcome
    assert (target / "sub/photo.jpg").read_bytes() == b"photo"
    assert (target / "sub/photo.jpg").stat().st_mtime_ns == source.stat().st_mtime_ns
    (target / "sub/photo.jpg").write_bytes(b"other")
    assert files.copy_verified(source, target, "sub/photo.jpg", content_id(source)) == "conflict"
    assert (target / "sub/photo.jpg").read_bytes() == b"other"
    assert not list(target.rglob("*.part"))


@pytest.mark.skipif(os.name != "posix", reason="символьные ссылки без привилегий")
def test_existing_symlinks_cannot_redirect_export(tmp_path: Path) -> None:
    source = tmp_path / "source" / "photo.jpg"
    source.parent.mkdir()
    source.write_bytes(b"photo")
    target = tmp_path / "export"
    target.mkdir()
    victim = tmp_path / "valuable"
    victim.write_bytes(b"valuable")
    (target / ".photo.jpg.part").symlink_to(victim)
    result = copy_selection(
        [ExportFile(source, "photo.jpg", content_id(source))], source.parent, target
    )
    assert result.copied == 1 and victim.read_bytes() == b"valuable"
    assert not (target / "photo.jpg").is_symlink()
    (target / "other.jpg").symlink_to(victim)
    assert files.copy_verified(source, target, "other.jpg", content_id(source)) == "conflict"
    (target / "nested").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(OSError):
        files.copy_verified(source, target, "nested/valuable", content_id(source))
    assert victim.read_bytes() == b"valuable"


def test_concurrent_destination_is_never_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"photo")
    target = tmp_path / "export"
    publish = files._publish

    def racing(src: Path | str, dst: Path | str, fd: int | None) -> None:
        (target / "photo.jpg").write_bytes(b"another writer")
        publish(src, dst, fd)

    monkeypatch.setattr(files, "_publish", racing)
    assert files.copy_verified(source, target, "photo.jpg", content_id(source)) == "conflict"
    assert (target / "photo.jpg").read_bytes() == b"another writer"
    assert not list(target.glob("*.part"))


def test_changed_source_is_not_exported_as_the_selected_photo(tmp_path: Path) -> None:
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"original")
    expected = content_id(source)
    source.write_bytes(b"replacement")
    target = tmp_path / "export"
    with pytest.raises(ValueError, match="повторите импорт"):
        files.copy_verified(source, target, "photo.jpg", expected)
    assert not list(target.iterdir())


@pytest.mark.parametrize(
    "name", ["../photo.jpg", "/photo.jpg", "C:/photo.jpg", "x/../../p", "x\\p"]
)
def test_export_rejects_paths_outside_destination(tmp_path: Path, name: str) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"x")
    with pytest.raises(ValueError):
        files.copy_verified(source, tmp_path / "out", name, content_id(source))
