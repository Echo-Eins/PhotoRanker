"""Переносимая копия библиотеки с проверкой загруженных оригиналов."""

import hashlib
import json
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from photoranker.server.datadir import DataDir
from photoranker.storage.catalog import Catalog
from photoranker.storage.files import copy_verified
from photoranker.storage.objects import object_relative


@contextmanager
def _new_directory(target: Path) -> Iterator[Path]:
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"папка назначения уже существует: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "library"
        stage.mkdir(mode=0o700)
        yield stage
        stage.rename(target)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _copy_objects(snapshot: Path, source: Path, dest: Path) -> None:
    with closing(sqlite3.connect(snapshot.resolve().as_uri() + "?immutable=1", uri=True)) as db:
        if (
            db.execute("PRAGMA integrity_check").fetchone() != ("ok",)
            or db.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise ValueError("нарушена целостность каталога")
        for (pid,) in db.execute("SELECT id FROM objects"):
            rel = object_relative(pid)
            copy_verified(source / rel, dest, rel, pid)


def portable_backup(data: DataDir, target: Path) -> None:
    with _new_directory(target) as stage:
        snapshot = stage / "library.db"
        with Catalog(data.catalog, backup_dir=data.backups) as catalog:
            catalog.backup(snapshot)
        _copy_objects(snapshot, data.objects, stage / "objects")
        hashes = {"library.db": _digest(snapshot)}
        if any((data.tls / f).exists() for f in ("cert.pem", "key.pem")):
            (stage / "tls").mkdir(mode=0o700)
            for name in ("cert.pem", "key.pem"):
                rel = "tls/" + name
                shutil.copyfile(data.tls / name, stage / rel)
                (stage / rel).chmod(0o600)
                hashes[rel] = _digest(stage / rel)
        (stage / "backup.json").write_text(json.dumps({"format": 1, "sha256": hashes}))


def restore_backup(source: Path, target: Path) -> None:
    manifest = json.loads((source / "backup.json").read_text())
    hashes = manifest.get("sha256") if isinstance(manifest, dict) else None
    if (
        not isinstance(hashes, dict)
        or manifest.get("format") != 1
        or set(hashes)
        not in (
            {"library.db"},
            {"library.db", "tls/cert.pem", "tls/key.pem"},
        )
    ):
        raise ValueError("неизвестный формат резервной копии")
    with _new_directory(target) as stage:
        for name, digest in hashes.items():
            path = stage / name
            path.parent.mkdir(mode=0o700, exist_ok=True)
            shutil.copyfile(source / name, path)
            path.chmod(0o600)
            if _digest(path) != digest:
                raise ValueError(f"повреждена резервная копия: {name}")
        snapshot = stage / "library.db"
        _copy_objects(snapshot, source / "objects", stage / "objects")
        with Catalog(snapshot) as catalog, catalog.transaction() as conn:
            conn.execute(
                "UPDATE shoots SET root=? WHERE kind='upload'", (str(target.resolve() / "objects"),)
            )
            conn.execute("DELETE FROM object_parts")
            conn.execute("UPDATE batches SET state='aborted' WHERE state='open'")
            conn.execute(
                "UPDATE jobs SET state='cancelled', finished_at=CURRENT_TIMESTAMP"
                " WHERE state IN ('queued','running')"
            )
