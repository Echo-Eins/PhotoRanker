"""Каталог: SQLite в режиме WAL.

Пишет только главный процесс (один писатель, без блокировок между процессами);
рабочие процессы открывают каталог только для чтения, чтобы брать готовые
результаты предыдущих стадий.

Результаты стадий (артефакты) адресуются тройкой (область, роль, отпечаток).
Отпечаток зависит от реализации, версии, параметров стадии, структуры её результата
и отпечатков стадий, от которых она зависит. Поэтому смена параметров одной стадии
делает недействительными только её результаты и результаты зависящих от неё стадий.
"""

import sqlite3
import uuid
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from photoranker.domain.geometry import Size
from photoranker.domain.photo import (
    CaptureInfo,
    ImageFormat,
    Orientation,
    PhotoId,
    PhotoLocation,
    PhotoRecord,
    Shoot,
    ShootId,
)
from photoranker.storage.codec import Encoded, decode, encode

_MIGRATIONS: tuple[str, ...] = (
    # 1: исходная схема
    """
    CREATE TABLE shoots (
        id          TEXT PRIMARY KEY,
        name        TEXT NOT NULL UNIQUE,
        root        TEXT NOT NULL,
        created_at  TEXT NOT NULL
    ) STRICT;

    CREATE TABLE photos (
        id              TEXT PRIMARY KEY,
        format          TEXT NOT NULL,
        byte_size       INTEGER NOT NULL,
        stored_width    INTEGER NOT NULL,
        stored_height   INTEGER NOT NULL,
        orientation     INTEGER NOT NULL,
        capture_sort    REAL,              -- секунды по часам камеры, для сортировки
        capture         TEXT NOT NULL      -- CaptureInfo, JSON кодека
    ) STRICT;

    CREATE TABLE photo_locations (
        shoot_id    TEXT NOT NULL REFERENCES shoots(id) ON DELETE CASCADE,
        rel_path    TEXT NOT NULL,
        photo_id    TEXT NOT NULL REFERENCES photos(id),
        byte_size   INTEGER NOT NULL,
        mtime_ns    INTEGER NOT NULL,
        PRIMARY KEY (shoot_id, rel_path)
    ) STRICT;
    CREATE INDEX photo_locations_by_photo ON photo_locations(photo_id);

    CREATE TABLE artifacts (
        scope           TEXT NOT NULL,     -- 'photo:<id>' или 'shoot:<id>'
        role            TEXT NOT NULL,
        fingerprint     TEXT NOT NULL,
        implementation  TEXT NOT NULL,
        status          TEXT NOT NULL CHECK (status IN ('ok', 'error')),
        body            TEXT,
        arrays          BLOB,
        error           TEXT,
        elapsed_s       REAL NOT NULL,
        created_at      TEXT NOT NULL,
        PRIMARY KEY (scope, role, fingerprint),
        CHECK ((status = 'ok' AND body IS NOT NULL AND error IS NULL)
            OR (status = 'error' AND body IS NULL AND arrays IS NULL AND error IS NOT NULL))
    ) STRICT;

    CREATE TABLE runs (
        id              INTEGER PRIMARY KEY,
        shoot_id        TEXT NOT NULL REFERENCES shoots(id) ON DELETE CASCADE,
        started_at      TEXT NOT NULL,
        finished_at     TEXT,
        status          TEXT NOT NULL
                        CHECK (status IN ('running', 'done', 'failed', 'interrupted')),
        pipeline        TEXT NOT NULL,     -- роли, реализации, параметры, отпечатки
        code_version    TEXT NOT NULL,
        stats           TEXT
    ) STRICT;
    """,
)

SCHEMA_VERSION = len(_MIGRATIONS)


def photo_scope(photo: PhotoId) -> str:
    return f"photo:{photo}"


def shoot_scope(shoot: ShootId) -> str:
    return f"shoot:{shoot}"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _capture_sort_key(capture: CaptureInfo) -> float | None:
    """Время по часам камеры в секундах; пояс отбрасывается, чтобы кадры одной съёмки
    с поясом и без него сортировались одинаково."""
    if capture.captured_at is None:
        return None
    return capture.captured_at.replace(tzinfo=UTC).timestamp()


@dataclass(frozen=True, slots=True)
class StoredArtifact:
    scope: str
    role: str
    fingerprint: str
    implementation: str
    status: Literal["ok", "error"]
    payload: Encoded | None  # есть у status == "ok"
    error: str | None  # есть у status == "error"
    elapsed_s: float


class SchemaMismatchError(RuntimeError):
    pass


class Catalog:
    def __init__(self, path: Path, *, readonly: bool = False) -> None:
        self.path = path
        self.readonly = readonly
        if readonly:
            self._conn = sqlite3.connect(
                f"{path.resolve().as_uri()}?mode=ro",
                uri=True,
                autocommit=True,
                check_same_thread=False,
            )
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(path, autocommit=True, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 10000")
        if readonly:
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if version != SCHEMA_VERSION:
                raise SchemaMismatchError(
                    f"схема каталога {version}, программа ожидает {SCHEMA_VERSION}"
                )
        else:
            self._migrate()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Catalog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    def _migrate(self) -> None:
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise SchemaMismatchError(
                f"каталог создан более новой версией программы (схема {version} > {SCHEMA_VERSION})"
            )
        for number in range(version, SCHEMA_VERSION):
            script = (
                f"BEGIN IMMEDIATE;\n{_MIGRATIONS[number]}\n"
                f"PRAGMA user_version = {number + 1};\nCOMMIT;"
            )
            try:
                self._conn.executescript(script)
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    # --- съёмки -----------------------------------------------------------------

    def create_shoot(self, name: str, root: Path) -> Shoot:
        shoot = Shoot(ShootId(uuid.uuid4().hex), name, root, datetime.now(UTC))
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO shoots (id, name, root, created_at) VALUES (?, ?, ?, ?)",
                (shoot.id, shoot.name, str(shoot.root), shoot.created_at.isoformat()),
            )
        return shoot

    def shoot_by_name(self, name: str) -> Shoot | None:
        row = self._conn.execute("SELECT * FROM shoots WHERE name = ?", (name,)).fetchone()
        return None if row is None else self._shoot(row)

    def shoots(self) -> list[Shoot]:
        rows = self._conn.execute("SELECT * FROM shoots ORDER BY created_at").fetchall()
        return [self._shoot(r) for r in rows]

    @staticmethod
    def _shoot(row: sqlite3.Row) -> Shoot:
        return Shoot(
            ShootId(row["id"]),
            row["name"],
            Path(row["root"]),
            datetime.fromisoformat(row["created_at"]),
        )

    # --- фотографии и их расположение ------------------------------------------

    def put_photos(self, items: Iterable[tuple[PhotoRecord, PhotoLocation]]) -> None:
        """Добавить или обновить фотографии вместе с их расположением, одной транзакцией."""
        with self.transaction() as conn:
            for record, loc in items:
                if loc.photo != record.id:
                    raise ValueError("расположение относится к другой фотографии")
                conn.execute(
                    """
                    INSERT INTO photos (id, format, byte_size, stored_width, stored_height,
                                        orientation, capture_sort, capture)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (id) DO UPDATE SET
                        format = excluded.format, byte_size = excluded.byte_size,
                        stored_width = excluded.stored_width,
                        stored_height = excluded.stored_height,
                        orientation = excluded.orientation,
                        capture_sort = excluded.capture_sort, capture = excluded.capture
                    """,
                    (
                        record.id,
                        record.format.value,
                        record.byte_size,
                        record.stored_size.width,
                        record.stored_size.height,
                        int(record.orientation),
                        _capture_sort_key(record.capture),
                        encode(record.capture).body,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO photo_locations (shoot_id, rel_path, photo_id, byte_size, mtime_ns)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT (shoot_id, rel_path) DO UPDATE SET
                        photo_id = excluded.photo_id, byte_size = excluded.byte_size,
                        mtime_ns = excluded.mtime_ns
                    """,
                    (loc.shoot, loc.rel_path, loc.photo, loc.byte_size, loc.mtime_ns),
                )

    def remove_locations(self, shoot: ShootId, rel_paths: Sequence[str]) -> None:
        with self.transaction() as conn:
            conn.executemany(
                "DELETE FROM photo_locations WHERE shoot_id = ? AND rel_path = ?",
                [(shoot, p) for p in rel_paths],
            )

    def locations(self, shoot: ShootId) -> list[PhotoLocation]:
        rows = self._conn.execute(
            "SELECT * FROM photo_locations WHERE shoot_id = ? ORDER BY rel_path", (shoot,)
        ).fetchall()
        return [self._location(r) for r in rows]

    def photo(self, photo: PhotoId) -> PhotoRecord | None:
        row = self._conn.execute("SELECT * FROM photos WHERE id = ?", (photo,)).fetchone()
        return None if row is None else self._photo(row)

    def shoot_photos(self, shoot: ShootId) -> list[tuple[PhotoLocation, PhotoRecord]]:
        """Фотографии съёмки по времени съёмки (без времени — в конце), затем по пути.
        Файл, лежащий в съёмке под двумя путями, возвращается один раз — по первому пути."""
        rows = self._conn.execute(
            """
            SELECT l.shoot_id, l.rel_path, l.photo_id, l.byte_size AS loc_byte_size, l.mtime_ns,
                   p.*
            FROM photo_locations AS l JOIN photos AS p ON p.id = l.photo_id
            WHERE l.shoot_id = ?
            ORDER BY p.capture_sort IS NULL, p.capture_sort, l.rel_path
            """,
            (shoot,),
        ).fetchall()
        seen: set[str] = set()
        out = []
        for r in rows:
            if r["photo_id"] in seen:
                continue
            seen.add(r["photo_id"])
            loc = PhotoLocation(
                ShootId(r["shoot_id"]),
                r["rel_path"],
                PhotoId(r["photo_id"]),
                r["loc_byte_size"],
                r["mtime_ns"],
            )
            out.append((loc, self._photo(r)))
        return out

    @staticmethod
    def _location(row: sqlite3.Row) -> PhotoLocation:
        return PhotoLocation(
            ShootId(row["shoot_id"]),
            row["rel_path"],
            PhotoId(row["photo_id"]),
            row["byte_size"],
            row["mtime_ns"],
        )

    @staticmethod
    def _photo(row: sqlite3.Row) -> PhotoRecord:
        return PhotoRecord(
            id=PhotoId(row["id"]),
            format=ImageFormat(row["format"]),
            byte_size=row["byte_size"],
            stored_size=Size(row["stored_width"], row["stored_height"]),
            orientation=Orientation(row["orientation"]),
            capture=decode(CaptureInfo, Encoded(row["capture"], None)),
        )

    # --- артефакты ---------------------------------------------------------------

    def artifact(self, scope: str, role: str, fingerprint: str) -> StoredArtifact | None:
        row = self._conn.execute(
            "SELECT * FROM artifacts WHERE scope = ? AND role = ? AND fingerprint = ?",
            (scope, role, fingerprint),
        ).fetchone()
        if row is None:
            return None
        payload = None if row["status"] != "ok" else Encoded(row["body"], row["arrays"])
        return StoredArtifact(
            row["scope"],
            row["role"],
            row["fingerprint"],
            row["implementation"],
            row["status"],
            payload,
            row["error"],
            row["elapsed_s"],
        )

    def artifact_statuses(
        self, role: str, fingerprint: str, scopes: Sequence[str]
    ) -> dict[str, Literal["ok", "error"]]:
        """Какие из областей уже имеют результат роли с этим отпечатком и с каким статусом."""
        out: dict[str, Literal["ok", "error"]] = {}
        chunk = 500  # ограничение на число параметров запроса
        for i in range(0, len(scopes), chunk):
            part = scopes[i : i + chunk]
            marks = ",".join("?" * len(part))
            rows = self._conn.execute(
                f"SELECT scope, status FROM artifacts "
                f"WHERE role = ? AND fingerprint = ? AND scope IN ({marks})",
                (role, fingerprint, *part),
            ).fetchall()
            out.update({r["scope"]: r["status"] for r in rows})
        return out

    def put_artifacts(self, items: Iterable[StoredArtifact]) -> None:
        with self.transaction() as conn:
            for a in items:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO artifacts
                        (scope, role, fingerprint, implementation, status, body, arrays, error,
                         elapsed_s, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        a.scope,
                        a.role,
                        a.fingerprint,
                        a.implementation,
                        a.status,
                        None if a.payload is None else a.payload.body,
                        None if a.payload is None else a.payload.arrays,
                        a.error,
                        a.elapsed_s,
                        _now(),
                    ),
                )

    # --- запуски -----------------------------------------------------------------

    def start_run(self, shoot: ShootId, pipeline_json: str, code_version: str) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO runs (shoot_id, started_at, status, pipeline, code_version) "
                "VALUES (?, ?, 'running', ?, ?)",
                (shoot, _now(), pipeline_json, code_version),
            )
        assert cur.lastrowid is not None
        return cur.lastrowid

    def finish_run(
        self, run_id: int, status: Literal["done", "failed", "interrupted"], stats_json: str
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE runs SET finished_at = ?, status = ?, stats = ? WHERE id = ?",
                (_now(), status, stats_json, run_id),
            )
