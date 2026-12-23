"""Каталог: SQLite в режиме WAL.

Пишет главный процесс: импорт, анализ, решения отбора из веб-интерфейса — короткими
транзакциями, одновременных писателей разводит busy_timeout. Рабочие процессы анализа
открывают каталог только для чтения, чтобы брать готовые результаты предыдущих стадий.

Результаты стадий (артефакты) адресуются тройкой (область, роль, отпечаток).
Отпечаток зависит от реализации, версии, параметров стадии, структуры её результата
и отпечатков стадий, от которых она зависит. Поэтому смена параметров одной стадии
делает недействительными только её результаты и результаты зависящих от неё стадий.
"""

import functools
import hashlib
import json
import os
import sqlite3
import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from photoranker.domain.decisions import (
    UNDECIDED,
    Choice,
    ColorLabel,
    Decision,
    Disagreement,
    Feedback,
)
from photoranker.domain.edits import Edit, EditOp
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
    ShootKind,
)
from photoranker.domain.ranking import VlmChoice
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
    # 2: решения отбора; принадлежат файлу в съёмке и исчезают вместе с ним
    """
    CREATE TABLE decisions (
        shoot_id    TEXT NOT NULL,
        rel_path    TEXT NOT NULL,
        flag        TEXT NOT NULL CHECK (flag IN ('none', 'pick', 'reject')),
        rating      INTEGER NOT NULL CHECK (rating BETWEEN 0 AND 5),
        updated_at  TEXT NOT NULL,
        PRIMARY KEY (shoot_id, rel_path),
        FOREIGN KEY (shoot_id, rel_path)
            REFERENCES photo_locations(shoot_id, rel_path) ON DELETE CASCADE
    ) STRICT;
    """,
    # 3: подпись входов результата уровня съёмки — какие кадры и какие их результаты в него
    # вошли; отпечаток конвейера о составе съёмки не знает
    """
    ALTER TABLE artifacts ADD COLUMN inputs TEXT;
    """,
    # 4: сервер (docs/SERVER.md, раздел 3): вид и ревизия съёмки, журнал ревизий, устройства,
    # сопряжение, объекты и пакеты загрузки, файлы снимков у клиентов, задания, группы;
    # решения — по кадру, а не по пути (побайтные копии — один кадр)
    """
    ALTER TABLE shoots ADD COLUMN kind TEXT NOT NULL DEFAULT 'path'
        CHECK (kind IN ('path', 'upload'));
    ALTER TABLE shoots ADD COLUMN revision INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE shoots ADD COLUMN device_id TEXT;
    ALTER TABLE shoots ADD COLUMN preset TEXT;

    CREATE TABLE settings (
        key     TEXT PRIMARY KEY,
        value   TEXT NOT NULL
    ) STRICT;

    CREATE TABLE changes (
        shoot_id    TEXT NOT NULL REFERENCES shoots(id) ON DELETE CASCADE,
        entity      TEXT NOT NULL CHECK (entity IN ('photo', 'group')),
        entity_id   TEXT NOT NULL,
        revision    INTEGER NOT NULL,      -- последняя ревизия, в которой сущность менялась
        deleted     INTEGER NOT NULL DEFAULT 0 CHECK (deleted IN (0, 1)),
        PRIMARY KEY (shoot_id, entity, entity_id)
    ) STRICT;
    CREATE INDEX changes_by_revision ON changes(shoot_id, revision);

    CREATE TABLE devices (
        id              TEXT PRIMARY KEY,
        name            TEXT NOT NULL,
        kind            TEXT NOT NULL CHECK (kind IN ('app', 'browser')),
        token_sha256    TEXT NOT NULL UNIQUE,
        created_at      TEXT NOT NULL,
        last_seen_at    TEXT,
        revoked_at      TEXT
    ) STRICT;

    CREATE TABLE pairings (
        id              INTEGER PRIMARY KEY,
        code_sha256     TEXT NOT NULL,
        created_at      TEXT NOT NULL,
        expires_at      TEXT NOT NULL,
        attempts        INTEGER NOT NULL DEFAULT 0,
        used_at         TEXT
    ) STRICT;
    CREATE TABLE pairing_failures (
        at  TEXT NOT NULL
    ) STRICT;

    CREATE TABLE objects (
        id          TEXT PRIMARY KEY,      -- BLAKE2b-128 содержимого = photo_id
        byte_size   INTEGER NOT NULL,
        created_at  TEXT NOT NULL,
        device_id   TEXT
    ) STRICT;
    CREATE TABLE object_parts (
        id              TEXT PRIMARY KEY,
        declared_size   INTEGER NOT NULL,
        received        INTEGER NOT NULL,
        updated_at      TEXT NOT NULL
    ) STRICT;

    CREATE TABLE batches (
        id              TEXT PRIMARY KEY,
        shoot_id        TEXT NOT NULL REFERENCES shoots(id) ON DELETE CASCADE,
        device_id       TEXT,
        state           TEXT NOT NULL CHECK (state IN ('open', 'committed', 'aborted')),
        created_at      TEXT NOT NULL,
        committed_at    TEXT
    ) STRICT;
    CREATE TABLE batch_files (
        batch_id        TEXT NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
        client_path     TEXT NOT NULL,
        byte_size       INTEGER NOT NULL,
        mtime           TEXT,
        content_id      TEXT NOT NULL,     -- хэш самого файла
        photo_id        TEXT NOT NULL,     -- кадр, к которому файл относится (у raw — хэш primary)
        role            TEXT NOT NULL CHECK (role IN ('primary', 'raw', 'copy')),
        PRIMARY KEY (batch_id, client_path)
    ) STRICT;
    CREATE INDEX batch_files_by_content ON batch_files(content_id);

    CREATE TABLE client_files (
        shoot_id        TEXT NOT NULL REFERENCES shoots(id) ON DELETE CASCADE,
        device_id       TEXT NOT NULL,
        client_path     TEXT NOT NULL,
        photo_id        TEXT NOT NULL,
        content_id      TEXT NOT NULL,
        role            TEXT NOT NULL CHECK (role IN ('primary', 'raw', 'copy')),
        byte_size       INTEGER NOT NULL,
        mtime           TEXT,
        PRIMARY KEY (shoot_id, device_id, client_path)
    ) STRICT;
    CREATE INDEX client_files_by_photo ON client_files(shoot_id, photo_id);

    CREATE TABLE jobs (
        id                  INTEGER PRIMARY KEY,
        kind                TEXT NOT NULL,
        shoot_id            TEXT REFERENCES shoots(id) ON DELETE CASCADE,
        params              TEXT NOT NULL,
        state               TEXT NOT NULL
                            CHECK (state IN ('queued', 'running', 'done', 'failed', 'cancelled')),
        done                INTEGER NOT NULL DEFAULT 0,
        total               INTEGER NOT NULL DEFAULT 0,
        message             TEXT NOT NULL DEFAULT '',
        result              TEXT,
        error               TEXT,
        cancel_requested    INTEGER NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0, 1)),
        device_id           TEXT,
        created_at          TEXT NOT NULL,
        started_at          TEXT,
        finished_at         TEXT
    ) STRICT;
    CREATE INDEX jobs_by_state ON jobs(state, id);

    CREATE TABLE groups (
        id          TEXT PRIMARY KEY,      -- префикс вида + постоянная часть: ser_…, evt_…
        shoot_id    TEXT REFERENCES shoots(id) ON DELETE CASCADE,  -- NULL — группа библиотеки
        kind        TEXT NOT NULL,
        name        TEXT NOT NULL,
        name_source TEXT NOT NULL CHECK (name_source IN ('auto', 'user')),
        parent      TEXT,
        extra       TEXT,                  -- поля вида (geo, rule, …), JSON
        created_at  TEXT NOT NULL,
        deleted_at  TEXT
    ) STRICT;
    CREATE INDEX groups_by_shoot ON groups(shoot_id, kind);
    CREATE TABLE group_members (
        group_id    TEXT NOT NULL REFERENCES groups(id) ON DELETE CASCADE,
        photo_id    TEXT NOT NULL,
        position    INTEGER,
        PRIMARY KEY (group_id, photo_id)
    ) STRICT;
    CREATE INDEX group_members_by_photo ON group_members(photo_id);

    CREATE TABLE keywords (
        shoot_id    TEXT NOT NULL REFERENCES shoots(id) ON DELETE CASCADE,
        photo_id    TEXT NOT NULL,
        keyword     TEXT NOT NULL,
        PRIMARY KEY (shoot_id, photo_id, keyword)
    ) STRICT;

    CREATE TABLE decisions_by_photo (
        shoot_id    TEXT NOT NULL REFERENCES shoots(id) ON DELETE CASCADE,
        photo_id    TEXT NOT NULL,
        choice      TEXT CHECK (choice IN ('best', 'keep', 'reject')),
        rating      INTEGER NOT NULL DEFAULT 0 CHECK (rating BETWEEN 0 AND 5),
        color       TEXT CHECK (color IN ('red', 'yellow', 'green', 'blue', 'purple')),
        device_id   TEXT,
        updated_at  TEXT NOT NULL,
        PRIMARY KEY (shoot_id, photo_id)
    ) STRICT;
    -- прежние решения — по файлу; у побайтных копий одного кадра берётся последнее
    INSERT INTO decisions_by_photo (shoot_id, photo_id, choice, rating, updated_at)
        SELECT d.shoot_id, l.photo_id,
               CASE d.flag WHEN 'pick' THEN 'keep' WHEN 'reject' THEN 'reject' END,
               d.rating, d.updated_at
        FROM decisions AS d
        JOIN photo_locations AS l ON l.shoot_id = d.shoot_id AND l.rel_path = d.rel_path
        WHERE true
        ORDER BY d.updated_at
    ON CONFLICT (shoot_id, photo_id) DO UPDATE SET
        choice = excluded.choice, rating = excluded.rating, updated_at = excluded.updated_at;
    DROP TABLE decisions;
    ALTER TABLE decisions_by_photo RENAME TO decisions;
    """,
    # 5: загрузка (docs/SERVER.md, раздел 6): вид объекта по первым байтам и ошибка его
    # импорта; какой объект загружается за файл (у RAW со встроенным превью — превью, а
    # кадр — хэш RAW); время последней активности пакета — по нему анализ перестаёт ждать
    # брошенный пакет, а очистка закрывает его
    """
    ALTER TABLE objects ADD COLUMN kind TEXT;
    ALTER TABLE objects ADD COLUMN error TEXT;
    ALTER TABLE batch_files ADD COLUMN object_id TEXT;
    ALTER TABLE batch_files ADD COLUMN object_size INTEGER;
    ALTER TABLE batches ADD COLUMN updated_at TEXT;
    CREATE INDEX batch_files_by_object ON batch_files(object_id);
    CREATE INDEX batches_by_state ON batches(state, shoot_id);
    """,
    # 6: группы Ф2 (docs/GROUPS.md, раздел 4): правки пользователя — связи между кадрами
    # (лицами), а не id групп; рёбра графа; версия чтения заголовка (GPS появился — старые
    # кадры перечитываются без хэширования); лица людей — кадр может быть в нескольких
    """
    CREATE TABLE group_edits (
        id          INTEGER PRIMARY KEY,
        scope       TEXT NOT NULL,         -- shoot:<id> или library
        kind        TEXT NOT NULL,
        op          TEXT NOT NULL CHECK (op IN ('together', 'apart', 'merge')),
        unit        TEXT NOT NULL,
        anchor      TEXT NOT NULL,
        created_at  TEXT NOT NULL,
        device_id   TEXT
    ) STRICT;
    CREATE INDEX group_edits_by_scope ON group_edits(scope, kind, created_at);

    CREATE TABLE edges (
        scope   TEXT NOT NULL,             -- shoot:<id> или library
        kind    TEXT NOT NULL,
        a       TEXT NOT NULL,
        b       TEXT NOT NULL,
        weight  REAL NOT NULL,
        PRIMARY KEY (scope, kind, a, b)
    ) STRICT;
    CREATE INDEX edges_by_a ON edges(a);
    CREATE INDEX edges_by_b ON edges(b);

    CREATE TABLE face_members (
        group_id    TEXT NOT NULL REFERENCES groups(id) ON DELETE CASCADE,
        photo_id    TEXT NOT NULL,
        face        INTEGER NOT NULL,
        PRIMARY KEY (group_id, photo_id, face)
    ) STRICT;
    CREATE INDEX face_members_by_photo ON face_members(photo_id);

    ALTER TABLE photos ADD COLUMN header_version INTEGER NOT NULL DEFAULT 0;
    """,
    # 7: GPS в данных съёмки (CaptureInfo.gps): у прежних записей его нет — null, а сами
    # координаты появятся, когда заголовок перечитают (header_version)
    """
    UPDATE photos SET capture = json_set(capture, '$.gps', json('null'));
    """,
    # 8: нехватка видеопамяти — временный сбой, а прежние версии записывали её ошибкой кадра,
    # и анализ больше его не считал. Такие записи удаляются: роль посчитается при следующем
    # анализе (сейчас временный сбой в каталог не пишется). Признаки — как у is_oom.
    """
    DELETE FROM artifacts
    WHERE status = 'error'
      AND (lower(error) LIKE '%out of memory%'
        OR lower(error) LIKE '%failed to allocate memory%'
        OR lower(error) LIKE '%alloc_failed%'
        OR lower(error) LIKE '%cudaerrormemoryallocation%');
    """,
    # 9: то же для неудачного создания дескриптора cuDNN (cudnnCreate) — тоже нехватка
    # видеопамяти; признак добавлен в is_oom после миграции 8
    """
    DELETE FROM artifacts
    WHERE status = 'error' AND lower(error) LIKE '%expr=cudnncreate(%';
    """,
    # 10: где посчитан результат (cpu или исполнитель видеокарты: dml:0, cuda:0) — у стадий с
    # двумя исполнениями (карта резкости, детектор лиц) место выбирает планировщик; и цены
    # стадий для планировщика (pipeline.scheduler): сколько стадия тратит на кадр на этой
    # машине — по прошлым анализам, с затуханием старых
    """
    ALTER TABLE artifacts ADD COLUMN device TEXT;

    CREATE TABLE stage_costs (
        host            TEXT NOT NULL,     -- отпечаток машины: процессор, потоки, видеокарта
        implementation  TEXT NOT NULL,
        version         INTEGER NOT NULL,
        device          TEXT NOT NULL,     -- cpu или исполнитель видеокарты
        frames          REAL NOT NULL,     -- вес цены: кадров за ней (с затуханием)
        seconds         REAL NOT NULL,     -- среднее время стадии на кадр
        megapixels      REAL NOT NULL,     -- средний размер кадра
        updated_at      TEXT NOT NULL,
        PRIMARY KEY (host, implementation, version, device)
    ) STRICT;
    """,
    # 11: несогласия фотографа с оценкой системы (domain.decisions.Disagreement): «этот кадр
    # лучше того, что система поставила выше» и «это не брак» — пары и метки калибровки по
    # обычному отбору, без отдельной разметки (docs/CALIBRATION.md, раздел 6а)
    """
    CREATE TABLE feedback (
        id          INTEGER PRIMARY KEY,
        shoot_id    TEXT NOT NULL REFERENCES shoots(id) ON DELETE CASCADE,
        kind        TEXT NOT NULL CHECK (kind IN ('prefer', 'not_reject')),
        photo_id    TEXT NOT NULL,      -- кадр, за который фотограф
        other_id    TEXT,               -- prefer: кадр, который система поставила выше
        model       TEXT NOT NULL,      -- версия оценки, с которой не согласились
        device_id   TEXT,
        created_at  TEXT NOT NULL
    ) STRICT;
    CREATE UNIQUE INDEX feedback_key
        ON feedback (shoot_id, kind, photo_id, coalesce(other_id, ''));
    """,
    # 12: выбор модели VLM среди равноценных (analysis.vlm, refine) — по составу кандидатов:
    # правка серии меняет состав, и прежний выбор к ней не прикладывается
    """
    CREATE TABLE vlm_choices (
        shoot_id    TEXT NOT NULL REFERENCES shoots(id) ON DELETE CASCADE,
        candidates  TEXT NOT NULL,      -- ключ состава (domain.ranking.candidates_key)
        model       TEXT NOT NULL,
        body        TEXT NOT NULL,      -- VlmChoice в JSON
        created_at  TEXT NOT NULL,
        PRIMARY KEY (shoot_id, candidates, model)
    ) STRICT;
    """,
    # 13: исчезнувшие оригиналы, выборки и журнал копирования.
    """
    CREATE TABLE unavailable (
        shoot_id TEXT NOT NULL REFERENCES shoots(id) ON DELETE CASCADE,
        photo_id TEXT NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
        rel_path TEXT NOT NULL,
        PRIMARY KEY (shoot_id, photo_id)
    ) STRICT;
    CREATE TABLE export_files (
        job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
        ordinal INTEGER NOT NULL,
        source TEXT NOT NULL, name TEXT NOT NULL, content TEXT, outcome TEXT,
        PRIMARY KEY (job_id, ordinal)
    ) STRICT;
    CREATE TABLE export_plans (
        job_id INTEGER PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
        roots TEXT NOT NULL, gone INTEGER NOT NULL
    ) STRICT;
    CREATE TABLE export_sets (
        id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, photos TEXT NOT NULL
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


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def capture_sort_key(capture: CaptureInfo) -> float | None:
    """Время по часам камеры в секундах; пояс отбрасывается, чтобы кадры одной съёмки
    с поясом и без него сортировались одинаково."""
    if capture.captured_at is None:
        return None
    return capture.captured_at.replace(tzinfo=UTC).timestamp()


@dataclass(frozen=True, slots=True)
class ArtifactStatus:
    """Статус результата без тела (сводки анализа)."""

    status: Literal["ok", "error"]
    error: str | None
    created_at: str


@dataclass(frozen=True, slots=True)
class Change:
    entity: Literal["photo", "group"]
    entity_id: str
    revision: int
    deleted: bool


def _chunks[T](items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


@dataclass(frozen=True, slots=True)
class StoredArtifact:
    scope: str
    role: str
    fingerprint: str
    implementation: str
    status: Literal["ok", "error"]
    payload: Encoded | None  # есть у status == "ok" (кроме выборок без тел)
    error: str | None  # есть у status == "error"
    elapsed_s: float
    created_at: str | None = None  # когда записан; у ещё не записанного — None
    inputs: str | None = None  # подпись входов (результаты уровня съёмки)
    device: str | None = (
        None  # где посчитан: cpu, dml:0, cuda:0; None — неизвестно (до миграции 10)
    )


@dataclass(frozen=True, slots=True)
class StageCostRow:
    """Цена стадии по прошлым анализам этой машины (таблица stage_costs)."""

    implementation: str
    version: int
    device: str
    frames: float
    seconds: float
    megapixels: float


class SchemaMismatchError(RuntimeError):
    pass


class MigrationError(RuntimeError):
    pass


class DecisionConflict(ValueError):
    """Поле решения изменено другим клиентом; вся пачка остаётся незаписанной."""


class DecodedCache:
    """Раскодированные результаты анализа по (каталог, кадр, роль, отпечаток) с меткой
    `created_at` записи: пока запись та же, второй раз её не раскодируют. Манифест съёмки в
    20 000 кадров во время анализа строится снова при каждой порции результатов — без кэша это
    раскодирование всех тел каждый раз (≈ 10 с), с кэшем — только новых. Предел — по памяти
    (раскодированное ≈ 1,5 размера в базе), давние вытесняются; записи только для чтения."""

    def __init__(self, budget_bytes: int) -> None:
        self.budget = budget_bytes
        self.used = 0
        self._items: OrderedDict[tuple[str, str, str, str], tuple[str, Any, int]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[str, str, str, str], created_at: str) -> Any | None:
        with self._lock:
            hit = self._items.get(key)
            if hit is None or hit[0] != created_at:
                return None
            self._items.move_to_end(key)
            return hit[1]

    def put(self, key: tuple[str, str, str, str], created_at: str, value: Any, size: int) -> None:
        if size > self.budget:
            return
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self.used -= old[2]
            self._items[key] = (created_at, value, size)
            self.used += size
            while self.used > self.budget and self._items:
                _, (_, _, freed) = self._items.popitem(last=False)
                self.used -= freed

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self.used = 0


DECODED = DecodedCache(int(os.environ.get("PHOTORANKER_DECODE_CACHE_MB", "256")) << 20)


@functools.lru_cache(maxsize=100_000)
def _capture(text: str) -> CaptureInfo:
    """Данные съёмки кадра по их JSON — с кэшем: запись неизменяема, а общий кодек дорог
    (≈ 0,1 мс на кадр; группы и манифест съёмки в 20 000 кадров читают её не раз)."""
    return decode(CaptureInfo, Encoded(text, None))


class Catalog:
    def __init__(
        self, path: Path, *, readonly: bool = False, backup_dir: Path | None = None
    ) -> None:
        """backup_dir — куда класть копию перед миграцией схемы (по умолчанию — backups/
        рядом с каталогом)."""
        self.path = path
        self.readonly = readonly
        self.backup_dir = backup_dir or path.parent / "backups"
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
        """Довести схему до текущей. Перед миграцией непустого каталога — онлайн-копия в
        backup_dir; после каждой миграции, ещё в её транзакции, — проверка целостности и
        внешних ключей: не прошла — откат, каталог остаётся прежним, копия — тоже."""
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise SchemaMismatchError(
                f"каталог создан более новой версией программы (схема {version} > {SCHEMA_VERSION})"
            )
        if version == SCHEMA_VERSION:
            return
        if version > 0:
            self.backup(self.backup_dir / f"catalog-v{version}-{_stamp()}.db")
        for number in range(version, SCHEMA_VERSION):
            try:
                self._conn.executescript(
                    f"BEGIN IMMEDIATE;\n{_MIGRATIONS[number]}\nPRAGMA user_version = {number + 1};"
                )
                integrity = self._conn.execute("PRAGMA integrity_check").fetchone()[0]
                orphans = self._conn.execute("PRAGMA foreign_key_check").fetchall()
                if integrity != "ok" or orphans:
                    raise MigrationError(
                        f"миграция {number + 1}: целостность {integrity!r}, "
                        f"нарушений внешних ключей {len(orphans)}"
                    )
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def vacuum(self) -> None:
        """Переписать файл каталога без свободных страниц (стёртое не остаётся в файле) и
        сбросить журнал WAL."""
        self._conn.execute("VACUUM")
        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def backup(self, target: Path) -> Path:
        """Онлайн-копия каталога (sqlite3 backup): согласованная, даже если идёт запись."""
        target.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(target) as dst:
            self._conn.backup(dst)
        dst.close()
        return target

    def fetch(self, sql: str, params: Sequence[object] = ()) -> list[sqlite3.Row]:
        """Чтение для хранилищ сервера (устройства, объекты, задания — photoranker.server)."""
        return self._conn.execute(sql, params).fetchall()

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self._conn.execute(sql, params).fetchone()
        return row

    def setting(self, key: str) -> str | None:
        row = self.fetch_one("SELECT value FROM settings WHERE key = ?", (key,))
        return None if row is None else str(row["value"])

    def set_setting(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # --- съёмки -----------------------------------------------------------------

    def create_shoot(
        self,
        name: str,
        root: Path,
        *,
        kind: ShootKind = ShootKind.PATH,
        device_id: str | None = None,
    ) -> Shoot:
        shoot = Shoot(ShootId(uuid.uuid4().hex), name, root, datetime.now(UTC), kind)
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO shoots (id, name, root, created_at, kind, device_id)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    shoot.id,
                    shoot.name,
                    str(shoot.root),
                    shoot.created_at.isoformat(),
                    kind.value,
                    device_id,
                ),
            )
        return shoot

    def shoot_by_name(self, name: str) -> Shoot | None:
        row = self._conn.execute("SELECT * FROM shoots WHERE name = ?", (name,)).fetchone()
        return None if row is None else self._shoot(row)

    def shoot_by_id(self, shoot: ShootId) -> Shoot | None:
        row = self._conn.execute("SELECT * FROM shoots WHERE id = ?", (shoot,)).fetchone()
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
            ShootKind(row["kind"]),
            int(row["revision"]),
        )

    # --- фотографии и их расположение ------------------------------------------

    def put_photos(
        self,
        items: Iterable[tuple[PhotoRecord, PhotoLocation]],
        *,
        header_version: int | None = None,
    ) -> None:
        """Добавить или обновить фотографии вместе с их расположением, одной транзакцией.
        header_version — какой версией чтения заголовка получены записи (exif.HEADER_VERSION);
        None — записи взяты из каталога, версия остаётся прежней."""
        touched: dict[ShootId, set[str]] = {}
        displaced: dict[ShootId, dict[str, str]] = {}
        with self.transaction() as conn:
            for record, loc in items:
                if loc.photo != record.id:
                    raise ValueError("расположение относится к другой фотографии")
                previous = conn.execute(
                    "SELECT photo_id FROM photo_locations WHERE shoot_id = ? AND rel_path = ?",
                    (loc.shoot, loc.rel_path),
                ).fetchone()
                if previous and previous[0] != loc.photo:
                    displaced.setdefault(loc.shoot, {})[previous[0]] = loc.rel_path
                conn.execute(
                    """
                    INSERT INTO photos (id, format, byte_size, stored_width, stored_height,
                                        orientation, capture_sort, capture, header_version)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, coalesce(?, 0))
                    ON CONFLICT (id) DO UPDATE SET
                        format = excluded.format, byte_size = excluded.byte_size,
                        stored_width = excluded.stored_width,
                        stored_height = excluded.stored_height,
                        orientation = excluded.orientation,
                        capture_sort = excluded.capture_sort, capture = excluded.capture,
                        header_version = coalesce(?, photos.header_version)
                    """,
                    (
                        record.id,
                        record.format.value,
                        record.byte_size,
                        record.stored_size.width,
                        record.stored_size.height,
                        int(record.orientation),
                        capture_sort_key(record.capture),
                        encode(record.capture).body,
                        header_version,
                        header_version,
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
                touched.setdefault(loc.shoot, set()).add(record.id)
            for shoot, ids in touched.items():
                self._location_changes(conn, shoot, ids, displaced.get(shoot, {}))

    def update_captures(self, items: Sequence[tuple[PhotoId, CaptureInfo]], version: int) -> None:
        """Данные съёмки, перечитанные новой версией чтения заголовка; ревизии — у всех
        съёмок, где есть эти кадры."""
        with self.transaction() as conn:
            for pid, capture in items:
                conn.execute(
                    "UPDATE photos SET capture = ?, capture_sort = ?, header_version = ?"
                    " WHERE id = ?",
                    (encode(capture).body, capture_sort_key(capture), version, pid),
                )
            shoots: dict[ShootId, set[str]] = {}
            for pid, _ in items:
                for (sid,) in conn.execute(
                    "SELECT DISTINCT shoot_id FROM photo_locations WHERE photo_id = ?", (pid,)
                ):
                    shoots.setdefault(ShootId(sid), set()).add(pid)
            for sid, ids in shoots.items():
                self.mark_changes(conn, sid, photos=ids)

    def stale_headers(self, version: int, shoot: ShootId | None = None) -> list[PhotoLocation]:
        """Расположения кадров, заголовок которых прочитан версией младше version (по одному
        на кадр; у папки — её файл, у загрузки — объект)."""
        sql = (
            "SELECT l.shoot_id, l.rel_path, l.photo_id, l.byte_size, l.mtime_ns"
            " FROM photo_locations AS l JOIN photos AS p ON p.id = l.photo_id"
            " WHERE p.header_version < ?"
        )
        params: list[object] = [version]
        if shoot is not None:
            sql += " AND l.shoot_id = ?"
            params.append(shoot)
        seen: set[str] = set()
        out = []
        for r in self._conn.execute(sql + " ORDER BY l.photo_id, l.shoot_id, l.rel_path", params):
            if r["photo_id"] not in seen:
                seen.add(r["photo_id"])
                out.append(self._location(r))
        return out

    def remove_locations(self, shoot: ShootId, rel_paths: Sequence[str]) -> None:
        """Убрать расположения, сохранив ручной отбор на случай возвращения оригинала."""
        with self.transaction() as conn:
            photos = {
                r["photo_id"]: p
                for p in rel_paths
                for r in conn.execute(
                    "SELECT photo_id FROM photo_locations WHERE shoot_id = ? AND rel_path = ?",
                    (shoot, p),
                )
            }
            conn.executemany(
                "DELETE FROM photo_locations WHERE shoot_id = ? AND rel_path = ?",
                [(shoot, p) for p in rel_paths],
            )
            self._location_changes(conn, shoot, set(), photos)

    def _location_changes(
        self, conn: sqlite3.Connection, shoot: ShootId, present: set[str], displaced: dict[str, str]
    ) -> None:
        gone = {}
        for pid, path in displaced.items():
            if conn.execute(
                "SELECT 1 FROM photo_locations WHERE shoot_id = ? AND photo_id = ? LIMIT 1",
                (shoot, pid),
            ).fetchone():
                present.add(pid)
            else:
                present.discard(pid)
                gone[pid] = path
        conn.executemany(
            "INSERT OR REPLACE INTO unavailable VALUES (?, ?, ?)",
            [(shoot, pid, path) for pid, path in gone.items()],
        )
        conn.executemany(
            "DELETE FROM unavailable WHERE shoot_id = ? AND photo_id = ?",
            [(shoot, pid) for pid in present],
        )
        self.mark_changes(conn, shoot, photos=present, removed_photos=gone)

    def paths_of(self, photo: PhotoId) -> list[Path]:
        """Где лежит файл с этим содержимым: во всех съёмках, по порядку импорта."""
        rows = self._conn.execute(
            """
            SELECT s.root, l.rel_path FROM photo_locations AS l
            JOIN shoots AS s ON s.id = l.shoot_id
            WHERE l.photo_id = ? ORDER BY s.created_at, l.rel_path
            """,
            (photo,),
        ).fetchall()
        return [Path(r["root"]) / r["rel_path"] for r in rows]

    def decisions(self, shoot: ShootId) -> dict[PhotoId, Decision]:
        """Решения отбора съёмки: кадр → решение; кадров без решения в словаре нет."""
        rows = self._conn.execute(
            "SELECT photo_id, choice, rating, color FROM decisions WHERE shoot_id = ?"
            " AND photo_id NOT IN (SELECT photo_id FROM unavailable WHERE shoot_id = ?)",
            (shoot, shoot),
        ).fetchall()
        return {
            PhotoId(r["photo_id"]): Decision(
                Choice(r["choice"]) if r["choice"] else None,
                r["rating"],
                ColorLabel(r["color"]) if r["color"] else None,
            )
            for r in rows
        }

    def feedback(self, shoot: ShootId) -> list[Feedback]:
        """Несогласия фотографа с оценкой системы в съёмке, по порядку записи."""
        rows = self._conn.execute(
            "SELECT id, kind, photo_id, other_id, model, created_at FROM feedback"
            " WHERE shoot_id = ? ORDER BY id",
            (shoot,),
        ).fetchall()
        return [
            Feedback(
                r["id"],
                Disagreement(r["kind"]),
                r["photo_id"],
                r["other_id"],
                r["model"],
                r["created_at"],
            )
            for r in rows
        ]

    def add_feedback(
        self,
        shoot: ShootId,
        kind: Disagreement,
        photo: PhotoId,
        other: PhotoId | None,
        model: str,
        *,
        device_id: str | None = None,
    ) -> Feedback:
        """Записать несогласие; то же самое (вид, кадр, другой кадр) заменяет прежнее, а
        обратная пара «другой лучше этого» снимается — фотограф передумал. Кадр не из
        съёмки — KeyError, и ничего не записывается."""
        if (kind is Disagreement.PREFER) != (other is not None) or other == photo:
            raise ValueError("«лучше» — про два разных кадра, «не брак» — про один")
        now = _now()
        with self.transaction() as conn:
            for p in (photo, other):
                if p is not None and (
                    conn.execute(
                        "SELECT 1 FROM photo_locations WHERE shoot_id = ? AND photo_id = ?",
                        (shoot, p),
                    ).fetchone()
                    is None
                ):
                    raise KeyError(f"в съёмке нет кадра {p!r}")
            conn.execute(
                "DELETE FROM feedback WHERE shoot_id = ? AND kind = ? AND photo_id = ?"
                " AND coalesce(other_id, '') = ?",
                (shoot, kind.value, photo, other or ""),
            )
            if other is not None:
                conn.execute(
                    "DELETE FROM feedback WHERE shoot_id = ? AND kind = ? AND photo_id = ?"
                    " AND other_id = ?",
                    (shoot, kind.value, other, photo),
                )
            cur = conn.execute(
                "INSERT INTO feedback"
                " (shoot_id, kind, photo_id, other_id, model, device_id, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (shoot, kind.value, photo, other, model, device_id, now),
            )
            fid = int(cur.lastrowid or 0)
        return Feedback(fid, kind, photo, other, model, now)

    def remove_feedback(self, shoot: ShootId, feedback_id: int) -> bool:
        """Снять несогласие; False — такого в съёмке нет."""
        with self.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM feedback WHERE shoot_id = ? AND id = ?", (shoot, feedback_id)
            )
        return cur.rowcount > 0

    def vlm_choices(self, shoot: ShootId) -> list[VlmChoice]:
        """Выборы модели VLM в съёмке, по времени ответа (последний — свежее)."""
        rows = self._conn.execute(
            "SELECT body FROM vlm_choices WHERE shoot_id = ? ORDER BY created_at, rowid",
            (shoot,),
        ).fetchall()
        out = []
        for r in rows:
            d = json.loads(r["body"])
            out.append(
                VlmChoice(
                    tuple(d["candidates"]),
                    d["best"],
                    tuple(d["order"]),
                    d["reason"],
                    d["model"],
                    int(d["prompt_version"]),
                    bool(d.get("agreed", True)),  # записи до проверки обратным порядком
                    d.get("check"),  # записи до хранения ответа проверки
                )
            )
        return out

    def vlm_answers(self, shoot: ShootId) -> list[tuple[VlmChoice, str]]:
        """Выборы модели с временем ответа — для журнала решений съёмки."""
        times = [
            str(r["created_at"])
            for r in self._conn.execute(
                "SELECT created_at FROM vlm_choices WHERE shoot_id = ? ORDER BY created_at, rowid",
                (shoot,),
            ).fetchall()
        ]
        return list(zip(self.vlm_choices(shoot), times, strict=True))

    def put_vlm_choice(self, shoot: ShootId, choice: VlmChoice) -> None:
        """Записать выбор модели; ответ той же модели на тот же состав заменяет прежний."""
        body = {
            "candidates": list(choice.candidates),
            "best": choice.best,
            "order": list(choice.order),
            "reason": choice.reason,
            "model": choice.model,
            "prompt_version": choice.prompt_version,
            "agreed": choice.agreed,
            "check": choice.check,
        }
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO vlm_choices"
                " (shoot_id, candidates, model, body, created_at) VALUES (?, ?, ?, ?, ?)",
                (shoot, choice.key, choice.model, json.dumps(body, ensure_ascii=False), _now()),
            )

    def decision_times(self, shoot: ShootId) -> dict[PhotoId, tuple[str, str | None]]:
        """Когда и каким устройством записано решение (для манифеста: decision.user.at)."""
        rows = self._conn.execute(
            "SELECT photo_id, updated_at, device_id FROM decisions WHERE shoot_id = ?", (shoot,)
        )
        return {PhotoId(r["photo_id"]): (r["updated_at"], r["device_id"]) for r in rows}

    def set_decisions(
        self,
        shoot: ShootId,
        items: Iterable[tuple[PhotoId, Decision]],
        *,
        device_id: str | None = None,
    ) -> int | None:
        """Записать решения одной транзакцией. Решение по умолчанию (ни выбора, ни звёзд,
        ни метки) удаляет запись. Кадр, которого нет в съёмке, — ошибка (KeyError), и ничего
        не записывается. Возвращает новую ревизию съёмки (None — ничего не изменилось)."""
        with self.transaction() as conn:
            return self._write_decisions(conn, shoot, items, device_id=device_id)

    def _write_decisions(
        self,
        conn: sqlite3.Connection,
        shoot: ShootId,
        items: Iterable[tuple[PhotoId, Decision]],
        *,
        device_id: str | None = None,
    ) -> int | None:
        now = _now()
        changed = []
        current = self.decisions(shoot)
        for photo, d in dict(items).items():
            exists = conn.execute(
                "SELECT 1 FROM photo_locations WHERE shoot_id = ? AND photo_id = ?",
                (shoot, photo),
            ).fetchone()
            if exists is None:
                raise KeyError(f"в съёмке нет кадра {photo!r}")
            if current.get(photo, UNDECIDED) == d:
                continue
            changed.append(photo)
            if d == UNDECIDED:
                conn.execute(
                    "DELETE FROM decisions WHERE shoot_id = ? AND photo_id = ?", (shoot, photo)
                )
            else:
                conn.execute(
                    """
                    INSERT INTO decisions
                        (shoot_id, photo_id, choice, rating, color, device_id, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (shoot_id, photo_id) DO UPDATE SET
                        choice = excluded.choice, rating = excluded.rating,
                        color = excluded.color, device_id = excluded.device_id,
                        updated_at = excluded.updated_at
                    """,
                    (
                        shoot,
                        photo,
                        None if d.choice is None else d.choice.value,
                        d.rating,
                        None if d.color is None else d.color.value,
                        device_id,
                        now,
                    ),
                )
        return self.mark_changes(conn, shoot, photos=changed)

    def patch_decisions(
        self,
        changes: Sequence[Mapping[str, Any]],
        *,
        device_id: str | None = None,
    ) -> tuple[list[tuple[ShootId, PhotoId, Decision]], dict[ShootId, int]]:
        """Прочитать, проверить ожидаемые поля и записать всю пачку одной транзакцией.

        Поля других клиентов, не затронутые изменением, сохраняются. expected даёт
        сравнение только нужных полей, в том числе для безопасной отмены и повтора.
        Пачка может затрагивать несколько съёмок (выделение в Атласе).
        """
        updated: dict[ShootId, dict[PhotoId, Decision]] = {}
        revisions = {}
        with self.transaction() as conn:
            current: dict[ShootId, dict[PhotoId, Decision]] = {}
            for change in changes:
                sid, pid = ShootId(str(change["shoot_id"])), PhotoId(str(change["photo_id"]))
                if sid not in current:
                    current[sid] = self.decisions(sid)
                group = updated.setdefault(sid, {})
                old = group.get(pid, current[sid].get(pid, UNDECIDED))
                expected = change.get("expected") or {}
                for field, value in expected.items():
                    if field not in ("choice", "rating", "color"):
                        raise ValueError(f"неизвестное поле решения: {field}")
                    if getattr(old, field) != value:
                        raise DecisionConflict(
                            "Решение уже изменено в другом окне. "
                            "Данные обновлены; проверьте их и повторите действие."
                        )
                choice = change.get("choice", old.choice)
                rating = change.get("rating")
                color = change.get("color", old.color)
                group[pid] = Decision(
                    Choice(choice) if choice is not None else None,
                    old.rating if rating is None else int(rating),
                    ColorLabel(color) if color is not None else None,
                )
            for sid, items in updated.items():
                self._write_decisions(conn, sid, items.items(), device_id=device_id)
                revisions[sid] = self.revision(sid)
        return [
            (sid, pid, d) for sid, items in updated.items() for pid, d in items.items()
        ], revisions

    def keywords(self, shoot: ShootId) -> dict[PhotoId, tuple[str, ...]]:
        rows = self._conn.execute(
            "SELECT photo_id, keyword FROM keywords WHERE shoot_id = ?"
            " AND photo_id NOT IN (SELECT photo_id FROM unavailable WHERE shoot_id = ?)"
            " ORDER BY keyword",
            (shoot, shoot),
        )
        out: dict[PhotoId, list[str]] = {}
        for r in rows:
            out.setdefault(PhotoId(r["photo_id"]), []).append(r["keyword"])
        return {k: tuple(v) for k, v in out.items()}

    def set_keywords(self, shoot: ShootId, photo: PhotoId, keywords: Sequence[str]) -> int | None:
        """Заменить ключевые слова кадра (пустые и повторы отбрасываются)."""
        clean = sorted({k.strip() for k in keywords if k.strip()})
        with self.transaction() as conn:
            if (
                conn.execute(
                    "SELECT 1 FROM photo_locations WHERE shoot_id = ? AND photo_id = ?",
                    (shoot, photo),
                ).fetchone()
                is None
            ):
                raise KeyError(f"в съёмке нет кадра {photo!r}")
            conn.execute("DELETE FROM keywords WHERE shoot_id = ? AND photo_id = ?", (shoot, photo))
            conn.executemany(
                "INSERT INTO keywords (shoot_id, photo_id, keyword) VALUES (?, ?, ?)",
                [(shoot, photo, k) for k in clean],
            )
            return self.mark_changes(conn, shoot, photos=[photo])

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

    def shoot_photo(
        self, shoot: ShootId, rel_path: str
    ) -> tuple[PhotoLocation, PhotoRecord] | None:
        """Один файл съёмки по пути."""
        r = self._conn.execute(
            """
            SELECT l.shoot_id, l.rel_path, l.photo_id, l.byte_size AS loc_byte_size, l.mtime_ns,
                   p.*
            FROM photo_locations AS l JOIN photos AS p ON p.id = l.photo_id
            WHERE l.shoot_id = ? AND l.rel_path = ?
            """,
            (shoot, rel_path),
        ).fetchone()
        if r is None:
            return None
        loc = PhotoLocation(
            ShootId(r["shoot_id"]), r["rel_path"], PhotoId(r["photo_id"]),
            r["loc_byte_size"], r["mtime_ns"],
        )  # fmt: skip
        return loc, self._photo(r)

    def shoot_photo_by_id(
        self, shoot: ShootId, photo: PhotoId
    ) -> tuple[PhotoLocation, PhotoRecord] | None:
        """Кадр съёмки по photo_id; у побайтных копий — первый по пути файл."""
        r = self._conn.execute(
            """
            SELECT l.shoot_id, l.rel_path, l.photo_id, l.byte_size AS loc_byte_size, l.mtime_ns,
                   p.*
            FROM photo_locations AS l JOIN photos AS p ON p.id = l.photo_id
            WHERE l.shoot_id = ? AND l.photo_id = ? ORDER BY l.rel_path LIMIT 1
            """,
            (shoot, photo),
        ).fetchone()
        if r is None:
            return None
        loc = PhotoLocation(
            ShootId(r["shoot_id"]), r["rel_path"], PhotoId(r["photo_id"]),
            r["loc_byte_size"], r["mtime_ns"],
        )  # fmt: skip
        return loc, self._photo(r)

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
            capture=_capture(row["capture"]),
        )

    # --- артефакты ---------------------------------------------------------------

    def artifact(self, scope: str, role: str, fingerprint: str) -> StoredArtifact | None:
        row = self._conn.execute(
            "SELECT * FROM artifacts WHERE scope = ? AND role = ? AND fingerprint = ?",
            (scope, role, fingerprint),
        ).fetchone()
        return None if row is None else self._artifact(row)

    def shoot_artifacts(
        self, shoot: ShootId, role: str, fingerprint: str, *, payload: bool = True
    ) -> dict[PhotoId, StoredArtifact]:
        """Результаты роли для всех фотографий съёмки одним запросом. payload=False —
        только статусы и ошибки, без тел (для сводок по тысячам кадров)."""
        body = "a.body, a.arrays" if payload else "NULL AS body, NULL AS arrays"
        rows = self._conn.execute(
            f"""
            SELECT DISTINCT a.scope, a.role, a.fingerprint, a.implementation, a.status,
                   {body}, a.error, a.elapsed_s, a.created_at, a.inputs, a.device, l.photo_id
            FROM photo_locations AS l
            JOIN artifacts AS a ON a.scope = 'photo:' || l.photo_id
            WHERE l.shoot_id = ? AND a.role = ? AND a.fingerprint = ?
            """,
            (shoot, role, fingerprint),
        ).fetchall()
        return {PhotoId(r["photo_id"]): self._artifact(r, payload=payload) for r in rows}

    def shoot_statuses(
        self, shoot: ShootId, roles: Sequence[tuple[str, str]]
    ) -> dict[str, dict[PhotoId, ArtifactStatus]]:
        """Статусы результатов нескольких ролей (роль, отпечаток) для кадров съёмки — одним
        проходом и без тел: сводка анализа по тысячам кадров."""
        out: dict[str, dict[PhotoId, ArtifactStatus]] = {role: {} for role, _ in roles}
        if not roles:
            return out
        wanted = {(role, fp) for role, fp in roles}
        marks = ",".join("?" * len(roles))
        rows = self._conn.execute(
            f"""
            SELECT DISTINCT l.photo_id, a.role, a.fingerprint, a.status, a.error, a.created_at
            FROM photo_locations AS l
            JOIN artifacts AS a ON a.scope = 'photo:' || l.photo_id
            WHERE l.shoot_id = ? AND a.role IN ({marks})
            """,
            (shoot, *(role for role, _ in roles)),
        )
        for r in rows:
            if (r["role"], r["fingerprint"]) in wanted:
                out[r["role"]][PhotoId(r["photo_id"])] = ArtifactStatus(
                    r["status"], r["error"], r["created_at"]
                )
        return out

    def shoot_results[T](
        self, shoot: ShootId, role: str, fingerprint: str, tp: type[T]
    ) -> dict[PhotoId, T]:
        """Удачные результаты роли для кадров съёмки — раскодированными, через `DECODED`:
        сначала метки записей (без тел), тела читаются и раскодируются только у новых."""
        rows = self._conn.execute(
            """
            SELECT DISTINCT l.photo_id, a.created_at
            FROM photo_locations AS l
            JOIN artifacts AS a ON a.scope = 'photo:' || l.photo_id
            WHERE l.shoot_id = ? AND a.role = ? AND a.fingerprint = ? AND a.status = 'ok'
            """,
            (shoot, role, fingerprint),
        ).fetchall()
        base = str(self.path)
        out: dict[PhotoId, T] = {}
        stale: list[str] = []
        for r in rows:
            hit = DECODED.get((base, r["photo_id"], role, fingerprint), r["created_at"])
            if hit is None:
                stale.append(r["photo_id"])
            else:
                out[PhotoId(r["photo_id"])] = hit
        for chunk in _chunks(stale, 500):
            marks = ",".join("?" * len(chunk))
            for r in self._conn.execute(
                "SELECT scope, body, arrays, created_at FROM artifacts"
                f" WHERE role = ? AND fingerprint = ? AND status = 'ok' AND scope IN ({marks})",
                (role, fingerprint, *(f"photo:{pid}" for pid in chunk)),
            ):
                pid = r["scope"].removeprefix("photo:")
                value = decode(tp, Encoded(r["body"], r["arrays"]))
                size = 3 * (len(r["body"] or "") + len(r["arrays"] or b"")) // 2 + 200
                DECODED.put((base, pid, role, fingerprint), r["created_at"], value, size)
                out[PhotoId(pid)] = value
        return out

    @staticmethod
    def _artifact(row: sqlite3.Row, *, payload: bool = True) -> StoredArtifact:
        ok = row["status"] == "ok"
        return StoredArtifact(
            row["scope"],
            row["role"],
            row["fingerprint"],
            row["implementation"],
            row["status"],
            Encoded(row["body"], row["arrays"]) if ok and payload else None,
            row["error"],
            row["elapsed_s"],
            row["created_at"],
            row["inputs"],
            row["device"],
        )

    # ---- цены стадий (планировщик) ----

    def stage_costs(self, host: str) -> list[StageCostRow]:
        rows = self._conn.execute(
            "SELECT implementation, version, device, frames, seconds, megapixels"
            " FROM stage_costs WHERE host = ?",
            (host,),
        ).fetchall()
        return [
            StageCostRow(
                r["implementation"],
                r["version"],
                r["device"],
                r["frames"],
                r["seconds"],
                r["megapixels"],
            )
            for r in rows
        ]

    def record_stage_costs(
        self,
        host: str,
        totals: Mapping[tuple[str, int, str], tuple[int, float, float]],
        *,
        decay: float = 0.5,
        max_frames: float = 2000.0,
    ) -> None:
        """Итоги запуска (реализация, версия, device) → (кадров, сумма секунд, сумма
        мегапикселей) — в средние цены: прежние весят decay от своего веса, вес не больше
        max_frames (машина меняется: драйверы, нагрев, другие программы)."""
        with self.transaction() as conn:
            for (impl, version, device), (n, seconds, mp) in totals.items():
                if n <= 0:
                    continue
                old = conn.execute(
                    "SELECT frames, seconds, megapixels FROM stage_costs"
                    " WHERE host = ? AND implementation = ? AND version = ? AND device = ?",
                    (host, impl, version, device),
                ).fetchone()
                w_old = 0.0 if old is None else decay * old["frames"]
                frames = w_old + n
                mean_s = ((0.0 if old is None else w_old * old["seconds"]) + seconds) / frames
                mean_mp = ((0.0 if old is None else w_old * old["megapixels"]) + mp) / frames
                conn.execute(
                    """
                    INSERT OR REPLACE INTO stage_costs
                        (host, implementation, version, device, frames, seconds, megapixels,
                         updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (host, impl, version, device, min(frames, max_frames), mean_s, mean_mp, _now()),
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
                         elapsed_s, created_at, inputs, device)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        a.inputs,
                        a.device,
                    ),
                )
            self._mark_artifacts(conn, [a.scope for a in items])

    def _mark_artifacts(self, conn: sqlite3.Connection, scopes: Sequence[str]) -> None:
        """Покадровый результат меняет кадр во всех съёмках, где он есть; результат уровня
        съёмки (серии, оценка) — все кадры съёмки."""
        photos = {s.removeprefix("photo:") for s in scopes if s.startswith("photo:")}
        by_shoot: dict[ShootId, set[str]] = {}
        for chunk in _chunks(sorted(photos), 500):
            marks = ",".join("?" * len(chunk))
            for row in conn.execute(
                "SELECT DISTINCT shoot_id, photo_id FROM photo_locations"
                f" WHERE photo_id IN ({marks})",
                chunk,
            ):
                by_shoot.setdefault(ShootId(row["shoot_id"]), set()).add(row["photo_id"])
        for scope in {s for s in scopes if s.startswith("shoot:")}:
            shoot = ShootId(scope.removeprefix("shoot:"))
            rows = conn.execute(
                "SELECT DISTINCT photo_id FROM photo_locations WHERE shoot_id = ?", (shoot,)
            )
            by_shoot.setdefault(shoot, set()).update(r["photo_id"] for r in rows)
        for shoot, ids in by_shoot.items():
            self.mark_changes(conn, shoot, photos=ids)

    # --- ревизии -----------------------------------------------------------------

    def mark_changes(
        self,
        conn: sqlite3.Connection,
        shoot: ShootId,
        *,
        photos: Iterable[str] = (),
        groups: Iterable[str] = (),
        removed_photos: Iterable[str] = (),
        removed_groups: Iterable[str] = (),
    ) -> int | None:
        """Поднять ревизию съёмки и пометить изменённое — в транзакции вызывающего
        (docs/SERVER.md, раздел 4). Нечего помечать — ревизия не меняется (None)."""
        rows = [
            *(("photo", p, 0) for p in photos),
            *(("photo", p, 1) for p in removed_photos),
            *(("group", g, 0) for g in groups),
            *(("group", g, 1) for g in removed_groups),
        ]
        if not rows:
            return None
        bumped = conn.execute(
            "UPDATE shoots SET revision = revision + 1 WHERE id = ? RETURNING revision", (shoot,)
        ).fetchone()
        if bumped is None:
            return None  # съёмку удалили в той же транзакции
        revision = int(bumped[0])
        conn.executemany(
            """
            INSERT INTO changes (shoot_id, entity, entity_id, revision, deleted)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (shoot_id, entity, entity_id) DO UPDATE SET
                revision = excluded.revision, deleted = excluded.deleted
            """,
            [(shoot, entity, eid, revision, deleted) for entity, eid, deleted in rows],
        )
        return revision

    def revision(self, shoot: ShootId) -> int:
        row = self._conn.execute("SELECT revision FROM shoots WHERE id = ?", (shoot,)).fetchone()
        if row is None:
            raise KeyError(f"нет съёмки {shoot}")
        return int(row[0])

    def revisions(self) -> dict[ShootId, int]:
        """Ревизии всех съёмок — для опроса изменений сервером."""
        return {
            ShootId(r["id"]): int(r["revision"])
            for r in self._conn.execute("SELECT id, revision FROM shoots")
        }

    def changes(self, shoot: ShootId, since: int = 0) -> list[Change]:
        """Что менялось после ревизии since: последняя ревизия каждой сущности."""
        rows = self._conn.execute(
            "SELECT entity, entity_id, revision, deleted FROM changes"
            " WHERE shoot_id = ? AND revision > ? ORDER BY revision, entity, entity_id",
            (shoot, since),
        ).fetchall()
        return [
            Change(r["entity"], r["entity_id"], int(r["revision"]), bool(r["deleted"]))
            for r in rows
        ]

    # --- правки групп ------------------------------------------------------------

    def add_edit(
        self,
        scope: str,
        kind: str,
        op: EditOp,
        unit: str,
        anchor: str,
        *,
        device_id: str | None = None,
    ) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO group_edits (scope, kind, op, unit, anchor, created_at, device_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?) RETURNING id",
                (scope, kind, op.value, unit, anchor, _now(), device_id),
            )
            return int(cur.fetchone()[0])

    def edits(self, scope: str, kind: str) -> list[Edit]:
        rows = self._conn.execute(
            "SELECT id, op, unit, anchor, created_at FROM group_edits"
            " WHERE scope = ? AND kind = ? ORDER BY created_at, id",
            (scope, kind),
        ).fetchall()
        return [
            Edit(EditOp(r["op"]), r["unit"], r["anchor"], r["created_at"], int(r["id"]))
            for r in rows
        ]

    def edits_digest(self, scope: str, kind: str) -> str:
        """Отпечаток правок: входит в подпись входов стадии, которая их учитывает."""
        h = hashlib.sha256()
        for e in self.edits(scope, kind):
            h.update(f"{e.id}|{e.op}|{e.unit}|{e.anchor}|{e.at}".encode())
        return h.hexdigest()

    def delete_edit(self, edit_id: int) -> tuple[str, str] | None:
        """Отменить правку; возвращает её (область, вид) или None."""
        with self.transaction() as conn:
            row = conn.execute(
                "DELETE FROM group_edits WHERE id = ? RETURNING scope, kind", (edit_id,)
            ).fetchone()
        return None if row is None else (str(row[0]), str(row[1]))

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
