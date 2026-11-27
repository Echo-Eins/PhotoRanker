"""Пакеты загрузки (docs/SERVER.md, раздел 6; PLATFORM, раздел 3.2).

Приложение объявляет пакет — файлы с карты или из папки устройства с их хэшами — и сразу
узнаёт, какие объекты у сервера уже есть: повторная загрузка той же карты не передаёт ни
байта. Каждый готовый объект тут же становится кадром съёмки пакета, и анализ съёмки
подхватывает его, не дожидаясь конца пакета.

Файлы пакета:
- primary — файл кадра, его хэш — photo_id; загружается он (или, у RAW со встроенным
  превью, само превью: объект — хэш превью, кадр — хэш RAW);
- copy — побайтно та же копия в другом месте: тот же кадр, не загружается;
- raw — RAW рядом с JPEG того же кадра: не загружается, раскладывается вместе с кадром.

client_path — только данные для манифеста и экспорта: путь на диске сервера из него не
строится никогда.
"""

import logging
import sqlite3
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from photoranker.domain.photo import (
    PhotoId,
    PhotoLocation,
    PhotoRecord,
    Shoot,
    ShootId,
    ShootKind,
    TimeSource,
)
from photoranker.i18n import tr
from photoranker.imaging import MAX_PIXELS
from photoranker.imaging.exif import HEADER_VERSION, ImageHeader
from photoranker.imaging.inspect import TooManyPixels, inspect
from photoranker.pipeline.sandbox import Sandbox, SandboxError
from photoranker.server.db import Database
from photoranker.server.objects import ObjectStore, State, Status
from photoranker.storage.catalog import Catalog

log = logging.getLogger(__name__)

LOCAL_DEVICE = "local"  # файлы, объявленные с этого компьютера без сопряжения
BATCH_IDLE_S = 120.0  # пакет без единого куска дольше — анализ перестаёт его ждать


class Role(StrEnum):
    PRIMARY = "primary"
    RAW = "raw"
    COPY = "copy"


class UploadError(Exception):
    status = 400


class UnknownBatch(UploadError):
    status = 404


class NotYours(UploadError):
    status = 403


class Conflict(UploadError):
    status = 409


class Incomplete(UploadError):
    """Закрыть пакет нельзя: не все объявленные объекты загружены."""

    status = 409

    def __init__(self, missing: Sequence[dict[str, Any]]) -> None:
        super().__init__(tr("не загружено объектов: {n}", n=len(missing)))
        self.missing = list(missing)


@dataclass(frozen=True, slots=True)
class FileDecl:
    client_path: str
    size: int
    mtime: str | None
    blake2b: str  # хэш самого файла
    role: Role
    photo: str | None = None  # raw: кадр, к которому файл относится
    preview: str | None = None  # primary RAW: загружается встроенное превью с этим хэшем
    preview_size: int | None = None

    @property
    def photo_id(self) -> str:
        return self.photo if self.role is Role.RAW and self.photo else self.blake2b

    @property
    def object_id(self) -> str | None:
        if self.role is not Role.PRIMARY:
            return None
        return self.preview or self.blake2b

    @property
    def object_size(self) -> int | None:
        if self.role is not Role.PRIMARY:
            return None
        return self.preview_size if self.preview else self.size


def client_time(mtime: str | None) -> datetime | None:
    """Время изменения файла у клиента (ISO 8601, со смещением пояса или без)."""
    if not mtime:
        return None
    try:
        return datetime.fromisoformat(mtime.replace("Z", "+00:00"))
    except ValueError:
        return None


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Uploads:
    def __init__(
        self,
        db: Database,
        store: ObjectStore,
        sandbox: Sandbox,
        *,
        max_batch_files: int,
        max_pixels: int = MAX_PIXELS,
        publish: Callable[[str, dict[str, Any]], object] = lambda *_: None,
        analyze: Callable[[ShootId, bool], object] = lambda *_: None,
    ) -> None:
        """publish(тип, данные) — событие; analyze(съёмка, closing) — пусть анализ съёмки
        идёт (closing — пакет закрыт: досчитать всё, включая серии и оценку)."""
        self.db = db
        self.store = store
        self.sandbox = sandbox
        self.max_batch_files = max_batch_files
        self.max_pixels = max_pixels
        self.publish = publish
        self.analyze = analyze

    # --- объявление -------------------------------------------------------------

    def declare(
        self,
        files: Sequence[FileDecl],
        *,
        shoot_id: str | None = None,
        shoot_name: str | None = None,
        device_id: str | None = None,
    ) -> dict[str, Any]:
        catalog = self.db.catalog()
        if not files:
            raise UploadError(tr("пакет без файлов"))
        if len(files) > self.max_batch_files:
            raise UploadError(tr("в пакете больше {n} файлов", n=self.max_batch_files))
        paths = [f.client_path for f in files]
        if len(set(paths)) != len(paths):
            raise UploadError(tr("один путь у клиента объявлен дважды"))
        shoot = self._shoot(catalog, shoot_id, shoot_name, device_id)
        in_shoot = {loc.photo for loc in catalog.locations(shoot.id)}
        frames = {f.photo_id for f in files if f.role is Role.PRIMARY} | in_shoot
        for f in files:
            if f.role is not Role.PRIMARY and f.photo_id not in frames:
                raise UploadError(
                    tr(
                        "{path}: {role} относится к кадру, которого нет ни в пакете, ни в съёмке",
                        path=f.client_path,
                        role=f.role.value,
                    )
                )
        sizes: dict[str, int] = {}
        for f in files:
            if f.object_id is not None and f.object_size is not None:
                if sizes.setdefault(f.object_id, f.object_size) != f.object_size:
                    raise UploadError(
                        tr("объект {id} объявлен с разными размерами", id=f.object_id)
                    )
                if f.object_size > self.store.max_object_bytes:
                    raise UploadError(
                        tr(
                            "{path}: больше предела {n} байт",
                            path=f.client_path,
                            n=self.store.max_object_bytes,
                        )
                    )
        statuses = self.store.statuses(catalog, list(sizes))
        needed = sum(
            sizes[o] - (s.received if s.state is State.PARTIAL else 0)
            for o, s in statuses.items()
            if s.state is not State.PRESENT
        )
        self.store.ensure_space(needed)

        batch_id = uuid.uuid4().hex
        device = device_id or LOCAL_DEVICE
        now = _now()
        with catalog.transaction() as conn:
            conn.execute(
                "INSERT INTO batches (id, shoot_id, device_id, state, created_at, updated_at)"
                " VALUES (?, ?, ?, 'open', ?, ?)",
                (batch_id, shoot.id, device_id, now, now),
            )
            conn.executemany(
                "INSERT INTO batch_files (batch_id, client_path, byte_size, mtime, content_id,"
                " photo_id, role, object_id, object_size) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        batch_id,
                        f.client_path,
                        f.size,
                        f.mtime,
                        f.blake2b,
                        f.photo_id,
                        f.role.value,
                        f.object_id,
                        f.object_size,
                    )
                    for f in files
                ],
            )
            conn.executemany(
                "INSERT INTO client_files (shoot_id, device_id, client_path, photo_id,"
                " content_id, role, byte_size, mtime) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (shoot_id, device_id, client_path) DO UPDATE SET"
                " photo_id = excluded.photo_id, content_id = excluded.content_id,"
                " role = excluded.role, byte_size = excluded.byte_size, mtime = excluded.mtime",
                [
                    (
                        shoot.id,
                        device,
                        f.client_path,
                        f.photo_id,
                        f.blake2b,
                        f.role.value,
                        f.size,
                        f.mtime,
                    )
                    for f in files
                ],
            )
            # файлы у клиента — часть записи кадра в манифесте (client.files)
            catalog.mark_changes(conn, shoot.id, photos={f.photo_id for f in files} & in_shoot)
        for object_id, status in statuses.items():
            if status.state is State.PRESENT:
                self._import(catalog, object_id)
        self.publish("batch", {"id": batch_id, "shoot_id": shoot.id, "state": "open"})
        self.analyze(shoot.id, False)
        return self.batch(batch_id)

    def _shoot(
        self, catalog: Catalog, shoot_id: str | None, name: str | None, device_id: str | None
    ) -> Shoot:
        if (shoot_id is None) == (name is None):
            raise UploadError(tr("нужен ровно один из shoot.id и shoot.name"))
        if shoot_id is not None:
            shoot = catalog.shoot_by_id(ShootId(shoot_id))
            if shoot is None:
                raise UnknownBatch(tr("нет съёмки {id}", id=shoot_id))
        else:
            assert name is not None
            name = name.strip()
            if not name or len(name) > 200:
                raise UploadError(tr("имя съёмки — от 1 до 200 знаков"))
            shoot = catalog.shoot_by_name(name)
            if shoot is None:
                try:
                    shoot = catalog.create_shoot(
                        name, self.store.data.objects, kind=ShootKind.UPLOAD, device_id=device_id
                    )
                except sqlite3.IntegrityError:  # тем же именем создали одновременно
                    shoot = catalog.shoot_by_name(name)
                    assert shoot is not None
        if shoot.kind is not ShootKind.UPLOAD:
            raise Conflict(
                tr(
                    "съёмка «{name}» — папка на диске сервера; загрузка в неё невозможна",
                    name=shoot.name,
                )
            )
        return shoot

    # --- объекты ----------------------------------------------------------------

    def expected_size(self, object_id: str) -> int | None:
        """Размер объекта по открытым пакетам; None — объект никто не объявлял (такое не
        принимается: хранилище — не свалка для чего угодно)."""
        row = self.db.catalog().fetch_one(
            "SELECT f.object_size FROM batch_files AS f JOIN batches AS b ON b.id = f.batch_id"
            " WHERE f.object_id = ? AND b.state = 'open' LIMIT 1",
            (object_id,),
        )
        return None if row is None else int(row[0])

    def touch(self, object_id: str) -> None:
        """Отметить активность пакетов, ждущих этот объект: анализ их ждёт, очистка не
        закрывает."""
        with self.db.catalog().transaction() as conn:
            conn.execute(
                "UPDATE batches SET updated_at = ? WHERE state = 'open' AND id IN"
                " (SELECT batch_id FROM batch_files WHERE object_id = ?)",
                (_now(), object_id),
            )

    def object_ready(self, object_id: str, status: Status) -> None:
        """Объект принят целиком: кадр — в съёмки открытых пакетов, анализ — за ним."""
        catalog = self.db.catalog()
        shoots = self._import(catalog, object_id)
        self.publish("object", {"id": object_id, **status.json()})
        for shoot in shoots:
            self.analyze(shoot, False)

    def _import(self, catalog: Catalog, object_id: str) -> set[ShootId]:
        """Сделать объект кадром во всех съёмках открытых пакетов, где он объявлен. Кадр,
        уже известный каталогу, берётся из каталога; иначе заголовок читается в песочнице.
        Ошибка чтения запоминается у объекта (её покажут пакет и манифест), объект остаётся:
        новая версия программы сможет прочитать его при следующем закрытии пакета."""
        rows = catalog.fetch(
            "SELECT DISTINCT b.shoot_id, f.photo_id, f.mtime FROM batch_files AS f"
            " JOIN batches AS b ON b.id = f.batch_id"
            " WHERE f.object_id = ? AND f.role = 'primary' AND b.state = 'open'",
            (object_id,),
        )
        rel = self.store.rel(object_id)
        path = self.store.path(object_id)
        placed: list[tuple[PhotoRecord, PhotoLocation]] = []
        reused: list[tuple[PhotoRecord, PhotoLocation]] = []  # запись из каталога
        header: ImageHeader | None = None
        error: str | None = None
        for row in rows:
            shoot, photo = ShootId(row["shoot_id"]), PhotoId(row["photo_id"])
            if catalog.fetch_one(
                "SELECT 1 FROM photo_locations WHERE shoot_id = ? AND rel_path = ?", (shoot, rel)
            ):
                continue
            record = catalog.photo(photo)
            target = reused if record is not None else placed
            if record is None:
                if header is None and error is None:
                    header, error = self._header(path)
                if header is None:
                    continue
                capture = header.capture
                fallback = client_time(row["mtime"])
                if capture.captured_at is None and fallback is not None:
                    capture = replace(
                        capture, captured_at=fallback, time_source=TimeSource.FILE_MTIME
                    )
                record = PhotoRecord(
                    photo,
                    header.format,
                    path.stat().st_size,
                    header.stored_size,
                    header.orientation,
                    capture,
                )
            stat = path.stat()
            loc = PhotoLocation(shoot, rel, photo, stat.st_size, stat.st_mtime_ns)
            target.append((record, loc))
        if placed:
            catalog.put_photos(placed, header_version=HEADER_VERSION)
        if reused:
            catalog.put_photos(reused)
        with catalog.transaction() as conn:
            conn.execute("UPDATE objects SET error = ? WHERE id = ?", (error, object_id))
        return {loc.shoot for _, loc in placed + reused}

    def _header(self, path: Path) -> tuple[ImageHeader | None, str | None]:
        """Заголовок и проверочное декодирование — в песочнице (photoranker.imaging.inspect)."""
        try:
            return self.sandbox.call(inspect, path, self.max_pixels), None
        except SandboxError as e:
            return None, str(e)
        except Exception as e:  # битый или неподдерживаемый файл — ошибка объекта, не сервера
            return None, str(e) if isinstance(e, TooManyPixels) else f"{type(e).__name__}: {e}"

    # --- закрытие ---------------------------------------------------------------

    def _owned(self, catalog: Catalog, batch_id: str, device_id: str | None, local: bool) -> Any:
        row = catalog.fetch_one("SELECT * FROM batches WHERE id = ?", (batch_id,))
        if row is None:
            raise UnknownBatch(tr("нет пакета {id}", id=batch_id))
        if not local and row["device_id"] != device_id:
            raise NotYours(tr("пакет другого устройства"))
        return row

    def commit(self, batch_id: str, *, device_id: str | None, local: bool) -> dict[str, Any]:
        """Закрыть пакет: все объявленные объекты на месте (иначе Incomplete со списком),
        кадры — в съёмке; анализ досчитает серии и оценку."""
        catalog = self.db.catalog()
        batch = self._owned(catalog, batch_id, device_id, local)
        if batch["state"] == "committed":
            return self.batch(batch_id)
        if batch["state"] != "open":
            raise Conflict(tr("пакет отменён"))
        sizes = self._objects(catalog, batch_id)
        statuses = self.store.statuses(catalog, list(sizes))
        missing = [
            {"id": o, **s.json(), "size": sizes[o]}
            for o, s in statuses.items()
            if s.state is not State.PRESENT
        ]
        if missing:
            raise Incomplete(missing)
        for object_id in sizes:
            self._import(catalog, object_id)  # повтор того, что не прочиталось раньше
        now = _now()
        with catalog.transaction() as conn:
            conn.execute(
                "UPDATE batches SET state = 'committed', committed_at = ?, updated_at = ?"
                " WHERE id = ? AND state = 'open'",
                (now, now, batch_id),
            )
        self.publish("batch", {"id": batch_id, "shoot_id": batch["shoot_id"], "state": "committed"})
        self.analyze(ShootId(batch["shoot_id"]), True)
        return self.batch(batch_id)

    def abort(self, batch_id: str, *, device_id: str | None, local: bool) -> dict[str, Any]:
        """Бросить пакет: загруженные кадры остаются в съёмке, недогруженное уберёт очистка."""
        catalog = self.db.catalog()
        batch = self._owned(catalog, batch_id, device_id, local)
        if batch["state"] == "committed":
            raise Conflict(tr("пакет уже закрыт"))
        with catalog.transaction() as conn:
            conn.execute(
                "UPDATE batches SET state = 'aborted', updated_at = ? WHERE id = ?",
                (_now(), batch_id),
            )
        self.publish("batch", {"id": batch_id, "shoot_id": batch["shoot_id"], "state": "aborted"})
        self.analyze(ShootId(batch["shoot_id"]), True)
        return self.batch(batch_id)

    # --- сведения ---------------------------------------------------------------

    @staticmethod
    def _objects(catalog: Catalog, batch_id: str) -> dict[str, int]:
        return {
            r["object_id"]: int(r["object_size"])
            for r in catalog.fetch(
                "SELECT DISTINCT object_id, object_size FROM batch_files"
                " WHERE batch_id = ? AND object_id IS NOT NULL",
                (batch_id,),
            )
        }

    def batch(self, batch_id: str) -> dict[str, Any]:
        catalog = self.db.catalog()
        row = catalog.fetch_one("SELECT * FROM batches WHERE id = ?", (batch_id,))
        if row is None:
            raise UnknownBatch(tr("нет пакета {id}", id=batch_id))
        sizes = self._objects(catalog, batch_id)
        statuses = self.store.statuses(catalog, list(sizes))
        placed = {
            r["rel_path"].rsplit("/", 1)[-1]
            for r in catalog.fetch(
                "SELECT rel_path FROM photo_locations WHERE shoot_id = ?", (row["shoot_id"],)
            )
        }
        errors = {
            r["id"]: r["error"]
            for r in _rows_in(catalog, "SELECT id, error FROM objects WHERE id IN ({})", sizes)
            if r["error"]
        }
        files = catalog.fetch(
            "SELECT client_path, object_id FROM batch_files"
            " WHERE batch_id = ? AND role = 'primary'",
            (batch_id,),
        )
        failed = [
            {"object_id": f["object_id"], "client_path": f["client_path"], "error": errors[o]}
            for f in files
            if (o := f["object_id"]) in errors and o not in placed
        ]
        count = catalog.fetch_one(
            "SELECT count(*) FROM batch_files WHERE batch_id = ?", (batch_id,)
        )
        return {
            "id": row["id"],
            "shoot_id": row["shoot_id"],
            "device_id": row["device_id"],
            "state": row["state"],
            "created_at": row["created_at"],
            "committed_at": row["committed_at"],
            "files": int(count[0]) if count else 0,
            "objects": {o: {**s.json(), "size": sizes[o]} for o, s in statuses.items()},
            "bytes_total": sum(sizes.values()),
            "bytes_needed": sum(
                sizes[o] - (s.received if s.state is State.PARTIAL else 0)
                for o, s in statuses.items()
                if s.state is not State.PRESENT
            ),
            "imported": sum(1 for o in sizes if o in placed),
            "failed": failed,
        }

    def open_batches(self, shoot: ShootId) -> list[str]:
        return [
            r["id"]
            for r in self.db.catalog().fetch(
                "SELECT id FROM batches WHERE shoot_id = ? AND state = 'open' ORDER BY created_at",
                (shoot,),
            )
        ]


def _rows_in(catalog: Catalog, sql: str, ids: Iterable[str]) -> list[sqlite3.Row]:
    items = list(ids)
    out: list[sqlite3.Row] = []
    for i in range(0, len(items), 500):
        chunk = items[i : i + 500]
        out.extend(catalog.fetch(sql.format(",".join("?" * len(chunk))), chunk))
    return out
