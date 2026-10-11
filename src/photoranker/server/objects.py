"""Хранилище объектов (docs/SERVER.md, раздел 6): файлы по хэшу содержимого, загрузка
кусками с продолжением, проверка типа и хэша.

- Адрес — BLAKE2b-128 содержимого (= photo_id): objects/ab/cd/<id>. Путь клиента в путь
  сервера не превращается никогда.
- Кусок принимается, только если начинается ровно с уже принятого байта (иначе ответ
  говорит, с какого продолжать), и принимается целиком или никак: оборвавшийся посреди
  кусок не оставляет полуданных, клиент повторяет его с того же места.
- Тип — по первым байтам первого куска, а не по имени: чужое отклоняется сразу.
- Объект появляется в хранилище только целым и верным: после последнего куска файл
  сверяется с хэшем и атомарно переносится из .parts; не совпал — удаляется.
"""

import hashlib
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path

from photoranker.server.datadir import DataDir
from photoranker.storage.catalog import Catalog

OBJECT_ID = re.compile(r"[0-9a-f]{32}")
SNIFF_BYTES = 32
PART_TTL = timedelta(days=7)  # недогруженное и брошенные пакеты дольше недели — мусор
STRAY_AGE_S = 24 * 3600


def _chunks[T](items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class Kind(StrEnum):
    JPEG = "jpeg"
    PNG = "png"
    HEIF = "heif"  # HEIC, HEIF, HIF (Sony), AVIF
    RAW_TIFF = "raw-tiff"  # TIFF-подобные RAW: DNG, NEF, ARW, CR2, PEF, SRW…
    RAW_CR3 = "raw-cr3"
    RAW_RAF = "raw-raf"
    RAW_ORF = "raw-orf"
    RAW_RW2 = "raw-rw2"


_HEIF_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1", b"avif"}


def sniff(head: bytes) -> Kind | None:
    """Тип по первым байтам; None — не снимок (или формат, которого мы не читаем)."""
    if head.startswith(b"\xff\xd8\xff"):
        return Kind.JPEG
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return Kind.PNG
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand == b"crx ":
            return Kind.RAW_CR3
        if brand in _HEIF_BRANDS:
            return Kind.HEIF
        return None
    if head.startswith(b"FUJIFILMCCD-RAW"):
        return Kind.RAW_RAF
    if head[:4] in (b"IIRO", b"IIRS", b"MMOR"):
        return Kind.RAW_ORF
    if head.startswith(b"IIU\x00"):
        return Kind.RAW_RW2
    if head.startswith((b"II*\x00", b"MM\x00*")):
        return Kind.RAW_TIFF
    return None


class ObjectError(Exception):
    status = 400


class BadObjectId(ObjectError):
    status = 400


class TooLarge(ObjectError):
    status = 413


class NoSpace(ObjectError):
    status = 507


class WrongType(ObjectError):
    status = 415


class Busy(ObjectError):
    """Кусок этого объекта уже принимается другим запросом (повтор клиента, пока прежнее
    соединение ещё не порвалось)."""

    status = 409


class WrongOffset(ObjectError):
    status = 409

    def __init__(self, received: int) -> None:
        super().__init__(f"кусок должен начинаться с байта {received}")
        self.received = received


class HashMismatch(ObjectError):
    status = 422


class State(StrEnum):
    PRESENT = "present"
    PARTIAL = "partial"
    NEEDED = "needed"


@dataclass(frozen=True, slots=True)
class Status:
    state: State
    received: int = 0  # у partial — сколько принято; у present — размер
    size: int | None = None  # объявленный (partial) или настоящий (present)

    def json(self) -> dict[str, object]:
        return {"state": self.state.value, "offset": self.received, "size": self.size}


def _now() -> str:
    return datetime.now(UTC).isoformat()


class ChunkWriter:
    """Один принимаемый кусок: блоки пишутся в .part с нужного места по мере прихода;
    commit — fsync и запись в каталог, что принято; без commit принятое не меняется
    (обрыв посреди куска — продолжение с прежнего места)."""

    def __init__(
        self,
        store: ObjectStore,
        object_id: str,
        start: int,
        length: int,
        total: int,
        lock: threading.Lock,
    ) -> None:
        self.store, self.object_id = store, object_id
        self.start, self.length, self.total = start, length, total
        self.written = 0
        self.kind: Kind | None = None
        self._head = b""
        self._lock = lock
        self._held = True
        part = store._part(object_id)
        part.parent.mkdir(parents=True, exist_ok=True)
        self._file = part.open("r+b" if start else "wb")
        self._file.seek(start)

    def write(self, block: bytes) -> None:
        if self.written + len(block) > self.length:
            raise ObjectError("тело запроса длиннее объявленного куска")
        if self.start == 0 and self.kind is None:
            self._head += block[: SNIFF_BYTES - len(self._head)]
            if len(self._head) >= min(SNIFF_BYTES, self.total):
                self.kind = sniff(self._head)
                if self.kind is None:
                    raise WrongType("не снимок: JPEG, PNG, HEIC/HEIF или RAW")
        self._file.write(block)
        self.written += len(block)

    def commit(self, catalog: Catalog, *, device_id: str | None = None) -> Status:
        if self.written != self.length:
            raise ObjectError(f"кусок оборван: принято {self.written} из {self.length} байт")
        if self.start == 0 and self.kind is None:
            self.kind = sniff(self._head)
            if self.kind is None:
                raise WrongType("не снимок: JPEG, PNG, HEIC/HEIF или RAW")
        self._file.truncate()
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        received = self.start + self.length
        with catalog.transaction() as conn:
            conn.execute(
                "INSERT INTO object_parts (id, declared_size, received, updated_at)"
                " VALUES (?, ?, ?, ?) ON CONFLICT (id) DO UPDATE SET"
                " received = excluded.received, updated_at = excluded.updated_at",
                (self.object_id, self.total, received, _now()),
            )
        if received < self.total:
            return Status(State.PARTIAL, received, self.total)
        return self.store._finish(catalog, self.object_id, self.total, device_id)

    def close(self) -> None:
        """Отпустить объект (после commit или обрыва)."""
        if not self._file.closed:
            self._file.close()
        if self._held:  # отпустить ровно один раз: объект мог уже взять другой запрос
            self._held = False
            self._lock.release()


class ObjectStore:
    def __init__(
        self,
        data: DataDir,
        *,
        max_object_bytes: int,
        max_chunk_bytes: int,
        min_free_bytes: int = 1 << 30,
    ) -> None:
        self.data = data
        self.max_object_bytes = max_object_bytes
        self.max_chunk_bytes = max_chunk_bytes
        self.min_free_bytes = min_free_bytes
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    @staticmethod
    def check_id(object_id: str) -> str:
        if not OBJECT_ID.fullmatch(object_id):
            raise BadObjectId("адрес объекта — 32 шестнадцатеричных знака (BLAKE2b-128)")
        return object_id

    def path(self, object_id: str) -> Path:
        self.check_id(object_id)
        return self.data.objects / object_id[:2] / object_id[2:4] / object_id

    @staticmethod
    def rel(object_id: str) -> str:
        """Адрес внутри хранилища — rel_path кадра загруженной съёмки."""
        return f"{object_id[:2]}/{object_id[2:4]}/{object_id}"

    def _part(self, object_id: str) -> Path:
        return self.data.parts / f"{object_id}.part"

    def _lock(self, object_id: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(object_id, threading.Lock())

    def free_bytes(self) -> int:
        import shutil

        return shutil.disk_usage(self.data.objects).free

    def ensure_space(self, needed: int) -> None:
        """Места хватит на needed байт и останется запас: забитый до нуля диск роняет и
        каталог SQLite, а в нём решения людей."""
        free = self.free_bytes()
        if free - needed < self.min_free_bytes:
            raise NoSpace(
                f"на диске сервера мало места: свободно {free >> 20} МБ, нужно {needed >> 20} МБ"
                f" и запас {self.min_free_bytes >> 20} МБ"
            )

    def status(self, catalog: Catalog, object_id: str) -> Status:
        self.check_id(object_id)
        row = catalog.fetch_one("SELECT byte_size FROM objects WHERE id = ?", (object_id,))
        if row is not None and self.path(object_id).is_file():
            return Status(State.PRESENT, row["byte_size"], row["byte_size"])
        part = catalog.fetch_one(
            "SELECT declared_size, received FROM object_parts WHERE id = ?", (object_id,)
        )
        if part is not None and self._part(object_id).is_file():
            return Status(State.PARTIAL, part["received"], part["declared_size"])
        return Status(State.NEEDED)

    def statuses(self, catalog: Catalog, object_ids: Sequence[str]) -> dict[str, Status]:
        """Состояния многих объектов разом (пакет на тысячи файлов — не тысячи запросов)."""
        present: dict[str, int] = {}
        partial: dict[str, tuple[int, int]] = {}
        for chunk in _chunks(object_ids, 500):
            marks = ",".join("?" * len(chunk))
            for r in catalog.fetch(
                f"SELECT id, byte_size FROM objects WHERE id IN ({marks})", chunk
            ):
                present[r["id"]] = r["byte_size"]
            for r in catalog.fetch(
                f"SELECT id, declared_size, received FROM object_parts WHERE id IN ({marks})",
                chunk,
            ):
                partial[r["id"]] = (r["received"], r["declared_size"])
        out: dict[str, Status] = {}
        for object_id in object_ids:
            if object_id in present and self.path(object_id).is_file():
                out[object_id] = Status(State.PRESENT, present[object_id], present[object_id])
            elif object_id in partial and self._part(object_id).is_file():
                received, size = partial[object_id]
                out[object_id] = Status(State.PARTIAL, received, size)
            else:
                out[object_id] = Status(State.NEEDED)
        return out

    def begin(
        self, catalog: Catalog, object_id: str, start: int, length: int, total: int
    ) -> ChunkWriter | Status:
        """Начать приём куска [start, start + length) объекта размером total. Объект уже
        есть — его Status (повтор ничего не меняет); иначе ChunkWriter, который держит
        объект, пока его не закроют."""
        self.check_id(object_id)
        if total <= 0 or total > self.max_object_bytes:
            raise TooLarge(f"объект больше предела {self.max_object_bytes} байт")
        if length <= 0 or length > self.max_chunk_bytes:
            raise TooLarge(f"кусок пуст или больше предела {self.max_chunk_bytes} байт")
        if start < 0 or start + length > total:
            raise ObjectError("кусок выходит за объявленный размер")
        lock = self._lock(object_id)
        if not lock.acquire(blocking=False):
            raise Busy("кусок этого объекта уже принимается — повторите, когда он закончится")
        handed = False
        try:
            current = self.status(catalog, object_id)
            if current.state is State.PRESENT:
                return current
            if current.state is State.PARTIAL and current.size != total:
                raise ObjectError("размер объекта не совпадает с объявленным раньше")
            received = current.received if current.state is State.PARTIAL else 0
            if start != received:
                raise WrongOffset(received)
            self.ensure_space(length)
            writer = ChunkWriter(self, object_id, start, length, total, lock)
            handed = True
            return writer
        finally:
            if not handed:
                lock.release()

    def write(
        self,
        catalog: Catalog,
        object_id: str,
        start: int,
        total: int,
        chunk: bytes,
        *,
        device_id: str | None = None,
    ) -> Status:
        """Принять кусок целиком из памяти (команды и тесты; сеть идёт через begin)."""
        writer = self.begin(catalog, object_id, start, len(chunk), total)
        if isinstance(writer, Status):
            return writer
        try:
            writer.write(chunk)
            return writer.commit(catalog, device_id=device_id)
        finally:
            writer.close()

    def _finish(
        self, catalog: Catalog, object_id: str, total: int, device_id: str | None
    ) -> Status:
        part = self._part(object_id)
        digest = hashlib.blake2b(digest_size=16)
        with part.open("rb") as f:
            head = f.read(SNIFF_BYTES)
            digest.update(head)
            while block := f.read(1 << 20):
                digest.update(block)
        if digest.hexdigest() != object_id:
            part.unlink(missing_ok=True)
            with catalog.transaction() as conn:
                conn.execute("DELETE FROM object_parts WHERE id = ?", (object_id,))
            raise HashMismatch("содержимое не совпало с адресом (BLAKE2b-128): загрузите заново")
        kind = sniff(head)
        target = self.path(object_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part, target)  # атомарно: объект либо целый, либо его нет
        with catalog.transaction() as conn:
            conn.execute("DELETE FROM object_parts WHERE id = ?", (object_id,))
            conn.execute(
                "INSERT INTO objects (id, byte_size, created_at, device_id, kind)"
                " VALUES (?, ?, ?, ?, ?) ON CONFLICT (id) DO NOTHING",
                (object_id, total, _now(), device_id, kind.value if kind else None),
            )
        return Status(State.PRESENT, total, total)

    def collect_garbage(
        self, catalog: Catalog, *, cancelled: Callable[[], bool] = lambda: False
    ) -> dict[str, int]:
        """Убрать то, на что ничто не ссылается: объекты без кадра в загруженной съёмке и без
        открытого пакета, куски старше недели, файлы без записи в каталоге (сбой между
        переносом и записью). Пакеты, молчащие дольше недели, закрываются как брошенные.
        Решения и разметка живут в каталоге — очистка их не трогает."""
        cutoff = (datetime.now(UTC) - PART_TTL).isoformat()
        with catalog.transaction() as conn:
            abandoned = conn.execute(
                "UPDATE batches SET state = 'aborted'"
                " WHERE state = 'open' AND coalesce(updated_at, created_at) < ?",
                (cutoff,),
            ).rowcount
        used = {
            r["rel_path"].rsplit("/", 1)[-1]
            for r in catalog.fetch(
                "SELECT l.rel_path FROM photo_locations AS l JOIN shoots AS s"
                " ON s.id = l.shoot_id WHERE s.kind = 'upload'"
            )
        }
        used |= {
            r["object_id"]
            for r in catalog.fetch(
                "SELECT f.object_id FROM batch_files AS f JOIN batches AS b"
                " ON b.id = f.batch_id WHERE b.state = 'open' AND f.object_id IS NOT NULL"
            )
        }
        removed = freed = parts = strays = 0
        for row in catalog.fetch("SELECT id, byte_size FROM objects"):
            if cancelled():
                break
            if row["id"] in used:
                continue
            with self._lock(row["id"]):
                self.path(row["id"]).unlink(missing_ok=True)
                with catalog.transaction() as conn:
                    conn.execute("DELETE FROM objects WHERE id = ?", (row["id"],))
            removed += 1
            freed += row["byte_size"]
        for row in catalog.fetch("SELECT id FROM object_parts WHERE updated_at < ?", (cutoff,)):
            if row["id"] in used:
                continue  # пакет ещё открыт: докачают
            with self._lock(row["id"]):
                part = self._part(row["id"])
                freed += part.stat().st_size if part.exists() else 0
                part.unlink(missing_ok=True)
                with catalog.transaction() as conn:
                    conn.execute("DELETE FROM object_parts WHERE id = ?", (row["id"],))
            parts += 1
        # файлы без записи: старше суток, чтобы не задеть объект, который прямо сейчас
        # переносится из .parts (запись в каталог идёт сразу за переносом)
        known = {r["id"] for r in catalog.fetch("SELECT id FROM objects")}
        known_parts = {r["id"] for r in catalog.fetch("SELECT id FROM object_parts")}
        old = time.time() - STRAY_AGE_S
        for path in self.data.objects.glob("??/??/*"):
            if path.name not in known and path.is_file() and path.stat().st_mtime < old:
                freed += path.stat().st_size
                path.unlink(missing_ok=True)
                strays += 1
        for path in self.data.parts.glob("*.part"):
            if path.stem not in known_parts and path.stat().st_mtime < old:
                freed += path.stat().st_size
                path.unlink(missing_ok=True)
                strays += 1
        return {
            "objects": removed,
            "parts": parts,
            "strays": strays,
            "bytes": freed,
            "abandoned_batches": abandoned,
        }
