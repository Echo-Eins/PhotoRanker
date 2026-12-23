"""Импорт съёмки: обход папки, хэш содержимого, заголовок, запись в каталог.

Файл, у которого размер и время изменения совпадают с каталогом, не перечитывается.
Исчезнувшие файлы убираются из съёмки (результаты анализа остаются в кэше: файл может
вернуться). Оригиналы только читаются.

Форматы: JPEG, PNG, HEIC/HEIF, AVIF и RAW. RAW рядом с JPEG или HEIC того же имени в той же
папке — не отдельный кадр, а спутник (PLATFORM, раздел 3.2): анализируется JPEG, а RAW
записывается в файлы кадра (client.files манифеста, роль raw), чтобы раскладка переносила
их вместе. Съёмка только в RAW — кадры из RAW (imaging/raw.py). Заголовки RAW читают exiv2 и
LibRaw — разбор чужих байтов в C++, поэтому в пуле процессов: упавший на файле процесс не
роняет импорт, файл попадает в failed.
"""

import hashlib
import os
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from photoranker.domain.photo import PhotoId, PhotoLocation, PhotoRecord, Shoot, ShootKind
from photoranker.imaging.exif import HEADER_VERSION, read_header
from photoranker.imaging.sniff import RAW_SUFFIXES
from photoranker.pipeline.limits import watch_parent
from photoranker.storage.catalog import Catalog

SUPPORTED_SUFFIXES = (
    frozenset({".jpg", ".jpeg", ".png", ".heic", ".heif", ".hif", ".avif"}) | RAW_SUFFIXES
)
LOCAL_DEVICE = "local"  # «устройство» папки на диске сервера — этот компьютер
# Служебные папки файловых систем в корне тома: своих кадров в них нет, а читать их обычному
# пользователю нельзя (lost+found в ext4 — только root, System Volume Information в NTFS —
# только SYSTEM) — импорт корня диска иначе падал бы на них. Остальные нечитаемые папки
# по-прежнему останавливают импорт: их кадры не должны считаться удалёнными.
SYSTEM_DIRS = frozenset({"lost+found", "system volume information", "$recycle.bin"})
_CHUNK = 1 << 20


class ShootRootMismatchError(ValueError):
    pass


@dataclass(slots=True)
class IngestReport:
    added: int = 0  # новые или изменившиеся файлы
    unchanged: int = 0
    removed: int = 0
    raw_companions: int = 0  # RAW рядом с JPEG того же кадра: спутники, не кадры
    reread: int = 0  # заголовки, перечитанные новой версией чтения (без хэширования)
    failed: list[tuple[str, str]] = field(default_factory=list)  # (путь, причина)


def content_id(path: Path) -> PhotoId:
    """BLAKE2b-128 содержимого файла."""
    digest = hashlib.blake2b(digest_size=16)
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return PhotoId(digest.hexdigest())


def scan(root: Path, check: Callable[[], None] = lambda: None) -> Iterator[str]:
    """Полный обход или ошибка: непроходимая папка не означает удаление её кадров."""

    def onerror(error: OSError) -> None:
        raise error

    for dirpath, dirnames, filenames in os.walk(root, onerror=onerror):
        check()
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d.lower() not in SYSTEM_DIRS
        )
        for name in sorted(filenames):
            if not name.startswith(".") and Path(name).suffix.lower() in SUPPORTED_SUFFIXES:
                yield (Path(dirpath) / name).relative_to(root).as_posix()


def relocate(catalog: Catalog, shoot: Shoot, root: Path, check: Callable[[], None]) -> None:
    """Сверить доступные оригиналы по содержимому перед сменой корня съёмки."""
    root = root.resolve(strict=True)
    if shoot.kind is not ShootKind.PATH or not root.is_dir():
        raise ValueError("перемещать можно только съёмку из папки")
    if root == shoot.root:
        return
    expected: dict[str, set[str]] = {}
    for row in catalog.fetch(
        "SELECT rel_path, photo_id FROM unavailable WHERE shoot_id=?", (shoot.id,)
    ):
        expected.setdefault(row["rel_path"], set()).add(row["photo_id"])
    for loc in catalog.locations(shoot.id):
        expected[loc.rel_path] = {loc.photo}
    matched = False
    for rel, ids in expected.items():
        check()
        try:
            digest = content_id(root / rel)
        except FileNotFoundError:
            continue
        if digest not in ids:
            raise ValueError(f"содержимое файла не совпадает с каталогом: {rel}")
        matched = True
    if not matched:
        raise ValueError("в новой папке нет совпадающих оригиналов")
    with catalog.transaction() as conn:
        updated = conn.execute(
            "UPDATE shoots SET root=?, revision=revision+1 WHERE id=? AND root=? AND revision=?",
            (str(root), shoot.id, str(shoot.root), shoot.revision),
        )
        if not updated.rowcount:
            raise ValueError("съёмка изменилась во время проверки папки")


def _read(
    root: Path, shoot: Shoot, rel: str, stat: os.stat_result, known: PhotoId | None = None
) -> tuple[PhotoRecord, PhotoLocation]:
    """Заголовок и хэш файла; known — хэш уже известен (файл не менялся, перечитывается
    только заголовок прежней версии чтения)."""
    path = root / rel
    header = read_header(path, mtime=stat.st_mtime)
    photo_id = known or content_id(path)
    after = path.stat()
    if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise OSError(f"файл изменился во время чтения: {path}")
    record = PhotoRecord(
        id=photo_id,
        format=header.format,
        byte_size=stat.st_size,
        stored_size=header.stored_size,
        orientation=header.orientation,
        capture=header.capture,
    )
    return record, PhotoLocation(shoot.id, rel, photo_id, stat.st_size, stat.st_mtime_ns)


def split_raw(rels: list[str]) -> tuple[list[str], dict[str, str]]:
    """Кадры и спутники: RAW рядом с JPEG (или HEIC, PNG) того же имени в той же папке —
    спутник этого файла, а не отдельный кадр. Возвращает (кадры по порядку, RAW → его кадр)."""
    groups: dict[tuple[str, str], list[str]] = {}
    for rel in rels:
        parent, _, name = rel.rpartition("/")
        groups.setdefault((parent, name.rsplit(".", 1)[0].lower()), []).append(rel)
    companions: dict[str, str] = {}
    for group in groups.values():
        raws = [r for r in group if _is_raw(r)]
        others = [r for r in group if not _is_raw(r)]
        if raws and others:
            primary = min(others, key=lambda r: (_PRIMARY_ORDER.get(_suffix(r), 9), r))
            companions.update(dict.fromkeys(raws, primary))
    return [r for r in rels if r not in companions], companions


_PRIMARY_ORDER = {".jpg": 0, ".jpeg": 0, ".heic": 1, ".heif": 1, ".hif": 1, ".avif": 2, ".png": 3}


def _suffix(rel: str) -> str:
    return Path(rel).suffix.lower()


def _is_raw(rel: str) -> bool:
    return _suffix(rel) in RAW_SUFFIXES


def _read_safely(
    root: Path, shoot: Shoot, rel: str, stat: os.stat_result, known: PhotoId | None = None
) -> tuple[PhotoRecord, PhotoLocation] | str:
    try:
        return _read(root, shoot, rel, stat, known)
    except Exception as exc:  # битый файл не должен останавливать импорт
        return f"{type(exc).__name__}: {exc}"


type _Result = tuple[PhotoRecord, PhotoLocation] | str
type _Todo = tuple[str, os.stat_result, PhotoId | None]  # путь, stat, известный хэш


def _read_raws(
    root: Path,
    shoot: Shoot,
    items: list[_Todo],
    workers: int,
    check: Callable[[], None] = lambda: None,
) -> Iterator[tuple[str, _Result]]:
    """RAW: ограниченная очередь, проверка остановки и срок 5 минут на заголовок.

    Упавший или зависший пул изолируется; оставшиеся файлы проверяются по одному.
    Остановка не ждёт завершения тысяч уже поставленных декодирований.
    """
    if not items:
        return
    count = max(1, min(workers, len(items)))
    pool = ProcessPoolExecutor(max_workers=count, initializer=watch_parent, initargs=(os.getpid(),))
    remaining = iter(items)
    pending: deque[tuple[_Todo, Future[_Result]]] = deque()
    crashed: list[_Todo] = []
    broken = False

    def submit_one() -> None:
        nonlocal broken
        if (item := next(remaining, None)) is not None:
            rel, stat, known = item
            try:
                pending.append((item, pool.submit(_read_safely, root, shoot, rel, stat, known)))
            except BrokenProcessPool:
                crashed.append(item)
                broken = True

    try:
        for _ in range(count * 2):
            submit_one()
            if broken:
                break
        while pending and not broken:
            item, future = pending[0]
            deadline = time.monotonic() + 300
            try:
                while True:
                    check()
                    try:
                        result = future.result(timeout=0.25)
                        break
                    except TimeoutError:
                        if time.monotonic() >= deadline:
                            raise
            except BrokenProcessPool, TimeoutError:
                broken = True
                break
            pending.popleft()
            yield item[0], result
            submit_one()
        if broken:
            crashed.extend(item for item, _ in pending)
            crashed.extend(remaining)
            pool.terminate_workers()
    except BaseException:
        pool.terminate_workers()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if not crashed:
        return
    from photoranker.pipeline.sandbox import Sandbox, SandboxError

    sandbox = Sandbox(max_memory=None, timeout_s=300)
    try:
        for rel, stat, known in crashed:
            check()
            try:
                yield rel, sandbox.call(_read_safely, root, shoot, rel, stat, known)
            except SandboxError as e:
                yield rel, f"чтение RAW: {e}"
    finally:
        sandbox.close()


def ingest_directory(
    catalog: Catalog,
    root: Path,
    name: str | None = None,
    *,
    threads: int = 4,
    progress: Callable[[int, int], None] | None = None,
    check: Callable[[], None] = lambda: None,
) -> tuple[Shoot, IngestReport]:
    """Импортировать папку как съёмку name (по умолчанию — имя папки).

    Чтение и хэширование идут в потоках: это ввод-вывод и hashlib, которые отпускают GIL;
    заголовки RAW — в процессах (см. начало модуля)."""
    root = root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    # До любых записей: os.walk по умолчанию молча пропускает ошибки доступа. Удалять
    # «пропавшие» кадры можно лишь после полного успешного обхода.
    frames, companions = split_raw(list(scan(root, check)))
    name = name or root.name
    shoot = catalog.shoot_by_name(name)
    if shoot is None:
        shoot = catalog.create_shoot(name, root)
    elif shoot.root != root:
        raise ShootRootMismatchError(f"съёмка {name!r} уже привязана к {shoot.root}")

    report = IngestReport()
    known = {loc.rel_path: loc for loc in catalog.locations(shoot.id)}
    report.raw_companions = len(companions)
    stale = {loc.rel_path for loc in catalog.stale_headers(HEADER_VERSION, shoot.id)}
    seen: set[str] = set()
    todo: list[_Todo] = []
    for rel in frames:
        check()
        seen.add(rel)
        stat = (root / rel).stat()
        loc = known.get(rel)
        if loc is not None and loc.byte_size == stat.st_size and loc.mtime_ns == stat.st_mtime_ns:
            report.unchanged += 1
            if rel in stale:  # прочитан прежней версией: перечитать заголовок, хэш известен
                todo.append((rel, stat, loc.photo))
                report.reread += 1
        else:
            todo.append((rel, stat, None))
    plain = [t for t in todo if not _is_raw(t[0])]
    raws = [t for t in todo if _is_raw(t[0])]

    def read_one(item: _Todo) -> tuple[str, _Result]:
        rel, stat, known_id = item
        return rel, _read_safely(root, shoot, rel, stat, known_id)

    batch: list[tuple[PhotoRecord, PhotoLocation]] = []
    done = 0

    def take(rel: str, result: _Result) -> None:
        nonlocal done
        check()
        if isinstance(result, str):
            report.failed.append((rel, result))
        else:
            batch.append(result)
            if rel not in stale or rel not in known:
                report.added += 1
        if len(batch) >= 256:
            catalog.put_photos(batch, header_version=HEADER_VERSION)
            batch.clear()
        done += 1
        if progress is not None:
            progress(done, len(todo))

    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        for rel, result in pool.map(read_one, plain, buffersize=max(1, threads * 2)):
            take(rel, result)
    for rel, result in _read_raws(root, shoot, raws, threads, check):
        take(rel, result)
    catalog.put_photos(batch, header_version=HEADER_VERSION)

    # Проверить спутники до удаления записей: исчезнувший во время чтения RAW —
    # ошибка импорта, а не основание удалять решения по остальным кадрам.
    check()
    _record_companions(catalog, shoot, root, companions)
    gone = sorted(set(known) - seen)
    if gone:
        catalog.remove_locations(shoot.id, gone)
        report.removed = len(gone)
    return shoot, report


def _record_companions(
    catalog: Catalog, shoot: Shoot, root: Path, companions: dict[str, str]
) -> None:
    """RAW-спутники — в файлы кадра этого компьютера (client_files, роль raw). Их не
    хэшируют: RAW не анализируется, а 30–90 МБ на кадр сделали бы импорт в разы дольше."""
    photo_of = {loc.rel_path: loc.photo for loc in catalog.locations(shoot.id)}
    rows = []
    for raw_rel, primary in sorted(companions.items()):
        pid = photo_of.get(primary)
        if pid is None:
            continue  # JPEG не прочитался — и спутника нет
        st = (root / raw_rel).stat()
        mtime = datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds")
        rows.append((shoot.id, LOCAL_DEVICE, raw_rel, pid, "", "raw", st.st_size, mtime))
    with catalog.transaction() as conn:
        before = {
            (r[0], r[1], r[2], r[3])
            for r in conn.execute(
                "SELECT client_path, photo_id, byte_size, mtime FROM client_files"
                " WHERE shoot_id = ? AND device_id = ? AND role = 'raw'",
                (shoot.id, LOCAL_DEVICE),
            )
        }
        after = {(r[2], r[3], r[6], r[7]) for r in rows}
        if before == after:
            return
        conn.execute(
            "DELETE FROM client_files WHERE shoot_id = ? AND device_id = ? AND role = 'raw'",
            (shoot.id, LOCAL_DEVICE),
        )
        conn.executemany(
            "INSERT INTO client_files (shoot_id, device_id, client_path, photo_id, content_id,"
            " role, byte_size, mtime) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        present = set(photo_of.values())
        catalog.mark_changes(conn, shoot.id, photos={r[1] for r in before ^ after} & present)
