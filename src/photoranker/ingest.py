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
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from photoranker.domain.photo import PhotoId, PhotoLocation, PhotoRecord, Shoot
from photoranker.imaging.exif import HEADER_VERSION, read_header
from photoranker.imaging.sniff import RAW_SUFFIXES
from photoranker.storage.catalog import Catalog

SUPPORTED_SUFFIXES = (
    frozenset({".jpg", ".jpeg", ".png", ".heic", ".heif", ".hif", ".avif"}) | RAW_SUFFIXES
)
LOCAL_DEVICE = "local"  # «устройство» папки на диске сервера — этот компьютер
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


def scan(root: Path) -> Iterator[str]:
    """Пути поддерживаемых файлов относительно root (через «/»), без скрытых файлов и папок."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if not name.startswith(".") and Path(name).suffix.lower() in SUPPORTED_SUFFIXES:
                yield (Path(dirpath) / name).relative_to(root).as_posix()


def _read(
    root: Path, shoot: Shoot, rel: str, stat: os.stat_result, known: PhotoId | None = None
) -> tuple[PhotoRecord, PhotoLocation]:
    """Заголовок и хэш файла; known — хэш уже известен (файл не менялся, перечитывается
    только заголовок прежней версии чтения)."""
    path = root / rel
    header = read_header(path, mtime=stat.st_mtime)
    photo_id = known or content_id(path)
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
    root: Path, shoot: Shoot, items: list[_Todo], workers: int
) -> Iterator[tuple[str, _Result]]:
    """Заголовки RAW — в пуле процессов. Пул сломался (процесс упал на файле) — оставшиеся
    файлы читаются по одному в песочнице: упавший и там — в failed, остальные — как обычно."""
    if not items:
        return
    crashed: list[_Todo] = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(items)))) as pool:
        futures = [
            (rel, stat, known, pool.submit(_read_safely, root, shoot, rel, stat, known))
            for rel, stat, known in items
        ]
        for rel, stat, known, fut in futures:
            try:
                yield rel, fut.result()
            except BrokenProcessPool:
                crashed.append((rel, stat, known))
    if not crashed:
        return
    from photoranker.pipeline.sandbox import Sandbox, SandboxError

    sandbox = Sandbox(max_memory=None, timeout_s=300)
    try:
        for rel, stat, known in crashed:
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
) -> tuple[Shoot, IngestReport]:
    """Импортировать папку как съёмку name (по умолчанию — имя папки).

    Чтение и хэширование идут в потоках: это ввод-вывод и hashlib, которые отпускают GIL;
    заголовки RAW — в процессах (см. начало модуля)."""
    root = root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    name = name or root.name
    shoot = catalog.shoot_by_name(name)
    if shoot is None:
        shoot = catalog.create_shoot(name, root)
    elif shoot.root != root:
        raise ShootRootMismatchError(f"съёмка {name!r} уже привязана к {shoot.root}")

    report = IngestReport()
    known = {loc.rel_path: loc for loc in catalog.locations(shoot.id)}
    frames, companions = split_raw(list(scan(root)))
    report.raw_companions = len(companions)
    stale = {loc.rel_path for loc in catalog.stale_headers(HEADER_VERSION, shoot.id)}
    seen: set[str] = set()
    todo: list[_Todo] = []
    for rel in frames:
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
        for rel, result in pool.map(read_one, plain):
            take(rel, result)
    for rel, result in _read_raws(root, shoot, raws, threads):
        take(rel, result)
    catalog.put_photos(batch, header_version=HEADER_VERSION)

    gone = sorted(set(known) - seen)
    if gone:
        catalog.remove_locations(shoot.id, gone)
        report.removed = len(gone)
    _record_companions(catalog, shoot, root, companions)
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
            (r[0], r[1])
            for r in conn.execute(
                "SELECT client_path, photo_id FROM client_files"
                " WHERE shoot_id = ? AND device_id = ? AND role = 'raw'",
                (shoot.id, LOCAL_DEVICE),
            )
        }
        after = {(r[2], r[3]) for r in rows}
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
        catalog.mark_changes(conn, shoot.id, photos={pid for _, pid in before ^ after} & present)
