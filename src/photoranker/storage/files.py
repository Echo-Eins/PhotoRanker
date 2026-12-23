"""Копирование экспорта: проверенные байты, без перехода по ссылкам и без перезаписи.

На POSIX каталог назначения удерживается дескриптором: подмена одного из его предков
после проверки не перенаправит запись. Публикация — атомарная операция no-replace,
включая файловые системы без жёстких ссылок (renameat2 в Linux, rename в Windows).
"""

import contextlib
import ctypes
import errno
import hashlib
import os
import secrets
import stat
import sys
from collections.abc import Iterator
from pathlib import Path, PureWindowsPath
from typing import Literal

type CopyOutcome = Literal["copied", "same", "conflict"]


class SourceChangedError(ValueError):
    """Содержимое или размер файла изменились после импорта."""


_CHUNK = 1 << 20
# Windows не умеет utime(follow_symlinks=False) — NotImplementedError. Там это и не нужно:
# временный файл создан здесь же (O_EXCL, случайное имя) в папке, проверенной на ссылки.
_UTIME_NOFOLLOW = os.utime in os.supports_follow_symlinks


@contextlib.contextmanager
def _directory(root: Path, parts: tuple[str, ...]) -> Iterator[tuple[Path, int | None]]:
    root.mkdir(parents=True, exist_ok=True)
    parent = root
    fd = None
    try:
        if os.name == "posix":
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            fd = os.open(root, flags)
            for part in parts:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, dir_fd=fd)
                child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
                parent /= part
        else:
            for part in parts:
                parent /= part
                parent.mkdir(exist_ok=True)
                if parent.is_symlink() or parent.is_junction() or not parent.is_dir():
                    raise ValueError(f"папка экспорта содержит ссылку: {parent}")
        yield parent, fd
    finally:
        if fd is not None:
            os.close(fd)


def _publish(source: Path | str, target: Path | str, fd: int | None) -> None:
    """Атомарно создать имя; существующий файл, каталог или ссылка — FileExistsError."""
    if sys.platform == "linux":
        libc = ctypes.CDLL(None, use_errno=True)
        rename = getattr(libc, "renameat2", None)
        if rename is not None:
            rename.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            rename.restype = ctypes.c_int
            at = fd if fd is not None else -100  # AT_FDCWD
            if rename(at, os.fsencode(source), at, os.fsencode(target), 1) == 0:
                return
            code = ctypes.get_errno()
            if code not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
                raise OSError(code, os.strerror(code), str(target))
    elif os.name == "nt":
        os.rename(source, target)  # Windows не заменяет существующее назначение
        return
    # Без no-replace rename: жёсткая ссылка тоже публикует имя атомарно. Если том
    # не умеет ни того, ни другого, безопаснее явная ошибка, чем частичная копия
    # под окончательным именем или перезапись файла между exists() и rename().
    os.link(source, target, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
    os.unlink(source, dir_fd=fd)


def _existing(target: Path | str, fd: int | None, digest: str, size: int) -> CopyOutcome | None:
    try:
        meta = os.stat(target, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(meta.st_mode) or meta.st_size != size:
        return "conflict"
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        with os.fdopen(os.open(target, flags, dir_fd=fd), "rb") as stream:
            if (os.fstat(stream.fileno()).st_dev, os.fstat(stream.fileno()).st_ino) != (
                meta.st_dev,
                meta.st_ino,
            ):
                return "conflict"
            found = hashlib.file_digest(stream, lambda: hashlib.blake2b(digest_size=16))
    except OSError:
        return "conflict"
    return "same" if found.hexdigest() == digest else "conflict"


def copy_verified(source: Path, root: Path, name: str, expected: str | None) -> CopyOutcome:
    """Один файл; expected — хэш каталога, None — спутник RAW без сохранённого хэша."""
    rel = Path(name)
    if (
        not rel.parts
        or rel.is_absolute()
        or PureWindowsPath(name).anchor
        or ".." in rel.parts
        or "\\" in name
    ):
        raise ValueError(f"имя выходит за папку экспорта: {name}")
    with _directory(root, rel.parts[:-1]) as (parent, directory):
        tmp_name = f".photoranker-{secrets.token_hex(16)}.part"
        tmp: Path | str = tmp_name if directory is not None else parent / tmp_name
        target: Path | str = rel.name if directory is not None else parent / rel.name
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        handle = os.open(tmp, flags, 0o600, dir_fd=directory)
        try:
            with os.fdopen(handle, "wb") as output, source.open("rb") as input_file:
                before = os.fstat(input_file.fileno())
                digest = hashlib.blake2b(digest_size=16)
                size = 0
                while block := input_file.read(_CHUNK):
                    output.write(block)
                    digest.update(block)
                    size += len(block)
                after = os.fstat(input_file.fileno())
                hashed = digest.hexdigest()
                if (
                    (expected and hashed != expected)
                    or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
                    or size != before.st_size
                ):
                    raise SourceChangedError(f"исходный файл изменился; повторите импорт: {source}")
                output.flush()
                os.fsync(output.fileno())
            os.utime(
                tmp,
                ns=(before.st_atime_ns, before.st_mtime_ns),
                dir_fd=directory,
                follow_symlinks=not _UTIME_NOFOLLOW,
            )
            existing = _existing(target, directory, hashed, size)
            if existing is not None:
                return existing
            try:
                _publish(tmp, target, directory)
            except FileExistsError:
                return _existing(target, directory, hashed, size) or "conflict"
            if directory is not None:
                os.fsync(directory)
            return "copied"
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp, dir_fd=directory)
