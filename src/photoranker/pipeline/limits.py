"""Пределы рабочих процессов, читающих недоверенные файлы (docs/SERVER.md, раздел 9).

Файл из сети может быть «бомбой распаковки» или ронять декодер. Поэтому декодирование и
чтение метаданных идут в отдельных процессах с пределом адресного пространства
(RLIMIT_AS): превысивший его процесс получает MemoryError (или падает), а не съедает
память сервера. В Windows RLIMIT нет — там остаются пределы пикселей и размера файла.

Предел — сверх того, что процесс уже занял библиотеками: их пулы потоков (OpenBLAS в
OpenCV и в numpy, арены malloc на каждый поток) резервируют адресное пространство по
числу ядер — на 24 потоках 4,1 ГиБ ещё до чтения файла, а резидентно из них десятки
мегабайт. Абсолютный предел ронял бы на такой машине каждый процесс, а не бомбу."""

import importlib
import mmap
import os
import re
import select
import sys
import threading
import time

_UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


def parse_size(text: str) -> int:
    """«8G», «512M», «1073741824» → байты (двоичные единицы, как у free и ulimit)."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?)(?:i?B)?\s*", text, re.IGNORECASE)
    if m is None:
        raise ValueError(f"не размер: {text!r} (например 8G, 512M)")
    return int(float(m.group(1)) * _UNITS[m.group(2).upper()])


# Библиотеки, которые декодирование всё равно загрузит, — до предела: их резерв адресного
# пространства растёт с числом ядер и в предел на сам файл не входит.
PRELOAD = ("numpy", "cv2")


def address_space() -> int:
    """Адресное пространство процесса (VmSize), байт; 0 — не узнать (не Linux)."""
    try:
        with open("/proc/self/statm", "rb") as f:
            pages = int(f.read().split()[0])
    except OSError, ValueError, IndexError:
        return 0
    return pages * mmap.PAGESIZE


def limit_memory(max_bytes: int | None) -> None:
    """Предел адресного пространства этого процесса — max_bytes сверх уже занятого
    библиотеками (PRELOAD); None — без предела."""
    if max_bytes is None or os.name == "nt":
        return
    import resource

    for module in PRELOAD:
        importlib.import_module(module)
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    wanted = address_space() + max_bytes
    soft = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
    resource.setrlimit(resource.RLIMIT_AS, (soft, hard))


def watch_parent(main: int | None = None) -> None:
    """Рабочий процесс (анализ, импорт, проверка загрузок, миниатюры) завершается вместе с
    главным процессом main (по умолчанию — родителем): в Windows дочерние процессы не умирают
    с родителем, а очередь пула держит у ребёнка и пишущий конец канала — конца канала он не
    дождётся, и рабочие процессы убитого сервера жили бы вечно (так копились сироты после
    аварийной остановки). Пул передаёт PID главного процесса явно: в Linux с Python 3.14 пулы
    запускаются через forkserver, и родитель рабочего — он, а не главный. Поток ждёт смерти
    главного (описатель процесса в Windows, pidfd в Linux, иначе — опрос раз в секунду) и
    завершает процесс."""
    pid = os.getppid() if main is None else main
    if sys.platform == "win32":
        import ctypes

        synchronize, infinite = 0x00100000, 0xFFFFFFFF
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return

        def wait() -> None:
            kernel32.WaitForSingleObject(handle, infinite)
            os._exit(1)

    else:
        fd: int | None = None
        if hasattr(os, "pidfd_open"):
            try:
                fd = os.pidfd_open(pid)
            except OSError:  # старое ядро или процесса уже нет
                fd = None

        def wait() -> None:
            if fd is not None:
                select.select([fd], [], [])  # готов к чтению — процесс завершился
                os._exit(1)
            while True:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    os._exit(1)
                except PermissionError:  # процесс есть, но чужой — PID занял другой
                    os._exit(1)
                time.sleep(1.0)

    threading.Thread(target=wait, name="parent-watch", daemon=True).start()


def sandbox_init(max_bytes: int | None, main: int | None = None) -> None:
    """Инициализатор процесса проверки загрузок: предел памяти и смерть вместе с главным."""
    limit_memory(max_bytes)
    watch_parent(main)
