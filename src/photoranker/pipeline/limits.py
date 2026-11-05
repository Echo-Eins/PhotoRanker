"""Пределы рабочих процессов, читающих недоверенные файлы (docs/SERVER.md, раздел 9).

Файл из сети может быть «бомбой распаковки» или ронять декодер. Поэтому декодирование и
чтение метаданных идут в отдельных процессах с пределом памяти: превысивший его процесс
получает MemoryError (или падает), а не съедает память сервера. В Linux и macOS это
предел адресного пространства (RLIMIT_AS); в Windows RLIMIT нет — предел выделенной
(закоммиченной) памяти процесса ставит Job Object (JOB_OBJECT_LIMIT_PROCESS_MEMORY), в
который процесс помещает сам себя; вложенные задания Windows допускает с 8-й версии, и
предел работает и под службой или пулом, которые сами в задании.

Предел — сверх того, что процесс уже занял библиотеками: их пулы потоков (OpenBLAS в
OpenCV и в numpy, арены malloc на каждый поток) резервируют адресное пространство по
числу ядер — на 24 потоках 4,1 ГиБ ещё до чтения файла, а резидентно из них десятки
мегабайт. Абсолютный предел ронял бы на такой машине каждый процесс, а не бомбу."""

import importlib
import logging
import mmap
import os
import re
import select
import sys
import threading
import time

log = logging.getLogger(__name__)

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
    """Занятая процессом память, с которой считается предел: Linux — адресное
    пространство (VmSize); Windows — выделенная память процесса (PrivateUsage, её и
    ограничивает Job Object); 0 — не узнать (macOS)."""
    if sys.platform == "win32":
        return _private_bytes()
    try:
        with open("/proc/self/statm", "rb") as f:
            pages = int(f.read().split()[0])
    except OSError, ValueError, IndexError:
        return 0
    return pages * mmap.PAGESIZE


def limit_memory(max_bytes: int | None) -> None:
    """Предел памяти этого процесса — max_bytes сверх уже занятого библиотеками (PRELOAD);
    None — без предела."""
    if max_bytes is None:
        return
    for module in PRELOAD:
        importlib.import_module(module)
    wanted = address_space() + max_bytes
    if sys.platform == "win32":
        _limit_job_memory(wanted)
        return
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    soft = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
    resource.setrlimit(resource.RLIMIT_AS, (soft, hard))


_job: object = None  # описатель задания Windows: живёт, пока жив процесс


def _private_bytes() -> int:
    """Windows: выделенная память процесса (PrivateUsage из GetProcessMemoryInfo)."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = (
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        )

    psapi = ctypes.WinDLL("psapi", use_last_error=True)  # type: ignore[attr-defined]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ok = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    return int(counters.PrivateUsage) if ok else 0


def _limit_job_memory(limit: int) -> None:
    """Windows: этот процесс — в новое задание с пределом выделенной памяти limit байт.
    Не вышло (старая система, запрет вложенных заданий) — без предела, с записью в журнал:
    остаются пределы пикселей и размера файла."""
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = (
            ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
            ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        )

    class IoCounters(ctypes.Structure):
        _fields_ = tuple((name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        ))  # fmt: skip

    class ExtendedLimits(ctypes.Structure):
        _fields_ = (
            ("BasicLimitInformation", BasicLimits),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        )

    job_object_limit_process_memory = 0x100
    job_object_extended_limit_information = 9
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel32.SetInformationJobObject.argtypes = (
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    )  # fmt: skip
    kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        error = ctypes.get_last_error()  # type: ignore[attr-defined]
        log.warning("предел памяти не поставлен: CreateJobObject %d", error)
        return
    info = ExtendedLimits()
    info.BasicLimitInformation.LimitFlags = job_object_limit_process_memory
    info.ProcessMemoryLimit = limit
    if not kernel32.SetInformationJobObject(
        job, job_object_extended_limit_information, ctypes.byref(info), ctypes.sizeof(info)
    ) or not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
        error = ctypes.get_last_error()  # type: ignore[attr-defined]
        log.warning("предел памяти не поставлен: задание Windows %d", error)
        kernel32.CloseHandle(job)
        return
    global _job
    _job = job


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
