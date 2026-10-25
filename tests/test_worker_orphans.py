"""Рабочие процессы анализа не переживают главный процесс (runner.watch_parent): в Windows
дети не умирают с родителем, и после аварийной остановки сервера его процессы пула жили
бы вечно."""

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from photoranker.storage.catalog import Catalog

ROOT = Path(__file__).resolve().parents[1]


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_pool_worker_exits_when_the_main_process_is_killed(tmp_path: Path) -> None:
    Catalog(tmp_path / "lib.db").close()
    main = tmp_path / "main.py"
    main.write_text(
        textwrap.dedent(
            f"""
            import os, sys, time
            from concurrent.futures import ProcessPoolExecutor
            from photoranker.pipeline.pipeline import Pipeline
            from photoranker.pipeline.runner import _worker_init, _worker_ping

            if __name__ == "__main__":
                pool = ProcessPoolExecutor(
                    1, initializer=_worker_init,
                    initargs=(Pipeline(()), {str(tmp_path / "lib.db")!r}, None, os.getpid()),
                )
                print(pool.submit(_worker_ping).result(timeout=120), flush=True)
                time.sleep(600)
            """
        ),
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.Popen([sys.executable, str(main)], stdout=subprocess.PIPE, env=env)
    try:
        assert proc.stdout is not None
        worker = int(proc.stdout.readline())
        assert alive(worker)
    finally:
        proc.kill()  # аварийно, без остановки пула
        proc.wait()
    deadline = time.monotonic() + 15
    while alive(worker) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not alive(worker)
