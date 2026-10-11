"""Вызовы для проверки песочницы: модуль лёгкий — процесс с пределом памяти импортирует
только его (тяжёлый модуль теста сам не уложился бы в предел)."""

import os
import signal
import time


def crash() -> None:
    os.kill(os.getpid(), signal.SIGSEGV)


def hang() -> None:
    time.sleep(60)


def hog() -> int:
    return len(bytearray(3 << 30))


def double(x: int) -> int:
    return 2 * x
