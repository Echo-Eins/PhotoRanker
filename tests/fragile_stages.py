"""Стадии, которые роняют, вешают или раздувают рабочий процесс на кадре заданной ширины —
для проверки карантина пула анализа (tests/test_runner_isolation.py). Отдельным модулем:
рабочие процессы импортируют его, разбирая конвейер."""

import os
import signal
import time
from dataclasses import dataclass
from typing import Any, ClassVar

from photoranker.pipeline.roles import Role, Scope
from photoranker.pipeline.stage import PhotoContext, PhotoStage


@dataclass(frozen=True)
class Width:
    value: int


WIDTH = Role("t_width", Scope.PHOTO, Width)
CRASH, HANG, HOG = 333, 334, 335


def broken_init(*_: object) -> None:
    """Инициализатор рабочего процесса, который не поднимается: сломанная среда."""
    raise ImportError("среда рабочего процесса сломана")


@dataclass(frozen=True)
class FragileStage(PhotoStage[Width]):
    implementation: ClassVar[str] = "test.fragile"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = WIDTH

    def run(self, ctx: PhotoContext) -> Width:
        width = ctx.record.size.width
        if width == CRASH:
            os.kill(os.getpid(), signal.SIGSEGV)
        if width == HANG:
            time.sleep(3600)
        if width == HOG:
            return Width(len(bytearray(64 << 30)))  # больше предела памяти процесса
        return Width(width)
