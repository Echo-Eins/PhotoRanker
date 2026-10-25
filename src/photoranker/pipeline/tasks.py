"""Задачи исполнителей: что посчитать для кадра и что получилось. Общие для пула процессов
(CPU-стадии) и исполнителя моделей (GPU-стадии)."""

import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from photoranker.domain.photo import PhotoId, PhotoRecord
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import Role
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import Encoded, decode


class MissingArtifactError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class PhotoTask:
    record: PhotoRecord
    path: str
    roles: tuple[str, ...]  # в порядке исполнения
    # результаты зависимостей, посчитанные в этом же запуске: задача получает их сразу, а не
    # ждёт, пока главный процесс запишет их в каталог
    inputs: tuple[tuple[str, Encoded], ...] = ()


@dataclass(frozen=True, slots=True)
class StageResult:
    role: str
    # deferred — временный сбой (нехватка видеопамяти): в каталог не пишется, роль
    # посчитается при следующем анализе; skipped — не запускалась (ошибка зависимости)
    status: Literal["ok", "error", "skipped", "deferred"]
    payload: Encoded | None
    error: str | None
    elapsed_s: float
    device: str | None = None  # где посчитан: cpu, dml:0, cuda:0


@dataclass(frozen=True, slots=True)
class TaskResult:
    photo: PhotoId
    results: tuple[StageResult, ...]


def describe_error(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__)[-3:]
    where = " ← ".join(f"{Path(f.filename).name}:{f.lineno}" for f in reversed(frames))
    return f"{type(exc).__name__}: {exc}" + (f" [{where}]" if where else "")


def artifact_loader(
    catalog: Catalog,
    pipeline: Pipeline,
    record: PhotoRecord,
    inputs: tuple[tuple[str, Encoded], ...] = (),
) -> Callable[[Role[Any]], object]:
    """Загрузчик готовых результатов других стадий для кадра: из входов задачи (посчитаны в
    этом запуске), иначе из каталога."""
    scope = photo_scope(record.id)
    fresh = dict(inputs)

    def load(role: Role[Any]) -> object:
        if role.name in fresh:
            return decode(role.output, fresh[role.name])
        stored = catalog.artifact(scope, role.name, pipeline.fingerprint(role))
        if stored is None or stored.payload is None:
            raise MissingArtifactError(f"нет готового результата {role.name!r} для {scope}")
        return decode(role.output, stored.payload)

    return load
