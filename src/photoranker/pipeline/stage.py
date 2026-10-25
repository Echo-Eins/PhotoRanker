"""Стадии конвейера и их контекст.

Стадия — неизменяемый датакласс: его поля и есть параметры, они входят в отпечаток.
Класс стадии объявляет:
    implementation — имя реализации ("sharpness.tiled");
    version        — поднимается при любом изменении, влияющем на результат;
    provides       — роль результата; requires — роли, которые нужны на входе;
    resource       — CPU или GPU: где исполнять по умолчанию;
    resources      — где ещё можно: у стадий с двумя исполнениями (карта резкости, детектор
                     лиц) — (CPU, GPU), место выбирает планировщик (pipeline.scheduler).
                     Исполнения дают один результат (до округления float32), поэтому место
                     в отпечаток не входит.
Стадия ничего не знает о каталоге, файлах и процессах: изображение и результаты других
стадий она получает из контекста.
"""

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, fields
from enum import StrEnum
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar, Protocol

from photoranker.domain.edits import Edit
from photoranker.domain.geometry import Rescale
from photoranker.domain.photo import PhotoId, PhotoRecord, Shoot
from photoranker.imaging.decode import RGB8, Gray32
from photoranker.pipeline.roles import Role


class Resource(StrEnum):
    CPU = "cpu"
    GPU = "gpu"


@dataclass(frozen=True, slots=True)
class WorkingImage:
    """Уменьшенная копия для моделей. Результаты переводятся в канонический кадр через
    to_canonical."""

    rgb: RGB8
    to_canonical: Rescale


class PhotoContext(Protocol):
    @property
    def record(self) -> PhotoRecord: ...

    def rgb(self) -> RGB8:
        """Полное изображение в каноническом кадре (декодируется один раз на задачу)."""
        ...

    def luminance(self) -> Gray32: ...

    def working(self, max_side: int) -> WorkingImage: ...

    def require[T](self, role: Role[T]) -> T:
        """Результат другой стадии для этого кадра."""
        ...


class ShootContext(Protocol):
    @property
    def shoot(self) -> Shoot: ...

    @property
    def photos(self) -> Sequence[PhotoRecord]:
        """Фотографии съёмки по времени съёмки."""
        ...

    def photo_artifact[T](self, role: Role[T], photo: PhotoId) -> T | None:
        """Покадровый результат; None — если для этого кадра он не получен (ошибка стадии)."""
        ...

    def require[T](self, role: Role[T]) -> T:
        """Результат другой стадии уровня съёмки."""
        ...

    def edits(self, kind: str) -> Sequence[Edit]:
        """Правки пользователя этой съёмки для групп вида kind (docs/GROUPS.md, раздел 3)."""
        ...


class _StageBase:
    implementation: ClassVar[str]
    version: ClassVar[int]
    provides: ClassVar[Role[Any]]
    requires: ClassVar[tuple[Role[Any], ...]] = ()
    resource: ClassVar[Resource] = Resource.CPU
    resources: ClassVar[tuple[Resource, ...]] = ()  # пусто — только resource

    def params(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}  # type: ignore[arg-type]


@cache
def source_digest(*modules: ModuleType) -> str:
    """Хэш исходников модулей. Стадии съёмки (серии, оценка) кладут его в параметры: их
    правила живут в analysis/*, и правка правил без новой версии стадии оставляла бы в
    кэше старые результаты (так и вышло 2026-10-09). Пересчёт таких стадий дешёвый —
    150 кадров за доли секунды, — поэтому лишний пересчёт после правки комментария не
    страшен. Покадровые стадии дорогие: у них версия по-прежнему поднимается вручную."""
    h = hashlib.sha256()
    for module in modules:
        if module.__file__ is None:
            raise ValueError(f"у модуля {module.__name__} нет файла исходника")
        h.update(Path(module.__file__).read_bytes())
    return h.hexdigest()[:16]


def resources_of(stage: _StageBase) -> tuple[Resource, ...]:
    """Где стадию можно исполнить: resources или единственный resource."""
    return stage.resources or (stage.resource,)


class PhotoStage[T](_StageBase, ABC):
    @abstractmethod
    def run(self, ctx: PhotoContext) -> T: ...

    def run_batch(self, ctxs: Sequence[PhotoContext]) -> list[T]:
        """Пакетный запуск. GPU-стадии переопределяют его, чтобы гнать кадры через модель пачкой."""
        return [self.run(ctx) for ctx in ctxs]


class ShootStage[T](_StageBase, ABC):
    # вид групп, правки которых стадия учитывает: их отпечаток входит в подпись входов
    # результата — правка пересчитывает стадию (и всё, что от неё зависит)
    uses_edits: ClassVar[str | None] = None

    @abstractmethod
    def run(self, ctx: ShootContext) -> T: ...
