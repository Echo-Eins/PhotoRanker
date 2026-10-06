"""Стадии конвейера и их контекст.

Стадия — неизменяемый датакласс: его поля и есть параметры, они входят в отпечаток.
Класс стадии объявляет:
    implementation — имя реализации ("sharpness.tiled");
    version        — поднимается при любом изменении, влияющем на результат;
    provides       — роль результата; requires — роли, которые нужны на входе;
    resource       — CPU или GPU: определяет, где исполнять.
Стадия ничего не знает о каталоге, файлах и процессах: изображение и результаты других
стадий она получает из контекста.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, fields
from enum import StrEnum
from typing import Any, ClassVar, Protocol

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


class _StageBase:
    implementation: ClassVar[str]
    version: ClassVar[int]
    provides: ClassVar[Role[Any]]
    requires: ClassVar[tuple[Role[Any], ...]] = ()
    resource: ClassVar[Resource] = Resource.CPU

    def params(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}  # type: ignore[arg-type]


class PhotoStage[T](_StageBase, ABC):
    @abstractmethod
    def run(self, ctx: PhotoContext) -> T: ...

    def run_batch(self, ctxs: Sequence[PhotoContext]) -> list[T]:
        """Пакетный запуск. GPU-стадии переопределяют его, чтобы гнать кадры через модель пачкой."""
        return [self.run(ctx) for ctx in ctxs]


class ShootStage[T](_StageBase, ABC):
    @abstractmethod
    def run(self, ctx: ShootContext) -> T: ...
