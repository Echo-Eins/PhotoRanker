"""Контексты исполнения стадий."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

from photoranker.domain.edits import Edit
from photoranker.domain.geometry import Rescale
from photoranker.domain.photo import PhotoId, PhotoRecord, Shoot
from photoranker.imaging.decode import RGB8, Gray32, load_rgb, load_working, luminance, resize_area
from photoranker.pipeline.roles import Role
from photoranker.pipeline.stage import WorkingImage


class FileChangedError(RuntimeError):
    """Файл не совпадает с записью каталога: его изменили после импорта."""


class LocalPhotoContext:
    """Контекст одного кадра: изображение декодируется один раз и делится между стадиями,
    результаты стадий этой задачи берутся из памяти, остальные — через loader."""

    def __init__(
        self, record: PhotoRecord, path: Path, loader: Callable[[Role[Any]], object]
    ) -> None:
        self._record = record
        self._path = path
        self._loader = loader
        self._rgb: RGB8 | None = None
        self._lum: Gray32 | None = None
        self._working: dict[int, WorkingImage] = {}
        self._artifacts: dict[str, object] = {}

    @property
    def record(self) -> PhotoRecord:
        return self._record

    def rgb(self) -> RGB8:
        if self._rgb is None:
            rgb = load_rgb(self._path, self._record.orientation)
            size = self._record.size
            if rgb.shape[:2] != (size.height, size.width):
                raise FileChangedError(
                    f"{self._path}: размер {rgb.shape[1]}×{rgb.shape[0]} не совпадает с каталогом "
                    f"{size.width}×{size.height}; повторите импорт съёмки"
                )
            self._rgb = rgb
        return self._rgb

    def luminance(self) -> Gray32:
        if self._lum is None:
            self._lum = luminance(self.rgb())
        return self._lum

    def working(self, max_side: int) -> WorkingImage:
        """Уменьшенная копия. Если полное изображение ещё не декодировано, копия берётся
        быстрым уменьшенным декодированием и полное не трогается (load_working)."""
        if max_side not in self._working:
            size = self._record.size.fit_within(max_side)
            if self._rgb is not None:
                rgb = resize_area(self._rgb, size)
            else:
                rgb = load_working(
                    self._path, self._record.orientation, self._record.stored_size, max_side
                )
                if rgb.shape[:2] != (size.height, size.width):
                    raise FileChangedError(
                        f"{self._path}: размер не совпадает с каталогом; повторите импорт съёмки"
                    )
            self._working[max_side] = WorkingImage(rgb, Rescale(size, self._record.size))
        return self._working[max_side]

    def provide(self, role: Role[Any], value: object) -> None:
        self._artifacts[role.name] = value

    def require[T](self, role: Role[T]) -> T:
        if role.name not in self._artifacts:
            self._artifacts[role.name] = self._loader(role)
        return cast(T, self._artifacts[role.name])

    def release(self) -> None:
        """Отпустить изображения: задача кадра закончена, память нужна следующему."""
        self._rgb = self._lum = None
        self._working.clear()
        self._artifacts.clear()


class LocalShootContext:
    def __init__(
        self,
        shoot: Shoot,
        photos: Sequence[PhotoRecord],
        photo_loader: Callable[[Role[Any], PhotoId], object | None],
        shoot_loader: Callable[[Role[Any]], object],
        edits_loader: Callable[[str], Sequence[Edit]] = lambda _: (),
    ) -> None:
        self._shoot = shoot
        self._photos = tuple(photos)
        self._photo_loader = photo_loader
        self._shoot_loader = shoot_loader
        self._edits_loader = edits_loader
        self._artifacts: dict[str, object] = {}

    @property
    def shoot(self) -> Shoot:
        return self._shoot

    @property
    def photos(self) -> Sequence[PhotoRecord]:
        return self._photos

    def photo_artifact[T](self, role: Role[T], photo: PhotoId) -> T | None:
        return cast(T | None, self._photo_loader(role, photo))

    def provide(self, role: Role[Any], value: object) -> None:
        self._artifacts[role.name] = value

    def edits(self, kind: str) -> Sequence[Edit]:
        return self._edits_loader(kind)

    def require[T](self, role: Role[T]) -> T:
        if role.name not in self._artifacts:
            self._artifacts[role.name] = self._shoot_loader(role)
        return cast(T, self._artifacts[role.name])
