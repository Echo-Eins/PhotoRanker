"""Карта резкости кадра и ответы на запросы к ней."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from photoranker.domain._arrays import array_aware_eq, frozen_array
from photoranker.domain.geometry import Box, Size
from photoranker.domain.subjects import FocusTarget

MAX_TILE = 255
ANGLE_BINS = 4  # корзины ориентации нормали края: 0°, 45°, 90°, 135°
MIN_EDGES_PER_ANGLE = 4


@dataclass(frozen=True, slots=True, eq=False)
class SharpnessMap:
    """Карта резкости части канонического кадра, посчитанная в собственном разрешении.

    frame  — канонический кадр целиком;
    window — какую его часть покрывает карта: весь кадр у карты кадра, рамку цели фокуса
             у пробы в полном разрешении;
    size   — размер изображения, по которому карта посчитана (пиксели карты). Карта кадра
             считается в уменьшенном разрешении (по умолчанию до 8 Мп), проба — в полном;
    tile   — сторона плитки в пикселях карты.

    Плитка (r, c) покрывает в пикселях карты [c·tile, min((c+1)·tile, size.width)) ×
    [r·tile, min((r+1)·tile, size.height)); в каноническом кадре — то же, умноженное на
    window.width/size.width (и по высоте) со сдвигом на угол window: tile_boxes().

    Все σ — в пикселях карты. При одинаковом ограничении разрешения кадры камер с разным
    числом мегапикселей измеряются на одном масштабе — «резкость при одинаковом размере
    просмотра», а не на 100 % у каждой камеры своём. Значения хранятся в float16: трёх
    значащих цифр хватает, а хранилище вдвое меньше.

    log_ratio    — log2 отношения энергии тонкой полосы частот к средней после вычитания
                   вклада шума. Размытие срезает тонкую полосу при любой текстуре, а от
                   контраста отношение не зависит. Выше — резче; NaN — в плитке нет сигнала.
    edge_sigma   — медианная σ размытия ступенчатых краёв плитки (модель края —
                   ступенька, размытая гауссианой). Ниже — резче; NaN — краёв мало.
    confidence   — 0..1: насколько сигнал средней полосы превышает шум. Небо и гладкие стены
                   получают около нуля и в оценки не входят.
    edge_sigma_by_angle — σ краёв по ориентации нормали края: 25-й перцентиль в корзинах
                       0°, 45°, 90°, 135° (±22,5°), NaN — меньше MIN_EDGES_PER_ANGLE точек.
                       Смаз движением длины ℓ вдоль направления d уширяет края, нормаль которых
                       смотрит вдоль d, и не трогает перпендикулярные:
                       σ²(θ) ≈ σ₀² + k·ℓ²·cos²(θ − d).
                       Текстура влияет лишь на то, какие ориентации встречаются, но не на ширину
                       краёв, поэтому эта зависимость отличает смаз от расфокуса и шевелёнку
                       от смаза объекта (analysis.sharpness.query).
    edge_count_by_angle — число годных краевых точек в каждой корзине; их сумма — edge_count.
    noise_sigma  — σ шума яркости (шкала 0..1) в разрешении карты.
    """

    frame: Size
    window: Box
    size: Size
    tile: int
    noise_sigma: float
    log_ratio: npt.NDArray[np.float16]  # (R, C)
    edge_sigma: npt.NDArray[np.float16]  # (R, C)
    confidence: npt.NDArray[np.float16]  # (R, C)
    edge_sigma_by_angle: npt.NDArray[np.float16]  # (R, C, 4)
    edge_count_by_angle: npt.NDArray[np.uint8]  # (R, C, 4)

    def __post_init__(self) -> None:
        if not 4 <= self.tile <= MAX_TILE:
            raise ValueError(f"размер плитки должен быть в [4, {MAX_TILE}], получено {self.tile}")
        if not self.noise_sigma >= 0:
            raise ValueError(f"σ шума должна быть неотрицательной, получено {self.noise_sigma}")
        if self.window.is_empty or self.window != self.window.clip(self.frame):
            raise ValueError(f"окно карты {self.window} должно лежать внутри кадра {self.frame}")
        rows, cols = self.grid
        for name, dtype, shape in (
            ("log_ratio", np.float16, (rows, cols)),
            ("edge_sigma", np.float16, (rows, cols)),
            ("confidence", np.float16, (rows, cols)),
            ("edge_sigma_by_angle", np.float16, (rows, cols, ANGLE_BINS)),
            ("edge_count_by_angle", np.uint8, (rows, cols, ANGLE_BINS)),
        ):
            arr = frozen_array(
                getattr(self, name), dtype=dtype, ndim=len(shape), name=f"SharpnessMap.{name}"
            )
            if arr.shape != shape:
                raise ValueError(
                    f"SharpnessMap.{name}: ожидалась форма {shape}, получено {arr.shape}"
                )
            object.__setattr__(self, name, arr)

    __eq__ = array_aware_eq

    @property
    def grid(self) -> tuple[int, int]:
        """(строки, столбцы) плиток."""
        return -(-self.size.height // self.tile), -(-self.size.width // self.tile)

    @property
    def scale(self) -> float:
        """Пикселей карты на пиксель канонического кадра: 1 — полное разрешение, < 1 — уменьшено."""
        return self.size.width / self.window.width

    @property
    def edge_count(self) -> npt.NDArray[np.int64]:
        """Число годных краевых точек плитки (R, C)."""
        return self.edge_count_by_angle.astype(np.int64).sum(axis=-1)

    def tile_boxes(self) -> npt.NDArray[np.float64]:
        """Рамки плиток (R·C, 4) в каноническом кадре, в порядке строк: (x0, y0, x1, y1)."""
        rows, cols = self.grid
        xs = np.minimum(np.arange(cols + 1, dtype=np.float64) * self.tile, self.size.width)
        ys = np.minimum(np.arange(rows + 1, dtype=np.float64) * self.tile, self.size.height)
        xs = self.window.x0 + xs * (self.window.width / self.size.width)
        ys = self.window.y0 + ys * (self.window.height / self.size.height)
        x0, y0 = np.meshgrid(xs[:-1], ys[:-1])
        x1, y1 = np.meshgrid(xs[1:], ys[1:])
        return np.stack([x0.ravel(), y0.ravel(), x1.ravel(), y1.ravel()], axis=1)


@dataclass(frozen=True, slots=True)
class DirectionalBlur:
    """Зависимость σ краёв от ориентации: σ²(θ) = β₀ + β₁·cos 2θ + β₂·sin 2θ по четырём корзинам.

    angle — направление наибольшего уширения, то есть направление смаза (движения), [0, π);
    sigma_along / sigma_across — σ краёв, нормаль которых вдоль / поперёк смаза, пиксели карты.
    Расфокус уширяет края одинаково (sigma_along ≈ sigma_across), смаз — только вдоль."""

    angle: float
    sigma_along: float
    sigma_across: float
    # Краёв с нормалью вдоль смаза на один край поперёк — по той же модели cos 2θ числа
    # краёв корзин. Смаз гасит перепады вдоль движения, и краёв там меньше (< 1); пряди
    # волос, ткань, штриховка уширяют края той же ориентации, но краёв в ней больше (> 1).
    # None — результат прежней версии, без счёта.
    edge_balance: float | None = None

    def sigma_at(self, theta: float) -> float:
        """σ краёв с нормалью под углом theta по той же модели:
        σ²(θ) = (σ∥² + σ⊥²)/2 + (σ∥² − σ⊥²)/2 · cos 2(θ − angle)."""
        mean = (self.sigma_along**2 + self.sigma_across**2) / 2
        half_spread = (self.sigma_along**2 - self.sigma_across**2) / 2
        return math.sqrt(max(mean + half_spread * math.cos(2 * (theta - self.angle)), 0.0))


@dataclass(frozen=True, slots=True)
class RegionSharpness:
    """Резкость области: ответ карты на запрос. None — в области нет данных для этой величины."""

    support: float  # Σ покрытие·уверенность: эффективное число информативных плиток
    edge_support: float  # Σ покрытие·число краевых точек
    log_ratio: float | None  # 90-й перцентиль по плиткам: самая резкая часть области
    edge_sigma: float | None  # 25-й перцентиль σ краёв, пиксели
    directional: DirectionalBlur | None  # None — в какой-то из ориентаций мало краёв


@dataclass(frozen=True, slots=True)
class FaceProbes:
    """Пробы лиц: карты резкости рамок лиц в полном разрешении (у очень крупных лиц — в
    уменьшенном, но всё равно подробнее карты кадра), по одной на лицо Faces.items в том же
    порядке. None — лицо мельче порога пробы."""

    noise_sigma: float | None  # σ шума яркости полного разрешения; None — проб нет
    items: tuple[SharpnessMap | None, ...]


@dataclass(frozen=True, slots=True)
class TargetSharpness:
    """Резкость цели фокуса. σ краёв — в пикселях карты, по которой мерили: scale — пикселей
    карты на пиксель кадра (у карты кадра 8 Мп для 24-Мп кадра — 0,58; у пробы — 1, у
    уменьшенной пробы меньше). log_ratio от разрешения зависит, и между картами разного
    масштаба его не сравнивают."""

    target: FocusTarget
    sharpness: RegionSharpness
    scale: float
    probe: bool  # мерили по пробе в полном разрешении, а не по карте кадра

    def __post_init__(self) -> None:
        if not (math.isfinite(self.scale) and self.scale > 0):
            raise ValueError(f"масштаб должен быть положительным: {self.scale}")

    @property
    def edge_sigma_frame(self) -> float | None:
        """σ краёв в пикселях кадра — сравнима между пробой и картой кадра."""
        sigma = self.sharpness.edge_sigma
        return None if sigma is None else sigma / self.scale


@dataclass(frozen=True, slots=True)
class FocusReport:
    """Резкость всех целей фокуса кадра и кадра целиком (frame — по карте кадра; среди
    targets цели уровня FRAME нет, чтобы не дублировать). Какая цель главная, решается по
    серии."""

    frame: RegionSharpness
    targets: tuple[TargetSharpness, ...]
    frame_scale: float = 1.0  # пикселей карты кадра на пиксель кадра — как у TargetSharpness

    def __post_init__(self) -> None:
        if not (math.isfinite(self.frame_scale) and self.frame_scale > 0):
            raise ValueError(f"масштаб карты кадра должен быть положительным: {self.frame_scale}")

    @property
    def frame_sigma_frame(self) -> float | None:
        """σ краёв самой резкой части кадра (25-й перцентиль) в пикселях кадра — сравнима с
        TargetSharpness.edge_sigma_frame: резко ли что-то кроме главной цели."""
        sigma = self.frame.edge_sigma
        return None if sigma is None else sigma / self.frame_scale
