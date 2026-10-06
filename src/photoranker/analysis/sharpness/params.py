"""Параметры карты резкости."""

import math
from dataclasses import dataclass

from photoranker.domain.sharpness import MAX_TILE


@dataclass(frozen=True, slots=True)
class SharpnessParams:
    tile: int = 64
    """Сторона плитки в пикселях карты (у карты кадра 8 Мп — пиксели уменьшенного кадра)."""

    fine_sigma: float = 1.0
    mid_sigma: float = 2.0
    """Полосы частот: тонкая I − G(fine_sigma), средняя G(fine_sigma) − G(mid_sigma)."""

    edge_profile_radius: int = 14
    """Как далеко вдоль нормали искать плато края, пиксели. Ограничивает измеримую σ: radius/3."""

    edge_min_snr: float = 10.0
    edge_min_contrast: float = 0.02
    """Край учитывается, если его перепад A ≥ max(edge_min_snr·σ_шума, edge_min_contrast)."""

    edge_samples_per_tile: int = 64
    """Не больше стольких краевых точек на плитку (равномерная выборка): медиане хватает,
    а время не зависит от того, сколько в кадре травы и листвы."""

    min_edges: int = 8
    """Если в плитке меньше годных краевых точек, edge_sigma = NaN."""

    strip_tiles: int = 8
    """Высота полосы обработки в плитках: ограничивает память (24 Мп целиком во float32
    с промежуточными массивами — больше гигабайта)."""

    def __post_init__(self) -> None:
        if not 16 <= self.tile <= MAX_TILE:
            raise ValueError(f"tile должен лежать в [16, {MAX_TILE}]")
        if not 0 < self.fine_sigma < self.mid_sigma:
            raise ValueError("нужно 0 < fine_sigma < mid_sigma")
        if self.edge_profile_radius < 3:
            raise ValueError("edge_profile_radius слишком мал")
        if not 1 <= self.min_edges <= self.edge_samples_per_tile <= 255:
            raise ValueError("нужно 1 ≤ min_edges ≤ edge_samples_per_tile ≤ 255")
        if self.strip_tiles < 1:
            raise ValueError("strip_tiles должен быть положительным")

    @property
    def max_edge_sigma(self) -> float:
        return self.edge_profile_radius / 3.0

    @property
    def halo(self) -> int:
        """Сколько строк брать над и под полосой, чтобы фильтры и профили краёв у её границ
        видели настоящие соседние пиксели, а не отражение."""
        gaussian_radius = math.ceil(4 * self.mid_sigma)  # OpenCV: ksize = 8σ + 1 для float32
        return max(gaussian_radius, self.edge_profile_radius + 4) + 2
