"""Позы животных и пробы их голов (stages.animals)."""

from dataclasses import dataclass

from photoranker.domain.geometry import Box
from photoranker.domain.sharpness import SharpnessMap
from photoranker.domain.subjects import Keypoints


@dataclass(frozen=True, slots=True)
class AnimalPose:
    """Поза животного по рамке детектора (модель сверху вниз): точки AP-10K в каноническом
    кадре, квадрат головы по уверенным глазам и носу и карта резкости головы в полном
    разрешении — глаз зверя на карте кадра 8 Мп меньше плитки."""

    box: Box  # рамка детекции: по ней поза сопоставляется с объектом кадра
    keypoints: Keypoints
    head: Box | None  # None — головы не видно (глаза и нос неуверенны)
    probe: SharpnessMap | None  # None — головы нет или она мельче порога пробы


@dataclass(frozen=True, slots=True)
class AnimalPoses:
    model: str
    noise_sigma: float | None  # σ шума яркости полного разрешения; None — проб нет
    items: tuple[AnimalPose, ...]
