"""Карта резкости кадра и запросы к ней. Алгоритм — в compute.py и edges.py, карта кадра
в заданном разрешении и пробы в полном — в maps.py."""

from photoranker.analysis.sharpness.compute import compute_sharpness_map
from photoranker.analysis.sharpness.maps import (
    DEFAULT_MAX_MEGAPIXELS,
    analysis_size,
    frame_map,
    probe_map,
)
from photoranker.analysis.sharpness.params import SharpnessParams
from photoranker.analysis.sharpness.query import frame_sharpness, region_sharpness

__all__ = [
    "DEFAULT_MAX_MEGAPIXELS",
    "SharpnessParams",
    "analysis_size",
    "compute_sharpness_map",
    "frame_map",
    "frame_sharpness",
    "probe_map",
    "region_sharpness",
]
