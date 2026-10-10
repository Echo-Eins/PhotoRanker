"""Настоящая модель позы животных (RTMPose-m, AP-10K) на реальном снимке. Медленный:
pytest -m slow; пропускается без файла модели (photoranker fetch-models).

Снимок — tests/data/animals/goat.jpg (CC0, источник — в README там же), рамка козы —
из детектора на оригинале (замер 2026-10-10), переведённая в 1280 px."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from photoranker.assets import ANIMAL_ASSETS, missing
from photoranker.domain.geometry import Box, Point, Size
from photoranker.domain.subjects import Detection, Detections, KeypointRole, SubjectCategory
from photoranker.imaging.decode import RGB8, load_rgb
from photoranker.imaging.exif import Orientation
from photoranker.pipeline.models import default_models_dir
from photoranker.pipeline.roles import DETECTIONS
from photoranker.stages.animals import AnimalStage

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        bool(missing(ANIMAL_ASSETS, default_models_dir())),
        reason="нет файла модели позы животных (photoranker fetch-models)",
    ),
]
GOAT = Path(__file__).parent / "data" / "animals" / "goat.jpg"


@dataclass
class _Record:
    size: Size


class _Context:
    """Ровно то, что стадии нужно от контекста: размер кадра, кадр, детекции."""

    def __init__(self, rgb: RGB8, detections: Detections) -> None:
        self.record = _Record(Size(rgb.shape[1], rgb.shape[0]))
        self._rgb = rgb
        self._detections = detections

    def rgb(self) -> RGB8:
        return self._rgb

    def require(self, role: Any) -> Any:
        assert role is DETECTIONS
        return self._detections


def run(rgb: RGB8, *dets: Detection) -> Any:
    return AnimalStage().run(_Context(rgb, Detections("yolo", dets)))  # type: ignore[arg-type]


def test_goat_eyes_nose_and_head_probe() -> None:
    """Глаза и нос козы — на месте (±12 px при межглазье ~80 px), уверенно; есть квадрат
    головы и её проба. Мелкое животное, птица и предмет позы не получают."""
    rgb = load_rgb(GOAT, Orientation.NORMAL)
    assert rgb.shape[:2] == (1073, 1280)
    goat = Detection(SubjectCategory.ANIMAL, "sheep", Box(354, 189, 1019, 777), 0.9)
    bird = Detection(SubjectCategory.ANIMAL, "bird", Box(100, 100, 400, 400), 0.9)
    tiny = Detection(SubjectCategory.ANIMAL, "dog", Box(20, 900, 60, 940), 0.9)
    poses = run(rgb, goat, bird, tiny)
    assert poses.model.startswith("rtmpose-m-ap10k@") and poses.noise_sigma is not None
    (pose,) = poses.items
    assert pose.box == goat.box
    expected = {
        KeypointRole.EYE_RIGHT: Point(902, 369),
        KeypointRole.EYE_LEFT: Point(983, 366),
        KeypointRole.NOSE: Point(1007, 444),
    }
    for role, where in expected.items():
        found = pose.keypoints.get(role, 0.5)
        assert found is not None and found.distance_to(where) < 12, (role, found)
    assert pose.head is not None and pose.head.contains(expected[KeypointRole.NOSE])
    assert pose.probe is not None and pose.probe.window.contains(pose.head.center)
