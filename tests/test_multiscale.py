"""Слияние находок с нескольких масштабов входа и отсев дублей."""

import math

import numpy as np
import pytest

from photoranker.analysis.multiscale import (
    Candidate,
    box_containment,
    keypoint_similarity,
    mask_containment,
    merge_multiscale,
)
from photoranker.domain.geometry import Box, BoxMask
from photoranker.domain.subjects import COCO17, Keypoints, KeypointSchema


def full(box: Box, n: int = 32) -> BoxMask:
    return BoxMask(box, np.ones((n, n), bool))


def cand(
    tag: str,
    box: Box,
    *,
    scale: int,
    size: float,
    score: float = 0.9,
    label: str = "person",
    mask: BoxMask | None = None,
    keypoints: Keypoints | None = None,
) -> Candidate[str]:
    return Candidate(label, box, score, scale, size, mask, keypoints, tag)


def tags(merged: list[Candidate[str]]) -> list[str]:
    return [c.value for c in merged]


def pose_points(box: Box, shift: tuple[float, float] = (0.0, 0.0), conf: float = 0.9) -> Keypoints:
    """17 точек, разложенных по рамке, со сдвигом."""
    t = np.linspace(0.1, 0.9, len(COCO17.roles))
    xy = np.stack([box.x0 + t * box.width + shift[0], box.y0 + t * box.height + shift[1]], 1)
    return Keypoints(COCO17, xy.astype(np.float32), np.full(len(t), conf, np.float32))


def test_large_object_from_coarse_scale_fragments_dropped() -> None:
    """Человек во весь кадр: с грубого масштаба — целиком; на тонком он вне обучения модели —
    его рамка (800 px на входе) и обрезки (часть фигуры внутри её маски) отбрасываются."""
    person = Box(0, 0, 1000, 2000)
    merged = merge_multiscale(
        [
            cand("coarse", person, scale=640, size=400, mask=full(person)),
            cand("fine-whole", person, scale=1280, size=800, mask=full(person), score=0.95),
            cand(
                "fragment",
                Box(0, 0, 1000, 1000),
                scale=1280,
                size=400,
                mask=full(Box(0, 0, 1000, 1000)),
            ),
        ]
    )
    assert tags(merged) == ["coarse"]


def test_large_object_on_fine_scale_dropped_without_coarse_counterpart() -> None:
    """Крупнее max_px на тонком масштабе — вне обучения модели, даже если грубый масштаб
    этот объект не нашёл или маска обрезка вылезает за маску фигуры."""
    person, odd = Box(0, 0, 1000, 2000), Box(500, 1500, 2500, 3000)
    merged = merge_multiscale(
        [
            cand("coarse", person, scale=640, size=400, mask=full(person)),
            cand("odd", odd, scale=1280, size=600, mask=full(odd)),
            cand("alone", Box(3000, 0, 4000, 2000), scale=1280, size=600),
        ]
    )
    assert tags(merged) == ["coarse"]


def test_small_object_taken_from_fine_scale() -> None:
    """Мелкий объект с грубого масштаба заменяется тем же с тонкого; найденный только на
    тонком — добавляется."""
    a, b = Box(100, 100, 140, 180), Box(500, 500, 530, 560)
    merged = merge_multiscale(
        [
            cand("a-coarse", a, scale=640, size=20, mask=full(a), score=0.5),
            cand("a-fine", a, scale=1280, size=40, mask=full(a), score=0.6),
            cand("b-fine", b, scale=1280, size=30, mask=full(b), score=0.4),
        ]
    )
    assert tags(merged) == ["a-fine", "b-fine"]


def test_medium_object_kept_from_coarse_scale() -> None:
    """Объект не мелкий на грубом масштабе — остаётся оттуда, даже если тонкий увереннее."""
    a = Box(100, 100, 400, 700)
    merged = merge_multiscale(
        [
            cand("coarse", a, scale=640, size=100, mask=full(a), score=0.7),
            cand("fine", a, scale=1280, size=200, mask=full(a), score=0.9),
        ]
    )
    assert tags(merged) == ["coarse"]


def test_child_in_front_of_adult_is_not_a_duplicate() -> None:
    """Рамка ребёнка целиком внутри рамки взрослого, но маски экземпляров не пересекаются:
    это два человека, а не обрезок."""
    adult, child = Box(0, 0, 400, 1000), Box(100, 500, 300, 1000)
    grid = np.ones((40, 40), bool)
    grid[20:, 10:30] = False  # взрослый за ребёнком: эта часть его маски закрыта
    assert box_containment(adult, child) == 1.0
    merged = merge_multiscale(
        [
            cand("adult", adult, scale=640, size=300, mask=BoxMask(adult, grid)),
            cand("child", child, scale=640, size=150, mask=full(child), score=0.6),
        ]
    )
    assert tags(merged) == ["adult", "child"]


def test_same_scale_duplicates_removed() -> None:
    """YOLO26 обходится без NMS и иногда отдаёт обрезок той же вещи на том же масштабе."""
    spoon, part = Box(325, 66, 424, 326), Box(326, 198, 407, 326)
    merged = merge_multiscale(
        [
            cand("spoon", spoon, scale=640, size=170, label="spoon", mask=full(spoon)),
            cand("part", part, scale=640, size=85, label="spoon", mask=full(part), score=0.7),
        ]
    )
    assert tags(merged) == ["spoon"]


def test_different_labels_never_merge() -> None:
    box = Box(0, 0, 100, 100)
    merged = merge_multiscale(
        [
            cand("person", box, scale=640, size=50, mask=full(box)),
            cand("dog", box, scale=640, size=50, mask=full(box), label="dog", score=0.8),
            cand("dog-box-only", Box(0, 0, 90, 100), scale=640, size=50, label="dog", score=0.7),
        ]
    )
    assert tags(merged) == ["person", "dog"]  # рамки без масок: вложенность 1,0 — дубль


def test_poses_merge_by_keypoints() -> None:
    """Позы — без масок: та же фигура на двух масштабах (точки рядом) — одна; соседи с
    перекрытыми рамками и ребёнок внутри рамки взрослого — разные."""
    p, neighbour, child = Box(0, 0, 400, 1000), Box(250, 0, 650, 1000), Box(100, 500, 300, 1000)
    assert p.iou(neighbour) < 0.7
    merged = merge_multiscale(
        [
            cand("p", p, scale=640, size=300, keypoints=pose_points(p)),
            cand(
                "p-fine", p, scale=1280, size=600 / 2, keypoints=pose_points(p, (8, -5)), score=0.95
            ),
            cand(
                "neighbour",
                neighbour,
                scale=640,
                size=300,
                keypoints=pose_points(neighbour),
                score=0.8,
            ),
            cand("child", child, scale=640, size=150, keypoints=pose_points(child), score=0.7),
        ]
    )
    assert tags(merged) == ["p", "neighbour", "child"]


def test_output_sorted_by_score() -> None:
    boxes = [Box(i * 200, 0, i * 200 + 100, 100) for i in range(3)]
    merged = merge_multiscale(
        [
            cand(str(i), b, scale=640 if i != 1 else 1280, size=60, score=s, mask=full(b))
            for i, (b, s) in enumerate(zip(boxes, (0.3, 0.9, 0.6), strict=True))
        ]
    )
    assert tags(merged) == ["1", "2", "0"]
    assert merge_multiscale([]) == []


def test_mask_containment_matches_geometry() -> None:
    a, b = Box(0, 0, 100, 100), Box(50, 0, 150, 100)
    assert mask_containment(full(a), full(b)) == pytest.approx(0.5)
    half = np.zeros((32, 32), bool)
    half[:, :16] = True  # левая половина рамки b: x ∈ [50, 100) — вся внутри a
    assert mask_containment(full(a), BoxMask(b, half)) == pytest.approx(1.0)
    assert mask_containment(full(a), full(Box(200, 0, 300, 100))) == 0.0


def test_keypoint_similarity() -> None:
    box = Box(0, 0, 400, 900)
    s = 0.1 * math.sqrt(box.area)
    kp = pose_points(box)
    assert keypoint_similarity(kp, kp, box) == pytest.approx(1.0)
    shifted = pose_points(box, (s, 0))
    assert keypoint_similarity(kp, shifted, box) == pytest.approx(math.exp(-0.5), rel=1e-4)
    assert keypoint_similarity(kp, pose_points(box, conf=0.1), box) == 0.0  # нет уверенных
    other = KeypointSchema("other", COCO17.roles)
    alien = Keypoints(other, kp.xy, kp.confidence)
    assert keypoint_similarity(kp, alien, box) == 0.0
