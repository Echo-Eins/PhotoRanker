"""Стадия лиц на поддельных моделях: выбор ориентации, сходимость уточнения, отказ,
лица по одному детектору, стороны глаз, слияние масштабов; предупреждение CLI без моделей."""

import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import photoranker.stages.faces as faces_module
from photoranker.analysis.facemesh import (
    IRIS_LEFT,
    IRIS_RIGHT,
    MESH_POINTS,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    NOSE_TIP,
    Roi,
)
from photoranker.cli import main
from photoranker.domain.geometry import Size
from photoranker.domain.subjects import FACE5, Faces, KeypointRole
from photoranker.stages.faces import Expression, FaceDetectionStage, FaceStage, MeshResult
from tests.conftest import real_rgb, write_jpeg

FRAME = Size(2400, 1600)

# Шаблон сетки в координатах лица (доли размера, ось y вниз); рамка точек — ровно [−0,5, 0,5].
TEMPLATE = np.random.default_rng(1).uniform(-0.45, 0.45, size=(MESH_POINTS, 2))
TEMPLATE[[234, 454, 10, 152]] = [
    (-0.5, 0.0),
    (0.5, 0.0),
    (0.0, -0.5),
    (0.0, 0.5),
]  # скулы, лоб, подбородок
for idx, xy in {
    33: (-0.32, -0.1), 133: (-0.12, -0.1), 160: (-0.25, -0.13), 144: (-0.25, -0.07),
    158: (-0.19, -0.13), 153: (-0.19, -0.07), IRIS_RIGHT: (-0.22, -0.1),
    263: (0.32, -0.1), 362: (0.12, -0.1), 385: (0.25, -0.12), 380: (0.25, -0.08),
    387: (0.19, -0.12), 373: (0.19, -0.08), IRIS_LEFT: (0.22, -0.1),
    NOSE_TIP: (0.0, 0.08), MOUTH_RIGHT: (-0.15, 0.25), MOUTH_LEFT: (0.15, 0.25),
}.items():  # fmt: skip
    TEMPLATE[idx] = xy
FACE5_IDX = [IRIS_RIGHT, IRIS_LEFT, NOSE_TIP, MOUTH_RIGHT, MOUTH_LEFT]


def rot(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class TrueFace:
    center: tuple[float, float]
    size: float
    roll: float = 0.0
    score: float = 0.93
    blink: tuple[float, float] = (0.1, 0.7)  # (правый, левый)
    yunet_roll: float | None = None  # какой крен «видит» детектор (у лежащих лиц — неверный)
    box_offset: float = 0.0  # насколько рамка детектора сдвинута от лица, доля размера
    is_face: bool = True  # False — ложная находка детектора
    logit_cap: float = 99.0  # сетка уверена не больше этого (затылок, лицо в листве)

    def points(self, roll: float, center: np.ndarray) -> np.ndarray:
        out: np.ndarray = TEMPLATE * self.size @ rot(roll).T + center
        return out


class FakeFaceModels:
    """Подделка YuNet и сетки с поведением настоящих, нужным для логики стадии."""

    model_id = "fake-faces@0"

    def __init__(self, faces: list[TrueFace]) -> None:
        self.faces = faces
        self.mesh_calls = 0

    def detect(self, rgb: np.ndarray, score_threshold: float, nms: float) -> np.ndarray:
        k = rgb.shape[1] / FRAME.width
        rows = []
        for f in self.faces:
            if f.size * k < 10 or f.score < score_threshold:
                continue  # YuNet мельче ~10 px не видит
            c = np.array(f.center) + f.box_offset * f.size
            roll = f.roll if f.yunet_roll is None else f.yunet_roll
            pts = f.points(roll, c)[FACE5_IDX]
            box = [c[0] - f.size / 2, c[1] - f.size / 2, f.size, f.size]
            rows.append([*(np.array(box) * k), *(pts.reshape(-1) * k), f.score])
        return np.array(rows, np.float32).reshape(-1, 15)

    def _nearest(self, at: tuple[float, float]) -> TrueFace:
        return min(self.faces, key=lambda f: math.dist(f.center, at))

    def mesh(self, rgb: np.ndarray, roi: Roi) -> MeshResult:
        self.mesh_calls += 1
        f = self._nearest((roi.center.x, roi.center.y))
        d_angle = wrap(roi.angle - f.roll)
        d_center = math.dist((roi.center.x, roi.center.y), f.center) / f.size
        d_side = abs(math.log(roi.side / (1.5 * f.size)))
        logit = 20 - 25 * abs(d_angle) / (math.pi / 2) - 30 * d_center - 10 * d_side
        logit = min(logit, f.logit_cap) if f.is_face else -10.0
        # из неточного кропа сетка сдвигается к лицу лишь частично; при неверной ориентации
        # натягивает «стоящее» лицо на кроп
        center = np.array(f.center) + 0.4 * (np.array([roi.center.x, roi.center.y]) - f.center)
        roll = f.roll if abs(d_angle) < math.pi / 4 else roi.angle
        return MeshResult(f.points(roll, center), logit)

    def expression(self, xy: np.ndarray) -> Expression:
        right, left = self._nearest(tuple(xy[NOSE_TIP])).blink
        return Expression(right, left, 0.1)


@dataclass
class FakeRecord:
    size: Size


class FakeCtx:
    record = FakeRecord(FRAME)

    def __init__(self, detections: Faces | None = None) -> None:
        self.detections = detections

    def rgb(self) -> np.ndarray:
        return np.zeros((FRAME.height, FRAME.width, 3), np.uint8)

    def require(self, role: object) -> Faces:
        assert self.detections is not None
        return self.detections


DETECTOR_PARAMS = ("scales", "score_threshold", "nms_threshold")


def run(
    monkeypatch: pytest.MonkeyPatch, faces: list[TrueFace], **params: Any
) -> tuple[Faces, FakeFaceModels]:
    """Детектор (FaceDetectionStage) и сетка (FaceStage) — на подделке моделей."""
    models = FakeFaceModels(faces)
    monkeypatch.setattr(faces_module, "face_models", lambda _: models)
    monkeypatch.setattr(faces_module, "cpu_detector", lambda _: models)
    detector = {k: params.pop(k) for k in DETECTOR_PARAMS if k in params}
    found = FaceDetectionStage(**detector).run(FakeCtx())  # type: ignore[arg-type]
    return FaceStage(**params).run(FakeCtx(found)), models  # type: ignore[arg-type]


def expected_points(f: TrueFace) -> np.ndarray:
    return f.points(f.roll, np.array(f.center))[FACE5_IDX]


def test_upright_face(monkeypatch: pytest.MonkeyPatch) -> None:
    truth = TrueFace((1000.0, 700.0), 300.0, roll=0.1)
    out, models = run(monkeypatch, [truth])
    assert out.model == "fake-faces@0" and len(out.items) == 1
    face = out.items[0]
    assert face.landmarks is not None and face.landmarks.schema == FACE5
    np.testing.assert_allclose(face.landmarks.xy, expected_points(truth), atol=1.0)
    right, left = face.eye_right, face.eye_left
    assert right is not None and left is not None
    assert (right.center.x, right.center.y) == pytest.approx(
        tuple(expected_points(truth)[0]), abs=1
    )
    assert right.openness == pytest.approx(0.9) and left.openness == pytest.approx(0.3)
    assert face.smile == pytest.approx(0.1)
    assert right.confidence > 0.99 and right.aperture == pytest.approx(0.3, abs=1e-6)
    assert right.radius == pytest.approx(0.1 * 300, rel=1e-3)  # половина ширины глаза
    # уверенный первый проход: остальные повороты не пробуются (ранний выход + проверка
    # сходимости), хватает трёх проходов
    assert models.mesh_calls <= 3


@pytest.mark.parametrize("roll", [math.pi / 2, math.pi, -math.pi / 2])
def test_lying_and_upside_down_faces(monkeypatch: pytest.MonkeyPatch, roll: float) -> None:
    """Детектор видит у лежащего лица глаза «как у стоящего»; стадия перебирает повороты и
    выбирает верный — точки и стороны глаз совпадают с настоящими."""
    truth = TrueFace((1200.0, 800.0), 260.0, roll=roll, yunet_roll=0.0)
    out, _ = run(monkeypatch, [truth])
    assert len(out.items) == 1
    face = out.items[0]
    assert face.landmarks is not None
    np.testing.assert_allclose(face.landmarks.xy, expected_points(truth), atol=1.0)
    assert face.landmarks.get(KeypointRole.EYE_LEFT) is not None


def test_loose_box_converges(monkeypatch: pytest.MonkeyPatch) -> None:
    """Рамка детектора сильно сдвинута: первый проход неуверен, уточнения сходятся к лицу."""
    truth = TrueFace((1000.0, 700.0), 300.0, box_offset=0.45)
    out, models = run(monkeypatch, [truth])
    assert len(out.items) == 1
    face = out.items[0]
    assert face.landmarks is not None
    np.testing.assert_allclose(face.landmarks.xy, expected_points(truth), atol=0.02 * 300)
    assert models.mesh_calls > 5  # перебор поворотов и несколько уточнений
    # без сходимости (одно уточнение) точки остались бы далеко
    single, _ = run(monkeypatch, [truth], max_refine=1)
    assert single.items[0].landmarks is not None
    assert np.abs(single.items[0].landmarks.xy - expected_points(truth)).max() > 0.05 * 300


def test_unconfirmed_detections(monkeypatch: pytest.MonkeyPatch) -> None:
    """Сетка не признала: неуверенная находка отбрасывается, уверенная остаётся по детектору."""
    weak = TrueFace((500.0, 500.0), 200.0, score=0.7, is_face=False)
    strong = TrueFace((1800.0, 900.0), 200.0, score=0.95, is_face=False)
    out, _ = run(monkeypatch, [weak, strong])
    assert len(out.items) == 1
    face = out.items[0]
    assert face.score == pytest.approx(0.95)
    assert face.eye_right is not None and face.eye_right.openness is None
    assert face.eye_right.aperture is None and face.eye_right.confidence == pytest.approx(0.95)


def test_doubtful_faces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Сетка признала, но неуверенно: решает уверенность детектора (замеры — в FaceStage)."""
    back_of_head = TrueFace((500.0, 500.0), 300.0, score=0.62, logit_cap=4.9)
    in_hands = TrueFace((1700.0, 800.0), 300.0, score=0.77, logit_cap=3.7)
    out, _ = run(monkeypatch, [back_of_head, in_hands])
    assert len(out.items) == 1
    kept = out.items[0]
    assert kept.score == pytest.approx(0.77) and kept.eye_left is not None
    assert kept.eye_left.openness is not None  # по сетке


def test_small_face_by_detector_only(monkeypatch: pytest.MonkeyPatch) -> None:
    truth = TrueFace((300.0, 300.0), 30.0)  # мельче mesh_min_face = 40 px
    out, models = run(monkeypatch, [truth])
    assert models.mesh_calls == 0 and len(out.items) == 1
    face = out.items[0]
    right, left = face.eye_right, face.eye_left
    assert right is not None and left is not None and right.openness is None
    iod = math.dist((right.center.x, right.center.y), (left.center.x, left.center.y))
    assert right.radius == pytest.approx(0.24 * iod, rel=1e-4)
    assert right.center.x < left.center.x  # анфас: правый глаз человека на снимке слева


def test_scales_merge_and_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Лицо найдено на обоих масштабах — остаётся одно; лица — по убыванию уверенности."""
    faces = [
        TrueFace((500.0, 500.0), 200.0, score=0.8),
        TrueFace((1700.0, 800.0), 220.0, score=0.95),
        TrueFace((1100.0, 1300.0), 24.0, score=0.9),  # на 640 px — 6 px: только с 1280
    ]
    out, _ = run(monkeypatch, faces)
    assert [round(f.score, 2) for f in out.items] == [0.95, 0.9, 0.8]


def test_analyze_without_face_models_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "no-models"
    monkeypatch.setenv("PHOTORANKER_MODELS_DIR", str(empty))  # CLI его меняет; вернётся после теста
    write_jpeg(tmp_path / "shoot" / "a.jpg", real_rgb("astronaut"), taken=datetime(2026, 10, 7))
    lib = tmp_path / "lib.db"
    assert main(["--library", str(lib), "ingest", str(tmp_path / "shoot"), "--shoot", "s"]) == 0
    code = main(
        [
            "--library",
            str(lib),
            "analyze",
            "s",
            "--no-models",
            "--workers",
            "0",
            "--models-dir",
            str(empty),
        ]
    )
    assert code == 0
    err = capsys.readouterr().err
    assert "лица, пробы лиц, объекты, цели фокуса и серии по сходству не считаются" in err
    assert "fetch-models" in err
