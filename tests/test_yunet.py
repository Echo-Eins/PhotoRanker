"""YuNet в ONNX Runtime (photoranker_models.yunet) — те же находки, что cv2.FaceDetectorYN:
тот же вход (BGR, дополнение до кратного 32) и тот же разбор выходов и отсев дублей."""

import cv2
import numpy as np
import pytest

from photoranker.assets import YUNET, missing
from photoranker.domain.geometry import Size
from photoranker.imaging.decode import resize_area
from photoranker.pipeline.models import default_models_dir
from photoranker_models.yunet import nms_boxes
from tests.conftest import real_rgb
from tests.test_faces_real import DATA

pytestmark = pytest.mark.skipif(
    bool(missing((YUNET,), default_models_dir())), reason="нет YuNet (photoranker fetch-models)"
)


def images() -> list[np.ndarray]:
    out = [real_rgb("astronaut")]
    for path in sorted(DATA.glob("*.jpg")):
        bgr = cv2.imread(str(path))
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return out


@pytest.mark.parametrize("scale", [640, 1280])
def test_ort_detector_matches_opencv(scale: int) -> None:
    from photoranker.stages.faces import OrtDetector, face_models

    cv = face_models(default_models_dir())
    ort = OrtDetector(default_models_dir())
    found = 0
    for rgb in images():
        frame = Size(rgb.shape[1], rgb.shape[0])
        img = resize_area(rgb, frame.fit_within(scale))
        ref = cv.detect(img, 0.6, 0.3)
        got = ort.detect(img, 0.6, 0.3)
        assert got.shape == ref.shape
        if len(ref):
            np.testing.assert_allclose(got, ref, atol=0.05)  # шум сети: OpenCV DNN против ORT
        found += len(ref)
    assert found >= 3


def test_nms_like_opencv() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 5, 5], [0, 0, 10, 10]])
    scores = np.array([0.9, 0.8, 0.7, 0.9], np.float32)
    # устойчивая сортировка: при равной уверенности — по порядку; дубли с IoU > 0,3 — вон
    assert nms_boxes(boxes, scores, 0.6, 0.3, 5000) == [0, 2]
    assert nms_boxes(boxes, scores, 0.75, 0.3, 1) == [0]
    assert nms_boxes(boxes, scores, 0.95, 0.3, 5000) == []
