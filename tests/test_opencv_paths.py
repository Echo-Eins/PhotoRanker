"""Unicode-файлы: настоящий декодер и модели, с отказом строковых API OpenCV."""

import os
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from photoranker.assets import FACE_ASSETS, SFACE, missing
from photoranker.domain.photo import Orientation
from photoranker.imaging import opencv_io
from photoranker.imaging.decode import load_rgb, load_working
from photoranker.imaging.exif import read_header
from photoranker.pipeline.models import default_models_dir
from photoranker.stages.face_embeddings import recognizer
from photoranker.stages.faces import FaceModels
from tests.conftest import real_rgb, write_jpeg


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
@pytest.mark.parametrize("orientation", [1, 6, 8])
def test_unicode_full_and_reduced_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, orientation: int
) -> None:
    picture = cv2.resize(real_rgb("astronaut"), (2048, 1536))
    plain = write_jpeg(tmp_path / "plain", picture, fmt=fmt, orientation=orientation)
    unicode = tmp_path / "Для проекта #1 %20" / "Татьяна 猫.jpg"
    unicode.parent.mkdir()
    shutil.copyfile(plain, unicode)
    header = read_header(plain)
    rgb = load_rgb(plain, header.orientation)
    working = load_working(plain, header.orientation, header.stored_size, 256)

    def narrow_file_api(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("OpenCV не должен открывать путь фотографии")

    monkeypatch.setattr(cv2, "imread", narrow_file_api)
    paths = [unicode]
    if os.name == "nt":
        paths.append(Path("\\\\?\\" + str(unicode.resolve())))
    for path in paths:
        np.testing.assert_array_equal(load_rgb(path, header.orientation), rgb)
        np.testing.assert_array_equal(
            load_working(path, header.orientation, header.stored_size, 256), working
        )


def test_empty_and_missing_image_keep_path_in_error(tmp_path: Path) -> None:
    path = tmp_path / "пустой.jpg"
    with pytest.raises(FileNotFoundError):
        opencv_io.read_image(path, cv2.IMREAD_COLOR)
    path.touch()
    with pytest.raises(OSError, match=r"пустой\.jpg"):
        opencv_io.read_image(path, cv2.IMREAD_COLOR)


def test_tflite_temp_cleanup_and_unicode_temp_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "модель.tflite"
    source.write_bytes(b"model bytes")
    monkeypatch.setattr(opencv_io, "_WINDOWS", True)
    monkeypatch.setattr(opencv_io.tempfile, "gettempdir", lambda: str(tmp_path / "Татьяна"))
    system = tmp_path / "Windows"
    temp = system / "Temp"
    temp.mkdir(parents=True)
    monkeypatch.setenv("SYSTEMROOT", str(system))
    monkeypatch.delenv("PUBLIC", raising=False)
    with pytest.raises(RuntimeError, match="loader failed"), opencv_io._tflite_file(source) as p:
        assert p.isascii() and Path(p).read_bytes() == source.read_bytes()
        assert temp in Path(p).parents
        raise RuntimeError("loader failed")
    assert list(temp.iterdir()) == []
    assert source.read_bytes() == b"model bytes"


@pytest.mark.slow
@pytest.mark.skipif(
    bool(missing((*FACE_ASSETS, SFACE), default_models_dir())), reason="нет моделей лиц"
)
def test_real_face_models_with_unicode_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = tmp_path / "Татьяна" / "PhotoRanker" / "models"
    models.mkdir(parents=True)
    for asset in (*FACE_ASSETS, SFACE):
        shutil.copyfile(asset.path(default_models_dir()), asset.path(models))
        for member in asset.members:
            dest = asset.member(models, member)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset.member(default_models_dir(), member), dest)
    # На Linux тоже проверяем обход Unicode TEMP; сам TFLite остаётся настоящим.
    monkeypatch.setattr(opencv_io, "_WINDOWS", True)
    original = cv2.dnn.readNetFromTFLite

    def ascii_tflite(path: str, **kwargs: Any) -> Any:
        assert path.isascii()
        return original(path, **kwargs)

    monkeypatch.setattr(cv2.dnn, "readNetFromTFLite", ascii_tflite)
    path = write_jpeg(tmp_path / "Для проекта" / "лицо.jpg", real_rgb("astronaut"))
    rgb = load_rgb(path, Orientation.NORMAL)
    if os.name == "nt":
        models = Path("\\\\?\\" + str(models.resolve()))
    face = FaceModels(models)
    assert {"Identity", "Identity_1"} <= set(face._mesh.getUnconnectedOutLayersNames())
    rows = face.detect(rgb, 0.6, 0.3)
    assert len(rows) == 1
    # Выполнить оба выхода FaceMesh и Blendshape, а не только создать сеть.
    face._mesh.setInput(np.zeros((1, 3, 256, 256), np.float32))
    landmarks, presence = face._mesh.forward(["Identity", "Identity_1"])
    assert landmarks.size == 478 * 3 and presence.size == 1
    expression = face.expression(np.asarray(landmarks).reshape(478, 3)[:, :2])
    assert 0 <= expression.blink_left <= 1
    sf = recognizer(models)
    crop = sf.alignCrop(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), rows[0])
    assert sf.feature(crop).shape == (1, 128)
