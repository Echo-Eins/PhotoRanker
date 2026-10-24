from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms, ImageOps

from photoranker.domain.geometry import Size
from photoranker.domain.photo import ImageFormat, Orientation, TimeSource
from photoranker.imaging.decode import (
    _load_with_pillow,
    apply_orientation,
    has_foreign_profile,
    load_rgb,
    luminance,
)
from photoranker.imaging.exif import UnsupportedImageError, read_header
from tests.conftest import real_rgb, write_jpeg


@pytest.mark.parametrize("orientation", list(Orientation))
def test_orientation_matches_pillow_exif_transpose(
    tmp_path: Path, orientation: Orientation
) -> None:
    """Два независимых пути: наша таблица преобразований и ImageOps.exif_transpose."""
    stored = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)  # несимметричная картинка
    path = write_jpeg(tmp_path / "o.png", stored, orientation=int(orientation), fmt="PNG")
    with Image.open(path) as img:
        expected = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))
    np.testing.assert_array_equal(apply_orientation(stored, orientation), expected)
    header = read_header(path)
    assert header.orientation is orientation
    np.testing.assert_array_equal(load_rgb(path, header.orientation), expected)
    assert header.orientation.oriented_size(header.stored_size) == Size(
        expected.shape[1], expected.shape[0]
    )


def test_header_reads_capture_details(tmp_path: Path) -> None:
    path = write_jpeg(
        tmp_path / "a.jpg",
        real_rgb("coffee"),
        orientation=6,
        taken=datetime(2026, 10, 6, 14, 30, 15),
        subsec="05",
        offset="+03:00",
        camera=("Canon", "EOS R6"),
        exposure=(1, 250),
    )
    h = read_header(path)
    assert h.format is ImageFormat.JPEG
    assert h.stored_size == Size(600, 400)
    assert h.orientation is Orientation.ROTATE_90_CW
    c = h.capture
    # «05» — это 0,05 с, а не 0,5: доли секунды записаны цифрами после запятой.
    assert c.captured_at == datetime(
        2026, 10, 6, 14, 30, 15, 50000, tzinfo=timezone(timedelta(hours=3))
    )
    assert c.time_source is TimeSource.EXIF_ORIGINAL
    assert (c.camera.make, c.camera.model) == ("Canon", "EOS R6")
    assert c.exposure_time_s == pytest.approx(1 / 250)


def test_header_without_exif_falls_back_to_mtime(tmp_path: Path) -> None:
    path = tmp_path / "plain.png"
    Image.fromarray(real_rgb("chelsea")).save(path)
    h = read_header(path, mtime=1_700_000_000.0)
    assert h.capture.time_source is TimeSource.FILE_MTIME
    assert h.capture.captured_at == datetime.fromtimestamp(1_700_000_000.0)
    assert read_header(path).capture.time_source is TimeSource.UNKNOWN


def test_unsupported_and_broken_files(tmp_path: Path) -> None:
    gif = tmp_path / "x.gif"
    Image.fromarray(real_rgb("chelsea")).save(gif)
    with pytest.raises(UnsupportedImageError):
        read_header(gif)
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"\xff\xd8\xff\xe0 definitely not a jpeg")
    with pytest.raises(OSError):
        read_header(broken)


def test_sixteen_bit_png_is_scaled_not_clipped(tmp_path: Path) -> None:
    gray16 = (np.linspace(0, 65535, 64 * 64).reshape(64, 64)).astype(np.uint16)
    path = tmp_path / "g16.png"
    Image.fromarray(gray16).save(path)
    rgb = load_rgb(path, Orientation.NORMAL)
    assert rgb.dtype == np.uint8 and rgb.shape == (64, 64, 3)
    assert rgb[0, 0, 0] == 0 and rgb[-1, -1, 0] == 255
    assert 120 <= rgb[32, 0, 0] <= 135  # середина шкалы, а не насыщение


def test_luminance_rec709() -> None:
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]], np.uint8)
    np.testing.assert_allclose(luminance(rgb)[0], [0.2126, 0.7152, 0.0722, 1.0], atol=1e-6)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_opencv_and_pillow_decoding_agree(tmp_path: Path, fmt: str) -> None:
    """Обычный путь (OpenCV) и путь с управлением цветом (Pillow) — независимые декодеры
    одного файла; без чужого ICC-профиля они обязаны совпасть бит в бит."""
    path = write_jpeg(tmp_path / f"x.{fmt.lower()}", real_rgb("astronaut"), fmt=fmt)
    np.testing.assert_array_equal(
        load_rgb(path, Orientation.NORMAL), _load_with_pillow(path, to_srgb=True)
    )


def test_embedded_profiles(tmp_path: Path) -> None:
    rgb = real_rgb("coffee")
    plain = tmp_path / "plain.jpg"
    Image.fromarray(rgb).save(plain, quality=95)
    srgb_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    tagged = tmp_path / "srgb.jpg"
    Image.fromarray(rgb).save(tagged, quality=95, icc_profile=srgb_icc)
    with Image.open(tagged) as img:
        assert not has_foreign_profile(img)  # sRGB — не чужой, идёт быстрым путём
    np.testing.assert_array_equal(
        load_rgb(tagged, Orientation.NORMAL), load_rgb(plain, Orientation.NORMAL)
    )
    # Чужой профиль, который к RGB не применим, не должен ронять чтение.
    lab_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB")).tobytes()
    odd = tmp_path / "lab.jpg"
    Image.fromarray(rgb).save(odd, quality=95, icc_profile=lab_icc)
    with Image.open(odd) as img:
        assert has_foreign_profile(img)
    assert load_rgb(odd, Orientation.NORMAL).shape == rgb.shape


def test_cli_output_to_a_cp1251_pipe_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Вывод в файл или трубу — в кодировке системы: на русской Windows это cp1251, а в отчёте
    sharpness есть «σ» и «×» — команда падала с UnicodeEncodeError, не дописав отчёт."""
    import io
    import sys

    from photoranker import cli

    photo = write_jpeg(tmp_path / "a.jpg", real_rgb("astronaut"))
    raw = io.BytesIO()
    pipe = io.TextIOWrapper(raw, encoding="cp1251", errors="strict", write_through=True)
    monkeypatch.setattr(sys, "stdout", pipe)
    assert cli.main(["sharpness", str(photo)]) == 0
    text = raw.getvalue().decode("cp1251")
    assert "спектральный показатель" in text and "a.jpg: 512?512" in text
