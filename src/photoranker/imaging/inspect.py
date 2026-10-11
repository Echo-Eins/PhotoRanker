"""Проверка недоверенного файла перед тем, как он станет кадром (docs/SERVER.md, раздел 9).

Вызывается в процессе песочницы (photoranker.pipeline.sandbox) с пределом памяти и сроком:
заголовок и полное декодирование тем же путём, что у конвейера (OpenCV или Pillow с
переводом цвета по ICC). Файл, который роняет или раздувает декодер, отсекается здесь —
до рабочих процессов анализа и до процесса моделей, которому предел памяти поставить
нельзя (CUDA резервирует адресное пространство гигабайтами)."""

from pathlib import Path

from photoranker.domain.photo import Orientation
from photoranker.imaging import MAX_PIXELS
from photoranker.imaging.decode import load_rgb
from photoranker.imaging.exif import ImageHeader, read_header


class TooManyPixels(ValueError):
    pass


def inspect(path: Path, max_pixels: int = MAX_PIXELS) -> ImageHeader:
    header = read_header(path)
    if header.stored_size.area > max_pixels:
        megapixels = f"{max_pixels / 1e6:g}".replace(".", ",")
        raise TooManyPixels(f"кадр больше {megapixels} Мп")
    # без поворота: декодер — тот же, а лишняя копия кадра памяти не нужна
    load_rgb(path, Orientation.NORMAL)
    return header
