"""Ввод OpenCV без передачи Unicode-путей его узким файловым API Windows."""

import os
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

_WINDOWS = sys.platform == "win32"


def read_buffer(path: Path) -> npt.NDArray[np.uint8]:
    """Файл открывает Python (Unicode и длинные пути), OpenCV получает только байты."""
    return np.frombuffer(path.read_bytes(), dtype=np.uint8)


def read_image(path: Path, flags: int) -> npt.NDArray[np.uint8]:
    buffer = read_buffer(path)
    try:
        image = cv2.imdecode(buffer, flags) if buffer.size else None
    except cv2.error as exc:
        raise OSError(f"{path}: не удалось декодировать изображение: {exc}") from exc
    if image is None:
        raise OSError(f"{path}: не удалось декодировать изображение")
    return np.asarray(image, dtype=np.uint8)


@contextmanager
def _tflite_file(path: Path) -> Iterator[str]:
    resolved = path.resolve()
    if not _WINDOWS or str(resolved).isascii():
        yield str(resolved)
        return
    # OpenCV 5.0 теряет engine=CLASSIC в буферной перегрузке TFLite. Файловая
    # перегрузка сохраняет все выходы FaceMesh; ей нужен временный ASCII-путь.
    # TEMP пользователя может содержать кириллицу. Следующие каталоги — штатные
    # общие места Windows; создаём только собственный случайный подкаталог.
    roots = [Path(tempfile.gettempdir())]
    if system := os.environ.get("SYSTEMROOT"):
        roots.append(Path(system) / "Temp")
    if public := os.environ.get("PUBLIC"):
        roots.append(Path(public))
    temp = None
    for root in roots:
        if not str(root).isascii():
            continue
        try:
            temp = tempfile.TemporaryDirectory(prefix="photoranker-model-", dir=root)
        except OSError:
            continue
        break
    if temp is None:
        raise OSError(
            f"{path}: для загрузки TFLite нужна доступная временная папка с ASCII-путём; "
            "проверьте доступ к TEMP, SystemRoot\\Temp или PUBLIC"
        )
    with temp as folder:
        copy = Path(folder) / "model.tflite"
        copy.write_bytes(path.read_bytes())
        yield str(copy)


def read_tflite(path: Path) -> Any:
    with _tflite_file(path) as filename:
        return cv2.dnn.readNetFromTFLite(filename, engine=cv2.dnn.ENGINE_CLASSIC)
