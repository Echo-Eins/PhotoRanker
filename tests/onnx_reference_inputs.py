"""Входы контрактной проверки моделей ONNX — ровно такие, какие конвейер подаёт моделям.

Снимки — из репозитория (tests/data, CC0 и общественное достояние) и встроенные в
scikit-image (astronaut — NASA, общественное достояние; chelsea и coffee — CC0). Для
каждого: рабочая копия ≤ 1280 px (load_working), её уменьшения по площади до масштабов
детекции (как stages.detection.predict_scales), вход DINOv2 (embed_input) и SigLIP 2
(SemanticStage.square).

Эталон снимает tools/export_onnx.py в среде с torch:
    .venv/bin/python -m tests.onnx_reference_inputs ~/.cache/photoranker/onnx-inputs.npz
и проверяет tests/test_models_onnx_real.py.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from photoranker.imaging.decode import load_working, resize_area
from photoranker.imaging.exif import read_header
from photoranker.ingest import content_id
from photoranker.stages.embedding import EmbeddingStage, embed_input
from photoranker.stages.semantic import SemanticStage

DATA = Path(__file__).parent / "data"
REFERENCE = DATA / "onnx_reference"
SCALES = (640, 1280)
REPO_IMAGES = ("faces/closed_eyes.jpg", "faces/upside_down.jpg", "animals/goat.jpg")
SKIMAGE_IMAGES = ("astronaut", "chelsea", "coffee")


def _skimage_file(name: str, scratch: Path) -> Path:
    from skimage import data

    path = scratch / f"{name}.png"
    if not path.exists():
        Image.fromarray(getattr(data, name)()).save(path)
    return path


def reference_inputs(scratch: Path) -> dict[str, np.ndarray]:
    """{"<имя>/work_<масштаб>", "<имя>/embed", "<имя>/semantic": RGB uint8}; scratch — куда
    выложить картинки scikit-image файлами (их декодирует тот же load_working)."""
    scratch.mkdir(parents=True, exist_ok=True)
    files = [(Path(p).stem, DATA / p) for p in REPO_IMAGES]
    files += [(name, _skimage_file(name, scratch)) for name in SKIMAGE_IMAGES]
    stage = EmbeddingStage()
    out: dict[str, np.ndarray] = {}
    for name, path in files:
        meta = read_header(path)
        working = load_working(path, meta.orientation, meta.stored_size, max(SCALES))
        frame = meta.orientation.oriented_size(meta.stored_size)
        for scale in SCALES:
            out[f"{name}/work_{scale}"] = resize_area(working, frame.fit_within(scale))
        out[f"{name}/embed"] = embed_input(working, stage.short_side, stage.patch)
        out[f"{name}/semantic"] = SemanticStage().square(working)
        out[f"{name}/id"] = np.array(content_id(path))
        # пиксели файла: у картинок scikit-image байты PNG зависят от сборки zlib и Pillow
        # (в Windows — другие), а снимок тот же, если пиксели — те же
        out[f"{name}/pixels"] = np.array(
            _pixels_digest(np.asarray(Image.open(path).convert("RGB")))
        )
    return out


def _pixels_digest(rgb: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(rgb, np.uint8).tobytes()).hexdigest()


def skimage_digest(name: str) -> str:
    """Пиксели картинки scikit-image — те, на которых снят эталон."""
    from skimage import data

    return _pixels_digest(np.asarray(Image.fromarray(getattr(data, name)()).convert("RGB")))


def main() -> int:
    target = Path(sys.argv[1]).expanduser()
    arrays = reference_inputs(target.parent / "onnx-inputs-images")
    np.savez(target, **arrays)
    print(f"{target}: {len(arrays)} массивов")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
