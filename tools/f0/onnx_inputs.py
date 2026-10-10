"""Ф0 (д), шаг 1 из 3: входы сверки ONNX — так же, как их готовит конвейер.

Для первых 200 кадров съёмки atlas20k (по пути: test2017 COCO): рабочая копия ≤ 1280 px
(load_working — вход YOLO26) и вход DINOv2 (embed_input, короткая сторона 224), плюс
эмбеддинг из каталога — его посчитал нынешний процесс моделей (torch, fp16). Пишет
~/.cache/photoranker/f0/onnx/inputs.npz. Замер, не продукт.

    ~/.cache/photoranker/f0/venv/bin/python tools/f0/onnx_inputs.py
"""

from pathlib import Path

import numpy as np

from photoranker.imaging.decode import load_working
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.roles import EMBEDDING
from photoranker.stages.embedding import EmbeddingStage, embed_input
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode

LIBRARY = Path.home() / ".cache/photoranker/f0/atlas/lib.db"
OUT = Path.home() / ".cache/photoranker/f0/onnx"
COUNT = 200


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    stage = EmbeddingStage()
    fingerprint = default_pipeline().fingerprint(EMBEDDING)
    arrays: dict[str, np.ndarray] = {}
    names = []
    with Catalog(LIBRARY) as catalog:
        (shoot,) = [s for s in catalog.shoots() if s.name == "atlas20k"]
        photos = [(loc, rec) for loc, rec in catalog.shoot_photos(shoot.id)]
        photos = sorted(photos, key=lambda p: p[0].rel_path)[:COUNT]  # test/… идут первыми
        for i, (loc, rec) in enumerate(photos):
            working = load_working(
                shoot.root / loc.rel_path, rec.orientation, rec.stored_size, 1280
            )
            stored = catalog.artifact(photo_scope(rec.id), EMBEDDING.name, fingerprint)
            assert stored is not None and stored.payload is not None
            arrays[f"work_{i}"] = working
            arrays[f"embed_{i}"] = embed_input(working, stage.short_side, stage.patch)
            arrays[f"vector_{i}"] = decode(EMBEDDING.output, stored.payload).vector
            names.append(loc.rel_path)
    np.savez(OUT / "inputs.npz", names=np.array(names), **arrays)
    print(f"{len(names)} кадров: {names[0]} … {names[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
