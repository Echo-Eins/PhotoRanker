"""Ф0 (а, б): данные прототипа Атласа — эмбеддинги DINOv2 и миниатюры в атласах текстур.

Берёт съёмку из каталога (эмбеддинги уже посчитаны: analyze --role embedding), пишет в
~/.cache/photoranker/f0/atlas/web:
    embeddings.npy   (N, D) float32, порядок — как в ids.json
    ids.json         [photo_id, ...]
    page-K.jpg       атласы 4096×4096 из квадратных миниатюр CELL×CELL (центр кадра)
Замер, не продукт.

    .venv/bin/python tools/f0/atlas_data.py --library ~/.cache/photoranker/f0/atlas/lib.db
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from photoranker.domain.photo import Orientation
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.roles import EMBEDDING
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode

PAGE = 4096
CELL = 64
PER_ROW = PAGE // CELL
PER_PAGE = PER_ROW * PER_ROW
T = Image.Transpose
TRANSPOSE = {  # как в ImageOps.exif_transpose
    2: T.FLIP_LEFT_RIGHT, 3: T.ROTATE_180, 4: T.FLIP_TOP_BOTTOM,
    5: T.TRANSPOSE, 6: T.ROTATE_270, 7: T.TRANSVERSE, 8: T.ROTATE_90,
}  # fmt: skip


def thumb(job: tuple[str, int]) -> np.ndarray:
    path, orientation = job
    with Image.open(path) as im:
        im.draft("RGB", (CELL * 2, CELL * 2))  # JPEG декодируется сразу уменьшенным
        im = im.convert("RGB")
        if orientation != Orientation.NORMAL:
            im = im.transpose(TRANSPOSE[orientation])
        w, h = im.size
        side = min(w, h)
        box = ((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)
        return np.asarray(im.resize((CELL, CELL), Image.Resampling.LANCZOS, box=box))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--shoot", default="atlas20k")
    parser.add_argument("--out", type=Path, default=Path.home() / ".cache/photoranker/f0/atlas/web")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pipeline = default_pipeline()
    fingerprint = pipeline.fingerprint(EMBEDDING)
    ids, vectors, jobs = [], [], []
    with Catalog(args.library) as catalog:
        (shoot,) = [s for s in catalog.shoots() if s.name == args.shoot]
        for loc, rec in catalog.shoot_photos(shoot.id):
            stored = catalog.artifact(photo_scope(rec.id), EMBEDDING.name, fingerprint)
            if stored is None or stored.payload is None:
                continue
            ids.append(rec.id)
            vectors.append(decode(EMBEDDING.output, stored.payload).vector)
            jobs.append((str(shoot.root / loc.rel_path), int(rec.orientation)))
    emb = np.stack(vectors).astype(np.float32)
    np.save(args.out / "embeddings.npy", emb)
    (args.out / "ids.json").write_text(json.dumps(ids))
    print(f"эмбеддингов {emb.shape}")

    with ProcessPoolExecutor(args.workers) as pool:
        tiles = list(pool.map(thumb, jobs, chunksize=64))
    for k in range(0, len(tiles), PER_PAGE):
        page = np.zeros((PAGE, PAGE, 3), np.uint8)
        for i, t in enumerate(tiles[k : k + PER_PAGE]):
            r, c = divmod(i, PER_ROW)
            page[r * CELL : (r + 1) * CELL, c * CELL : (c + 1) * CELL] = t
        Image.fromarray(page).save(args.out / f"page-{k // PER_PAGE}.jpg", quality=88)
    print(f"страниц {(len(tiles) + PER_PAGE - 1) // PER_PAGE} по {PER_PAGE} миниатюр {CELL} px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
