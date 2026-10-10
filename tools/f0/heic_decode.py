"""Ф0 (е): HEIC/HEIF телефонов и камер через pillow-heif — размер, глубина, EXIF, поворот.

Образцы — тесты pillow-heif (BSD-3) в ~/.cache/photoranker/datasets/heic. Замер, не продукт.

    ~/.cache/photoranker/f0/venv/bin/python tools/f0/heic_decode.py
"""

import sys
import time
from pathlib import Path

import pillow_heif
from PIL import ExifTags, Image, ImageOps

ROOT = Path.home() / ".cache" / "photoranker" / "datasets" / "heic"


def main() -> int:
    pillow_heif.register_heif_opener()
    print(
        f"{'файл':<20} {'камера':<22} {'кадров':>6} {'бит':>3} {'размер':>11} {'Orient':>6}"
        f" {'после поворота':>14} {'мс':>5} время EXIF"
    )
    for path in sorted(ROOT.iterdir()):
        container = pillow_heif.open_heif(path, convert_hdr_to_8bit=False)
        depth = container.info.get("bit_depth", 8)
        t0 = time.perf_counter()
        try:
            img = Image.open(path)
        except Image.DecompressionBombError:
            w, h = container.size
            print(
                f"{path.name[:20]:<20} {'':<22} {len(container):>6} {depth:>3} {w:>5}×{h:<5}"
                f"  отказ: {w * h / 1e6:.0f} Мп больше предела Pillow"
            )
            continue
        with img:
            img.load()
            ms = 1000 * (time.perf_counter() - t0)
            exif = img.getexif()
            sub = exif.get_ifd(ExifTags.IFD.Exif)
            make, model = exif.get(ExifTags.Base.Make, ""), exif.get(ExifTags.Base.Model, "")
            camera = f"{make} {model}".strip()
            orient = exif.get(ExifTags.Base.Orientation, "—")
            turned = ImageOps.exif_transpose(img)
            w, h = img.size
            tw, th = turned.size
        print(
            f"{path.name[:20]:<20} {camera[:22]:<22} {len(container):>6} {depth:>3}"
            f" {w:>5}×{h:<5} {orient!s:>6} {tw:>6}×{th:<7} {ms:5.0f}"
            f" {sub.get(ExifTags.Base.DateTimeOriginal, 'нет')}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
