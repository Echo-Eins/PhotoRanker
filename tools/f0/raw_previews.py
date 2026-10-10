"""Ф0 (е): встроенные превью RAW — размер против сенсора, время извлечения и проявки, EXIF.

Образцы — raw.pixls.us (CC0) в ~/.cache/photoranker/datasets/raw. Замер, не продукт.

    ~/.cache/photoranker/f0/venv/bin/python tools/f0/raw_previews.py
"""

import io
import sys
import time
from pathlib import Path

import rawpy
from PIL import ExifTags, Image

ROOT = Path.home() / ".cache" / "photoranker" / "datasets" / "raw"


def exif_time(img: Image.Image) -> str | None:
    exif = img.getexif()
    sub = exif.get_ifd(ExifTags.IFD.Exif)
    return sub.get(ExifTags.Base.DateTimeOriginal) or exif.get(ExifTags.Base.DateTime)


def main() -> int:
    print(
        f"{'файл':<58} {'сенсор':>11} {'превью':>11} {'доля':>5} {'превью мс':>9}"
        f" {'½ проявка мс':>12} {'EXIF превью':>12}"
    )
    for path in sorted(ROOT.iterdir(), key=lambda p: p.name.lower()):
        with rawpy.imread(str(path)) as raw:
            s = raw.sizes
            w, h = (s.iwidth, s.iheight) if s.flip in (0, 3) else (s.iheight, s.iwidth)
            t0 = time.perf_counter()
            try:
                thumb = raw.extract_thumb()
            except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError) as e:
                thumb = None
                err = type(e).__name__
            t1 = time.perf_counter()
            try:
                raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
                develop = f"{1000 * (time.perf_counter() - t1):.0f}"
            except rawpy.LibRawError as e:
                develop = type(e).__name__.removeprefix("LibRaw")[:12]
        if thumb is None:
            pw = ph = 0
            when = err
        elif thumb.format is rawpy.ThumbFormat.JPEG:
            im = Image.open(io.BytesIO(thumb.data))
            pw, ph = im.size
            when = exif_time(im) or "нет"
        else:
            ph, pw = thumb.data.shape[:2]
            when = "bitmap"
        long_sensor, long_prev = max(w, h), max(pw, ph)
        print(
            f"{path.name[:58]:<58} {w:>5}×{h:<5} {pw:>5}×{ph:<5} {long_prev / long_sensor:5.2f}"
            f" {1000 * (t1 - t0):9.0f} {develop:>12} {str(when)[:19]:>12}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
