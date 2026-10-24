"""Кадры до 68 Мп: память, время, сквозной прогон. Медленные: pytest -m slow.

Замер в отдельном процессе: пик памяти (ru_maxrss) процесса тестов смешал бы всё подряд.
Время — процессорное (process_time), а не по часам: на занятой машине (2026-10-06 при
средней нагрузке 16 карта 68 Мп шла 27 с по часам против 3 с) время по часам меряет
чужую нагрузку, а не стоимость алгоритма. OpenCV — в один поток, так что процессорное
время и есть стоимость. Границы — по замерам 2026-10-06 (кадр 10096×6732) с запасом:
по памяти в 1,5 раза, по процессорному времени в 4 раза.

Если во время замера машина активно пользуется подкачкой, тест пропускается с числами:
вытесненные страницы не попадают в пик RSS, а их подкачка идёт в системное время
процесса, так что оба замера недостоверны (2026-10-06: виртуальная машина заняла 15 ГБ,
подкачка — 14 из 15 ГБ, пик «+0 МБ» и 3,3 с вместо 0,7). Ослаблять пороги ради такого
случая нельзя: тест перестал бы ловить настоящие регрессии.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from photoranker.domain.sharpness import SharpnessMap
from photoranker.ingest import ingest_directory
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.roles import SHARPNESS_MAP
from photoranker.pipeline.runner import Runner
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode
from tests.conftest import REAL_PHOTOS, real_rgb

pytestmark = pytest.mark.slow

W68, H68 = 10096, 6732  # 67,97 Мп

_MEASURE = """
import json, resource, sys, time
from pathlib import Path
import cv2
cv2.setNumThreads(1)
from photoranker.analysis.sharpness import SharpnessParams, frame_map, frame_sharpness
from photoranker.domain.photo import Orientation
from photoranker.imaging.decode import load_rgb
path, mode, orientation = Path(sys.argv[1]), sys.argv[2], Orientation(int(sys.argv[3]))
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
base = rss()
t0 = time.process_time()
rgb = load_rgb(path, orientation)
t1 = time.process_time()
m = frame_map(rgb, SharpnessParams(), None if mode == "full" else float(mode))
t2 = time.process_time()
f = frame_sharpness(m)
print(json.dumps({
    "decode_s": t1 - t0, "map_s": t2 - t1, "peak_extra_mb": rss() - base,
    "shape": list(rgb.shape), "size": [m.size.width, m.size.height],
    "log_ratio": f.log_ratio, "edge_sigma": f.edge_sigma,
}))
"""


@pytest.fixture(scope="module")
def frame68(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """68-Мп JPEG из реальных снимков, увеличенных втрое и уложенных плиткой."""
    tiles = [
        cv2.resize(real_rgb(n), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        for n in REAL_PHOTOS
    ]
    canvas = np.zeros((H68, W68, 3), np.uint8)
    y, i = 0, 0
    while y < H68:
        x, row_h = 0, 0
        while x < W68:
            t = tiles[i % len(tiles)]
            i += 1
            hh, ww = min(t.shape[0], H68 - y), min(t.shape[1], W68 - x)
            canvas[y : y + hh, x : x + ww] = t[:hh, :ww]
            x += ww
            row_h = max(row_h, hh)
        y += row_h
    path = tmp_path_factory.mktemp("f68") / "frame68.jpg"
    Image.fromarray(canvas).save(path, quality=92)
    return path


SWAP_TOLERANCE = 64 * 2**20  # байт подкачки за время замера, после которых он недостоверен


def swapped_bytes() -> int | None:
    """Сколько байт прошло через подкачку с загрузки системы (Linux); None — неизвестно."""
    try:
        fields = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    except OSError, ValueError:
        return None
    return (int(fields["pswpin"]) + int(fields["pswpout"])) * os.sysconf("SC_PAGE_SIZE")


def measure(path: Path, mode: str, orientation: int = 1) -> dict[str, object]:
    swap_before = swapped_bytes()
    out = subprocess.run(
        [sys.executable, "-c", _MEASURE, str(path), mode, str(orientation)],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    swap_after = swapped_bytes()
    if swap_before is not None and swap_after is not None:
        moved = swap_after - swap_before
        if moved > SWAP_TOLERANCE:
            pytest.skip(
                f"за время замера через подкачку прошло {moved / 2**20:.0f} МБ: "
                "память и время недостоверны, нужен прогон на машине без нехватки памяти"
            )
    return json.loads(out.stdout)  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    ("mode", "orientation", "max_extra_mb", "max_map_s"),
    [
        ("8", 1, 600, 3.0),  # замер: +399 МБ, 0,73 с
        ("8", 6, 600, 3.0),  # вертикальный кадр: +393 МБ, 0,65 с
        ("2.5", 1, 600, 3.0),  # любое число мегапикселей
        ("full", 1, 1020, 12.5),  # полное разрешение: +679 МБ, 3,1 с
    ],
)
@pytest.mark.skipif(os.name == "nt", reason="пик памяти — ru_maxrss (resource), только POSIX")
def test_68mp_memory_and_time(
    frame68: Path, mode: str, orientation: int, max_extra_mb: float, max_map_s: float
) -> None:
    r = measure(frame68, mode, orientation)
    w, h = r["size"]  # type: ignore[misc]
    if mode == "full":
        assert (w, h) == (W68, H68)
    else:
        assert w * h <= float(mode) * 1e6
        expected_w = (W68 if orientation == 1 else H68) * (float(mode) * 1e6 / (W68 * H68)) ** 0.5
        assert abs(w - expected_w) <= 1
    assert r["peak_extra_mb"] < max_extra_mb, r  # type: ignore[operator]
    assert r["map_s"] < max_map_s, r  # type: ignore[operator]
    assert r["log_ratio"] is not None and r["edge_sigma"] is not None


def test_68mp_through_pipeline(frame68: Path, tmp_path: Path) -> None:
    shoot_dir = tmp_path / "shoot"
    shoot_dir.mkdir()
    os.link(frame68, shoot_dir / "a.jpg")  # жёсткая: символьная в Windows требует прав
    with Catalog(tmp_path / "library.db") as catalog:
        shoot, report = ingest_directory(catalog, shoot_dir, "big")
        assert report.added == 1
        pipeline = default_pipeline(detection=False, faces=False)  # только карта: 8 Мп по умолчанию
        run = Runner(catalog, pipeline, workers=1).run(shoot)
        assert (run.computed, run.failed) == (1, 0)
        ((_, record),) = catalog.shoot_photos(shoot.id)
        assert record.size.area == W68 * H68
        stored = catalog.artifact(
            photo_scope(record.id), "sharpness_map", pipeline.fingerprint(SHARPNESS_MAP)
        )
        assert stored is not None and stored.payload is not None
        m = decode(SharpnessMap, stored.payload)
        assert m.frame.area == W68 * H68 and m.size.area <= 8e6
        assert len(stored.payload.arrays or b"") < 200_000  # компактно и для 68 Мп
