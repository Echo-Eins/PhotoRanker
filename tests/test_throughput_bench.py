"""Замер скорости (tools/throughput_bench.py): кадры из немногих снимков — у каждого свои
байты (иначе каталог склеит копии) и своё время съёмки."""

import importlib.util
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

from photoranker.imaging.exif import read_header
from photoranker.ingest import content_id
from tests.conftest import real_rgb, write_jpeg

ROOT = Path(__file__).parents[1]


def load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "throughput_bench", ROOT / "tools/throughput_bench.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["throughput_bench"] = module
    spec.loader.exec_module(module)
    return module


def test_replicas_are_distinct_frames(tmp_path: Path) -> None:
    sources = [
        write_jpeg(tmp_path / "src" / "a.jpg", real_rgb("astronaut")),
        write_jpeg(tmp_path / "src" / "b.jpg", real_rgb("coffee")),
    ]
    out = tmp_path / "frames"
    load().replicate(sources, 5, out)
    frames = sorted(out.iterdir())
    assert len(frames) == 5
    assert len({content_id(p) for p in frames}) == 5  # даже копии одного снимка — разные
    times = [read_header(p).capture.captured_at for p in frames]
    assert all(t is not None for t in times)
    assert [(b - a).total_seconds() for a, b in pairwise(times)] == [3.0] * 4
    w, h = read_header(frames[0]).stored_size.width, read_header(frames[0]).stored_size.height
    assert 0.85 * 512 - 1 <= w <= 512 and 0.85 * 512 - 1 <= h <= 512  # кадрирование 85–100 %
