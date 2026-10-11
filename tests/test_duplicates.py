"""Почти дубликаты и рёбра «похож» (docs/GROUPS.md, раздел 5): другая версия того же
снимка — duplicate_of и итог duplicate; соседние кадры серийной съёмки — не дубликаты."""

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from photoranker.domain.geometry import Size
from photoranker.domain.photo import (
    CameraId,
    CaptureInfo,
    ImageFormat,
    Orientation,
    PhotoId,
    PhotoRecord,
    TimeSource,
)
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime
from photoranker.pipeline.setup import AnalysisSetup
from photoranker.server import jobs
from photoranker.server.regroup import same_moment_other_file
from photoranker.storage.catalog import Catalog
from tests.conftest import real_rgb, write_jpeg
from tests.server_env import H, server
from tests.test_server_manifest import check, stages

T = datetime(2026, 10, 7, 12, 0, 0)


def rec(pid: str, w: int, h: int, size: int, *, exif: bool = True, t: datetime = T) -> PhotoRecord:
    source = TimeSource.EXIF_ORIGINAL if exif else TimeSource.FILE_MTIME
    capture = CaptureInfo(t, source, CameraId("Canon", "R6"))
    return PhotoRecord(
        PhotoId(pid), ImageFormat.JPEG, size, Size(w, h), Orientation.NORMAL, capture
    )


def test_burst_is_not_a_duplicate_but_versions_are() -> None:
    a = rec("a", 6000, 4000, 9_000_000)
    burst = rec("b", 6000, 4000, 8_800_000)  # та же секунда, те же размеры — соседний кадр
    assert not same_moment_other_file(a, burst, 0.99)
    small = rec("c", 2048, 1365, 1_200_000)  # уменьшенная копия
    assert same_moment_other_file(a, small, 0.98)
    recompressed = rec("d", 6000, 4000, 3_000_000)  # пересохранена с другим качеством
    assert same_moment_other_file(a, recompressed, 0.98)
    stripped = rec("e", 1600, 1067, 400_000, exif=False, t=datetime(2026, 10, 9, 8))
    assert same_moment_other_file(a, stripped, 0.99)  # без EXIF, те же пропорции
    assert not same_moment_other_file(a, stripped, 0.98)  # без EXIF — порог строже
    cropped = rec("f", 1600, 1600, 400_000, exif=False)
    assert not same_moment_other_file(a, cropped, 0.995)  # другие пропорции — кадрирован
    later = rec("g", 2048, 1365, 1_200_000, t=datetime(2026, 10, 7, 12, 0, 1))
    assert not same_moment_other_file(a, later, 0.99)  # другой момент


def test_duplicate_in_manifest(tmp_path: Path) -> None:
    shoot = tmp_path / "shoot"
    big = cv2.resize(real_rgb("astronaut"), (1024, 1024), interpolation=cv2.INTER_CUBIC)
    write_jpeg(shoot / "IMG_1.jpg", big, taken=T)
    write_jpeg(
        shoot / "IMG_1_small.jpg",
        cv2.resize(big, (400, 400), interpolation=cv2.INTER_AREA),
        taken=T,
    )
    write_jpeg(shoot / "IMG_2.jpg", real_rgb("coffee"), taken=datetime(2026, 10, 7, 12, 5))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        s, _ = ingest_directory(catalog, shoot, "s")
    analysis, display = stages()
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    with server(
        tmp_path, lambda: AnalysisSetup(analysis, runtime, ()), catalog=path, display=display
    ) as (
        services,
        client,
    ):
        client.post(f"/api/v1/shoots/{s.id}/analyze", json={}, headers=H)
        deadline = time.monotonic() + 60
        while any(
            j.state.value in ("queued", "running") for j in jobs.recent(services.db.catalog())
        ):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        m = check(client.get(f"/api/v1/shoots/{s.id}/manifest").json())
        edges = services.db.catalog().fetch("SELECT kind, a, b, weight FROM edges")
    by_path = {p["client"]["files"][0]["path"]: p for p in m["photos"]}
    main, small = by_path["IMG_1.jpg"], by_path["IMG_1_small.jpg"]
    assert small["duplicate_of"] == main["photo_id"] and main["duplicate_of"] is None
    assert small["decision"]["value"] == "duplicate" and small["decision"]["rating"] == 0
    assert main["decision"]["value"] == "best"  # лучший серии — основная версия
    assert m["summary"]["duplicates"] == 1
    kinds = {e["kind"] for e in edges}
    assert kinds == {"duplicate", "similar"}
    dup = next(e for e in edges if e["kind"] == "duplicate")
    assert (dup["a"], dup["b"]) == (small["photo_id"], main["photo_id"]) and dup["weight"] >= 0.97
    _ = (np, Image)
