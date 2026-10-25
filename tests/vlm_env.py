"""Съёмка для проверок VLM: одна спорная серия — три одинаковых кадра подряд (подделки
конвейера из test_server_manifest: резкость по яркости), лучший и два равноценных ему."""

import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from photoranker.domain.photo import PhotoId, PhotoRecord, ShootId
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.runner import Runner
from photoranker.storage.catalog import Catalog
from tests.test_server_manifest import stages

type Source = Callable[[PhotoId], tuple[PhotoRecord, Path]]


def analyzed_disputed(
    tmp_path: Path, photo_factory: Callable[..., Path]
) -> tuple[Catalog, ShootId, Pipeline, Source]:
    for i in range(3):
        photo_factory(f"{i}.jpg", "astronaut", taken=datetime(2026, 10, 7, 12, 0, i))
    analysis, display = stages()
    catalog = Catalog(tmp_path / "lib.db")
    shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    assert Runner(catalog, analysis, workers=0, models=runtime).run(shoot).failed == 0
    paths = {rec.id: shoot.root / loc.rel_path for loc, rec in catalog.shoot_photos(shoot.id)}

    def source(pid: PhotoId) -> tuple[PhotoRecord, Path]:
        record = catalog.photo(pid)
        assert record is not None
        return record, paths[pid]

    return catalog, shoot.id, display, source
