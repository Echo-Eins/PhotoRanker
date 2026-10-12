"""Исполнитель моделей внутри конвейера — на поддельной модели (процесс текущего интерпретатора)."""

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from PIL import Image

from photoranker.analysis.sharpness import SharpnessParams
from photoranker.domain.photo import Shoot
from photoranker.domain.subjects import Detections
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import (
    LoadedModel,
    ModelRuntime,
    ModelSpec,
    ModelStage,
    ModelsUnavailableError,
)
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import DETECTIONS, Role, Scope
from photoranker.pipeline.runner import Runner, assign_waves
from photoranker.pipeline.stage import PhotoContext, PhotoStage
from photoranker.stages.detection import to_detections
from photoranker.stages.sharpness import SharpnessMapStage
from photoranker.storage.catalog import Catalog, photo_scope
from photoranker.storage.codec import decode

FAIL = 7  # первый пиксель рабочей копии, на котором поддельная модель падает


@dataclass(frozen=True)
class People:
    count: int


PEOPLE = Role("t_people", Scope.PHOTO, People)


@dataclass(frozen=True)
class FakeDetectionStage(ModelStage[Detections]):
    implementation: ClassVar[str] = "test.fake-detect"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = DETECTIONS
    batch: int = 3
    options: tuple[tuple[str, Any], ...] = (("fail_marker", FAIL),)

    def model_spec(self) -> ModelSpec:
        return ModelSpec("fake", "fake.pt", "segment", options=self.options)

    def input_side(self) -> int:
        return 256

    def predict(self, model: LoadedModel, ctxs: Sequence[PhotoContext]) -> list[Detections]:
        working = [c.working(256) for c in ctxs]
        raws = model.predict(
            [w.rgb for w in working], imgsz=256, conf=0.25, iou=0.7, max_det=10, mask_grid=16
        )
        return [
            to_detections(r, model.names, w.to_canonical, c.record.size, model_id=model.model_id)
            for r, w, c in zip(raws, working, ctxs, strict=True)
        ]


@dataclass(frozen=True)
class PeopleStage(PhotoStage[People]):
    """CPU-стадия, которой нужен результат модели: уходит во вторую волну."""

    implementation: ClassVar[str] = "test.people"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = PEOPLE
    requires: ClassVar[tuple[Role[Any], ...]] = (DETECTIONS,)

    def run(self, ctx: PhotoContext) -> People:
        return People(sum(d.label == "person" for d in ctx.require(DETECTIONS).items))


def make_pipeline(**fake: Any) -> Pipeline:
    detect = FakeDetectionStage(**fake) if fake else FakeDetectionStage()
    return Pipeline((SharpnessMapStage(settings=SharpnessParams(tile=32)), detect, PeopleStage()))


@pytest.fixture
def shoot_env(
    tmp_path: Path, photo_factory: Callable[..., Path]
) -> tuple[Catalog, Shoot, ModelRuntime]:
    names = ["astronaut", "coffee", "chelsea", "rocket", "coffee", "camera", "astronaut"]
    for i, name in enumerate(names):
        photo_factory(
            f"{i}.jpg",
            name,
            taken=datetime(2026, 9, 14, 15, 0, i),
            orientation=6 if i == 4 else None,
        )
    # Кадр 2 «ломает» модель: первый пиксель рабочей копии — маркер ошибки.
    bad = tmp_path / "shoot" / "2.jpg"
    img = np.asarray(Image.open(bad)).copy()
    img[:8, :8] = FAIL
    Image.fromarray(img).save(bad, format="PNG")  # без потерь: маркер сохранится точно
    bad.rename(bad.with_suffix(".png"))
    catalog = Catalog(tmp_path / "lib.db")
    shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
    runtime = ModelRuntime(
        python=Path(sys.executable), models_dir=tmp_path / "models", decode_threads=2
    )
    return catalog, shoot, runtime


def stored(catalog: Catalog, pipeline: Pipeline, shoot: Shoot, role: Role[Any]) -> dict[str, Any]:
    out = {}
    for loc, rec in catalog.shoot_photos(shoot.id):
        a = catalog.artifact(photo_scope(rec.id), role.name, pipeline.fingerprint(role))
        out[loc.rel_path] = (
            None
            if a is None
            else (a.status if a.payload is None else decode(role.output, a.payload))
        )
    return out


def test_waves() -> None:
    p = make_pipeline()
    assert assign_waves([s for s in p.order if isinstance(s, PhotoStage)]) == {
        "sharpness_map": 0,
        "detections": 0,
        "t_people": 1,
    }


@pytest.mark.parametrize("workers", [0, 2])
def test_models_and_cpu_stages_run_together(
    shoot_env: tuple[Catalog, Shoot, ModelRuntime], workers: int
) -> None:
    catalog, shoot, runtime = shoot_env
    pipeline = make_pipeline()
    report = Runner(catalog, pipeline, workers=workers, models=runtime).run(shoot)
    # 7 карт + 6 детекций (одна — ошибка) + 6 подсчётов (один пропущен из-за ошибки)
    assert (report.computed, report.failed, report.skipped) == (19, 1, 1)
    assert report.model_device == "cpu"
    detections = stored(catalog, pipeline, shoot, DETECTIONS)
    assert detections["2.png"] == "error"
    good = [d for f, d in detections.items() if f != "2.png"]
    assert all(isinstance(d, Detections) and d.items[0].label == "person" for d in good)
    people = stored(catalog, pipeline, shoot, PEOPLE)
    assert people["2.png"] is None and all(
        p == People(1) for f, p in people.items() if f != "2.png"
    )
    failures = [f for f in report.failures if f[1] == "detections"]
    assert len(failures) == 1 and "имитация ошибки модели" in failures[0][2]
    # Поддельная модель отвечает центральной четвертью рабочей копии; в каноническом кадре
    # вертикального снимка (coffee 600×400, повёрнут → 400×600) это центральная четверть его же.
    rec = {loc.rel_path: rec for loc, rec in catalog.shoot_photos(shoot.id)}["4.jpg"]
    assert (rec.size.width, rec.size.height) == (400, 600)
    box = detections["4.jpg"].items[0].box
    assert (box.x0, box.y0, box.x1, box.y1) == pytest.approx((100, 150, 300, 450), abs=1.0)
    again = Runner(catalog, pipeline, workers=workers, models=runtime).run(shoot)
    assert (again.computed, again.cached) == (0, 7 + 7 + 6)  # всё из кэша, ошибка не повторяется


def test_oom_halves_the_batch(shoot_env: tuple[Catalog, Shoot, ModelRuntime]) -> None:
    catalog, shoot, runtime = shoot_env
    pipeline = make_pipeline(options=(("oom_above", 1),), batch=4)
    report = Runner(catalog, pipeline, workers=0, models=runtime).run(shoot, [DETECTIONS])
    assert (report.computed, report.failed) == (7, 0)  # пачки делились до одного кадра


def test_worker_restart_after_crash(shoot_env: tuple[Catalog, Shoot, ModelRuntime]) -> None:
    catalog, shoot, runtime = shoot_env
    pipeline = make_pipeline(options=(("die_on_call", 2),), batch=2)
    runner = Runner(catalog, pipeline, workers=0, models=runtime)
    report = runner.run(shoot, [DETECTIONS])
    assert (report.computed, report.failed) == (7, 0)


def test_models_required_but_not_configured(shoot_env: tuple[Catalog, Shoot, ModelRuntime]) -> None:
    catalog, shoot, _ = shoot_env
    pipeline = make_pipeline()
    with pytest.raises(ModelsUnavailableError):
        Runner(catalog, pipeline, workers=0).run(shoot)
    # Без модельных ролей среда моделей не нужна.
    report = Runner(catalog, pipeline, workers=0).run(shoot, ["sharpness_map"])
    assert report.computed == 7


def test_oom_on_one_photo_is_deferred_not_stored(
    shoot_env: tuple[Catalog, Shoot, ModelRuntime], tmp_path: Path
) -> None:
    """Видеопамяти не хватает и одному кадру, освобождение не помогает (её держит чужой
    процесс): роль откладывается — в каталог не пишется, зависящая CPU-стадия ждёт, — а
    следующий анализ, когда память свободна, досчитывает всё. Попыток освободить память —
    не больше MAX_RELIEFS подряд (а не по перезапуску на каждый кадр)."""
    from photoranker.pipeline.models import MAX_RELIEFS

    catalog, shoot, runtime = shoot_env
    flag = tmp_path / "busy-gpu"
    flag.touch()
    pipeline = make_pipeline(options=(("fail_marker", FAIL), ("oom_flag", str(flag))), batch=3)
    asked: list[int] = []

    def relieve() -> bool:
        asked.append(1)
        return False  # чужой процесс памяти не отдаёт

    report = Runner(catalog, pipeline, workers=0, models=runtime, relieve_memory=relieve).run(shoot)
    assert (report.deferred, report.failed) == (7, 0), report
    assert len(asked) == MAX_RELIEFS
    assert set(stored(catalog, pipeline, shoot, DETECTIONS).values()) == {None}  # не «error»
    assert set(stored(catalog, pipeline, shoot, PEOPLE).values()) == {None}  # ждут, не ошибка
    assert len(report.failures) == 7 and "видеопамяти" in report.failures[0][2]

    flag.unlink()  # видеокарта освободилась — «Продолжить анализ»
    again = Runner(catalog, pipeline, workers=0, models=runtime).run(shoot)
    assert (again.computed, again.failed, again.deferred) == (6 + 6, 1, 0), again
    people = stored(catalog, pipeline, shoot, PEOPLE)
    assert people["2.png"] is None and all(
        isinstance(v, People) for k, v in people.items() if k != "2.png"
    )


def test_memory_relief_lets_the_photo_through(
    shoot_env: tuple[Catalog, Shoot, ModelRuntime], tmp_path: Path
) -> None:
    """Другие отпустили видеокарту (на сервере — исправление резкости): процесс моделей
    перезапускается, кадр повторяется и считается — ничего не откладывается."""
    catalog, shoot, runtime = shoot_env
    flag = tmp_path / "busy-gpu"
    flag.touch()
    pipeline = make_pipeline(options=(("fail_marker", FAIL), ("oom_flag", str(flag))), batch=3)
    asked: list[int] = []

    def relieve() -> bool:
        asked.append(1)
        flag.unlink()
        return True

    report = Runner(catalog, pipeline, workers=0, models=runtime, relieve_memory=relieve).run(
        shoot, [DETECTIONS]
    )
    assert (report.computed, report.failed, report.deferred) == (6, 1, 0), report
    assert asked == [1]


def test_analysis_job_reports_deferred_photos(
    shoot_env: tuple[Catalog, Shoot, ModelRuntime], tmp_path: Path
) -> None:
    """Задание анализа сервера: просьба освободить память доходит до исполнителя, отложенное
    — в итоге задания и понятным предупреждением."""
    from photoranker.pipeline.setup import AnalysisSetup
    from photoranker.server import jobs
    from photoranker.server.db import Database
    from photoranker.server.jobs import JobContext, JobKind
    from photoranker.server.tasks import analyze

    _, _, runtime = shoot_env
    flag = tmp_path / "busy-gpu"
    flag.touch()
    pipeline = make_pipeline(options=(("oom_flag", str(flag)),), batch=3)
    db = Database(tmp_path / "server.db").open()
    try:
        shoot, _ = ingest_directory(db.catalog(), tmp_path / "shoot", "s")
        job = jobs.submit(db.catalog(), JobKind.ANALYZE, shoot.id)
        asked: list[int] = []
        handler = analyze(
            lambda: AnalysisSetup(pipeline, runtime, ()),
            0,
            relieve_memory=lambda: bool(asked.append(1)),
        )
        result = handler(JobContext(db, job, lambda _job: None))
    finally:
        db.close()
    assert result["deferred"] == 7 and result["failed"] == 0 and asked, result
    assert any("видеопамяти" in w and "Продолжить анализ" in w for w in result["warnings"])
