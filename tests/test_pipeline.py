import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pytest

from photoranker.analysis.sharpness import SharpnessParams, compute_sharpness_map
from photoranker.domain.photo import Shoot
from photoranker.domain.sharpness import SharpnessMap
from photoranker.imaging.decode import load_rgb, luminance
from photoranker.ingest import ingest_directory
from photoranker.pipeline.pipeline import Pipeline, PipelineError
from photoranker.pipeline.roles import SHARPNESS_MAP, Role, Scope
from photoranker.pipeline.runner import RunCancelled, Runner
from photoranker.pipeline.stage import PhotoContext, PhotoStage, ShootContext, ShootStage
from photoranker.stages.sharpness import SharpnessMapStage
from photoranker.storage.catalog import Catalog, photo_scope, shoot_scope
from photoranker.storage.codec import decode


@dataclass(frozen=True)
class Mean:
    value: float


@dataclass(frozen=True)
class Mean2:
    value: float
    extra: int


@dataclass(frozen=True)
class Total:
    value: float
    photos: int


MEAN = Role("t_mean", Scope.PHOTO, Mean)
SCALED = Role("t_scaled", Scope.PHOTO, Mean)
TOTAL = Role("t_total", Scope.SHOOT, Total)

CALLS: list[str] = []


@dataclass(frozen=True)
class MeanStage(PhotoStage[Mean]):
    implementation: ClassVar[str] = "test.mean"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = MEAN
    offset: float = 0.0
    fail_on_width: int | None = None

    def run(self, ctx: PhotoContext) -> Mean:
        CALLS.append(f"mean:{ctx.record.id[:6]}")
        if ctx.record.size.width == self.fail_on_width:
            raise ValueError("сбой на этом кадре")
        return Mean(float(ctx.luminance().mean()) + self.offset)


@dataclass(frozen=True)
class ScaledStage(PhotoStage[Mean]):
    implementation: ClassVar[str] = "test.scaled"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = SCALED
    requires: ClassVar[tuple[Role[Any], ...]] = (MEAN,)
    factor: float = 2.0

    def run(self, ctx: PhotoContext) -> Mean:
        CALLS.append(f"scaled:{ctx.record.id[:6]}")
        return Mean(ctx.require(MEAN).value * self.factor)


@dataclass(frozen=True)
class TotalStage(ShootStage[Total]):
    implementation: ClassVar[str] = "test.total"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = TOTAL
    requires: ClassVar[tuple[Role[Any], ...]] = (SCALED,)

    def run(self, ctx: ShootContext) -> Total:
        values = [ctx.photo_artifact(SCALED, p.id) for p in ctx.photos]
        ok = [v.value for v in values if v is not None]
        return Total(sum(ok), len(ok))


@pytest.fixture
def shoot_env(tmp_path: Path, photo_factory: Callable[..., Path]) -> tuple[Catalog, Shoot]:
    for i, name in enumerate(("astronaut", "coffee", "chelsea")):
        photo_factory(f"{i}.jpg", name)
    catalog = Catalog(tmp_path / "library.db")
    shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
    CALLS.clear()
    return catalog, shoot


def test_validation_errors() -> None:
    with pytest.raises(PipelineError, match="никто не производит"):
        Pipeline((ScaledStage(),))
    with pytest.raises(PipelineError, match="две стадии"):
        Pipeline((MeanStage(), MeanStage(offset=1)))

    @dataclass
    class Mutable(PhotoStage[Mean]):
        implementation: ClassVar[str] = "test.mutable"
        version: ClassVar[int] = 1
        provides: ClassVar[Role[Any]] = MEAN

        def run(self, ctx: PhotoContext) -> Mean:
            raise NotImplementedError

    with pytest.raises(PipelineError, match="неизменяемым"):
        Pipeline((Mutable(),))

    @dataclass(frozen=True)
    class WrongOutput(PhotoStage[Mean2]):
        implementation: ClassVar[str] = "test.wrong"
        version: ClassVar[int] = 1
        provides: ClassVar[Role[Any]] = MEAN

        def run(self, ctx: PhotoContext) -> Mean2:
            raise NotImplementedError

    with pytest.raises(PipelineError, match="объявляет результат"):
        Pipeline((WrongOutput(),))


def test_fingerprints_follow_dependencies() -> None:
    base = Pipeline((MeanStage(), ScaledStage(), TotalStage()))
    upstream_changed = Pipeline((MeanStage(offset=1.0), ScaledStage(), TotalStage()))
    downstream_changed = Pipeline((MeanStage(), ScaledStage(factor=3.0), TotalStage()))
    assert base.fingerprint(MEAN) != upstream_changed.fingerprint(MEAN)
    assert base.fingerprint(SCALED) != upstream_changed.fingerprint(SCALED)  # зависимость
    assert base.fingerprint(TOTAL) != upstream_changed.fingerprint(TOTAL)
    assert base.fingerprint(MEAN) == downstream_changed.fingerprint(MEAN)  # не задета
    assert base.fingerprint(SCALED) != downstream_changed.fingerprint(SCALED)
    assert [s.provides for s in base.order] == [MEAN, SCALED, TOTAL]
    assert [s.provides for s in base.closure([SCALED])] == [MEAN, SCALED]


def test_fingerprint_includes_output_structure() -> None:
    @dataclass(frozen=True)
    class Other(PhotoStage[Mean2]):
        implementation: ClassVar[str] = "test.mean"
        version: ClassVar[int] = 1
        provides: ClassVar[Role[Any]] = Role("t_mean", Scope.PHOTO, Mean2)
        offset: float = 0.0
        fail_on_width: int | None = None

        def run(self, ctx: PhotoContext) -> Mean2:
            raise NotImplementedError

    assert Pipeline((MeanStage(),)).fingerprint("t_mean") != Pipeline((Other(),)).fingerprint(
        "t_mean"
    )


def test_runner_caches_isolates_errors_and_runs_shoot_stage(
    shoot_env: tuple[Catalog, Shoot],
) -> None:
    catalog, shoot = shoot_env
    widths = {rec.size.width for _, rec in catalog.shoot_photos(shoot.id)}
    assert 451 in widths  # chelsea
    pipeline = Pipeline((MeanStage(fail_on_width=451), ScaledStage(), TotalStage()))
    runner = Runner(catalog, pipeline, workers=0)

    first = runner.run(shoot)
    # 3 кадра × mean (1 ошибка) + 2 scaled (1 пропуск) + total
    assert (first.computed, first.failed, first.skipped, first.cached) == (5, 1, 1, 0)
    assert "сбой на этом кадре" in first.failures[0][2]
    total = catalog.artifact(shoot_scope(shoot.id), "t_total", pipeline.fingerprint(TOTAL))
    assert total is not None and total.payload is not None
    assert decode(Total, total.payload).photos == 2

    CALLS.clear()
    second = runner.run(shoot)
    assert (second.computed, second.cached, second.failed) == (0, 6, 0)  # ошибка не повторяется
    assert second.skipped == 1
    assert CALLS == []

    fixed = Pipeline((MeanStage(), ScaledStage(), TotalStage()))
    third = Runner(catalog, fixed, workers=0).run(shoot)
    assert third.failed == 0 and third.computed == 3 + 3 + 1  # новый отпечаток — пересчёт


def test_retry_failed_and_force(shoot_env: tuple[Catalog, Shoot]) -> None:
    catalog, shoot = shoot_env
    pipeline = Pipeline((MeanStage(fail_on_width=451),))
    runner = Runner(catalog, pipeline, workers=0)
    runner.run(shoot)
    CALLS.clear()
    report = runner.run(shoot, retry_failed=True)
    assert report.failed == 1 and len(CALLS) == 1
    CALLS.clear()
    report = runner.run(shoot, force=True)
    assert len(CALLS) == 3


def test_process_pool_matches_direct_computation(shoot_env: tuple[Catalog, Shoot]) -> None:
    catalog, shoot = shoot_env
    params = SharpnessParams(tile=32)
    pipeline = Pipeline((SharpnessMapStage(settings=params),))
    report = Runner(catalog, pipeline, workers=2).run(shoot, [SHARPNESS_MAP])
    assert (report.computed, report.failed) == (3, 0)
    fp = pipeline.fingerprint(SHARPNESS_MAP)
    for loc, rec in catalog.shoot_photos(shoot.id):
        stored = catalog.artifact(photo_scope(rec.id), "sharpness_map", fp)
        assert stored is not None and stored.payload is not None
        from_pool = decode(SharpnessMap, stored.payload)
        direct = compute_sharpness_map(
            luminance(load_rgb(shoot.root / loc.rel_path, rec.orientation)), params
        )
        assert from_pool == direct  # детерминизм: процесс и потоки OpenCV не влияют на результат


def test_changed_file_is_reported_not_silently_used(
    shoot_env: tuple[Catalog, Shoot], photo_factory: Callable[..., Path]
) -> None:
    catalog, shoot = shoot_env
    loc, _ = catalog.shoot_photos(shoot.id)[0]
    photo_factory(loc.rel_path, "rocket")  # подменили файл после импорта, не переимпортировав
    report = Runner(catalog, Pipeline((MeanStage(),)), workers=0).run(shoot)
    assert report.failed == 1
    assert "повторите импорт" in report.failures[0][2]


@pytest.mark.parametrize("workers", [0, 2])
def test_cancel_keeps_finished_and_resumes(shoot_env: tuple[Catalog, Shoot], workers: int) -> None:
    """Остановка после первого кадра: посчитанное сохранено, запуск в каталоге —
    прерванный, повторный запуск берёт готовое из кэша и досчитывает остальное."""
    catalog, shoot = shoot_env
    pipeline = Pipeline((MeanStage(),))
    cancel = threading.Event()

    def progress(done: int, total: int) -> None:
        cancel.set()

    with pytest.raises(RunCancelled):
        Runner(catalog, pipeline, workers=workers).run(shoot, progress=progress, cancel=cancel)
    fp = pipeline.fingerprint(MEAN)
    stored = sum(
        catalog.artifact(photo_scope(rec.id), "t_mean", fp) is not None
        for _, rec in catalog.shoot_photos(shoot.id)
    )
    assert stored >= 1
    if workers == 0:
        assert stored == 1  # в главном процессе — ровно один кадр
    status = catalog._conn.execute("SELECT status FROM runs ORDER BY id DESC LIMIT 1").fetchone()[0]
    assert status == "interrupted"
    seen: list[tuple[int, int]] = []
    again = Runner(catalog, pipeline, workers=workers).run(
        shoot, progress=lambda d, t: seen.append((d, t))
    )
    assert (again.cached, again.computed, again.failed) == (stored, 3 - stored, 0)
    # ход — по всей съёмке: посчитанное до остановки уже сделано, полоса не падает в ноль
    if stored < 3:  # пулом могло успеться всё до остановки — тогда считать нечего
        assert seen[0] == (stored + 1, 3) and seen[-1] == (3, 3)
    # уже поднятое событие останавливает до первой волны
    with pytest.raises(RunCancelled):
        Runner(catalog, pipeline, workers=0).run(shoot, force=True, cancel=cancel)


def test_shoot_result_follows_the_shoot_contents(
    shoot_env: tuple[Catalog, Shoot], photo_factory: Callable[..., Path], tmp_path: Path
) -> None:
    """Отпечаток конвейера о составе съёмки не знает: после импорта нового файла результат
    уровня съёмки должен пересчитаться, а без изменений — браться из кэша."""
    catalog, shoot = shoot_env
    pipeline = Pipeline((MeanStage(), ScaledStage(), TotalStage()))
    runner = Runner(catalog, pipeline, workers=0)
    runner.run(shoot)
    again = runner.run(shoot)
    assert again.computed == 0
    photo_factory("3.jpg", "camera")
    ingest_directory(catalog, tmp_path / "shoot", "s")
    third = runner.run(shoot)
    assert third.computed == 1 + 1 + 1  # mean и scaled нового кадра + итог съёмки
    total = catalog.artifact(shoot_scope(shoot.id), "t_total", pipeline.fingerprint(TOTAL))
    assert total is not None and total.payload is not None
    assert decode(Total, total.payload).photos == 4


def test_shoot_stages_fingerprint_follows_rules_source(tmp_path: Path) -> None:
    """Стадии съёмки кладут в параметры хэш исходников правил: правка правил меняет их
    отпечаток без ручной версии. Хэш — от содержимого файлов модулей."""
    import importlib.util

    from photoranker.analysis import clock, findings, people, series
    from photoranker.analysis import ranking as rules
    from photoranker.pipeline.stage import source_digest
    from photoranker.stages.ranking import RankingStage
    from photoranker.stages.series import SeriesStage

    assert RankingStage().params()["rules"] == source_digest(findings, people, rules)
    assert SeriesStage().params()["rules"] == source_digest(series, people, clock)

    def module(name: str, text: str):  # type: ignore[no-untyped-def]
        path = tmp_path / f"{name}.py"
        path.write_text(text)
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    a, b = module("rules_a", "LIMIT = 0.5\n"), module("rules_b", "LIMIT = 0.6\n")
    assert source_digest(a) != source_digest(b)
    assert len(source_digest(a)) == 16
