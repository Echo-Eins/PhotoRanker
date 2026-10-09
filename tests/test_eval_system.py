"""Оценка системы по разметке (eval.system): перевод выводов в «разметчика», метрики теми же
функциями, что и согласие людей, загрузка из каталога и команда photoranker eval."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from photoranker.cli import main
from photoranker.domain.findings import Finding, FindingCode
from photoranker.eval.system import (
    SystemOutput,
    defect_levels,
    evaluate,
    grade,
    outputs_of,
    system_outputs,
)
from photoranker.ingest import ingest_directory
from photoranker.labels.agreement import format_report
from photoranker.labels.model import Defect, Grade, Level, PhotoLabel, ShootLabels
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.runner import Runner
from photoranker.stages.exposure import ExposureStage
from photoranker.stages.ranking import RankingStage
from photoranker.stages.series import SeriesStage
from photoranker.storage.catalog import Catalog
from tests.conftest import write_jpeg
from tests.test_ranking import GrayFocus
from tests.test_series_stage import ConstEmbedding, SquareFace


def found(code: FindingCode, severity: float) -> Finding:
    return Finding(code, severity, 0.5, None, None, {})


def test_grades_and_levels_of_system() -> None:
    assert grade(SystemOutput(0, 1, False, ())) is Grade.BEST
    assert grade(SystemOutput(0, 2, False, ())) is Grade.SPARE
    assert grade(SystemOutput(0, 3, False, ())) is Grade.WEAK
    assert grade(SystemOutput(0, 1, True, ())) is Grade.REJECT  # брак у всех — не лучший
    levels = defect_levels(
        (found(FindingCode.SOFT_OVERALL, 1.0), found(FindingCode.CAMERA_SHAKE, 0.4))
    )
    assert levels == {Defect.FOCUS_SOFT: Level.VISIBLE, Defect.SHAKE: Level.MINOR}
    # глаза — степень, а не видимость: полузакрыты у главного (тяжесть 0,5) — уровень 1
    half = (found(FindingCode.EYES_HALF_CLOSED, 0.5),)
    assert defect_levels(half) == {Defect.EYES: Level.MINOR}
    both = (*half, found(FindingCode.EYES_CLOSED, 0.7))
    assert defect_levels(both) == {Defect.EYES: Level.VISIBLE}


def test_metrics_against_labels() -> None:
    """Серии a,b,f,g,c | d | e у разметки; у системы a,b,f,g,c | d,e. Мягкий c — найден
    (видим), шевелёнка e — найдена слабой: на уровне 2 её нет, на уровне ≥ 1 — есть.
    Порядок серии система повторяет; лучший кадр серии совпал. f и g у системы — оба «2»
    по оценке, но место у них разное: предпочтение считается по месту."""

    def label(file: str, series: int, g: Grade, **defects: Level) -> PhotoLabel:
        return PhotoLabel(file, series, g, {Defect(k): v for k, v in defects.items()}, "")

    labels = ShootLabels("s", "катя", (
        label("a", 1, Grade.BEST), label("b", 1, Grade.SPARE), label("f", 1, Grade.WEAK),
        label("g", 1, Grade.REJECT), label("c", 1, Grade.REJECT, focus_soft=Level.VISIBLE),
        label("d", 2, Grade.BEST), label("e", 3, Grade.REJECT, shake=Level.VISIBLE),
        label("x", 4, Grade.BEST),
    ))  # fmt: skip
    outputs = {
        "a": SystemOutput(0, 1, False, ()),
        "b": SystemOutput(0, 2, False, ()),
        "f": SystemOutput(0, 3, False, ()),
        "g": SystemOutput(0, 4, False, ()),
        "c": SystemOutput(0, 5, True, (found(FindingCode.SOFT_OVERALL, 1.0),)),
        "d": SystemOutput(1, 1, False, ()),
        "e": SystemOutput(1, 2, False, (found(FindingCode.CAMERA_SHAKE, 0.4),)),
    }  # x не проанализирован системой
    r = evaluate(labels, outputs, "rules-v0")
    assert r.common == 7 and r.only_first == ("x",)
    assert r.series.f1 == pytest.approx(20 / 21)  # пары: эталон 10, система 11, общих 10
    blur, focus, exposure = r.groups
    assert focus.visible.f1 == 1.0 and blur.visible.f1 == 0.0 and blur.any_level.f1 == 1.0
    assert exposure.visible.f1 is None  # положительных нет ни у кого — в Macro-F1 не входит
    assert r.macro_f1_visible == pytest.approx(0.5)
    # 10 пар серии; у разметки равны только g и c (оба брак) — сравнимых 9, все совпали;
    # по грубой оценке f и g у системы были бы равны, и сравнимых осталось бы 8
    assert (r.preferences.comparable, r.preferences.agreed) == (9, 9)
    assert (r.best_series, r.best_agreed) == (1, 1)
    text = format_report(r)
    assert "Pairwise F1 = 0,952" in text and "Macro-F1 = 0,500" in text


def test_outputs_from_catalog_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Выводы берутся из результата RankingStage по отпечатку конвейера; команда без
    анализа не выдумывает чисел."""
    for i, level in enumerate([200, 250, 150]):
        img = np.full((300, 400, 3), level, np.uint8)
        img[100:160, 150:210] = 255
        write_jpeg(tmp_path / "shoot" / f"{i}.jpg", img, taken=datetime(2026, 10, 9, 12, 0, i))
    stages = (ConstEmbedding(), SquareFace(), GrayFocus(), ExposureStage(), SeriesStage())
    pipeline = Pipeline((*stages, RankingStage()))
    library = tmp_path / "lib.db"
    with Catalog(library) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        assert system_outputs(catalog, shoot.id, pipeline) is None  # анализа ещё не было
        assert Runner(catalog, pipeline, workers=0).run(shoot).failed == 0
        got = system_outputs(catalog, shoot.id, pipeline)
    assert got is not None
    model, outputs = got
    assert model == "rules-v0" and sorted(outputs) == ["0.jpg", "1.jpg", "2.jpg"]
    assert sorted(o.rank for o in outputs.values()) == [1, 2, 3]
    assert outputs["1.jpg"].rank == 1  # самый светлый — самый резкий по подделке
    csv = tmp_path / "final.csv"
    csv.write_text(
        "file,series,grade,focus_missed,focus_soft,shake,motion,under,over,eyes,cut,comment\n"
        "0.jpg,1,3,,,,,,,,,\n1.jpg,1,4,,,,,,,,,\n2.jpg,1,2,,,,,,,,,\n",
        encoding="utf-8",
    )
    # конвейер по умолчанию с настоящими моделями этот каталог не считал — оценок «нет»
    assert main(["--library", str(library), "eval", "s", str(csv)]) == 1
    assert "сначала photoranker analyze s" in capsys.readouterr().err
    assert main(["--library", str(library), "eval", "нет-такой", str(csv)]) == 1


def test_outputs_skip_unanalyzed_and_removed() -> None:
    from photoranker.domain.photo import PhotoId
    from photoranker.domain.ranking import PhotoVerdict, SeriesRanking, ShootRanking

    def verdict(pid: str, rank: int, *, analyzed: bool = True) -> PhotoVerdict:
        return PhotoVerdict(PhotoId(pid), rank, 0.0, False, (), (), None, None, analyzed)

    verdicts = (verdict("a", 1), verdict("b", 2, analyzed=False), verdict("c", 3))
    ranking = ShootRanking("rules-v0", (SeriesRanking(4, verdicts, False),))
    files = {PhotoId("a"): "a.jpg", PhotoId("b"): "b.jpg"}  # c из съёмки убрали
    assert outputs_of(ranking, files) == {"a.jpg": SystemOutput(4, 1, False, ())}
