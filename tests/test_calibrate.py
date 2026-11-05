"""Калибровка (eval.calibrate): прогон стадий в памяти совпадает с конвейером, подбор
находит заведомо верные параметры, перенос решает, что принять, веса Брэдли — Терри."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from photoranker.analysis.ranking import RankingParams
from photoranker.analysis.series import SeriesParams
from photoranker.domain.ranking import ShootRanking
from photoranker.domain.series import Embedding
from photoranker.eval.calibrate import (
    Bench,
    CalibrationError,
    Profile,
    calibrate,
    fit_bradley_terry,
    format_calibration,
    load_shoot,
    preference_pairs,
    series_f1,
)
from photoranker.eval.system import outputs_of
from photoranker.ingest import ingest_directory
from photoranker.labels.csvio import read_labels
from photoranker.labels.model import Defect
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import EMBEDDING, RANKING, Role
from photoranker.pipeline.runner import Runner
from photoranker.pipeline.stage import PhotoContext, PhotoStage
from photoranker.stages.exposure import ExposureStage
from photoranker.stages.ranking import RankingStage
from photoranker.stages.series import SeriesStage
from photoranker.storage.catalog import Catalog, shoot_scope
from photoranker.storage.codec import decode
from tests.conftest import write_jpeg
from tests.test_ranking import GrayFocus
from tests.test_series_stage import SquareFace


@dataclass(frozen=True)
class AngleEmbedding(PhotoStage[Embedding]):
    """Вектор на окружности: угол — яркость левого верхнего угла кадра (0…255 → 0…90°).
    Сходство кадров — косинус разности углов: им задаётся, где серии склеятся."""

    implementation: ClassVar[str] = "embed.angle"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = EMBEDDING

    def run(self, ctx: PhotoContext) -> Embedding:
        theta = float(ctx.rgb()[:40, :40].mean()) / 255.0 * np.pi / 2
        return Embedding("angle", np.array([np.cos(theta), np.sin(theta)], np.float32))


PIPELINE = Pipeline(
    (AngleEmbedding(), SquareFace(), GrayFocus(), ExposureStage(), SeriesStage(), RankingStage())
)
# Сцены: угол угла кадра (яркость) и яркость кадра (резкость по GrayFocus) каждого кадра.
# A и B похожи на 0,80 — порог 0,75 их склеивает, а по разметке это разные серии; C далеко.
# Не светлее 240: от 245 кадр выбит (exposure.CLIP), и самый светлый — уже не лучший.
SCENES = ((20, (200, 240, 170)), (125, (230, 180, 210)), (250, (190, 240)))


def make_shoot(root: Path, name: str) -> Path:
    """Кадры по сценам; разметка: серия — сцена, лучший — самый светлый (самый резкий)."""
    folder = root / name
    rows = ["file,series,grade,focus_missed,focus_soft,shake,motion,under,over,eyes,cut,comment"]
    t = datetime(2026, 10, 24, 12, 0, 0)
    for series, (corner, levels) in enumerate(SCENES, start=1):
        order = sorted(levels, reverse=True)
        for level in levels:
            img = np.full((300, 400, 3), level, np.uint8)
            img[:40, :40] = corner
            file = f"{len(rows):02d}.jpg"
            write_jpeg(folder / file, img, taken=t)
            t += timedelta(seconds=2)
            grade = {0: 4, 1: 3}.get(order.index(level), 2)
            rows.append(f"{file},{series},{grade},,,,,,,,,")
    labels = root / f"{name}.csv"
    labels.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return labels


@pytest.fixture
def bench(tmp_path: Path) -> Bench:
    library = tmp_path / "lib.db"
    shoots = []
    with Catalog(library) as catalog:
        for name in ("s1", "s2"):
            labels_path = make_shoot(tmp_path, name)
            shoot, _ = ingest_directory(catalog, tmp_path / name, name)
            assert Runner(catalog, PIPELINE, workers=0).run(shoot).failed == 0
            labels, issues = read_labels(labels_path, name)
            assert labels is not None and not [i for i in issues if i.severity == "error"]
            shoots.append(load_shoot(catalog, PIPELINE, labels))
    return Bench(shoots, PIPELINE)


def test_in_memory_stages_match_the_pipeline(tmp_path: Path, bench: Bench) -> None:
    """Параметры кода — ровно то, что посчитал и сохранил конвейер."""
    with Catalog(tmp_path / "lib.db", readonly=True) as catalog:
        for shoot in bench.shoots:
            a = catalog.artifact(
                shoot_scope(shoot.shoot.id), "ranking", PIPELINE.fingerprint(RANKING)
            )
            assert a is not None and a.payload is not None
            stored = outputs_of(decode(ShootRanking, a.payload), shoot.files)
            assert bench.outputs(shoot, Profile()) == stored


def test_series_threshold_is_found_and_transfer_accepts_it(bench: Bench) -> None:
    """Порог 0,75 склеивает A и B (сходство 0,80); подбор поднимает его, и на каждой
    отложенной съёмке подбор без неё даёт верные серии — шаг принят. Веса по разметке
    (лучший — самый резкий) сохраняют знак резкости, предпочтения совпадают все."""
    shoot = bench.shoots[0]
    assert series_f1(bench, shoot, SeriesParams()) < 1.0
    c = calibrate(bench)
    assert c.profile.series.similarity >= 0.8  # A и B — 0,798 после JPEG
    assert c.fitted.series_f1 == 1.0 and c.default.series_f1 < 1.0
    assert c.transfer_default is not None and c.transfer_fitted is not None
    assert c.transfer_fitted.series_f1 == 1.0 > c.transfer_default.series_f1
    steps = {r.step: r for r in c.steps}
    assert steps["series"].accepted and "перенос" in steps["series"].reason
    assert not steps["reject"].accepted  # брака в разметке нет — нечем проверить
    weights = dict(c.profile.ranking.weights)
    if steps["weights"].accepted:  # мягче лучшего — хуже
        assert min(weights.get("focus.visible", 0.0), weights.get("focus.fine", 0.0)) < 0
    assert c.fitted.preference == 1.0
    text = format_calibration(c, bench.shoots)
    assert "серии" in text and "similarity" in text and "принят" in text


def test_one_shoot_accepts_nothing(bench: Bench) -> None:
    """С одной съёмкой перенос не проверить: подобранное показывается, но не принимается."""
    one = Bench(bench.shoots[:1], PIPELINE)
    c = calibrate(one, ("series",))
    assert c.profile == Profile() and c.tuned.series.similarity >= 0.8
    assert c.steps[0].accepted is False and "две съёмки" in c.steps[0].reason
    assert "не принято" in format_calibration(c, one.shoots)


def test_profile_json_roundtrip() -> None:
    p = Profile(
        replace(SeriesParams(), similarity=0.8, transient=1),
        replace(
            RankingParams(),
            weights=(("focus.visible", -1.2), ("face.smile", 0.3)),
            tie_break=(("face.facing", 1.0),),
            reject_severity=0.8,
            findings=replace(RankingParams().findings, soft_ratio=1.5),
        ),
        {**Profile().visible, Defect.SHAKE: 0.6},
    )
    data = p.to_json()
    assert data["series"] == {"similarity": 0.8, "transient": 1}
    assert data["ranking"]["findings"] == {"soft_ratio": 1.5}
    assert data["ranking"]["tie_break"] == [["face.facing", 1.0]]
    assert data["visible"] == {"shake": 0.6}
    assert Profile.from_json(data) == p
    assert Profile().to_json() == {}
    with pytest.raises(CalibrationError, match="неизвестный параметр"):
        Profile.from_json({"series": {"nope": 1}})


def test_bradley_terry_recovers_weights_and_signs() -> None:
    """Кадры с известными весами признаков, предпочтения по баллу с шумом: модель находит
    направление весов; признак, вес которого вышел не того знака, выводится из модели."""
    rng = np.random.default_rng(1)
    true = np.array([1.5, -1.0, 0.0])
    x = rng.normal(size=(400, 3))
    score = x @ true + rng.logistic(scale=0.3, size=400)
    pairs = [
        (i, j) if score[i] > score[j] else (j, i)
        for i, j in rng.integers(0, 400, (2000, 2))
        if i != j
    ]
    diffs = np.array([x[a] - x[b] for a, b in pairs])
    w = fit_bradley_terry(diffs, 1.0)
    cos = float(w @ true / (np.linalg.norm(w) * np.linalg.norm(true)))
    assert cos > 0.98
    # второй признак обязан быть ≥ 0 — не того знака: вес 0, остальные пересчитаны
    constrained = fit_bradley_terry(diffs, 1.0, [1, 1, 0])
    assert constrained[1] == 0.0 and constrained[0] > 0
    assert not fit_bradley_terry(np.zeros((0, 3)), 1.0).any()


def test_preference_pairs_come_from_label_series(bench: Bench) -> None:
    """Пары — внутри серий разметки, победитель — кадр с лучшей оценкой; лучший кадр резче:
    разность мягкости при 100 % (focus.fine) у победителя не больше нуля."""
    pairs = preference_pairs(bench, bench.shoots, RankingParams())
    # сцены по 3, 3 и 2 кадра: 3 + 3 + 1 пар с разными оценками на съёмку
    assert len(pairs) == 14
    k = pairs.names.index("focus.fine")
    assert (pairs.diffs[:, k] <= 0).all() and (pairs.diffs[:, k] < 0).any()


def test_unanalyzed_shoot_is_refused(tmp_path: Path) -> None:
    labels_path = make_shoot(tmp_path, "s")
    with Catalog(tmp_path / "lib.db") as catalog:
        ingest_directory(catalog, tmp_path / "s", "s")
        labels, _ = read_labels(labels_path, "s")
        assert labels is not None
        with pytest.raises(CalibrationError, match="не проанализирована"):
            load_shoot(catalog, PIPELINE, labels)
        with pytest.raises(CalibrationError, match="нет серий и ранжирования"):
            load_shoot(catalog, Pipeline((AngleEmbedding(),)), labels)


# ---- командная строка, жребий, интервалы, решения фотографа ------------------------------


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Path]]:
    """Каталог с двумя проанализированными съёмками; команда видит поддельный конвейер."""
    import photoranker.cli as cli

    monkeypatch.setattr(cli, "default_pipeline", lambda: PIPELINE)
    lib = tmp_path / "lib.db"
    paths = {}
    with Catalog(lib) as catalog:
        for name in ("s1", "s2"):
            paths[name] = make_shoot(tmp_path, name)
            shoot, _ = ingest_directory(catalog, tmp_path / name, name)
            assert Runner(catalog, PIPELINE, workers=0).run(shoot).failed == 0
    return lib, paths


def _seed_for(shoots: list[str], test: str) -> int:
    from photoranker.labels.split import draw

    return next(s for s in range(1000) if draw(shoots, 1, s).test == (test,))


def test_cli_split_calibrate_and_eval(
    tmp_path: Path, library: tuple[Path, dict[str, Path]], capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from photoranker.cli import main

    lib, paths = library
    split = tmp_path / "split.json"
    seed = _seed_for(["s1", "s2", "s9"], "s9")
    base = ["--library", str(lib)]
    assert main([*base, "labels", "split", "s1", "s2", "s9", "--test", "1", "--seed", str(seed),
                 "-o", str(split)]) == 0  # fmt: skip
    assert "тест:       s9" in capsys.readouterr().out
    # жребий не перебрасывают
    assert main([*base, "labels", "split", "s1", "s2", "s9", "--test", "1", "-o", str(split)]) == 2

    items = [f"{n}={p}" for n, p in paths.items()]
    out = tmp_path / "calibration.json"
    assert main([*base, "calibrate", *items, "--split", str(split), "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Шаги:" in text and "similarity" in text
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["profile"]["series"]["similarity"] >= 0.8
    assert set(report["labels"]) == {"s1", "s2"} and report["metrics"]["transfer_fitted"]
    # тестовая съёмка — не для настройки, а оценка на ней — только финальная
    s9 = f"s9={paths['s1']}"
    assert main([*base, "calibrate", *items, s9, "--split", str(split), "-o", str(out)]) == 2
    assert main([*base, "eval", s9, "--split", str(split)]) == 2
    assert "--final" in capsys.readouterr().err

    rc = main([*base, "eval", *items, "--profile", str(out), "--ci", "--rounds", "40",
               "--split", str(split)])  # fmt: skip
    text = capsys.readouterr().out
    assert rc == 0 and "Всего съёмок 2" in text and "95 % интервалы" in text
    assert "Спорные серии (у лучшего есть равноценные): 0 из 6" in text  # профиль: A и B порознь
    assert "+ профиль calibration.json" in text
    # прежний вид — съёмка и файл разметки отдельно
    assert main([*base, "eval", "s1", str(paths["s1"]), "--split", str(split)]) == 0
    assert "Pairwise F1" in capsys.readouterr().out


def test_cli_eval_from_decisions(
    library: tuple[Path, dict[str, Path]], capsys: pytest.CaptureFixture[str]
) -> None:
    """Решения фотографа — против сохранённого ранжирования (с его правками серий)."""
    from photoranker.cli import main
    from photoranker.domain.decisions import Choice, Decision

    lib, _ = library
    with Catalog(lib) as catalog:
        shoot = catalog.shoot_by_name("s1")
        assert shoot is not None
        files = {loc.rel_path: rec.id for loc, rec in catalog.shoot_photos(shoot.id)}
        # сцена A — кадры 01–03 (яркость 200, 240, 170): система ставит 02 первым
        catalog.set_decisions(
            shoot.id,
            [
                (files["02.jpg"], Decision(Choice.BEST)),
                (files["01.jpg"], Decision(Choice.KEEP)),
                (files["03.jpg"], Decision(Choice.REJECT)),
            ],
        )
    assert main(["--library", str(lib), "eval", "s1", "--from-decisions"]) == 0
    text = capsys.readouterr().out
    assert "кадров с решением 3" in text and "совпало 3 (100 %)" in text
    assert "1 из 1" in text and "согласие завышено" in text
    assert "решения записаны разом" in text  # одним пакетом — время одно


def test_bootstrap_intervals() -> None:
    """Без ошибок интервал вырождается в точку; со склейкой двух серий — шире и включает
    точечное значение. Копия серии — новая серия у обоих: совпадение не растёт само."""
    from photoranker.eval.bootstrap import bootstrap
    from photoranker.eval.system import SystemOutput
    from photoranker.labels.model import Grade, PhotoLabel, ShootLabels

    photos = []
    outputs = {}
    for s in range(12):
        for k in range(3):
            f = f"{s}-{k}.jpg"
            photos.append(PhotoLabel(f, s + 1, (Grade.BEST, Grade.SPARE, Grade.WEAK)[k], {}, ""))
            outputs[f] = SystemOutput(s, k + 1, False, ())
    labels = ShootLabels("s", "катя", tuple(photos))
    perfect = bootstrap([(labels, outputs)], rounds=60)
    assert (
        perfect["series_f1"].value == perfect["series_f1"].low == perfect["series_f1"].high == 1.0
    )
    assert perfect["preference"].low == 1.0
    merged = {f: replace(o, series=0) if o.series in (0, 1) else o for f, o in outputs.items()}
    r = bootstrap([(labels, merged)], rounds=200, seed=3)["series_f1"]
    assert r.value is not None and r.low is not None and r.high is not None
    assert r.low < r.value < 1.0 and r.high <= 1.0


def test_decision_report_rules() -> None:
    from photoranker.domain.decisions import Choice, Decision
    from photoranker.eval.decisions import decision_report, user_score
    from photoranker.eval.system import SystemOutput

    assert user_score(None) is None and user_score(Decision()) is None
    assert user_score(Decision(None, 3)) == pytest.approx(1.3)  # только звёзды
    assert user_score(Decision(Choice.BEST)) > user_score(Decision(Choice.KEEP, 5))  # type: ignore[operator]
    outputs = {
        "a": SystemOutput(0, 1, False, ()),
        "b": SystemOutput(0, 2, False, ()),
        "c": SystemOutput(0, 3, True, ()),
        "d": SystemOutput(1, 1, False, ()),  # одиночка: выбирать не из чего
    }
    decisions = {
        "a": Decision(Choice.KEEP),
        "b": Decision(Choice.BEST),  # фотограф переиграл систему
        "c": Decision(Choice.REJECT),
        "d": Decision(Choice.KEEP),
    }
    r = decision_report("s", outputs, decisions, series_edits=2)
    assert r.decided == 4 and r.series == 1 and r.series_edits == 2
    assert (r.preferences.comparable, r.preferences.agreed) == (3, 2)  # a≻b не совпало
    assert (r.best_series, r.best_agreed) == (1, 0)
    assert (r.rejects.positives_reference, r.rejects.true_positives) == (1, 1)


def test_split_draw_is_reproducible(tmp_path: Path) -> None:
    from photoranker.labels.split import SplitError, draw, read_split, write_split

    a = draw([f"s{i:02d}" for i in range(10)], 4, seed=7)
    b = draw([f"s{i:02d}" for i in range(10)], 4, seed=7)
    assert a.test == b.test and len(a.test) == 4 and len(a.dev) == 6
    assert not set(a.dev) & set(a.test)
    with pytest.raises(SplitError, match="от 1 до"):
        draw(["s1", "s2"], 2)
    with pytest.raises(SplitError, match="повторяются"):
        draw(["s1", "s1", "s2"], 1)
    path = tmp_path / "split.json"
    assert read_split(path) is None
    write_split(path, a)
    got = read_split(path)
    assert got is not None and got.test == a.test and got.seed == 7
    path.write_text("{", encoding="utf-8")
    with pytest.raises(SplitError, match="повреждён"):
        read_split(path)


def test_active_culling_time() -> None:
    """Активное время — промежутки между решениями, кроме пауз длиннее 5 минут."""
    from photoranker.eval.decisions import active_time

    t0 = datetime(2026, 10, 24, 12, 0, 0)
    at = [t0 + timedelta(seconds=s) for s in (0, 20, 50, 50 + 3600, 50 + 3630)]
    assert active_time(at) == pytest.approx(20 + 30 + 30)  # час обеда не в счёт
    assert active_time(reversed(at)) == pytest.approx(80)  # порядок не важен
    assert active_time(at[:1]) is None


def test_disputed_series_measure(bench: Bench) -> None:
    """Основание решать о VLM: серии системы, где разметка выбрала лучший, — спорные и
    остальные, и как часто лучший кадр системы — лучший и по разметке. Здесь резкость кадров
    разная (спорных нет), а лучший системы — самый резкий, как и у разметки."""
    from photoranker.eval.calibrate import Disputed, disputed_of

    # яркость здесь подделывает резкость (GrayFocus): самый резкий — и дальше всех от
    # экспозиции серии, — поэтому вес ev_off убран, иначе он съедает разницу двух лучших
    weights = tuple((k, w) for k, w in RankingParams().weights if k != "exposure.ev_off")
    profile = Profile(ranking=replace(RankingParams(), weights=weights))
    d = sum((disputed_of(bench, s, profile) for s in bench.shoots), Disputed(0, 0, 0, 0))
    assert (d.series, d.disputed) == (4, 0)  # на съёмку: A+B (склеены) и C
    assert d.share == 0 and d.rate(True) is None and d.rate(False) == 1.0
    assert Disputed(4, 2, 1, 2).rate(True) == 0.5 and Disputed(4, 2, 1, 2).share == 0.5


def test_cli_calibrate_from_decisions(
    tmp_path: Path, library: tuple[Path, dict[str, Path]], capsys: pytest.CaptureFixture[str]
) -> None:
    """Обычный отбор как разметка: решения и несогласия двух съёмок → веса порядка (только
    этот шаг: «отклонить» — не «брак»), брак системы, который фотограф оставил, — по кодам."""
    import json

    from photoranker.cli import main
    from photoranker.domain.decisions import Choice, Decision, Disagreement

    lib, _ = library
    with Catalog(lib) as catalog:
        for name in ("s1", "s2"):
            shoot = catalog.shoot_by_name(name)
            assert shoot is not None
            files = {loc.rel_path: rec.id for loc, rec in catalog.shoot_photos(shoot.id)}
            # сцена A — кадры 01–03 (яркость 200, 240, 170): лучший — 02, как у системы
            catalog.set_decisions(
                shoot.id,
                [
                    (files["02.jpg"], Decision(Choice.BEST)),
                    (files["01.jpg"], Decision(Choice.KEEP, 3)),
                    (files["03.jpg"], Decision(Choice.KEEP, 1)),
                ],
            )
            catalog.add_feedback(
                shoot.id, Disagreement.PREFER, files["01.jpg"], files["02.jpg"], "rules-v1"
            )
    out = tmp_path / "decisions.json"
    rc = main(["--library", str(lib), "calibrate", "s1", "s2", "--from-decisions", "-o", str(out)])
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "s1: решений 3, несогласий 1, пар сверх выбора 2" in text
    assert "брака системы, который вы оставили, нет" in text
    assert "веса ранжирования" in text and "подсказки системы" in text
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["source"] == "decisions" and [s["step"] for s in report["steps"]] == ["weights"]
    # без решений калибровать нечего
    assert main(["--library", str(lib), "calibrate", "нет", "--from-decisions"]) == 1


def test_extra_pairs_join_label_pairs(bench: Bench) -> None:
    shoot = bench.shoots[0]
    base = len(preference_pairs(bench, [shoot], RankingParams()))
    files = sorted(shoot.files.values())
    shoot.extra_pairs = ((files[0], files[1]), ("нет.jpg", files[0]))  # чужой файл — мимо
    assert len(preference_pairs(bench, [shoot], RankingParams())) == base + 1
