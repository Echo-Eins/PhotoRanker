"""Калибровка по разметке съёмок разработки (docs/CALIBRATION.md): пороги серий и находок,
уровни видимости дефектов, брак и веса ранжирования.

Дорогое — покадровые результаты (эмбеддинги, объекты кадра, резкость, экспозиция) — берётся
из каталога один раз. Дешёвое — стадии уровня съёмки — исполняется в памяти теми же
SeriesStage и RankingStage, что и в приложении, с другими параметрами: вариант стоит доли
секунды на съёмку, а не повторного анализа. Правки серий пользователем в калибровку не
входят: оценивается алгоритм.

Шаги — по порядку, каждый на результате предыдущих:

1. серии — порог сходства, глубина сравнения, крупность, мимолётный состав: Pairwise F1
   (среднее по съёмкам, как в tools/series_bench.py);
2. находки — пороги правил своего класса дефектов: F1 уровня ≥ 1 этого класса по всем
   кадрам разработки (у редких дефектов среднее по съёмкам неустойчиво);
3. уровни — с какой тяжести находка «видна на экране»: F1 уровня 2 класса;
4. брак — тяжесть находки, отсеивающая кадр: F1 оценки «брак»;
5. веса — попарная модель Брэдли — Терри по парам кадров эталонных серий, где разметка
   предпочла один кадр другому: совпадение попарных предпочтений.

Подобранное на тех же съёмках всегда выглядит лучше, поэтому решает перенос: для каждой
съёмки весь подбор повторяется без неё и проверяется на ней (leave-one-shoot-out). Шаг
принимается, только если на переносе его метрика не хуже, чем без калибровки; с одной
съёмкой перенос не проверить, и не принимается ничего.
"""

import itertools
import math
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from photoranker.analysis.findings import series_facts
from photoranker.analysis.ranking import REJECT_CODES, RankingParams, measure_series
from photoranker.analysis.series import SeriesParams
from photoranker.domain.findings import FindingCode
from photoranker.domain.photo import PhotoId, PhotoRecord, Shoot
from photoranker.domain.ranking import ShootRanking
from photoranker.domain.series import Series, SeriesSet
from photoranker.eval.metrics import (
    BinaryScores,
    binary_scores,
    macro_f1,
    pairwise_scores,
    pooled,
)
from photoranker.eval.system import VISIBLE_SEVERITY, SystemOutput, evaluate, outputs_of
from photoranker.labels.agreement import Agreement
from photoranker.labels.model import METRIC_GROUPS, Defect, Grade, ShootLabels
from photoranker.pipeline.context import LocalShootContext
from photoranker.pipeline.pipeline import Pipeline, PipelineError
from photoranker.pipeline.roles import RANKING, SERIES, Role
from photoranker.pipeline.stage import PhotoStage
from photoranker.stages.ranking import RankingStage, frame_inputs
from photoranker.stages.series import SeriesStage
from photoranker.storage.catalog import Catalog
from photoranker.storage.codec import decode


class CalibrationError(RuntimeError):
    pass


# ---- данные ------------------------------------------------------------------------------


@dataclass
class DevShoot:
    """Съёмка разработки в памяти: разметка и покадровые результаты анализа."""

    labels: ShootLabels
    shoot: Shoot
    records: tuple[PhotoRecord, ...]  # по времени съёмки, как у стадий
    files: Mapping[PhotoId, str]
    artifacts: Mapping[tuple[str, PhotoId], object]
    # Разметка из обычного отбора (eval.decisions.decision_labels): серии — те, что видел
    # фотограф, по файлам; пары (лучше, хуже) — сверх пар по оценкам разметки: его
    # несогласия «этот лучше» и звёзды внутри одного выбора.
    series_of: Mapping[str, int] | None = None
    extra_pairs: tuple[tuple[str, str], ...] = ()

    @property
    def name(self) -> str:
        return self.labels.shoot

    def photo_artifact(self, role: Role[Any], photo: PhotoId) -> object | None:
        return self.artifacts.get((role.name, photo))

    def context(self, series: SeriesSet | None = None) -> LocalShootContext:
        def shoot_loader(role: Role[Any]) -> object:
            if role.name == SERIES.name and series is not None:
                return series
            raise CalibrationError(f"калибровке не дали результата {role.name!r}")

        return LocalShootContext(self.shoot, self.records, self.photo_artifact, shoot_loader)

    def reference_series(self) -> SeriesSet:
        """Серии разметки — для весов: признаки «относительно серии» считаются по верной
        серии, и ошибки группировки не портят обучение порядка внутри неё. Кадр без
        разметки — сам себе серия."""
        by_file = self.labels.by_file()
        groups: dict[object, list[PhotoId]] = {}
        for rec in self.records:
            file = self.files[rec.id]
            label = by_file.get(file)
            key: object
            if self.series_of is not None and file in self.series_of:
                key = ("seen", self.series_of[file])
            else:
                key = ("label", label.series) if label is not None else ("alone", rec.id)
            groups.setdefault(key, []).append(rec.id)
        return SeriesSet(
            "labels", tuple(Series(i, tuple(g), 1.0) for i, g in enumerate(groups.values()))
        )


def load_shoot(catalog: Catalog, pipeline: Pipeline, labels: ShootLabels) -> DevShoot:
    """Покадровые результаты, нужные сериям и ранжированию, — по отпечаткам конвейера."""
    stages = _shoot_stages(pipeline)
    shoot = catalog.shoot_by_name(labels.shoot)
    if shoot is None:
        raise CalibrationError(f"съёмки {labels.shoot!r} нет в каталоге")
    items = catalog.shoot_photos(shoot.id)
    roles = {
        r.name: r
        for stage in stages
        for r in stage.requires
        if isinstance(pipeline.stage(r), PhotoStage)
    }
    artifacts: dict[tuple[str, PhotoId], object] = {}
    for role in roles.values():
        stored = catalog.shoot_artifacts(shoot.id, role.name, pipeline.fingerprint(role))
        for pid, a in stored.items():
            if a.payload is not None:
                artifacts[(role.name, pid)] = decode(role.output, a.payload)
    if not artifacts:
        raise CalibrationError(
            f"съёмка {labels.shoot!r} не проанализирована этим конвейером: "
            f"сначала photoranker analyze {labels.shoot}"
        )
    return DevShoot(
        labels,
        shoot,
        tuple(rec for _, rec in items),
        {rec.id: loc.rel_path for loc, rec in items},
        artifacts,
    )


def _shoot_stages(pipeline: Pipeline) -> tuple[SeriesStage, RankingStage]:
    try:
        series, ranking = pipeline.stage(SERIES), pipeline.stage(RANKING)
    except PipelineError as e:
        raise CalibrationError(
            "в конвейере нет серий и ранжирования: нужны модели (photoranker fetch-models)"
        ) from e
    if not isinstance(series, SeriesStage) or not isinstance(ranking, RankingStage):
        raise CalibrationError("серии и ранжирование — не стадии SeriesStage и RankingStage")
    return series, ranking


# ---- профиль -----------------------------------------------------------------------------


def default_visible() -> dict[Defect, float]:
    return {d: VISIBLE_SEVERITY for d in Defect}


@dataclass(frozen=True)
class Profile:
    """Параметры, которые подбирает калибровка; по умолчанию — те, что в коде."""

    series: SeriesParams = SeriesParams()
    ranking: RankingParams = RankingParams()
    visible: Mapping[Defect, float] = field(default_factory=default_visible)

    def to_json(self) -> dict[str, Any]:
        """Только отличия от кода: по ним видно, что калибровка меняет."""
        out: dict[str, Any] = {}
        if d := _diff(self.series, SeriesParams()):
            out["series"] = d
        if d := _diff(self.ranking, RankingParams()):
            out["ranking"] = d
        changed = {k.value: v for k, v in self.visible.items() if v != VISIBLE_SEVERITY}
        if changed:
            out["visible"] = changed
        return out

    @staticmethod
    def from_json(data: Mapping[str, Any]) -> Profile:
        return Profile(
            _apply(SeriesParams(), data.get("series", {})),
            _apply(RankingParams(), data.get("ranking", {})),
            {
                **default_visible(),
                **{Defect(k): float(v) for k, v in data.get("visible", {}).items()},
            },
        )


# Поля «признак → вес» (RankingParams.weights, tie_break): в JSON — списками пар.
PAIR_FIELDS = frozenset({"weights", "tie_break"})


def _diff(value: Any, default: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields(value):
        a, b = getattr(value, f.name), getattr(default, f.name)
        if is_dataclass(a):
            if d := _diff(a, b):
                out[f.name] = d
        elif a != b:
            out[f.name] = [list(x) for x in a] if f.name in PAIR_FIELDS else a
    return out


def _apply[T](default: T, data: Mapping[str, Any]) -> T:
    names = {f.name for f in fields(cast(Any, default))}
    changes: dict[str, Any] = {}
    for name, value in data.items():
        if name not in names:
            raise CalibrationError(f"неизвестный параметр {name!r} в профиле калибровки")
        current = getattr(default, name)
        if is_dataclass(current):
            changes[name] = _apply(current, value)
        elif name in PAIR_FIELDS:
            changes[name] = tuple((str(k), float(w)) for k, w in value)
        else:
            changes[name] = type(current)(value)
    return cast(T, replace(cast(Any, default), **changes))


# ---- прогон ------------------------------------------------------------------------------


class Bench:
    """Съёмки разработки и запомненные прогоны: подбор на подмножестве съёмок (перенос)
    повторяет многие варианты — второй раз они не считаются."""

    def __init__(self, shoots: Sequence[DevShoot], pipeline: Pipeline) -> None:
        self.shoots = tuple(shoots)
        self.series_stage, self.ranking_stage = _shoot_stages(pipeline)
        self._series: dict[tuple[str, SeriesParams], SeriesSet] = {}
        self._ranking: dict[tuple[str, SeriesParams | None, RankingParams], ShootRanking] = {}
        self.runs = 0

    def series(self, shoot: DevShoot, p: SeriesParams) -> SeriesSet:
        key = (shoot.name, p)
        if key not in self._series:
            self.runs += 1
            self._series[key] = replace(self.series_stage, settings=p).run(shoot.context())
        return self._series[key]

    def ranking(
        self, shoot: DevShoot, series: SeriesParams | None, p: RankingParams
    ) -> ShootRanking:
        """series=None — по сериям разметки."""
        key = (shoot.name, series, p)
        if key not in self._ranking:
            self.runs += 1
            ss = shoot.reference_series() if series is None else self.series(shoot, series)
            self._ranking[key] = replace(self.ranking_stage, settings=p).run(shoot.context(ss))
        return self._ranking[key]

    def outputs(self, shoot: DevShoot, profile: Profile) -> dict[str, SystemOutput]:
        return outputs_of(self.ranking(shoot, profile.series, profile.ranking), shoot.files)

    def agreement(self, shoot: DevShoot, profile: Profile, name: str = "система") -> Agreement:
        return evaluate(shoot.labels, self.outputs(shoot, profile), name, profile.visible)


# ---- метрики -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Disputed:
    """Спорные серии системы (у лучшего есть равноценные) против остальных: сколько их и как
    часто лучший кадр системы — среди лучших по разметке. Основание решать о VLM для
    спорных (docs/ROADMAP.md, раздел 7): она нужна, если спорных много и в них система
    ошибается заметно чаще."""

    series: int  # серий системы из двух и более кадров, где разметка выбрала лучший
    disputed: int
    best_disputed: int  # в спорных лучший системы — лучший и по разметке
    best_other: int

    @property
    def share(self) -> float | None:
        return self.disputed / self.series if self.series else None

    def rate(self, disputed: bool) -> float | None:
        n = self.disputed if disputed else self.series - self.disputed
        hit = self.best_disputed if disputed else self.best_other
        return hit / n if n else None

    def __add__(self, other: Disputed) -> Disputed:
        return Disputed(
            self.series + other.series,
            self.disputed + other.disputed,
            self.best_disputed + other.best_disputed,
            self.best_other + other.best_other,
        )


def disputed_of(bench: Bench, shoot: DevShoot, profile: Profile) -> Disputed:
    ranking = bench.ranking(shoot, profile.series, profile.ranking)
    by_file = shoot.labels.by_file()
    series = disputed = best_disputed = best_other = 0
    for s in ranking.items:
        labeled = [
            (v, lab) for v in s.verdicts if (lab := by_file.get(shoot.files.get(v.photo, "")))
        ]
        if len(labeled) < 2 or not any(lab.grade is Grade.BEST for _, lab in labeled):
            continue
        series += 1
        top = min(labeled, key=lambda x: x[0].rank)
        hit = top[1].grade is Grade.BEST and not top[0].rejected
        if s.disputed:
            disputed += 1
            best_disputed += hit
        else:
            best_other += hit
    return Disputed(series, disputed, best_disputed, best_other)


def series_f1(bench: Bench, shoot: DevShoot, p: SeriesParams) -> float:
    ss = bench.series(shoot, p)
    of = {pid: s.index for s in ss.items for pid in s.photos}
    ids = {file: pid for pid, file in shoot.files.items()}
    common = [x for x in shoot.labels.photos if x.file in ids]
    return pairwise_scores([x.series for x in common], [of[ids[x.file]] for x in common]).f1


COLUMNS: Mapping[str, tuple[Defect, ...]] = {
    **METRIC_GROUPS,
    "глаза": (Defect.EYES,),
    "кадрирование": (Defect.CUT,),
}


def class_scores(r: Agreement, target: str, *, visible: bool) -> BinaryScores:
    """Класс метрики (смаз, фокус, экспозиция) или колонка (глаза, кадрирование)."""
    rows = r.groups if target in METRIC_GROUPS else r.columns
    name = target if target in METRIC_GROUPS else COLUMNS[target][0].value
    row = next(x for x in rows if x.name == name)
    return row.visible if visible else row.any_level


def reject_scores(shoot: DevShoot, outputs: Mapping[str, SystemOutput]) -> BinaryScores:
    by_file = shoot.labels.by_file()
    common = [f for f in outputs if f in by_file]
    return binary_scores(
        [by_file[f].grade is Grade.REJECT for f in common], [outputs[f].rejected for f in common]
    )


@dataclass(frozen=True, slots=True)
class Metrics:
    """Метрики презентации на съёмках: Pairwise F1 — среднее по съёмкам; остальное — по
    всем кадрам и парам вместе."""

    series_f1: float
    macro_f1: float | None
    preference: float | None
    best: float | None
    reject_f1: float | None
    classes: Mapping[str, float | None]  # F1 уровня 2 по классам и колонкам

    @staticmethod
    def of(bench: Bench, shoots: Sequence[DevShoot], profile: Profile) -> Metrics:
        rs = [bench.agreement(s, profile) for s in shoots]
        classes = {t: pooled(class_scores(r, t, visible=True) for r in rs).f1 for t in COLUMNS}
        agreed = sum(r.preferences.agreed for r in rs)
        comparable = sum(r.preferences.comparable for r in rs)
        best_n = sum(r.best_series for r in rs)
        return Metrics(
            statistics.fmean(r.series.f1 for r in rs),
            macro_f1([pooled(class_scores(r, t, visible=True) for r in rs) for t in METRIC_GROUPS]),
            agreed / comparable if comparable else None,
            sum(r.best_agreed for r in rs) / best_n if best_n else None,
            pooled(reject_scores(s, bench.outputs(s, profile)) for s in shoots).f1,
            classes,
        )


# ---- поиск -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Axis[T]:
    name: str
    values: tuple[Any, ...]
    get: Callable[[T], Any]
    set: Callable[[T, Any], T]


def _field_axis[T](name: str, values: Iterable[Any]) -> Axis[T]:
    return Axis(
        name,
        tuple(values),
        lambda p: getattr(p, name),
        lambda p, v: replace(cast(Any, p), **{name: v}),
    )


def coordinate_search[T](
    start: T, axes: Sequence[Axis[T]], score: Callable[[T], float | None], passes: int = 2
) -> tuple[T, float | None]:
    """Покоординатный подъём: по каждой оси — лучшее значение при остальных закреплённых.
    Сдвиг — только при строгом улучшении: на плато остаётся прежнее значение (значение из
    кода — с замером за ним), а не случайное с края плато."""
    best, best_score = start, score(start)
    for _ in range(passes):
        moved = False
        for axis in axes:
            for value in axis.values:
                if value == axis.get(best):
                    continue
                candidate = axis.set(best, value)
                s = score(candidate)
                if s is not None and (best_score is None or s > best_score + 1e-9):
                    best, best_score, moved = candidate, s, True
        if not moved:
            break
    return best, best_score


def _grid(lo: float, hi: float, step: float) -> tuple[float, ...]:
    n = round((hi - lo) / step)
    return tuple(round(lo + i * step, 4) for i in range(n + 1))


SERIES_AXES: tuple[Axis[SeriesParams], ...] = (
    _field_axis("similarity", _grid(0.6, 0.95, 0.025)),
    _field_axis("relative", (1.0, 0.12, 0.1, 0.08, 0.06)),  # 1 — порог постоянный
    _field_axis("lookback", (1, 2, 3, 4)),
    _field_axis("scale_ratio", (1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.5, 1.75, 10.0)),
    _field_axis("transient", (0, 1, 2, 3)),
    _field_axis("composition", (True, False)),
)


def _findings_axis(name: str, values: Iterable[float]) -> Axis[RankingParams]:
    return Axis(
        name,
        tuple(values),
        lambda p: getattr(p.findings, name),
        lambda p, v: replace(p, findings=replace(p.findings, **{name: v})),
    )


# Пороги правил по классам, которые они решают; диапазоны — вокруг замеров в FindingParams.
FINDING_AXES: Mapping[str, tuple[Axis[RankingParams], ...]] = {
    "фокус": (
        _findings_axis("soft_ratio", (1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0)),
        _findings_axis("elsewhere_ratio", (1.2, 1.35, 1.5, 1.75, 2.0)),
        _findings_axis("min_support", (75.0, 100.0, 150.0, 200.0, 300.0)),
    ),
    "смаз": (
        _findings_axis("motion_ratio", (1.6, 1.8, 2.0, 2.2, 2.5, 3.0)),
        _findings_axis("motion_min_sigma", (0.6, 0.8, 1.0, 1.2, 1.5)),
        _findings_axis("shake_angle", (10.0, 15.0, 20.0, 30.0, 45.0)),
    ),
    "экспозиция": (
        _findings_axis("over_clipped", (0.02, 0.03, 0.05, 0.08, 0.12)),
        _findings_axis("under_p95", (0.2, 0.25, 0.3, 0.35, 0.4)),
        _findings_axis("under_frame_p95", (0.4, 0.5, 0.6, 0.7, 0.8)),
    ),
    "глаза": (
        _findings_axis("eye_closed_openness", (0.4, 0.5, 0.6, 0.7)),
        _findings_axis("eye_closed_aperture", (0.1, 0.125, 0.15, 0.175, 0.2)),
        _findings_axis("smile_blink", (0.6, 0.7, 0.75, 0.8, 0.9)),
        _findings_axis("eye_iris_visible", (0.04, 0.05, 0.06, 0.07, 0.08)),
    ),
    "кадрирование": (
        _findings_axis("joint_margin", (0.01, 0.02, 0.03, 0.05)),
        _findings_axis("joint_min_height", (0.4, 0.5, 0.6, 0.7)),
        _findings_axis("face_edge", (0.0025, 0.005, 0.01, 0.02)),
    ),
}
VISIBLE_GRID = _grid(0.3, 0.95, 0.05)
REJECT_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.01)  # 1,01 — тяжестью не отсеивать вовсе


def tune_series(bench: Bench, shoots: Sequence[DevShoot], start: SeriesParams) -> SeriesParams:
    def score(p: SeriesParams) -> float:
        return statistics.fmean(series_f1(bench, s, p) for s in shoots)

    return coordinate_search(start, SERIES_AXES, score)[0]


def tune_findings(bench: Bench, shoots: Sequence[DevShoot], start: Profile) -> Profile:
    """Каждый класс — своими порогами по своей F1 уровня ≥ 1 (видимость — следующий шаг)."""
    ranking = start.ranking
    for target, axes in FINDING_AXES.items():

        def score(p: RankingParams, target: str = target) -> float | None:
            profile = replace(start, ranking=p)
            rs = [bench.agreement(s, profile) for s in shoots]
            return pooled(class_scores(r, target, visible=False) for r in rs).f1

        ranking = coordinate_search(ranking, axes, score, passes=1)[0]
    return replace(start, ranking=ranking)


def tune_levels(bench: Bench, shoots: Sequence[DevShoot], start: Profile) -> Profile:
    """Порог видимости — общий для колонок класса (метрика — по классу)."""
    visible = dict(start.visible)
    for target, defects in COLUMNS.items():
        if Defect.EYES in defects:
            continue  # глаза — степень закрытия, уровень задаёт код находки

        def score(
            t: float,
            defects: tuple[Defect, ...] = defects,
            target: str = target,
            base: Mapping[Defect, float] = dict(visible),
        ) -> float | None:
            profile = replace(start, visible={**base, **dict.fromkeys(defects, t)})
            rs = [bench.agreement(s, profile) for s in shoots]
            return pooled(class_scores(r, target, visible=True) for r in rs).f1

        axis: Axis[float] = Axis(target, VISIBLE_GRID, lambda t: t, lambda _, v: v)
        current = visible[defects[0]]
        visible |= dict.fromkeys(defects, coordinate_search(current, [axis], score, passes=1)[0])
    return replace(start, visible=visible)


def tune_reject(bench: Bench, shoots: Sequence[DevShoot], start: Profile) -> Profile:
    def score(p: RankingParams) -> float | None:
        profile = replace(start, ranking=p)
        return pooled(reject_scores(s, bench.outputs(s, profile)) for s in shoots).f1

    axis: Axis[RankingParams] = _field_axis("reject_severity", REJECT_GRID)
    return replace(start, ranking=coordinate_search(start.ranking, [axis], score, passes=1)[0])


# ---- веса: Брэдли — Терри ----------------------------------------------------------------

# Ожидаемый знак веса: дефект не может делать кадр лучше, резкость — хуже. Признаки без
# знака (выражение, экспозиция в серии) — без ограничения: их направление и меряем.
SIGNS: Mapping[str, int] = {
    **{code.value: -1 for code in FindingCode},
    "focus.visible": -1,
    "focus.fine": -1,
    "defect.minor": -1,
    "eyes.open_min": 1,
    "exposure.ev_off": -1,
}
L2_GRID = (0.1, 1.0, 10.0)
# С весами модели балл — логарифм шансов: равноценны — один предпочтён другому меньше чем в
# 60 % случаев
LEARNED_EQUAL = math.log(0.6 / 0.4)


@dataclass(frozen=True, slots=True)
class Pairs:
    names: tuple[str, ...]
    diffs: npt.NDArray[np.float64]  # пара × признак: победитель минус проигравший

    def __len__(self) -> int:
        return len(self.diffs)


def preference_pairs(bench: Bench, shoots: Sequence[DevShoot], p: RankingParams) -> Pairs:
    """Пары кадров одной серии разметки, где разметка предпочла один другому и оба не
    отсеяны браком (их место решает правило брака, а не балл); признаки — как у
    ранжирования, по серии разметки."""
    rows: list[dict[str, float]] = []
    for shoot in shoots:
        by_file = shoot.labels.by_file()
        records = {rec.id: rec for rec in shoot.records}
        ctx = shoot.context()
        for series in shoot.reference_series().items:
            facts = series_facts(frame_inputs(ctx, series.photos, records), p.findings)
            m = measure_series(facts, p)
            items = []
            vectors: dict[str, Mapping[str, float]] = {}
            for pid, found, vec in zip(series.photos, m.found, m.vectors, strict=True):
                if vec is None or found is None:
                    continue
                if any(x.code in REJECT_CODES and x.severity >= p.reject_severity for x in found):
                    continue
                vectors[shoot.files[pid]] = vec.values
                label = by_file.get(shoot.files[pid])
                if label is not None:
                    items.append((label.grade, vec.values))
            pairs = [
                (va, vb) if ga > gb else (vb, va)
                for (ga, va), (gb, vb) in itertools.combinations(items, 2)
                if ga != gb
            ]
            pairs += [
                (vectors[a], vectors[b])
                for a, b in shoot.extra_pairs
                if a in vectors and b in vectors
            ]
            for win, lose in pairs:
                rows.append({k: win.get(k, 0.0) - lose.get(k, 0.0) for k in {*win, *lose}})
    names = tuple(sorted({k for r in rows for k, v in r.items() if v != 0.0}))
    diffs = np.array([[r.get(k, 0.0) for k in names] for r in rows], np.float64)
    return Pairs(names, diffs.reshape(len(rows), len(names)))


def fit_bradley_terry(
    diffs: npt.NDArray[np.float64], l2: float, signs: Sequence[int] | None = None
) -> npt.NDArray[np.float64]:
    """P(победитель ≻ проигравший) = σ(w · разность признаков), L2 по стандартизованным
    признакам, метод Ньютона. signs — ожидаемый знак веса (0 — любой): нарушивший знак
    признак выводится из модели (вес 0), и модель пересчитывается без него."""
    n, k = diffs.shape
    w = np.zeros(k)
    if n == 0 or k == 0:
        return w
    scale = np.sqrt((diffs**2).mean(axis=0))
    scale[scale == 0] = 1.0
    x = diffs / scale
    active = np.ones(k, bool)
    while active.any():
        xa = x[:, active]
        wa = np.zeros(xa.shape[1])
        for _ in range(100):
            p = 1.0 / (1.0 + np.exp(-(xa @ wa)))
            grad = -xa.T @ (1.0 - p) + l2 * wa
            hess = (xa * (p * (1.0 - p))[:, None]).T @ xa + l2 * np.eye(len(wa))
            step = np.linalg.solve(hess, grad)
            wa -= step
            if np.abs(step).max() < 1e-10:
                break
        full = np.zeros(k)
        full[active] = wa
        if signs is None:
            return full / scale
        wrong = [i for i in range(k) if active[i] and signs[i] * full[i] < 0]
        if not wrong:
            return full / scale
        active[max(wrong, key=lambda i: abs(full[i]))] = False
    return w


def weights_of(names: Sequence[str], w: npt.NDArray[np.float64]) -> tuple[tuple[str, float], ...]:
    """Веса по убыванию значимости; нулевые не пишутся (признак без веса)."""
    pairs = [(n, round(float(v), 4)) for n, v in zip(names, w, strict=True) if round(float(v), 4)]
    return tuple(sorted(pairs, key=lambda x: -abs(x[1])))


def learned_ranking(pairs: Pairs, l2: float, start: RankingParams) -> RankingParams:
    w = fit_bradley_terry(pairs.diffs, l2, [SIGNS.get(n, 0) for n in pairs.names])
    return replace(start, weights=weights_of(pairs.names, w), equal_margin=LEARNED_EQUAL)


def fit_weights(bench: Bench, shoots: Sequence[DevShoot], start: Profile) -> Profile:
    """Веса по парам разметки; L2 — по переносу между съёмками, если их хотя бы две."""
    pairs = preference_pairs(bench, shoots, start.ranking)
    if not len(pairs):
        return start
    l2 = 1.0
    if len(shoots) >= 2:
        held_out = [
            (held, preference_pairs(bench, [s for s in shoots if s is not held], start.ranking))
            for held in shoots
        ]

        def transfer(l2: float) -> float:
            agreed = comparable = 0
            for held, data in held_out:
                ranking = learned_ranking(data, l2, start.ranking) if len(data) else start.ranking
                r = bench.agreement(held, replace(start, ranking=ranking))
                agreed += r.preferences.agreed
                comparable += r.preferences.comparable
            return agreed / comparable if comparable else 0.0

        l2 = max(L2_GRID, key=transfer)
    return replace(start, ranking=learned_ranking(pairs, l2, start.ranking))


# ---- весь подбор и перенос ---------------------------------------------------------------

STEPS = ("series", "findings", "levels", "reject", "weights")
STEP_TITLES: Mapping[str, str] = {
    "series": "серии",
    "findings": "находки",
    "levels": "уровни видимости",
    "reject": "брак",
    "weights": "веса ранжирования",
}


def chain(
    bench: Bench, shoots: Sequence[DevShoot], steps: Iterable[str], start: Profile | None = None
) -> list[Profile]:
    """Профиль после каждого шага: [до подбора, после шага 1, …]."""
    out = [start or Profile()]
    for step in steps:
        profile = out[-1]
        if step == "series":
            profile = replace(profile, series=tune_series(bench, shoots, profile.series))
        elif step == "findings":
            profile = tune_findings(bench, shoots, profile)
        elif step == "levels":
            profile = tune_levels(bench, shoots, profile)
        elif step == "reject":
            profile = tune_reject(bench, shoots, profile)
        elif step == "weights":
            profile = fit_weights(bench, shoots, profile)
        else:
            raise CalibrationError(f"нет шага {step!r}; шаги: {', '.join(STEPS)}")
        out.append(profile)
    return out


def step_metric(step: str, m: Metrics) -> float | None:
    """Чем судится шаг на переносе."""
    return {
        "series": m.series_f1,
        "findings": m.macro_f1,
        "levels": m.macro_f1,
        "reject": m.reject_f1,
        "weights": m.preference,
    }[step]


@dataclass(frozen=True)
class StepResult:
    step: str
    accepted: bool
    reason: str


@dataclass(frozen=True)
class Calibration:
    profile: Profile  # принятые шаги, подобранные на всех съёмках
    tuned: Profile  # все шаги без проверки переносом
    default: Metrics  # на всех съёмках, параметры кода
    fitted: Metrics  # на всех съёмках, принятый профиль (оптимистично: подбор на них же)
    transfer_default: Metrics | None  # перенос: параметры кода на каждой отложенной съёмке
    transfer_fitted: Metrics | None  # перенос: подбор без съёмки — на ней
    steps: tuple[StepResult, ...]
    runs: int


def calibrate(
    bench: Bench,
    steps: Sequence[str] = STEPS,
    *,
    transfer: bool = True,
    log: Callable[[str], None] = lambda _: None,
) -> Calibration:
    """Шаг судится своим вкладом: на каждой отложенной съёмке — метрика шага до него и
    после него (подбор без этой съёмки), в среднем по съёмкам. Не принятый шаг не входит в
    итоговый профиль; следующие шаги подбираются без него."""
    shoots = bench.shoots
    default = Profile()
    log(f"подбор на {len(shoots)} съёмках: {', '.join(STEP_TITLES[s] for s in steps)}")
    tuned = chain(bench, shoots, steps)[-1]
    results: list[StepResult] = []
    held_default = held_fitted = None
    if transfer and len(shoots) >= 2:
        # metrics[k][i] — отложенная съёмка k, профиль после i шагов
        metrics: list[list[Metrics]] = []
        for held in shoots:
            log(f"перенос: подбор без {held.name}")
            others = [s for s in shoots if s is not held]
            metrics.append([Metrics.of(bench, [held], p) for p in chain(bench, others, steps)])
        held_default = _mean_metrics([m[0] for m in metrics])
        held_fitted = _mean_metrics([m[-1] for m in metrics])
        for i, step in enumerate(steps):
            before = step_metric(step, _mean_metrics([m[i] for m in metrics]))
            after = step_metric(step, _mean_metrics([m[i + 1] for m in metrics]))
            if before is None or after is None:
                results.append(StepResult(step, False, "нечем проверить: таких случаев нет"))
                continue
            ok = after >= before - 1e-9
            results.append(StepResult(step, ok, f"перенос: {_num(before)} → {_num(after)}"))
    else:
        reason = "перенос не проверить: нужны хотя бы две съёмки" if transfer else "без переноса"
        results = [StepResult(s, False, reason) for s in steps]
    accepted = [r.step for r in results if r.accepted]
    profile = chain(bench, shoots, accepted)[-1]
    log("готово")
    return Calibration(
        profile,
        tuned,
        Metrics.of(bench, shoots, default),
        Metrics.of(bench, shoots, profile),
        held_default,
        held_fitted,
        tuple(results),
        bench.runs,
    )


def _mean_metrics(items: Sequence[Metrics]) -> Metrics:
    """Среднее по отложенным съёмкам (у метрик, определённых на съёмке)."""

    def mean(values: Iterable[float | None]) -> float | None:
        known = [v for v in values if v is not None]
        return statistics.fmean(known) if known else None

    return Metrics(
        statistics.fmean(m.series_f1 for m in items),
        mean(m.macro_f1 for m in items),
        mean(m.preference for m in items),
        mean(m.best for m in items),
        mean(m.reject_f1 for m in items),
        {t: mean(m.classes[t] for m in items) for t in COLUMNS},
    )


# ---- отчёт -------------------------------------------------------------------------------


def _num(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def format_calibration(c: Calibration, shoots: Sequence[DevShoot]) -> str:
    names = ", ".join(f"{s.name} ({len(s.labels.photos)})" for s in shoots)
    lines = [f"Съёмки разработки: {names}; прогонов стадий: {c.runs}", ""]
    header = (
        f"{'':<34}{'Pairwise F1':>12}{'Macro-F1':>10}{'предпочт.':>11}{'лучший':>8}{'брак F1':>9}"
    )

    def row(title: str, m: Metrics | None) -> str:
        if m is None:
            return f"{title:<34}{'—':>12}"
        return (
            f"{title:<34}{_num(m.series_f1):>12}{_num(m.macro_f1):>10}{_num(m.preference):>11}"
            f"{_num(m.best):>8}{_num(m.reject_f1):>9}"
        )

    lines += [
        header,
        row("код, на съёмках разработки", c.default),
        row("профиль, на них же (оптимистично)", c.fitted),
        row("код, перенос", c.transfer_default),
        row("подбор без съёмки — на ней", c.transfer_fitted),
        "",
        "Шаги:",
    ]
    for r in c.steps:
        mark = "принят" if r.accepted else "не принят"
        lines.append(f"  {STEP_TITLES[r.step]:<20} {mark:<10} {r.reason}")
    lines += ["", "F1 уровня 2 по классам (код → профиль):"]
    for t in COLUMNS:
        lines.append(f"  {t:<14} {_num(c.default.classes[t])} → {_num(c.fitted.classes[t])}")
    lines += ["", "Изменения профиля относительно кода:"]
    changes = c.profile.to_json()
    lines += _changes(changes) if changes else ["  нет — оставить параметры кода"]
    untested = c.tuned.to_json()
    if untested != changes:
        lines += ["", "Подобрано, но не принято (перенос не подтвердил):"]
        lines += _changes(untested)
    return "\n".join(lines)


def _changes(data: Mapping[str, Any], indent: str = "  ") -> list[str]:
    out = []
    for key, value in data.items():
        if isinstance(value, Mapping):
            out.append(f"{indent}{key}:")
            out += _changes(value, indent + "  ")
        elif key == "weights":
            out.append(f"{indent}weights:")
            out += [f"{indent}  {name:<26} {_num(w, 3):>8}" for name, w in value]
        else:
            out.append(f"{indent}{key} = {value}")
    return out
