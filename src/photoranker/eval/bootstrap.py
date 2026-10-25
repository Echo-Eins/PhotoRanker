"""Доверительные интервалы метрик (бутстреп по сериям разметки).

На 4 тестовых съёмках около 400 кадров, и разница 0,82 против 0,85 бывает шумом выборки.
Единица выборки — серия разметки, а не кадр: кадры одной серии не независимы (одна сцена,
одни люди, одно решение). Серии съёмки вытягиваются с возвращением; копия серии — новая
серия и у разметки, и у системы, а склейки системы между разными сериями сохраняются,
пока обе вытянуты в одной копии. Метрики считаются теми же функциями, что и оценка
(eval.system.evaluate); интервал — процентильный.
"""

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from photoranker.eval.metrics import macro_f1, pooled
from photoranker.eval.system import SystemOutput, evaluate
from photoranker.labels.agreement import Agreement
from photoranker.labels.model import Defect, PhotoLabel, ShootLabels


@dataclass(frozen=True, slots=True)
class Interval:
    value: float | None  # на исходных данных
    low: float | None
    high: float | None


@dataclass(frozen=True, slots=True)
class Summary:
    """Метрики по нескольким съёмкам: Pairwise F1 — среднее по съёмкам, остальные — по
    всем кадрам и парам вместе (у редких дефектов среднее по съёмкам неустойчиво)."""

    series_f1: float | None
    macro_f1: float | None
    preference: float | None
    best: float | None
    top: float | None = None  # лучший по разметке — среди рекомендованных системой
    top_size: float | None = None  # рекомендованных в серии в среднем

    @staticmethod
    def of(results: Sequence[Agreement]) -> Summary:
        if not results:
            return Summary(None, None, None, None)
        groups = [
            pooled([r.groups[i].visible for r in results]) for i in range(len(results[0].groups))
        ]
        comparable = sum(r.preferences.comparable for r in results)
        best = sum(r.best_series for r in results)
        top = sum(r.top_series for r in results)
        return Summary(
            statistics.fmean(r.series.f1 for r in results),
            macro_f1(groups),
            sum(r.preferences.agreed for r in results) / comparable if comparable else None,
            sum(r.best_agreed for r in results) / best if best else None,
            sum(r.top_agreed for r in results) / top if top else None,
            sum(r.top_frames for r in results) / top if top else None,
        )


type Part = tuple[ShootLabels, Mapping[str, SystemOutput]]


def _resample(part: Part, rng: np.random.Generator) -> Part:
    labels, outputs = part
    clusters: dict[int, list[PhotoLabel]] = {}
    for p in labels.photos:
        if p.file in outputs:
            clusters.setdefault(p.series, []).append(p)
    keys = list(clusters)
    if not keys:
        return part
    seen: dict[int, int] = {}
    photos: list[PhotoLabel] = []
    out: dict[str, SystemOutput] = {}
    ref_ids: dict[tuple[int, int], int] = {}
    pred_ids: dict[tuple[int, int], int] = {}
    for key in rng.choice(len(keys), size=len(keys), replace=True):
        series = keys[int(key)]
        copy = seen.get(series, 0)
        seen[series] = copy + 1
        ref = ref_ids.setdefault((series, copy), len(ref_ids) + 1)
        for p in clusters[series]:
            o = outputs[p.file]
            name = f"{p.file}#{copy}"
            photos.append(replace(p, file=name, series=ref))
            out[name] = replace(o, series=pred_ids.setdefault((o.series, copy), len(pred_ids)))
    return ShootLabels(labels.shoot, labels.annotator, tuple(photos)), out


def bootstrap(
    parts: Sequence[Part],
    visible: Mapping[Defect, float] | None = None,
    *,
    rounds: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, Interval]:
    """Интервалы метрик Summary по съёмкам parts (разметка и выводы системы)."""
    point = Summary.of([evaluate(lab, out, "система", visible) for lab, out in parts])
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in ("series_f1", "macro_f1", "preference", "best")}
    for _ in range(rounds):
        s = Summary.of([evaluate(*_resample(part, rng), "система", visible) for part in parts])
        for name, values in draws.items():
            if (v := getattr(s, name)) is not None:
                values.append(v)
    tail = (1.0 - level) / 2 * 100
    out = {}
    for name, values in draws.items():
        value = getattr(point, name)
        if value is None or len(values) < rounds // 2:
            out[name] = Interval(value, None, None)
            continue
        low, high = np.percentile(values, [tail, 100 - tail])
        out[name] = Interval(value, float(low), float(high))
    return out
