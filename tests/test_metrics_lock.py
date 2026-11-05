"""Замок на регресс метрик: на съёмках разработки из каталога разработчика (data/library.db,
разметка data/labels) серии, дефекты и предпочтения не хуже записанных здесь порогов.
Калибровка порогов и правок правил без этой проверки ломала бы то, что уже работает,
незаметно: eval показывает числа, но не сравнивает с прежними.

Пороги — на 0,01–0,02 ниже замера 2026-11-05 (docs/ROADMAP.md): телефон (4 съёмки, 126
кадров, временная разметка моделями) и подмешанные дефекты (4 съёмки, 218 кадров).
Улучшили — поднимите порог. Данных нет (другая машина, CI) — пропуск: это замок для
калибровки, а не часть быстрого набора.

    pytest -m slow tests/test_metrics_lock.py
"""

from pathlib import Path

import pytest

from photoranker.eval.calibrate import Bench, CalibrationError, Metrics, Profile, load_shoot
from photoranker.labels.csvio import read_labels
from photoranker.pipeline.defaults import default_pipeline
from photoranker.storage.catalog import Catalog

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "data" / "library.db"
LABELS = ROOT / "data" / "labels"

# группа съёмок → (метрика → не ниже). Pairwise F1 — среднее по съёмкам; остальное — по
# всем кадрам и парам группы вместе (eval.calibrate.Metrics).
LOCK: dict[str, tuple[tuple[str, ...], dict[str, float]]] = {
    "phone": (
        ("s01_fashion", "s02_flight_museum", "s03_river", "s04_city_dusk"),
        {"series_f1": 0.87, "preference": 0.59, "best": 0.39},  # замер: 0,883 / 0,609 / 0,409
    ),
    "synthetic": (
        ("syn_s01", "syn_s02", "syn_s03", "syn_s04"),
        {
            "series_f1": 0.87,
            "macro_f1": 0.82,
            "preference": 0.90,
            "best": 0.80,
        },  # 0,886 / 0,838 / 0,920 / 0,833
    ),
}


@pytest.mark.parametrize("group", list(LOCK))
def test_metrics_not_below_lock(group: str) -> None:
    names, floors = LOCK[group]
    if not LIBRARY.exists():
        pytest.skip("нет каталога разработчика data/library.db")
    shoots = []
    pipeline = default_pipeline()
    with Catalog(LIBRARY, readonly=True) as catalog:
        for name in names:
            labels, issues = read_labels(LABELS / name / "final.csv", name)
            if labels is None:
                pytest.skip(f"разметка {name}: {issues[:1]}")
            try:
                shoots.append(load_shoot(catalog, pipeline, labels))
            except CalibrationError as e:  # съёмка не проанализирована этим конвейером
                pytest.skip(str(e))
    m = Metrics.of(Bench(shoots, pipeline), shoots, Profile())
    measured = {k: getattr(m, k) for k in floors}
    below = {
        k: (measured[k], floors[k])
        for k in floors
        if measured[k] is None or measured[k] < floors[k]
    }
    assert not below, f"ниже замка: {below}; все: {measured}"
