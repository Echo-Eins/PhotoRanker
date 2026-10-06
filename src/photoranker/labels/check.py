"""Проверка файла разметки: ошибки (файл нельзя использовать) и предупреждения (вероятное
нарушение правил — посмотреть и либо исправить, либо пояснить комментарием)."""

from collections.abc import Sequence

from photoranker.labels.model import Grade, Issue, Level, ShootLabels

_SINGLE_GRADE = (
    "серия из одного кадра: оценка 4 (оставить) или 1 (брак); "
    "2 и 3 — только для сравнения внутри серии"
)
_REJECT_WITHOUT_REASON = (
    "брак без видимого дефекта: укажите дефект уровня 2 или причину в комментарии"
)
_BEST_WITH_DEFECT = (
    "лучший кадр с видимым дефектом ({}): поясните в комментарии, "
    "например «единственный кадр момента»"
)
_TORN_SERIES = (
    "серия {} разорвана другими кадрами: по правилам серия — непрерывный отрезок по времени"
)


def check_labels(labels: ShootLabels, expected_files: Sequence[str] | None = None) -> list[Issue]:
    """expected_files — кадры съёмки в порядке съёмки (из каталога). Без него не проверяется
    полнота, а непрерывность серий — по порядку строк файла."""
    issues: list[Issue] = []
    by_file = labels.by_file()
    order = list(expected_files) if expected_files is not None else [p.file for p in labels.photos]
    if expected_files is not None:
        expected = set(expected_files)
        issues.extend(
            Issue("error", None, p.file, "такого кадра нет в съёмке")
            for p in labels.photos
            if p.file not in expected
        )
        missing = [f for f in expected_files if f not in by_file]
        if missing:
            more = f" и ещё {len(missing) - 5}" if len(missing) > 5 else ""
            message = f"не размечено кадров: {len(missing)} ({', '.join(missing[:5])}{more})"
            issues.append(Issue("error", None, None, message))

    for number, members in sorted(labels.series().items()):
        grades = [p.grade for p in members]
        best = sum(g is Grade.BEST for g in grades)
        if len(members) == 1:
            if grades[0] in (Grade.WEAK, Grade.SPARE):
                issues.append(Issue("warning", None, members[0].file, _SINGLE_GRADE))
        elif best == 0 and any(g is not Grade.REJECT for g in grades):
            message = f"в серии {number} нет лучшего кадра (оценка 4)"
            issues.append(Issue("warning", None, None, message))
        elif best > 2:
            message = f"в серии {number} лучших кадров {best}: нужно выбрать один, максимум два"
            issues.append(Issue("warning", None, None, message))

    for p in labels.photos:
        visible = [d.value for d, lv in p.defects.items() if lv is Level.VISIBLE]
        if p.grade is Grade.REJECT and not visible and not p.comment:
            issues.append(Issue("warning", None, p.file, _REJECT_WITHOUT_REASON))
        if p.grade is Grade.BEST and visible and not p.comment:
            message = _BEST_WITH_DEFECT.format(", ".join(visible))
            issues.append(Issue("warning", None, p.file, message))

    position = {f: i for i, f in enumerate(order)}
    for number, members in sorted(labels.series().items()):
        places = sorted(position[p.file] for p in members if p.file in position)
        if places and places[-1] - places[0] + 1 != len(places):
            issues.append(Issue("warning", None, None, _TORN_SERIES.format(number)))
    return issues
