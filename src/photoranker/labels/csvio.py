"""Файл разметки — CSV, который открывается в LibreOffice Calc и Excel.

Чтение терпимо к тому, что делают с CSV табличные редакторы: метка порядка байтов UTF-8,
разделитель «;» (русская локаль) вместо «,», числа вида «2.0» или «2,0», пустые клетки
дефектов. Все ошибки собираются с номерами строк, а не обрываются на первой.

Два режима чтения: строгий (read_labels — для проверки и метрик: у каждого кадра должны
быть серия и оценка) и черновой (read_draft — для страницы разметки: пустые серия и
оценка означают «ещё не размечено»). Запись атомарна: временный файл и переименование.
"""

import csv
import io
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from photoranker.domain.photo import ShootId
from photoranker.labels.model import (
    COLUMNS,
    REQUIRED_COLUMNS,
    Defect,
    DraftLabel,
    Grade,
    Issue,
    Level,
    PhotoLabel,
    ShootLabels,
)
from photoranker.storage.catalog import Catalog


def template_rows(catalog: Catalog, shoot: ShootId) -> list[dict[str, str]]:
    """Строки шаблона: кадры съёмки в порядке съёмки, заполнены только file и time.
    Серии не подсказываются: подсказка системы сместила бы разметку к её ответу."""
    rows = []
    for loc, record in catalog.shoot_photos(shoot):
        taken = record.capture.captured_at
        rows.append(
            {
                "file": loc.rel_path,
                "time": "" if taken is None else taken.strftime("%Y-%m-%d %H:%M:%S.%f")[:-4],
            }
        )
    return rows


def write_rows(path: Path, rows: Sequence[dict[str, str]]) -> None:
    """Записать CSV атомарно: сбой посреди записи не оставит полуфайла."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUMNS), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in COLUMNS})
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def draft_row(label: DraftLabel) -> dict[str, str]:
    row = {
        "file": label.file,
        "time": label.time,
        "series": "" if label.series is None else str(label.series),
        "grade": "" if label.grade is None else str(label.grade.value),
        "comment": label.comment,
    }
    for defect in Defect:
        level = label.defects.get(defect, Level.NONE)
        row[defect.value] = "" if level is Level.NONE else str(level.value)
    return row


def write_draft(path: Path, labels: Sequence[DraftLabel]) -> None:
    write_rows(path, [draft_row(label) for label in labels])


def _number(raw: str) -> float | None:
    text = raw.strip().replace(",", ".")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _integer(raw: str) -> int | None:
    value = _number(raw)
    if value is None or not value.is_integer():
        return None
    return int(value)


def _series_message(raw: str) -> str:
    return f"серия должна быть целым ≥ 1: {raw!r}"


def _grade_message(raw: str) -> str:
    return f"оценка должна быть 1, 2, 3 или 4: {raw!r}"


@dataclass(slots=True)
class _Row:
    number: int  # строка файла, заголовок — 1
    raw: dict[str, str]
    label: DraftLabel
    malformed: list[str] = field(default_factory=list)  # непустые, но неверные значения


def _parse(path: Path) -> tuple[list[_Row] | None, list[Issue]]:
    issues: list[Issue] = []
    text = path.read_text(encoding="utf-8-sig")
    header_line = text.split("\n", 1)[0]
    delimiter = ";" if header_line.count(";") > header_line.count(",") else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    columns = [c.strip() for c in (reader.fieldnames or [])]
    reader.fieldnames = columns
    missing = REQUIRED_COLUMNS - set(columns)
    unknown = set(columns) - set(COLUMNS)
    if missing:
        issues.append(Issue("error", 1, None, f"нет колонок: {', '.join(sorted(missing))}"))
    if unknown:
        message = f"неизвестные колонки (опечатка?): {', '.join(sorted(unknown))}"
        issues.append(Issue("error", 1, None, message))
    if missing:
        return None, issues

    rows: list[_Row] = []
    seen: dict[str, int] = {}
    for number, raw_row in enumerate(reader, start=2):
        raw = {k: (v or "").strip() for k, v in raw_row.items() if k is not None}
        file = raw.get("file", "")
        if not file:
            if any(raw.values()):
                issues.append(Issue("error", number, None, "не указан файл"))
            continue
        if file in seen:
            message = f"файл уже встречался в строке {seen[file]}"
            issues.append(Issue("error", number, file, message))
            continue
        seen[file] = number
        malformed: list[str] = []

        series_raw = raw.get("series", "")
        series = _integer(series_raw)
        if series_raw and (series is None or series < 1):
            malformed.append(_series_message(series_raw))
            series = None
        grade_raw = raw.get("grade", "")
        grade_value = _integer(grade_raw)
        grade: Grade | None = None
        if grade_raw:
            if grade_value in {g.value for g in Grade}:
                grade = Grade(grade_value)
            else:
                malformed.append(_grade_message(grade_raw))
        defects: dict[Defect, Level] = {}
        for defect in Defect:
            value_raw = raw.get(defect.value, "")
            value = 0 if value_raw == "" else _integer(value_raw)
            if value not in {lv.value for lv in Level}:
                malformed.append(f"{defect.value}: уровень должен быть 0, 1 или 2: {value_raw!r}")
            elif value:
                defects[defect] = Level(value)
        label = DraftLabel(
            file, raw.get("time", ""), series, grade, defects, raw.get("comment", "")
        )
        rows.append(_Row(number, raw, label, malformed))
    return rows, issues


def read_draft(path: Path) -> tuple[list[DraftLabel] | None, list[Issue]]:
    """Черновое чтение: пустые серия и оценка допустимы. Неверные значения сообщаются как
    ошибки и считаются пустыми — страница разметки покажет кадр неразмеченным."""
    rows, issues = _parse(path)
    if rows is None:
        return None, issues
    for r in rows:
        issues.extend(Issue("error", r.number, r.label.file, m) for m in r.malformed)
    return [r.label for r in rows], issues


def read_labels(
    path: Path, shoot: str, annotator: str | None = None
) -> tuple[ShootLabels | None, list[Issue]]:
    """Строгое чтение. Если есть ошибки, разметка всё равно возвращается (без ошибочных
    строк), чтобы проверка могла сообщить и остальные проблемы; None — только если файл
    не читается как таблица."""
    rows, issues = _parse(path)
    if rows is None:
        return None, issues
    photos: list[PhotoLabel] = []
    for r in rows:
        problems: list[str] = []
        if not r.raw.get("series"):
            problems.append(_series_message(""))
        if not r.raw.get("grade"):
            problems.append(_grade_message(""))
        problems += r.malformed
        issues.extend(Issue("error", r.number, r.label.file, m) for m in problems)
        if not problems:
            photos.append(r.label.finished())
    return ShootLabels(shoot, annotator or path.stem, tuple(photos)), issues
