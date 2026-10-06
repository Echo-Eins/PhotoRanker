"""Файл разметки — CSV, который открывается в LibreOffice Calc и Excel.

Чтение терпимо к тому, что делают с CSV табличные редакторы: метка порядка байтов UTF-8,
разделитель «;» (русская локаль) вместо «,», числа вида «2.0» или «2,0», пустые клетки
дефектов. Все ошибки собираются с номерами строк, а не обрываются на первой.
"""

import csv
import io
from pathlib import Path

from photoranker.domain.photo import ShootId
from photoranker.labels.model import (
    COLUMNS,
    REQUIRED_COLUMNS,
    Defect,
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


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUMNS), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in COLUMNS})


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


def read_labels(
    path: Path, shoot: str, annotator: str | None = None
) -> tuple[ShootLabels | None, list[Issue]]:
    """Прочитать файл разметки. Если есть ошибки, разметка всё равно возвращается (без
    ошибочных строк), чтобы проверка могла сообщить и остальные проблемы; None — только
    если файл не читается как таблица."""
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
        issues.append(
            Issue(
                "error", 1, None, f"неизвестные колонки (опечатка?): {', '.join(sorted(unknown))}"
            )
        )
    if missing:
        return None, issues

    photos: list[PhotoLabel] = []
    seen: dict[str, int] = {}
    for row_number, row in enumerate(reader, start=2):
        file = (row.get("file") or "").strip()
        if not file:
            if any((v or "").strip() for v in row.values()):
                issues.append(Issue("error", row_number, None, "не указан файл"))
            continue
        if file in seen:
            issues.append(
                Issue("error", row_number, file, f"файл уже встречался в строке {seen[file]}")
            )
            continue
        seen[file] = row_number
        ok = True
        series = _integer(row.get("series") or "")
        if series is None or series < 1:
            issues.append(
                Issue(
                    "error", row_number, file, f"серия должна быть целым ≥ 1: {row.get('series')!r}"
                )
            )
            ok = False
        grade_value = _integer(row.get("grade") or "")
        if grade_value not in {g.value for g in Grade}:
            issues.append(
                Issue(
                    "error",
                    row_number,
                    file,
                    f"оценка должна быть 1, 2, 3 или 4: {row.get('grade')!r}",
                )
            )
            ok = False
        defects: dict[Defect, Level] = {}
        for defect in Defect:
            raw = (row.get(defect.value) or "").strip()
            value = 0 if raw == "" else _integer(raw)
            if value not in {lv.value for lv in Level}:
                issues.append(
                    Issue(
                        "error",
                        row_number,
                        file,
                        f"{defect.value}: уровень должен быть 0, 1 или 2: {raw!r}",
                    )
                )
                ok = False
            elif value:
                defects[defect] = Level(value)
        if ok:
            assert series is not None and grade_value is not None
            photos.append(
                PhotoLabel(
                    file, series, Grade(grade_value), defects, (row.get("comment") or "").strip()
                )
            )
    return ShootLabels(shoot, annotator or path.stem, tuple(photos)), issues
