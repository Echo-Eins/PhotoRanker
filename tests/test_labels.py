from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest

from photoranker.cli import main
from photoranker.ingest import ingest_directory
from photoranker.labels.agreement import compare, format_report
from photoranker.labels.check import check_labels
from photoranker.labels.csvio import read_labels, template_rows, write_rows
from photoranker.labels.model import COLUMNS, Defect, Grade, Level, PhotoLabel, ShootLabels
from photoranker.storage.catalog import Catalog

HEADER = ",".join(COLUMNS)


def labels(*rows: tuple[str, int, int, dict[Defect, Level] | None, str]) -> ShootLabels:
    return ShootLabels(
        "s", "a", tuple(PhotoLabel(f, s, Grade(g), d or {}, c) for f, s, g, d, c in rows)
    )


def write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.write_text(text, encoding=encoding)
    return path


def test_template_follows_capture_time_and_does_not_suggest_series(
    tmp_path: Path, photo_factory: Callable[..., Path]
) -> None:
    photo_factory("b.jpg", "coffee", taken=datetime(2026, 10, 6, 12, 0, 1), subsec="25")
    photo_factory("a.jpg", "chelsea", taken=datetime(2026, 10, 6, 12, 0, 2))
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        rows = template_rows(catalog, shoot.id)
    assert [r["file"] for r in rows] == ["b.jpg", "a.jpg"]
    assert rows[0]["time"] == "2026-10-06 12:00:01.25"
    assert all("series" not in r and "grade" not in r for r in rows)
    path = tmp_path / "t.csv"
    write_rows(path, rows)
    assert path.read_text(encoding="utf-8").splitlines()[0] == HEADER


def test_roundtrip_and_spreadsheet_quirks(tmp_path: Path) -> None:
    # Как сохраняет LibreOffice в русской локали: «;», метка BOM, «2,0», пустые дефекты.
    text = HEADER.replace(",", ";") + "\n"
    text += "a.jpg;12:00;1;4;;;;;;;;;\n"
    text += "b.jpg;12:01;1;2,0;2;;;;;;1;;смазан фокус\n"
    path = write(tmp_path / "anna.csv", text, encoding="utf-8-sig")
    lab, issues = read_labels(path, "s")
    assert issues == [] and lab is not None
    assert lab.annotator == "anna"
    a, b = lab.photos
    assert (a.series, a.grade, dict(a.defects)) == (1, Grade.BEST, {})
    assert b.grade is Grade.WEAK and b.comment == "смазан фокус"
    assert dict(b.defects) == {Defect.FOCUS_MISSED: Level.VISIBLE, Defect.EYES: Level.MINOR}
    assert b.has("фокус") and not b.has("смаз") and not b.has("экспозиция", Level.MINOR)


def test_read_errors_are_collected_with_rows(tmp_path: Path) -> None:
    text = HEADER + "\n"
    text += "a.jpg,,0,4,,,,,,,,,\n"  # серия 0
    text += "b.jpg,,1,5,,,,,,,,,\n"  # оценка 5
    text += "c.jpg,,1,3,3,,,,,,,,\n"  # уровень 3
    text += "c.jpg,,1,3,,,,,,,,,\n"  # повтор
    text += ",,1,3,,,,,,,,,\n"  # нет файла
    text += "d.jpg,,1,4,,,,,,,,,\n"
    lab, issues = read_labels(write(tmp_path / "x.csv", text), "s")
    assert lab is not None and [p.file for p in lab.photos] == ["d.jpg"]
    assert sorted((i.row, i.severity) for i in issues) == [(r, "error") for r in (2, 3, 4, 5, 6)]
    bad_header = HEADER.replace("focus_missed", "focus_mised") + "\n"
    lab, issues = read_labels(write(tmp_path / "y.csv", bad_header), "s")
    assert lab is None
    assert any("focus_missed" in i.message for i in issues)
    assert any("focus_mised" in i.message for i in issues)


def test_check_warnings_and_completeness() -> None:
    vis = {Defect.SHAKE: Level.VISIBLE}
    lab = labels(
        ("a.jpg", 1, 3, None, ""),  # одиночка с оценкой 3
        ("b.jpg", 2, 2, None, ""),  # серия без лучшего
        ("c.jpg", 2, 3, None, ""),
        ("d.jpg", 3, 1, None, ""),  # брак без причины
        ("e.jpg", 3, 4, vis, ""),  # лучший с видимым дефектом без пояснения
        ("f.jpg", 2, 2, None, ""),  # серия 2 разорвана серией 3
        ("g.jpg", 4, 4, None, ""),
        ("h.jpg", 4, 4, None, ""),
        ("i.jpg", 4, 4, None, ""),  # трое лучших
        ("x.jpg", 5, 4, None, ""),  # не из съёмки
    )
    expected = [f"{c}.jpg" for c in "abcdefghij"]
    issues = check_labels(lab, expected)
    errors = [i.message for i in issues if i.severity == "error"]
    warnings = [i.message for i in issues if i.severity == "warning"]
    assert any("нет в съёмке" in m for m in errors)
    assert any("не размечено кадров: 1 (j.jpg)" in m for m in errors)
    for fragment in (
        "одного кадра",
        "нет лучшего",
        "брак без",
        "единственный кадр",
        "разорвана",
        "лучших кадров 3",
    ):
        assert any(fragment in m for m in warnings), fragment
    clean = labels(
        ("a.jpg", 1, 4, None, ""),
        ("b.jpg", 2, 4, vis, "единственный кадр момента"),
        ("c.jpg", 2, 1, vis, ""),
        ("d.jpg", 3, 1, None, "случайное нажатие"),
    )
    assert check_labels(clean, ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]) == []


def test_agreement_identical_and_known_differences() -> None:
    f = {Defect.FOCUS_MISSED: Level.VISIBLE}
    a = labels(
        ("1.jpg", 1, 4, None, ""),
        ("2.jpg", 1, 3, None, ""),
        ("3.jpg", 1, 1, f, ""),
        ("4.jpg", 2, 4, None, ""),
        ("5.jpg", 2, 2, None, ""),
    )
    same = compare(a, a)
    assert (
        same.series.f1 == 1.0 and same.grade_exact == 1.0 and same.grade_kappa == pytest.approx(1.0)
    )
    assert same.preferences.rate == 1.0 and same.best_agreed == same.best_series == 2
    assert same.groups[1].visible.f1 == 1.0  # фокус
    assert same.groups[0].visible.f1 is None  # смаза нет ни у кого

    b = ShootLabels(
        "s",
        "b",
        (
            PhotoLabel("1.jpg", 1, Grade.SPARE, {}, ""),  # поменялись лучший и запасной
            PhotoLabel("2.jpg", 1, Grade.BEST, {}, ""),
            PhotoLabel(
                "3.jpg", 1, Grade.REJECT, {Defect.FOCUS_SOFT: Level.VISIBLE}, ""
            ),  # тот же класс
            PhotoLabel("4.jpg", 2, Grade.BEST, {}, ""),
            PhotoLabel("5.jpg", 3, Grade.BEST, {}, ""),  # отделён в свою серию
        ),
    )
    r = compare(a, b)
    assert r.series.pairs_reference == 4 and r.series.pairs_common == 3
    assert r.groups[1].visible.f1 == 1.0  # класс «фокус» совпал, хотя колонки разные
    assert r.columns[0].visible.f1 == 0.0  # колонка focus_missed не совпала
    # общие серии: {1,2,3}; пары (1,2) — разные стороны, (1,3) и (2,3) — совпали
    assert (r.preferences.comparable, r.preferences.agreed) == (3, 2)
    assert (r.best_series, r.best_agreed) == (1, 0)
    text = format_report(r, details=True)
    assert "Pairwise F1 = 0,857" in text and "Macro-F1 = 1,000" in text


def test_cli_labels_workflow(
    tmp_path: Path, photo_factory: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    for i, name in enumerate(("astronaut", "coffee", "chelsea")):
        photo_factory(f"{i}.jpg", name, taken=datetime(2026, 10, 6, 12, 0, i))
    lib = tmp_path / "lib.db"
    assert main(["--library", str(lib), "ingest", str(tmp_path / "shoot"), "--shoot", "s1"]) == 0
    out = tmp_path / "labels" / "s1" / "anna.csv"
    assert (
        main(
            [
                "--library",
                str(lib),
                "labels",
                "template",
                "s1",
                "--annotator",
                "anna",
                "-o",
                str(out),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--library",
                str(lib),
                "labels",
                "template",
                "s1",
                "--annotator",
                "anna",
                "-o",
                str(out),
            ]
        )
        == 2
    )
    assert main(["--library", str(lib), "labels", "check", str(out)]) == 1  # пустой шаблон — ошибки
    lines = out.read_text(encoding="utf-8").splitlines()
    filled = [lines[0]]
    for line, (series, grade) in zip(lines[1:], [(1, 4), (1, 3), (2, 4)], strict=True):
        cells = line.split(",")
        cells[2], cells[3] = str(series), str(grade)
        filled.append(",".join(cells))
    out.write_text("\n".join(filled) + "\n", encoding="utf-8")
    second = out.with_name("boris.csv")
    second.write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
    capsys.readouterr()
    assert main(["--library", str(lib), "labels", "check", str(out)]) == 0
    assert "ошибок 0, предупреждений 0" in capsys.readouterr().out
    assert main(["--library", str(lib), "labels", "agree", str(out), str(second)]) == 0
    report = capsys.readouterr().out
    assert "разметчики anna и boris" in report and "Pairwise F1 = 1,000" in report


DOC = Path(__file__).resolve().parents[1] / "docs" / "LABELING.md"


def test_documentation_example_passes_check(tmp_path: Path) -> None:
    """Пример из правил разметки обязан проходить проверку — документ и код не расходятся."""
    text = DOC.read_text(encoding="utf-8")
    block = text.split("Пример:\n\n```\n", 1)[1].split("```", 1)[0]
    lab, issues = read_labels(write(tmp_path / "doc.csv", block), "doc")
    assert issues == [] and lab is not None and len(lab.photos) == 4
    assert check_labels(lab) == []
    assert block.splitlines()[0] == HEADER


def test_documentation_version_matches_code() -> None:
    from photoranker.labels.model import RULES_VERSION

    assert DOC.read_text(encoding="utf-8").startswith(
        f"# Правила разметки\n\nВерсия {RULES_VERSION} "
    )
