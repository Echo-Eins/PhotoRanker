"""Бенчмарк серий (tools/series_bench.py): определения съёмок в bench/series согласованы с
правилами разметки, служебные функции инструмента — без сети."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHOOTS = sorted((ROOT / "bench" / "series").glob("*.json"))


def load_tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "series_bench", ROOT / "tools" / "series_bench.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["series_bench"] = module  # dataclasses ищут модуль по имени
    spec.loader.exec_module(module)
    return module


tool = load_tool()


def test_there_are_labeled_shoots() -> None:
    assert len(SHOOTS) >= 2


@pytest.mark.parametrize("path", SHOOTS, ids=lambda p: p.stem)
def test_shoot_definition_follows_labeling_rules(path: Path) -> None:
    shoot = tool.load_shoot(path)  # заодно: кадры по времени
    data = shoot.data
    assert data["name"] == path.stem
    assert data["author"] and data["license"] and data["labeled"]
    files = [f["file"] for f in shoot.frames]
    assert len(set(files)) == len(files)
    assert not any("(cropped)" in f for f in files)  # производные файлы — не кадры камеры
    labels = shoot.labels()
    # номера по порядку появления: 1, 2, 3…; серия — непрерывный отрезок (правило 1)
    first_seen = list(dict.fromkeys(labels))
    assert first_seen == list(range(1, len(first_seen) + 1))
    runs = [s for k, s in enumerate(labels) if k == 0 or s != labels[k - 1]]
    assert len(runs) == len(set(runs)), "серия разорвана другими кадрами"
    for d in data["disputed"]:
        assert d["why"] and all(1 <= s <= max(labels) for s in d["series"])


def test_exif_time_with_subseconds() -> None:
    md = [{"name": "DateTimeOriginal", "value": "2017:05:14 14:44:27"}]
    assert tool.exif_time(md) == "2017-05-14T14:44:27"
    sub = [*md, {"name": "SubSecTimeOriginal", "value": "52"}]
    assert tool.exif_time(sub) == "2017-05-14T14:44:27.52"
    assert tool.seconds("2017-05-14T14:44:27.52") - tool.seconds(
        "2017-05-14T14:44:27"
    ) == pytest.approx(0.52)
    assert tool.exif_time([{"name": "DateTimeOriginal", "value": "0000:00:00 00:00:00"}]) is None
    assert tool.exif_time(None) is None


def test_shoot_file_round_trip(tmp_path: Path) -> None:
    data = {
        "name": "x",
        "disputed": [{"series": [1, 2], "why": "спорно"}],
        "frames": [{"file": "a.jpg", "time": "2017-05-14T14:44:27.52", "series": 1}],
    }
    path = tmp_path / "x.json"
    tool.write_shoot(path, data)
    assert json.loads(path.read_text(encoding="utf-8")) == data
    assert path.read_text(encoding="utf-8").count("\n") == 9  # кадр и спорное место — по строке


def test_get_retries_broken_transfer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Обрыв посреди передачи (IncompleteRead) — повтор, а не падение загрузки."""
    import http.client

    calls = []

    class Body:
        def __enter__(self) -> Body:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def read(self) -> bytes:
            calls.append(1)
            if len(calls) == 1:
                raise http.client.IncompleteRead(b"part", 10)
            return b"ok"

    monkeypatch.setattr(tool.urllib.request, "urlopen", lambda *a, **k: Body())
    monkeypatch.setattr(tool.time, "sleep", lambda s: None)
    assert tool.get("https://example.invalid/x") == b"ok" and len(calls) == 2
