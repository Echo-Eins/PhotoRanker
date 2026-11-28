"""Наложения на экранах (tests/web/e2e_layout.mjs): каждый экран на четырёх ширинах окна — от
ПК до телефона — и на обоих языках. Кнопки и поля не накрывают друг друга, текст не вылезает
из рамки и не обрезан без многоточия, у страницы нет горизонтальной прокрутки.

Медленный: `pytest -m slow tests/test_ui_layout.py`. Снимки экранов — в папку из
$PHOTORANKER_E2E_SHOT, если она задана."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.test_atlas_e2e import served
from tests.test_web_e2e import CHROME, NODE

pytestmark = pytest.mark.slow

SCRIPT = Path(__file__).parent / "web" / "e2e_layout.mjs"


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_no_overlaps_on_any_screen(tmp_path: Path) -> None:
    shots = os.environ.get("PHOTORANKER_E2E_SHOT", "")
    if shots:
        Path(shots).mkdir(parents=True, exist_ok=True)
    with served(tmp_path) as env:
        assert NODE is not None
        run = subprocess.run(
            [NODE, str(SCRIPT), str(env.debug_port), f"http://127.0.0.1:{env.port}",
             str(env.shoot.id), shots],
            capture_output=True, encoding="utf-8", timeout=900, check=False,
        )  # fmt: skip
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    report = json.loads(run.stdout.strip().splitlines()[-1])
    (tmp_path / "layout-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    issues = report["issues"]
    lines = [
        f"{i['screen']} {i['lang']} {i['width']}: {i['kind']} {i.get('what', '')} {i.get('px', '')}"
        f" — {i.get('at', '')}"
        for i in issues
    ]
    assert not issues, f"{len(issues)} наложений:\n" + "\n".join(lines[:80])
    assert report["errors"] == [], report["errors"]


CONNECTIONS = Path(__file__).parent / "web" / "e2e_connections.mjs"


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_connections_do_not_leak_across_page_loads(tmp_path: Path) -> None:
    """12 полных переходов — и сервер по-прежнему отвечает странице за 3 с: поток событий
    страницы, ушедшей в кэш «назад», отпускает соединение (у адреса их не больше 6)."""
    with served(tmp_path) as env:
        assert NODE is not None
        run = subprocess.run(
            [NODE, str(CONNECTIONS), str(env.debug_port), f"http://127.0.0.1:{env.port}",
             str(env.shoot.id)],
            capture_output=True, encoding="utf-8", timeout=300, check=False,
        )  # fmt: skip
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out == {"loads": 12, "slow": []}, out
