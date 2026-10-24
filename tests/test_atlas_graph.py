"""Раскладка графа Атласа (docs/ATLAS.md, раздел 5) — проверки на Node:
tests/web/graphlayout_test.mjs (без наложений, детерминированность, узлы не пересекаются,
кадры без сгустка — у ближайшего, подписи — над своими кадрами)."""

import subprocess
from pathlib import Path

import pytest

from tests.test_web_e2e import NODE

SCRIPT = Path(__file__).parent / "web" / "graphlayout_test.mjs"


@pytest.mark.skipif(NODE is None, reason="нужен Node.js")
def test_graph_layout() -> None:
    assert NODE is not None
    run = subprocess.run(
        [NODE, "--test", "--test-reporter=tap", str(SCRIPT)],
        capture_output=True,
        encoding="utf-8",
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-2000:]
    assert "# fail 0" in run.stdout
