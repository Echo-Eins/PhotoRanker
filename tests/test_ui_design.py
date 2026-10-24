"""Действия новой оболочки в браузере, включая реальные размеры и указатель."""

import subprocess
from pathlib import Path

import pytest

from tests.test_atlas_e2e import served
from tests.test_web_e2e import CHROME, NODE

pytestmark = pytest.mark.slow


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_design_workflows(tmp_path: Path) -> None:
    with served(tmp_path) as env:
        assert NODE is not None
        run = subprocess.run(
            [
                NODE,
                str(Path(__file__).parent / "web/e2e_design.mjs"),
                str(env.debug_port),
                f"http://127.0.0.1:{env.port}/",
                str(env.shoot.id),
                str(tmp_path / "screens"),
            ],
            capture_output=True,
            encoding="utf-8",
            timeout=180,
            check=False,
        )
        assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.skipif(CHROME is None or NODE is None, reason="нужны Chrome и Node.js")
def test_atlas_interactions(tmp_path: Path) -> None:
    with served(tmp_path) as env:
        assert NODE is not None
        run = subprocess.run(
            [
                NODE,
                str(Path(__file__).parent / "web/e2e_atlas_interaction.mjs"),
                str(env.debug_port),
                f"http://127.0.0.1:{env.port}/",
                str(env.shoot.id),
                str(tmp_path / "screens"),
            ],
            capture_output=True,
            encoding="utf-8",
            timeout=180,
            check=False,
        )
        assert run.returncode == 0, run.stdout + run.stderr
