"""Флешка и карта exFAT (Ф3; docs/DESKTOP.md, разделы 4, 6 и 13): образ exFAT монтируется
через udisks (без root), ядро приложения раскладывает на него — жёстких ссылок нет, поэтому
копии с предупреждением; отмена — бит в бит; том с DCIM узнаётся как карта с постоянным id.

Медленная: `pytest -m slow tests/test_desktop_exfat.py` (образ делает контейнер сборки).
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
IMAGE = "photoranker-desktop-build:1"


def ready() -> bool:
    if not (shutil.which("docker") and shutil.which("udisksctl") and shutil.which("cargo")):
        return False
    return (
        subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0
    )


def udisks(*args: str) -> str:
    r = subprocess.run(
        ["udisksctl", *args, "--no-user-interaction"], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.slow
@pytest.mark.skipif(not ready(), reason="нужны Docker с образом сборки, udisksctl и cargo")
def test_exfat_flash_and_card(tmp_path: Path) -> None:
    img = tmp_path / "flash.img"
    with img.open("wb") as f:
        f.truncate(256 << 20)
    r = subprocess.run(
        ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{tmp_path}:/w",
         IMAGE, "mkfs.exfat", "-L", "PR_FLASH", "/w/flash.img"],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    loop = re.search(r"as (/dev/loop\d+)", udisks("loop-setup", "-f", str(img)))
    assert loop, "loop-setup"
    dev = loop.group(1)
    try:
        mounted = re.search(r"at (.+?)\.?$", udisks("mount", "-b", dev).strip())
        assert mounted
        mount = Path(mounted.group(1))
        try:
            (mount / "DCIM" / "100CANON").mkdir(parents=True)
            env = {
                **os.environ,
                "PHOTORANKER_TEST_FLASH": str(mount),
                "PHOTORANKER_TEST_CARD": str(mount),
                "CARGO_BUILD_JOBS": "4",
            }
            tests = ["flash_drive_without_links", "mounted_card_is_found"]
            cmd = ["nice", "cargo", "test", "-q", "-p", "photoranker-desktop", "--lib"]
            t = subprocess.run(
                [*cmd, "--", "--ignored", *tests],
                cwd=ROOT / "desktop",
                env=env,
                capture_output=True,
                text=True,
                timeout=1800,
            )
            assert t.returncode == 0, t.stdout[-4000:] + t.stderr[-4000:]
            assert "2 passed" in t.stdout, t.stdout[-2000:]
            shutil.rmtree(mount / "DCIM")
        finally:
            udisks("unmount", "-b", dev)
    finally:
        udisks("loop-delete", "-b", dev)
