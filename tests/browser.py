"""Chrome или Chromium для сценариев браузера (tests/*_e2e.py, tools/check.py --e2e)."""

import os
import shutil
from pathlib import Path

NAMES = ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser", "chrome")


def find_chrome() -> str | None:
    """$PHOTORANKER_CHROME, иначе по PATH, иначе стандартные места Windows и macOS: там Chrome
    в PATH не попадает, и в Windows все сценарии браузера молча пропускались."""
    if env := os.environ.get("PHOTORANKER_CHROME"):
        return env if Path(env).is_file() else None
    for name in NAMES:
        if found := shutil.which(name):
            return found
    places = [
        Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe"
        for var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")
        if (base := os.environ.get(var))
    ]
    places.append(Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"))
    return next((str(p) for p in places if p.is_file()), None)
