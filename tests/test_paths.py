"""Где программа хранит своё (photoranker.paths): сервер, запущенный руками, и сервер
приложения на ПК — в одном каталоге; прежние места Windows не теряются."""

import os
from pathlib import Path

import pytest

from photoranker import cli, paths
from photoranker.geo import default_geo_dir
from photoranker.pipeline.models import default_models_dir
from photoranker.server.config import ServerConfig
from photoranker.web.previews import default_cache_dir


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in (
        "PHOTORANKER_DATA", "PHOTORANKER_LIBRARY", "PHOTORANKER_MODELS_DIR",
        "PHOTORANKER_GEO_DIR", "XDG_DATA_HOME", "XDG_CACHE_HOME",
    ):  # fmt: skip
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # Path.home() в Windows
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    return tmp_path


def everything() -> dict[str, Path]:
    return {
        "library": cli.default_library(),
        "server": ServerConfig().data.root,
        "previews": default_cache_dir(),
        "models": default_models_dir(),
        "geo": default_geo_dir(),
    }


@pytest.mark.skipif(os.name != "nt", reason="место Windows")
def test_windows_keeps_everything_where_the_desktop_app_does(places: Path) -> None:
    """Сервер приложения на ПК держит данные в %LOCALAPPDATA%\\PhotoRanker. Командная строка
    брала ~\\.local\\share\\photoranker, а превью, модели и справочник — ~\\.cache: сервер,
    запущенный руками, не видел съёмок приложения, а превью приложения жили вне его каталога."""
    root = places / "local" / "PhotoRanker"
    assert everything() == {
        "library": root / "library.db",
        "server": root,
        "previews": root / "Cache" / "previews",
        "models": root / "Cache" / "models",
        "geo": root / "Cache" / "geo",
    }


@pytest.mark.skipif(os.name != "nt", reason="место Windows")
def test_windows_reads_the_old_places_until_the_new_ones_exist(places: Path) -> None:
    old_data = places / "home" / ".local" / "share" / "photoranker"
    old_models = places / "home" / ".cache" / "photoranker" / "models"
    old_data.mkdir(parents=True)
    (old_data / "library.db").write_bytes(b"")
    old_models.mkdir(parents=True)
    assert cli.default_library() == old_data / "library.db"  # каталог не потерялся
    assert default_models_dir() == old_models  # скачанные модели — тоже
    root = places / "local" / "PhotoRanker"
    (root / "Cache" / "models").mkdir(parents=True)
    (root / "library.db").write_bytes(b"")
    assert cli.default_library() == root / "library.db"  # новое место есть — оно и главное
    assert default_models_dir() == root / "Cache" / "models"


@pytest.mark.skipif(os.name == "nt", reason="места XDG")
def test_xdg_places_stay_as_they_were(places: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = places / "home"
    assert everything() == {
        "library": home / ".local" / "share" / "photoranker" / "library.db",
        "server": home / ".local" / "share" / "photoranker",
        "previews": home / ".cache" / "photoranker" / "previews",
        "models": home / ".cache" / "photoranker" / "models",
        "geo": home / ".cache" / "photoranker" / "geo",
    }
    monkeypatch.setenv("XDG_DATA_HOME", str(places / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(places / "cache"))
    assert paths.data_dir() == places / "data" / "photoranker"
    assert paths.cache_dir("models") == places / "cache" / "photoranker" / "models"


def test_explicit_places_win(places: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHOTORANKER_DATA", str(places / "d"))
    monkeypatch.setenv("PHOTORANKER_MODELS_DIR", str(places / "m"))
    monkeypatch.setenv("PHOTORANKER_GEO_DIR", str(places / "g"))
    assert cli.default_library() == places / "d" / "library.db"
    assert ServerConfig().data.root == places / "d"
    assert (default_models_dir(), default_geo_dir()) == (places / "m", places / "g")
    monkeypatch.setenv("PHOTORANKER_LIBRARY", str(places / "lib.db"))
    assert cli.default_library() == places / "lib.db"
