"""Публикация моделей сборки (tools/publish_models.py): план по каталогу и запись ссылок и
хэшей в assets.py — без сети и без gh."""

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from photoranker.assets import DETECTION_ASSETS, SEMANTIC_ASSETS
from tests.test_own_build import build_meta, fake_onnx

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def tool() -> Any:
    spec = importlib.util.spec_from_file_location(
        "publish_models", ROOT / "tools/publish_models.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["publish_models"] = module
    spec.loader.exec_module(module)
    return module


def test_plan_sorts_build_files(tool: Any, tmp_path: Path) -> None:
    seg = next(a for a in DETECTION_ASSETS if a.name == "yolo26m-seg-fp32.onnx")
    vision, vocab = SEMANTIC_ASSETS
    assert seg.built_from and vision.built_from
    fake_onnx(tmp_path / seg.name, build_meta(seg.built_from))  # своя сборка
    fake_onnx(tmp_path / vision.name, build_meta("cd" * 32))  # не из закреплённых весов
    (tmp_path / vocab.name).write_bytes(b"npz")  # пара модели, которая не годится
    status = {i.asset.name: i.status for i in tool.plan(tmp_path)}
    assert status[seg.name] == "own"
    assert status[vision.name] == "foreign" and status[vocab.name] == "foreign"
    assert status["dinov2-base-fp32.onnx"] == "absent"


def test_rewrite_sets_release_and_repins(tool: Any) -> None:
    text = (ROOT / "src/photoranker/assets.py").read_text(encoding="utf-8")
    seg = next(a for a in DETECTION_ASSETS if a.name == "yolo26m-seg-fp32.onnx")
    out = tool.rewrite_assets(
        text, "https://github.com/o/r/releases/download/t", {seg.name}, {seg.sha256: "e" * 64}
    )
    assert '_RELEASE: str | None = "https://github.com/o/r/releases/download/t"' in out
    assert '_PUBLISHED: frozenset[str] = frozenset({"yolo26m-seg-fp32.onnx"})' in out
    assert seg.sha256 not in out and "e" * 64 in out
    with pytest.raises(SystemExit, match="не один"):
        tool.rewrite_assets(text, "u", set(), {"0" * 64: "1" * 64})
