"""Своя сборка моделей (assets: fetch-models --own-build): принимается по происхождению —
закреплённые исходные веса и инструменты в метаданных ONNX, — и дальше проверяется по
принятому хэшу, как по закреплённому; fp16 — необязателен."""

import json
from pathlib import Path

import pytest

from photoranker.assets import (
    BUILD_TOOLS,
    DETECTION_ASSETS,
    OWN_BUILDS,
    SEMANTIC_ASSETS,
    Asset,
    AssetError,
    check_own_build,
    fetch,
    is_own_build,
    onnx_metadata,
    optional,
    own_builds,
    required,
    verify,
)

WEIGHTS = "ab" * 32


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _field(number: int, payload: bytes) -> bytes:
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def fake_onnx(path: Path, meta: dict[str, str], body: bytes = b"graph" * 1000) -> Path:
    """Поля ModelProto, по которым читаются метаданные: ir_version, граф (пропускается по
    длине), metadata_props — пары ключ/значение."""
    data = _varint(1 << 3) + _varint(8) + _field(7, body)
    for k, v in meta.items():
        data += _field(14, _field(1, k.encode()) + _field(2, v.encode()))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def build_meta(weights: str = WEIGHTS, **tools: str) -> dict[str, str]:
    return {
        "photoranker.source": f"x.pt sha256 {weights}",
        "photoranker.tools": json.dumps({**BUILD_TOOLS, "torch": "2.6.0+cpu", **tools}),
        "photoranker.precision": "fp32",
    }


ASSET = Asset("m-fp32.onnx", None, "0" * 64, "MIT", "тестовая модель", built_from=WEIGHTS)


def test_metadata_without_onnx_library(tmp_path: Path) -> None:
    meta = {"photoranker.source": "w.pt sha256 12", "кириллица": "да"}
    assert onnx_metadata(fake_onnx(tmp_path / "m.onnx", meta)) == meta
    (tmp_path / "bad.onnx").write_bytes(b"\x0f\x00")  # тип поля 7 — не protobuf ONNX
    with pytest.raises(AssetError, match="не модель ONNX"):
        onnx_metadata(tmp_path / "bad.onnx")


def test_provenance_decides(tmp_path: Path) -> None:
    models = tmp_path / "models"
    good = fake_onnx(tmp_path / "good.onnx", build_meta())
    record = check_own_build(ASSET, good, models)
    assert record["source"] == WEIGHTS and record["torch"] == "2.6.0+cpu"
    with pytest.raises(AssetError, match="не из закреплённых весов"):
        check_own_build(ASSET, fake_onnx(tmp_path / "w.onnx", build_meta("cd" * 32)), models)
    with pytest.raises(AssetError, match="инструменты сборки не те"):
        check_own_build(
            ASSET, fake_onnx(tmp_path / "t.onnx", build_meta(ultralytics="8.3.0")), models
        )
    downloadable = Asset("d.onnx", "https://example.invalid/d.onnx", "0" * 64, "MIT", "—")
    with pytest.raises(AssetError, match="не модель сборки"):
        check_own_build(downloadable, good, models)


def test_fetch_accepts_own_build_only_when_asked(tmp_path: Path) -> None:
    build, models = tmp_path / "build", tmp_path / "models"
    fake_onnx(build / ASSET.name, build_meta())
    with pytest.raises(AssetError, match="--own-build"):
        fetch([ASSET], models, source=build, log=lambda _: None)
    assert not ASSET.path(models).exists() and not (models / OWN_BUILDS).exists()
    log: list[str] = []
    assert fetch([ASSET], models, source=build, own_build=True, log=log.append) == []
    assert any("своя сборка принята" in line for line in log)
    verify(ASSET, models)  # по принятому хэшу
    assert is_own_build(ASSET, models) and set(own_builds(models)) == {ASSET.name}
    ASSET.path(models).write_bytes(b"tampered")  # подмена видна, как у закреплённого
    with pytest.raises(AssetError, match="хэш"):
        verify(ASSET, models)


def test_vocabulary_goes_with_its_model(tmp_path: Path) -> None:
    """Словарь тем (npz) метаданных не несёт: принимается вместе с визуальной моделью тех
    же весов SigLIP 2, уже принятой."""
    vision, vocab = SEMANTIC_ASSETS
    build, models = tmp_path / "build", tmp_path / "models"
    (build / vocab.name).parent.mkdir(parents=True)
    (build / vocab.name).write_bytes(b"npz")
    with pytest.raises(AssetError, match="сначала нужна принятая модель"):
        fetch([vocab], models, source=build, own_build=True, log=lambda _: None)
    assert vision.built_from is not None
    fake_onnx(build / vision.name, build_meta(vision.built_from))
    fetch([vision, vocab], models, source=build, own_build=True, log=lambda _: None)
    verify(vision, models)
    verify(vocab, models)
    assert own_builds(models)[vocab.name]["with"] == vision.name


def test_missing_build_models_do_not_stop_fetch(tmp_path: Path) -> None:
    """Модели сборки без места публикации и без файла в каталоге — в отчёт, не в ошибку:
    остальное ставится."""
    other = Asset("o-fp32.onnx", None, "1" * 64, "MIT", "—", built_from=WEIGHTS)
    build, models = tmp_path / "build", tmp_path / "models"
    fake_onnx(build / ASSET.name, build_meta())
    assert fetch([ASSET, other], models, source=build, own_build=True, log=lambda _: None) == [
        other
    ]
    verify(ASSET, models)


def test_fp16_is_optional() -> None:
    names = {a.name for a in required(DETECTION_ASSETS)}
    assert names == {"yolo26m-seg-fp32.onnx", "yolo26m-pose-fp32.onnx"}
    assert all(optional(a) for a in DETECTION_ASSETS if a.name.endswith("-fp16.onnx"))
    assert all(a.built_from for a in DETECTION_ASSETS)
