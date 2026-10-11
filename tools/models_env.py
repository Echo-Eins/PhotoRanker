#!/usr/bin/env python3
"""Среда сборки моделей PhotoRanker: venv с torch, ultralytics, transformers и onnx плюс
исходные веса — для tools/export_onnx.py.

Приложение исполняет модели через ONNX Runtime и этой среды не требует (docs/MODELS.md);
она нужна только тому, кто собирает файлы ONNX. Версии инструментов закреплены точно: от
них зависят байты сборки, а хэши сборки закреплены в photoranker/assets.py. Исходные веса
сверяются с закреплёнными sha256. torch можно не скачивать, а подключить из уже
существующего venv той же версии Python (--torch-from): его site-packages добавляются
файлом .pth после собственных, сам тот venv не меняется.

    python3.12 tools/models_env.py --torch-from ~/Coding/Python/CERBER/.venv

Повторный запуск ничего не ломает: создаёт только недостающее. Сеть нужна, чтобы поставить
пакеты и скачать веса (GitHub ultralytics/assets, Hugging Face).
"""

import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Версии, которыми собраны закреплённые файлы ONNX (photoranker/assets.py). Другая версия —
# другие байты сборки (ultralytics 8.4 к тому же меняет умолчания экспорта и предсказания).
PACKAGES = ("ultralytics==8.4.174", "transformers==4.57.6", "onnx==1.23.2", "onnxslim==0.1.98")
YOLO_WEIGHTS = {
    "yolo26m-seg.pt": "16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5",
    "yolo26m-pose.pt": "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4",
}
_DINOV2 = (
    "https://huggingface.co/facebook/dinov2-base/resolve/f9e44c814b77203eaa57a6bdbbd535f21ede1415"
)
DINOV2_FILES = {  # папка dinov2-base в каталоге весов
    "config.json": "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
    "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
    "model.safetensors": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
}


_SIGLIP2 = (
    "https://huggingface.co/google/siglip2-base-patch16-256/resolve/"
    "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
)
SIGLIP2_FILES = {  # папка siglip2-base-patch16-256 в каталоге весов
    "config.json": "7b5aedcb8893e31376e129c1ffd7a5392f1a806dbc793ce53eda220c2ec59edf",
    "preprocessor_config.json": "d14ba2ee3fd816f3de8abaddc31953565128eaf37c73ad4bed32101a98465aff",
    "special_tokens_map.json": "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351",
    "tokenizer_config.json": "14afe629fe4959b9e0d51e1852b8d9f7ad074f90a1a7125a4fcdd17f06e78fc8",
    "tokenizer.json": "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    "tokenizer.model": "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2",
    "model.safetensors": "6125cacc01fa93bdc98a0c5101cefcd69b2ed1f8ab4f38d86f4ad5984f5dc863",
}


# Restormer (MIT, swz30/Restormer, релиз v1.0): восстановление резкости и шума — папка
# restormer в каталоге весов; архитектура — tools/restormer_arch.py
_RESTORMER = "https://github.com/swz30/Restormer/releases/download/v1.0"
RESTORMER_FILES = {
    "motion_deblurring.pth": "194e38fb5b607c9dc5a5b3e08e65b2e79ee2bf0ef5048e0612f6b2ff2f79da31",
    "single_image_defocus_deblurring.pth": (
        "7dce451f33f8f5e0faf7c4e3996e5dcc1bd425ecd1ada99b0f9750e490fd4c9e"
    ),
    "real_denoising.pth": "4cae18bed8a291b9a5deeeab48756bbe6f61fcf7f31a4cca0969b24608601387",
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_dinov2(models_dir: Path) -> None:
    target = models_dir / "dinov2-base"
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in DINOV2_FILES.items():
        path = target / name
        if not path.is_file() or sha256_of(path) != digest:
            print(f"скачиваю dinov2-base/{name}")
            part = path.with_name(name + ".part")
            urllib.request.urlretrieve(f"{_DINOV2}/{name}", part)
            if sha256_of(part) != digest:
                part.unlink()
                raise SystemExit(f"dinov2-base/{name}: хэш не совпал с закреплённым")
            part.replace(path)


def fetch_siglip2(models_dir: Path) -> None:
    target = models_dir / "siglip2-base-patch16-256"
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in SIGLIP2_FILES.items():
        path = target / name
        if not path.is_file() or sha256_of(path) != digest:
            print(f"скачиваю siglip2-base-patch16-256/{name}")
            part = path.with_name(name + ".part")
            urllib.request.urlretrieve(f"{_SIGLIP2}/{name}", part)
            if sha256_of(part) != digest:
                part.unlink()
                raise SystemExit(f"siglip2-base-patch16-256/{name}: хэш не совпал с закреплённым")
            part.replace(path)


def fetch_restormer(models_dir: Path) -> None:
    target = models_dir / "restormer"
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in RESTORMER_FILES.items():
        path = target / name
        if not path.is_file() or sha256_of(path) != digest:
            print(f"скачиваю restormer/{name}")
            part = path.with_name(name + ".part")
            urllib.request.urlretrieve(f"{_RESTORMER}/{name}", part)
            if sha256_of(part) != digest:
                part.unlink()
                raise SystemExit(f"restormer/{name}: хэш не совпал с закреплённым")
            part.replace(path)


def default_models_dir() -> Path:
    if env := os.environ.get("PHOTORANKER_MODELS_DIR"):
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "photoranker" / "models"


def run(python: Path, code: str, *args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        [str(python), "-c", code, *args], capture_output=True, text=True, env=env, check=False
    )
    if result.returncode != 0:
        raise SystemExit(f"ошибка в {python}:\n{result.stderr.strip()[-2000:]}")
    return result.stdout.strip()


def venv_python(venv_dir: Path) -> Path:
    return venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv-models")
    parser.add_argument(
        "--python", type=Path, default=Path(sys.executable), help="для создания venv"
    )
    parser.add_argument(
        "--torch-from", type=Path, help="venv, откуда взять torch (та же версия Python)"
    )
    parser.add_argument("--models-dir", type=Path, default=default_models_dir())
    parser.add_argument(
        "--skip-install", action="store_true", help="не ставить пакеты, только веса"
    )
    args = parser.parse_args()

    vpy = venv_python(args.venv)
    if not vpy.exists():
        print(f"создаю {args.venv} на {args.python}")
        subprocess.run([str(args.python), "-m", "venv", str(args.venv)], check=True)
    own_sp = Path(run(vpy, "import sysconfig; print(sysconfig.get_paths()['purelib'])"))
    own_version = run(vpy, "import sys; print('%d.%d' % sys.version_info[:2])")

    if args.torch_from:
        their = venv_python(args.torch_from)
        their_version = run(their, "import sys; print('%d.%d' % sys.version_info[:2])")
        if their_version != own_version:
            raise SystemExit(
                f"torch собран под Python {their_version}, а среда моделей — {own_version}: "
                f"создайте её тем же интерпретатором (--python)"
            )
        their_sp = run(their, "import sysconfig; print(sysconfig.get_paths()['purelib'])")
        (own_sp / "torch-from.pth").write_text(their_sp + "\n", encoding="utf-8")
        print(f"torch подключён из {their_sp}")

    probe = run(vpy, "import importlib.util as u; print(bool(u.find_spec('torch')))")
    if probe != "True":
        raise SystemExit(
            "в среде моделей нет torch: подключите существующий (--torch-from ПУТЬ_К_VENV) или "
            f"поставьте сами: {vpy} -m pip install torch torchvision (около 3 ГБ)"
        )
    if not args.skip_install:
        subprocess.run(
            # уже подключённое через --torch-from pip видит и не ставит заново
            [str(vpy), "-m", "pip", "install", "--quiet", *PACKAGES],
            check=True,
        )

    args.models_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("YOLO_OFFLINE")}
    env["YOLO_AUTOINSTALL"] = "false"
    for name, expected in YOLO_WEIGHTS.items():
        target = args.models_dir / name
        if not target.exists():
            print(f"скачиваю {name} → {target}")
            run(
                vpy,
                "import sys; from ultralytics.utils.downloads import attempt_download_asset; "
                "print(attempt_download_asset(sys.argv[1]))",
                str(target),
                env=env,
            )
        if not target.exists():
            raise SystemExit(f"{name} не скачался в {target}")
        if sha256_of(target) != expected:
            raise SystemExit(f"{target}: хэш не совпал с закреплённым (другая версия весов)")
        print(f"{target}  {target.stat().st_size / 2**20:.1f} МБ  sha256 {expected[:16]}…")
    fetch_dinov2(args.models_dir)
    fetch_siglip2(args.models_dir)
    fetch_restormer(args.models_dir)

    info = run(
        vpy,
        "import torch, ultralytics\n"
        "cuda = torch.cuda.is_available()\n"
        "print(f'torch {torch.__version__}, CUDA {cuda}, ultralytics {ultralytics.__version__}')",
        env={**env, "YOLO_OFFLINE": "1"},
    )
    print(f"готово: {info}; сборка — {vpy} tools/export_onnx.py --out КАТАЛОГ")


if __name__ == "__main__":
    main()
