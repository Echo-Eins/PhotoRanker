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
# OSEDiff: diffusers — и при работе (процесс моделей в этой среде), peft, timm, loralib — только
# сборка (tools/export_osediff.py). Ставятся без зависимостей: diffusers новее 0.35 требует
# huggingface_hub ≥ 1.32, а transformers 4.57 — < 1.0
OSEDIFF_PACKAGES = (
    "diffusers==0.35.2",
    "peft==0.21.2",
    "accelerate==1.15.0",
    "timm==1.0.30",
    "loralib==0.1.2",
)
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


# OSEDiff (Apache-2.0) поверх Stable Diffusion 2.1 base и подсказки DAPE (RAM Swin-L): исходники
# для tools/export_osediff.py — папка osediff-src. SD 2.1 base — зеркало Manojb (репозиторий
# stabilityai закрыт); хэш его v2-1_512-ema-pruned.ckpt (88ecb782…) совпадает с официальным.
_SD21 = (
    "https://huggingface.co/Manojb/stable-diffusion-2-1-base/resolve/"
    "0094d483a120f3f33dafbd187ea4aa60d10de75c"
)
_RAM = (
    "https://huggingface.co/xinyu1205/recognize_anything_model/resolve/"
    "ebc52dc741e86466202a5ab8ab22eae6e7d48bf1"
)
_BERT = (
    "https://huggingface.co/google-bert/bert-base-uncased/resolve/"
    "86b5e0934494bd15c9632b12f734a8a67f723594"
)
_OSEDIFF = (
    "https://raw.githubusercontent.com/cswry/OSEDiff/"
    "cdd3b7b04850fa9bb7faf8f2187edd279cc96507/preset/models"
)
# путь в osediff-src → адрес; sha256 — OSEDIFF_PINS
OSEDIFF_FILES = {
    "sd21/model_index.json": f"{_SD21}/model_index.json",
    "sd21/scheduler/scheduler_config.json": f"{_SD21}/scheduler/scheduler_config.json",
    "sd21/text_encoder/config.json": f"{_SD21}/text_encoder/config.json",
    "sd21/text_encoder/model.fp16.safetensors": f"{_SD21}/text_encoder/model.fp16.safetensors",
    "sd21/tokenizer/merges.txt": f"{_SD21}/tokenizer/merges.txt",
    "sd21/tokenizer/special_tokens_map.json": f"{_SD21}/tokenizer/special_tokens_map.json",
    "sd21/tokenizer/tokenizer_config.json": f"{_SD21}/tokenizer/tokenizer_config.json",
    "sd21/tokenizer/vocab.json": f"{_SD21}/tokenizer/vocab.json",
    "sd21/unet/config.json": f"{_SD21}/unet/config.json",
    "sd21/unet/diffusion_pytorch_model.safetensors": f"{_SD21}/unet/diffusion_pytorch_model.safetensors",
    "sd21/vae/config.json": f"{_SD21}/vae/config.json",
    "sd21/vae/diffusion_pytorch_model.safetensors": f"{_SD21}/vae/diffusion_pytorch_model.safetensors",
    "osediff/osediff.pkl": f"{_OSEDIFF}/osediff.pkl",
    "osediff/DAPE.pth": f"{_OSEDIFF}/DAPE.pth",
    "ram/ram_swin_large_14m.pth": f"{_RAM}/ram_swin_large_14m.pth",
    "bert/vocab.txt": f"{_BERT}/vocab.txt",
    "bert/tokenizer_config.json": f"{_BERT}/tokenizer_config.json",
    "bert/config.json": f"{_BERT}/config.json",
}
OSEDIFF_PINS = {  # sha256 по путям OSEDIFF_FILES
    "sd21/text_encoder/model.fp16.safetensors": (
        "681c555376658c81dc273f2d737a2aeb23ddb6d1d8e5b3a7064636d359a22668"
    ),
    "sd21/unet/diffusion_pytorch_model.safetensors": (
        "6dfae3e5f7d459b50f4b0850ead945972c75bb0e1897628933e169eb43974214"
    ),
    "sd21/vae/diffusion_pytorch_model.safetensors": (
        "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815"
    ),
    "ram/ram_swin_large_14m.pth": (
        "15c729c793af28b9d107c69f85836a1356d76ea830d4714699fb62e55fcc08ed"
    ),
    "sd21/model_index.json": "518553e098fdaa4153d9a92139e344e44f53bb329c22f383293e3099c4f1bad2",
    "sd21/scheduler/scheduler_config.json": (
        "11ac5627d7df0fa344b875c4b5722b1767a8a2aa1684c2cf8b4d614300127234"
    ),
    "sd21/text_encoder/config.json": (
        "7e33bfc475f6cf76e69b28b101993ca834d1f22ff4d35caefde32d63d4f42fba"
    ),
    "sd21/tokenizer/merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "sd21/tokenizer/special_tokens_map.json": (
        "f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6"
    ),
    "sd21/tokenizer/tokenizer_config.json": (
        "d562b18a0c6d32a168fce3d7a342fce64579ebacffb98fb71b0affc494fc32d8"
    ),
    "sd21/tokenizer/vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    "sd21/unet/config.json": "ce0c6d379e3b1d3e1f79338de70c80a1e36f17a6372439a8249b6fb0dfa1b608",
    "sd21/vae/config.json": "424117cb534ce03497c41305ed868980123917b2b6abba4bbaa615e968772903",
    "osediff/osediff.pkl": "94821389ce33e2bd314e6e782547b26fcff248715993ad9c754c06f7e6c27804",
    "osediff/DAPE.pth": "a7028be2edcbe9ab0bd1c4ab6f2a2a86f4b44d32261a4faa50ae10fdd9b2feba",
    "bert/vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "bert/tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "bert/config.json": "7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20",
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


def fetch_osediff(models_dir: Path) -> None:
    """Исходники OSEDiff (около 10 ГБ; повтор — только недостающее и несовпавшее)."""
    target = models_dir / "osediff-src"
    for rel, url in OSEDIFF_FILES.items():
        path = target / rel
        digest = OSEDIFF_PINS.get(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and (digest is None or sha256_of(path) == digest):
            continue
        print(f"скачиваю osediff-src/{rel}")
        part = path.with_name(path.name + ".part")
        for attempt in range(4):  # у Hugging Face бывают обрывы соединения
            try:
                urllib.request.urlretrieve(url, part)
                break
            except OSError:
                if attempt == 3:
                    raise
        if digest is not None and sha256_of(part) != digest:
            part.unlink()
            raise SystemExit(f"osediff-src/{rel}: хэш не совпал с закреплённым")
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
        subprocess.run(
            [str(vpy), "-m", "pip", "install", "--quiet", "--no-deps", *OSEDIFF_PACKAGES],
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
    fetch_osediff(args.models_dir)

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
