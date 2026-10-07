#!/usr/bin/env python3
"""Среда моделей PhotoRanker: venv с ultralytics и torch плюс веса моделей.

Приложение работает на Python 3.14 без torch, а модели считаются в отдельном процессе
этой среды (см. docs/MODELS.md). torch можно не скачивать, а подключить из уже
существующего venv той же версии Python (--torch-from): его site-packages добавляются
файлом .pth после собственных, сам тот venv не меняется.

    python3.12 tools/models_env.py --torch-from ~/Coding/Python/CERBER/.venv
    python3.12 tools/models_env.py --weights yolo26m-seg.pt --weights yolo26m-pose.pt

Повторный запуск ничего не ломает: создаёт только недостающее. Веса скачиваются с
GitHub (ultralytics/assets) — это единственный шаг, которому нужна сеть; при анализе
процесс моделей работает без сети.
"""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
    parser.add_argument(
        "--weights",
        action="append",
        help="файлы весов (по умолчанию yolo26m-seg.pt и yolo26m-pose.pt)",
    )
    parser.add_argument("--models-dir", type=Path, default=default_models_dir())
    parser.add_argument(
        "--skip-install", action="store_true", help="не ставить пакеты, только веса"
    )
    args = parser.parse_args()
    weights = args.weights or ["yolo26m-seg.pt", "yolo26m-pose.pt"]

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
            # transformers — эмбеддер серий (DINOv2); уже подключённый через --torch-from
            # pip видит и не ставит заново
            [str(vpy), "-m", "pip", "install", "--quiet", "ultralytics>=8.4", "transformers>=4.40"],
            check=True,
        )

    args.models_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("YOLO_OFFLINE")}
    env["YOLO_AUTOINSTALL"] = "false"
    for name in weights:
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
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        print(f"{target}  {target.stat().st_size / 2**20:.1f} МБ  sha256 {digest[:16]}…")

    info = run(
        vpy,
        "import torch, ultralytics\n"
        "cuda = torch.cuda.is_available()\n"
        "print(f'torch {torch.__version__}, CUDA {cuda}, ultralytics {ultralytics.__version__}')",
        env={**env, "YOLO_OFFLINE": "1"},
    )
    print(f"готово: {info}")
    default_python = ROOT / ".venv-models" / "bin" / "python"
    if vpy.resolve() != default_python.resolve():
        print(f"укажите приложению: export PHOTORANKER_MODEL_PYTHON={vpy}")


if __name__ == "__main__":
    main()
