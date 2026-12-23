#!/usr/bin/env python3
"""Сборка самостоятельного приложения PhotoRanker для Windows (docs/DESKTOP.md, раздел 14).

Приложение на ПК для Windows несёт свой сервер: Python 3.14 (embeddable с python.org), колёса
зависимостей под win_amd64, пакеты photoranker и photoranker_models, модели ONNX и справочник
мест. Окно поднимает этот сервер само и подключается к нему как к «этому компьютеру».
Нейросети в основной установке — ONNX Runtime с DirectML (любая видеокарта под Windows без
доустановки). Тяжёлое — компонентами, которые ставит само приложение (экран «Компоненты»):

- CUDA — onnxruntime-gpu с библиотеками nvidia-* для NVIDIA (быстрее DirectML); колёса
  скачиваются с PyPI по закреплённым здесь адресам и sha256;
- OSEDiff («Улучшить детали», docs/RESTORE.md) — пакет-файл: Python 3.12 + torch + готовая
  модель (`osediff-pack`), ставится из файла без интернета.

Всё закрепляется заранее (`lock` → desktop/windows/lock.json: адреса, sha256 и размеры
каждого файла) и при сборке сверяется; без сети собирается из кэша
(~/.cache/photoranker/desktop/windows).

    .venv/bin/python tools/windows_bundle.py lock          # закрепить версии (сеть)
    .venv/bin/python tools/windows_bundle.py lock --only osediff  # только компонент OSEDiff
    .venv/bin/python tools/windows_bundle.py runtime       # среда → target-docker/windows-runtime
    .venv/bin/python tools/windows_bundle.py osediff-pack  # пакет компонента OSEDiff (~7 ГБ)
    desktop/build.sh windows                               # установщик NSIS с этой средой

Среда сервера собирается кросс-платформенно: pip ставит колёса win_amd64 в каталог
(`--target --platform`), .pyc компилируются Python хоста той же версии 3.14 — формат .pyc
от системы не зависит, а «магия» версии сверяется со встроенной стандартной библиотекой.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

LOCK = REPO / "desktop" / "windows" / "lock.json"
STAGE = REPO / "desktop" / "target-docker" / "windows-runtime"
CACHE = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    / "photoranker"
    / ("desktop/windows")
)

PYTHON_VERSION = "3.14.8"  # embeddable; минорная версия — как у Python хоста (.pyc)
OSEDIFF_PYTHON_VERSION = "3.12.10"  # последняя 3.12 с embeddable
PYPI = "https://pypi.org/simple"
# CUDA 12.8: первая сборка torch с ядрами для RTX 50xx (Blackwell, sm_120); драйвер ≥ 570
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
# Распространяемый пакет Visual C++ 2015–2022: msvcp140.dll для ONNX Runtime, OpenCV и torch
# (в embeddable Python — только vcruntime140). Адрес Microsoft не закреплён за версией —
# закрепляется хэш скачанного при lock файла.
VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"

# Колёса компонента CUDA ставятся в свой каталог, который в sys.path идёт раньше основного:
# onnxruntime-gpu заслоняет onnxruntime-directml (одно имя модуля), остальное — общее.
CUDA_REQUIREMENTS = ["onnxruntime-gpu[cuda,cudnn]==1.31.0"]
OSEDIFF_REQUIREMENTS = [
    # как .venv-models на Linux (tools/models_env.py), где OSEDiff собрана и проверена, но torch
    # 2.7: в 2.6 нет ядер для RTX 50xx — видит видеокарту и падает на первой операции
    "torch==2.7.1+cu128",
    "diffusers==0.35.2",
    "transformers==4.57.6",
    "tokenizers==0.22.2",
    "huggingface_hub==0.36.2",
    "safetensors==0.7.0",
    "numpy==2.5.3",
    "pillow==12.0.0",
]


def runtime_requirements() -> list[str]:
    """Зависимости сервера из pyproject.toml и ONNX Runtime с DirectML."""
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return [*project["dependencies"], *project["optional-dependencies"]["directml"]]


# ---- закрепление ----


def resolve(
    requirements: list[str], python: str, *, index: str = PYPI, extra: str | None = None
) -> list[dict[str, Any]]:
    """Колёса win_amd64 для Python python (3.14, 3.12). Состав разрешает uv для Windows:
    pip с --platform вычисляет маркеры зависимостей по хосту и потерял бы зависимости только
    для Windows (colorama у click) и потребовал бы только линуксовые (nvidia-nccl у torch).
    Затем pip без разрешения зависимостей находит под каждую закреплённую версию колесо
    win_amd64 — адрес и sha256 из его отчёта, размер — по заголовку ответа сервера."""
    uv = Path(sys.executable).with_name("uv")
    indexes = ["--index-url", index, *(["--extra-index-url", extra] if extra else [])]
    compiled = subprocess.run(
        [
            str(uv), "pip", "compile", "-", "--quiet", "--no-header", "--no-annotate",
            "--python-platform", "x86_64-pc-windows-msvc", "--python-version", python,
            "--only-binary", ":all:", "--index-strategy", "unsafe-best-match", *indexes,
        ],
        input="\n".join(requirements),
        capture_output=True,
        text=True,
        check=True,
    ).stdout  # fmt: skip
    pins = [line.strip() for line in compiled.splitlines() if "==" in line]
    tag = python.replace(".", "")
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        command = [
            sys.executable, "-m", "pip", "install", "--quiet", "--dry-run", "--ignore-installed",
            "--no-deps", "--only-binary=:all:", "--platform", "win_amd64",
            "--python-version", python, "--implementation", "cp", "--abi", f"cp{tag}",
            "--abi", "abi3", "--abi", "none", "--target", str(Path(tmp) / "target"),
            "--report", str(report), *indexes, *pins,
        ]  # fmt: skip
        subprocess.run(command, check=True)
        data = json.loads(report.read_text(encoding="utf-8"))
    wheels = []
    for item in data["install"]:
        info = item["download_info"]
        archive = info.get("archive_info", {})
        digest = archive.get("hashes", {}).get("sha256") or archive.get("hash", "").split("=")[-1]
        if not digest:
            raise SystemExit(f"{item['metadata']['name']}: pip не дал sha256")
        wheels.append(
            {
                "name": item["metadata"]["name"],
                "version": item["metadata"]["version"],
                "url": info["url"],
                "sha256": digest,
                "size": content_length(info["url"]),
            }
        )
    if len(wheels) != len(pins):
        raise SystemExit(f"колёс {len(wheels)} на {len(pins)} закреплённых версий")
    return sorted(wheels, key=lambda w: w["name"].lower())


def retrying[T](what: str, call: Callable[[], T], attempts: int = 5) -> T:
    """Сетевой вызов с повторами: у CDN бывают обрывы и «сеть недоступна» на миг."""
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404):
                raise
            if attempt == attempts:
                raise
            print(f"{what}: {e} — повтор {attempt}", flush=True)
            time.sleep(2 * attempt)
    raise AssertionError("недостижимо")


def content_length(url: str) -> int:
    """Размер файла: HEAD, а где он запрещён (часть CDN) — GET первого байта (Content-Range)."""
    headers = {"User-Agent": "photoranker-build"}

    def head() -> int:
        request = urllib.request.Request(url, method="HEAD", headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            return int(response.headers["Content-Length"])

    def first_byte() -> int:
        request = urllib.request.Request(url, headers={**headers, "Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return int(response.headers["Content-Range"].rsplit("/", 1)[-1])

    try:
        return retrying(url, head)
    except urllib.error.HTTPError:
        return retrying(url, first_byte)


def embeddable(version: str) -> dict[str, Any]:
    url = f"https://www.python.org/ftp/python/{version}/python-{version}-embed-amd64.zip"
    path = download(url, None)
    return {"version": version, "url": url, "sha256": sha256_of(path), "size": path.stat().st_size}


def cmd_lock(args: argparse.Namespace) -> None:
    if args.only == "osediff":
        # только компонент «Улучшить детали»: основная среда и CUDA остаются как закреплены
        current = lock()
        if current["osediff"]["python"]["version"] != OSEDIFF_PYTHON_VERSION:
            current["osediff"]["python"] = embeddable(OSEDIFF_PYTHON_VERSION)
        current["osediff"]["wheels"] = resolve(
            OSEDIFF_REQUIREMENTS, "3.12", index=TORCH_INDEX, extra=PYPI
        )
        write_lock(current)
        return
    vc = download(VC_REDIST_URL, None, name="vc_redist.x64.exe", fresh=True)
    pins = {
        "comment": "tools/windows_bundle.py lock — не править руками",
        "python": embeddable(PYTHON_VERSION),
        "runtime": resolve(runtime_requirements(), "3.14"),
        "cuda": [],
        "osediff": {
            "python": embeddable(OSEDIFF_PYTHON_VERSION),
            "wheels": resolve(OSEDIFF_REQUIREMENTS, "3.12", index=TORCH_INDEX, extra=PYPI),
        },
        "vc_redist": {
            "url": VC_REDIST_URL,
            "sha256": sha256_of(vc),
            "size": vc.stat().st_size,
            "version": vc_redist_version(vc),
        },
    }
    # CUDA: только то, чего нет в основной среде; общие зависимости — ровно тех же версий
    base = {w["name"].lower(): w["version"] for w in pins["runtime"]}
    for w in resolve(CUDA_REQUIREMENTS, "3.14"):
        have = base.get(w["name"].lower())
        if have is None:
            pins["cuda"].append(w)
        elif have != w["version"]:
            raise SystemExit(f"CUDA: {w['name']} {w['version']}, а в основной среде {have}")
    write_lock(pins)


def write_lock(pins: dict[str, Any]) -> None:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps(pins, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sizes = {
        "runtime": sum(w["size"] for w in pins["runtime"]),
        "cuda": sum(w["size"] for w in pins["cuda"]),
        "osediff": sum(w["size"] for w in pins["osediff"]["wheels"]),
    }
    print(
        f"{LOCK.relative_to(REPO)}: "
        + ", ".join(f"{k} {v / 2**20:.0f} МБ" for k, v in sizes.items())
    )


def vc_redist_version(path: Path) -> str:
    """Версия из ресурса VS_VERSION_INFO исполняемого файла (FileVersion)."""
    data = path.read_bytes()
    key = "FileVersion".encode("utf-16-le")
    at = data.find(key)
    if at < 0:
        return "unknown"
    start = at + len(key)
    while data[start : start + 2] == b"\0\0":
        start += 2
    end = data.find(b"\0\0", start)
    end += (end - start) % 2
    return data[start:end].decode("utf-16-le", errors="replace").strip("\0 ")


# ---- загрузка с проверкой ----


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, digest: str | None, *, name: str | None = None, fresh: bool = False) -> Path:
    """Файл в кэше; с digest — сверенный (не совпал — скачивается заново, снова не совпал —
    ошибка). fresh — скачать заново (закрепление адреса без версии)."""
    target = CACHE / "files" / (name or url.rsplit("/", 1)[-1].split("?")[0])
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and not fresh and (digest is None or sha256_of(target) == digest):
        return target
    part = target.with_name(target.name + ".part")
    print(f"скачиваю {url}", flush=True)

    def fetch() -> None:
        request = urllib.request.Request(url, headers={"User-Agent": "photoranker-build"})
        with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)

    retrying(url, fetch)
    if digest is not None and sha256_of(part) != digest:
        part.unlink()
        raise SystemExit(f"{url}: sha256 не совпал с закреплённым")
    part.replace(target)
    return target


def lock() -> dict[str, Any]:
    if not LOCK.is_file():
        raise SystemExit(f"нет {LOCK.relative_to(REPO)}: tools/windows_bundle.py lock")
    data: dict[str, Any] = json.loads(LOCK.read_text(encoding="utf-8"))
    return data


# ---- среда сервера ----


def unpack_python(spec: dict[str, Any], target: Path) -> None:
    archive = download(spec["url"], spec["sha256"])
    with zipfile.ZipFile(archive) as z:
        z.extractall(target)


def install_wheels(wheels: list[dict[str, Any]], python: str, target: Path) -> None:
    """Колёса — уже скачанные и сверенные — ставит pip (каталоги .data, RECORD) без сети и без
    зависимостей: состав закреплён целиком."""
    files = [download(w["url"], w["sha256"]) for w in wheels]
    tag = python.replace(".", "")
    with tempfile.TemporaryDirectory() as tmp:
        links = Path(tmp)
        for f in files:
            # символьная ссылка в Windows требует прав; жёсткая — нет (в пределах тома), иначе копия
            try:
                (links / f.name).symlink_to(f)
            except OSError:
                try:
                    os.link(f, links / f.name)
                except OSError:
                    shutil.copy2(f, links / f.name)
        command = [
            sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--no-index",
            "--find-links", str(links), "--only-binary=:all:", "--platform", "win_amd64",
            "--python-version", python, "--implementation", "cp", "--abi", f"cp{tag}",
            "--abi", "abi3", "--abi", "none", "--target", str(target), "--no-compile",
            *[str(f) for f in files],
        ]  # fmt: skip
        subprocess.run(command, check=True)
    shutil.rmtree(target / "bin", ignore_errors=True)  # запускалки Linux от pip — не нужны


def prune_tests(site: Path) -> int:
    """Тесты внутри библиотек (scipy, sklearn, numba, sympy…) серверу не нужны: около 115 МБ.
    Каталоги tests и test удаляются только внутри пакетов (рядом есть __init__.py), а не
    модули вроде numpy.testing."""
    removed = 0
    for d in sorted(site.rglob("*"), key=lambda p: len(p.parts)):
        if d.is_dir() and d.name in ("tests", "test") and (d.parent / "__init__.py").is_file():
            removed += tree_size(d)[1]
            shutil.rmtree(d)
    return removed


def build_app_packages(target: Path) -> str:
    """photoranker и photoranker_models — отдельным каталогом app, не в site-packages: процесс
    OSEDiff (Python 3.12) берёт оттуда photoranker_models и не должен видеть колёса 3.14."""
    # setuptools собирает колесо через build/lib и удалённые из исходников файлы оттуда не
    # убирает: без очистки в установщик попадали бы и они (3D-сцена Атласа после её удаления)
    shutil.rmtree(REPO / "build" / "lib", ignore_errors=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--quiet", "--no-deps", "-w", tmp, str(REPO)],
            check=True,
        )
        (wheel,) = Path(tmp).glob("photoranker-*.whl")
        with zipfile.ZipFile(wheel) as z:
            z.extractall(target)
        return wheel.name


def check_magic(python_dir: Path) -> None:
    """.pyc компилирует Python хоста: его «магия» должна совпасть со встроенной библиотекой."""
    (stdlib,) = python_dir.glob("python3*.zip")
    with zipfile.ZipFile(stdlib) as z:
        name = next(n for n in z.namelist() if n.endswith(".pyc"))
        magic = z.read(name)[:4]
    if magic != importlib.util.MAGIC_NUMBER:
        raise SystemExit(
            f"формат .pyc встроенного Python ({magic.hex()}) не совпал с хостом "
            f"({importlib.util.MAGIC_NUMBER.hex()}): нужен Python хоста той же версии"
        )


def compile_tree(root: Path) -> int:
    """.pyc без проверки исходника (unchecked-hash): каталог программы не меняется, а
    первый запуск не тратит секунды на компиляцию. Файлы, которые не компилируются (примеры с
    синтаксисом другой версии внутри пакетов), пропускаются — их и не импортируют."""
    failed = 0
    for path in root.rglob("*.py"):
        try:
            py_compile.compile(
                str(path),
                doraise=True,
                invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
            )
        except py_compile.PyCompileError:
            failed += 1
    return failed


def copy_models(target: Path) -> list[dict[str, Any]]:
    from photoranker.assets import ALL_ASSETS, OWN_BUILDS, own_builds, verify
    from photoranker.pipeline.models import default_models_dir

    source = default_models_dir()
    target.mkdir(parents=True, exist_ok=True)
    out = []
    # своя сборка (docs/MODELS.md): её хэш принят в own-builds.json каталога моделей — запись
    # едет вместе с файлом, иначе сервер установки сверил бы его с закреплённым и не принял
    own = own_builds(source)
    taken = {}
    for asset in ALL_ASSETS:
        verify(asset, source)  # закреплённый sha256 — та же проверка, что у fetch-models
        shutil.copy2(asset.path(source), target / asset.name)
        entry = own.get(asset.name)
        if entry is not None:
            taken[asset.name] = entry
        out.append(
            {
                "name": asset.name,
                "sha256": entry["sha256"] if entry else asset.sha256,
                "license": asset.license,
                **({"own_build": entry.get("torch", True)} if entry else {}),
            }
        )
        # распакованные части (face_landmarker/*.tflite, rtmpose-…/end2end.onnx): без них
        # модель считается отсутствующей (assets.missing)
        for member in asset.members:
            src = asset.member(source, member)
            dst = asset.member(target, member)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            out.append({"name": dst.relative_to(target).as_posix(), "part_of": asset.name})
    if taken:
        (target / OWN_BUILDS).write_text(
            json.dumps(taken, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return out


def copy_geo(target: Path) -> bool:
    from photoranker.geo import default_geo_dir

    places = default_geo_dir() / "places.sqlite"
    if not places.is_file():
        print("справочника мест нет (photoranker fetch-geo) — места подписываться не будут")
        return False
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(places, target / "places.sqlite")
    return True


def tree_size(root: Path) -> tuple[int, int]:
    files = [p for p in root.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def cmd_runtime(_: argparse.Namespace) -> None:
    from photoranker import __version__

    spec = lock()
    if STAGE.exists():
        shutil.rmtree(STAGE)
    runtime = STAGE / "runtime"
    python_dir = runtime / "python"
    unpack_python(spec["python"], python_dir)
    check_magic(python_dir)
    site = python_dir / "Lib" / "site-packages"
    install_wheels(spec["runtime"], "3.14", site)
    pruned = prune_tests(site)
    wheel = build_app_packages(runtime / "app")
    # пути поиска модулей встроенного Python — только эти (._pth: PYTHONPATH и реестр не
    # действуют); app — пакеты приложения, site-packages — колёса
    (stdlib,) = python_dir.glob("python3*.zip")
    pth = next(python_dir.glob("python3*._pth"))
    pth.write_text(
        f"{stdlib.name}\n.\nLib\\site-packages\n..\\app\nimport site\n", encoding="ascii"
    )
    failed = compile_tree(site) + compile_tree(runtime / "app")
    models = copy_models(runtime / "models")
    geo = copy_geo(runtime / "geo")
    vc = spec["vc_redist"]
    shutil.copy2(
        download(vc["url"], vc["sha256"], name="vc_redist.x64.exe"), STAGE / "vc_redist.x64.exe"
    )
    files, size = tree_size(runtime)
    manifest = {
        "version": __version__,
        "commit": git_commit(),
        "python": spec["python"]["version"],
        "package": wheel,
        "onnxruntime": next(
            w["version"] for w in spec["runtime"] if w["name"] == "onnxruntime-directml"
        ),
        "wheels": {w["name"]: w["version"] for w in spec["runtime"]},
        "models": models,
        "geo": geo,
        "vc_redist": vc["version"],
        "files": files,
        "bytes": size,
    }
    (runtime / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    # компоненты, которые ставит приложение (экран «Компоненты»): адреса и хэши — в сборку
    components = {
        "cuda": {"wheels": spec["cuda"]},
        "osediff": {"python": spec["osediff"]["python"]["version"]},
    }
    (runtime / "components.json").write_text(
        json.dumps(components, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        f"{STAGE.relative_to(REPO)}: {files} файлов, {size / 2**20:.0f} МБ (модели "
        f"{dir_mb(runtime / 'models'):.0f} МБ, Python {dir_mb(python_dir):.0f} МБ); "
        f"не скомпилировано {failed}, тестов библиотек убрано {pruned / 2**20:.0f} МБ"
    )


def dir_mb(path: Path) -> float:
    return tree_size(path)[1] / 2**20


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---- пакет компонента OSEDiff ----


def cmd_osediff_pack(args: argparse.Namespace) -> None:
    """Python 3.12 + torch и библиотеки диффузии + собранная модель (tools/export_osediff.py)
    — один zip. Внутри — component.json с sha256 каждого файла: приложение сверяет всё при
    установке, частичный или подменённый пакет не ставится."""
    from photoranker import __version__
    from photoranker.pipeline.models import default_models_dir

    spec = lock()["osediff"]
    model = default_models_dir() / "osediff"
    if not (model / "osediff.json").is_file():
        raise SystemExit(f"нет собранной OSEDiff в {model}: tools/export_osediff.py")
    work = CACHE / "osediff-stage"
    if work.exists():
        shutil.rmtree(work)
    python_dir = work / "python"
    unpack_python(spec["python"], python_dir)
    site = python_dir / "Lib" / "site-packages"
    install_wheels(spec["wheels"], "3.12", site)
    (stdlib,) = python_dir.glob("python3*.zip")
    # каталог app основной установки (photoranker_models) добавит сам процесс моделей:
    # он вставляет каталог пакетов приложения в начало sys.path
    next(python_dir.glob("python3*._pth")).write_text(
        f"{stdlib.name}\n.\nLib\\site-packages\nimport site\n", encoding="ascii"
    )
    shutil.copytree(model, work / "model")
    files = sorted(p for p in work.rglob("*") if p.is_file())
    component = {
        "id": "osediff",
        "version": __version__,
        "python": spec["python"]["version"],
        "wheels": {w["name"]: w["version"] for w in spec["wheels"]},
        "model": json.loads((model / "osediff.json").read_text(encoding="utf-8"))["id"],
        "files": {p.relative_to(work).as_posix(): sha256_of(p) for p in files},
        "bytes": sum(p.stat().st_size for p in files),
    }
    (work / "component.json").write_text(
        json.dumps(component, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    out = args.out / f"PhotoRanker-osediff-{__version__}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    # веса и библиотеки torch почти не сжимаются: хранение без сжатия — быстрая распаковка
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        z.write(work / "component.json", "component.json")
        for p in files:
            z.write(p, p.relative_to(work).as_posix())
    part.replace(out)
    shutil.rmtree(work)
    print(f"{out}: {out.stat().st_size / 2**30:.2f} ГБ, {len(files)} файлов")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("lock", help="закрепить версии, адреса и sha256 (нужна сеть)")
    p.add_argument(
        "--only", choices=["osediff"], help="только компонент; остальное — как уже закреплено"
    )
    p.set_defaults(func=cmd_lock)
    sub.add_parser("runtime", help="среда сервера для установщика").set_defaults(func=cmd_runtime)
    p = sub.add_parser("osediff-pack", help="пакет компонента «Улучшить детали»")
    p.add_argument("--out", type=Path, default=REPO / "desktop" / "target-docker" / "components")
    p.set_defaults(func=cmd_osediff_pack)
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
