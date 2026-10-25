"""Аппаратный планировщик анализа: где считать стадии с двумя исполнениями, сколько рабочих
процессов запускать и в каком порядке идёт работа.

Ресурсов два, и работают они одновременно:
- процессы анализа (CPU) — W процессов, каждый считает свои кадры;
- процесс моделей — одна очередь на видеокарте (или на процессоре, если её нет): модели
  и ядра идут пачками, одна за другой.
Время съёмки ≈ кадров × max(нагрузка CPU / W, нагрузка очереди моделей) — что медленнее,
то и узкое место. Планировщик перебирает места стадий с двумя исполнениями (карта резкости,
детектор лиц: pipeline.stage.resources), считает обе нагрузки по ценам стадий и выбирает
место с наименьшим временем; при почти равном — видеокарту (процессор остаётся свободнее).

Цены — время стадии на кадр. Первая оценка — замеры (PRIORS, ноутбук с RTX 5090 Laptop
и DirectML, 24 логических процессора, кадры 12 Мп, 2026-10-25), дальше — по прошлым анализам
этой машины (каталог, таблица stage_costs): после каждого анализа runner записывает,
сколько стадии потратили на кадр на каждом исполнителе. Другая машина — другие цены: строки
каталога помечены отпечатком машины (Hardware.host).

Замер 2026-10-25 (126 кадров телефона, DirectML): видеокарту занимают YOLO26 в fp32 на двух
масштабах (~0,12 с на кадр) — она загружена на 90 %, и 16 процессов вместо 8 ничего не дают
(36,5 с против 38,8 с). Ядро карты резкости стоит видеокарте ~0,045 с на кадр против ~0,6 с
процессора; где выгоднее — зависит от того, что свободнее, это и решает план.

Порядок: кадры идут по времени съёмки, задача кадра уходит в работу, как только готовы её
входы (runner, без барьеров между «волнами»), а продолжение начатых кадров — раньше новых:
кадры заканчиваются по порядку и не держат память.
"""

import ctypes
import math
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Any

from photoranker.pipeline.stage import PhotoStage, Resource, resources_of

GiB = 1 << 30


# ---- машина ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Hardware:
    cpus: int  # логических процессоров, доступных процессу
    memory_total: int | None  # байт; None — не узнать
    memory_available: int | None
    gpu: str | None  # исполнитель моделей на видеокарте: dml:0, cuda:0; None — моделей на ней нет
    gpu_name: str | None = None  # по nvidia-smi, если есть
    vram_total: int | None = None
    vram_free: int | None = None
    gpu_busy: float | None = None  # загрузка видеокарты до анализа, % (другие программы)

    @property
    def host(self) -> str:
        """Отпечаток машины для цен стадий: процессор, число потоков, видеокарта."""
        cpu = platform.processor() or platform.machine() or "cpu"
        return f"{cpu}|{self.cpus}|{self.gpu_name or self.gpu or 'no-gpu'}"

    def describe(self) -> dict[str, Any]:
        return {
            "cpus": self.cpus,
            "memory_total_gb": None
            if self.memory_total is None
            else round(self.memory_total / GiB, 1),
            "memory_available_gb": None
            if self.memory_available is None
            else round(self.memory_available / GiB, 1),
            "gpu": self.gpu,
            "gpu_name": self.gpu_name,
            "vram_total_gb": None if self.vram_total is None else round(self.vram_total / GiB, 1),
            "vram_free_gb": None if self.vram_free is None else round(self.vram_free / GiB, 1),
            "gpu_busy": self.gpu_busy,
        }


def _memory() -> tuple[int | None, int | None]:
    if sys.platform == "win32":

        class Status(ctypes.Structure):
            _fields_ = [  # так объявляются поля ctypes
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("avail_ext", ctypes.c_ulonglong),
            ]

        st = Status()
        st.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return int(st.total_phys), int(st.avail_phys)
        return None, None
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                key, _, rest = line.partition(":")
                info[key] = int(rest.split()[0]) * 1024
        return info.get("MemTotal"), info.get("MemAvailable")
    except OSError, ValueError, IndexError:
        return None, None


def _nvidia() -> tuple[str | None, int | None, int | None, float | None]:
    """Имя видеокарты, видеопамять (всего, свободно) и загрузка в % по nvidia-smi (первая
    видеокарта; загрузка — средняя по трём отсчётам за 0,6 с); иначе None."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None, None, None, None
    query = "--query-gpu=name,memory.total,memory.free,utilization.gpu"
    try:
        out = subprocess.run(
            [exe, query, "--format=csv,noheader,nounits", "-lms", "200"],
            capture_output=True,
            text=True,
            timeout=0.7,
        ).stdout
    except subprocess.TimeoutExpired as e:  # -lms пишет без конца: берём, что успело
        raw = e.stdout or b""
        out = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
    except OSError, subprocess.SubprocessError:
        return None, None, None, None
    rows = [
        [v.strip() for v in line.split(",")] for line in out.splitlines() if line.count(",") == 3
    ]
    if not rows:
        return None, None, None, None
    try:
        name = rows[0][0]
        total = int(float(rows[-1][1])) << 20
        free = int(float(rows[-1][2])) << 20
        busy = sum(float(r[3]) for r in rows) / len(rows)
    except ValueError:
        return None, None, None, None
    return name, total, free, busy


def detect_hardware(gpu: str | None) -> Hardware:
    """gpu — исполнитель процесса моделей (cuda:0, dml:0; cpu или None — видеокарты нет)."""
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    total, available = _memory()
    on_gpu = gpu if gpu not in (None, "cpu") else None
    name, vram_total, vram_free, busy = _nvidia() if on_gpu else (None, None, None, None)
    return Hardware(count, total, available, on_gpu, name, vram_total, vram_free, busy)


# ---- цены стадий -------------------------------------------------------------------------

CPU, GPU = Resource.CPU, Resource.GPU

# Секунд на кадр 12 Мп (карта резкости — 8 Мп): реализация, где → цена. «gpu» у модельных
# стадий — очередь моделей на видеокарте; без видеокарты они идут той же очередью на
# процессоре (MODEL_ON_CPU раз дольше).
PRIORS: Mapping[tuple[str, Resource], float] = {
    ("sharpness.tiled", CPU): 0.62,
    ("sharpness.tiled", GPU): 0.045,
    ("faces.yunet", CPU): 0.07,
    ("faces.yunet", GPU): 0.02,
    ("faces.yunet-facemesh", CPU): 0.04,
    ("probes.faces", CPU): 0.08,
    ("face_embeddings.sface", CPU): 0.02,
    ("detect.yolo26", GPU): 0.11,
    ("pose.yolo26", GPU): 0.075,
    ("embed.dinov2", GPU): 0.02,
    ("semantic.siglip2", GPU): 0.01,
    ("animals.rtmpose-ap10k", CPU): 0.005,
    ("subjects.match", CPU): 0.002,
    ("focus.targets", CPU): 0.006,
    ("exposure.tones", CPU): 0.1,
}
DEFAULT_COST = 0.05  # стадия, которой нет в PRIORS и в каталоге
MODEL_ON_CPU = 12.0  # модель на процессоре вместо видеокарты (YOLO26: 1,48 с против 0,11)
DECODE_PER_MP = 0.005  # полное декодирование JPEG, с на мегапиксель (60 мс на 12 Мп)
# Видеокарта занята другой программой (обучение, игра) больше чем на BUSY % или свободной
# видеопамяти меньше MIN_FREE_VRAM: стадии с двумя исполнениями — на процессоре (не спорить
# с чужой задачей за видеопамять), очередь моделей — медленнее пропорционально занятости.
BUSY = 50.0
MIN_FREE_VRAM = 3 * GiB
# Процессорная часть ядер в процессе моделей (выборка точек карты резкости), с на кадр.
KERNEL_CPU: Mapping[str, float] = {"sharpness.tiled": 0.12}
REFERENCE_MP = 12.0


@dataclass(frozen=True, slots=True)
class StageCost:
    """Цена стадии по прошлым анализам: среднее время на кадр и средний размер кадра."""

    implementation: str
    version: int
    device: str  # cpu или исполнитель видеокарты (dml:0, cuda:0)
    frames: float  # вес — сколько кадров (с затуханием) за ценой
    seconds: float
    megapixels: float


def _scale(seconds: float, measured_mp: float, mp: float) -> float:
    """Пересчёт цены на другой размер кадра: время растёт медленнее площади (карта резкости
    ограничена 8 Мп, модели берут рабочую копию) — корень из отношения."""
    if measured_mp <= 0 or mp <= 0:
        return seconds
    return seconds * math.sqrt(mp / measured_mp)


@dataclass(frozen=True)
class Costs:
    """Цены этой машины: из каталога (stage_costs) — иначе PRIORS."""

    # (реализация, device) → цена
    measured: Mapping[tuple[str, str], StageCost] = field(default_factory=dict)
    gpu: str | None = None
    gpu_share: float = 1.0  # доля видеокарты, свободная от других программ

    def of(self, stage: PhotoStage[Any], where: Resource, mp: float) -> float:
        device = self.gpu if where is GPU and self.gpu else "cpu"
        share = self.gpu_share if where is GPU and self.gpu else 1.0
        m = self.measured.get((stage.implementation, device))
        if m is not None and m.version == stage.version and m.frames >= 3:
            return _scale(m.seconds, m.megapixels, mp) / share
        prior = PRIORS.get((stage.implementation, where))
        if prior is None and where is GPU:  # модельная стадия без цены
            prior = DEFAULT_COST * 2
        seconds = DEFAULT_COST if prior is None else prior
        if where is GPU and self.gpu is None:
            seconds *= MODEL_ON_CPU  # очередь моделей на процессоре
        return _scale(seconds, REFERENCE_MP, mp) / share


# ---- план --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    placement: Mapping[str, Resource]  # роль → где (у всех покадровых стадий)
    workers: int
    cpu_load: float  # прогноз: секунд процессора на кадр (всех процессов вместе)
    model_load: float  # секунд очереди моделей на кадр
    reason: str

    @property
    def seconds_per_frame(self) -> float:
        return max(self.cpu_load / max(self.workers, 1), self.model_load)

    def describe(self) -> dict[str, Any]:
        return {
            "placement": {k: str(v) for k, v in sorted(self.placement.items())},
            "workers": self.workers,
            "cpu_load_s": round(self.cpu_load, 3),
            "model_load_s": round(self.model_load, 3),
            "seconds_per_frame": round(self.seconds_per_frame, 3),
            "reason": self.reason,
        }


def worker_memory(megapixels: float) -> int:
    """Память процесса анализа на кадр: библиотеки ~0,4 ГиБ и ~30 байт на пиксель кадра на
    пике (RGB, яркость, копии лиц; у 96 Мп — 3,5 ГиБ, server.config)."""
    return int(0.4 * GiB + 30 * megapixels * 1e6)


def worker_budget(hw: Hardware, max_megapixels: float) -> int:
    """Сколько процессов анализа можно: оставить системе и интерфейсу ~1/6 потоков (не меньше
    двух) и взять не больше 60 % свободной памяти."""
    by_cpu = max(1, hw.cpus - max(2, hw.cpus // 6))
    if hw.memory_available is None:
        return by_cpu
    by_memory = max(1, int(0.6 * hw.memory_available // worker_memory(max_megapixels)))
    return max(1, min(by_cpu, by_memory))


def _loads(
    stages: Sequence[PhotoStage[Any]],
    placement: Mapping[str, Resource],
    costs: Costs,
    mp: float,
    todo: Mapping[str, float],
) -> tuple[float, float]:
    """Нагрузка на кадр: процессор и очередь моделей; todo — доля кадров, у которых роль ещё
    не посчитана (посчитанное берётся из каталога и ничего не стоит)."""
    cpu = model = 0.0
    full_frame_on_gpu = 0.0
    for s in stages:
        share = todo.get(s.provides.name, 1.0)
        if share <= 0:
            continue
        where = placement[s.provides.name]
        cost = costs.of(s, where, mp) * share
        if where is GPU:
            model += cost
            cpu += KERNEL_CPU.get(s.implementation, 0.0) * share if costs.gpu else 0.0
            if Resource.CPU in resources_of(s):  # ядро с двумя исполнениями берёт полный кадр
                full_frame_on_gpu = max(full_frame_on_gpu, share)
        else:
            cpu += cost
    # исполнитель моделей декодирует кадр ещё раз (потоки приложения)
    return cpu + DECODE_PER_MP * mp * full_frame_on_gpu, model


def make_plan(
    stages: Sequence[PhotoStage[Any]],
    hw: Hardware,
    costs: Costs,
    *,
    megapixels: float,
    max_megapixels: float,
    workers: int | None = None,
    placement: Mapping[str, Resource] | None = None,
    models: bool = True,
    todo: Mapping[str, float] | None = None,
) -> Plan:
    """stages — покадровые стадии запуска; megapixels — типичный (медиана), max_megapixels —
    самый крупный кадр съёмки (память процессов). workers, placement — заданные явно (тогда
    не перебираются); models — есть ли среда моделей (без неё модельных стадий в плане нет);
    todo — доля кадров, которым роль ещё нужна (нет — всем)."""
    fixed = {s.provides.name: s.resource for s in stages if len(resources_of(s)) == 1}
    movable = [s for s in stages if len(resources_of(s)) > 1]
    budget = workers if workers is not None else worker_budget(hw, max_megapixels)
    busy = hw.gpu_busy or 0.0
    crowded = busy >= BUSY or (hw.vram_free is not None and hw.vram_free < MIN_FREE_VRAM)
    if busy > 0:
        # видеокарта делится между процессами по времени: занятая чужой задачей целиком даёт
        # нам около половины
        costs = replace(costs, gpu_share=1.0 - 0.5 * min(busy, 100.0) / 100.0)
    options: list[dict[str, Resource]] = []
    if placement is not None:
        options = [
            {
                **fixed,
                **{s.provides.name: placement.get(s.provides.name, s.resource) for s in movable},
            }
        ]
    elif not models or hw.gpu is None or crowded:
        options = [{**fixed, **{s.provides.name: CPU for s in movable}}]
    else:
        for choice in product(*(resources_of(s) for s in movable)):
            options.append(
                {**fixed, **{s.provides.name: c for s, c in zip(movable, choice, strict=True)}}
            )

    def time_of(option: Mapping[str, Resource]) -> tuple[float, float, float]:
        cpu, model = _loads(stages, option, costs, megapixels, todo or {})
        return max(cpu / max(budget, 1), model), cpu, model  # workers=0 — один главный процесс

    def on_gpu(option: Mapping[str, Resource]) -> int:
        return sum(option[s.provides.name] is GPU for s in movable)

    scored = [(time_of(o), o) for o in options]
    best_time = min(t for (t, _, _), _ in scored)
    # почти равные (в пределах 5 %) — больше на видеокарте: процессор остаётся свободнее
    near = [(t, o) for t, o in scored if t[0] <= best_time * 1.05]
    (_, cpu, model), chosen = max(near, key=lambda x: (on_gpu(x[1]), -x[0][0]))
    if workers is None:
        # Очередь моделей — узкое место: лишние процессы только занимают память и потоки.
        need = budget if model <= 0 else math.ceil(1.3 * cpu / model)
        count = max(1, min(budget, max(2, need)))
    else:
        count = workers
    gpu_part = [s.provides.name for s in movable if chosen[s.provides.name] is GPU]
    cpu_part = [s.provides.name for s in movable if chosen[s.provides.name] is CPU]
    bottleneck = "очередь моделей" if model >= cpu / max(count, 1) else "процессор"
    reason = (
        f"на видеокарте: {', '.join(gpu_part) or '—'}; "
        f"на процессоре: {', '.join(cpu_part) or '—'}; узкое место — {bottleneck}"
    )
    if crowded and placement is None and models and hw.gpu is not None:
        reason += f"; видеокарта занята другой программой ({busy:.0f} %)"
    return Plan(dict(chosen), count, cpu, model, reason)


def costs_from_results(
    rows: Iterable[tuple[str, int, str, float, float]],
) -> dict[tuple[str, int, str], tuple[int, float, float]]:
    """Итоги запуска для stage_costs: (реализация, версия, device, секунд, мегапикселей) по
    результатам → (реализация, версия, device) → (кадров, сумма секунд, сумма мегапикселей)."""
    out: dict[tuple[str, int, str], tuple[int, float, float]] = {}
    for impl, version, device, seconds, mp in rows:
        n, s, m = out.get((impl, version, device), (0, 0.0, 0.0))
        out[(impl, version, device)] = (n + 1, s + seconds, m + mp)
    return out


def lower_priority() -> None:
    """Процесс анализа — ниже обычного приоритета: компьютер отзывчив, пока идёт анализ."""
    try:
        if sys.platform == "win32":
            below_normal = 0x00004000
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), below_normal)
        else:
            os.nice(5)
    except OSError, AttributeError:
        pass
