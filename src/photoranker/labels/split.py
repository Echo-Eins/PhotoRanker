"""Разбиение съёмок на разработку и тест (docs/LABELING.md, раздел 10).

Тестовые съёмки выбираются жребием до начала настройки и не открываются до финального
замера: настройка по ним завысила бы итоговые метрики. Жребий записывается в файл
(по умолчанию data/labels/split.json — рядом с разметкой, вне git) вместе с зерном —
его можно повторить и проверить; калибровка тестовые съёмки не берёт, а оценка на них
требует явного --final.
"""

import json
import random
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_SPLIT = Path("data") / "labels" / "split.json"


class SplitError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Split:
    dev: tuple[str, ...]
    test: tuple[str, ...]
    seed: int
    created: str

    def is_test(self, shoot: str) -> bool:
        return shoot in self.test


def draw(shoots: Sequence[str], test: int, seed: int | None = None) -> Split:
    """Жребий: test съёмок из списка — в тест. Зерно записывается: тот же список и то же
    зерно дают тот же жребий."""
    names = list(dict.fromkeys(shoots))
    if len(names) != len(shoots):
        raise SplitError("съёмки в списке повторяются")
    if not 0 < test < len(names):
        raise SplitError(f"в тест — от 1 до {len(names) - 1} съёмок из {len(names)}")
    seed = secrets.randbelow(2**31) if seed is None else seed
    chosen = set(random.Random(seed).sample(sorted(names), test))
    return Split(
        tuple(n for n in names if n not in chosen),
        tuple(n for n in names if n in chosen),
        seed,
        datetime.now(UTC).isoformat(timespec="seconds"),
    )


def write_split(path: Path, split: Split) -> None:
    """Жребий делается один раз: существующий файл не перезаписывается."""
    if path.exists():
        raise SplitError(f"{path} уже есть: жребий не перебрасывают")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"dev": list(split.dev), "test": list(split.test), "seed": split.seed,
            "created": split.created}  # fmt: skip
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_split(path: Path) -> Split | None:
    """None — файла нет: жребия ещё не было."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Split(
            tuple(map(str, data["dev"])),
            tuple(map(str, data["test"])),
            int(data["seed"]),
            str(data["created"]),
        )
    except (ValueError, KeyError, TypeError) as e:
        raise SplitError(f"{path}: файл жребия повреждён ({e})") from e
