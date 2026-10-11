"""Пределы рабочих процессов, читающих недоверенные файлы (docs/SERVER.md, раздел 9).

Файл из сети может быть «бомбой распаковки» или ронять декодер. Поэтому декодирование и
чтение метаданных идут в отдельных процессах с пределом адресного пространства
(RLIMIT_AS): превысивший его процесс получает MemoryError (или падает), а не съедает
память сервера. В Windows RLIMIT нет — там остаются пределы пикселей и размера файла."""

import os
import re

_UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


def parse_size(text: str) -> int:
    """«8G», «512M», «1073741824» → байты (двоичные единицы, как у free и ulimit)."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?)(?:i?B)?\s*", text, re.IGNORECASE)
    if m is None:
        raise ValueError(f"не размер: {text!r} (например 8G, 512M)")
    return int(float(m.group(1)) * _UNITS[m.group(2).upper()])


def limit_memory(max_bytes: int | None) -> None:
    """Предел адресного пространства этого процесса; None — без предела."""
    if max_bytes is None or os.name == "nt":
        return
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    soft = max_bytes if hard == resource.RLIM_INFINITY else min(max_bytes, hard)
    resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
