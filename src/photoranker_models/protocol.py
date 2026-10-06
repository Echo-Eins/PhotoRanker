"""Протокол между приложением и процессом моделей.

Сообщение: «PRM1», длина заголовка (4 байта, big-endian), заголовок — JSON в UTF-8,
затем сырые байты массивов подряд. Описание массивов (dtype, форма) — в заголовке,
в поле "_arrays". Без pickle: процесс моделей и приложение — разные интерпретаторы
(Python 3.12 и 3.14), и ни один не должен исполнять данные другого.

Модуль совместим с Python 3.12 и не зависит от photoranker.
"""

import json
import struct
from typing import IO, Any

import numpy as np

MAGIC = b"PRM1"
_MAX_HEADER = 64 * 1024 * 1024


class ProtocolError(RuntimeError):
    pass


def write_message(
    stream: IO[bytes], header: dict[str, Any], arrays: list[np.ndarray] | None = None
) -> None:
    """Записать сообщение целиком. Всё, что может упасть (JSON, виды массивов), готовится
    до первой записи: частично записанное сообщение рассинхронизировало бы канал — другая
    сторона приняла бы следующие байты за продолжение массивов и ждала бы вечно."""
    arrays = [np.ascontiguousarray(a) for a in (arrays or [])]
    meta = dict(header)
    meta["_arrays"] = [{"dtype": a.dtype.str, "shape": list(a.shape)} for a in arrays]
    body = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    # memoryview.cast не принимает многомерные массивы с нулём в форме, (0, 2) например;
    # одномерный вид годится для любых, а пустые массивы байтов не несут вовсе.
    views = [memoryview(a.reshape(-1)).cast("B") for a in arrays if a.size]
    stream.write(MAGIC + struct.pack(">I", len(body)) + body)
    for view in views:
        stream.write(view)
    stream.flush()


def _read_exact(stream: IO[bytes], n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("канал закрыт посреди сообщения" if chunks or n != 8 else "канал закрыт")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_message(stream: IO[bytes]) -> tuple[dict[str, Any], list[np.ndarray]]:
    prefix = _read_exact(stream, 8)
    if prefix[:4] != MAGIC:
        raise ProtocolError(f"неожиданное начало сообщения: {prefix[:4]!r}")
    (length,) = struct.unpack(">I", prefix[4:])
    if length > _MAX_HEADER:
        raise ProtocolError(f"заголовок слишком велик: {length} байт")
    header = json.loads(_read_exact(stream, length).decode("utf-8"))
    arrays = []
    for spec in header.pop("_arrays", []):
        dtype = np.dtype(spec["dtype"])
        shape = tuple(int(s) for s in spec["shape"])
        count = int(np.prod(shape, dtype=np.int64)) if shape else 1
        raw = _read_exact(stream, count * dtype.itemsize) if count else b""
        arrays.append(np.frombuffer(raw, dtype=dtype).reshape(shape).copy())
    return header, arrays
