"""Протокол между приложением и процессом моделей.

Сообщение: «PRM1», длина заголовка (4 байта, big-endian), заголовок — JSON в UTF-8,
затем сырые байты массивов подряд. Описание массивов (dtype, форма) — в заголовке,
в поле "_arrays". Без pickle: процесс моделей не должен исполнять данные приложения, и
наоборот — канал передаёт только JSON и сырые числа.

Большие массивы (кадры в полном разрешении для ядер — десятки и сотни мегабайт) можно
передать через общую память (Arena): отправитель кладёт байты в свой сегмент, в описании
массива — имя сегмента и смещение, получатель читает без копии. Канал на кадре 36 МБ — 25–30
мс (около 1,3 ГБ/с вместе с копией у получателя), и это время процесса моделей, а не
видеокарты. Сегмент принадлежит отправителю и живёт до следующего его сообщения: ответ на
запрос приходит раньше, чем клиент перепишет сегмент.

Модуль не зависит от photoranker.
"""

import contextlib
import json
import secrets
import struct
from multiprocessing import shared_memory
from typing import IO, Any

import numpy as np

MAGIC = b"PRM1"
_MAX_HEADER = 64 * 1024 * 1024
SHM_MIN_BYTES = 1 << 20  # массивы меньше — в канале: общая память им не окупается
_ALIGN = 64


class ProtocolError(RuntimeError):
    pass


class Arena:
    """Сегмент общей памяти отправителя под большие массивы сообщения; растёт по надобности
    (новый сегмент — новое имя, прежний закрывается)."""

    def __init__(self) -> None:
        self._shm: shared_memory.SharedMemory | None = None

    def place(self, arrays: list[np.ndarray]) -> list[int]:
        """Скопировать массивы в сегмент подряд (с выравниванием); смещения."""
        offsets, total = [], 0
        for a in arrays:
            offsets.append(total)
            total += -(-a.nbytes // _ALIGN) * _ALIGN
        if self._shm is None or self._shm.size < total:
            self.close()
            name = f"prm_{secrets.token_hex(8)}"
            self._shm = shared_memory.SharedMemory(name=name, create=True, size=int(total * 1.25))
        for a, off in zip(arrays, offsets, strict=True):
            np.ndarray(a.shape, a.dtype, buffer=self._shm.buf, offset=off)[...] = a
        return offsets

    @property
    def name(self) -> str:
        assert self._shm is not None
        return self._shm.name

    def close(self) -> None:
        shm, self._shm = self._shm, None
        if shm is not None:
            shm.close()
            with contextlib.suppress(FileNotFoundError):  # Windows убирает сегмент сам
                shm.unlink()


_OPENED: dict[str, shared_memory.SharedMemory] = {}


def _segment(name: str) -> shared_memory.SharedMemory:
    """Сегмент отправителя у получателя; сегменты, которых отправитель больше не шлёт, —
    закрываются, когда на них не осталось видов."""
    if name not in _OPENED:
        for old in list(_OPENED):
            with contextlib.suppress(BufferError):  # на массивы ещё ссылаются — закроется позже
                _OPENED.pop(old).close()
        # track=False: сегмент принадлежит отправителю, и убирать его — не дело получателя
        _OPENED[name] = shared_memory.SharedMemory(name=name, create=False, track=False)
    return _OPENED[name]


def write_message(
    stream: IO[bytes],
    header: dict[str, Any],
    arrays: list[np.ndarray] | None = None,
    arena: Arena | None = None,
) -> None:
    """Записать сообщение целиком. Всё, что может упасть (JSON, виды массивов), готовится
    до первой записи: частично записанное сообщение рассинхронизировало бы канал — другая
    сторона приняла бы следующие байты за продолжение массивов и ждала бы вечно.
    arena — массивы от SHM_MIN_BYTES идут через общую память."""
    arrays = [np.ascontiguousarray(a) for a in (arrays or [])]
    meta = dict(header)
    specs: list[dict[str, Any]] = [{"dtype": a.dtype.str, "shape": list(a.shape)} for a in arrays]
    shared = [i for i, a in enumerate(arrays) if arena is not None and a.nbytes >= SHM_MIN_BYTES]
    if shared:
        assert arena is not None
        for i, off in zip(shared, arena.place([arrays[i] for i in shared]), strict=True):
            specs[i] |= {"shm": arena.name, "offset": off}
    meta["_arrays"] = specs
    body = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    # memoryview.cast не принимает многомерные массивы с нулём в форме, (0, 2) например;
    # одномерный вид годится для любых, а пустые массивы байтов не несут вовсе.
    inline = [a for i, a in enumerate(arrays) if i not in shared]
    views = [memoryview(a.reshape(-1)).cast("B") for a in inline if a.size]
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
        if "shm" in spec:  # вид на сегмент отправителя — годен до его следующего сообщения
            seg = _segment(str(spec["shm"]))
            arrays.append(np.ndarray(shape, dtype, buffer=seg.buf, offset=int(spec["offset"])))
            continue
        count = int(np.prod(shape, dtype=np.int64)) if shape else 1
        raw = _read_exact(stream, count * dtype.itemsize) if count else b""
        arrays.append(np.frombuffer(raw, dtype=dtype).reshape(shape).copy())
    return header, arrays
