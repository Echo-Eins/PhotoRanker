"""Общий адрес объекта по содержимому (серверное хранилище и экспорт)."""

import re


def object_relative(object_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}", object_id):
        raise ValueError("адрес объекта — 32 шестнадцатеричных знака")
    return f"{object_id[:2]}/{object_id[2:4]}/{object_id}"
