"""Формат файла по первым байтам, а не по имени (docs/SERVER.md, раздел 6).

Имя врёт (у загруженных объектов его нет вовсе, у файлов бывает чужое расширение), а
Pillow, открыв TIFF-подобный RAW (NEF, DNG, ARW, CR2), молча прочитает крошечную
миниатюру из первого IFD. Поэтому и хранилище, и чтение заголовка, и декодирование
сначала смотрят сюда."""

from enum import StrEnum
from pathlib import Path

SNIFF_BYTES = 32


class Kind(StrEnum):
    JPEG = "jpeg"
    PNG = "png"
    HEIF = "heif"  # HEIC, HEIF, HIF (Sony)
    AVIF = "avif"
    RAW_TIFF = "raw-tiff"  # TIFF-подобные RAW: DNG, NEF, ARW, CR2, PEF, SRW…
    RAW_CR3 = "raw-cr3"
    RAW_RAF = "raw-raf"
    RAW_ORF = "raw-orf"
    RAW_RW2 = "raw-rw2"


_HEIF_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"}
_AVIF_BRANDS = {b"avif", b"avis"}


def sniff(head: bytes) -> Kind | None:
    """Тип по первым байтам; None — не снимок (или формат, которого мы не читаем)."""
    if head.startswith(b"\xff\xd8\xff"):
        return Kind.JPEG
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return Kind.PNG
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand == b"crx ":
            return Kind.RAW_CR3
        if brand in _HEIF_BRANDS:
            return Kind.HEIF
        if brand in _AVIF_BRANDS:
            return Kind.AVIF
        return None
    if head.startswith(b"FUJIFILMCCD-RAW"):
        return Kind.RAW_RAF
    if head[:4] in (b"IIRO", b"IIRS", b"MMOR"):
        return Kind.RAW_ORF
    if head.startswith(b"IIU\x00"):
        return Kind.RAW_RW2
    if head.startswith((b"II*\x00", b"MM\x00*")):
        return Kind.RAW_TIFF
    return None


def kind_of(path: Path) -> Kind | None:
    with path.open("rb") as f:
        return sniff(f.read(SNIFF_BYTES))


RAW_KINDS = frozenset({Kind.RAW_TIFF, Kind.RAW_CR3, Kind.RAW_RAF, Kind.RAW_ORF, Kind.RAW_RW2})

# расширения RAW: по ним импорт папки узнаёт RAW рядом с JPEG того же кадра
RAW_SUFFIXES = frozenset(
    {
        ".3fr", ".arw", ".cr2", ".cr3", ".crw", ".dcr", ".dng", ".erf", ".iiq", ".kdc", ".mos",
        ".mrw", ".nef", ".nrw", ".orf", ".pef", ".raf", ".rw2", ".rwl", ".sr2", ".srf", ".srw",
        ".x3f",
    }
)  # fmt: skip
