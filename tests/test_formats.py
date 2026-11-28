"""Форматы кадров (docs/F0.md, раздел е; docs/SERVER.md, раздел 9): HEIC/HEIF, AVIF, RAW —
заголовок, ориентация, декодирование в тот же канонический кадр, пары RAW + JPEG при
импорте, загрузка по сети.

RAW-образцы — raw.pixls.us (CC0) из Ф0 в ~/.cache/photoranker/datasets/raw: в репозиторий
они не кладутся (20–90 МБ каждый); без них эти проверки пропускаются."""

import io
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from photoranker.domain.photo import ImageFormat, Orientation
from photoranker.imaging.decode import load_rgb, load_working
from photoranker.imaging.exif import read_header
from photoranker.imaging.sniff import Kind, kind_of
from photoranker.ingest import ingest_directory, split_raw
from photoranker.storage.catalog import Catalog
from photoranker.web.previews import render_preview
from tests.conftest import real_rgb

RAW_DIR = Path.home() / ".cache" / "photoranker" / "datasets" / "raw"
needs_raw = pytest.mark.skipif(not RAW_DIR.is_dir(), reason="нет образцов RAW Ф0 в ~/.cache")


def exif_bytes(orientation: int = 1, taken: str = "2026:10:07 12:00:00") -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif[0x010F] = "Apple"
    exif[0x0110] = "iPhone 15"
    sub = exif.get_ifd(0x8769)
    sub[0x9003] = taken
    sub[0x9011] = "+03:00"
    return exif.tobytes()


def test_heic_rotation_from_container_is_not_repeated(tmp_path: Path) -> None:
    """pillow-heif применяет поворот контейнера сам и убирает Orientation: кадр уже
    стоймя, второго поворота нет."""
    rgb = real_rgb("astronaut")[:, :384]  # 512 × 384: портрет после поворота виден по размеру
    path = tmp_path / "IMG.HEIC"
    Image.fromarray(rgb).save(path, format="HEIF", exif=exif_bytes(6), quality=90)
    assert kind_of(path) is Kind.HEIF
    h = read_header(path)
    assert h.format is ImageFormat.HEIF and h.orientation is Orientation.NORMAL
    assert (h.stored_size.width, h.stored_size.height) == (512, 384)  # уже повёрнут
    assert h.capture.captured_at == datetime.fromisoformat("2026-10-07T12:00:00+03:00")
    assert h.capture.camera.model == "iPhone 15"
    img = load_rgb(path, h.orientation)
    assert img.shape == (384, 512, 3)
    work = load_working(path, h.orientation, h.stored_size, 256)
    assert work.shape == (192, 256, 3)
    assert render_preview(path, h.orientation, 128).size == (128, 96)


def test_avif_keeps_exif_orientation(tmp_path: Path) -> None:
    rgb = real_rgb("coffee")  # 400 × 600
    path = tmp_path / "x.avif"
    Image.fromarray(rgb).save(path, format="AVIF", exif=exif_bytes(6), quality=90)
    h = read_header(path)
    assert h.format is ImageFormat.AVIF and h.orientation is Orientation.ROTATE_90_CW
    assert (h.stored_size.width, h.stored_size.height) == (600, 400)
    assert load_rgb(path, h.orientation).shape == (600, 400, 3)  # повёрнут при декодировании


def test_raw_pairs_and_companions(tmp_path: Path) -> None:
    rels = ["a/IMG_1.CR2", "a/IMG_1.JPG", "a/IMG_2.NEF", "b/IMG_1.cr2", "b/IMG_3.HEIC",
            "b/IMG_3.DNG", "b/IMG_3.png"]  # fmt: skip
    frames, companions = split_raw(rels)
    assert frames == ["a/IMG_1.JPG", "a/IMG_2.NEF", "b/IMG_1.cr2", "b/IMG_3.HEIC", "b/IMG_3.png"]
    assert companions == {"a/IMG_1.CR2": "a/IMG_1.JPG", "b/IMG_3.DNG": "b/IMG_3.HEIC"}


def test_ingest_records_raw_companion_and_reports_broken_raw(tmp_path: Path) -> None:
    from tests.conftest import write_jpeg

    shoot_dir = tmp_path / "shoot"
    write_jpeg(shoot_dir / "IMG_1.JPG", real_rgb("astronaut"))
    (shoot_dir / "IMG_1.CR2").write_bytes(b"II*\x00" + os.urandom(4000))  # спутник: не читается
    (shoot_dir / "BROKEN.NEF").write_bytes(b"II*\x00" + os.urandom(4000))  # RAW-кадр, битый
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, report = ingest_directory(catalog, shoot_dir, "s")
        assert (report.added, report.raw_companions) == (1, 1)
        assert [rel for rel, _ in report.failed] == ["BROKEN.NEF"]
        rows = catalog.fetch(
            "SELECT client_path, role, device_id FROM client_files WHERE shoot_id = ?",
            (shoot.id,),
        )
        assert [tuple(r) for r in rows] == [("IMG_1.CR2", "raw", "local")]
        rev = catalog.revision(shoot.id)
        ingest_directory(catalog, shoot_dir, "s")  # ничего не изменилось — ревизия та же
        assert catalog.revision(shoot.id) == rev
        (shoot_dir / "IMG_1.CR2").unlink()
        ingest_directory(catalog, shoot_dir, "s")
        assert catalog.fetch("SELECT * FROM client_files WHERE shoot_id = ?", (shoot.id,)) == []


# ---- RAW на образцах Ф0 ----------------------------------------------------------------

# камера → (правило: превью или проявка, поворот, объектив, пояс)
EXPECTED = {
    "Apple__iPhone_12_Pro": (
        "preview",
        6,
        "iPhone 12 Pro back triple camera 4.2mm f/1.6",
        "-05:00",
    ),
    "Canon__Canon_EOS_R10": (
        "preview",
        1,
        "150-600mm F5-6.3 DG OS HSM | Contemporary 015",
        "-06:00",
    ),
    "Nikon__D750": ("preview", 1, "Tamron SP 35mm F/1.8 Di VC USD", None),  # объектив — makernote
    "Olympus__E-M1MarkIII": ("half", 1, "OLYMPUS M.12-40mm F2.8", "+01:00"),
    "Panasonic__DC-S5": ("half", 1, "LUMIX S 85/F1.8", "-07:00"),
    "Sony__ILCE-7M3": ("half", 1, "FE 16-35mm F2.8 GM", "+01:00"),
    "Google__Pixel_7_Pro": ("half", 3, None, "+10:00"),
    "Ricoh__GR_III": ("preview", 1, None, None),  # без объектива: lensName exiv2 здесь падал
    "Fujifilm__X-T4": ("preview", 1, "XF16-55mmF2.8 R LM WR", None),
}


@needs_raw
@pytest.mark.parametrize("camera", ["Canon__Canon_EOS_R10", "Apple__iPhone_12_Pro"])
def test_raw_in_a_non_ascii_folder_on_windows_is_read_from_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, camera: str
) -> None:
    """В Windows LibRaw и Exiv2 открывают файл по «узкому» пути (кодировка ANSI): папка
    «D:\\Для проекта» у пользователя «Татьяна» не открывалась. Тогда файл читает Python, а
    библиотеки получают байты — заголовок и кадр те же, что по пути."""
    import shutil
    from types import SimpleNamespace

    import exiv2
    import rawpy

    from photoranker.imaging import raw

    plain = next(RAW_DIR.glob(camera + "*"))
    unicode = tmp_path / "Для проекта #1" / f"Татьяна 猫{plain.suffix}"
    unicode.parent.mkdir()
    shutil.copyfile(plain, unicode)
    expected_header, expected_rgb = read_header(plain), load_raw_rgb(plain)

    opened: list[str] = []
    real_imread, real_factory = rawpy.imread, exiv2.ImageFactory

    def imread(source: object) -> object:
        assert not isinstance(source, str), "LibRaw не должен открывать путь"
        opened.append("rawpy")
        return real_imread(source)

    class Factory:
        @staticmethod
        def open(source: object) -> object:
            assert not isinstance(source, str), "Exiv2 не должен открывать путь"
            opened.append("exiv2")
            return real_factory.open(source)

    monkeypatch.setattr(raw, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(rawpy, "imread", imread)
    monkeypatch.setattr(exiv2, "ImageFactory", Factory)
    header = read_header(unicode)
    assert {"rawpy", "exiv2"} <= set(opened)
    assert (header.stored_size, header.orientation) == (
        expected_header.stored_size,
        expected_header.orientation,
    )
    assert header.capture.captured_at == expected_header.capture.captured_at
    assert np.array_equal(load_raw_rgb(unicode), expected_rgb)
    # ASCII-путь в Windows и любой путь вне Windows — как прежде, по пути
    assert raw.narrow_path_ok(Path("D:/photos/IMG_1.CR3"))
    assert not raw.narrow_path_ok(unicode)


def load_raw_rgb(path: Path) -> np.ndarray:
    from photoranker.imaging.raw import load_raw

    return load_raw(path)


@needs_raw
@pytest.mark.parametrize("camera", sorted(EXPECTED))
def test_raw_header_and_decode_agree(camera: str) -> None:
    import rawpy

    from photoranker.imaging.raw import layout, load_raw

    path = next(RAW_DIR.glob(camera + "*"))
    source, orientation, lens, zone = EXPECTED[camera]
    assert kind_of(path) in {Kind.RAW_TIFF, Kind.RAW_CR3, Kind.RAW_RAF, Kind.RAW_ORF, Kind.RAW_RW2}
    h = read_header(path)
    with rawpy.imread(str(path)) as raw:
        assert layout(raw)[0].source == source
    assert h.format is ImageFormat.RAW and int(h.orientation) == orientation
    assert h.capture.lens == lens
    t = h.capture.captured_at
    assert t is not None and (t.isoformat()[-6:] if t.tzinfo else None) == zone
    rgb = load_raw(path)  # в ориентации сенсора
    assert (rgb.shape[1], rgb.shape[0]) == (h.stored_size.width, h.stored_size.height)
    oriented = load_rgb(path, h.orientation)
    size = h.orientation.oriented_size(h.stored_size)
    assert oriented.shape == (size.height, size.width, 3) and oriented.dtype == np.uint8
    assert 20 < float(oriented.mean()) < 235  # не чёрный и не белый: кадр, а не мусор


@needs_raw
def test_raw_only_folder_becomes_frames(tmp_path: Path) -> None:
    """Съёмка только в RAW: кадры из RAW, превью для страницы — JPEG."""
    shoot_dir = tmp_path / "shoot"
    shoot_dir.mkdir()
    for camera in ("Canon__Canon_EOS_R10", "Sony__ILCE-7M3"):
        src = next(RAW_DIR.glob(camera + "*"))
        # символьная ссылка в Windows требует прав; жёсткая — нет, но только в пределах тома
        try:
            os.link(src, shoot_dir / src.name)
        except OSError:
            shutil.copyfile(src, shoot_dir / src.name)
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, report = ingest_directory(catalog, shoot_dir, "s")
        assert report.added == 2 and report.failed == []
        rows = catalog.shoot_photos(shoot.id)
    assert {rec.format for _, rec in rows} == {ImageFormat.RAW}
    sizes = set()
    for loc, rec in rows:
        preview = render_preview(shoot_dir / loc.rel_path, rec.orientation, 320)
        assert max(preview.size) == 320
        sizes.add(rec.size.long_side)
    assert sizes == {6000, 3012}  # R10 — по превью, A7 III — проявка в половину


def test_heic_upload_and_original_rendition(tmp_path: Path) -> None:
    from tests.server_env import H, server
    from tests.test_server_upload import SHARPNESS_ONLY, declare, file, h, put

    path = tmp_path / "x.heic"
    Image.fromarray(real_rgb("astronaut")).save(path, format="HEIF", exif=exif_bytes(1))
    data = path.read_bytes()
    with server(tmp_path, lambda: SHARPNESS_ONLY) as (_, client):
        batch = declare(client, [file("DCIM/IMG_0001.HEIC", data)], name="s")
        assert put(client, data).status_code == 200
        done = client.post(f"/api/v1/batches/{batch['id']}/commit", headers=H).json()["batch"]
        assert done["imported"] == 1 and done["failed"] == []
        original = client.get(f"/api/v1/photos/{h(data)}/original")
        assert original.headers["content-type"] == "image/jpeg"
        assert Image.open(io.BytesIO(original.content)).size == (512, 512)
        preview = client.get(f"/api/v1/photos/{h(data)}/preview", params={"max": 320})
        assert preview.status_code == 200


def test_local_export_includes_raw_companion(tmp_path: Path) -> None:
    from photoranker.pipeline.defaults import default_pipeline
    from photoranker.web.library import Library, copy_selection
    from tests.conftest import write_jpeg

    root = tmp_path / "shoot"
    jpg = write_jpeg(root / "IMG.JPG", real_rgb("astronaut"))
    raw = root / "IMG.CR2"
    raw.write_bytes(b"II*\x00" + os.urandom(4000))
    db = tmp_path / "catalog.db"
    with Catalog(db) as catalog:
        shoot, _ = ingest_directory(catalog, root)
    library = Library(db, default_pipeline())
    try:
        files = library.export_files(shoot, library.items(shoot))
        report = copy_selection(files, root, tmp_path / "export")
        assert report.copied == 2
        assert (tmp_path / "export/IMG.JPG").read_bytes() == jpg.read_bytes()
        assert (tmp_path / "export/IMG.CR2").read_bytes() == raw.read_bytes()
    finally:
        library.close()


def test_flat_export_keeps_raw_pairs_together(tmp_path: Path) -> None:
    """«Всё в одну папку»: одинаковые имена из разных подпапок получают « (2)», и RAW-спутник —
    тот же номер, что и его JPEG; без flat подпапки сохраняются."""
    from photoranker.pipeline.defaults import default_pipeline
    from photoranker.web.library import Library, copy_selection
    from tests.conftest import write_jpeg

    root = tmp_path / "shoot"
    for day, picture in (("day1", "astronaut"), ("day2", "coffee")):
        write_jpeg(root / day / "IMG.JPG", real_rgb(picture))
        (root / day / "IMG.CR2").write_bytes(b"II*\x00" + os.urandom(4000))
    db = tmp_path / "catalog.db"
    with Catalog(db) as catalog:
        shoot, _ = ingest_directory(catalog, root)
    library = Library(db, default_pipeline())
    try:
        items = library.items(shoot)
        tree = sorted(f.name for f in library.export_files(shoot, items))
        assert tree == ["day1/IMG.CR2", "day1/IMG.JPG", "day2/IMG.CR2", "day2/IMG.JPG"]
        files = library.export_files(shoot, items, flat=True)
        by_source = {f.source.relative_to(root).as_posix(): f.name for f in files}
        assert sorted(by_source.values()) == ["IMG (2).CR2", "IMG (2).JPG", "IMG.CR2", "IMG.JPG"]
        # пара осталась парой: у JPEG и RAW одной подпапки — одно имя
        for day in ("day1", "day2"):
            assert by_source[f"{day}/IMG.JPG"][:-4] == by_source[f"{day}/IMG.CR2"][:-4]
        report = copy_selection(files, root, tmp_path / "export")
        assert report.copied == 4
        assert sorted(p.name for p in (tmp_path / "export").iterdir()) == sorted(by_source.values())
    finally:
        library.close()


def test_atlas_selection_exports_across_shoots(tmp_path: Path) -> None:
    """Выборка из Атласа: кадры двух съёмок, чьи имена совпадают без учёта регистра, — каждая
    в своей папке (« (2)» у второй), RAW — со своим JPEG; «в одну папку» — пары остаются парами;
    кадра, которого больше нет, — в gone; копировать внутрь любой из съёмок нельзя."""
    from photoranker.pipeline.defaults import default_pipeline
    from photoranker.web.library import Library, copy_selection
    from tests.conftest import write_jpeg

    roots = [tmp_path / "Свадьба", tmp_path / "свадьба-копия"]
    for root, picture in zip(roots, ("astronaut", "coffee"), strict=True):
        write_jpeg(root / "IMG.JPG", real_rgb(picture))
        (root / "IMG.CR2").write_bytes(b"II*\x00" + os.urandom(4000))
        write_jpeg(root / "other.jpg", real_rgb(picture)[::2, ::2])
    db = tmp_path / "catalog.db"
    with Catalog(db) as catalog:
        shoots = [
            ingest_directory(catalog, root, name)[0]
            for root, name in zip(roots, ("Свадьба", "СВАДЬБА"), strict=True)
        ]
    library = Library(db, default_pipeline())
    try:
        ids = {
            s.id: [i.record.id for i in library.items(s) if i.location.rel_path == "IMG.JPG"]
            for s in shoots
        }
        chosen = {sid: [*pids, "нет-такого"] for sid, pids in ids.items()}
        plan = library.export_photos(chosen)
        assert (plan.photos, plan.gone) == (2, 2)
        assert sorted(f.name for f in plan.files) == [
            "СВАДЬБА (2)/IMG.CR2",
            "СВАДЬБА (2)/IMG.JPG",
            "Свадьба/IMG.CR2",
            "Свадьба/IMG.JPG",
        ]
        flat = library.export_photos(chosen, flat=True)
        by_source = {f.source: f.name for f in flat.files}
        assert sorted(by_source.values()) == ["IMG (2).CR2", "IMG (2).JPG", "IMG.CR2", "IMG.JPG"]
        for root in roots:
            assert by_source[root / "IMG.JPG"][:-4] == by_source[root / "IMG.CR2"][:-4]
        # одна съёмка — имена как в ней, без папки съёмки
        one = library.export_photos({shoots[0].id: ids[shoots[0].id]})
        assert sorted(f.name for f in one.files) == ["IMG.CR2", "IMG.JPG"]
        with pytest.raises(ValueError):
            copy_selection(plan.files, plan.roots, roots[1] / "out")
        report = copy_selection(plan.files, plan.roots, tmp_path / "export")
        assert report.copied == 4
        assert (tmp_path / "export/СВАДЬБА (2)/IMG.CR2").read_bytes() == (
            roots[1] / "IMG.CR2"
        ).read_bytes()
    finally:
        library.close()
