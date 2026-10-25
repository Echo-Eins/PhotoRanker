"""Страницы миниатюр Атласа (docs/ATLAS.md, раздел 2): 4096 × 4096, 64 × 64 клеток по 64 px
(F0, а: 5 страниц и 5 вызовов отрисовки на 20 000 кадров).

Клетка кадра постоянна: номера раздаются по мере появления кадров и не сдвигаются, когда
в библиотеку добавляют более старые снимки, — иначе любая добавка перестраивала бы все
страницы. Убранные кадры оставляют дыры; дыр больше четверти — номера раздаются заново.

Миниатюра вписана в клетку с сохранением пропорций и лежит в её левом верхнем углу:
размер — `fit(w, h)`, ровно та же формула у страницы, поэтому координаты текстуры она
считает сама по ширине и высоте кадра.
"""

import contextlib
import hashlib
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

from PIL import Image

CELL = 64
PER_ROW = 64
PAGE = CELL * PER_ROW
PER_PAGE = PER_ROW * PER_ROW
SMALL = 16  # клетка уменьшенной страницы (1024², ≈ 300 КБ вместо ≈ 5 МБ)
BACKGROUND = (7, 9, 15)  # цвет пространства: край миниатюры не светится
QUALITY = 85


def fit(w: int, h: int) -> tuple[int, int]:
    """Размер миниатюры в клетке: длинная сторона — CELL, короткая — по пропорции (≥ 1)."""
    if w <= 0 or h <= 0:
        return CELL, CELL
    if w >= h:
        return CELL, max(1, round(CELL * h / w))
    return max(1, round(CELL * w / h)), CELL


class Cells:
    """Постоянные номера клеток кадров (`cells.json` в каталоге Атласа)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.index: dict[str, int] = {}
        if path.is_file():
            self.index = {k: int(v) for k, v in json.loads(path.read_text()).items()}

    def assign(self, ids: Iterable[str]) -> bool:
        """Раздать номера новым кадрам; дыр больше четверти — заново. True — что-то изменилось."""
        ids = list(dict.fromkeys(ids))
        alive = set(ids)
        changed = False
        holes = sum(1 for k in self.index if k not in alive)
        if self.index and holes > len(self.index) // 4:
            self.index = {}
            changed = True
        for k in [k for k in self.index if k not in alive]:
            del self.index[k]  # номер остаётся дырой: соседи не сдвигаются
            changed = True
        nxt = max(self.index.values(), default=-1) + 1
        for pid in ids:
            if pid not in self.index:
                self.index[pid] = nxt
                nxt += 1
                changed = True
        if changed:
            self.save()
        return changed

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.index))
        tmp.replace(self.path)

    def pages(self) -> int:
        return (max(self.index.values(), default=-1) + PER_PAGE) // PER_PAGE

    def page_members(self, page: int) -> dict[int, str]:
        lo, hi = page * PER_PAGE, (page + 1) * PER_PAGE
        return {c: pid for pid, c in self.index.items() if lo <= c < hi}


def thumb_path(root: Path, photo_id: str) -> Path:
    return root / "thumbs" / photo_id[:2] / f"{photo_id}.jpg"


def make_thumb(source: str, orientation: int, w: int, h: int, out: str) -> str:
    """Миниатюра 64 px (в отдельном процессе пула): JPEG — декодированием сразу в 1/8."""
    from photoranker.domain.photo import Orientation
    from photoranker.web.previews import render_preview

    img = render_preview(Path(source), Orientation(orientation), CELL)
    fw, fh = fit(w, h)
    if img.size != (fw, fh):
        img = img.resize((fw, fh), Image.Resampling.LANCZOS)
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    img.save(tmp, format="JPEG", quality=90)
    os.replace(tmp, target)
    return out


def page_version(root: Path, members: Mapping[int, str]) -> str:
    """Версия страницы — по её кадрам и тому, у кого миниатюра уже есть (страница, собранная
    до миниатюр, — другая версия). id кадра — хэш содержимого: размеры с ним не меняются."""
    text = "|".join(
        f"{c}:{pid}:{int(thumb_path(root, pid).is_file())}" for c, pid in sorted(members.items())
    )
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def page_path(root: Path, page: int, version: str, *, small: bool = False) -> Path:
    """Страница; small — уменьшенная копия (клетка SMALL px): её клиент грузит первой."""
    return root / "pages" / f"{page}-{version}{'-s' if small else ''}.jpg"


def read_index(root: Path) -> dict[int, str]:
    """Собранные страницы и их версии (пишет задание: запрос Атласа не обходит миниатюры)."""
    path = root / "pages" / "index.json"
    if not path.is_file():
        return {}
    try:
        return {int(k): str(v) for k, v in json.loads(path.read_text()).items()}
    except ValueError, OSError:
        return {}


def write_index(root: Path, index: Mapping[int, str]) -> None:
    path = root / "pages" / "index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({str(k): v for k, v in sorted(index.items())}))
    tmp.replace(path)


def build_page(root: Path, page: int, members: Mapping[int, str]) -> tuple[Path, str]:
    """Собрать страницу из готовых миниатюр (недостающие — фоном)."""
    version = page_version(root, members)
    out = page_path(root, page, version)
    small = page_path(root, page, version, small=True)
    if out.is_file():
        if not small.is_file():  # собрана до уменьшенных копий
            with Image.open(out) as big:
                _save_small(big, small)
        return out, version
    canvas = Image.new("RGB", (PAGE, PAGE), BACKGROUND)
    for cell, pid in members.items():
        local = cell - page * PER_PAGE
        x, y = (local % PER_ROW) * CELL, (local // PER_ROW) * CELL
        thumb = thumb_path(root, pid)
        if not thumb.is_file():
            continue
        with Image.open(thumb) as t:
            canvas.paste(t.convert("RGB"), (x, y))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    canvas.save(tmp, format="JPEG", quality=QUALITY, optimize=True)
    os.replace(tmp, out)
    _save_small(canvas, small)
    # прежние версии этой страницы больше не нужны
    for old in out.parent.glob(f"{page}-*.jpg"):
        if old not in (out, small):
            old.unlink(missing_ok=True)
    return out, version


def _save_small(page: Image.Image, out: Path) -> None:
    """Уменьшенная страница: те же клетки по SMALL px (в 16 раз легче) — карточки появляются
    сразу, полная страница приходит следом."""
    side = PAGE * SMALL // CELL
    img = page.convert("RGB").resize((side, side), Image.Resampling.BOX)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    img.save(tmp, format="JPEG", quality=QUALITY, optimize=True)
    os.replace(tmp, out)


def ensure_thumbs(
    root: Path,
    items: Sequence[tuple[str, str, int, int, int]],
    *,
    workers: int,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> int:
    """Миниатюры кадров (id, исходный файл, ориентация, w, h), которых ещё нет, — пулом
    процессов. Возвращает число сделанных."""
    todo = [it for it in items if not thumb_path(root, it[0]).is_file()]
    if not todo:
        return 0
    done = 0
    if workers <= 1:
        for pid, src, orient, w, h in todo:
            if cancelled and cancelled():
                break
            # нечитаемый кадр: клетка останется фоном
            with contextlib.suppress(Exception):
                make_thumb(src, orient, w, h, str(thumb_path(root, pid)))
            done += 1
            if progress and done % 200 == 0:
                progress(done, len(todo))
        return done
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from photoranker.pipeline.limits import watch_parent

    with ProcessPoolExecutor(
        max_workers=workers, initializer=watch_parent, initargs=(os.getpid(),)
    ) as pool:
        futures = [
            pool.submit(make_thumb, src, orient, w, h, str(thumb_path(root, pid)))
            for pid, src, orient, w, h in todo
        ]
        for _ in as_completed(futures):
            if cancelled and cancelled():
                for rest in futures:
                    rest.cancel()
                break
            done += 1
            if progress and done % 200 == 0:
                progress(done, len(todo))
    return done
