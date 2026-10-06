"""Сессия разметки одной съёмки одним разметчиком — логика страницы без HTTP.

Источник истины — файл разметки CSV (docs/LABELING.md): страница читает и пишет его же,
так что `photoranker labels check` и `agree` работают с тем, что размечено в браузере,
а файл можно открыть и в табличном редакторе. Порядок и состав кадров — из каталога.

Сохранение — целиком, с номером ревизии: если файл сохранила другая вкладка, запрос со
старой ревизией отклоняется, а не затирает чужие изменения. Перед первой записью за
сессию прежний файл копируется в <имя>.csv.bak.
"""

import shutil
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from photoranker.domain.photo import PhotoLocation, PhotoRecord, Shoot
from photoranker.labels.check import check_labels
from photoranker.labels.csvio import read_draft, write_draft
from photoranker.labels.model import (
    DEFECT_TITLES,
    GRADE_TITLES,
    RULES_VERSION,
    Defect,
    DraftLabel,
    Grade,
    Issue,
    Level,
    ShootLabels,
)
from photoranker.storage.catalog import Catalog

MAX_COMMENT = 1000


class StaleRevisionError(Exception):
    def __init__(self, current: int) -> None:
        super().__init__(f"разметка уже сохранена с ревизией {current}")
        self.current = current


class InvalidLabelsError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class SessionPhoto:
    index: int
    location: PhotoLocation
    record: PhotoRecord
    path: Path


def _capture_time(record: PhotoRecord) -> str:
    taken = record.capture.captured_at
    return "" if taken is None else taken.strftime("%Y-%m-%d %H:%M:%S.%f")[:-4]


class LabelingSession:
    def __init__(
        self,
        shoot: Shoot,
        annotator: str,
        items: Sequence[tuple[PhotoLocation, PhotoRecord]],
        labels_path: Path,
    ) -> None:
        self.shoot = shoot
        self.annotator = annotator
        self.labels_path = labels_path
        self.photos = tuple(
            SessionPhoto(i, loc, rec, shoot.root / loc.rel_path)
            for i, (loc, rec) in enumerate(items)
        )
        self._lock = threading.Lock()
        self._revision = 0
        # Копия нужна только того файла, что был до сессии: если его не было, копировать нечего.
        self._backed_up = not labels_path.exists()
        self._load_issues: list[Issue] = []
        existing: dict[str, DraftLabel] = {}
        self._orphans: list[DraftLabel] = []
        if labels_path.exists():
            drafts, issues = read_draft(labels_path)
            self._load_issues = issues
            if drafts is None:
                raise InvalidLabelsError(
                    f"{labels_path} не читается как файл разметки: "
                    + "; ".join(str(i) for i in issues)
                )
            existing = {d.file: d for d in drafts}
        files = {p.location.rel_path for p in self.photos}
        self._orphans = [d for f, d in existing.items() if f not in files]
        self._labels: list[DraftLabel] = [
            existing.get(p.location.rel_path)
            or DraftLabel(p.location.rel_path, _capture_time(p.record), None, None, {}, "")
            for p in self.photos
        ]

    @classmethod
    def open(
        cls, catalog: Catalog, shoot_name: str, annotator: str, labels_path: Path | None = None
    ) -> LabelingSession:
        shoot = catalog.shoot_by_name(shoot_name)
        if shoot is None:
            raise KeyError(f"нет съёмки {shoot_name!r}; сначала: photoranker ingest ПАПКА")
        path = labels_path or Path("data") / "labels" / shoot_name / f"{annotator}.csv"
        return cls(shoot, annotator, catalog.shoot_photos(shoot.id), path)

    # --- чтение -------------------------------------------------------------------

    @property
    def revision(self) -> int:
        return self._revision

    def labels(self) -> list[DraftLabel]:
        with self._lock:
            return list(self._labels)

    def issues(self) -> list[Issue]:
        """Ошибки файла и предупреждения правил. Правила серии проверяются только у серий,
        где у всех кадров уже есть оценка: недоразмеченная серия — это работа в процессе."""
        with self._lock:
            return self._issues_locked()

    def _issues_locked(self) -> list[Issue]:
        issues = list(self._load_issues)
        issues.extend(
            Issue("error", None, d.file, "такого кадра нет в съёмке (строка сохранится как есть)")
            for d in self._orphans
        )
        groups: dict[int, list[DraftLabel]] = {}
        for label in self._labels:
            if label.series is not None:
                groups.setdefault(label.series, []).append(label)
        finished = [
            label.finished()
            for members in groups.values()
            if all(m.grade is not None for m in members)
            for label in members
        ]
        order = [label.file for label in self._labels if label.series is not None]
        issues += check_labels(
            ShootLabels(self.shoot.name, self.annotator, tuple(finished)),
            None if len(finished) != len(order) else order,
        )
        return issues

    def progress(self) -> dict[str, int]:
        with self._lock:
            return {
                "total": len(self._labels),
                "series": sum(label.series is not None for label in self._labels),
                "graded": sum(label.grade is not None for label in self._labels),
            }

    def snapshot(self) -> dict[str, Any]:
        """Всё, что нужно странице при загрузке."""
        with self._lock:
            labels = [label_json(label) for label in self._labels]
            issues = [issue_json(i) for i in self._issues_locked()]
            revision = self._revision
        return {
            "shoot": self.shoot.name,
            "annotator": self.annotator,
            "rulesVersion": RULES_VERSION,
            "file": str(self.labels_path),
            "revision": revision,
            "defects": [{"key": d.value, "title": DEFECT_TITLES[d]} for d in Defect],
            "grades": [{"value": g.value, "title": GRADE_TITLES[g]} for g in Grade],
            "photos": [
                {
                    "index": p.index,
                    "file": p.location.rel_path,
                    "time": _capture_time(p.record),
                    "width": p.record.size.width,
                    "height": p.record.size.height,
                }
                for p in self.photos
            ],
            "labels": labels,
            "issues": issues,
            "progress": self.progress(),
        }

    # --- запись -------------------------------------------------------------------

    def update(self, revision: int, payload: Sequence[Mapping[str, Any]]) -> int:
        """Заменить разметку целиком. Возвращает новую ревизию."""
        labels = self._validate(payload)
        with self._lock:
            if revision != self._revision:
                raise StaleRevisionError(self._revision)
            if not self._backed_up and self.labels_path.exists():
                shutil.copy2(self.labels_path, self.labels_path.with_suffix(".csv.bak"))
                self._backed_up = True
            write_draft(self.labels_path, [*labels, *self._orphans])
            self._labels = labels
            self._load_issues = []  # файл переписан из проверенных значений
            self._revision += 1
            return self._revision

    def _validate(self, payload: Sequence[Mapping[str, Any]]) -> list[DraftLabel]:
        if len(payload) != len(self.photos):
            raise InvalidLabelsError(f"ожидалось {len(self.photos)} кадров, пришло {len(payload)}")
        out: list[DraftLabel] = []
        for photo, item, current in zip(self.photos, payload, self._labels, strict=True):
            file = photo.location.rel_path
            if item.get("file") != file:
                raise InvalidLabelsError(f"кадр {photo.index}: ожидался {file!r}")
            series = item.get("series")
            if series is not None and (type(series) is not int or series < 1):
                raise InvalidLabelsError(f"{file}: серия должна быть целым ≥ 1 или пустой")
            grade = item.get("grade")
            if grade is not None and grade not in {g.value for g in Grade}:
                raise InvalidLabelsError(f"{file}: оценка должна быть 1–4 или пустой")
            defects: dict[Defect, Level] = {}
            for key, value in (item.get("defects") or {}).items():
                try:
                    defect = Defect(key)
                except ValueError:
                    raise InvalidLabelsError(f"{file}: неизвестный дефект {key!r}") from None
                if value not in {lv.value for lv in Level}:
                    raise InvalidLabelsError(f"{file}: уровень {key} должен быть 0, 1 или 2")
                if value:
                    defects[defect] = Level(value)
            comment = str(item.get("comment") or "").replace("\r", " ").replace("\n", " ")
            if len(comment) > MAX_COMMENT:
                raise InvalidLabelsError(f"{file}: комментарий длиннее {MAX_COMMENT} символов")
            out.append(
                DraftLabel(
                    file,
                    current.time,
                    series,
                    None if grade is None else Grade(grade),
                    defects,
                    comment.strip(),
                )
            )
        return out


def label_json(label: DraftLabel) -> dict[str, Any]:
    return {
        "file": label.file,
        "series": label.series,
        "grade": None if label.grade is None else label.grade.value,
        "defects": {d.value: lv.value for d, lv in label.defects.items()},
        "comment": label.comment,
    }


def issue_json(issue: Issue) -> dict[str, Any]:
    return {
        "severity": issue.severity,
        "row": issue.row,
        "file": issue.file,
        "message": issue.message,
        "text": str(issue),
    }
