"""Как решала система (docs/SERVER.md, раздел 11, «Журнал решений»): ход выбора по шагам.

Система ведёт себя как агент, а не как конвейер: наблюдатели (нейросети и измерения) видят
кадр, судья (правила и веса) ставит итог и объясняет его, а в спорной серии — где лучший не
отличается от равноценных — сам не решает и зовёт консультанта (визуально-языковую модель).
Ответ консультанта проверяется тем же вопросом с кадрами в обратном порядке; не совпал —
решает человек. Решения и несогласия человека записываются и идут в калибровку.

Здесь это собирается из того, что сервер и так хранит: результаты стадий с временем и
устройством, серии, оценка съёмки, ответы модели, решения и несогласия, задания. Ничего не
пересчитывается — журнал показывает ровно то, на чём стоит выбор.

- photo_trace — шаги для одного кадра: кто что увидел, что решил судья, сомнение, консультант,
  человек, итог; у шага — исполнитель, статус (готово, ждёт, ошибка, пропущен), время и
  устройство. Пока идёт анализ, недостающие шаги — «ждёт», а над ними — текущее задание.
- journal — хроника съёмки по времени: что прислали, кто посмотрел сколько кадров, серии,
  оценка и сомнения судьи, ответы консультанта, правки и решения человека, задания.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from photoranker.analysis import findings as rules
from photoranker.analysis import vlm
from photoranker.domain.decisions import Decision, Disagreement
from photoranker.domain.exposure import ExposureReport
from photoranker.domain.findings import FEATURE_TEXT
from photoranker.domain.photo import PhotoId, Shoot, ShootId
from photoranker.domain.ranking import SeriesRanking, ShootRanking, VlmChoice, candidates_key
from photoranker.domain.series import Embedding, SeriesSet
from photoranker.domain.sharpness import FaceProbes, FocusReport, SharpnessMap
from photoranker.domain.subjects import Detections, Faces, Poses, Subjects
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.stage import PhotoStage
from photoranker.server.manifest import (
    SystemVote,
    effect,
    final_values,
    finding_text,
    system_votes,
)
from photoranker.storage.catalog import Catalog, StoredArtifact, photo_scope, shoot_scope
from photoranker.storage.codec import decode

type Kind = Literal["model", "measure", "rule", "judge", "consultant", "human", "system"]
type Status = Literal["ok", "error", "pending", "blocked", "skipped", "waiting", "running"]

RULES = rules.FindingParams()


@dataclass(frozen=True, slots=True)
class Actor:
    name: str  # кто: «YOLO26-seg», «Судья»
    kind: Kind
    what: str  # за что отвечает — одной строкой


# исполнитель каждой роли конвейера: нейросеть, измерение (алгоритм) или правила
ACTORS: Mapping[str, Actor] = {
    "sharpness_map": Actor(
        "Карта резкости", "measure", "края по плиткам всего кадра, без нейросети"
    ),
    "face_detections": Actor("YuNet", "model", "находит лица"),
    "faces": Actor("FaceMesh", "model", "точки лица: открыты ли глаза, улыбка, поворот головы"),
    "face_probes": Actor("Пробы лиц", "measure", "резкость лиц в полном разрешении"),
    "face_embeddings": Actor("SFace", "model", "узнаёт одного и того же человека в разных кадрах"),
    "detections": Actor("YOLO26-seg", "model", "люди, животные, предметы и их силуэты"),
    "poses": Actor("YOLO26-pose", "model", "позы людей: суставы, обрезка по суставу"),
    "animals": Actor("RTMPose AP-10K", "model", "позы и глаза животных"),
    "subjects": Actor("Сборка объектов", "rule", "сводит ответы моделей в объекты кадра"),
    "focus": Actor("Цели фокуса", "measure", "резкость того, что важно: глаз, лицо, объект"),
    "exposure": Actor("Экспозиция", "measure", "яркость главного объекта и фона, выбитое"),
    "embedding": Actor("DINOv2", "model", "отпечаток кадра: какие кадры — один момент"),
    "semantic": Actor("SigLIP 2", "model", "смысл кадра: темы, сгустки, поиск по словам"),
    "series": Actor("Серии", "rule", "группы кадров одного момента: сходство, время, люди"),
    "ranking": Actor("Судья", "judge", "правила и веса: лучший, запасной, брак — с причиной"),
}
JUDGE = ACTORS["ranking"]
CONSULTANT = Actor("Консультант", "consultant", "визуально-языковая модель: выбор по смыслу")
HUMAN = Actor("Человек", "human", "последнее слово; несогласия идут в калибровку")
SYSTEM = Actor("Сервер", "system", "задания, загрузка, хранение")

KIND_TEXT: Mapping[str, str] = {
    "model": "нейросеть",
    "measure": "измерение",
    "rule": "правила",
    "judge": "судья",
    "consultant": "консультант",
    "human": "человек",
    "system": "сервер",
}

LABEL_RU: Mapping[str, str] = {  # классы COCO детектора — по-русски
    "person": "человек",
    "bicycle": "велосипед",
    "car": "машина",
    "motorcycle": "мотоцикл",
    "airplane": "самолёт",
    "bus": "автобус",
    "train": "поезд",
    "truck": "грузовик",
    "boat": "лодка",
    "traffic light": "светофор",
    "fire hydrant": "гидрант",
    "stop sign": "знак «стоп»",
    "parking meter": "паркомат",
    "bench": "скамейка",
    "bird": "птица",
    "cat": "кошка",
    "dog": "собака",
    "horse": "лошадь",
    "sheep": "овца",
    "cow": "корова",
    "elephant": "слон",
    "bear": "медведь",
    "zebra": "зебра",
    "giraffe": "жираф",
    "backpack": "рюкзак",
    "umbrella": "зонт",
    "handbag": "сумка",
    "tie": "галстук",
    "suitcase": "чемодан",
    "frisbee": "фрисби",
    "skis": "лыжи",
    "snowboard": "сноуборд",
    "sports ball": "мяч",
    "kite": "воздушный змей",
    "baseball bat": "бита",
    "baseball glove": "перчатка",
    "skateboard": "скейтборд",
    "surfboard": "доска для сёрфинга",
    "tennis racket": "ракетка",
    "bottle": "бутылка",
    "wine glass": "бокал",
    "cup": "чашка",
    "fork": "вилка",
    "knife": "нож",
    "spoon": "ложка",
    "bowl": "миска",
    "banana": "банан",
    "apple": "яблоко",
    "sandwich": "бутерброд",
    "orange": "апельсин",
    "broccoli": "брокколи",
    "carrot": "морковь",
    "hot dog": "хот-дог",
    "pizza": "пицца",
    "donut": "пончик",
    "cake": "торт",
    "chair": "стул",
    "couch": "диван",
    "potted plant": "растение",
    "bed": "кровать",
    "dining table": "стол",
    "toilet": "унитаз",
    "tv": "телевизор",
    "laptop": "ноутбук",
    "mouse": "мышь",
    "remote": "пульт",
    "keyboard": "клавиатура",
    "cell phone": "телефон",
    "microwave": "микроволновка",
    "oven": "духовка",
    "toaster": "тостер",
    "sink": "раковина",
    "refrigerator": "холодильник",
    "book": "книга",
    "clock": "часы",
    "vase": "ваза",
    "scissors": "ножницы",
    "teddy bear": "плюшевый мишка",
    "hair drier": "фен",
    "toothbrush": "зубная щётка",
}
LEVEL_RU: Mapping[str, str] = {
    "eye": "глаз",
    "face": "лицо",
    "head": "голова",
    "body": "тело",
    "object": "объект",
    "salient": "заметное место",
    "frame": "весь кадр",
}
EYES_RU: Mapping[str, str] = {
    "open": "глаза открыты",
    "closed": "глаза закрыты",
    "half": "глаза полузакрыты",
    "wink": "подмигивает",
    "unknown": "глаза не оценить",
}
CUT_RU: Mapping[str, str] = {
    "similarity": "не похож на конец прежней серии",
    "scale": "сменилась крупность людей",
    "composition": "сменился состав группы",
    "orientation": "другая ориентация кадра",
    "edit": "так решил человек",
}
OUTCOME_RU: Mapping[str, str] = {
    "best": "лучший",
    "equal": "равноценен лучшему",
    "spare": "запасной",
    "weak": "слабее лучшего",
    "reject": "брак",
}
VALUE_RU: Mapping[str, str] = {
    "best": "лучший",
    "keep": "оставить",
    "review": "спорный — посмотреть",
    "reject": "брак",
    "duplicate": "дубликат",
}
CHOICE_RU: Mapping[str, str] = {"best": "лучший", "keep": "оставить", "reject": "брак"}
JOB_RU: Mapping[str, str] = {
    "ingest": "импорт",
    "analyze": "анализ",
    "assess": "пересчёт оценки",
    "refine": "вопрос консультанту",
    "groups": "группы",
    "atlas": "Атлас",
    "export": "экспорт",
    "gc": "очистка",
    "restore": "восстановление",
}


def frames(n: int) -> str:
    """«1 кадр», «2 кадра», «5 кадров»."""
    tail = n % 100
    word = (
        "кадров"
        if 11 <= tail <= 14
        else {1: "кадр", 2: "кадра", 3: "кадра", 4: "кадра"}.get(n % 10, "кадров")
    )
    return f"{n} {word}"


def _num(v: float | None, digits: int = 2) -> str:
    return "—" if v is None else f"{v:.{digits}f}".replace(".", ",")


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{round(100 * v)} %"


def _seconds(s: float | None) -> str:
    if s is None:
        return ""
    return f"{s * 1000:.0f} мс" if s < 1 else f"{s:.1f} с".replace(".", ",")


def _step(
    sid: str,
    stage: str,
    actor: Actor,
    status: Status,
    summary: str,
    details: Sequence[str] = (),
    *,
    artifact: StoredArtifact | None = None,
    at: str | None = None,
) -> dict[str, Any]:
    return {
        "id": sid,
        "stage": stage,  # perception, series, judge, doubt, consultant, human, final
        "actor": actor.name,
        "kind": actor.kind,
        "kindText": KIND_TEXT[actor.kind],
        "what": actor.what,
        "status": status,
        "summary": summary,
        "details": list(details),
        "seconds": None if artifact is None else round(artifact.elapsed_s, 4),
        "device": None if artifact is None else artifact.device,
        "implementation": None if artifact is None else artifact.implementation,
        "at": at if at is not None else (None if artifact is None else artifact.created_at),
    }


# ---- что увидел каждый наблюдатель ----


def _perceived(role: str, value: Any) -> tuple[str, list[str]]:
    """Ответ стадии словами: строка итога и подробности."""
    if role == "sharpness_map" and isinstance(value, SharpnessMap):
        rows, cols = value.grid
        return f"карта {rows}×{cols} плиток по {value.tile} px", []
    if role == "face_detections" and isinstance(value, Faces):
        n = len(value.items)
        return (f"лиц: {n}" if n else "лиц нет"), [
            f"лицо №{k + 1}: уверенность {_pct(f.score)}" for k, f in enumerate(value.items)
        ]
    if role == "faces" and isinstance(value, Faces):
        if not value.items:
            return "лиц нет", []
        parts = []
        details = []
        for k, f in enumerate(value.items):
            state = rules.face_eyes_state(f, RULES)
            parts.append(f"№{k + 1} — {EYES_RU.get(state, state)}")
            extra = []
            if f.smile is not None:
                extra.append(f"улыбка {_pct(f.smile)}")
            if f.head_pose is not None:
                extra.append(f"поворот {f.head_pose.yaw:.0f}°")
            for side, eye in (("правый", f.eye_right), ("левый", f.eye_left)):
                if eye is not None and eye.openness is not None:
                    extra.append(f"{side} глаз открыт на {_pct(eye.openness)}")
            if extra:
                details.append(f"лицо №{k + 1}: " + ", ".join(extra))
        return "; ".join(parts), details
    if role == "face_probes" and isinstance(value, FaceProbes):
        k = sum(1 for x in value.items if x is not None)
        if not value.items:
            return "лиц нет — проб нет", []
        return f"пробы в полном разрешении: {k} из {len(value.items)} лиц", []
    if role == "detections" and isinstance(value, Detections):
        if not value.items:
            return "ничего не найдено", []
        counts = Counter(LABEL_RU.get(d.label, d.label) for d in value.items)
        return "найдено: " + ", ".join(
            f"{label} ×{n}" if n > 1 else label for label, n in counts.most_common()
        ), [f"{LABEL_RU.get(d.label, d.label)}: {_pct(d.score)}" for d in value.items[:8]]
    if role == "poses" and isinstance(value, Poses):
        return (f"поз людей: {len(value.items)}" if value.items else "людей с позой нет"), []
    if role == "animals":
        items = getattr(value, "items", ())
        return (f"животных с позой: {len(items)}" if items else "животных нет"), []
    if role == "subjects" and isinstance(value, Subjects):
        if not value.items:
            return "объектов нет: судить будет весь кадр", []
        top = value.items[0]
        who = LABEL_RU.get(top.label, top.label)
        return (
            f"объектов: {len(value.items)}; заметнее всех — {who} №{top.index + 1}"
            f" (заметность {_pct(top.prominence)})"
        ), [
            f"№{s.index + 1}: {LABEL_RU.get(s.label, s.label)}, заметность {_pct(s.prominence)}"
            + (", лицо найдено" if s.face is not None else "")
            for s in value.items[:6]
        ]
    if role == "focus" and isinstance(value, FocusReport):
        main = rules.main_target(value, RULES)
        frame = f"весь кадр: σ краёв {_num(value.frame.edge_sigma)} px"
        if main is None:
            return "цели не найдены — резкость по всему кадру", [frame]
        level = LEVEL_RU.get(main.target.level.name.lower(), main.target.level.name.lower())
        who = "" if main.target.subject is None else f" (объект №{main.target.subject + 1})"
        return f"главная цель — {level}{who}: σ краёв {_num(main.edge_sigma_frame)} px", [
            frame,
            f"целей измерено: {len(value.targets)}",
        ]
    if role == "exposure" and isinstance(value, ExposureReport):
        tones = value.frame
        details = [
            f"объект №{s.subject + 1}: яркость {_num(t.p50)}"
            for s in value.subjects
            if (t := s.face or s.body) is not None
        ][:4]
        return (
            f"яркость кадра {_num(tones.p50)}; выбито {_pct(tones.clipped)},"
            f" провалено {_pct(tones.crushed)}"
        ), details
    if role in ("embedding", "semantic") and isinstance(value, Embedding):
        what = "сравнения с соседями" if role == "embedding" else "тем и поиска по словам"
        return f"отпечаток из {len(value.vector)} чисел — для {what}", []
    if role == "face_embeddings":
        items = getattr(value, "items", ())
        return f"отпечатков лиц: {len(items)}", []
    return "готово", []


def _load(stage_output: type[Any], a: StoredArtifact) -> Any:
    try:
        return decode(stage_output, a.payload) if a.payload is not None else None
    except Exception:  # журнал не должен падать из-за старой или чужой записи
        return None


def _active_jobs(catalog: Catalog, shoot: ShootId) -> list[dict[str, Any]]:
    rows = catalog.fetch(
        "SELECT id, kind, state, done, total, message FROM jobs"
        " WHERE shoot_id = ? AND state IN ('queued', 'running') ORDER BY id",
        (shoot,),
    )
    return [
        {
            "id": r["id"],
            "kind": r["kind"],
            "kindText": JOB_RU.get(r["kind"], r["kind"]),
            "state": r["state"],
            "done": r["done"],
            "total": r["total"],
            "message": r["message"],
        }
        for r in rows
    ]


def _shoot_value[T](
    catalog: Catalog, shoot: ShootId, display: Pipeline, role: str, tp: type[T]
) -> tuple[T | None, StoredArtifact | None]:
    if not display.has(role):
        return None, None
    a = catalog.artifact(shoot_scope(shoot), role, display.fingerprint(role))
    if a is None or a.status != "ok" or a.payload is None:
        return None, a
    return _load(tp, a), a


def _device_names(catalog: Catalog) -> dict[str, str]:
    return {r["id"]: r["name"] for r in catalog.fetch("SELECT id, name FROM devices")}


def _photo_name(names: Mapping[PhotoId, str], rel: Mapping[PhotoId, str], pid: str) -> str:
    p = PhotoId(pid)
    full = names.get(p) or rel.get(p) or pid[:8]
    return full.rsplit("/", 1)[-1]


def _rel_paths(catalog: Catalog, shoot: ShootId) -> dict[PhotoId, str]:
    out: dict[PhotoId, str] = {}
    for r in catalog.fetch(
        "SELECT photo_id, min(rel_path) AS p FROM photo_locations WHERE shoot_id = ?"
        " GROUP BY photo_id",
        (shoot,),
    ):
        out[PhotoId(r["photo_id"])] = r["p"]
    return out


def _consult_text(c: VlmChoice, label: str, ids: Sequence[str], name: Any) -> tuple[str, list[str]]:
    """Ответ консультанта и проверка словами."""
    best = ids.index(c.best) + 1 if c.best in ids else 0
    summary = f"{label}: лучший — кадр {best} ({name(c.best)}): «{c.reason}»"
    details = [f"модель {c.model}, вопрос версии {c.prompt_version}"]
    if c.check is not None:
        check = ids.index(c.check) + 1 if c.check in ids else 0
        details.append(
            f"проверка — те же кадры в обратном порядке: снова кадр {check}"
            if c.check == c.best
            else f"проверка — те же кадры в обратном порядке: кадр {check} ({name(c.check)})"
        )
    details.append(
        "совпало — выбор принят"
        if c.agreed
        else "не совпало — модель не определилась, решает человек"
    )
    return summary, details


# ---- кадр ----


def photo_trace(
    catalog: Catalog,
    display: Pipeline,
    shoot: Shoot,
    photo_id: str,
    *,
    names: Mapping[PhotoId, str],
    vlm_model: str | None,
) -> dict[str, Any]:
    """Шаги выбора для одного кадра (см. модуль). KeyError — кадра в съёмке нет."""
    pid = PhotoId(photo_id)
    if (
        catalog.fetch_one(
            "SELECT 1 FROM photo_locations WHERE shoot_id = ? AND photo_id = ?", (shoot.id, pid)
        )
        is None
    ):
        raise KeyError(f"в съёмке нет кадра {photo_id}")
    rel = _rel_paths(catalog, shoot.id)

    def name(p: str) -> str:
        return _photo_name(names, rel, p)

    jobs = _active_jobs(catalog, shoot.id)
    analyzing = any(j["kind"] in ("analyze", "assess", "ingest") for j in jobs)
    steps: list[dict[str, Any]] = []

    # 1. наблюдатели — покадровые стадии в порядке конвейера
    states: dict[str, Status] = {}
    for stage in display.order:
        if not isinstance(stage, PhotoStage):
            continue
        role = stage.provides.name
        actor = ACTORS.get(role, Actor(role, "measure", stage.implementation))
        a = catalog.artifact(photo_scope(pid), role, display.fingerprint(role))
        if a is None:
            failed_input = any(states.get(d.name) in ("error", "blocked") for d in stage.requires)
            status: Status = "blocked" if failed_input else ("running" if analyzing else "pending")
            text = (
                "не считается: вход с ошибкой"
                if failed_input
                else ("ждёт: идёт анализ съёмки" if analyzing else "ещё не считалось")
            )
            states[role] = status
            steps.append(_step(role, "perception", actor, status, text))
            continue
        if a.status == "error":
            states[role] = "error"
            steps.append(_step(role, "perception", actor, "error", a.error or "ошибка", artifact=a))
            continue
        states[role] = "ok"
        summary, details = _perceived(role, _load(stage.provides.output, a))
        steps.append(_step(role, "perception", actor, "ok", summary, details, artifact=a))

    # 2. серия
    series_set, series_a = _shoot_value(catalog, shoot.id, display, "series", SeriesSet)
    mine = None
    if series_set is not None:
        mine = next((s for s in series_set.items if pid in s.photos), None)
    if display.has("series"):
        actor = ACTORS["series"]
        if mine is None:
            status = "running" if analyzing else "pending"
            text = "кадр ещё не в серии: серии считаются, когда готовы все кадры"
            steps.append(_step("series", "series", actor, status, text, artifact=series_a))
        else:
            pos = mine.photos.index(pid) + 1
            details = []
            if mine.boundary is not None:
                b = mine.boundary
                why = CUT_RU.get(b.cut, b.cut)
                if b.similarity is not None and mine.threshold is not None:
                    why += (
                        f": сходство с прежней серией {_num(b.similarity)}"
                        f" при пороге съёмки {_num(mine.threshold)}"
                    )
                details.append(f"отделена от предыдущей — {why}")
            elif len(series_set.items) > 1 if series_set else False:
                details.append("первая серия своей камеры")
            details.append(f"сходство соседних кадров внутри — {_num(mine.cohesion)}")
            if mine.weakest is not None:
                details.append(f"самый непохожий кадр серии — {_num(mine.weakest)}")
            size = len(mine.photos)
            text = (
                "одиночный кадр: сравнивать не с чем"
                if size == 1
                else f"серия №{mine.index + 1}: {frames(size)}, этот — {pos}-й по времени"
            )
            steps.append(_step("series", "series", actor, "ok", text, details, artifact=series_a))

    # 3. судья, его сомнение, консультант
    raw, ranking_a = _shoot_value(catalog, shoot.id, display, "ranking", ShootRanking)
    choices = catalog.vlm_choices(shoot.id)
    answers = {c.key: (c, at) for c, at in catalog.vlm_answers(shoot.id)}
    members: list[dict[str, Any]] = []
    series_votes: dict[PhotoId, SystemVote] = {}
    if display.has("ranking"):
        if raw is None:
            status = "running" if analyzing else "pending"
            steps.append(
                _step(
                    "judge",
                    "judge",
                    JUDGE,
                    status,
                    "оценки ещё нет: ждёт серий и измерений",
                    artifact=ranking_a,
                )
            )
        else:
            applied = vlm.apply(raw, choices)
            raw_series = next(
                (s for s in raw.items if any(v.photo == pid for v in s.verdicts)), None
            )
            series = next(
                (s for s in applied.items if any(v.photo == pid for v in s.verdicts)), None
            )
            if series is None or raw_series is None:
                steps.append(
                    _step(
                        "judge",
                        "judge",
                        JUDGE,
                        "pending",
                        "кадр пришёл после оценки — она пересчитается",
                        artifact=ranking_a,
                    )
                )
            else:
                subjects = {
                    v.photo: s
                    for v in series.verdicts
                    if (s := _subjects(catalog, display, v.photo)) is not None
                }
                votes = system_votes(applied, subjects)
                vote, _ = votes[pid]
                series_votes = {v.photo: votes[v.photo][0] for v in series.verdicts}
                verdict = next(v for v in series.verdicts if v.photo == pid)
                details = []
                if verdict.outcome is not None:
                    details.append(
                        "исход: " + OUTCOME_RU.get(verdict.outcome.value, verdict.outcome.value)
                    )
                if verdict.analyzed and len(series.verdicts) > 1:
                    details.append(
                        f"место {verdict.rank} из {len(series.verdicts)},"
                        f" балл {_num(verdict.score)}"
                    )
                for f in verdict.findings:
                    e = effect(f, verdict)
                    tag = {"reject": "брак", "warn": "снижает балл", "info": "пометка"}[e]
                    details.append(
                        f"находка: {finding_text(f, subjects.get(pid))},"
                        f" сила {_pct(f.severity)} — {tag}"
                    )
                strongest = sorted(verdict.contributions, key=lambda c: -abs(c.amount))
                for c in strongest[:4]:
                    if abs(c.amount) < 0.005:
                        continue
                    sign = "+" if c.amount > 0 else "−"
                    details.append(
                        f"вклад: {FEATURE_TEXT.get(c.feature, c.feature)}"
                        f" {sign}{_num(abs(c.amount))}"
                    )
                steps.append(
                    _step(
                        "judge",
                        "judge",
                        JUDGE,
                        "ok",
                        f"{VALUE_RU.get(vote.value, vote.value)}: {vote.reason}",
                        details,
                        artifact=ranking_a,
                    )
                )
                members.extend(
                    {
                        "id": v.photo,
                        "name": name(v.photo),
                        "rank": v.rank,
                        "outcome": None if v.outcome is None else v.outcome.value,
                        "score": round(v.score, 3) if v.analyzed else None,
                        "value": votes[v.photo][0].value,
                        "self": v.photo == pid,
                    }
                    for v in series.verdicts
                )
                steps += _doubt_and_consultant(raw_series, raw, answers, vlm_model, jobs, name)

    # 4. человек
    decisions = catalog.decisions(shoot.id)
    times = catalog.decision_times(shoot.id)
    devices = _device_names(catalog)
    mine_d = decisions.get(pid, Decision())
    details = []
    feedback = [x for x in catalog.feedback(shoot.id) if x.photo == pid or x.other == pid]
    for fb in feedback:
        if fb.kind is Disagreement.PREFER and fb.photo == pid:
            details.append(
                f"не согласен с судьёй: этот лучше, чем {name(fb.other or '')}"
                " — пара для калибровки"
            )
        elif fb.kind is Disagreement.PREFER:
            details.append(
                f"не согласен с судьёй: {name(fb.photo)} лучше этого — пара для калибровки"
            )
        else:
            details.append("не согласен с судьёй: это не брак — метка для калибровки")
    if mine_d.is_default and not feedback:
        steps.append(_step("human", "human", HUMAN, "waiting", "ещё не смотрел этот кадр"))
    else:
        parts = []
        if mine_d.choice is not None:
            parts.append(CHOICE_RU[mine_d.choice.value])
        if mine_d.rating:
            parts.append("★" * mine_d.rating)
        if mine_d.color is not None:
            parts.append(f"метка {mine_d.color.value}")
        at, device = times.get(pid, (None, None))
        who = devices.get(device or "", "этот компьютер" if device in (None, "local") else device)
        text = (", ".join(parts) or "только несогласие") + (f" — {who}" if parts else "")
        steps.append(_step("human", "human", HUMAN, "ok", text, details, at=at))

    # 5. итог — тем же правилом, что манифест: выбор человека главнее, его «лучший» в серии
    # снимает лучших системы без своего решения
    final: dict[str, Any] | None = None
    if series_votes:
        series_of = {p: tuple(series_votes) for p in series_votes}
        value = final_values(series_votes, decisions, series_of)[pid]
        source = "решение человека" if mine_d.choice is not None else "решение системы"
        final = {"value": value, "text": VALUE_RU.get(value, value), "source": source}
        steps.append(
            _step(
                "final",
                "final",
                HUMAN if mine_d.choice is not None else JUDGE,
                "ok",
                f"итог: {VALUE_RU.get(value, value)} — {source}",
            )
        )
    return {
        "shoot": shoot.id,
        "photo": pid,
        "name": name(pid),
        "revision": shoot.revision,
        "jobs": jobs,
        "steps": steps,
        "series": members,
        "final": final,
        "actors": {k: {"name": a.name, "kind": a.kind, "what": a.what} for k, a in ACTORS.items()},
    }


def _subjects(catalog: Catalog, display: Pipeline, pid: PhotoId) -> Subjects | None:
    if not display.has("subjects"):
        return None
    a = catalog.artifact(photo_scope(pid), "subjects", display.fingerprint("subjects"))
    if a is None or a.status != "ok" or a.payload is None:
        return None
    value = _load(Subjects, a)
    return value if isinstance(value, Subjects) else None


def _doubt_and_consultant(
    raw_series: SeriesRanking,
    raw: ShootRanking,
    answers: Mapping[str, tuple[VlmChoice, str]],
    vlm_model: str | None,
    jobs: Sequence[Mapping[str, Any]],
    name: Any,
) -> list[dict[str, Any]]:
    """Сомнение судьи и консультант: в уверенной серии консультант не нужен."""
    groups = dict(vlm.disputed(raw))
    candidates = groups.get(raw_series.series)
    if candidates is None:
        if len(raw_series.verdicts) <= 1:
            text = "сомнений нет: кадр один"
        else:
            text = "уверен: лучший заметно лучше остальных — консультант не нужен"
        return [
            _step("doubt", "doubt", JUDGE, "ok", text),
            _step("consultant", "consultant", CONSULTANT, "skipped", "не звали: судья уверен"),
        ]
    ids = [str(p) for p in candidates]
    listed = ", ".join(f"{k + 1} — {name(p)}" for k, p in enumerate(ids))
    out = [
        _step(
            "doubt",
            "doubt",
            JUDGE,
            "ok",
            f"сомневаюсь: равноценны {frames(len(ids))} — различия только при 100 %; сам не решаю",
            [f"кандидаты: {listed}"],
        )
    ]
    found = answers.get(candidates_key(ids))
    label = f"серия №{raw_series.series + 1}"
    if found is not None:
        c, at = found
        summary, details = _consult_text(c, label, ids, name)
        out.append(
            _step(
                "consultant",
                "consultant",
                CONSULTANT,
                # не определился (ответы разошлись) — не ошибка: решает человек
                "ok" if c.agreed else "waiting",
                summary,
                details,
                at=at,
            )
        )
        return out
    asking = any(j["kind"] == "refine" for j in jobs)
    if asking:
        out.append(
            _step(
                "consultant",
                "consultant",
                CONSULTANT,
                "running",
                "спрашиваю сейчас — ход ниже, в журнале",
            )
        )
    elif vlm_model:
        out.append(
            _step(
                "consultant",
                "consultant",
                CONSULTANT,
                "waiting",
                f"можно спросить ({vlm_model}): «Спросить модель» в сетке",
            )
        )
    else:
        out.append(
            _step(
                "consultant",
                "consultant",
                CONSULTANT,
                "skipped",
                "не подключён (serve --vlm-model): решает человек",
            )
        )
    return out


# ---- съёмка ----


def journal(
    catalog: Catalog,
    display: Pipeline,
    shoot: Shoot,
    *,
    names: Mapping[PhotoId, str],
    limit: int = 300,
) -> dict[str, Any]:
    """Хроника съёмки по времени (см. модуль) и сводка цикла: сколько посмотрели, где
    засомневались, кого спросили, что решил человек."""
    rel = _rel_paths(catalog, shoot.id)
    devices = _device_names(catalog)

    def name(p: str) -> str:
        return _photo_name(names, rel, p)

    def who(device: str | None) -> str:
        if device in (None, "local"):
            return "этот компьютер"
        return devices.get(device, "устройство")

    entries: list[dict[str, Any]] = []

    def add(
        at: str | None,
        actor: Actor,
        text: str,
        *,
        photo: str | None = None,
        level: str = "info",
        details: Sequence[str] = (),
    ) -> None:
        if at is None:
            return
        entries.append(
            {
                "at": at,
                "actor": actor.name,
                "kind": actor.kind,
                "kindText": KIND_TEXT[actor.kind],
                "text": text,
                "photo": photo,
                "photoName": None if photo is None else name(photo),
                "level": level,  # info, doubt, ok, warn, error
                "details": list(details),
            }
        )

    row = catalog.fetch_one("SELECT created_at FROM shoots WHERE id = ?", (shoot.id,))
    add(row["created_at"] if row else None, SYSTEM, f"съёмка «{shoot.name}» создана")
    for b in catalog.fetch(
        "SELECT b.id, b.device_id, b.state, b.created_at, b.committed_at,"
        " (SELECT count(*) FROM batch_files f WHERE f.batch_id = b.id) AS files"
        " FROM batches AS b WHERE b.shoot_id = ? ORDER BY b.created_at",
        (shoot.id,),
    ):
        add(b["created_at"], SYSTEM, f"{who(b['device_id'])} объявил пакет: файлов {b['files']}")
        if b["committed_at"]:
            add(
                b["committed_at"],
                SYSTEM,
                f"{who(b['device_id'])}: пакет загружен целиком",
                level="ok",
            )

    # наблюдатели: сколько кадров посмотрел каждый, за сколько и где
    photos = [
        r["photo_id"]
        for r in catalog.fetch(
            "SELECT DISTINCT photo_id FROM photo_locations WHERE shoot_id = ?", (shoot.id,)
        )
    ]
    scopes = [photo_scope(PhotoId(p)) for p in photos]
    perceived = 0
    for stage in display.order:
        if not isinstance(stage, PhotoStage) or not scopes:
            continue
        role = stage.provides.name
        actor = ACTORS.get(role, Actor(role, "measure", stage.implementation))
        marks = ",".join("?" * len(scopes))
        r = catalog.fetch_one(
            "SELECT count(*) AS n, sum(status = 'error') AS err, max(created_at) AS t1,"
            " avg(elapsed_s) AS avg_s, max(device) AS dev FROM artifacts"
            f" WHERE role = ? AND fingerprint = ? AND scope IN ({marks})",
            (role, display.fingerprint(role), *scopes),
        )
        if r is None or not r["n"]:
            continue
        perceived = max(perceived, int(r["n"]))
        where = f", {r['dev']}" if r["dev"] else ""
        text = f"посмотрел {frames(int(r['n']))} — {_seconds(r['avg_s'])} на кадр{where}"
        if r["err"]:
            text += f"; ошибок {r['err']}"
        add(r["t1"], actor, text, level="error" if r["err"] else "info", details=[actor.what])

    series_set, series_a = _shoot_value(catalog, shoot.id, display, "series", SeriesSet)
    if series_set is not None and series_a is not None:
        singles = sum(1 for s in series_set.items if len(s.photos) == 1)
        add(
            series_a.created_at,
            ACTORS["series"],
            f"{frames(sum(len(s.photos) for s in series_set.items))}"
            f" → серий {len(series_set.items)} (одиночных {singles})",
        )
    raw, ranking_a = _shoot_value(catalog, shoot.id, display, "ranking", ShootRanking)
    series_label: dict[str, str] = {}
    disputed_n = 0
    if raw is not None and ranking_a is not None:
        verdicts = [v for s in raw.items for v in s.verdicts]
        best = sum(
            1
            for s in raw.items
            for v in s.verdicts
            if v.rank == 1 and v.analyzed and not v.rejected
        )
        rejected = sum(1 for v in verdicts if v.rejected)
        groups = list(vlm.disputed(raw))
        disputed_n = len(groups)
        add(
            ranking_a.created_at,
            JUDGE,
            f"оценил серии: лучших {best}, брак {rejected}, спорных {disputed_n}",
            level="ok",
        )
        for series, candidates in groups:
            ids = [str(p) for p in candidates]
            label = f"серия №{series + 1}"
            series_label[candidates_key(ids)] = label
            add(
                ranking_a.created_at,
                JUDGE,
                f"сомневаюсь в серии №{series + 1}: равноценны {', '.join(name(p) for p in ids)}"
                " — сам не решаю",
                photo=ids[0],  # кадры по месту: первый — лучший по баллу судьи
                level="doubt",
            )
        for c, at in catalog.vlm_answers(shoot.id):
            label = series_label.get(c.key, "серия")
            summary, details = _consult_text(c, label, list(c.candidates), name)
            add(
                at,
                CONSULTANT,
                summary,
                photo=c.best,
                level="ok" if c.agreed else "warn",
                details=details,
            )

    for e in catalog.edits(shoot_scope(shoot.id), "series"):
        op = {
            "together": "кадр присоединён к серии",
            "apart": "кадр отделён в свою серию",
            "merge": "серии объединены",
        }
        add(
            e.at,
            HUMAN,
            f"{op.get(e.op.value, e.op.value)}: {name(e.unit) if len(e.unit) == 32 else e.unit}",
            photo=e.unit if len(e.unit) == 32 else None,
            details=["правка серий — серии пересчитаны с ней"],
        )
    for r in catalog.fetch(
        "SELECT photo_id, choice, rating, color, device_id, updated_at FROM decisions"
        " WHERE shoot_id = ? ORDER BY updated_at DESC LIMIT 60",
        (shoot.id,),
    ):
        parts = []
        if r["choice"]:
            parts.append(CHOICE_RU.get(r["choice"], r["choice"]))
        if r["rating"]:
            parts.append("★" * int(r["rating"]))
        if r["color"]:
            parts.append(f"метка {r['color']}")
        if not parts:
            parts.append("решение снято")
        add(
            r["updated_at"],
            HUMAN,
            f"{name(r['photo_id'])}: {', '.join(parts)} — {who(r['device_id'])}",
            photo=r["photo_id"],
            level="ok",
        )
    for f in catalog.feedback(shoot.id):
        text = (
            f"не согласен: {name(f.photo)} лучше, чем {name(f.other or '')}"
            if f.kind is Disagreement.PREFER
            else f"не согласен: {name(f.photo)} — не брак"
        )
        add(f.created_at, HUMAN, text, photo=f.photo, level="warn", details=["пара для калибровки"])
    for j in catalog.fetch(
        "SELECT id, kind, state, result, error, created_at, started_at, finished_at FROM jobs"
        " WHERE shoot_id = ? ORDER BY id DESC LIMIT 40",
        (shoot.id,),
    ):
        what = JOB_RU.get(j["kind"], j["kind"])
        add(j["started_at"], SYSTEM, f"начато: {what}")
        if j["finished_at"]:
            if j["state"] == "failed":
                add(j["finished_at"], SYSTEM, f"{what}: ошибка — {j['error'] or ''}", level="error")
            elif j["state"] == "cancelled":
                add(j["finished_at"], SYSTEM, f"{what}: отменено", level="warn")
            else:
                add(
                    j["finished_at"],
                    SYSTEM,
                    f"{what}: готово{_job_result(j['kind'], j['result'])}",
                    level="ok",
                )
    entries.sort(key=lambda e: (e["at"], 0 if e["kind"] == "system" else 1))
    decided = catalog.fetch_one(
        "SELECT count(*) FROM decisions WHERE shoot_id = ? AND (choice IS NOT NULL OR rating > 0)",
        (shoot.id,),
    )
    answers = catalog.vlm_answers(shoot.id)
    return {
        "shoot": shoot.id,
        "revision": shoot.revision,
        "jobs": _active_jobs(catalog, shoot.id),
        "summary": {
            "photos": len(photos),
            "perceived": perceived,
            "observers": sum(
                1
                for s in display.order
                if isinstance(s, PhotoStage) and ACTORS.get(s.provides.name, JUDGE).kind == "model"
            ),
            "series": None if series_set is None else len(series_set.items),
            "disputed": disputed_n,
            "consulted": len(answers),
            "accepted": sum(1 for c, _ in answers if c.agreed),
            "human": 0 if decided is None else int(decided[0]),
        },
        "entries": entries[-limit:],
    }


def _job_result(kind: str, raw: str | None) -> str:
    import json

    if not raw:
        return ""
    try:
        r = json.loads(raw)
    except ValueError:
        return ""
    if not isinstance(r, dict):
        return ""
    parts = []
    if kind == "analyze":
        if r.get("computed") is not None:
            parts.append(f"посчитано результатов {r['computed']}")
        if r.get("seconds") is not None:
            parts.append(f"за {_seconds(float(r['seconds']))}")
    elif kind == "refine":
        for key, text in (
            ("series", "спорных"),
            ("asked", "спрошено"),
            ("cached", "из памяти"),
            ("undecided", "не определилась"),
        ):
            if r.get(key):
                parts.append(f"{text} {r[key]}")
    elif r.get("seconds") is not None:
        parts.append(f"за {_seconds(float(r['seconds']))}")
    return (": " + ", ".join(parts)) if parts else ""


__all__ = ["ACTORS", "Actor", "journal", "photo_trace"]
