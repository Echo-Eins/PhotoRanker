"""Сопоставление людей между кадрами: кто из людей одного кадра — кто в другом.

Нужно сериям (analysis.series) для правил разметки 2 и 3 (docs/LABELING.md, раздел 4):
«в группу добавился или из неё ушёл человек — новая серия» и «та же крупность плана».
Людей не распознаём — сопоставляем по положению и размеру лиц: сравниваются кадры, уже
похожие по эмбеддингу, камера между ними сдвигается и приближает немного, люди
переступают и поворачивают голову.

Выравнивание (align). Сдвиг и приближение камеры оцениваются по самим лицам: каждая пара
«лицо a — лицо b» пробуется опорой (масштаб — отношение высот, сдвиг — разность центров),
остальные лица переносятся этим преобразованием и сопоставляются с ближайшими подходящего
размера; берётся опора, при которой сошлось больше всего лиц (при равенстве — меньшая
сумма расстояний, затем наименьшая перемена: масштаб ближе к 1 и лицо сдвинулось меньше —
внутри серии камера меняется мало), и преобразование уточняется по всем сошедшимся парам.
Без правила наименьшей перемены выбор между опорами с одной сошедшейся парой (одно лицо в
кадре a, три в b) зависел бы от порядка перебора — и вместе с ним крупность и состав.
Смена крупности (правило 3, shot_scale) — масштаб по лицам членов группы, сверенный с
телами там, где они видны целиком. Координаты — в долях высоты кадра: обрезка по ширине и
формат кадра их не меняют.

Группа (group) — люди, ради которых снят кадр: лицо видно, оно целиком в кадре (у края
обрезан прохожий или край толпы), не меньше min_face высоты кадра (люди в парке, зал
вдали) и не меньше group_relative от самого крупного такого лица (стоящие поодаль). Затылки
на переднем плане и люди без лица в группу не входят: по ним о составе не судить.
Прохожий (LABELING.md v1.1) — идёт мимо: корпус развёрнут по ходу движения, а не к камере,
даже если он повернул голову в камеру. Его выдаёт ширина плеч: у стоящего к камере плечи
широко, у развёрнутого боком почти сходятся. Сторону (лицом или спиной) не берём — модель
позы путает левое и правое у людей спиной к камере. Плеч не видно — человек в группе.

Состав сменился (composition_changed), если член группы одного кадра не нашёлся в другом:
ни его лица, ни рамки человека там, куда он переносится, — или это место за краем кадра
(вышел из кадра, кадр обрезан плотнее). Человек, отвернувшийся в другом кадре, находится по
рамке тела и составом не считается.

Предел: одно лицо в каждом кадре сопоставится всегда, даже если это разные люди, — смену
человека в одиночном портрете ловит сходство кадров, а не этот модуль.
"""

import math
import statistics
from dataclasses import dataclass

from photoranker.analysis.subjects import greedy
from photoranker.domain.geometry import Box, Point, Size
from photoranker.domain.subjects import KeypointRole, Subject, SubjectCategory, Subjects


@dataclass(frozen=True, slots=True)
class PeopleParams:
    match_distance: float = 1.0  # лицо дальше от перенесённого (в высотах лица) — другое
    match_size: float = 1.5  # …или отличается размером больше, чем во столько раз
    max_scale: float = 4.0  # опоры с большей сменой размера лиц не пробуются
    # Опоры — среди стольких крупнейших лиц каждого кадра: члены группы крупные, а перебор
    # всех пар в толпе растёт как n⁴ (замер: 40 лиц — 2,8 с на пару кадров, с 6 опорами —
    # десятки миллисекунд). Сопоставляются по-прежнему все лица.
    max_anchors: int = 6
    min_face: float = 0.04  # член группы: лицо не меньше этой доли высоты кадра
    group_relative: float = 0.5  # …и не меньше этой доли самого крупного лица группы
    edge: float = 0.005  # лицо ближе к краю кадра (доли высоты) — обрезано
    # Прохожий: плечи уже sideways высот лица — корпус боком. Замер 2026-10-08 (NRW): у
    # стоящих к камере, кто входил в кадр или выходил из него, — 1,3–2,2, у членов групп в
    # профиль — 0,1–0,9.
    sideways: float = 1.0
    shoulder_confidence: float = 0.5  # точки плеч позы — не ниже такой уверенности
    # Крупность сверяется с телом только у стоящего во весь рост: рамка не ближе body_edge к
    # верху и низу кадра и выше standing своих ширин. У сидящих, по пояс и у края кадра рамку
    # меняют стол, руки и край: на NRW (бенчмарк серий) сверка без этих условий отменила 6
    # верных границ крупности (у тел 0,01–0,99 высоты и ширина 0,27 → 0,56), F1 0,975 → 0,942.
    body_edge: float = 0.03
    standing: float = 2.0


@dataclass(frozen=True, slots=True)
class Person:
    box: Box  # тело (или лицо, если человек найден только по лицу); доли высоты кадра
    face: Box | None
    shoulders: float | None = None  # расстояние между плечами по горизонтали; None — не видны


@dataclass(frozen=True, slots=True)
class FramePeople:
    aspect: float  # ширина кадра в его высотах; высота — единица
    people: tuple[Person, ...]

    @property
    def faces(self) -> dict[int, Box]:
        """Номер человека → рамка его лица; только люди с лицом (пустая рамка — не лицо)."""
        return {
            i: p.face for i, p in enumerate(self.people) if p.face is not None and p.face.height > 0
        }


def frame_people(subjects: Subjects, size: Size, p: PeopleParams) -> FramePeople:
    """Люди кадра в долях высоты канонического кадра."""
    k = 1.0 / size.height

    def norm(b: Box) -> Box:
        return Box(b.x0 * k, b.y0 * k, b.x1 * k, b.y1 * k)

    def shoulders(s: Subject) -> float | None:
        if s.keypoints is None:
            return None
        left = s.keypoints.get(KeypointRole.SHOULDER_LEFT, p.shoulder_confidence)
        right = s.keypoints.get(KeypointRole.SHOULDER_RIGHT, p.shoulder_confidence)
        return None if left is None or right is None else abs(left.x - right.x) * k

    people = tuple(
        Person(norm(s.box), None if s.face is None else norm(s.face.box), shoulders(s))
        for s in subjects.items
        if s.category is SubjectCategory.PERSON
    )
    return FramePeople(size.width * k, people)


@dataclass(frozen=True, slots=True)
class Alignment:
    """b ≈ scale · a + shift для лиц; pairs — сопоставленные люди (номер в a, номер в b)."""

    scale: float  # во сколько раз люди в b крупнее, чем в a
    dx: float
    dy: float
    pairs: tuple[tuple[int, int], ...]

    def forward(self, p: Point) -> Point:
        return Point(self.scale * p.x + self.dx, self.scale * p.y + self.dy)

    def backward(self, p: Point) -> Point:
        return Point((p.x - self.dx) / self.scale, (p.y - self.dy) / self.scale)


def _match(
    a: FramePeople, b: FramePeople, scale: float, dx: float, dy: float, p: PeopleParams
) -> tuple[dict[int, int], float]:
    """Лица a, перенесённые (scale, dx, dy), ↦ ближайшие лица b подходящего размера;
    и сумма расстояний (в высотах лица) — для выбора между опорами с равным числом пар."""
    candidates = []
    for i, fa in a.faces.items():
        mapped = Point(scale * fa.center.x + dx, scale * fa.center.y + dy)
        for j, fb in b.faces.items():
            distance = mapped.distance_to(fb.center) / fb.height
            size = fb.height / (scale * fa.height)
            if distance <= p.match_distance and 1 / p.match_size <= size <= p.match_size:
                candidates.append((distance, i, j))
    pairs = greedy(candidates)
    cost = {(i, j): d for d, i, j in candidates}
    return pairs, sum(cost[(i, j)] for i, j in pairs.items())


def align(a: FramePeople, b: FramePeople, p: PeopleParams) -> Alignment | None:
    """Преобразование a → b по лицам; None — в одном из кадров лиц нет."""
    fa_all, fb_all = a.faces, b.faces
    anchors_a = sorted(fa_all.values(), key=lambda f: -f.height)[: p.max_anchors]
    anchors_b = sorted(fb_all.values(), key=lambda f: -f.height)[: p.max_anchors]
    best: tuple[tuple[int, float, float], dict[int, int]] | None = None
    for fa in anchors_a:
        for fb in anchors_b:
            scale = fb.height / fa.height
            if not 1 / p.max_scale <= scale <= p.max_scale:
                continue
            dx, dy = fb.center.x - scale * fa.center.x, fb.center.y - scale * fa.center.y
            matched, cost = _match(a, b, scale, dx, dy, p)
            change = abs(math.log(scale)) + fa.center.distance_to(fb.center) / fb.height
            key = (len(matched), -cost, -change)
            if best is None or key > best[0]:
                best = (key, matched)
    if best is None or not best[1]:
        return None
    pairs = sorted(best[1].items())
    scale = statistics.median(fb_all[j].height / fa_all[i].height for i, j in pairs)
    dx = statistics.median(fb_all[j].center.x - scale * fa_all[i].center.x for i, j in pairs)
    dy = statistics.median(fb_all[j].center.y - scale * fa_all[i].center.y for i, j in pairs)
    return Alignment(scale, dx, dy, tuple(pairs))


def sideways(person: Person, face: Box, p: PeopleParams) -> bool:
    """Корпус развёрнут боком (прохожий): плечи уже sideways высот лица."""
    return person.shoulders is not None and person.shoulders < p.sideways * face.height


def group(f: FramePeople, p: PeopleParams) -> list[int]:
    """Члены группы: лицо целиком в кадре, не мельче min_face и group_relative от крупнейшего,
    корпус не боком."""
    inside = {
        i: face
        for i, face in f.faces.items()
        if face.x0 > p.edge
        and face.y0 > p.edge
        and face.x1 < f.aspect - p.edge
        and face.y1 < 1 - p.edge
        and face.height >= p.min_face
        and not sideways(f.people[i], face, p)
    }
    if not inside:
        return []
    top = max(face.height for face in inside.values())
    return [i for i, face in inside.items() if face.height >= p.group_relative * top]


def _present(point: Point, f: FramePeople) -> bool:
    """Есть ли в кадре f человек там, куда перенесено лицо: его место накрывает рамка
    какого-нибудь человека (лицо могло не найтись — отвернулся). Место за краем кадра не
    накроет ни одна рамка — человек вышел из кадра."""
    return any(person.box.contains(point) for person in f.people)


def composition_changed(
    a: FramePeople, b: FramePeople, alignment: Alignment, p: PeopleParams
) -> bool:
    """Член группы одного кадра не нашёлся в другом (правило 2)."""
    matched_a = {i for i, _ in alignment.pairs}
    matched_b = {j for _, j in alignment.pairs}
    fa, fb = a.faces, b.faces
    for i in group(a, p):
        if i not in matched_a and not _present(alignment.forward(fa[i].center), b):
            return True
    for j in group(b, p):
        if j not in matched_b and not _present(alignment.backward(fb[j].center), a):
            return True
    return False


def shot_scale(
    a: FramePeople, b: FramePeople, alignment: Alignment, p: PeopleParams
) -> float | None:
    """Во сколько раз крупнее план (правило 3) — по людям, ради которых снят кадр: из каждой
    сопоставленной пары хоть один — член группы своего кадра (group). Прохожие вдали и край
    толпы подходят и удаляются, а план тот же: на набережной лица прохожих 1–2 % высоты
    кадра выросли ×1,76 и рвали серию. Если тела пары видны целиком в обоих кадрах, мерится
    и отношение тел, и берётся меньшая перемена: рамку лица меняет и поворот головы
    (181833 → 181834: лицо 243 → 166 px, тело 1697 → 1681). None — судить не по кому."""
    members_a, members_b = set(group(a, p)), set(group(b, p))
    pairs = [(i, j) for i, j in alignment.pairs if i in members_a or j in members_b]
    if not pairs:
        return None
    fa, fb = a.faces, b.faces
    face = statistics.median(fb[j].height / fa[i].height for i, j in pairs)
    bodies = [
        b.people[j].box.height / a.people[i].box.height
        for i, j in pairs
        if _whole(a.people[i], p) and _whole(b.people[j], p)
    ]
    if not bodies:
        return face
    return min(face, statistics.median(bodies), key=lambda s: abs(math.log(s)))


def _whole(person: Person, p: PeopleParams) -> bool:
    """Человек стоит во весь рост: тело найдено детектором (а не только по лицу), не
    обрезано краем кадра по высоте — у обрезанного рамка растёт медленнее лица, при
    приближении она упирается в край, — и вытянуто (standing)."""
    box = person.box
    return (
        box != person.face
        and box.y0 >= p.body_edge
        and box.y1 <= 1 - p.body_edge
        and box.height >= p.standing * box.width
    )


def scale_changed(scale: float | None, ratio: float) -> bool:
    """Крупность сменилась больше чем в ratio раз (правило 3); None — судить не по кому."""
    return scale is not None and abs(math.log(scale)) > math.log(ratio)
