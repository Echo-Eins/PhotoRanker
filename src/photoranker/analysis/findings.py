"""Находки: правила, по которым измерения кадра становятся выводами — «фокус мимо», «смаз
объекта», «глаза закрыты». Общие для ранжирования (analysis.ranking) и интерфейса.

Правила следуют колонкам дефектов docs/LABELING.md (раздел 6) и его исключениям: малая
глубина резкости, проводка, динамика по замыслу (руки, волосы при резком лице), прищур от
улыбки — не дефекты. Пороги — предварительные, по замерам приборов и тестовым снимкам
(в комментариях); решающие пороги калибруются по разметке.

Резкость сравнивается внутри серии: абсолютные σ разнятся по камерам и объективам, а в
серии одна камера и один сюжет. Поэтому «мягко» — относительно лучшего кадра серии, у
одного и того же главного объекта и на одном уровне цели для всей серии (глаз с глазом,
лицо с лицом); у серии из одного кадра таких выводов нет.
"""

import math
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import numpy.typing as npt

from photoranker.analysis.people import PeopleParams, align, frame_people, group
from photoranker.analysis.subjects import greedy
from photoranker.domain.exposure import ExposureReport, Tones
from photoranker.domain.findings import Finding, FindingCode
from photoranker.domain.geometry import Box, Point, Size
from photoranker.domain.sharpness import FocusReport, RegionSharpness, TargetSharpness
from photoranker.domain.subjects import (
    EyeObservation,
    Face,
    KeypointRole,
    Subject,
    SubjectCategory,
    Subjects,
    TargetLevel,
)

JOINTS = (
    KeypointRole.KNEE_LEFT, KeypointRole.KNEE_RIGHT, KeypointRole.ANKLE_LEFT,
    KeypointRole.ANKLE_RIGHT, KeypointRole.WRIST_LEFT, KeypointRole.WRIST_RIGHT,
    KeypointRole.ELBOW_LEFT, KeypointRole.ELBOW_RIGHT,
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class FindingParams:
    # Глаза. Замеры 2026-10-07 (~25 лиц, docs/MODELS.md): закрытые — открытость 0,14–0,63 и
    # просвет век 0,01–0,20; открытые — 0,68–0,98 и 0,20–0,33 (в очках просвет до 0,6).
    # Закрыт глаз, у которого низки обе меры.
    eye_closed_openness: float = 0.6
    eye_closed_aperture: float = 0.15
    # Глаз с обеими мерами ниже порогов выше — сомкнут хотя бы наполовину; закрыт, если
    # просвет век совсем мал или модель видит моргание больше чем наполовину, иначе
    # полузакрыт (LABELING: 1 — полузакрыты, 2 — закрыты; брак — только закрытые).
    # Замер 2026-10-09 (оригиналы NRW, сверено при 100 %): закрытые по виду — моргание
    # 0,60–0,76 при просвете 0,05–0,13, подмигивание — 0,51 и 0,06, тестовые закрытые —
    # просвет 0,03–0,09; открытые и опущенные взглядом вниз, попавшие в зону, — моргание
    # 0,37–0,44 при просвете 0,13–0,16.
    eye_shut_aperture: float = 0.10
    eye_shut_openness: float = 0.5
    # Важнее этих двух — видна ли радужка (EyeObservation.iris): при взгляде вниз веко
    # опускается вслед за глазом, и меры — как у закрытого, но между веками тёмная полоска.
    # Сомкнутый глаз с видимой радужкой — полузакрыт, без неё — закрыт; правило по мерам
    # выше — только когда радужку не измерить (мелкий глаз). Замер 2026-10-09 (сверено при
    # 100 %): закрытые — 0–0,05 (ресницы), взгляд вниз и прищур — 0,06–0,11.
    eye_iris_visible: float = 0.06
    # Прищур от улыбки — норма (LABELING v1.1). Замер 2026-10-08 (Open Images, метки Smile и
    # Laugh, 39 лиц; Apolda-15 на 3840 px): у улыбающихся (улыбка ≥ 0,5) с опущенными веками
    # и взглядом вниз моргание до 0,66 при просвете 0,03–0,09 — по двум мерам «закрыты»;
    # у закрытого глаза анфас — 0,84–0,86. При улыбке закрыт только глаз с морганием
    # ≥ smile_blink. Прищур модели (eyeSquint) не различает: у закрытых он тот же 0,5–0,7.
    smile_min: float = 0.5
    smile_blink: float = 0.75
    # Глаза лица мельче (px высоты рамки в каноническом кадре) не оцениваются: на превью
    # 500 px у лиц 40–50 px открытые глаза выходили «закрытыми» (те же лица на 3840 px —
    # моргание 0,2), в толпе Open Images у лиц 47–64 px просвет доходит до невозможных 0,7.
    eye_min_face: float = 60.0
    # В профиль дальний глаз за переносицей, и сетка его додумывает: у всех 5 лиц Open
    # Images с рысканием 47–71° (относительно луча на голову) просвет дальнего глаза —
    # невозможные 0,47–0,73. Судим по ближнему. Наклон головы читающих не выделяет: у них
    # тангаж −8…−10°, у смотрящих в камеру с открытыми глазами бывает −11…−19°.
    eye_profile_yaw: float = 45.0
    # В профиль и ближний глаз сетка видит сбоку и ненадёжно: у девушки в очках (Dep1
    # 181850(0), рыскание 50°) точки глаза легли на шарнир оправы, открытость 0,06 при
    # 0,13–0,64 в соседних кадрах — ложный брак лучшего по разметке кадра. Без очков в
    # профиль глаза бывают закрыты и по-настоящему (Open Images: поющий, задремавшая — 51–55°).
    # Поэтому «закрыты» в профиль остаются находкой (видна в интерфейсе, понижает место), но
    # сами в брак не уводят: тяжесть не выше этой (брак — от RankingParams.reject_severity 0,7).
    eye_profile_closed_severity: float = 0.6
    # Закрытые глаза у члена группы, который не главный: тяжесть ниже, чем у главного
    # (1,0). На пороге брака (RankingParams.reject_severity 0,7) моргнувший сопровождающий
    # за спиной главного уводил бы кадр в брак целиком (ROADMAP, раздел 9 — вопрос
    # команде «свита в репортаже»); ниже порога кадр остаётся в серии как «слабый», а
    # находка видна и понижает место (вклад −0,8 × 0,6 — запасной). Замер 2026-11-05
    # (4 съёмки телефона, 4 с подмешанными дефектами, syn_defects): ни одного кадра с таким
    # браком — метрики те же; решение команды по «свите» (LABELING) может поднять обратно.
    eye_other_closed_severity: float = 0.6
    # Подмигивание — только у лица близко к анфасу, когда оба глаза видны уверенно: у лиц
    # вполоборота (NRW-151, −245: рыскание 41° и −44°) дальний глаз за переносицей и очками
    # мерился «открытым» при закрытом ближнем, и моргание выходило «подмигиванием».
    # Настоящее подмигивание (тестовый снимок) — рыскание −5°.
    wink_max_yaw: float = 30.0
    # Опора — краевых точек в области цели; σ по меньшему числу между кадрами не
    # сравнивается. Замер 2026-10-08 на оригиналах NRW (18 Мп, высокий ISO): внутри серии,
    # где лицо по пробе стабильно (±10 %), глаз с опорой 50–100 даёт 0,34–0,50 медианы
    # серии (тёмная шумная радужка, блики), от 150 — 0,85–1,13; а «резчайший из двух глаз»
    # выбирает именно случайно низкую оценку, и соседи по серии становятся «мягкими». На
    # превью 500 px тела уток с опорой 19 и 25 расходились вдвое. Шум оценки зависит от
    # числа точек, а не от вида области, — порог общий. Измеримы: на оригиналах 94 % лиц,
    # 87 % тел, 41 % глаз; на снимках 1024 px — ~¾ лиц и тел; на превью 500 px — почти
    # ничего (там резкость и не проверить).
    min_support: float = 150.0
    # Самая резкая часть кадра сравнивается, только если краёв на карте кадра достаточно:
    # на превью 500 px их 0–170, σ упирается в предел прибора 0,3 px, и разница между
    # кадрами — шум (замер 2026-10-08, превью Commons); у кадра 8 Мп — десятки тысяч.
    min_frame_support: float = 1000.0
    # Главный объект: живой — от этой заметности (сторона ~10 % кадра), иначе главное —
    # кадр: крошечный человек в пейзаже не главный, и резкий пейзаж за ним — не промах.
    min_main_prominence: float = 0.1
    # Смаз — по лицу, голове или телу, не по глазу: в маленькой области направление краёв
    # задаёт сам предмет (ресницы). Замер 2026-10-07: σ вдоль / поперёк у резких и
    # равномерно размытых кадров — глаз 1,25–1,87, лицо 1,14–1,52, тело до 1,75; смаз 9 px —
    # лицо 2,91 (направление верное), а глаза 2,0–2,5 с неверным направлением.
    motion_ratio: float = 2.0
    motion_min_support: float = 1000.0
    # И σ вдоль — не меньше пикселя карты: смаз короче не виден, а отношение величин у
    # предела прибора (0,3 px) — шум. Превью 500 px клумбы (колья, стебли): вдоль 0,64,
    # поперёк 0,3 — «шевелёнка» 2,1 без всякого смаза.
    motion_min_sigma: float = 1.0
    # И краёв с нормалью вдоль смаза не больше, чем поперёк (DirectionalBlur.edge_balance):
    # смаз гасит перепады вдоль движения, а пряди волос, ткань и штриховка уширяют края той же
    # ориентации, добавляя их. Замер 2026-10-25 (весь каталог, отчёт фокуса пересчитан): пряди
    # на профиле (Dep1 181850–181853, четыре ложных брака) — 1,24–1,58; подмешанный смаз
    # человека — 0,13–0,52 (14 из 14), подмешанная шевелёнка — 28 из 28 кадров ниже 1. Ложный
    # смаз лица на кадрах без смаза — 21 → 1, кадра — 16 → 2; CUHK, расфокус: лица 13 → 6,
    # кадр 96 → 34. Из настоящего смаза CUHK выше 1 — 12 кадров из 63 и одно лицо из двух, и
    # все они — проводка или смаз вокруг резкого объекта (машина, мотоцикл, человек у поезда,
    # лицо жонглёра при смазанных булавах): по LABELING это приём, не дефект.
    motion_max_edge_balance: float = 1.0
    # Животное без измеримой головы (птица, зверь спиной или мелкий): смаз мерится только
    # по телу, а шерсть, усы и блики дают направленные края: неподвижные лошадь (Open
    # Images, 1024 px) и кошка
    # с усами при малой ГРИП (Commons, 2304 px) — 2,38 и 2,65 при σ вдоль 1,19 и 1,20. Поэтому
    # у животного σ вдоль — не меньше 2 px карты. Замер 2026-10-10 на 62 неподвижных
    # животных (34 Open Images 1024 px, 28 Commons до 3840 px) и искусственном смазе тех же
    # кадров под 4 углами (без условия опоры): неподвижные — ни одного смаза (было 2); смаз
    # 9 px на 1024 px — 94 из 134 случаев (было 97), 9 px на Commons — 44 из 112 (было 49),
    # 15 px и длиннее — как было. Порог по отношению (3 вместо 2) убрал бы те же два случая,
    # но терял больше половины смазов. Пропущенный смаз в серии виден как «мягко»: σ тела
    # при смазе 9 px растёт с 1,7–1,9 до 2,8–3,0.
    animal_motion_min_sigma: float = 2.0
    # Голова животного (поза AP-10K, проба в полном разрешении, только внутри маски тела):
    # рога, шерсть и усы на голове тоже дают направление — неподвижные олень, коза и котёнок
    # (Commons) — 3,05, 2,80 и 2,15 при σ вдоль 0,94–1,08 px, зевающая львица (Open Images
    # «gaze», 1024 px) — 2,03 при 1,6, а у смазанных голов (Commons «Animals with motion
    # blur»: бегущие собаки, мотнувшая головой кошка) σ вдоль 1,99–4,08. Порог посередине
    # разрыва (замер 2026-10-10; подобран на всех этих снимках — отложенной проверки нет).
    animal_head_motion_min_sigma: float = 1.8
    # Шевелёнка: направления смаза кадра и главной цели совпадают с точностью до стольких
    # градусов (замер: направление смаза ℓ ≥ 9 px — ±12°).
    shake_angle: float = 20.0
    # Шевелёнка мягкого кадра: кадр уже мягче лучшего в серии (soft_ratio), и края кадра
    # уширены в одном направлении хотя бы во столько раз — это смаз, а не расфокус. Порог
    # motion_ratio мерился по лицам; на кадре целиком текст, сетки и фактура поворачивают
    # градиенты смазанного снимка к направлению смаза, и поперечные края тоже уширяются:
    # горизонтальный смаз 10 px (12 Мп) даёт по корзинам σ 2,5 / 2,6 / 1,7 / 2,7 px карты
    # вместо 2,6 / 1,9 / 0,6 / 1,9 по модели. Замер 2026-10-24 (28 снимков телефона Galaxy
    # S24 FE, смаз и расфокус, заметные на экране 1920 px, в линейном свете): отношение
    # кадра у шевелёнки 1,19–10,96 (17 из 28 ниже 2 — их читали «мягко всё»), у расфокуса —
    # 1,06–1,46 (27 из 28), у настоящих мягких кадров тех же съёмок — 1,17–1,33.
    shake_soft_ratio: float = 1.5
    # Мягко: σ главной цели больше лучшей в серии (той же цели) во столько раз — граница
    # «мягко» в сетке интерфейса.
    soft_ratio: float = 1.4
    # σ самой резкой части кадра сравнима только между кадрами одного вида: она зависит от
    # того, что в кадре и сколько его в зоне резкости. Apolda-84…86 (клумба снизу, малая ГРИП)
    # выходили «мягкими» против общего плана той же клумбы (87): сходство 0,64–0,80. Тот же
    # вид — сходство эмбеддингов (как у серий) не ниже same_view. Замер 2026-10-10 по
    # разметке бенчмарка (оригиналы): соседние кадры серии NRW (люди, повторы) — медиана
    # 0,96, четверть ниже 0,91; Apolda (один объект с разных точек) — медиана 0,81, повторы
    # одного вида — 0,91–0,94; клумба 84 и 86 с разных мест — 0,90.
    same_view: float = 0.9
    # Фокус мимо: при этом главная цель мягче самой резкой части кадра во столько раз —
    # резко что-то другое.
    elsewhere_ratio: float = 1.5
    # Видна ли мягкость. LABELING: уровень 2 — дефект виден на экране целиком (длинная
    # сторона screen_px), 1 — только при 100 %. Отношение к лучшему в серии говорит, что кадр
    # мягче, но не что это видно: σ 2 px у снимка 4000 px — 1 px на экране. Мягкость цели на
    # экране меньше visible_sigma px — целиком её не видно: тяжесть «фокус мимо» и «мягко
    # всё» — не выше below_visible (уровень 1, не брак). Снимки меньше экрана не растягиваются.
    # Замер 2026-10-24 (снимки телефона 12 Мп): ложные «фокус мимо» на чистых кадрах —
    # 0,35–1,06 px на экране (5 из 28 уходили в брак), на настоящих кадрах тех же съёмок —
    # 0,48–1,27 (медиана 0,76, при 100 % разницы с соседями не видно), а подмешанный
    # расфокус и размытый человек, заметные на экране, — 1,08–2,40.
    screen_px: float = 1920.0
    visible_sigma: float = 1.1
    below_visible: float = 0.45
    face_edge: float = 0.005  # лицо ближе к краю кадра (доли высоты) — срезано
    # Лицо выше этой доли кадра — крупный план, край режет его по замыслу (оригиналы NRW:
    # лицо во всю высоту кадра, у края подбородок или нос — портретное кадрирование).
    close_up: float = 0.5
    # Один и тот же объект в соседних кадрах серии (кроме людей с лицами — их сопоставляют
    # по лицам): та же метка и рамки, перенесённые сдвигом камеры, перекрываются не меньше.
    track_iou: float = 0.3
    joint_margin: float = 0.03  # сустав ближе к краю (доли высоты) — край режет по суставу
    joint_confidence: float = 0.5
    # Край режет по суставу — дефект среднего и более крупного плана: человек занимает не
    # меньше этой доли высоты кадра. Замер 2026-10-09 (оригиналы NRW): верные срабатывания —
    # 0,73–0,95 высоты, ложные — общие планы студии и столов сверху, 0,31 и 0,50.
    joint_min_height: float = 0.6
    # Экспозиция — по главному объекту (кожа лица, без лица — маска). Замер 2026-10-08:
    # 16 портретов, сдвинутых на −3…+2 EV в линейном свете, и 196 снимков-исключений Open
    # Images (силуэты, контровой свет, концерты, сцена, ночь, темнота, снег, закаты).
    # Пересвет — выбитая доля (LABELING: «белые пятна без деталей»): при EV 0 у кожи до
    # 3,1 %, у объектов на снегу и сцене — до 4,3 %; при +2 EV — 0,1–79 % (тёмная кожа не
    # выбивается — по правилу это и не пересвет).
    over_clipped: float = 0.05
    over_full: float = 0.25  # тяжесть 1
    # Недодержка — темны и светлые тона объекта (p95), и во всём кадре нет светлого: у
    # портретов при EV 0 p95 кожи 0,40–0,91, при −3 EV — 0,14–0,35; в кадре при −3 EV
    # p95 ≤ 0,38, а у сцены, заката, контрового света по замыслу есть светлое (0,5–1).
    # Почти чёрный объект — силуэт по замыслу. Ловит 12 из 16 портретов при −3 EV и 2 при
    # −2 EV; на исключениях — 3 из 196 (зритель на концерте, ночной объект, низкий ключ).
    under_p95: float = 0.30
    under_full: float = 0.15  # тяжесть 1
    under_frame_p95: float = 0.6
    silhouette_p50: float = 0.06
    # Экспозиция относительно серии. Пороги выше — по самому кадру, и без живого главного
    # объекта они не применяются: снег, белый фон и солнце выбивают по замыслу 6–88 % кадра,
    # ночь темна. Рядом с соседями по серии того же сюжета ошибку видно и у сцены: кадр
    # светлее медианы остальных кадров серии (середина тонов главного объекта, без него —
    # кадра) на exposure_ev ступеней и выбит (over_clipped) — пересвет; темнее на столько же,
    # и светлого в кадре нет (exposure_dark_p95) — недодержка. Замер 2026-10-24 (серии
    # разметки Dep1, телефон, 117 кадров; −3 и +2 EV в линейном свете у 28 его снимков):
    # +2 EV — от +1,48 ступени, выбито 13–57 %; −3 EV — до −3,15, p95 кадра ≤ 0,34. У
    # настоящих кадров смена сюжета в серии сдвигает середину тонов до ±2,3 ступени, но
    # выбито у них не больше 3,3 %, а у темнее на 2 ступени p95 кадра 0,59–0,76.
    exposure_ev: float = 1.0
    exposure_dark_p95: float = 0.45
    exposure_ev_full: float = 3.0  # тяжесть 1


@dataclass(frozen=True, slots=True)
class Motion:
    angle: float  # направление смаза, радианы
    ratio: float  # σ вдоль / σ поперёк
    level: TargetLevel | None = None  # по какой цели (None — кадр целиком)

    @property
    def degrees(self) -> float:
        return math.degrees(self.angle)


def smiling(face: Face, p: FindingParams) -> bool:
    return face.smile is not None and face.smile >= p.smile_min


type EyeState = Literal["open", "half", "closed"]


def eye_state(face: Face, e: EyeObservation, p: FindingParams) -> EyeState | None:
    """Глаз лица сомкнут, если низки и оценка модели, и просвет век (у улыбающегося —
    только при явном моргании): закрыт — при малом просвете или моргании больше чем
    наполовину, иначе полузакрыт. None — не мерился или лицо слишком мелкое, чтобы судить."""
    if e.openness is None or e.aperture is None or face.box.height < p.eye_min_face:
        return None
    limit = 1.0 - p.smile_blink if smiling(face, p) else p.eye_closed_openness
    if not (e.openness < limit and e.aperture < p.eye_closed_aperture):
        return "open"
    if e.iris is not None:
        return "half" if e.iris >= p.eye_iris_visible else "closed"
    shut = e.aperture < p.eye_shut_aperture or e.openness <= p.eye_shut_openness
    return "closed" if shut else "half"


def near_side(face: Face, p: FindingParams) -> Literal["right", "left"] | None:
    """В профиль — ближний к камере глаз (нос к правому краю кадра — ближе правый глаз
    самого человека); не в профиль — None: видны оба."""
    pose = face.head_pose
    if pose is None or abs(pose.yaw) < p.eye_profile_yaw:
        return None
    return "right" if pose.yaw > 0 else "left"


def eye_states(face: Face, p: FindingParams) -> tuple[EyeState | None, EyeState | None]:
    """Состояние (правого, левого) глаза самого человека; None — не мерился, не оценить
    или дальний глаз в профиль."""
    near = near_side(face, p)

    def one(e: EyeObservation | None, side: str) -> EyeState | None:
        return None if e is None or near not in (None, side) else eye_state(face, e, p)

    return one(face.eye_right, "right"), one(face.eye_left, "left")


type EyesState = Literal["open", "half", "closed", "wink", "unknown"]


def face_eyes_state(face: Face, p: FindingParams) -> EyesState:
    """closed / half / open / unknown — по худшему глазу; wink — подмигивание. Открыты —
    если оценены оба глаза, а в профиль — ближний.

    Подмигивание: лицо близко к анфасу (оба глаза видны уверенно), один глаз закрыт, другой
    открыт. Моргают оба глаза разом, поэтому один закрытый глаз при открытом втором — не
    пойманное камерой моргание, а выражение: подмигивание или прищур одним глазом. Это не
    дефект, как и прищур от улыбки. Если второй глаз полузакрыт или не оценён, или лицо
    повёрнуто (поза неизвестна) — это скорее моргание."""
    states = eye_states(face, p)
    pose = face.head_pose
    frontal = pose is not None and abs(pose.yaw) <= p.wink_max_yaw
    if frontal and sorted(map(str, states)) == ["closed", "open"]:
        return "wink"
    for worst in ("closed", "half"):
        if worst in states:
            return worst
    judged = [s for s in states if s is not None]
    if len(judged) == (2 if near_side(face, p) is None else 1):
        return "open"
    return "unknown"


def usable(t: TargetSharpness, p: FindingParams) -> bool:
    sh = t.sharpness
    return sh.edge_sigma is not None and sh.edge_support >= p.min_support


def main_subject(
    report: FocusReport, p: FindingParams, subjects: Subjects | None = None
) -> int | None:
    """Главный объект кадра: самый заметный живой (у людей и животных есть цели уровня тела
    и выше), иначе самый заметный предмет. С subjects объекты мельче min_main_prominence
    главными не бывают — главное тогда кадр (None). Измеримость целей здесь не важна:
    иначе главным становился бы менее заметный, но измеримый объект."""
    prominence = {s.index: s.prominence for s in subjects.items} if subjects is not None else {}
    found = sorted({t.target.subject for t in report.targets if t.target.subject is not None})
    if subjects is not None:
        found = [s for s in found if prominence.get(s, 0.0) >= p.min_main_prominence]
    living = [
        s
        for s in found
        if any(t.target.subject == s and t.target.level <= TargetLevel.BODY for t in report.targets)
    ]
    candidates = living or found
    return candidates[0] if candidates else None


def subject_targets(
    report: FocusReport, subject: int | None, p: FindingParams
) -> tuple[TargetSharpness, ...]:
    """Измеримые цели объекта, по одной на уровень, от самой важной; из двух глаз — более
    резкий (фокусируют на ближний)."""
    best: dict[TargetLevel, TargetSharpness] = {}
    for t in report.targets:
        if subject is None or t.target.subject != subject or not usable(t, p):
            continue
        old = best.get(t.target.level)
        if old is None or (t.edge_sigma_frame or math.inf) < (old.edge_sigma_frame or math.inf):
            best[t.target.level] = t
    return tuple(best[level] for level in sorted(best))


def main_target(
    report: FocusReport, p: FindingParams, subjects: Subjects | None = None
) -> TargetSharpness | None:
    """Главная цель кадра — у главного объекта самая важная цель, которую можно измерить.
    None — главное кадр или цели главного объекта не измерить."""
    targets = subject_targets(report, main_subject(report, p, subjects), p)
    return targets[0] if targets else None


def motion_blur(
    sh: RegionSharpness,
    p: FindingParams,
    min_sigma: float | None = None,
    min_ratio: float | None = None,
) -> Motion | None:
    """Смаз, если края вдоль одного направления шире остальных хотя бы в min_ratio раз (по
    умолчанию motion_ratio); только для крупных областей (motion_min_support краёв), при σ
    вдоль не меньше min_sigma (по умолчанию motion_min_sigma) и если уширенных краёв не больше,
    чем поперечных (motion_max_edge_balance)."""
    d = sh.directional
    if d is None or sh.edge_support < p.motion_min_support or d.sigma_across <= 0:
        return None
    if d.sigma_along < (p.motion_min_sigma if min_sigma is None else min_sigma):
        return None
    if d.edge_balance is not None and d.edge_balance > p.motion_max_edge_balance:
        return None  # уширены края, которых больше: пряди, ткань, а не смаз
    ratio = d.sigma_along / d.sigma_across
    return Motion(d.angle, ratio) if ratio >= (min_ratio or p.motion_ratio) else None


def subject_motion(
    report: FocusReport, subject: int | None, p: FindingParams, min_sigma: float | None = None
) -> Motion | None:
    """Смаз объекта — по самой важной его цели из лица, головы, тела, предмета."""
    levels = (TargetLevel.FACE, TargetLevel.HEAD, TargetLevel.BODY, TargetLevel.OBJECT)
    own = sorted(
        (t for t in report.targets if t.target.subject == subject and t.target.level in levels),
        key=lambda t: t.target.level,
    )
    for t in own:
        m = motion_blur(t.sharpness, p, min_sigma)
        if m is not None:
            return Motion(m.angle, m.ratio, t.target.level)
    return None


def _angle_diff(a: float, b: float) -> float:
    """Разница направлений смаза (ось, не вектор: 0° и 180° — одно), градусы."""
    d = abs(math.degrees(a - b)) % 180.0
    return min(d, 180.0 - d)


@dataclass(frozen=True, slots=True)
class Expression:
    """По лицам группы не мельче eye_min_face: те же лица, по которым судятся глаза."""

    smile: float | None  # средняя улыбка (Blendshape, 0..1)
    facing: float | None  # средняя обращённость к камере: cos рыскания × cos тангажа, 0..1
    eyes_open: float | None  # открытость глаз у самого «закрытого» лица (модель, 0..1)


def expression(people: Sequence[Subject], p: FindingParams) -> Expression | None:
    """Выражение по лицам людей; в профиль — по ближнему глазу, как и состояние глаз."""
    faces = [s.face for s in people if s.face is not None and s.face.box.height >= p.eye_min_face]
    if not faces:
        return None
    smiles = [f.smile for f in faces if f.smile is not None]
    poses = [f.head_pose for f in faces if f.head_pose is not None]
    facing = [
        max(0.0, math.cos(math.radians(h.yaw)) * math.cos(math.radians(h.pitch))) for h in poses
    ]
    opened = []
    for f in faces:
        near = near_side(f, p)
        own = [
            e.openness
            for side, e in (("right", f.eye_right), ("left", f.eye_left))
            if e is not None and e.openness is not None and near in (None, side)
        ]
        if own:
            opened.append(sum(own) / len(own))
    return Expression(
        sum(smiles) / len(smiles) if smiles else None,
        sum(facing) / len(facing) if facing else None,
        min(opened) if opened else None,
    )


# ---- кадр ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FrameFacts:
    """Всё, что нужно для находок и признаков кадра, без сравнения с серией."""

    size: Size
    main: TargetSharpness | None  # главная цель; None — главное кадр
    main_subject: Subject | None
    frame_sigma: float | None  # σ самой резкой части кадра, пиксели кадра
    frame_motion: Motion | None
    main_motion: Motion | None  # смаз главного объекта (у людей — только лицо и голова)
    closed_eyes: tuple[tuple[int, bool], ...]  # (Subject.index, главный ли) с закрытыми глазами
    half_eyes: tuple[tuple[int, bool], ...]  # …с полузакрытыми
    face_cut: bool  # лицо главного человека срезано краем (не макушка)
    joint_cut: bool  # край кадра режет главного человека по суставу
    main_tones: Tones | None = None  # тона главного объекта: кожа лица, без лица — маска
    frame_tones: Tones | None = None  # None — экспозиция не мерилась
    # Измеримые цели главного объекта по уровням (subject_targets): из них серия выбирает
    # общий уровень сравнения (common_level). Пусто — сравнивать нечего.
    targets: tuple[TargetSharpness, ...] = ()
    # Вид кадра — нормированный эмбеддинг (как у серий): σ самой резкой части сравнивается
    # только с кадрами того же вида. None — вид неизвестен, сравнивается со всеми.
    view: npt.NDArray[np.float32] | None = field(default=None, compare=False)
    # Выражение людей главного объекта (группы) — признаки ранжирования, не находки: из
    # двух резких кадров выбирают тот, где улыбаются, смотрят в камеру и не щурятся.
    # None — у главного объекта нет лиц, на которых это можно судить.
    expression: Expression | None = None
    # Направленность кадра от shake_soft_ratio (слабее frame_motion): у кадра, мягкого в
    # серии, она отличает шевелёнку от расфокуса.
    frame_skew: Motion | None = None
    # Subject.index людей, у которых глаза «закрыты» в профиль (near_side): мера ненадёжна, и
    # в брак это не уводит (eye_profile_closed_severity).
    profile_closed: tuple[int, ...] = ()


def frame_facts(
    report: FocusReport,
    subjects: Subjects,
    size: Size,
    p: FindingParams,
    people: PeopleParams = PeopleParams(),
    exposure: ExposureReport | None = None,
    main: int | None = None,
) -> FrameFacts:
    """Факты кадра. main — номер главного объекта, выбранного по серии (series_main); без
    него — самый заметный в кадре (main_subject)."""
    index = main if main is not None else main_subject(report, p, subjects)
    subject = None if index is None else {s.index: s for s in subjects.items}.get(index)
    targets = subject_targets(report, None if subject is None else subject.index, p)
    living = subject is not None and subject.category is not SubjectCategory.OBJECT
    # Предмет сам не движется (смаз движения в LABELING — руки, лицо, ноги, мяч), а плетёная
    # или полосатая фактура даёт ориентированные края: Apolda-23 — плетёный стул на заднем
    # плане вышел «смазанным» (3,7). Белое или чёрное у предмета — по замыслу (белая
    # буква-скульптура, Apolda-40, — «пересвет»), пороги экспозиции мерились по коже.
    # Поэтому смаз и экспозиция — только у живого главного объекта; резкость предметов
    # сравнивается как прежде. У животного смаз — только заметный (animal_motion_min_sigma).
    # У животного с измеримой головой (поза AP-10K) смаз — по голове, как у человека по
    # лицу; без головы — по телу и только заметный.
    animal = subject is not None and subject.category is SubjectCategory.ANIMAL
    head = any(t.target.level in (TargetLevel.EYE, TargetLevel.HEAD) for t in targets)
    min_sigma = (
        None
        if not animal
        else p.animal_head_motion_min_sigma
        if head
        else p.animal_motion_min_sigma
    )
    motion = (
        subject_motion(report, subject.index, p, min_sigma)
        if subject is not None and living
        else None
    )
    by_head = subject is not None and (subject.category is SubjectCategory.PERSON or head)
    if by_head and motion is not None and motion.level not in (TargetLevel.FACE, TargetLevel.HEAD):
        # динамика по замыслу: руки, ноги, волосы при резком лице (v1.1); лапы, крылья,
        # хвост при резкой голове зверя
        motion = None
    persons = [s for s in subjects.items if s.category is SubjectCategory.PERSON]
    # Глаза — у главного человека и его группы (LABELING: в группе — у любого). Главный
    # не человек или его нет (пейзаж, человек мельче min_main_prominence) — люди в кадре не
    # главные, и их моргание не дефект: женщина у края кадра реки (заметность 0,08) уводила
    # пейзаж в брак.
    by_person = subject is not None and subject.category is SubjectCategory.PERSON
    members = (
        [persons[i] for i in group(frame_people(subjects, size, people), people)]
        if by_person
        else []
    )
    states = [(s, face_eyes_state(s.face, p)) for s in members if s.face is not None]

    def eyes(state: str) -> tuple[tuple[int, bool], ...]:
        return tuple(
            (s.index, subject is not None and s.index == subject.index)
            for s, st in states
            if st == state
        )

    return FrameFacts(
        size=size,
        main=targets[0] if targets else None,
        main_subject=subject,
        frame_sigma=report.frame_sigma_frame
        if report.frame.edge_support >= p.min_frame_support
        else None,
        frame_motion=motion_blur(report.frame, p),
        frame_skew=motion_blur(report.frame, p, min_ratio=p.shake_soft_ratio),
        main_motion=motion,
        closed_eyes=eyes("closed"),
        half_eyes=eyes("half"),
        profile_closed=tuple(
            s.index
            for s, st in states
            if st == "closed" and s.face is not None and near_side(s.face, p) is not None
        ),
        face_cut=subject is not None
        and subject.face is not None
        and _face_cut(subject.face.box, size, p),
        joint_cut=subject is not None and _joint_cut(subject, size, p),
        main_tones=None
        if subject is None or not living or exposure is None
        else _main_tones(exposure, subject),
        frame_tones=None if exposure is None else exposure.frame,
        targets=targets,
        expression=None
        if subject is None or subject.category is not SubjectCategory.PERSON
        else expression(
            members if any(s.index == subject.index for s in members) else [subject], p
        ),
    )


def _main_tones(exposure: ExposureReport, subject: Subject) -> Tones | None:
    st = next((t for t in exposure.subjects if t.subject == subject.index), None)
    if st is None:
        return None
    return st.face if st.face is not None else st.body


def _face_cut(face: Box, size: Size, p: FindingParams) -> bool:
    """Лицо касается левого, правого или нижнего края. Верхний — нет: срезанная макушка при
    крупном плане — портретное кадрирование, не дефект (LABELING.md); у лица выше половины
    кадра — никакой."""
    if face.height >= p.close_up * size.height:
        return False
    m = p.face_edge * size.height
    return face.x0 <= m or face.x1 >= size.width - m or face.y1 >= size.height - m


def _joint_cut(s: Subject, size: Size, p: FindingParams) -> bool:
    """Сустав (колено, щиколотка, запястье, локоть) у самого края кадра — край режет по нему;
    только у человека среднего плана и крупнее (общий план — не кадрирование человека)."""
    if s.category is not SubjectCategory.PERSON:
        return False  # правило кадрирования человека; у позы зверя тоже есть «локти» и «колени»
    if s.keypoints is None or s.box.height < p.joint_min_height * size.height:
        return False
    m = p.joint_margin * size.height
    for role in JOINTS:
        pt = s.keypoints.get(role, p.joint_confidence)
        if pt is not None and (pt.x <= m or pt.x >= size.width - m or pt.y >= size.height - m):
            return True
    return False


# ---- кадр в серии --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FrameInput:
    """Измерения кадра, из которых собираются его факты."""

    report: FocusReport
    subjects: Subjects
    size: Size
    exposure: ExposureReport | None = None
    view: npt.NDArray[np.float32] | None = field(default=None, compare=False)  # эмбеддинг


def _links(a: FrameInput, b: FrameInput, p: FindingParams, people: PeopleParams) -> dict[int, int]:
    """Объекты кадра a ↦ те же объекты в соседнем кадре b (номера Subject.index). Люди с
    лицами — по выравниванию лиц (analysis.people), остальные — та же метка и перекрытие
    рамок (в долях высоты кадра, с поправкой на сдвиг и приближение камеры по лицам)."""
    fa, fb = frame_people(a.subjects, a.size, people), frame_people(b.subjects, b.size, people)
    pa = [x for x in a.subjects.items if x.category is SubjectCategory.PERSON]
    pb = [x for x in b.subjects.items if x.category is SubjectCategory.PERSON]
    alignment = align(fa, fb, people)
    out = {} if alignment is None else {pa[i].index: pb[j].index for i, j in alignment.pairs}

    def norm(box: Box, size: Size) -> Box:
        k = 1.0 / size.height
        return Box(box.x0 * k, box.y0 * k, box.x1 * k, box.y1 * k)

    def moved(box: Box) -> Box:
        if alignment is None:
            return box
        p0, p1 = alignment.forward(Point(box.x0, box.y0)), alignment.forward(Point(box.x1, box.y1))
        return Box(p0.x, p0.y, p1.x, p1.y)

    taken = set(out.values())
    candidates = []
    for x in a.subjects.items:
        if x.index in out:
            continue
        bx = moved(norm(x.box, a.size))
        for y in b.subjects.items:
            if y.index in taken or y.label != x.label:
                continue
            iou = bx.iou(norm(y.box, b.size))
            if iou >= p.track_iou:
                candidates.append((1.0 - iou, x.index, y.index))
    return out | greedy(candidates)


def series_main(
    frames: Sequence[FrameInput], p: FindingParams, people: PeopleParams = PeopleParams()
) -> list[int | None]:
    """Главный объект серии в каждом кадре (Subject.index; None — в кадре его нет).

    Объект один и тот же в соседних кадрах, если их связывает сопоставление (_links); так
    складываются «треки». Главный объект серии — трек, который главный (main_subject) в
    большинстве кадров, при равенстве — с большей суммой заметности. Иначе прохожий,
    оказавшийся крупнее в одном кадре, стал бы в нём главным, и резкость сравнивалась бы
    у разных людей."""
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(x: tuple[int, int]) -> tuple[int, int]:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(1, len(frames)):
        for ia, ib in _links(frames[i - 1], frames[i], p, people).items():
            parent[find((i, ib))] = find((i - 1, ia))
    votes: Counter[tuple[int, int]] = Counter()
    for i, fr in enumerate(frames):
        own = main_subject(fr.report, p, fr.subjects)
        if own is not None:
            votes[find((i, own))] += 1
    if not votes:
        return [None] * len(frames)
    weight: dict[tuple[int, int], float] = {}
    for i, fr in enumerate(frames):
        for x in fr.subjects.items:
            root = find((i, x.index))
            weight[root] = weight.get(root, 0.0) + x.prominence
    track = max(votes, key=lambda t: (votes[t], weight.get(t, 0.0)))
    out: list[int | None] = []
    for i, fr in enumerate(frames):
        members = [x.index for x in fr.subjects.items if find((i, x.index)) == track]
        out.append(min(members) if members else None)
    return out


def series_facts(
    frames: Sequence[FrameInput | None],
    p: FindingParams,
    people: PeopleParams = PeopleParams(),
) -> list[FrameFacts | None]:
    """Факты кадров серии (None — кадр не проанализирован) с главным объектом серии. Где
    его нет, главный — свой (по нему глаза, срез, экспозиция), но резкость такого кадра с
    остальными не сравнивается: это другой объект."""
    present = [(i, fr) for i, fr in enumerate(frames) if fr is not None]
    mains = series_main([fr for _, fr in present], p, people)
    out: list[FrameFacts | None] = [None] * len(frames)
    for (i, fr), m in zip(present, mains, strict=True):
        f = frame_facts(fr.report, fr.subjects, fr.size, p, people, fr.exposure, main=m)
        f = replace(f, view=fr.view)
        if m is None and f.main_subject is not None and any(x is not None for x in mains):
            f = replace(f, main=None, targets=())
        out[i] = f
    return out


def common_level(facts: Sequence[FrameFacts | None]) -> TargetLevel | None:
    """Уровень цели, на котором резкость сравнивается во всей серии: самый важный из
    измеримых во всех кадрах, где главный объект вообще измерим. Расфокус уменьшает число
    краёв, и мягкий глаз уходит ниже порога опоры — сравнивать его кадр «по лицу», а
    резкие соседние «по глазу», значило бы не сравнивать вовсе. Общего уровня нет —
    уровень, измеримый в большинстве кадров (при равенстве — важнейший)."""
    levels = [{t.target.level for t in f.targets} for f in facts if f is not None and f.targets]
    if not levels:
        return None
    common = set.intersection(*levels)
    if common:
        return min(common)
    counts = Counter(level for each in levels for level in each)
    return min(counts, key=lambda level: (-counts[level], level))


def at_level(f: FrameFacts, level: TargetLevel | None) -> FrameFacts:
    """Факты кадра с главной целью на уровне серии; у кадра его нет — главной цели нет."""
    main = next((t for t in f.targets if t.target.level == level), None)
    return replace(f, main=main)


@dataclass(frozen=True, slots=True)
class SeriesContext:
    """Лучшие показатели серии: σ главной цели по уровню; σ самой резкой части кадров
    вместе с их видом — она сравнивается только между кадрами одного вида."""

    best_target: dict[TargetLevel, float]
    frames: tuple[tuple[float, npt.NDArray[np.float32] | None], ...]
    same_view: float
    tones: tuple[float, ...] = ()  # exposure_tone кадров серии

    def _same(self, view: npt.NDArray[np.float32] | None) -> list[float]:
        return [
            sigma
            for sigma, other in self.frames
            if view is None or other is None or float(view @ other) >= self.same_view
        ]

    def best_frame(self, view: npt.NDArray[np.float32] | None) -> float | None:
        """Наименьшая σ самой резкой части среди кадров того же вида (сходство не ниже
        same_view); вид неизвестен (у кадра или у соседа) — сравнивается со всеми."""
        sigmas = self._same(view)
        return min(sigmas) if sigmas else None

    def same_view_frames(self, view: npt.NDArray[np.float32] | None) -> int:
        """Сколько кадров серии того же вида (вместе с самим кадром)."""
        return len(self._same(view))


def viewed(sigma: float, size: Size) -> float:
    """σ при одинаковом размере просмотра — в долях длинной стороны кадра. В серии бывают
    кадры разного разрешения (телефон снимает то 12, то 50 Мп): у 50-Мп кадра σ в пикселях
    кадра вдвое больше при той же резкости на экране, и в пикселях он выходил «мягче» и с
    «промахом фокуса» (Dep1, 4 серии из 33). У кадров одного размера отношения те же."""
    return sigma / max(size.width, size.height, 1)


def series_context(
    facts: Sequence[FrameFacts], p: FindingParams = FindingParams()
) -> SeriesContext:
    """Лучшие σ серии — при одинаковом размере просмотра (viewed)."""
    best: dict[TargetLevel, float] = {}
    for f in facts:
        if f.main is not None and (sigma := f.main.edge_sigma_frame) is not None:
            level = f.main.target.level
            best[level] = min(best.get(level, math.inf), viewed(sigma, f.size))
    frames = tuple(
        (viewed(f.frame_sigma, f.size), f.view) for f in facts if f.frame_sigma is not None
    )
    tones = tuple(t for f in facts if (t := exposure_tone(f)) is not None)
    return SeriesContext(best, frames, p.same_view, tones)


GAMMA = 2.2  # Y′ ≈ свет^(1/2,2): отношение тонов в ступенях — log2 · GAMMA
MIN_TONE = 0.01  # темнее — тон не сравнивается: log2 у почти чёрного — шум


def exposure_tone(f: FrameFacts) -> float | None:
    """Середина тонов главного объекта, без него — кадра; None — не мерили или почти чёрное."""
    t = f.main_tones if f.main_tones is not None else f.frame_tones
    return None if t is None or t.p50 < MIN_TONE else t.p50


def ev_offset(f: FrameFacts, ctx: SeriesContext) -> float | None:
    """На сколько ступеней кадр светлее (+) или темнее (−) медианы остальных кадров серии;
    None — сравнить не с чем (серия из одного кадра или тон не мерили)."""
    own = exposure_tone(f)
    if own is None:
        return None
    others = list(ctx.tones)
    if own in others:
        others.remove(own)
    if not others:
        return None
    return GAMMA * math.log2(own / statistics.median(others))


def target_ratio(f: FrameFacts, ctx: SeriesContext) -> float | None:
    """σ главной цели / лучшая σ такой же цели в серии при одинаковом размере просмотра
    (1 — резче всех; у серии из одного кадра — всегда 1: сравнить не с чем); None — нет цели."""
    if f.main is None:
        return None
    sigma = f.main.edge_sigma_frame
    best = ctx.best_target.get(f.main.target.level)
    if sigma is None or best is None or best <= 0:
        return None
    return viewed(sigma, f.size) / best


def frame_ratio(f: FrameFacts, ctx: SeriesContext) -> float | None:
    """σ самой резкой части кадра / лучшая такая σ среди кадров того же вида в серии — при
    одинаковом размере просмотра."""
    if f.frame_sigma is None:
        return None
    best = ctx.best_frame(f.view)
    if best is None or best <= 0:
        return None
    return viewed(f.frame_sigma, f.size) / best


def soft_in_series(f: FrameFacts, ctx: SeriesContext) -> float | None:
    """Во сколько раз кадр мягче лучшего в серии: по главной цели, без неё — по самой
    резкой части кадра; None — сравнить не с чем."""
    return target_ratio(f, ctx) if f.main is not None else frame_ratio(f, ctx)


def is_shake(f: FrameFacts, ctx: SeriesContext, p: FindingParams) -> bool:
    """Шевелёнка: смазан кадр целиком, и главная цель с ним в одном направлении (или мягка
    без измеримого направления). Смазан только фон при резкой цели — проводка, не дефект.
    Кадр, уже мягкий в серии, — шевелёнка и при направленности слабее (frame_skew): мягкость
    та же, и вопрос только, смаз это или расфокус."""
    if f.frame_motion is not None:
        if f.main is None:
            # главное — кадр, и он смазан. Есть кадры того же вида — смазанный ещё и мягче
            # лучшего из них: у воды, сеток и текста направленность кадра высока и у резкого
            # (река с катера, 50 Мп: у соседей 1,62–1,75, у 160351 — 2,46 при σ кадра 1,33 от
            # лучшего соседа; ложная шевелёнка уводила в брак). Шевелёнка без главного объекта
            # (28 снимков телефона, смаз 5 px на экране) — σ кадра 1,47–6,6 от исходника в 27
            # случаях из 28. Одиночный кадр сравнить не с чем — решает направленность.
            if ctx.same_view_frames(f.view) < 2:
                return True
            fr = frame_ratio(f, ctx)
            return fr is not None and fr >= p.soft_ratio
        if f.main_motion is not None:
            return _angle_diff(f.frame_motion.angle, f.main_motion.angle) <= p.shake_angle
        rel = target_ratio(f, ctx)
        return rel is not None and rel >= p.soft_ratio
    rel = soft_in_series(f, ctx)
    if f.frame_skew is None or rel is None or rel < p.soft_ratio:
        return False
    if f.main_motion is not None:
        return _angle_diff(f.frame_skew.angle, f.main_motion.angle) <= p.shake_angle
    return True


def _motion_severity(m: Motion) -> float:
    """σ вдоль / поперёк: 2 (порог) — 0,5, 3 и больше — 1."""
    return max(0.0, min(1.0, (m.ratio - 1.0) / 2.0))


def _soft_severity(ratio: float) -> float:
    """Во сколько раз мягче лучшего: 1,4 (порог) — 0,4, вдвое и больше — 1."""
    return max(0.0, min(1.0, ratio - 1.0))


def findings(f: FrameFacts, ctx: SeriesContext, p: FindingParams) -> tuple[Finding, ...]:
    """Находки кадра в серии. Уверенность (confidence) — предварительная, до разметки."""
    out: list[Finding] = []
    region = _region_box(f)
    subject = None if f.main_subject is None else f.main_subject.index
    shake = is_shake(f, ctx, p)
    if shake and (m := f.frame_motion or f.frame_skew) is not None:
        severity = _motion_severity(m)
        evidence = {"ratio": m.ratio, "angle": m.degrees}
        if f.frame_motion is None:
            # направленность слабая, а кадр мягок — заметность та же, что была бы у «мягко
            # всё», иначе заметная шевелёнка выходила бы видимой только при 100 %
            rel = soft_in_series(f, ctx) or 1.0
            severity = max(severity, _soft_severity(rel))
            evidence["soft"] = rel
        out.append(Finding(FindingCode.CAMERA_SHAKE, severity, 0.6, None, None, evidence))
    elif f.main_motion is not None:
        m = f.main_motion
        out.append(Finding(FindingCode.SUBJECT_MOTION, _motion_severity(m), 0.6, subject, region,
                           {"ratio": m.ratio, "angle": m.degrees}))  # fmt: skip
    if not shake and f.main_motion is None:
        out += _focus_findings(f, ctx, p, subject, region)
    for index, is_main in f.closed_eyes:
        severity = 1.0 if is_main else p.eye_other_closed_severity
        if index in f.profile_closed:  # в профиль мера ненадёжна: находка, но не брак
            severity = min(severity, p.eye_profile_closed_severity)
        out.append(Finding(FindingCode.EYES_CLOSED, severity, 0.6, index, None, {}))
    for index, is_main in f.half_eyes:  # полузакрыты — дефект, но не брак (LABELING, уровень 1)
        out.append(
            Finding(FindingCode.EYES_HALF_CLOSED, 0.5 if is_main else 0.35, 0.5, index, None, {})
        )
    if f.face_cut:
        out.append(Finding(FindingCode.SUBJECT_CUT, 1.0, 0.7, subject, None, {}))
    elif f.joint_cut:
        out.append(Finding(FindingCode.CUT_AT_JOINT, 0.3, 0.5, subject, None, {}))
    out += _exposure_findings(f, ctx, p, subject)
    return tuple(out)


def _ramp(x: float, threshold: float, full: float) -> float:
    """Тяжесть: на пороге — 0,5, на full и дальше — 1."""
    return max(0.0, min(1.0, 0.5 + 0.5 * (x - threshold) / (full - threshold)))


def _exposure_findings(
    f: FrameFacts, ctx: SeriesContext, p: FindingParams, subject: int | None
) -> list[Finding]:
    """Пересвет и недодержка главного объекта — по нему самому. Без живого главного
    объекта по самому кадру выводов нет (на исключениях выбито 6–88 % кадра по замыслу:
    снег, белый фон, солнце в кадре) — только в сравнении с серией: выбиты света и
    провалены тени у сцены (FindingParams.exposure_ev)."""
    t, frame = f.main_tones, f.frame_tones
    if frame is None:
        return []
    if t is not None and t.clipped >= p.over_clipped:
        severity = _ramp(t.clipped, p.over_clipped, p.over_full)
        evidence = {"clipped": t.clipped, "p50": t.p50}
        return [Finding(FindingCode.SUBJECT_OVEREXPOSED, severity, 0.5, subject, None, evidence)]
    if (
        t is not None
        and t.p95 <= p.under_p95
        and frame.p95 <= p.under_frame_p95
        and t.p50 > p.silhouette_p50
    ):
        severity = _ramp(-t.p95, -p.under_p95, -p.under_full)
        evidence = {"p95": t.p95, "p50": t.p50, "frame_p95": frame.p95}
        return [Finding(FindingCode.SUBJECT_UNDEREXPOSED, severity, 0.5, subject, None, evidence)]
    ev = ev_offset(f, ctx)
    if ev is None:
        return []
    own = frame if t is None else t
    scene = t is None
    over = FindingCode.HIGHLIGHTS_CLIPPED if scene else FindingCode.SUBJECT_OVEREXPOSED
    under = FindingCode.SHADOWS_CRUSHED if scene else FindingCode.SUBJECT_UNDEREXPOSED
    who = None if scene else subject
    if ev >= p.exposure_ev and own.clipped >= p.over_clipped:
        severity = _ramp(own.clipped, p.over_clipped, p.over_full)
        return [Finding(over, severity, 0.5, who, None, {"ev": ev, "clipped": own.clipped})]
    if ev <= -p.exposure_ev and frame.p95 <= p.exposure_dark_p95 and own.p50 > p.silhouette_p50:
        severity = _ramp(-ev, p.exposure_ev, p.exposure_ev_full)
        return [Finding(under, severity, 0.5, who, None, {"ev": ev, "frame_p95": frame.p95})]
    return []


def _focus_findings(
    f: FrameFacts, ctx: SeriesContext, p: FindingParams, subject: int | None, region: Box | None
) -> list[Finding]:
    """Главная цель мягче лучших в серии: резко что-то другое — фокус мимо, резкого нет
    нигде — мягко всё. Без главного объекта — по самой резкой части кадра; если главный
    объект есть, но его не измерить, — выводов нет."""
    if f.main is None and f.main_subject is not None:
        return []
    if f.main is None:
        fr = frame_ratio(f, ctx)
        if fr is None or fr < p.soft_ratio:
            return []
        severity = _visible(_soft_severity(fr), f.frame_sigma, f.size, p)
        return [Finding(FindingCode.SOFT_OVERALL, severity, 0.4, None, None, {"ratio": fr})]
    rel = target_ratio(f, ctx)
    sigma = f.main.edge_sigma_frame
    if rel is None or sigma is None or rel < p.soft_ratio:
        return []
    elsewhere = f.frame_sigma is not None and sigma >= p.elsewhere_ratio * f.frame_sigma
    code = FindingCode.FOCUS_MISSED if elsewhere else FindingCode.SOFT_OVERALL
    evidence = {"ratio": rel, "sigma": sigma, "frame_sigma": f.frame_sigma or 0.0}
    return [Finding(code, _visible(_soft_severity(rel), sigma, f.size, p), 0.5, subject, region,
                    evidence)]  # fmt: skip


def screen_sigma(sigma: float, size: Size, p: FindingParams) -> float:
    """σ в пикселях кадра — на экране (длинная сторона screen_px; меньший снимок — как есть)."""
    return sigma * min(1.0, p.screen_px / max(size.width, size.height, 1))


def _visible(severity: float, sigma: float | None, size: Size, p: FindingParams) -> float:
    """Мягкость, которой на экране целиком не видно, — не выше below_visible."""
    if sigma is not None and screen_sigma(sigma, size, p) < p.visible_sigma:
        return min(severity, p.below_visible)
    return severity


def _region_box(f: FrameFacts) -> Box | None:
    return None if f.main is None else f.main.target.region.bounds()
