"""Язык запросов умных альбомов (docs/GROUPS.md, раздел 6).

    человек:Анна и рейтинг>=4 и событие:Банкет
    (место:Казань или место:Свияжск) и не находка:смаз
    тема:закаты дата:2026-10-01..2026-10-31          — «и» можно не писать

    person:Anna and rating>=4 and theme:Sunsets       — то же по-английски

Условия — поле, сравнение, значение; связки — «и», «или», «не» (and, or, not), скобки.
Значение с пробелами — в кавычках. Разбор — рекурсивный спуск; ошибка говорит, на каком
знаке запроса. Вычисляется над фактами кадра (PhotoFacts), которые собирает манифест.

Слова запроса — на обоих языках сразу, независимо от языка страницы: у каждого русского поля
и значения есть английское (тема — theme, метка — label, звёзды — stars). Автоматические
имена групп факты кадра несут на обоих языках (manifest.photo_facts), находки ищутся и по
английскому названию. Ошибки — на языке запроса (docs/I18N.md).
"""

import calendar
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

from photoranker.domain.findings import FINDING_TEXT, FindingCode
from photoranker.i18n import lang, tr, using


class QueryError(ValueError):
    """message — уже на языке запроса (tr), position — с нуля."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(tr("{message} (знак {n})", message=message, n=position + 1))
        self.message = message
        self.position = position


@dataclass(frozen=True, slots=True)
class PhotoFacts:
    """Что известно о кадре для запроса (собирается из записи манифеста)."""

    photo_id: str
    shoot: str
    decision: str  # итог: best, keep, review, reject, duplicate
    rating: int
    color: str | None
    findings: tuple[str, ...]  # коды находок, кроме info
    day: date | None  # по часам камеры
    camera: str | None
    lens: str | None
    keywords: tuple[str, ...]
    groups: Mapping[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    # вид группы → ((id, имя), …)


# Слова запроса — сам язык запросов, а не тексты для перевода (i18n: нет): русские и
# английские работают всегда.
# поле запроса → вид группы
GROUP_FIELDS = {
    "человек": "person", "person": "person", "люди": "person", "people": "person",  # i18n: нет
    "событие": "event", "event": "event",  # i18n: нет
    "место": "place", "place": "place",  # i18n: нет
    "сгусток": "visual", "тема": "visual", "visual": "visual", "theme": "visual",  # i18n: нет
    "серия": "series", "series": "series",  # i18n: нет
    "коллекция": "manual", "collection": "manual",  # i18n: нет
    "животное": "animal", "animal": "animal",  # i18n: нет
}  # fmt: skip
TEXT_FIELDS = {
    "камера": "camera", "camera": "camera",  # i18n: нет
    "объектив": "lens", "lens": "lens",  # i18n: нет
    "съёмка": "shoot", "съемка": "shoot", "shoot": "shoot",  # i18n: нет
    "слово": "keyword", "keyword": "keyword", "word": "keyword",  # i18n: нет
}  # fmt: skip
OTHER_FIELDS = {
    "решение": "decision", "decision": "decision",  # i18n: нет
    "находка": "finding", "finding": "finding", "issue": "finding",  # i18n: нет
    "рейтинг": "rating", "звёзды": "rating", "звезды": "rating", "rating": "rating",  # i18n: нет
    "stars": "rating",
    "метка": "color", "color": "color", "label": "color",  # i18n: нет
    "дата": "date", "date": "date",  # i18n: нет
}  # fmt: skip
DECISIONS = {
    "лучший": "best", "лучшие": "best", "best": "best",  # i18n: нет
    "оставить": "keep", "keep": "keep",  # i18n: нет
    "проверить": "review", "на проверку": "review", "review": "review",  # i18n: нет
    "брак": "reject", "reject": "reject", "rejects": "reject",  # i18n: нет
    "дубликат": "duplicate", "дубликаты": "duplicate", "duplicate": "duplicate",  # i18n: нет
    "duplicates": "duplicate",
}  # fmt: skip
COLORS = {
    "красная": "red", "красный": "red", "red": "red",  # i18n: нет
    "жёлтая": "yellow", "желтая": "yellow", "жёлтый": "yellow", "yellow": "yellow",  # i18n: нет
    "зелёная": "green", "зеленая": "green", "зелёный": "green", "green": "green",  # i18n: нет
    "синяя": "blue", "синий": "blue", "blue": "blue",  # i18n: нет
    "фиолетовая": "purple", "фиолетовый": "purple", "purple": "purple",  # i18n: нет
}  # fmt: skip
AND = frozenset({"и", "and"})  # i18n: нет
OR = frozenset({"или", "or"})  # i18n: нет
NOT = frozenset({"не", "not"})  # i18n: нет
# поля для подсказки в ошибке «неизвестное поле» — на языке страницы
FIELD_HINT = {
    "ru": ("человек", "событие", "место", "тема", "серия", "коллекция",  # i18n: нет
           "животное", "камера", "объектив", "съёмка", "слово", "решение",  # i18n: нет
           "находка", "рейтинг", "метка", "дата"),  # i18n: нет
    "en": ("person", "event", "place", "theme", "series", "collection", "animal", "camera",
           "lens", "shoot", "keyword", "decision", "finding", "rating", "label", "date"),
}  # fmt: skip
_TOKEN = re.compile(
    r"""\s*(?:(?P<lp>\()|(?P<rp>\))|(?P<field>[^\s():<>=!"]+)\s*(?P<op>>=|<=|:|=|>|<)\s*"""
    r"""(?:"(?P<quoted>[^"]*)"|(?P<value>[^\s()]+))|(?P<word>[^\s()]+))"""
)

type Predicate = Callable[[PhotoFacts], bool]


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str  # lp, rp, term, word
    text: str
    position: int
    field: str = ""
    op: str = ""
    value: str = ""


def _tokens(query: str) -> list[_Token]:
    out: list[_Token] = []
    pos = 0
    while pos < len(query):
        if query[pos:].strip() == "":
            break
        m = _TOKEN.match(query, pos)
        if m is None or m.end() == pos:
            raise QueryError(tr("не разобрать"), pos)
        start = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
        if m.group("lp"):
            out.append(_Token("lp", "(", start))
        elif m.group("rp"):
            out.append(_Token("rp", ")", start))
        elif m.group("field") is not None:
            value = m.group("quoted") if m.group("quoted") is not None else m.group("value")
            if value is None:
                raise QueryError(tr("нет значения"), m.end())
            out.append(
                _Token(
                    "term",
                    m.group(0).strip(),
                    start,
                    m.group("field").casefold(),
                    m.group("op"),
                    value,
                )
            )
        else:
            word = m.group("word")
            if '"' in word:
                raise QueryError(tr('кавычки — только у значения: поле:"значение"'), start)
            out.append(_Token("word", word, start))
        pos = m.end()
    return out


def _matches_name(value: str, name: str) -> bool:
    """«Казань» совпадает с «Казань», «Казань, Пасси», «Казань (2)», «Казань · …»."""
    v, n = value.casefold(), name.casefold()
    return n == v or n.startswith((v + ",", v + " (", v + " ·"))


def _parse_date(text: str, position: int) -> tuple[date, date]:
    """«2026-10-07», «2026-10», «2026» или интервал «A..B» → (первый, последний день)."""

    def one(part: str, end: bool) -> date:
        try:
            if re.fullmatch(r"\d{4}", part):
                return date(int(part), 12, 31) if end else date(int(part), 1, 1)
            if re.fullmatch(r"\d{4}-\d{2}", part):
                y, m = (int(x) for x in part.split("-"))
                return date(y, m, calendar.monthrange(y, m)[1] if end else 1)
            return date.fromisoformat(part)
        except ValueError as e:
            message = tr("не дата: {value} (ГГГГ-ММ-ДД, ГГГГ-ММ или ГГГГ)", value=repr(part))
            raise QueryError(message, position) from e

    if ".." in text:
        a, b = text.split("..", 1)
        return one(a, False), one(b, True)
    return one(text, False), one(text, True)


def _colon_only(f: str, position: int) -> QueryError:
    return QueryError(tr("у поля «{field}» сравнение — «:»", field=f), position)


def _finding_names(code: FindingCode) -> tuple[str, str]:
    """Название находки по-русски и по-английски: «находка:смаз» и «finding:blur»."""
    ru = FINDING_TEXT[code]
    with using("en"):
        return ru.casefold(), tr(ru).casefold()


def _term(t: _Token) -> Predicate:
    f, op, value = t.field, t.op, t.value
    if f in GROUP_FIELDS:
        kind = GROUP_FIELDS[f]
        if op not in (":", "="):
            raise _colon_only(f, t.position)
        return lambda p: any(
            gid == value or _matches_name(value, name) for gid, name in p.groups.get(kind, ())
        )
    if f in TEXT_FIELDS:
        attr = TEXT_FIELDS[f]
        if op not in (":", "="):
            raise _colon_only(f, t.position)
        needle = value.casefold()
        if attr == "keyword":
            return lambda p: any(needle == k.casefold() for k in p.keywords)
        return lambda p: needle in (getattr(p, attr) or "").casefold()
    if f not in OTHER_FIELDS:
        known = ", ".join(FIELD_HINT.get(lang(), FIELD_HINT["ru"]))
        raise QueryError(
            tr("неизвестное поле «{field}»; есть: {fields}", field=f, fields=known), t.position
        )
    kind = OTHER_FIELDS[f]
    if kind == "rating":
        try:
            n = int(value)
        except ValueError as e:
            message = tr("рейтинг — число, а не {value}", value=repr(value))
            raise QueryError(message, t.position) from e
        cmp: dict[str, Callable[[int], bool]] = {
            ":": lambda r: r == n, "=": lambda r: r == n, ">=": lambda r: r >= n,
            "<=": lambda r: r <= n, ">": lambda r: r > n, "<": lambda r: r < n,
        }  # fmt: skip
        check = cmp[op]
        return lambda p: check(p.rating)
    if op not in (":", "="):
        raise _colon_only(f, t.position)
    if kind == "decision":
        wanted = DECISIONS.get(value.casefold())
        if wanted is None:
            message = tr("решение — лучший, оставить, проверить, брак или дубликат")
            raise QueryError(message, t.position)
        return lambda p: p.decision == wanted
    if kind == "color":
        color = COLORS.get(value.casefold())
        if color is None:
            message = tr("метка — красная, жёлтая, зелёная, синяя или фиолетовая")
            raise QueryError(message, t.position)
        return lambda p: p.color == color
    if kind == "finding":
        v = value.casefold()
        codes = {
            c.value
            for c in FindingCode
            if c.value == v
            or c.value.startswith(v + ".")
            or any(v in name for name in _finding_names(c))
        }
        if not codes:
            raise QueryError(tr("неизвестная находка {value}", value=repr(value)), t.position)
        return lambda p: any(c in codes for c in p.findings)
    lo, hi = _parse_date(value, t.position)
    return lambda p: p.day is not None and lo <= p.day <= hi


class _Parser:
    def __init__(self, tokens: Sequence[_Token], end: int) -> None:
        self.tokens = tokens
        self.i = 0
        self.end = end

    def peek(self) -> _Token | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self) -> _Token:
        t = self.tokens[self.i]
        self.i += 1
        return t

    def expr(self) -> Predicate:
        parts = [self.conj()]
        while (t := self.peek()) is not None and t.kind == "word" and t.text.casefold() in OR:
            self.take()
            parts.append(self.conj())
        return parts[0] if len(parts) == 1 else (lambda p: any(f(p) for f in parts))

    def conj(self) -> Predicate:
        parts = [self.neg()]
        while (t := self.peek()) is not None and not (
            t.kind == "rp" or (t.kind == "word" and t.text.casefold() in OR)
        ):
            if t.kind == "word" and t.text.casefold() in AND:
                self.take()
            parts.append(self.neg())
        return parts[0] if len(parts) == 1 else (lambda p: all(f(p) for f in parts))

    def neg(self) -> Predicate:
        t = self.peek()
        if t is not None and t.kind == "word" and t.text.casefold() in NOT:
            self.take()
            inner = self.neg()
            return lambda p: not inner(p)
        return self.atom()

    def atom(self) -> Predicate:
        t = self.peek()
        if t is None:
            raise QueryError(tr("запрос оборван: ждём условие"), self.end)
        if t.kind == "lp":
            self.take()
            inner = self.expr()
            close = self.peek()
            if close is None or close.kind != "rp":
                raise QueryError(tr("не закрыта скобка"), t.position)
            self.take()
            return inner
        if t.kind == "term":
            self.take()
            return _term(t)
        if t.kind == "rp":
            raise QueryError(tr("лишняя закрывающая скобка"), t.position)
        raise QueryError(tr("ждём условие «поле:значение», а не «{text}»", text=t.text), t.position)


def parse(query: str) -> Predicate:
    """Запрос → проверка кадра. QueryError — с местом ошибки."""
    if not query.strip():
        raise QueryError(tr("пустой запрос"), 0)
    tokens = _tokens(query)
    parser = _Parser(tokens, len(query))
    predicate = parser.expr()
    rest = parser.peek()
    if rest is not None:
        raise QueryError(
            tr("лишняя закрывающая скобка")
            if rest.kind == "rp"
            else tr("лишнее «{text}»", text=rest.text),
            rest.position,
        )
    return predicate
