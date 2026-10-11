"""Язык запросов умных альбомов (docs/GROUPS.md, раздел 6).

    человек:Анна и рейтинг>=4 и событие:Банкет
    (место:Казань или место:Свияжск) и не находка:смаз
    сгусток:закаты дата:2026-10-01..2026-10-31          — «и» можно не писать

Условия — поле, сравнение, значение; связки — «и», «или», «не» (and, or, not), скобки.
Значение с пробелами — в кавычках. Разбор — рекурсивный спуск; ошибка говорит, на каком
знаке запроса. Вычисляется над фактами кадра (PhotoFacts), которые собирает манифест.
"""

import calendar
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

from photoranker.domain.findings import FINDING_TEXT, FindingCode


class QueryError(ValueError):
    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} (знак {position + 1})")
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


# поле запроса → вид группы
GROUP_FIELDS = {
    "человек": "person", "person": "person", "люди": "person",
    "событие": "event", "event": "event",
    "место": "place", "place": "place",
    "сгусток": "visual", "тема": "visual", "visual": "visual",
    "серия": "series", "series": "series",
    "коллекция": "manual", "collection": "manual",
    "животное": "animal", "animal": "animal",
}  # fmt: skip
TEXT_FIELDS = {
    "камера": "camera", "camera": "camera",
    "объектив": "lens", "lens": "lens",
    "съёмка": "shoot", "съемка": "shoot", "shoot": "shoot",
    "слово": "keyword", "keyword": "keyword",
}  # fmt: skip
OTHER_FIELDS = {
    "решение": "decision", "decision": "decision",
    "находка": "finding", "finding": "finding",
    "рейтинг": "rating", "звёзды": "rating", "звезды": "rating", "rating": "rating",
    "метка": "color", "color": "color",
    "дата": "date", "date": "date",
}  # fmt: skip
DECISIONS = {
    "лучший": "best", "лучшие": "best", "best": "best",
    "оставить": "keep", "keep": "keep",
    "проверить": "review", "на проверку": "review", "review": "review",
    "брак": "reject", "reject": "reject",
    "дубликат": "duplicate", "дубликаты": "duplicate", "duplicate": "duplicate",
}  # fmt: skip
COLORS = {
    "красная": "red", "красный": "red", "red": "red",
    "жёлтая": "yellow", "желтая": "yellow", "жёлтый": "yellow", "yellow": "yellow",
    "зелёная": "green", "зеленая": "green", "зелёный": "green", "green": "green",
    "синяя": "blue", "синий": "blue", "blue": "blue",
    "фиолетовая": "purple", "фиолетовый": "purple", "purple": "purple",
}  # fmt: skip
AND = frozenset({"и", "and"})
OR = frozenset({"или", "or"})
NOT = frozenset({"не", "not"})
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
            raise QueryError("не разобрать", pos)
        start = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
        if m.group("lp"):
            out.append(_Token("lp", "(", start))
        elif m.group("rp"):
            out.append(_Token("rp", ")", start))
        elif m.group("field") is not None:
            value = m.group("quoted") if m.group("quoted") is not None else m.group("value")
            if value is None:
                raise QueryError("нет значения", m.end())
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
                raise QueryError('кавычки — только у значения: поле:"значение"', start)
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
            raise QueryError(f"не дата: {part!r} (ГГГГ-ММ-ДД, ГГГГ-ММ или ГГГГ)", position) from e

    if ".." in text:
        a, b = text.split("..", 1)
        return one(a, False), one(b, True)
    return one(text, False), one(text, True)


def _term(t: _Token) -> Predicate:
    f, op, value = t.field, t.op, t.value
    if f in GROUP_FIELDS:
        kind = GROUP_FIELDS[f]
        if op not in (":", "="):
            raise QueryError(f"у поля «{f}» сравнение — «:»", t.position)
        return lambda p: any(
            gid == value or _matches_name(value, name) for gid, name in p.groups.get(kind, ())
        )
    if f in TEXT_FIELDS:
        attr = TEXT_FIELDS[f]
        if op not in (":", "="):
            raise QueryError(f"у поля «{f}» сравнение — «:»", t.position)
        needle = value.casefold()
        if attr == "keyword":
            return lambda p: any(needle == k.casefold() for k in p.keywords)
        return lambda p: needle in (getattr(p, attr) or "").casefold()
    if f not in OTHER_FIELDS:
        known = sorted({*GROUP_FIELDS, *TEXT_FIELDS, *OTHER_FIELDS} - {"person", "event", "place"})
        raise QueryError(f"неизвестное поле «{f}»; есть: {', '.join(known[:12])}…", t.position)
    kind = OTHER_FIELDS[f]
    if kind == "rating":
        try:
            n = int(value)
        except ValueError as e:
            raise QueryError(f"рейтинг — число, а не {value!r}", t.position) from e
        cmp: dict[str, Callable[[int], bool]] = {
            ":": lambda r: r == n, "=": lambda r: r == n, ">=": lambda r: r >= n,
            "<=": lambda r: r <= n, ">": lambda r: r > n, "<": lambda r: r < n,
        }  # fmt: skip
        check = cmp[op]
        return lambda p: check(p.rating)
    if op not in (":", "="):
        raise QueryError(f"у поля «{f}» сравнение — «:»", t.position)
    if kind == "decision":
        wanted = DECISIONS.get(value.casefold())
        if wanted is None:
            raise QueryError("решение — лучший, оставить, проверить, брак или дубликат", t.position)
        return lambda p: p.decision == wanted
    if kind == "color":
        color = COLORS.get(value.casefold())
        if color is None:
            raise QueryError("метка — красная, жёлтая, зелёная, синяя или фиолетовая", t.position)
        return lambda p: p.color == color
    if kind == "finding":
        v = value.casefold()
        codes = {
            c.value
            for c in FindingCode
            if c.value == v or c.value.startswith(v + ".") or v in FINDING_TEXT[c].casefold()
        }
        if not codes:
            raise QueryError(f"неизвестная находка {value!r}", t.position)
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
            raise QueryError("запрос оборван: ждём условие", self.end)
        if t.kind == "lp":
            self.take()
            inner = self.expr()
            close = self.peek()
            if close is None or close.kind != "rp":
                raise QueryError("не закрыта скобка", t.position)
            self.take()
            return inner
        if t.kind == "term":
            self.take()
            return _term(t)
        if t.kind == "rp":
            raise QueryError("лишняя закрывающая скобка", t.position)
        raise QueryError(f"ждём условие «поле:значение», а не «{t.text}»", t.position)


def parse(query: str) -> Predicate:
    """Запрос → проверка кадра. QueryError — с местом ошибки."""
    if not query.strip():
        raise QueryError("пустой запрос", 0)
    tokens = _tokens(query)
    parser = _Parser(tokens, len(query))
    predicate = parser.expr()
    rest = parser.peek()
    if rest is not None:
        raise QueryError(
            "лишняя закрывающая скобка" if rest.kind == "rp" else f"лишнее «{rest.text}»",
            rest.position,
        )
    return predicate
