"""Язык текстов для людей (docs/I18N.md): русский — исходный, английский — перевод по словарю.

Строки пишутся по-русски прямо в коде и оборачиваются в `tr()`: на языке запроса `tr()` берёт
перевод из `en.py`, без перевода оставляет русский текст (tools/i18n_check.py ловит это
заранее). Язык запроса — cookie `photoranker_lang` (её ставит страница) или заголовок
`X-PhotoRanker-Lang`; без них — русский (телефон и старые клиенты). Язык держит ContextVar:
его ставит `LanguageMiddleware` на время запроса, и обработчики в пуле потоков видят его же.

Тексты, сохранённые по-русски до выдачи (ход задачи `ctx.say`, имена групп «Тема 3»),
переводятся при выдаче — `stored()`: сперва точная строка словаря, затем шаблоны `PATTERNS`.
"""

import re
from collections.abc import Awaitable, Callable, Iterator, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, lru_cache
from http.cookies import SimpleCookie
from typing import Any

LANGS = ("ru", "en")
COOKIE = "photoranker_lang"
HEADER = b"x-photoranker-lang"

_lang: ContextVar[str] = ContextVar("photoranker_lang", default="ru")


def lang() -> str:
    """Язык текущего запроса (или блока `using`): 'ru' | 'en'."""
    return _lang.get()


@contextmanager
def using(code: str) -> Iterator[None]:
    """Тексты внутри блока — на языке code (неизвестный — русский)."""
    token = _lang.set(code if code in LANGS else "ru")
    try:
        yield
    finally:
        _lang.reset(token)


@cache
def _catalog(code: str) -> Any:
    if code == "en":
        from photoranker.i18n import en

        return en
    return None


def tr(text: str, /, **params: object) -> str:
    """Строка на языке запроса; {имя} — подстановки: tr("Нет съёмки {name}", name=x)."""
    cat = _catalog(lang())
    out = str(cat.MESSAGES.get(text, text)) if cat is not None else text
    return out.format(**params) if params else out


def plural_word(n: int, one: str, few: str, many: str) -> str:
    """Слово при числе: русские три формы; по-английски — пара из PLURALS по «одна|две|пять»."""
    cat = _catalog(lang())
    forms = cat.PLURALS.get(f"{one}|{few}|{many}") if cat is not None else None
    if forms is not None:
        return str(forms[0] if abs(n) == 1 else forms[1])
    n10, n100 = n % 10, n % 100
    if n10 == 1 and n100 != 11:
        return one
    if 2 <= n10 <= 4 and not 12 <= n100 <= 14:
        return few
    return many


def plural(n: int, one: str, few: str, many: str) -> str:
    """«5 кадров» / «5 photos»."""
    return f"{n} {plural_word(n, one, few, many)}"


@cache
def _patterns(code: str) -> tuple[tuple[re.Pattern[str], str], ...]:
    cat = _catalog(code)
    return tuple((re.compile(p), out) for p, out in getattr(cat, "PATTERNS", ()))


def stored(text: str) -> str:
    """Текст, сохранённый по-русски (ход задачи, имя группы): по словарю, затем по шаблонам
    (группы регулярного выражения подставляются в {0}, {1}… и сами переводятся)."""
    code = lang()
    if _catalog(code) is None or not text:
        return text
    return _stored(code, text)


@lru_cache(maxsize=16384)
def _stored(code: str, text: str) -> str:
    """Перевод сохранённого текста — с памятью: в ответе Атласа тысячи имён групп, и каждое
    иначе прошло бы все шаблоны."""
    cat = _catalog(code)
    if (exact := cat.MESSAGES.get(text)) is not None:
        return str(exact)
    for pattern, out in _patterns(code):
        if m := pattern.fullmatch(text):
            return out.format(*(_stored(code, g) if g else "" for g in m.groups()))
    return text


def decimal(text: str) -> str:
    """Число с дробью словами: по-русски — запятая («0,85»), по-английски — точка."""
    return text.replace(".", ",") if lang() == "ru" else text


def from_headers(headers: list[tuple[bytes, bytes]]) -> str:
    """Язык из заголовков ASGI: X-PhotoRanker-Lang, затем cookie photoranker_lang."""
    cookie = ""
    for name, value in headers:
        if name == HEADER:
            code = value.decode("latin-1").strip().lower()
            if code in LANGS:
                return code
        elif name == b"cookie":
            cookie = value.decode("latin-1")
    if cookie:
        jar: SimpleCookie = SimpleCookie()
        try:
            jar.load(cookie)
        except Exception:  # чужие cookie с ошибками разбора — не повод падать
            return "ru"
        if (morsel := jar.get(COOKIE)) is not None and morsel.value in LANGS:
            return morsel.value
    return "ru"


Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]


class LanguageMiddleware:
    """ASGI: язык запроса — на всё время его обработки, включая потоковые ответы."""

    def __init__(self, app: Callable[[Scope, Receive, Send], Awaitable[None]]) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        with using(from_headers(scope.get("headers", []))):
            await self.app(scope, receive, send)
