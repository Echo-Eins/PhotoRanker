#!/usr/bin/env python3
"""Проверка перевода (docs/I18N.md): русские строки без перевода и ключи без английского.

Страница (src/photoranker/web/static/ui/**/*.js): каждая строка с кириллицей — ключ `t('…')`
или формы `plural(n, '…', '…', '…')` / `pluralWord(…)`; ключ и формы есть в словаре
`ui/i18n/en.js`. Сервер (модули USER_FACING): каждая строка с кириллицей — ключ `tr("…")`,
формы `plural(…)` / `plural_word(…)` или текст, который переводится при выдаче (`stored`),
и он есть в `photoranker/i18n/en.py`. Строки для разработчика (журнал, исключения внутри,
описания) не в счёт: докстроки, вызовы log.*/logger.*, строки с пометкой `i18n: нет` в
комментарии той же строки.

    tools/i18n_check.py                 # итог по файлам; код 1, если есть непереведённое
    tools/i18n_check.py --list [путь…]  # каждая строка: файл:строка: текст
"""

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "src/photoranker/web/static/ui"
PKG = ROOT / "src/photoranker"
CYR = re.compile(r"[А-Яа-яЁё]")
IGNORE = "i18n: нет"

# Модули сервера, чьи тексты видит человек: ответы API, ход задач, журнал решений, манифест
# и экспорт, имена групп, ошибки запросов умных альбомов.
USER_FACING = (
    "server/api/*.py",
    "server/app.py",
    "server/trace.py",
    "server/manifest.py",
    "server/tasks.py",
    "server/regroup.py",
    "server/groups.py",
    "server/query.py",
    "server/restore.py",
    "server/uploads.py",
    "server/jobs.py",
    "web/library.py",
    "domain/findings.py",
    "refine.py",
    # ошибки умных альбомов и графа Атласа, сопряжения и загрузки, области и раскладок Атласа,
    # исправления резкости (названия видов, ошибки области)
    "server/albums.py",
    "server/graph.py",
    "server/auth.py",
    "server/objects.py",
    "atlas/data.py",
    "atlas/service.py",
    "atlas/layouts.py",
    "restore.py",
)


@dataclass(frozen=True)
class Hit:
    file: str
    line: int
    text: str
    why: str  # "нет t()" | "нет перевода" | "f-строка в tr()"


# ---------- страница: разбор JS на лексемы ----------

_PUNCT_BEFORE_REGEX = set("(,=:[!&|?{};+-*%<>~^")
_KEYWORDS_BEFORE_REGEX = {
    "return",
    "typeof",
    "case",
    "in",
    "of",
    "delete",
    "void",
    "throw",
    "new",
    "else",
    "do",
    "await",
    "yield",
}


@dataclass
class Tok:
    kind: str  # id | str | tpl | punct | num
    value: str
    line: int
    parts: list[str] | None = None  # шаблон: неизменные куски
    exprs: list[list["Tok"]] | None = None  # шаблон: лексемы ${…}


def _lex(
    src: str, i: int = 0, line: int = 1, stop: str | None = None
) -> tuple[list[Tok], int, int]:
    """Лексемы до конца или до закрывающей `stop` (для ${…}); комментарии пропускаются."""
    toks: list[Tok] = []
    depth = 0
    n = len(src)

    def prev_allows_regex() -> bool:
        if not toks:
            return True
        p = toks[-1]
        if p.kind == "punct":
            return p.value in _PUNCT_BEFORE_REGEX
        if p.kind == "id":
            return p.value in _KEYWORDS_BEFORE_REGEX
        return False

    while i < n:
        c = src[i]
        if c == "\n":
            line += 1
            i += 1
        elif c in " \t\r":
            i += 1
        elif src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            line += src.count("\n", i, j)
            i = j
        elif c in "'\"":
            j, buf = i + 1, []
            while j < n and src[j] != c:
                if src[j] == "\\" and j + 1 < n:
                    buf.append(src[j : j + 2])
                    j += 2
                    continue
                buf.append(src[j])
                j += 1
            toks.append(Tok("str", "".join(buf), line))
            line += src.count("\n", i, j)
            i = j + 1
        elif c == "`":
            start_line = line
            j, parts, exprs, buf = i + 1, [], [], []
            while j < n and src[j] != "`":
                if src[j] == "\\" and j + 1 < n:
                    buf.append(src[j : j + 2])
                    j += 2
                elif src.startswith("${", j):
                    parts.append("".join(buf))
                    buf = []
                    sub, j, line = _lex(src, j + 2, line, stop="}")
                    exprs.append(sub)
                else:
                    if src[j] == "\n":
                        line += 1
                    buf.append(src[j])
                    j += 1
            parts.append("".join(buf))
            toks.append(Tok("tpl", "".join(parts), start_line, parts, exprs))
            i = j + 1
        elif c == "/" and prev_allows_regex():
            j, cls = i + 1, False
            while j < n and src[j] != "\n":
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == "[":
                    cls = True
                elif src[j] == "]":
                    cls = False
                elif src[j] == "/" and not cls:
                    break
                j += 1
            j += 1
            while j < n and src[j].isalpha():
                j += 1
            toks.append(Tok("punct", "regex", line))
            i = j
        elif c.isalpha() or c in "_$":
            j = i
            while j < n and (src[j].isalnum() or src[j] in "_$"):
                j += 1
            toks.append(Tok("id", src[i:j], line))
            i = j
        elif c.isdigit():
            j = i
            while j < n and (src[j].isalnum() or src[j] in "._"):
                j += 1
            toks.append(Tok("num", src[i:j], line))
            i = j
        else:
            if stop and c == "{":
                depth += 1
            elif stop and c == "}":
                if depth == 0:
                    return toks, i + 1, line
                depth -= 1
            toks.append(Tok("punct", c, line))
            i += 1
    return toks, i, line


def _callee(toks: list[Tok], k: int) -> tuple[str | None, int]:
    """Вызов, внутри скобок которого стоит лексема k: (имя, номер аргумента) или (None, -1)."""
    depth, arg = 0, 0
    for j in range(k - 1, -1, -1):
        v = toks[j]
        if v.kind != "punct":
            continue
        if v.value in ")]}":
            depth += 1
        elif v.value in "([{":
            if depth == 0:
                if v.value != "(":
                    return None, -1
                name = toks[j - 1].value if j and toks[j - 1].kind == "id" else None
                return name, arg
            depth -= 1
        elif v.value == "," and depth == 0:
            arg += 1
    return None, -1


def _js_strings(toks: list[Tok]) -> Iterator[tuple[Tok, str | None, int]]:
    """Строки и шаблоны с кириллицей: (лексема, вызов, номер аргумента)."""
    for k, tok in enumerate(toks):
        if tok.kind == "tpl":
            for sub in tok.exprs or []:
                yield from _js_strings(sub)
        # исходник шейдера: кириллица там — комментарии GLSL
        if tok.kind == "tpl" and "void main" in tok.value:
            continue
        if tok.kind in ("str", "tpl") and CYR.search(tok.value):
            name, arg = _callee(toks, k)
            yield tok, name, arg


def _unescape(s: str) -> str:
    try:
        return str(json.loads('"' + s.replace('"', '\\"').replace("\\'", "'") + '"'))
    except json.JSONDecodeError:
        return s


def en_ui() -> dict[str, object]:
    node = shutil.which("node")
    if node is None:
        raise SystemExit("нужен Node.js в PATH")
    url = (UI / "i18n/en.js").as_uri()
    out = subprocess.run(
        [node, "--input-type=module", "-e",
         f"import d from {json.dumps(url)}; console.log(JSON.stringify(d))"],
        capture_output=True, encoding="utf-8", check=True,
    )  # fmt: skip
    return dict(json.loads(out.stdout))


def part_conflicts() -> list[Hit]:
    """Ключ в двух частях словаря с разными переводами: страница взяла бы последний."""
    node = shutil.which("node")
    if node is None:
        raise SystemExit("нужен Node.js в PATH")
    parts = sorted((UI / "i18n").glob("en-*.js"))
    script = (
        "const out = {};"
        + "".join(
            f"out[{json.dumps(p.name)}] = (await import({json.dumps(p.as_uri())})).default;"
            for p in parts
        )
        + "console.log(JSON.stringify(out));"
    )
    out = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True, encoding="utf-8", check=True,
    )  # fmt: skip
    seen: dict[str, tuple[str, object]] = {}
    hits: list[Hit] = []
    for name, part in json.loads(out.stdout).items():
        for key, value in part.items():
            if key in seen and seen[key][1] != value:
                where = f"src/photoranker/web/static/ui/i18n/{name}"
                hits.append(
                    Hit(
                        where,
                        0,
                        f"{key} → {value!r}, в {seen[key][0]}: {seen[key][1]!r}",
                        "разный перевод",
                    )
                )
            seen.setdefault(key, (name, value))
    return hits


def check_ui(files: list[Path], en: dict[str, object]) -> list[Hit]:
    hits: list[Hit] = []
    for path in files:
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        toks, _, _ = _lex(src)
        rel = str(path.relative_to(ROOT)).replace("\\", "/")
        plural_args: dict[int, list[Tok]] = {}
        for tok, name, arg in _js_strings(toks):
            if IGNORE in (lines[tok.line - 1] if tok.line - 1 < len(lines) else ""):
                continue
            text = _unescape(tok.value)
            if name == "t" and arg == 0 and tok.kind == "str":
                if text not in en:
                    hits.append(Hit(rel, tok.line, text, "нет перевода"))
            elif name in ("plural", "pluralWord") and arg in (1, 2, 3) and tok.kind == "str":
                plural_args.setdefault(tok.line, []).append(tok)
            else:
                hits.append(
                    Hit(rel, tok.line, text if tok.kind == "str" else f"`{tok.value}`", "нет t()")
                )
        # формы при числе: ключ «одна|две|пять» по строкам вызова
        for line, forms in plural_args.items():
            for k in range(0, len(forms) - 2, 3):
                key = "|".join(_unescape(f.value) for f in forms[k : k + 3])
                if key not in en:
                    hits.append(Hit(rel, line, key, "нет перевода"))
    return hits


# ---------- сервер ----------


def en_server() -> tuple[dict[str, str], dict[str, tuple[str, str]], list[re.Pattern[str]]]:
    sys.path.insert(0, str(ROOT / "src"))
    from photoranker.i18n import en

    return en.MESSAGES, en.PLURALS, [re.compile(p) for p, _ in en.PATTERNS]


def _docstrings(tree: ast.AST) -> set[int]:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                out.add(id(body[0].value))
    return out


def _call_name(node: ast.Call) -> str:
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        base = f.value.id if isinstance(f.value, ast.Name) else ""
        return f"{base}.{f.attr}"
    return ""


def check_server(files: list[Path]) -> list[Hit]:
    messages, plurals, patterns = en_server()
    hits: list[Hit] = []
    for path in files:
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        tree = ast.parse(src)
        rel = str(path.relative_to(ROOT)).replace("\\", "/")
        skip = _docstrings(tree)
        handled: set[int] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node).rsplit(".", 1)[-1]
            full = _call_name(node)
            if full.split(".")[0] in ("log", "logger", "LOG") or full.startswith("logging."):
                for sub in ast.walk(node):
                    handled.add(id(sub))
                continue
            if name in ("tr", "stored_key") and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    handled.add(id(first))
                    if CYR.search(first.value) and first.value not in messages:
                        hits.append(Hit(rel, first.lineno, first.value, "нет перевода"))
                elif isinstance(first, ast.JoinedStr):
                    for sub in ast.walk(first):
                        handled.add(id(sub))
                    hits.append(Hit(rel, first.lineno, ast.unparse(first), "f-строка в tr()"))
            if name in ("plural", "plural_word") and len(node.args) >= 4:
                forms = node.args[1:4]
                if all(isinstance(f, ast.Constant) and isinstance(f.value, str) for f in forms):
                    for f in forms:
                        handled.add(id(f))
                    key = "|".join(f.value for f in forms)  # type: ignore[attr-defined]
                    if key not in plurals:
                        hits.append(Hit(rel, node.lineno, key, "нет перевода"))
        for node in ast.walk(tree):
            if id(node) in skip or id(node) in handled:
                continue
            if isinstance(node, ast.JoinedStr):
                for sub in ast.walk(node):
                    handled.add(id(sub))
                text = "".join(
                    v.value
                    for v in node.values
                    if isinstance(v, ast.Constant) and isinstance(v.value, str)
                )
                if CYR.search(text) and IGNORE not in lines[node.lineno - 1]:
                    hits.append(Hit(rel, node.lineno, ast.unparse(node), "нет tr()"))
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and CYR.search(node.value)
            ):
                if IGNORE in lines[node.lineno - 1]:
                    continue
                # сохраняемый по-русски текст, который `stored` переведёт по словарю или шаблону
                if node.value in messages or any(p.fullmatch(node.value) for p in patterns):
                    continue
                hits.append(Hit(rel, node.lineno, node.value, "нет tr()"))
    return hits


def ui_files() -> list[Path]:
    return sorted(p for p in UI.rglob("*.js") if "i18n" not in p.relative_to(UI).parts)


def server_files() -> list[Path]:
    out: set[Path] = set()
    for pattern in USER_FACING:
        out.update(PKG.glob(pattern))
    return sorted(out)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--list", action="store_true", help="показать каждую строку")
    parser.add_argument("paths", nargs="*", type=Path, help="только эти файлы")
    args = parser.parse_args()
    wanted = {p.resolve() for p in args.paths}
    ui = [p for p in ui_files() if not wanted or p.resolve() in wanted]
    server = [p for p in server_files() if not wanted or p.resolve() in wanted]
    hits = (check_ui(ui, en_ui()) if ui else []) + (check_server(server) if server else [])
    if not wanted:
        hits += part_conflicts()
    by_file: dict[str, int] = {}
    for h in hits:
        by_file[h.file] = by_file.get(h.file, 0) + 1
        if args.list:
            print(f"{h.file}:{h.line}: [{h.why}] {h.text[:140]}")
    if not args.list:
        for f, n in sorted(by_file.items(), key=lambda x: -x[1]):
            print(f"{n:5} {f}")
    print(f"непереведённого: {len(hits)} в {len(by_file)} файлах")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
