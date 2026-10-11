"""Проверка окна приложения в контейнере (docs/DESKTOP.md, раздел 13): tauri-driver +
WebKitWebDriver под Xvfb. Запускает tests/test_desktop_gui.py; печатает JSON с итогами.

    gui_check.py <приложение> <https-адрес сервера> <код> <отпечаток без пробелов> <папка-карта>

Сначала — сервер «этот компьютер» (его адрес — PHOTORANKER_DESKTOP_LOCAL_URL), потом
сопряжение с сетевым.

Клиент WebDriver — на стандартной библиотеке: контейнеру ничего не доставлять.
"""

import http.client
import json
import sys
import time
import urllib.error
import urllib.request

DRIVER = "http://127.0.0.1:4444"


def call(method: str, path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        DRIVER + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {path}: {e.code} {e.read()[:500]!r}") from e


class Session:
    def __init__(self, app: str) -> None:
        for _ in range(100):
            try:
                urllib.request.urlopen(DRIVER + "/status", timeout=2)
                break
            except OSError:
                time.sleep(0.2)
        caps = {"capabilities": {"alwaysMatch": {"tauri:options": {"application": app}}}}
        # под нагрузкой (сборка, анализ на сервере) окно поднимается дольше, и драйвер рвёт
        # первое соединение; сеанса ещё нет — повтор ничего не скрывает
        for attempt in range(3):
            try:
                self.id = call("POST", "/session", caps)["value"]["sessionId"]
                break
            except (RuntimeError, OSError, http.client.HTTPException):
                if attempt == 2:
                    raise
                time.sleep(3)

    def find(self, css: str, wait: float = 30) -> str:
        end = time.monotonic() + wait
        while True:
            try:
                v = call(
                    "POST", f"/session/{self.id}/element", {"using": "css selector", "value": css}
                )["value"]
                return next(iter(v.values()))
            except RuntimeError:
                if time.monotonic() > end:
                    raise
                time.sleep(0.2)

    def click(self, css: str) -> None:
        call("POST", f"/session/{self.id}/element/{self.find(css)}/click", {})

    def type(self, css: str, text: str) -> None:
        call("POST", f"/session/{self.id}/element/{self.find(css)}/value", {"text": text})

    def text(self, css: str) -> str:
        return call("GET", f"/session/{self.id}/element/{self.find(css)}/text")["value"]

    def url(self) -> str:
        return call("GET", f"/session/{self.id}/url")["value"]

    def js(self, script: str, *args: object) -> object:
        """Асинхронный скрипт: последний аргумент — done(результат)."""
        return call(
            "POST", f"/session/{self.id}/execute/async", {"script": script, "args": list(args)}
        )["value"]

    def invoke(self, cmd: str, args: dict | None = None) -> dict:
        return self.js(
            "const done = arguments[arguments.length - 1];"
            "window.__TAURI__.core.invoke(arguments[0], arguments[1])"
            ".then((v) => done({ok: v}), (e) => done({err: String(e)}));",
            cmd,
            args or {},
        )

    def close(self) -> None:
        call("DELETE", f"/session/{self.id}")


def main() -> None:
    app, url, code, fingerprint, card = sys.argv[1:6]  # отпечаток — без пробелов
    out: dict = {}
    s = Session(app)
    try:
        s.find("#servers")
        out["start_title"] = s.text("h1")
        # «этот компьютер» (без сопряжения): вход через посредника — cookie со страницы-перехода
        s.find("#servers [data-connect]")
        out["local_meta"] = s.text("#servers li .meta")
        s.click("#servers [data-connect]")
        end = time.monotonic() + 30
        while not s.url().startswith("http://127.0.0.1:") and time.monotonic() < end:
            time.sleep(0.3)
        s.find("header.appbar #view, #view")
        time.sleep(1)
        out["local_body"] = s.js(
            "const done = arguments[arguments.length - 1];"
            "setTimeout(() => done(document.body.innerText.slice(0, 400)), 500);"
        )
        out["local_disconnect"] = s.invoke("disconnect")
        s.find("#servers")
        s.type("#pair-form [name=url]", url)
        s.click("#probe")
        s.find("#fingerprint:not([hidden])")
        out["fingerprint"] = s.text("#fp-text")
        out["fingerprint_matches"] = out["fingerprint"].replace(" ", "") == fingerprint
        s.click("#pair-form [name=fp_ok]")
        s.type("#pair-form [name=code]", code)
        s.type("#pair-form [name=name]", "Окно")
        s.click("#pair-form button[type=submit]")
        end = time.monotonic() + 60
        while not s.url().startswith("http://127.0.0.1:") and time.monotonic() < end:
            time.sleep(0.3)
        out["ui_url"] = s.url()
        s.find("header.appbar #view, #view")
        out["app_info"] = s.invoke("app_info")
        out["denied"] = s.invoke(
            "pair_server", {"url": url, "fingerprint": "0" * 64, "code": "000000", "name": "x"}
        )
        out["server_via_proxy"] = s.js(
            "const done = arguments[arguments.length - 1];"
            "fetch('/api/v1/server').then((r) => r.json())"
            ".then(done, (e) => done({err: String(e)}));"
        )
        origin = "/".join(out["ui_url"].split("/")[:3])
        try:
            urllib.request.urlopen(origin + "/api/v1/server", timeout=5)
            out["proxy_without_cookie"] = 200
        except urllib.error.HTTPError as e:
            out["proxy_without_cookie"] = e.code
        s.js(
            "const done = arguments[arguments.length - 1];"
            "location.hash = '#/import'; setTimeout(done, 500);"
        )
        s.find(".desk-sources")
        out["scan"] = s.invoke("scan_source", {"path": card})
        out["import_start"] = s.invoke(
            "import_start", {"args": {"path": card, "shoot_name": "Из окна"}}
        )
        end = time.monotonic() + 120
        while time.monotonic() < end:
            st = s.invoke("import_state")
            if st.get("ok") is None:
                break
            time.sleep(0.5)
        out["shoots"] = s.js(
            "const done = arguments[arguments.length - 1];"
            "fetch('/api/v1/shoots').then((r) => r.json())"
            ".then((j) => done(j.shoots.map((x) => x.name)), (e) => done(String(e)));"
        )
    except Exception:
        try:
            src = call("GET", f"/session/{s.id}/source")["value"]
            print(f"--- адрес: {s.url()}\n--- страница:\n{src[:4000]}", file=sys.stderr)
        except Exception as e:
            print(f"--- страницу не получить: {e}", file=sys.stderr)
        raise
    finally:
        s.close()
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
