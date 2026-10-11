"""WebKitWebDriver в контейнере (tests/webkit_run.sh): открыть страницу в MiniBrowser (WebKitGTK —
движок окна приложения) и вернуть её состояние JSON. Ошибки страницы Атлас при ?bench=1 кладёт
в итог замера сам — протокола отладки, как у Chrome, здесь нет.

    python3 webkit_probe.py <адрес> [секунд ожидания итога]
"""

import json
import subprocess
import sys
import time
import urllib.request

DRIVER = "http://127.0.0.1:4445"
MINIBROWSER = "/usr/lib/x86_64-linux-gnu/webkit2gtk-4.1/MiniBrowser"
STATE = """return {
  bench: window.__atlasBench || null,
  mode: window.__atlas ? window.__atlas.mode() : null,
  status: (document.querySelector('.atlas-status') || {}).textContent || '',
  webgl2: !!document.createElement('canvas').getContext('webgl2'),
  window: [innerWidth, innerHeight],
  stage: (() => {
    const r = (document.querySelector('.atlas-stage') || document.body).getBoundingClientRect();
    return [r.width, r.height];
  })(),
  ua: navigator.userAgent,
}"""


def call(method: str, path: str, body: object = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        DRIVER + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read() or b"{}")


def script(sid: str, code: str) -> object:
    return call("POST", f"/session/{sid}/execute/sync", {"script": code, "args": []})["value"]


def main() -> None:
    url = sys.argv[1]
    wait = float(sys.argv[2]) if len(sys.argv) > 2 else 25
    driver = subprocess.Popen(
        ["WebKitWebDriver", "--port=4445"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(DRIVER + "/status", timeout=1).close()
                break
            except OSError:
                time.sleep(0.2)
        options = {"binary": MINIBROWSER, "args": ["--automation"]}
        caps = {"browserName": "MiniBrowser", "webkitgtk:browserOptions": options}
        sid = call("POST", "/session", {"capabilities": {"alwaysMatch": caps}})["value"][
            "sessionId"
        ]
        # окно MiniBrowser по умолчанию узкое: размер — как у окна приложения
        call("POST", f"/session/{sid}/window/rect", {"width": 1440, "height": 900})
        call("POST", f"/session/{sid}/url", {"url": url})
        until = time.monotonic() + wait
        while time.monotonic() < until and not script(sid, "return !!window.__atlasBench"):
            time.sleep(1)
        print(json.dumps(script(sid, STATE), ensure_ascii=False))
        call("DELETE", f"/session/{sid}")
    finally:
        driver.terminate()
        driver.wait(timeout=10)


if __name__ == "__main__":
    main()
