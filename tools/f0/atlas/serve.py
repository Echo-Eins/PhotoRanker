"""Ф0 (а): раздача страницы Атласа и приём результата замера — замер, не продукт.

Браузеры без протокола отладки (GNOME Web — WebKitGTK, как окно Tauri на Linux) присылают
результат сами: страница с report=1 отправляет POST /result, строка дописывается в
results.jsonl. Только 127.0.0.1.

    python3 tools/f0/atlas/serve.py [--port 8765]
"""

import argparse
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path.home() / ".cache/photoranker/f0/atlas/web"
RESULTS = WEB.parent / "results.jsonl"


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/result":
            self.send_error(404)
            return
        body = self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 1 << 16))
        record = json.loads(body)
        with RESULTS.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.send_response(204)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass  # без шума в терминале


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(WEB)))
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
