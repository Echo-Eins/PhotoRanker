#!/usr/bin/env bash
# Внутри контейнера: страница в WebKitGTK (движок окна приложения) под своим Xvfb —
#   build.sh webkit <адрес> [секунд]
# Печатает JSON: ошибки страницы, режим Атласа, итог замера (?bench=1). С /dev/dri в
# контейнере WebKit рисует видеокартой (Mesa), без него — программно (llvmpipe).
set -u
mkdir -p /tmp/.X11-unix
Xvfb :98 -screen 0 1600x1000x24 -nolisten tcp >/tmp/xvfb.log 2>&1 &
xvfb=$!
for _ in $(seq 50); do [ -e /tmp/.X11-unix/X98 ] && break; sleep 0.1; done
export DISPLAY=:98
dbus-run-session -- python3 /src/desktop/tests/webkit_probe.py "$@"
rc=$?
kill "$xvfb" 2>/dev/null
exit "$rc"
