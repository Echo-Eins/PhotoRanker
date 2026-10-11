#!/usr/bin/env bash
# Внутри контейнера: свой Xvfb (xvfb-run без root в контейнере виснет, ожидая сигнала от
# сервера), сеанс D-Bus (один экземпляр, значок), tauri-driver и проверка окна.
set -u
mkdir -p /tmp/.X11-unix
Xvfb :99 -screen 0 1600x1000x24 -nolisten tcp >/tmp/xvfb.log 2>&1 &
xvfb=$!
for _ in $(seq 50); do [ -e /tmp/.X11-unix/X99 ] && break; sleep 0.1; done
export DISPLAY=:99
dbus-run-session -- bash -c '
  tauri-driver --native-driver /usr/bin/WebKitWebDriver >/tmp/driver.log 2>&1 &
  python3 /src/desktop/tests/gui_check.py "$@"
' gui "$@"
rc=$?
[ "$rc" = 0 ] || { echo "--- driver.log"; tail -50 /tmp/driver.log; echo "--- xvfb.log"; tail -20 /tmp/xvfb.log; } >&2
kill "$xvfb" 2>/dev/null
exit "$rc"
