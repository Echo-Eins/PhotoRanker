#!/usr/bin/env bash
# Сборка окна приложения и установщиков в контейнере (docs/DESKTOP.md, разделы 1 и 11):
# Tauri на Linux требует WebKitGTK 4.1, а здесь он — готовым пакетом Debian.
#
#   desktop/build.sh image            образ среды сборки (один раз)
#   desktop/build.sh icons            значки из app/icons/source.png
#   desktop/build.sh app              AppImage и deb → target-docker/release/bundle/
#   desktop/build.sh bin              только исполняемый файл окна (для проверок окна)
#   desktop/build.sh gui-check …      проверка окна под Xvfb (tests/test_desktop_gui.py)
#   desktop/build.sh windows          установщик NSIS для Windows (кросс-сборка cargo-xwin)
#   desktop/build.sh webkit АДРЕС [с]  страница в WebKitGTK под Xvfb (замер Атласа: ?bench=1)
#   desktop/build.sh test             cargo test всего workspace (с окном)
#   desktop/build.sh lint             rustfmt и clippy всего workspace
#   desktop/build.sh shell            оболочка в контейнере
#   desktop/build.sh exec КОМАНДА…    команда в контейнере
#
# Подпись обновлений: закрытый ключ — ~/.config/photoranker/desktop-updater.key (не в
# репозитории); нет ключа — сборка без артефактов обновления.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(dirname "$here")"
image=photoranker-desktop-build:1
cache="${XDG_CACHE_HOME:-$HOME/.cache}/photoranker/desktop"
mkdir -p "$cache/cargo" "$cache/xwin" "$here/target-docker"
key="$HOME/.config/photoranker/desktop-updater.key"

run() {
    local env=(-e CARGO_HOME=/cache/cargo -e CARGO_TARGET_DIR=/src/desktop/target-docker -e HOME=/home/builder
               -e XWIN_CACHE_DIR=/cache/xwin -e CARGO_BUILD_JOBS="${JOBS:-4}" -e PATH=/opt/cargo/bin:/usr/local/bin:/usr/bin:/bin
               -e XDG_CACHE_HOME=/cache/xdg)  # инструменты Tauri (NSIS, WebView2) — между сборками
    if [[ -f "$key" ]]; then
        env+=(-e TAURI_SIGNING_PRIVATE_KEY="$(cat "$key")" -e TAURI_SIGNING_PRIVATE_KEY_PASSWORD="")
    fi
    docker run --rm ${TTY:+-it} --user "$(id -u):$(id -g)" "${env[@]}" \
        -v "$repo:/src" -v "$cache:/cache" -w /src/desktop "${EXTRA[@]}" "$image" nice -n 10 "$@"
}
EXTRA=()

case "${1:-}" in
    image) docker build --build-arg UID="$(id -u)" --build-arg GID="$(id -g)" -t "$image" "$here/docker" ;;
    icons) run bash -c 'cd app && cargo tauri icon icons/source.png -o icons' ;;
    app)
        if [[ -f "$key" ]]; then cfg='{}'; else cfg='{"bundle":{"createUpdaterArtifacts":false}}'; fi
        run bash -c "cd app && cargo tauri build --bundles appimage,deb --config '$cfg'"
        ;;
    windows)
        # самостоятельная сборка: среда сервера — tools/windows_bundle.py runtime (раздел 14)
        if [[ ! -f "$here/target-docker/windows-runtime/runtime/manifest.json" ]]; then
            echo "нет среды сервера: .venv/bin/python tools/windows_bundle.py runtime" >&2; exit 2
        fi
        if [[ -f "$key" ]]; then cfg='{}'; else cfg='{"bundle":{"createUpdaterArtifacts":false}}'; fi
        run bash -c "cd app && cargo tauri build --runner cargo-xwin --target x86_64-pc-windows-msvc --bundles nsis --config '$cfg'"
        ;;
    bin) run bash -c "cd app && cargo tauri build --no-bundle --config '{\"bundle\":{\"createUpdaterArtifacts\":false}}'" ;;
    gui-check)
        shift
        data="$1"; shift
        EXTRA=(--network host -v "$data:/data" -e PHOTORANKER_DESKTOP_DATA=/tmp/appdata
               -e PHOTORANKER_DESKTOP_SECRETS=file:/tmp/secrets.json -e NO_AT_BRIDGE=1
               -e PHOTORANKER_DESKTOP_LOCAL_URL="${LOCAL_URL:-}"
               -e LANGUAGE=ru -e LANG=ru_RU.UTF-8)  # проверка ждёт русские подписи
        run bash /src/desktop/tests/gui_run.sh "$@"
        ;;
    webkit)
        shift
        EXTRA=(--network host -e NO_AT_BRIDGE=1)
        if [[ -e /dev/dri ]]; then
            EXTRA+=(--device /dev/dri)
            for g in $(stat -c %g /dev/dri/* | sort -u); do EXTRA+=(--group-add "$g"); done
        fi
        run bash /src/desktop/tests/webkit_run.sh "$@"
        ;;
    test) run cargo test --workspace ;;
    lint) run bash -c 'cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings' ;;
    shell) TTY=1 run bash ;;
    exec) shift; run "$@" ;;
    *) sed -n '2,15p' "$0"; exit 2 ;;
esac
