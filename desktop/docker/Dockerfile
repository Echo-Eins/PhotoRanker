# Среда сборки окна и установщиков приложения (docs/DESKTOP.md, раздел 1): Tauri на Linux
# требует WebKitGTK 4.1 — здесь он готовым пакетом. Версии инструментов закреплены.
FROM debian:trixie

ARG RUST_VERSION=1.95.0
ARG TAURI_CLI_VERSION=2.12.2
ARG TAURI_DRIVER_VERSION=2.1.0
ARG CARGO_XWIN_VERSION=0.23.1

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/opt/rustup \
    PATH=/opt/cargo/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl wget file git pkg-config libssl-dev \
        libwebkit2gtk-4.1-dev libxdo-dev libayatana-appindicator3-dev librsvg2-dev \
        libsecret-1-dev libdbus-1-dev \
        webkit2gtk-driver xvfb xauth dbus-x11 gnome-keyring libsecret-tools \
        patchelf squashfs-tools desktop-file-utils \
        nsis lld llvm clang \
        python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | CARGO_HOME=/opt/cargo sh -s -- -y --profile minimal --default-toolchain ${RUST_VERSION} \
    && CARGO_HOME=/opt/cargo rustup target add x86_64-pc-windows-msvc \
    && CARGO_HOME=/opt/cargo cargo install --locked tauri-cli --version ${TAURI_CLI_VERSION} \
    && CARGO_HOME=/opt/cargo cargo install --locked tauri-driver --version ${TAURI_DRIVER_VERSION} \
    && CARGO_HOME=/opt/cargo cargo install --locked cargo-xwin --version ${CARGO_XWIN_VERSION} \
    && rm -rf /opt/cargo/registry /opt/cargo/git \
    && chmod -R a+rwX /opt/rustup /opt/cargo

WORKDIR /src
