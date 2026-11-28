//! Встроенный сервер и компоненты в окне (docs/DESKTOP.md, раздел 14): ядро —
//! `photoranker_desktop::embedded` и `::components`, здесь — их жизнь вместе с приложением.
//!
//! Сервер поднимается при запуске приложения (если в установке есть среда сервера), стартовая
//! страница показывает его состояние и подключается к нему как к «этому компьютеру». Выход
//! из приложения останавливает сервер плавно; закрытие окна, пока идёт анализ, оставляет
//! приложение в значке. Компонент ставится, пока сервер работает; сервер перезапускается
//! после установки, чтобы взять новый Python процесса моделей.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use photoranker_desktop::components::{self as comp, CUDA, Installed, OSEDIFF, Progress};
use photoranker_desktop::embedded::{self, Server, Spec};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};

use crate::lang::{tr, trf};

/// Сколько ждать готовности: первый запуск переносит каталог и греет модули (numba и т. п.).
const READY_TIMEOUT: Duration = Duration::from_secs(240);
/// Совет, когда Python сервера не загрузил DLL.
const NO_VCREDIST: &str = "Нет распространяемого пакета Visual C++ 2015–2022 (x64): переустановите PhotoRanker \
                           (установщик поставит его) или поставьте пакет с сайта Microsoft.";
/// Сколько ждать плавной остановки (сервер дописывает текущий кадр анализа).
pub const STOP_GRACE: Duration = Duration::from_secs(25);

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Phase {
    Starting,
    Running { url: String },
    Failed { detail: String },
    Stopped,
}

pub struct Host {
    pub spec: Spec,
    server: Mutex<Option<Server>>,
    phase: Mutex<Phase>,
    /// Идёт или ждёт анализ (опрос /api/v1/jobs): закрытие окна — в значок.
    pub busy: AtomicBool,
    /// Отмена текущей установки компонента; Some — установка идёт.
    install: Mutex<Option<Arc<AtomicBool>>>,
    /// Запуск и остановка — по одному.
    switching: tokio::sync::Mutex<()>,
    /// Номер запуска: слежение за прежним запуском заканчивается само.
    generation: AtomicU64,
}

/// Каталог данных сервера: `PHOTORANKER_DESKTOP_SERVER_DATA` (проверки), иначе как у сервера —
/// Windows `%LOCALAPPDATA%\PhotoRanker`, иначе `$XDG_DATA_HOME/photoranker`.
fn data_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("PHOTORANKER_DESKTOP_SERVER_DATA").filter(|v| !v.is_empty()) {
        return Some(d.into());
    }
    if cfg!(windows) {
        return std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("PhotoRanker"));
    }
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))?;
    Some(base.join("photoranker"))
}

impl Host {
    /// Среда сервера: `PHOTORANKER_DESKTOP_RUNTIME` (проверки), иначе `runtime` в ресурсах
    /// установки. Нет среды (AppImage, deb) — приложение только клиент.
    pub fn discover(handle: &AppHandle) -> Option<Arc<Host>> {
        let runtime = match std::env::var_os("PHOTORANKER_DESKTOP_RUNTIME").filter(|v| !v.is_empty()) {
            Some(r) => PathBuf::from(r),
            None => handle.path().resource_dir().ok()?.join("runtime"),
        };
        let data = data_dir()?;
        let spec = Spec { runtime, components: data.join("components"), data };
        if !spec.present() {
            return None;
        }
        spec.layout().clean();
        Some(Arc::new(Host {
            spec,
            server: Mutex::new(None),
            phase: Mutex::new(Phase::Stopped),
            busy: AtomicBool::new(false),
            install: Mutex::new(None),
            switching: tokio::sync::Mutex::new(()),
            generation: AtomicU64::new(0),
        }))
    }

    pub fn phase(&self) -> Phase {
        self.phase.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn set_phase(&self, handle: &AppHandle, phase: Phase) {
        *self.phase.lock().unwrap_or_else(|e| e.into_inner()) = phase.clone();
        let _ = handle.emit("embedded", &phase);
    }

    /// Адрес работающего сервера.
    pub fn url(&self) -> Option<String> {
        match self.phase() {
            Phase::Running { url } => Some(url),
            _ => None,
        }
    }

    /// Поднять сервер и дождаться готовности.
    pub async fn start(self: &Arc<Self>, handle: &AppHandle) -> Result<String, String> {
        let _turn = self.switching.lock().await;
        if let Some(url) = self.url() {
            return Ok(url);
        }
        if let Err(detail) = self.spec.verify() {
            self.set_phase(handle, Phase::Failed { detail: detail.clone() });
            return Err(detail);
        }
        self.set_phase(handle, Phase::Starting);
        let spec = self.spec.clone();
        let started = tauri::async_runtime::spawn_blocking(move || {
            let port = embedded::pick_port(embedded::PREFERRED_PORT)?;
            embedded::start(&spec, port)
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r.map_err(|e| e.to_string()));
        let mut server = match started {
            Ok(s) => s,
            Err(e) => {
                self.set_phase(handle, Phase::Failed { detail: e.clone() });
                return Err(e);
            }
        };
        match embedded::wait_ready(&mut server, READY_TIMEOUT).await {
            Ok(()) => {
                let url = server.url();
                *self.server.lock().unwrap_or_else(|e| e.into_inner()) = Some(server);
                self.set_phase(handle, Phase::Running { url: url.clone() });
                let generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
                self.watch(handle.clone(), generation);
                Ok(url)
            }
            Err(e) => {
                let mut detail = trf("{error}\nЖурнал: {path}", &[("error", &e), ("path", &self.spec.log().display())]);
                if detail.contains("DLL load failed") {
                    detail.insert_str(0, &format!("{}\n\n", tr(NO_VCREDIST)));
                }
                let _ = tauri::async_runtime::spawn_blocking(move || server.stop(Duration::from_secs(5))).await;
                self.set_phase(handle, Phase::Failed { detail: detail.clone() });
                Err(detail)
            }
        }
    }

    /// Плавно остановить (блокирует до STOP_GRACE): выход из приложения, смена компонентов.
    pub fn stop_blocking(&self) {
        let server = self.server.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(s) = server {
            s.stop(STOP_GRACE);
        }
        *self.phase.lock().unwrap_or_else(|e| e.into_inner()) = Phase::Stopped;
        self.busy.store(false, Ordering::Relaxed);
    }

    pub async fn stop(self: &Arc<Self>, handle: &AppHandle) {
        let _turn = self.switching.lock().await;
        let me = self.clone();
        let _ = tauri::async_runtime::spawn_blocking(move || me.stop_blocking()).await;
        self.set_phase(handle, Phase::Stopped);
    }

    pub async fn restart(self: &Arc<Self>, handle: &AppHandle) -> Result<String, String> {
        self.stop(handle).await;
        self.start(handle).await
    }

    /// Пока сервер жив: занят ли он анализом (для закрытия окна) и не упал ли сам.
    fn watch(self: &Arc<Self>, handle: AppHandle, generation: u64) {
        let me = self.clone();
        tauri::async_runtime::spawn(async move {
            photoranker_desktop::client::install_crypto();
            let Ok(http) = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(5)).build() else {
                return;
            };
            loop {
                tokio::time::sleep(Duration::from_secs(3)).await;
                if me.generation.load(Ordering::SeqCst) != generation {
                    return; // сервер перезапущен — за ним следит новый цикл
                }
                let Some(url) = me.url() else { return };
                let died = me.server.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|s| s.exited());
                if let Some(code) = died {
                    let tail = me.server.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|s| s.log_tail(15));
                    me.server.lock().unwrap_or_else(|e| e.into_inner()).take();
                    me.busy.store(false, Ordering::Relaxed);
                    let tail = tail.unwrap_or_default();
                    let detail = trf("сервер завершился ({code})\n{tail}", &[("code", &code), ("tail", &tail)]);
                    me.set_phase(&handle, Phase::Failed { detail });
                    crate::notify(
                        &handle,
                        tr("Сервер остановился"),
                        tr("Откройте PhotoRanker — там причина и «Перезапустить»"),
                    );
                    return;
                }
                if let Ok(r) = http.get(format!("{url}/api/v1/jobs")).send().await
                    && let Ok(v) = r.json::<serde_json::Value>().await
                {
                    let jobs = v["jobs"].as_array().cloned().unwrap_or_default();
                    let busy = jobs.iter().any(|j| matches!(j["state"].as_str(), Some("running" | "queued")));
                    me.busy.store(busy, Ordering::Relaxed);
                }
            }
        });
    }
}

// ---- компоненты ----

#[derive(Serialize)]
pub struct ComponentView {
    id: &'static str,
    title: &'static str,
    description: &'static str,
    /// Откуда ставится: download — из интернета (PyPI), file — пакетом-файлом.
    source: &'static str,
    /// Сколько скачать или занять, байт (0 — неизвестно до выбора пакета).
    size: u64,
    /// Предлагать ли (CUDA — только с видеокартой NVIDIA).
    recommended: bool,
    installed: Option<Installed>,
}

#[derive(Serialize)]
pub struct Status {
    phase: Phase,
    log: String,
    data: String,
    installing: bool,
    components: Vec<ComponentView>,
}

pub fn status(host: &Host) -> Status {
    let layout = host.spec.layout();
    let cuda_size = layout.catalog().map(|c| c.cuda.wheels.iter().map(|w| w.size).sum()).unwrap_or(0);
    Status {
        phase: host.phase(),
        log: host.spec.log().display().to_string(),
        data: host.spec.data.display().to_string(),
        installing: host.install.lock().unwrap_or_else(|e| e.into_inner()).is_some(),
        components: vec![
            ComponentView {
                id: CUDA,
                title: tr("Ускорение NVIDIA (CUDA)"),
                description: tr("Анализ и исправление резкости на CUDA вместо DirectML — на видеокартах NVIDIA \
                                 заметно быстрее. Нужен драйвер NVIDIA 580 или новее. Скачивается с PyPI."),
                source: "download",
                size: cuda_size,
                recommended: comp::nvidia_present(),
                installed: layout.installed(CUDA),
            },
            ComponentView {
                id: OSEDIFF,
                title: tr("Улучшить детали (ИИ)"),
                description: tr("OSEDiff: резкость мягким областям и увеличение до ×4 (детали дорисовывает \
                                 нейросеть). Ставится из файла пакета PhotoRanker-osediff-*.zip, около 7 ГБ; \
                                 нужна видеокарта NVIDIA."),
                source: "file",
                size: 0,
                recommended: comp::nvidia_present(),
                installed: layout.installed(OSEDIFF),
            },
        ],
    }
}

/// Поставить компонент (в фоне): ход — событием `component-progress`, итог — `component-done`.
pub fn install(host: Arc<Host>, handle: AppHandle, id: String, pack: Option<PathBuf>) -> Result<(), String> {
    let cancel = {
        let mut slot = host.install.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            return Err(tr("уже ставится другой компонент").into());
        }
        let c = Arc::new(AtomicBool::new(false));
        *slot = Some(c.clone());
        c
    };
    tauri::async_runtime::spawn(async move {
        let outcome = run_install(&host, &handle, &id, pack, cancel).await;
        host.install.lock().unwrap_or_else(|e| e.into_inner()).take();
        let payload = match outcome {
            Ok(c) => serde_json::json!({ "id": id, "ok": c.verified != Some(false), "detail": c.detail }),
            Err(e) => serde_json::json!({ "id": id, "ok": false, "detail": e }),
        };
        let _ = handle.emit("component-done", payload);
    });
    Ok(())
}

async fn run_install(
    host: &Arc<Host>,
    handle: &AppHandle,
    id: &str,
    pack: Option<PathBuf>,
    cancel: Arc<AtomicBool>,
) -> Result<Installed, String> {
    let layout = host.spec.layout();
    // переустановка: старый компонент держит сервер (его Python — процесс моделей)
    let reinstall = layout.installed(id).is_some();
    if reinstall {
        host.stop(handle).await;
    }
    let h = handle.clone();
    let report = move |p: Progress| {
        let _ = h.emit("component-progress", &p);
    };
    let installed = match id {
        CUDA => comp::install_cuda(&layout, cancel, report).await.map_err(|e| e.to_string()),
        OSEDIFF => {
            let pack = pack.ok_or(tr("не выбран файл пакета"))?;
            let l = layout.clone();
            tauri::async_runtime::spawn_blocking(move || comp::install_osediff(&l, &pack, &cancel, report))
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())
        }
        other => Err(trf("нет компонента {id}", &[("id", &other)])),
    };
    let checked = match installed {
        Ok(_) => {
            let _ = handle.emit(
                "component-progress",
                Progress { id: id.into(), stage: tr("проверка").into(), done: 0, total: 0 },
            );
            let l = layout.clone();
            let which = id.to_string();
            tauri::async_runtime::spawn_blocking(move || match which.as_str() {
                CUDA => comp::check_cuda(&l),
                _ => comp::check_osediff(&l),
            })
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())
        }
        Err(e) => Err(e),
    };
    // сервер берёт Python компонента при запуске — перезапустить (или поднять снова)
    let _ = host.restart(handle).await;
    checked
}

pub fn cancel(host: &Host) {
    if let Some(c) = host.install.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        c.store(true, Ordering::Relaxed);
    }
}

pub async fn remove(host: &Arc<Host>, handle: &AppHandle, id: &str) -> Result<(), String> {
    if host.install.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        return Err(tr("идёт установка компонента").into());
    }
    host.stop(handle).await;
    let removed = host.spec.layout().remove(id).map_err(|e| e.to_string());
    let _ = host.start(handle).await;
    removed
}
