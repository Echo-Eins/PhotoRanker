//! PhotoRanker на ПК — окно Tauri над ядром `photoranker-desktop` (docs/DESKTOP.md).
//!
//! Окно: стартовая страница приложения (серверы, сопряжение) → интерфейс сервера через
//! местного посредника (`proxy.rs`) с командами моста к диску: импорт карты и папки,
//! раскладка, отмена. Значок в области уведомлений, уведомления ОС, один экземпляр,
//! ссылки `photoranker://pair`, обновление через свой сервер.

mod embedded_host;
mod lang;
mod proxy;

use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use lang::{Lang, tr, trf};
use photoranker_desktop::client::{self, Client};
use photoranker_desktop::layout::{self, LabelSet, Mode, Options, Plan, View};
use photoranker_desktop::pair::{self, PairLink};
use photoranker_desktop::secrets::{SecretError, Secrets};
use photoranker_desktop::state::{self, Server, State};
use photoranker_desktop::upload::{self, Control, ImportSpec, Progress};
use photoranker_desktop::{cards, discovery, manifest, scan};
use serde::{Deserialize, Serialize};
use tauri::menu::{IsMenuItem, Menu, MenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{AppHandle, Emitter, Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_deep_link::DeepLinkExt;
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_notification::NotificationExt;
use tauri_plugin_updater::UpdaterExt;

const LOCAL_URL: &str = "http://127.0.0.1:8766";

/// Сервер этого компьютера: `PHOTORANKER_DESKTOP_LOCAL_URL` — подмена (сервер на другом порту,
/// проверки); только адрес петли — это проверяет `pair::connect_local`.
fn local_url() -> String {
    std::env::var("PHOTORANKER_DESKTOP_LOCAL_URL").ok().filter(|u| !u.is_empty()).unwrap_or_else(|| LOCAL_URL.into())
}
const TRAY_ID: &str = "main";
/// Пункты меню значка: id и текст (по-русски — ключ перевода).
const TRAY_ITEMS: [(&str, &str); 4] =
    [("open", "Открыть"), ("pause", "Пауза / продолжить загрузку"), ("components", "Компоненты…"), ("quit", "Выход")];

/// Адрес стартовой страницы приложения (свой origin Tauri).
fn start_url() -> String {
    if cfg!(windows) { "http://tauri.localhost/index.html".into() } else { "tauri://localhost/index.html".into() }
}

struct Import {
    control: Control,
    progress: Option<Progress>,
    source: PathBuf,
    shoot_name: String,
}

pub struct App {
    state: Arc<State>,
    secrets: Arc<Secrets>,
    /// Хранилища секретов нет: показывается на языке, какой будет у окна.
    secrets_warning: Option<SecretError>,
    proxy: Mutex<Option<Arc<proxy::Proxy>>>,
    server: Mutex<Option<Server>>,
    import: Mutex<Option<Import>>,
    plans: Mutex<HashMap<String, Plan>>,
    /// Встроенный сервер самостоятельной сборки (Windows); нет среды сервера — не задан.
    embedded: OnceLock<Arc<embedded_host::Host>>,
    /// Пункты меню значка (в порядке TRAY_ITEMS): смена языка меняет их текст.
    tray: OnceLock<Vec<MenuItem<tauri::Wry>>>,
}

type Res<T> = Result<T, String>;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl App {
    fn connected(&self) -> Res<(Server, Client)> {
        let server =
            self.server.lock().unwrap_or_else(|e| e.into_inner()).clone().ok_or(tr("нет подключения к серверу"))?;
        let client = pair::client_for(&server, &self.secrets).map_err(err)?;
        Ok((server, client))
    }
}

// --- стартовая страница -------------------------------------------------------------------

#[derive(Serialize)]
struct AppInfo {
    version: String,
    server: Option<Server>,
    secrets_persistent: bool,
    secrets_warning: Option<String>,
    importing: bool,
    os: String,
    /// Язык окна: стартовой странице (команда `settings` ей не разрешена).
    lang: &'static str,
}

#[tauri::command]
fn app_info(app: tauri::State<'_, App>) -> AppInfo {
    AppInfo {
        version: env!("CARGO_PKG_VERSION").into(),
        server: app.server.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        secrets_persistent: app.secrets.persistent(),
        secrets_warning: app.secrets_warning.as_ref().map(ToString::to_string),
        importing: app.import.lock().unwrap_or_else(|e| e.into_inner()).is_some(),
        os: std::env::consts::OS.into(),
        lang: lang::current().code(),
    }
}

#[tauri::command]
fn servers(app: tauri::State<'_, App>) -> Res<Vec<Server>> {
    app.state.servers().map_err(err)
}

#[tauri::command]
async fn discover() -> Res<Vec<discovery::Found>> {
    tauri::async_runtime::spawn_blocking(|| discovery::discover(Duration::from_secs(2))).await.map_err(err)?
}

#[derive(Serialize)]
struct Probe {
    name: String,
    version: String,
    fingerprint: String,
    fingerprint_text: String,
}

#[tauri::command]
async fn probe(url: String) -> Res<Probe> {
    let url = normalize_url(&url)?;
    let (fp, health) = client::probe(&url).await.map_err(err)?;
    Ok(Probe {
        name: health.name,
        version: health.version,
        fingerprint_text: client::fingerprint_text(&fp),
        fingerprint: fp,
    })
}

/// `192.168.1.20` → `https://192.168.1.20:8767`; без порта — порт сервера по умолчанию.
fn normalize_url(input: &str) -> Res<String> {
    let s = input.trim().trim_end_matches('/');
    if s.is_empty() {
        return Err(tr("нужен адрес сервера").into());
    }
    let with_scheme = if s.contains("://") { s.to_string() } else { format!("https://{s}") };
    let url = tauri::Url::parse(&with_scheme).map_err(|_| tr("адрес не разобрать").to_string())?;
    let host = url.host_str().ok_or(tr("в адресе нет имени сервера"))?;
    let port = url.port().unwrap_or(if url.scheme() == "https" { 8767 } else { 8766 });
    match url.scheme() {
        "https" | "http" => Ok(format!("{}://{host}:{port}", url.scheme())),
        _ => Err(tr("адрес — https://… (или http://127.0.0.1 для этого компьютера)").into()),
    }
}

#[tauri::command]
async fn pair_server(
    app: tauri::State<'_, App>,
    url: String,
    fingerprint: String,
    code: String,
    name: String,
) -> Res<Server> {
    let url = normalize_url(&url)?;
    let name = if name.trim().is_empty() { device_name() } else { name };
    pair::pair(&app.state, &app.secrets, &url, &fingerprint, code.trim(), &name).await.map_err(err)
}

#[tauri::command]
fn parse_pair_link(link: String) -> Res<PairLink> {
    PairLink::parse(&link).map_err(err)
}

/// Сервер этого компьютера — если запущен: встроенный (самостоятельная сборка) или свой.
#[tauri::command]
async fn local_server(app: tauri::State<'_, App>) -> Res<Option<Server>> {
    let url = app.embedded.get().and_then(|h| h.url()).unwrap_or_else(local_url);
    match pair::connect_local(&app.state, &url).await {
        Ok(s) => Ok(Some(s)),
        Err(_) => Ok(None),
    }
}

// --- встроенный сервер и компоненты (docs/DESKTOP.md, раздел 14) ----------------------------

/// Состояние встроенного сервера и компонентов; None — сборка без сервера (только клиент).
#[tauri::command]
fn embedded_status(app: tauri::State<'_, App>) -> Option<embedded_host::Status> {
    app.embedded.get().map(|h| embedded_host::status(h))
}

#[tauri::command]
async fn embedded_restart(handle: AppHandle, app: tauri::State<'_, App>) -> Res<String> {
    let host = app.embedded.get().cloned().ok_or(tr("в этой сборке нет своего сервера"))?;
    host.restart(&handle).await
}

#[tauri::command]
fn component_install(handle: AppHandle, app: tauri::State<'_, App>, id: String, pack: Option<PathBuf>) -> Res<()> {
    let host = app.embedded.get().cloned().ok_or(tr("в этой сборке нет своего сервера"))?;
    embedded_host::install(host, handle, id, pack)
}

#[tauri::command]
fn component_cancel(app: tauri::State<'_, App>) {
    if let Some(h) = app.embedded.get() {
        embedded_host::cancel(h);
    }
}

#[tauri::command]
async fn component_remove(handle: AppHandle, app: tauri::State<'_, App>, id: String) -> Res<()> {
    let host = app.embedded.get().cloned().ok_or(tr("в этой сборке нет своего сервера"))?;
    embedded_host::remove(&host, &handle, &id).await
}

#[tauri::command]
async fn pick_component_pack(handle: AppHandle) -> Option<PathBuf> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    handle
        .dialog()
        .file()
        .set_title(tr("Пакет компонента PhotoRanker"))
        .add_filter(tr("Пакет компонента"), &["zip"])
        .pick_file(move |f| {
            let _ = tx.send(f.and_then(|p| p.into_path().ok()));
        });
    rx.await.ok().flatten()
}

/// Подключиться: посредник начинает пересылать этому серверу, окно открывает интерфейс.
#[tauri::command]
async fn connect(handle: AppHandle, app: tauri::State<'_, App>, server_id: String) -> Res<String> {
    let server = app.state.server(&server_id).map_err(err)?.ok_or(tr("нет такого сервера"))?;
    let client = pair::client_for(&server, &app.secrets).map_err(err)?;
    // жив ли он по сохранённому адресу; нет — поискать в сети по id и отпечатку
    let server = match client.get::<serde_json::Value>("/api/v1/server").await {
        Ok(_) => server,
        Err(client::ApiError::Unauthorized) => return Err(unauthorized(&app, &server)),
        Err(client::ApiError::Network(e)) => relocate(&app, &server)
            .await
            .ok_or_else(|| trf("сервер «{name}» не отвечает: {error}", &[("name", &server.name), ("error", &e)]))?,
        Err(e) => return Err(err(e)),
    };
    let client = pair::client_for(&server, &app.secrets).map_err(err)?;
    let mut s = server.clone();
    s.last_used_at = Some(state::now());
    app.state.put_server(&s).map_err(err)?;
    let proxy = ensure_proxy(&handle, &app).await?;
    *proxy.target.write().unwrap_or_else(|e| e.into_inner()) = Some(proxy::Target { client, server_id: s.id.clone() });
    *app.server.lock().unwrap_or_else(|e| e.into_inner()) = Some(s.clone());
    watch_events(handle.clone(), s.clone());
    Ok(proxy.enter_url())
}

fn unauthorized(app: &App, server: &Server) -> String {
    let _ = app.secrets.delete(&server.id);
    trf("сервер «{name}» отозвал это устройство — нужно сопряжение заново", &[("name", &server.name)])
}

async fn relocate(app: &App, server: &Server) -> Option<Server> {
    let fp = server.fingerprint.clone()?;
    let found =
        tauri::async_runtime::spawn_blocking(|| discovery::discover(Duration::from_secs(3))).await.ok()?.ok()?;
    let f = found.into_iter().find(|f| f.id == server.id && f.matches(&fp))?;
    for url in f.urls() {
        let moved = pair::moved(&app.state, server, &url).ok()?;
        if let Ok(c) = pair::client_for(&moved, &app.secrets)
            && c.get::<serde_json::Value>("/api/v1/server").await.is_ok()
        {
            return Some(moved);
        }
    }
    None
}

async fn ensure_proxy(handle: &AppHandle, app: &App) -> Res<Arc<proxy::Proxy>> {
    if let Some(p) = app.proxy.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return Ok(p);
    }
    let preferred: u16 = app.state.setting("proxy_port").ok().flatten().and_then(|p| p.parse().ok()).unwrap_or(0);
    let h = handle.clone();
    let on_unauth = Box::new(move |server_id: &str| {
        let _ = h.emit("unauthorized", server_id.to_string());
        if let Some(app) = h.try_state::<App>()
            && let Ok(Some(s)) = app.state.server(server_id)
        {
            unauthorized(&app, &s);
        }
        if let Some(w) = h.get_webview_window("main")
            && let Ok(url) = format!("{}?reason=unauthorized", start_url()).parse()
        {
            let _ = w.navigate(url);
        }
    });
    let p = proxy::start(preferred, start_url(), on_unauth).await.map_err(err)?;
    let _ = app.state.set_setting("proxy_port", &p.port.to_string());
    *app.proxy.lock().unwrap_or_else(|e| e.into_inner()) = Some(p.clone());
    Ok(p)
}

#[tauri::command]
async fn forget_server(app: tauri::State<'_, App>, server_id: String) -> Res<()> {
    let server = app.state.server(&server_id).map_err(err)?.ok_or(tr("нет такого сервера"))?;
    pair::forget(&app.state, &app.secrets, &server).await.map_err(err)
}

#[tauri::command]
fn disconnect(handle: AppHandle, app: tauri::State<'_, App>) -> Res<()> {
    *app.server.lock().unwrap_or_else(|e| e.into_inner()) = None;
    if let Some(p) = app.proxy.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        *p.target.write().unwrap_or_else(|e| e.into_inner()) = None;
    }
    if let Some(w) = handle.get_webview_window("main") {
        let _ = w.navigate(start_url().parse().map_err(err)?);
    }
    Ok(())
}

fn device_name() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok().map(|s| s.trim().to_string()))
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| tr("Приложение PhotoRanker").into())
}

// --- мост к диску (страница сервера через посредника) -------------------------------------

#[derive(Serialize)]
struct Source {
    kind: String,
    path: PathBuf,
    label: String,
    volume: String,
    files: usize,
    new: usize,
    imported: usize,
}

fn describe_source(app: &App, path: PathBuf, kind: &str) -> Res<Source> {
    let files = scan::scan(&path).map_err(err)?;
    let (volume, label) = cards::source_identity(&path);
    let server_id =
        app.server.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|s| s.id.clone()).unwrap_or_default();
    let key_volume = volume.clone();
    let (new, imported) = if key_volume.is_empty() {
        // папка: импортированное помнится по абсолютным путям
        let abs: Vec<scan::SourceFile> = files
            .iter()
            .map(|f| scan::SourceFile {
                rel: scan::absolute(&path, &f.rel).to_string_lossy().into_owned(),
                ..f.clone()
            })
            .collect();
        upload::count_new(&app.state, &server_id, "", &abs).map_err(err)?
    } else {
        upload::count_new(&app.state, &server_id, &key_volume, &files).map_err(err)?
    };
    Ok(Source { kind: kind.into(), path, label, volume, files: files.len(), new, imported })
}

/// Вставленные карты и недавние папки.
#[tauri::command]
async fn sources(handle: AppHandle) -> Res<Vec<Source>> {
    tauri::async_runtime::spawn_blocking(move || {
        let app = handle.state::<App>();
        let mut out = vec![];
        for c in cards::cards() {
            out.push(describe_source(&app, c.path, "card")?);
        }
        let recent: Vec<String> = app
            .state
            .setting("recent_folders")
            .map_err(err)?
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        for f in recent {
            let p = PathBuf::from(f);
            if p.is_dir() {
                out.push(describe_source(&app, p, "folder")?);
            }
        }
        Ok(out)
    })
    .await
    .map_err(err)?
}

#[tauri::command]
async fn scan_source(handle: AppHandle, path: PathBuf) -> Res<serde_json::Value> {
    tauri::async_runtime::spawn_blocking(move || {
        let app = handle.state::<App>();
        let files = scan::scan(&path).map_err(err)?;
        let companions = scan::raw_companions(&files);
        let raws = files.iter().filter(|f| scan::is_raw(&f.rel)).count();
        let s = describe_source(&app, path.clone(), "folder")?;
        Ok(serde_json::json!({
            "path": path, "label": s.label, "files": files.len(), "frames": files.len() - companions.len(),
            "raw_pairs": companions.len(), "raw_alone": raws - companions.len(),
            "bytes": files.iter().map(|f| f.size).sum::<u64>(), "new": s.new, "imported": s.imported,
        }))
    })
    .await
    .map_err(err)?
}

#[derive(Deserialize)]
struct ImportArgs {
    path: PathBuf,
    shoot_name: Option<String>,
    shoot_id: Option<String>,
    everything: Option<bool>,
}

#[tauri::command]
async fn import_start(handle: AppHandle, app: tauri::State<'_, App>, args: ImportArgs) -> Res<()> {
    let (server, client) = app.connected()?;
    if app.import.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        return Err(tr("импорт уже идёт").into());
    }
    let source = scan::canonical(&args.path).map_err(|e| format!("{}: {e}", args.path.display()))?;
    let (volume, root_name) = cards::source_identity(&source);
    if volume.is_empty() {
        remember_folder(&app, &source);
    }
    let spec = ImportSpec {
        shoot_name: args.shoot_name.filter(|s| !s.trim().is_empty()).unwrap_or_else(|| root_name.clone()),
        source: source.clone(),
        volume,
        client_root: root_name,
        shoot_id: args.shoot_id,
        everything: args.everything.unwrap_or(false),
    };
    let control = Control::default();
    *app.import.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(Import { control: control.clone(), progress: None, source, shoot_name: spec.shoot_name.clone() });
    let state = app.state.clone();
    let h = handle.clone();
    tauri::async_runtime::spawn(async move {
        let h2 = h.clone();
        let result = upload::run(client, state, &server.id, spec, control, move |p| {
            let _ = h2.emit("import", p);
            if let Some(app) = h2.try_state::<App>()
                && let Some(i) = app.import.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
            {
                i.progress = Some(p.clone());
            }
            tray_status(&h2, Some(p));
        })
        .await;
        let app = h.state::<App>();
        let name =
            app.import.lock().unwrap_or_else(|e| e.into_inner()).take().map(|i| i.shoot_name).unwrap_or_default();
        tray_status(&h, None);
        match result {
            Ok(r) => {
                let body = trf("«{name}»: {n} кадров на сервере — анализ идёт", &[("name", &name), ("n", &r.frames)]);
                notify(&h, tr("Загрузка закончена"), &body);
                let _ = h.emit("import-done", serde_json::json!({"report": r}));
            }
            Err(upload::ImportError::Cancelled) => {
                let _ = h.emit("import-done", serde_json::json!({"cancelled": true}));
            }
            Err(e) => {
                notify(&h, tr("Загрузка остановилась"), &e.to_string());
                let _ = h.emit("import-done", serde_json::json!({"error": e.to_string()}));
            }
        }
    });
    Ok(())
}

fn remember_folder(app: &App, folder: &std::path::Path) {
    let mut recent: Vec<String> = app
        .state
        .setting("recent_folders")
        .ok()
        .flatten()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let p = folder.to_string_lossy().into_owned();
    recent.retain(|x| *x != p);
    recent.insert(0, p);
    recent.truncate(8);
    let _ = app.state.set_setting("recent_folders", &serde_json::to_string(&recent).unwrap_or_default());
}

#[tauri::command]
fn import_control(app: tauri::State<'_, App>, action: String) -> Res<()> {
    let guard = app.import.lock().unwrap_or_else(|e| e.into_inner());
    let i = guard.as_ref().ok_or(tr("импорт не идёт"))?;
    match action.as_str() {
        "pause" => i.control.pause(),
        "resume" => i.control.resume(),
        "cancel" => i.control.cancel(),
        _ => return Err(tr("pause, resume или cancel").into()),
    }
    Ok(())
}

#[tauri::command]
fn import_state(app: tauri::State<'_, App>) -> Option<serde_json::Value> {
    let guard = app.import.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().map(|i| serde_json::json!({"source": i.source, "shoot_name": i.shoot_name, "paused": i.control.is_paused(), "progress": i.progress}))
}

#[derive(Deserialize)]
struct PlanArgs {
    shoot: String,
    target: PathBuf,
    source: PathBuf,
    mode: Mode,
    labels: String,
    embed_xmp: Option<bool>,
    views: Option<BTreeSet<View>>,
    file_template: Option<String>,
}

#[tauri::command]
async fn layout_plan(app: tauri::State<'_, App>, args: PlanArgs) -> Res<serde_json::Value> {
    let (_, client) = app.connected()?;
    let csv_path = format!("/api/v1/shoots/{}/manifest?format=csv", args.shoot);
    let mut m = manifest::fetch(&client, &args.shoot, None).await.map_err(err)?;
    let mut csv = client.get_bytes_retrying(&csv_path).await.map_err(err)?;
    let source = scan::canonical(&args.source).map_err(|e| format!("{}: {e}", args.source.display()))?;
    let (_, root_name) = cards::source_identity(&source);
    let mut options = Options {
        mode: args.mode,
        labels: LabelSet::parse(&args.labels).ok_or(tr("набор меток — en или ru"))?,
        embed_xmp: args.embed_xmp.unwrap_or(false),
        lang: lang::current(),
        client_root: root_name,
        ..Options::default()
    };
    // прежняя раскладка этой съёмки там на другом языке — её имена, группы и отчёт остаются
    // на нём: манифест — на её языке
    if let Some(was) = layout::existing_lang(&m, &args.target, &options)
        && was != options.lang
    {
        let client = client.with_lang(was);
        m = manifest::fetch(&client, &args.shoot, None).await.map_err(err)?;
        csv = client.get_bytes_retrying(&csv_path).await.map_err(err)?;
        options.lang = was;
    }
    if let Some(v) = args.views {
        options.views = v;
    }
    if let Some(t) = args.file_template {
        options.file_template = t;
    }
    let _ = app.state.set_setting("labels", &args.labels);
    let target = args.target.clone();
    let plan = tauri::async_runtime::spawn_blocking(move || layout::plan(&m, &source, &target, &options, Some(csv)))
        .await
        .map_err(err)?
        .map_err(err)?;
    let id: String = (0..8).map(|_| format!("{:02x}", rand::random::<u8>())).collect();
    let out = serde_json::json!({"id": id, "summary": plan.summary(), "tree": plan.tree()});
    app.plans.lock().unwrap_or_else(|e| e.into_inner()).insert(id, plan);
    Ok(out)
}

#[tauri::command]
async fn layout_apply(handle: AppHandle, app: tauri::State<'_, App>, plan_id: String) -> Res<layout::ApplyReport> {
    let plan = app
        .plans
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&plan_id)
        .ok_or(tr("план устарел — постройте заново"))?;
    let state = app.state.clone();
    let h = handle.clone();
    let report = tauri::async_runtime::spawn_blocking(move || {
        layout::apply(&plan, Some(&state), &|done, total| {
            let _ = h.emit("layout", serde_json::json!({"done": done, "total": total}));
        })
    })
    .await
    .map_err(err)?
    .map_err(err)?;
    notify(&handle, tr("Раскладка готова"), &report.root.to_string_lossy());
    Ok(report)
}

#[tauri::command]
async fn layout_list(target: PathBuf) -> Res<Vec<layout::LayoutEntry>> {
    tauri::async_runtime::spawn_blocking(move || layout::list(&target)).await.map_err(err)?.map_err(err)
}

#[tauri::command]
async fn layout_undo(app: tauri::State<'_, App>, path: PathBuf) -> Res<layout::UndoReport> {
    let state = app.state.clone();
    tauri::async_runtime::spawn_blocking(move || layout::undo(&path, Some(&state))).await.map_err(err)?.map_err(err)
}

#[tauri::command]
async fn pick_folder(handle: AppHandle) -> Option<PathBuf> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    handle.dialog().file().pick_folder(move |p| {
        let _ = tx.send(p.and_then(|p| p.into_path().ok()));
    });
    rx.await.ok().flatten()
}

#[tauri::command]
fn reveal(path: PathBuf) -> Res<()> {
    let dir = if path.is_dir() { path } else { path.parent().map(PathBuf::from).ok_or(tr("нет папки"))? };
    #[cfg(windows)]
    let program = "explorer";
    #[cfg(not(windows))]
    let program = "xdg-open";
    std::process::Command::new(program).arg(dir).spawn().map_err(err)?;
    Ok(())
}

/// Откуда съёмка импортировалась на этом компьютере (последний импорт).
#[tauri::command]
fn shoot_source(app: tauri::State<'_, App>, shoot_id: String) -> Option<PathBuf> {
    app.state
        .conn()
        .query_row(
            "SELECT source FROM uploads WHERE shoot_id = ?1 ORDER BY updated_at DESC LIMIT 1",
            [&shoot_id],
            |r| r.get::<_, String>(0),
        )
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

#[tauri::command]
fn settings(app: tauri::State<'_, App>) -> serde_json::Value {
    let get = |k: &str| app.state.setting(k).ok().flatten();
    serde_json::json!({
        "labels": get("labels").unwrap_or_else(|| "en".into()),
        "layout_target": get("layout_target"),
        "layout_mode": get("layout_mode").unwrap_or_else(|| "library".into()),
        "lang": lang::current().code(),
    })
}

/// `lang` сообщает страница сервера при каждом запуске (язык выбирают на ней): значок,
/// уведомления, ошибки и стартовая страница переходят на него сразу.
#[tauri::command]
fn set_setting(handle: AppHandle, app: tauri::State<'_, App>, key: String, value: String) -> Res<()> {
    if !["labels", "layout_target", "layout_mode", "lang"].contains(&key.as_str()) {
        return Err(tr("нет такой настройки").into());
    }
    let new_lang = if key == "lang" { Some(Lang::parse(&value).ok_or(tr("язык — ru или en"))?) } else { None };
    app.state.set_setting(&key, &value).map_err(err)?;
    if let Some(l) = new_lang
        && l != lang::current()
    {
        lang::set(l);
        retranslate(&handle);
    }
    Ok(())
}

/// Язык при запуске: что сообщила страница, а до неё — язык ОС.
fn start_lang(state: &State) -> Lang {
    state.setting("lang").ok().flatten().and_then(|c| Lang::parse(&c)).unwrap_or_else(lang::system)
}

/// Значок на текущем языке: пункты меню и подсказка.
fn retranslate(handle: &AppHandle) {
    let app = handle.state::<App>();
    for (item, (_, text)) in app.tray.get().into_iter().flatten().zip(TRAY_ITEMS) {
        let _ = item.set_text(tr(text));
    }
    let progress = app.import.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|i| i.progress.clone());
    tray_status(handle, progress.as_ref());
}

// --- обновление через свой сервер ---------------------------------------------------------

#[tauri::command]
async fn check_update(handle: AppHandle, app: tauri::State<'_, App>, install: bool) -> Res<Option<String>> {
    let proxy = app.proxy.lock().unwrap_or_else(|e| e.into_inner()).clone().ok_or(tr("нет подключения к серверу"))?;
    let endpoint = format!("{}/api/v1/app/update/{{{{target}}}}/{{{{arch}}}}/{{{{current_version}}}}", proxy.origin());
    let updater = handle
        .updater_builder()
        .endpoints(vec![endpoint.parse().map_err(err)?])
        .map_err(err)?
        .header(proxy::KEY_HEADER, proxy.secret.clone())
        .map_err(err)?
        .build()
        .map_err(err)?;
    let Some(update) = updater.check().await.map_err(err)? else { return Ok(None) };
    let version = update.version.clone();
    if install {
        update.download_and_install(|_, _| {}, || {}).await.map_err(err)?;
        handle.restart();
    }
    Ok(Some(version))
}

// --- фон: события сервера, карты, значок ---------------------------------------------------

pub(crate) fn notify(handle: &AppHandle, title: &str, body: &str) {
    let _ = handle.notification().builder().title(title).body(body).show();
}

fn tray_status(handle: &AppHandle, p: Option<&Progress>) {
    let Some(tray) = handle.tray_by_id(TRAY_ID) else { return };
    let text = match p {
        None => "PhotoRanker".to_string(),
        Some(p) => match &p.waiting {
            Some(w) => format!("PhotoRanker — {w}"),
            None => trf(
                "PhotoRanker — загрузка {done}/{total} · {speed} МБ/с",
                &[
                    ("done", &p.objects_done),
                    ("total", &p.objects_total.max(p.frames)),
                    ("speed", &format!("{:.1}", p.speed_bps / 1e6)),
                ],
            ),
        },
    };
    let _ = tray.set_tooltip(Some(&text));
}

/// События сервера: «анализ готов» — уведомлением; поток переподключается сам.
fn watch_events(handle: AppHandle, server: Server) {
    tauri::async_runtime::spawn(async move {
        let mut last_id: Option<String> = None;
        loop {
            let still = handle
                .try_state::<App>()
                .and_then(|a| a.server.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|s| s.id == server.id))
                .unwrap_or(false);
            if !still {
                return;
            }
            let Ok(client) = pair::client_for(&server, &handle.state::<App>().secrets) else { return };
            if let Ok(mut stream) = client.events(last_id.as_deref()).await {
                while let Ok(Some(e)) = stream.next().await {
                    last_id = stream.last_id().map(str::to_string);
                    if e.kind == "job"
                        && let Ok(job) = serde_json::from_str::<serde_json::Value>(&e.data)
                        && job["kind"] == "analyze"
                        && job["state"] == "done"
                    {
                        notify(&handle, tr("Анализ готов"), tr("Серии и лучшие кадры можно смотреть"));
                    }
                    if e.kind == "device" {
                        break;
                    }
                }
            }
            tokio::time::sleep(Duration::from_secs(3)).await;
        }
    });
}

/// Карты памяти: опрос раз в 2 с; новая карта — уведомление и событие странице.
fn watch_cards(handle: AppHandle) {
    tauri::async_runtime::spawn(async move {
        let mut known: BTreeSet<PathBuf> = cards::cards().into_iter().map(|c| c.path).collect();
        loop {
            tokio::time::sleep(Duration::from_secs(2)).await;
            let now: Vec<cards::Card> = tauri::async_runtime::spawn_blocking(cards::cards).await.unwrap_or_default();
            let paths: BTreeSet<PathBuf> = now.iter().map(|c| c.path.clone()).collect();
            for card in now.into_iter().filter(|c| !known.contains(&c.path)) {
                let h = handle.clone();
                let described = tauri::async_runtime::spawn_blocking(move || {
                    let app = h.state::<App>();
                    describe_source(&app, card.path.clone(), "card")
                })
                .await;
                if let Ok(Ok(src)) = described {
                    let server = handle
                        .state::<App>()
                        .server
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .map(|s| s.name.clone());
                    let body = match server {
                        Some(name) => trf(
                            "Новых {new} кадров (из {files} на карте {imported} уже импортированы) — обработать на сервере «{name}»?",
                            &[("new", &src.new), ("files", &src.files), ("imported", &src.imported), ("name", &name)],
                        ),
                        None => trf("{n} файлов — подключитесь к серверу, чтобы импортировать", &[("n", &src.files)]),
                    };
                    notify(&handle, &trf("Карта «{label}»", &[("label", &src.label)]), &body);
                    let _ = handle.emit("card", &src);
                }
            }
            known = paths;
        }
    });
}

fn show_main(handle: &AppHandle) {
    if let Some(w) = handle.get_webview_window("main") {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
    }
}

fn open_pair_link(handle: &AppHandle, link: &str) {
    show_main(handle);
    if let Some(w) = handle.get_webview_window("main") {
        let encoded: String = link
            .bytes()
            .map(|b| {
                if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
                    (b as char).to_string()
                } else {
                    format!("%{b:02X}")
                }
            })
            .collect();
        if let Ok(url) = format!("{}?link={encoded}", start_url()).parse() {
            let _ = w.navigate(url);
        }
    }
}

/// Куда окну можно переходить: своя стартовая страница и посредник.
fn allowed_navigation(url: &tauri::Url, proxy_port: Option<u16>) -> bool {
    match url.scheme() {
        "tauri" => true,
        "http" if url.host_str() == Some("tauri.localhost") => true,
        "http" if url.host_str() == Some("127.0.0.1") => proxy_port.is_none_or(|p| url.port() == Some(p)),
        "data" | "blob" | "about" => true,
        _ => false,
    }
}

pub fn run() {
    client::install_crypto();
    let (secrets, warning) = Secrets::system();
    let state = State::open(&state::default_dir()).expect("состояние приложения");
    lang::set(start_lang(&state));
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, argv, _cwd| {
            show_main(app);
            if let Some(link) = argv.iter().find(|a| a.starts_with("photoranker://")) {
                open_pair_link(app, link);
            }
        }))
        .plugin(tauri_plugin_deep_link::init())
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(App {
            state: Arc::new(state),
            secrets: Arc::new(secrets),
            secrets_warning: warning,
            proxy: Mutex::new(None),
            server: Mutex::new(None),
            import: Mutex::new(None),
            plans: Mutex::new(HashMap::new()),
            embedded: OnceLock::new(),
            tray: OnceLock::new(),
        })
        .invoke_handler(tauri::generate_handler![
            app_info,
            servers,
            discover,
            probe,
            pair_server,
            parse_pair_link,
            local_server,
            connect,
            forget_server,
            disconnect,
            sources,
            scan_source,
            import_start,
            import_control,
            import_state,
            layout_plan,
            layout_apply,
            layout_list,
            layout_undo,
            shoot_source,
            pick_folder,
            reveal,
            settings,
            set_setting,
            check_update,
            embedded_status,
            embedded_restart,
            component_install,
            component_cancel,
            component_remove,
            pick_component_pack,
        ])
        .setup(|app| {
            let handle = app.handle().clone();
            let nav = handle.clone();
            WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("PhotoRanker")
                .inner_size(1400.0, 900.0)
                .min_inner_size(900.0, 600.0)
                .on_navigation(move |url| {
                    let port = nav
                        .try_state::<App>()
                        .and_then(|a| a.proxy.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|p| p.port));
                    allowed_navigation(url, port)
                })
                .build()?;
            // своя среда сервера (самостоятельная сборка) — поднять сервер сразу
            let host = embedded_host::Host::discover(&handle);
            // значок: открыть, пауза/продолжить загрузку, компоненты, выход
            let items = TRAY_ITEMS
                .iter()
                .map(|(id, text)| {
                    MenuItem::with_id(&handle, *id, tr(text), *id != "components" || host.is_some(), None::<&str>)
                })
                .collect::<tauri::Result<Vec<_>>>()?;
            let refs: Vec<&dyn IsMenuItem<tauri::Wry>> =
                items.iter().map(|i| i as &dyn IsMenuItem<tauri::Wry>).collect();
            let menu = Menu::with_items(app, &refs)?;
            let _ = app.state::<App>().tray.set(items);
            if let Some(host) = host {
                let _ = app.state::<App>().embedded.set(host.clone());
                let h = handle.clone();
                tauri::async_runtime::spawn(async move {
                    if let Err(e) = host.start(&h).await {
                        notify(&h, tr("Сервер не запустился"), e.lines().next().unwrap_or_default());
                    }
                });
            }
            let mut tray =
                TrayIconBuilder::with_id(TRAY_ID).menu(&menu).tooltip("PhotoRanker").on_menu_event(|app, e| {
                    match e.id().as_ref() {
                        "open" => show_main(app),
                        "pause" => {
                            if let Some(i) =
                                app.state::<App>().import.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                            {
                                if i.control.is_paused() { i.control.resume() } else { i.control.pause() }
                            }
                        }
                        "components" => {
                            show_main(app);
                            if let Some(w) = app.get_webview_window("main")
                                && let Ok(url) = format!("{}#components", start_url()).parse()
                            {
                                let _ = w.navigate(url);
                            }
                        }
                        "quit" => app.exit(0),
                        _ => {}
                    }
                });
            if let Some(icon) = app.default_window_icon() {
                tray = tray.icon(icon.clone());
            }
            tray.build(app)?;
            // ссылки photoranker://pair — при запуске и потом
            #[cfg(any(target_os = "linux", windows))]
            let _ = app.deep_link().register_all();
            if let Ok(Some(urls)) = app.deep_link().get_current()
                && let Some(u) = urls.first()
            {
                open_pair_link(&handle, u.as_str());
            }
            let h = handle.clone();
            app.deep_link().on_open_url(move |event| {
                if let Some(u) = event.urls().first() {
                    open_pair_link(&h, u.as_str());
                }
            });
            watch_cards(handle.clone());
            Ok(())
        })
        .on_window_event(|window, event| {
            // закрытие окна при идущей загрузке — в значок
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let app = window.state::<App>();
                let importing = app.import.lock().unwrap_or_else(|e| e.into_inner()).is_some();
                // свой сервер анализирует — закрытие окна не должно его останавливать
                let analysing = app.embedded.get().is_some_and(|h| h.busy.load(Ordering::Relaxed));
                if importing || analysing {
                    api.prevent_close();
                    let _ = window.hide();
                    let what = if importing {
                        tr("Загрузка продолжается")
                    } else {
                        tr("Анализ продолжается")
                    };
                    notify(window.app_handle(), what, tr("PhotoRanker работает в значке области уведомлений"));
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("приложение PhotoRanker")
        .run(|handle, event| {
            // выход: свой сервер — плавно (дописывает кадр анализа, задание вернётся в очередь)
            if let RunEvent::Exit = event
                && let Some(host) = handle.state::<App>().embedded.get()
            {
                host.stop_blocking();
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_and_navigation() {
        assert_eq!(normalize_url("192.168.1.20").unwrap(), "https://192.168.1.20:8767");
        assert_eq!(normalize_url("https://pc.local:9000/").unwrap(), "https://pc.local:9000");
        assert_eq!(normalize_url("http://127.0.0.1").unwrap(), "http://127.0.0.1:8766");
        assert!(normalize_url(" ").is_err());
        let ok = |u: &str, p| allowed_navigation(&u.parse().unwrap(), p);
        assert!(ok("tauri://localhost/index.html", None));
        assert!(ok("http://127.0.0.1:4000/#/s/x", Some(4000)));
        assert!(!ok("http://127.0.0.1:5000/", Some(4000)));
        assert!(!ok("https://example.com/", Some(4000)));
    }
}
