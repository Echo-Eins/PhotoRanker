//! Компоненты самостоятельной сборки для Windows (docs/DESKTOP.md, раздел 14): то, что не
//! входит в установщик, а ставится из приложения.
//!
//! - **CUDA** — `onnxruntime-gpu` с библиотеками `nvidia-*` для видеокарт NVIDIA (быстрее
//!   DirectML основной установки). Колёса скачиваются с PyPI по адресам и sha256, закреплённым
//!   при сборке (`runtime/components.json`, tools/windows_bundle.py), и распаковываются в свой
//!   каталог; рядом — копия встроенного Python, у которого этот каталог в `sys.path` раньше
//!   основного (`onnxruntime-gpu` заслоняет `onnxruntime-directml` — модуль один).
//! - **OSEDiff** («Улучшить детали», docs/RESTORE.md) — пакет-файл (`osediff-pack`): Python 3.12,
//!   torch и готовая модель; внутри — `component.json` с sha256 каждого файла.
//!
//! Установка — во временный каталог `<id>.partial`, который становится каталогом компонента
//! только целиком; `component.json` пишется последним. Прерванная установка не оставляет
//! полукомпонента; скачанное продолжается с того же места (Range). После установки компонент
//! проверяется настоящим запуском (CUDA — сессия ONNX Runtime на CUDA, OSEDiff — torch).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component as PathPart, Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::lang::{tr, trf};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("{}", trf("сеть: {e}", &[("e", .0)]))]
    Network(String),
    #[error("{}", trf("{name}: sha256 не совпал с закреплённым — файл испорчен или подменён", &[("name", .0)]))]
    Digest(String),
    #[error("{}", trf("пакет компонента: {e}", &[("e", .0)]))]
    Pack(String),
    #[error("{}", trf("мало места на диске: нужно {need} МБ, свободно {free} МБ", &[("need", .need), ("free", .free)]))]
    Space { need: u64, free: u64 },
    #[error("{}", tr("отменено"))]
    Cancelled,
    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Колесо, закреплённое при сборке.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Wheel {
    pub name: String,
    pub version: String,
    pub url: String,
    pub sha256: String,
    pub size: u64,
}

/// `runtime/components.json` сборки.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Catalog {
    #[serde(default)]
    pub cuda: CudaSpec,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct CudaSpec {
    #[serde(default)]
    pub wheels: Vec<Wheel>,
}

/// `component.json` установленного компонента.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Installed {
    pub id: String,
    pub version: String,
    pub installed_at: String,
    pub bytes: u64,
    /// Проверка настоящим запуском: None — не проверялся, false — не работает (detail — почему).
    pub verified: Option<bool>,
    pub detail: Option<String>,
}

/// Ход установки: этап и байты.
#[derive(Clone, Debug, Serialize)]
pub struct Progress {
    pub id: String,
    pub stage: String,
    pub done: u64,
    pub total: u64,
}

pub const CUDA: &str = "cuda";
pub const OSEDIFF: &str = "osediff";
/// Формат пакета OSEDiff, который понимает это приложение.
const PACK_FORMAT: u32 = 1;

/// Где что лежит: среда сервера из установки (`runtime`) и каталог компонентов пользователя.
#[derive(Clone, Debug)]
pub struct Layout {
    pub runtime: PathBuf,
    pub root: PathBuf,
}

impl Layout {
    pub fn new(runtime: impl Into<PathBuf>, root: impl Into<PathBuf>) -> Self {
        Self { runtime: runtime.into(), root: root.into() }
    }

    pub fn dir(&self, id: &str) -> PathBuf {
        self.root.join(id)
    }

    fn partial(&self, id: &str) -> PathBuf {
        self.root.join(format!("{id}.partial"))
    }

    fn downloads(&self) -> PathBuf {
        self.root.join(".downloads")
    }

    /// Python компонента (Windows — `python.exe`).
    pub fn python(&self, id: &str) -> PathBuf {
        self.dir(id).join("python").join(python_exe())
    }

    /// Каталог моделей компонента OSEDiff (`<каталог>/osediff/osediff.json`).
    pub fn osediff_models(&self) -> PathBuf {
        self.dir(OSEDIFF).join("models")
    }

    pub fn catalog(&self) -> Result<Catalog> {
        let path = self.runtime.join("components.json");
        let text = fs::read_to_string(&path)?;
        serde_json::from_str(&text).map_err(|e| Error::Other(format!("{}: {e}", path.display())))
    }

    pub fn installed(&self, id: &str) -> Option<Installed> {
        let text = fs::read_to_string(self.dir(id).join("component.json")).ok()?;
        serde_json::from_str(&text).ok()
    }

    /// Компонент стоит и проверка его не забраковала.
    pub fn usable(&self, id: &str) -> bool {
        self.installed(id).is_some_and(|c| c.verified != Some(false)) && self.python(id).is_file()
    }

    /// Удалить компонент (сервер, который им пользуется, должен быть остановлен).
    pub fn remove(&self, id: &str) -> Result<()> {
        let dir = self.dir(id);
        if !dir.exists() {
            return Ok(());
        }
        // сначала — переименование: удаление по частям не оставит «половину компонента»
        let trash = self.root.join(format!("{id}.removing"));
        if trash.exists() {
            fs::remove_dir_all(&trash)?;
        }
        fs::rename(&dir, &trash)?;
        fs::remove_dir_all(&trash)?;
        Ok(())
    }

    /// Остатки прерванных установок и удалений.
    pub fn clean(&self) {
        for id in [CUDA, OSEDIFF] {
            for suffix in ["partial", "removing"] {
                let _ = fs::remove_dir_all(self.root.join(format!("{id}.{suffix}")));
            }
        }
    }
}

fn python_exe() -> &'static str {
    if cfg!(windows) { "python.exe" } else { "python" }
}

pub fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn ensure_space(dir: &Path, need: u64) -> Result<()> {
    fs::create_dir_all(dir)?;
    if let Some(free) = crate::layout::free_space(dir) {
        // запас 10 %: распаковка и временные файлы
        if free < need + need / 10 {
            return Err(Error::Space { need: need >> 20, free: free >> 20 });
        }
    }
    Ok(())
}

// ---- загрузка ----

/// HTTPS-клиент для PyPI: сертификаты — системные (rustls-platform-verifier: в Windows —
/// хранилище ОС, включая корпоративные корни), системный прокси учитывается.
pub fn web_client() -> Result<reqwest::Client> {
    use rustls_platform_verifier::BuilderVerifierExt;
    crate::client::install_crypto();
    let provider = rustls::crypto::CryptoProvider::get_default()
        .cloned()
        .unwrap_or_else(|| Arc::new(rustls::crypto::ring::default_provider()));
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| Error::Network(e.to_string()))?
        .with_platform_verifier()
        .map_err(|e| Error::Network(e.to_string()))?
        .with_no_client_auth();
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(120))
        .user_agent(concat!("photoranker-desktop/", env!("CARGO_PKG_VERSION")))
        .tls_backend_preconfigured(config)
        .build()
        .map_err(|e| Error::Network(e.to_string()))
}

/// Скачать файл с продолжением: `.part` дописывается с места обрыва (Range), готовый файл
/// сверяется с sha256; не совпал — удаляется (следующая попытка — с нуля). on_bytes — сколько
/// байтов этого файла уже есть.
pub async fn download(
    http: &reqwest::Client,
    wheel: &Wheel,
    dir: &Path,
    cancel: &AtomicBool,
    mut on_bytes: impl FnMut(u64),
) -> Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let name = file_name(&wheel.url)?;
    let target = dir.join(&name);
    if target.is_file() && sha256_file(&target)? == wheel.sha256 {
        on_bytes(wheel.size);
        return Ok(target);
    }
    let part = dir.join(format!("{name}.part"));
    let mut attempts = 0;
    loop {
        attempts += 1;
        match fetch(http, wheel, &part, cancel, &mut on_bytes).await {
            Ok(()) => break,
            // обрыв — продолжить с места обрыва после паузы
            Err(Error::Network(_)) if attempts < 5 => tokio::time::sleep(Duration::from_secs(2 * attempts)).await,
            Err(e) => return Err(e),
        }
    }
    if sha256_file(&part)? != wheel.sha256 {
        let _ = fs::remove_file(&part);
        return Err(Error::Digest(name));
    }
    fs::rename(&part, &target)?;
    Ok(target)
}

async fn fetch(
    http: &reqwest::Client,
    wheel: &Wheel,
    part: &Path,
    cancel: &AtomicBool,
    on_bytes: &mut impl FnMut(u64),
) -> Result<()> {
    let have = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if have >= wheel.size && wheel.size > 0 {
        return Ok(());
    }
    let mut request = http.get(&wheel.url);
    if have > 0 {
        request = request.header(reqwest::header::RANGE, format!("bytes={have}-"));
    }
    let response = request.send().await.map_err(|e| Error::Network(e.to_string()))?;
    let status = response.status();
    let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT;
    if !status.is_success() {
        return Err(Error::Network(format!("{}: HTTP {status}", wheel.url)));
    }
    // сервер мог не поддержать Range (200) — тогда файл заново
    let mut file = if resumed { fs::OpenOptions::new().append(true).open(part)? } else { File::create(part)? };
    let mut written = if resumed { have } else { 0 };
    on_bytes(written);
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let chunk = chunk.map_err(|e| Error::Network(e.to_string()))?;
        file.write_all(&chunk)?;
        written += chunk.len() as u64;
        on_bytes(written);
    }
    file.flush()?;
    Ok(())
}

fn file_name(url: &str) -> Result<String> {
    let last = url.rsplit('/').next().unwrap_or_default();
    let decoded = percent_decode(last.split('?').next().unwrap_or_default());
    if decoded.is_empty() || decoded.contains(['/', '\\']) || decoded.starts_with('.') {
        return Err(Error::Other(trf("непонятное имя файла в адресе {url}", &[("url", &url)])));
    }
    Ok(decoded)
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && let (Some(h), Some(l)) = (
                bytes.get(i + 1).and_then(|c| (*c as char).to_digit(16)),
                bytes.get(i + 2).and_then(|c| (*c as char).to_digit(16)),
            )
        {
            out.push((h * 16 + l) as u8);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ---- распаковка ----

/// Безопасный относительный путь из архива: без `..`, корня, буквы диска и пустых частей.
pub fn safe_relative(name: &str) -> Option<PathBuf> {
    let path = Path::new(name);
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            PathPart::Normal(p) => {
                let s = p.to_str()?;
                if s.contains([':', '\\']) {
                    return None;
                }
                out.push(p)
            }
            PathPart::CurDir => {}
            _ => return None,
        }
    }
    (!out.as_os_str().is_empty()).then_some(out)
}

/// Колесо в каталог `site-packages`: `<пакет>.data/purelib|platlib` — в корень, остальное из
/// `.data` (scripts, headers, data) не нужно процессу моделей и не распаковывается.
pub fn unpack_wheel(wheel: &Path, site: &Path) -> Result<u64> {
    let file = File::open(wheel)?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| Error::Pack(format!("{}: {e}", wheel.display())))?;
    let mut written = 0;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| Error::Pack(e.to_string()))?;
        if entry.is_dir() {
            continue;
        }
        let Some(rel) = safe_relative(entry.name()) else {
            return Err(Error::Pack(trf("опасный путь в колесе: {name}", &[("name", &entry.name())])));
        };
        let rel = match data_target(&rel) {
            DataTarget::Root(p) => p,
            DataTarget::Skip => continue,
            DataTarget::Keep => rel,
        };
        let out = site.join(&rel);
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut f = File::create(&out)?;
        written += std::io::copy(&mut entry, &mut f)?;
    }
    Ok(written)
}

enum DataTarget {
    Root(PathBuf),
    Skip,
    Keep,
}

fn data_target(rel: &Path) -> DataTarget {
    let mut parts = rel.components();
    let Some(first) = parts.next().and_then(|p| p.as_os_str().to_str()) else { return DataTarget::Keep };
    if !first.ends_with(".data") {
        return DataTarget::Keep;
    }
    match parts.next().and_then(|p| p.as_os_str().to_str()) {
        Some("purelib" | "platlib") => {
            let rest: PathBuf = parts.collect();
            if rest.as_os_str().is_empty() { DataTarget::Skip } else { DataTarget::Root(rest) }
        }
        _ => DataTarget::Skip,
    }
}

// ---- CUDA ----

/// Файлы встроенного Python, которые нужны его копии (всё верхнего уровня, кроме `._pth`).
fn copy_python_core(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let name = entry.file_name();
        let lossy = name.to_string_lossy();
        if entry.file_type()?.is_file() && !lossy.ends_with("._pth") {
            fs::copy(entry.path(), to.join(&name))?;
        }
    }
    Ok(())
}

/// `._pth` копии Python: каталог компонента — раньше основного `site-packages`.
fn write_pth(python: &Path, stdlib: &str, paths: &[&Path]) -> Result<()> {
    let stem = stdlib.trim_end_matches(".zip");
    let mut text = format!("{stdlib}\n.\n");
    for p in paths {
        text.push_str(&p.to_string_lossy());
        text.push('\n');
    }
    text.push_str("import site\n");
    fs::write(python.join(format!("{stem}._pth")), text)?;
    Ok(())
}

fn stdlib_zip(python: &Path) -> Result<String> {
    for entry in fs::read_dir(python)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if name.starts_with("python3") && name.ends_with(".zip") {
            return Ok(name);
        }
    }
    Err(Error::Other(trf("в {path} нет стандартной библиотеки python3*.zip", &[("path", &python.display())])))
}

/// Скачать и поставить CUDA. on_progress — ход (скачивание по байтам, распаковка по колёсам).
pub async fn install_cuda(
    layout: &Layout,
    cancel: Arc<AtomicBool>,
    on_progress: impl Fn(Progress) + Send + Sync + 'static,
) -> Result<Installed> {
    let catalog = layout.catalog()?;
    let wheels = catalog.cuda.wheels;
    if wheels.is_empty() {
        return Err(Error::Other(tr("в этой сборке нет компонента CUDA").into()));
    }
    let total: u64 = wheels.iter().map(|w| w.size).sum();
    // скачанное + распакованное (библиотеки CUDA почти не сжимаются — вдвое)
    ensure_space(&layout.root, total * 3)?;
    let http = web_client()?;
    let report = Arc::new(on_progress);
    let mut files = Vec::new();
    let mut base = 0u64;
    for w in &wheels {
        let r = report.clone();
        let start = base;
        let path = download(&http, w, &layout.downloads(), &cancel, |have| {
            r(Progress {
                id: CUDA.into(),
                stage: trf("скачивание {name}", &[("name", &w.name)]),
                done: start + have.min(w.size),
                total,
            })
        })
        .await?;
        base += w.size;
        files.push(path);
    }
    let stage = layout.partial(CUDA);
    let _ = fs::remove_dir_all(&stage);
    let site = stage.join("site-packages");
    fs::create_dir_all(&site)?;
    let mut bytes = 0;
    for (k, path) in files.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            let _ = fs::remove_dir_all(&stage);
            return Err(Error::Cancelled);
        }
        report(Progress {
            id: CUDA.into(), stage: tr("распаковка").into(), done: k as u64, total: files.len() as u64
        });
        bytes += unpack_wheel(path, &site)?;
    }
    let runtime_python = layout.runtime.join("python");
    copy_python_core(&runtime_python, &stage.join("python"))?;
    let stdlib = stdlib_zip(&runtime_python)?;
    let final_dir = layout.dir(CUDA);
    write_pth(
        &stage.join("python"),
        &stdlib,
        &[
            &final_dir.join("site-packages"),
            &runtime_python.join("Lib").join("site-packages"),
            &layout.runtime.join("app"),
        ],
    )?;
    let installed = Installed {
        id: CUDA.into(),
        version: wheels.iter().find(|w| w.name == "onnxruntime-gpu").map(|w| w.version.clone()).unwrap_or_default(),
        installed_at: now(),
        bytes,
        verified: None,
        detail: None,
    };
    finish(layout, CUDA, &stage, &installed)?;
    for f in files {
        let _ = fs::remove_file(f); // скачанное больше не нужно
    }
    Ok(installed)
}

/// Каталог `.partial` становится каталогом компонента; `component.json` — последним.
fn finish(layout: &Layout, id: &str, stage: &Path, installed: &Installed) -> Result<()> {
    write_json(&stage.join("component.json"), installed)?;
    layout.remove(id)?;
    fs::rename(stage, layout.dir(id))?;
    Ok(())
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(value).map_err(|e| Error::Other(e.to_string()))?)?;
    fs::rename(tmp, path)?;
    Ok(())
}

/// Записать итог проверки компонента.
pub fn record_check(layout: &Layout, id: &str, ok: bool, detail: Option<String>) -> Result<Installed> {
    let mut c = layout.installed(id).ok_or_else(|| Error::Other(trf("компонент {id} не стоит", &[("id", &id)])))?;
    c.verified = Some(ok);
    c.detail = detail;
    write_json(&layout.dir(id).join("component.json"), &c)?;
    Ok(c)
}

/// Проверка CUDA: сессия ONNX Runtime на CUDA с маленькой моделью из установки.
pub const CUDA_CHECK: &str = r#"
import json, sys
import onnxruntime as ort
if hasattr(ort, "preload_dlls"):
    ort.preload_dlls()
model = sys.argv[1]
s = ort.InferenceSession(model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
print(json.dumps({"providers": s.get_providers(), "version": ort.__version__}))
"#;

/// Проверка OSEDiff: torch не только видит видеокарту, но и считает на ней. `is_available()`
/// истинно и там, где в сборке torch нет ядер под эту видеокарту (torch 2.6 и RTX 50xx, sm_120):
/// первая же операция — «no kernel image is available».
pub const OSEDIFF_CHECK: &str = r#"
import json
import torch
out = {"torch": torch.__version__, "cuda": False, "device": None, "arch": None,
       "built": [], "error": None}
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(0)
    out["device"] = torch.cuda.get_device_name(0)
    out["arch"] = f"sm_{major}{minor}"
    out["built"] = torch.cuda.get_arch_list()
    try:
        x = torch.ones(256, device="cuda")
        out["cuda"] = float((x * 2).sum().item()) == 512.0
    except Exception as e:
        out["error"] = (str(e).strip().splitlines() or [type(e).__name__])[0]
print(json.dumps(out))
"#;

/// Запустить проверку компонента его же Python; итог — JSON из последней строки вывода.
pub fn run_check(python: &Path, script: &str, args: &[&Path], timeout: Duration) -> Result<serde_json::Value> {
    let mut command = Command::new(python);
    command.arg("-c").arg(script).args(args);
    hide_console(&mut command);
    let child = command
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| Error::Other(format!("{}: {e}", python.display())))?;
    let output = wait_with_timeout(child, timeout)?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: String =
            stderr.lines().rev().take(6).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n");
        return Err(Error::Other(tail));
    }
    let last = stdout.lines().rev().find(|l| l.trim_start().starts_with('{')).unwrap_or_default();
    serde_json::from_str(last).map_err(|e| Error::Other(trf("проверка: {e}: {out}", &[("e", &e), ("out", &stdout)])))
}

fn wait_with_timeout(mut child: std::process::Child, timeout: Duration) -> Result<std::process::Output> {
    let started = std::time::Instant::now();
    loop {
        if child.try_wait()?.is_some() {
            return Ok(child.wait_with_output()?);
        }
        if started.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Error::Other(trf("проверка не уложилась в {s} с", &[("s", &timeout.as_secs())])));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Без окна консоли (Windows): процесс сервера и проверки — фоновые.
pub fn hide_console(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = command;
}

/// Проверить CUDA и записать итог: работает, если первым поставщиком сессии стала CUDA.
pub fn check_cuda(layout: &Layout) -> Result<Installed> {
    let model = layout.runtime.join("models").join("face_detection_yunet_2026may.onnx");
    let outcome = run_check(&layout.python(CUDA), CUDA_CHECK, &[&model], Duration::from_secs(180));
    let (ok, detail) = match outcome {
        Ok(v) => {
            let providers = v["providers"].as_array().cloned().unwrap_or_default();
            let first = providers.first().and_then(|p| p.as_str()).unwrap_or_default().to_string();
            if first == "CUDAExecutionProvider" {
                let version = v["version"].as_str().unwrap_or("?");
                (true, Some(trf("ONNX Runtime {version} на CUDA", &[("version", &version)])))
            } else {
                (false, Some(tr("CUDA не поднялась: нужна видеокарта NVIDIA и драйвер 580 или новее").into()))
            }
        }
        Err(e) => (false, Some(trf("CUDA не поднялась: {e}", &[("e", &e)]))),
    };
    record_check(layout, CUDA, ok, detail)
}

// ---- OSEDiff ----

#[derive(Debug, Deserialize)]
struct PackManifest {
    id: String,
    version: String,
    #[serde(default = "one")]
    format: u32,
    files: BTreeMap<String, String>,
    bytes: u64,
}

fn one() -> u32 {
    PACK_FORMAT
}

/// Поставить OSEDiff из пакета-файла: каждый файл сверяется с sha256 из `component.json`
/// пакета при распаковке; лишний, недостающий или испорченный — отказ без следа.
pub fn install_osediff(
    layout: &Layout,
    pack: &Path,
    cancel: &AtomicBool,
    on_progress: impl Fn(Progress),
) -> Result<Installed> {
    let file = File::open(pack)?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| Error::Pack(e.to_string()))?;
    let manifest: PackManifest = {
        let mut entry = zip.by_name("component.json").map_err(|_| Error::Pack(tr("нет component.json").into()))?;
        let mut text = String::new();
        entry.read_to_string(&mut text)?;
        serde_json::from_str(&text).map_err(|e| Error::Pack(format!("component.json: {e}")))?
    };
    if manifest.id != OSEDIFF {
        return Err(Error::Pack(trf("это пакет «{got}», а не «{want}»", &[("got", &manifest.id), ("want", &OSEDIFF)])));
    }
    if manifest.format != PACK_FORMAT {
        return Err(Error::Pack(trf(
            "формат пакета {got} — приложение понимает {want}",
            &[("got", &manifest.format), ("want", &PACK_FORMAT)],
        )));
    }
    ensure_space(&layout.root, manifest.bytes)?;
    let stage = layout.partial(OSEDIFF);
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage)?;
    let result = unpack_pack(&mut zip, &manifest, &stage, cancel, &on_progress);
    if let Err(e) = result {
        let _ = fs::remove_dir_all(&stage);
        return Err(e);
    }
    // модель — в каталоге моделей компонента: <models>/osediff/osediff.json
    let models = stage.join("models");
    fs::create_dir_all(&models)?;
    fs::rename(stage.join("model"), models.join("osediff"))?;
    let installed = Installed {
        id: OSEDIFF.into(),
        version: manifest.version,
        installed_at: now(),
        bytes: manifest.bytes,
        verified: None,
        detail: None,
    };
    finish(layout, OSEDIFF, &stage, &installed)?;
    Ok(installed)
}

fn unpack_pack(
    zip: &mut zip::ZipArchive<File>,
    manifest: &PackManifest,
    stage: &Path,
    cancel: &AtomicBool,
    on_progress: &impl Fn(Progress),
) -> Result<()> {
    let mut seen = BTreeMap::new();
    let mut done = 0u64;
    for i in 0..zip.len() {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let mut entry = zip.by_index(i).map_err(|e| Error::Pack(e.to_string()))?;
        if entry.is_dir() || entry.name() == "component.json" {
            continue;
        }
        let name = entry.name().to_string();
        let Some(rel) = safe_relative(&name) else {
            return Err(Error::Pack(trf("опасный путь: {name}", &[("name", &name)])));
        };
        let Some(expected) = manifest.files.get(&name) else {
            return Err(Error::Pack(trf("файл не из описи: {name}", &[("name", &name)])));
        };
        let out = stage.join(&rel);
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut f = File::create(&out)?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = entry.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            f.write_all(&buf[..n])?;
            done += n as u64;
            if done % (64 << 20) < n as u64 {
                on_progress(Progress {
                    id: OSEDIFF.into(),
                    stage: tr("распаковка").into(),
                    done,
                    total: manifest.bytes,
                });
            }
        }
        if &hex(&h.finalize()) != expected {
            return Err(Error::Digest(name));
        }
        seen.insert(name, ());
    }
    if let Some(missing) = manifest.files.keys().find(|k| !seen.contains_key(*k)) {
        return Err(Error::Pack(trf("в пакете нет файла {name}", &[("name", &missing)])));
    }
    on_progress(Progress {
        id: OSEDIFF.into(),
        stage: tr("распаковка").into(),
        done: manifest.bytes,
        total: manifest.bytes,
    });
    Ok(())
}

/// Проверить OSEDiff: torch поднялся и считает на видеокарте; без видеокарты NVIDIA — работает,
/// но очень медленно.
pub fn check_osediff(layout: &Layout) -> Result<Installed> {
    let (ok, detail) = match run_check(&layout.python(OSEDIFF), OSEDIFF_CHECK, &[], Duration::from_secs(180)) {
        Ok(v) => osediff_verdict(&v),
        Err(e) => (false, trf("torch не поднялся: {e}", &[("e", &e)])),
    };
    record_check(layout, OSEDIFF, ok, Some(detail))
}

/// Итог проверки OSEDiff по выводу OSEDIFF_CHECK: (работает ли, что сказать человеку).
/// Видеокарта есть, а считать на ней torch не может — компонент непригоден: сервер выбрал бы
/// её и падал на каждой задаче.
pub fn osediff_verdict(v: &serde_json::Value) -> (bool, String) {
    let torch = v["torch"].as_str().unwrap_or("?");
    let device = v["device"].as_str();
    match (v["cuda"].as_bool() == Some(true), device) {
        (true, Some(name)) => (true, trf("torch {torch} на {name}", &[("torch", &torch), ("name", &name)])),
        (_, Some(name)) => {
            let arch = v["arch"].as_str().unwrap_or("?");
            let built: Vec<&str> = v["built"].as_array().into_iter().flatten().filter_map(|a| a.as_str()).collect();
            let error = v["error"].as_str().unwrap_or(tr("операция на видеокарте не выполнилась"));
            let built = if built.is_empty() { "?".to_string() } else { built.join(", ") };
            let text = trf(
                "torch {torch} не считает на {name} ({arch}; сборка — для {built}): {error}. Нужен пакет компонента с torch новее",
                &[("torch", &torch), ("name", &name), ("arch", &arch), ("built", &built), ("error", &error)],
            );
            (false, text)
        }
        (_, None) => {
            let text = trf(
                "torch {torch} без видеокарты NVIDIA — будет считаться на процессоре, минуты на область",
                &[("torch", &torch)],
            );
            (true, text)
        }
    }
}

/// Есть ли видеокарта NVIDIA с драйвером (Windows: `nvcuda.dll` ставит драйвер NVIDIA).
pub fn nvidia_present() -> bool {
    #[cfg(windows)]
    {
        let root = std::env::var_os("SystemRoot").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        root.join("System32").join("nvcuda.dll").is_file()
    }
    #[cfg(not(windows))]
    {
        Path::new("/proc/driver/nvidia/version").is_file()
    }
}

#[cfg(test)]
mod tests;
