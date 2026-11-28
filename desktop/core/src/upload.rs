//! Импорт источника на сервер (docs/DESKTOP.md, раздел 5; docs/SERVER.md, раздел 6):
//! обход → хэши (2 потока, кэш) → пакеты порциями по мере хэширования → недостающее
//! кусками с продолжением после обрыва → закрытие порции → «импортировано» в состоянии.
//!
//! Повтор сетевых ошибок — бесконечный с паузой 1, 2, 4… до 60 с (кабель выдернут — ждём,
//! пока вернут), до «Отмены». Ошибка файла (сервер не принял тип, хэш не сошёлся) —
//! строка отчёта, остальные идут дальше.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::SeekFrom;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::sync::{Mutex, Semaphore, watch};

use crate::client::{ApiError, Client};
use crate::hash;
use crate::lang::{tr, trf};
use crate::scan::{self, Declared, Hashed, Role, SourceFile};
use crate::state::{self, State};

/// Наибольший кусок. Размер подстраивается под связь: обрыв посреди куска — следующий
/// вчетверо меньше (сервер засчитывает только целый кусок, и большой кусок на рвущейся
/// связи не прошёл бы никогда), удача — вдвое больше.
pub const CHUNK: usize = 16 << 20;
pub const MIN_CHUNK: usize = 64 << 10;
pub const PARALLEL_OBJECTS: usize = 3;
pub const HASH_THREADS: usize = 2;
pub const PORTION_FILES: usize = 500;
pub const PORTION_SECONDS: u64 = 10;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportSpec {
    /// Папка источника (корень карты или папка).
    pub source: PathBuf,
    /// Том источника (`cards::volume_id`); у папки — "".
    pub volume: String,
    /// Начало путей клиента в манифесте: имя карты или папки.
    pub client_root: String,
    pub shoot_name: String,
    /// Дополнить существующую съёмку.
    pub shoot_id: Option<String>,
    /// Загрузить и то, что этот сервер уже получал с этого тома (по умолчанию — только новое).
    pub everything: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    Scanning,
    Uploading,
    Paused,
    Waiting,
    Done,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileError {
    pub client_path: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Progress {
    pub phase: Phase,
    pub shoot_id: Option<String>,
    pub files: usize,
    pub frames: usize,
    pub skipped_imported: usize,
    pub hashed: usize,
    pub declared: usize,
    pub bytes_total: u64,
    pub bytes_sent: u64,
    pub bytes_present: u64,
    pub objects_total: usize,
    pub objects_done: usize,
    pub speed_bps: f64,
    pub eta_s: Option<f64>,
    /// Почему стоим: нет сети, нет места на сервере.
    pub waiting: Option<String>,
    pub errors: Vec<FileError>,
}

impl Progress {
    fn new() -> Progress {
        Progress {
            phase: Phase::Scanning,
            shoot_id: None,
            files: 0,
            frames: 0,
            skipped_imported: 0,
            hashed: 0,
            declared: 0,
            bytes_total: 0,
            bytes_sent: 0,
            bytes_present: 0,
            objects_total: 0,
            objects_done: 0,
            speed_bps: 0.0,
            eta_s: None,
            waiting: None,
            errors: vec![],
        }
    }
}

/// Управление идущим импортом: пауза, продолжение, отмена.
#[derive(Clone)]
pub struct Control {
    paused: watch::Sender<bool>,
    cancelled: Arc<AtomicBool>,
}

impl Default for Control {
    fn default() -> Self {
        Control { paused: watch::channel(false).0, cancelled: Arc::new(AtomicBool::new(false)) }
    }
}

impl Control {
    pub fn pause(&self) {
        self.paused.send_replace(true);
    }
    pub fn resume(&self) {
        self.paused.send_replace(false);
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.paused.send_replace(false);
    }
    pub fn is_paused(&self) -> bool {
        *self.paused.borrow()
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Ждать снятия паузы; Err — отменено.
    async fn gate(&self) -> Result<(), ImportError> {
        let mut rx = self.paused.subscribe();
        loop {
            if self.is_cancelled() {
                return Err(ImportError::Cancelled);
            }
            if !*rx.borrow_and_update() {
                return Ok(());
            }
            if rx.changed().await.is_err() {
                return Ok(());
            }
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ImportError {
    #[error("{}", tr("отменено"))]
    Cancelled,
    #[error(transparent)]
    Api(#[from] ApiError),
    #[error("{}", trf("источник: {e}", &[("e", .0)]))]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    State(#[from] state::StateError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub shoot_id: Option<String>,
    pub files: usize,
    pub frames: usize,
    pub uploaded_bytes: u64,
    pub present_objects: usize,
    pub skipped_imported: usize,
    pub errors: Vec<FileError>,
}

#[derive(Debug, Deserialize)]
struct BatchEnvelope {
    batch: Batch,
}

#[derive(Debug, Deserialize, Clone)]
pub struct Batch {
    pub id: String,
    pub shoot_id: String,
    pub state: String,
    pub objects: HashMap<String, ObjectState>,
    #[serde(default)]
    pub failed: Vec<FailedObject>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ObjectState {
    pub state: String,
    pub offset: u64,
    pub size: Option<u64>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct FailedObject {
    pub object_id: String,
    pub client_path: String,
    pub error: String,
}

/// Новые файлы источника для этого сервера и сколько уже импортировано — мгновенно, без
/// хэшей (по пути, размеру и времени).
pub fn count_new(
    state: &State,
    server_id: &str,
    volume: &str,
    files: &[SourceFile],
) -> Result<(usize, usize), state::StateError> {
    let known = state.imported_keys(server_id, volume)?;
    let old = files.iter().filter(|f| known.contains(&(f.rel.clone(), f.size, f.mtime_ns))).count();
    Ok((files.len() - old, old))
}

fn iso_mtime(ns: i64) -> Option<String> {
    use chrono::{Local, TimeZone};
    let secs = ns.div_euclid(1_000_000_000);
    let nanos = ns.rem_euclid(1_000_000_000) as u32;
    Local.timestamp_opt(secs, nanos).single().map(|t| t.to_rfc3339_opts(chrono::SecondsFormat::Millis, false))
}

struct Shared {
    client: Client,
    state: Arc<State>,
    server_id: String,
    spec: ImportSpec,
    control: Control,
    progress: std::sync::Mutex<Progress>,
    sent: AtomicU64,
    started: Instant,
    window: std::sync::Mutex<Vec<(Instant, u64)>>,
    on_progress: Box<dyn Fn(&Progress) + Send + Sync>,
    last_emit: std::sync::Mutex<Instant>,
    /// Объекты, которые сервер не принял (тип, хэш): пакет с ними не закроется.
    rejected: std::sync::Mutex<HashSet<String>>,
    /// Текущий размер куска (общий: связь одна на все объекты).
    chunk: std::sync::atomic::AtomicUsize,
}

impl Shared {
    fn update(&self, f: impl FnOnce(&mut Progress)) {
        let snapshot = {
            let mut p = self.progress.lock().unwrap_or_else(|e| e.into_inner());
            f(&mut p);
            p.bytes_sent = self.sent.load(Ordering::Relaxed);
            let (speed, eta) = self.rate(p.bytes_total.saturating_sub(p.bytes_sent));
            p.speed_bps = speed;
            p.eta_s = eta;
            p.clone()
        };
        let mut last = self.last_emit.lock().unwrap_or_else(|e| e.into_inner());
        let terminal = matches!(snapshot.phase, Phase::Done | Phase::Cancelled | Phase::Failed);
        if terminal || last.elapsed() >= Duration::from_millis(200) {
            *last = Instant::now();
            drop(last);
            (self.on_progress)(&snapshot);
        }
    }

    /// Скорость — скользящее среднее за 10 с; оценка до конца по ней.
    fn rate(&self, left: u64) -> (f64, Option<f64>) {
        let now = Instant::now();
        let sent = self.sent.load(Ordering::Relaxed);
        let mut w = self.window.lock().unwrap_or_else(|e| e.into_inner());
        w.push((now, sent));
        w.retain(|(t, _)| now.duration_since(*t) <= Duration::from_secs(10));
        let (t0, b0) = w[0];
        let dt = now.duration_since(t0).as_secs_f64();
        if dt < 0.5 {
            return (0.0, None);
        }
        let speed = (sent - b0) as f64 / dt;
        (speed, (speed > 0.0).then(|| left as f64 / speed))
    }

    fn error(&self, client_path: &str, message: String) {
        self.update(|p| p.errors.push(FileError { client_path: client_path.to_string(), message }));
    }

    /// Повторять запрос при сетевых ошибках, пока не отменят.
    async fn retry<T, F, Fut>(&self, what: &'static str, mut call: F) -> Result<T, ImportError>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<T, ApiError>>,
    {
        let mut delay = Duration::from_secs(1);
        loop {
            self.control.gate().await?;
            match call().await {
                Ok(v) => {
                    self.update(|p| {
                        if p.waiting.is_some() {
                            p.waiting = None;
                            p.phase = Phase::Uploading;
                        }
                    });
                    return Ok(v);
                }
                Err(e) if e.transient() => {
                    let text = trf(
                        "{what}: {error} — повтор через {s} с",
                        &[("what", &tr(what)), ("error", &e), ("s", &delay.as_secs())],
                    );
                    self.update(|p| {
                        p.waiting = Some(text);
                        p.phase = Phase::Waiting;
                    });
                    sleep_or_cancel(&self.control, delay).await?;
                    delay = (delay * 2).min(Duration::from_secs(60));
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
}

async fn sleep_or_cancel(control: &Control, d: Duration) -> Result<(), ImportError> {
    let end = Instant::now() + d;
    while Instant::now() < end {
        if control.is_cancelled() {
            return Err(ImportError::Cancelled);
        }
        tokio::time::sleep(Duration::from_millis(100).min(end - Instant::now())).await;
    }
    Ok(())
}

/// Единица порции: кадр вместе со спутниками RAW (пара не разрывается между порциями —
/// RAW ссылается на хэш своего JPEG).
fn units(files: &[SourceFile], companions: &BTreeMap<String, String>) -> Vec<Vec<SourceFile>> {
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<SourceFile>> = HashMap::new();
    for f in files {
        let key = companions.get(&f.rel).cloned().unwrap_or_else(|| f.rel.clone());
        if !groups.contains_key(&key) {
            order.push(key.clone());
        }
        groups.entry(key).or_default().push(f.clone());
    }
    order.into_iter().map(|k| groups.remove(&k).unwrap_or_default()).collect()
}

/// Импорт источника. `on_progress` зовётся не чаще 5 раз в секунду и на завершении.
pub async fn run(
    client: Client,
    state: Arc<State>,
    server_id: &str,
    spec: ImportSpec,
    control: Control,
    on_progress: impl Fn(&Progress) + Send + Sync + 'static,
) -> Result<Report, ImportError> {
    let shared = Arc::new(Shared {
        client,
        state,
        server_id: server_id.to_string(),
        spec,
        control,
        progress: std::sync::Mutex::new(Progress::new()),
        sent: AtomicU64::new(0),
        started: Instant::now(),
        window: std::sync::Mutex::new(Vec::new()),
        on_progress: Box::new(on_progress),
        last_emit: std::sync::Mutex::new(Instant::now() - Duration::from_secs(1)),
        rejected: std::sync::Mutex::new(HashSet::new()),
        chunk: std::sync::atomic::AtomicUsize::new(CHUNK),
    });
    let result = run_inner(shared.clone()).await;
    let phase = match &result {
        Ok(_) => Phase::Done,
        Err(ImportError::Cancelled) => Phase::Cancelled,
        Err(_) => Phase::Failed,
    };
    shared.update(|p| {
        p.phase = phase;
        p.waiting = match &result {
            Err(e) if !matches!(e, ImportError::Cancelled) => Some(e.to_string()),
            _ => None,
        };
    });
    let _ = shared.started;
    result
}

async fn run_inner(shared: Arc<Shared>) -> Result<Report, ImportError> {
    let spec = shared.spec.clone();
    let source = spec.source.clone();
    let all = tokio::task::spawn_blocking(move || scan::scan(&source))
        .await
        .map_err(|e| std::io::Error::other(e.to_string()))??;
    let companions = scan::raw_companions(&all);
    let known =
        if spec.everything { HashSet::new() } else { shared.state.imported_keys(&shared.server_id, &spec.volume)? };
    // пара RAW + JPEG — вместе: новая, если новый хоть один её файл
    let mut skipped = 0;
    let mut todo: Vec<Vec<SourceFile>> = Vec::new();
    for unit in units(&all, &companions) {
        if unit.iter().all(|f| known.contains(&(f.rel.clone(), f.size, f.mtime_ns))) {
            skipped += unit.len();
        } else {
            todo.push(unit);
        }
    }
    let frames = todo.iter().map(|u| u.iter().filter(|f| !companions.contains_key(&f.rel)).count()).sum();
    let total_files: usize = todo.iter().map(Vec::len).sum();
    shared.update(|p| {
        p.files = total_files;
        p.frames = frames;
        p.skipped_imported = skipped;
        p.phase = Phase::Uploading;
    });

    let mut shoot_id = spec.shoot_id.clone();
    let mut hashes: HashMap<String, String> = HashMap::new();
    let mut seen_primary: HashMap<String, String> = HashMap::new();
    let mut uploaded_objects: HashSet<String> = HashSet::new();
    let mut present_objects = 0usize;
    let mut portion: Vec<Vec<SourceFile>> = Vec::new();
    let mut portion_started = Instant::now();
    let uploads = Arc::new(Semaphore::new(PARALLEL_OBJECTS));
    let mut tasks = tokio::task::JoinSet::new();
    let mut idx = 0;
    while idx < todo.len() || !portion.is_empty() {
        // набрать порцию: до 500 файлов или 10 с хэширования
        while idx < todo.len()
            && portion.iter().map(Vec::len).sum::<usize>() < PORTION_FILES
            && (portion.is_empty() || portion_started.elapsed() < Duration::from_secs(PORTION_SECONDS))
        {
            if portion.is_empty() {
                portion_started = Instant::now();
            }
            portion.push(todo[idx].clone());
            idx += 1;
        }
        let files: Vec<SourceFile> = portion.drain(..).flatten().collect();
        if files.is_empty() {
            break;
        }
        shared.control.gate().await?;
        let hashed = hash_files(&shared, &files).await?;
        for h in &hashed {
            hashes.insert(h.file.rel.clone(), h.blake2b.clone());
        }
        let declared = scan::declare(&hashed, &companions, &hashes, &mut seen_primary, &spec.client_root, iso_mtime);
        // объявить порцию
        let shoot_ref = match &shoot_id {
            Some(id) => serde_json::json!({"id": id}),
            None => serde_json::json!({"name": spec.shoot_name}),
        };
        let body = serde_json::json!({"shoot": shoot_ref, "files": declared});
        let client = shared.client.clone();
        let batch: Batch = shared
            .retry("объявление пакета", || {
                let client = client.clone();
                let body = body.clone();
                async move { client.post::<_, BatchEnvelope>("/api/v1/batches", &body).await.map(|b| b.batch) }
            })
            .await?;
        if shoot_id.is_none() {
            shoot_id = Some(batch.shoot_id.clone());
            shared.update(|p| p.shoot_id = Some(batch.shoot_id.clone()));
        }
        record_batch(&shared, &batch)?;
        let by_object: HashMap<&str, &Declared> =
            declared.iter().filter(|d| d.role == Role::Primary).map(|d| (d.blake2b.as_str(), d)).collect();
        let mut needed = Vec::new();
        for (id, st) in &batch.objects {
            let size = st.size.unwrap_or(0);
            if st.state == "present" || uploaded_objects.contains(id) {
                present_objects += 1;
                shared.update(|p| {
                    p.objects_total += 1;
                    p.objects_done += 1;
                    p.bytes_present += size;
                });
            } else if let Some(d) = by_object.get(id.as_str()) {
                needed.push(((*d).clone(), st.offset, size));
                shared.update(|p| {
                    p.objects_total += 1;
                    p.bytes_total += size.saturating_sub(st.offset);
                });
            }
        }
        shared.update(|p| p.declared += declared.len());
        // загрузка порции идёт, пока хэшируется следующая
        let declared_files: Vec<(SourceFile, String)> =
            hashed.iter().map(|h| (h.file.clone(), h.blake2b.clone())).collect();
        let shared2 = shared.clone();
        let uploads2 = uploads.clone();
        uploaded_objects.extend(needed.iter().map(|(d, _, _)| d.blake2b.clone()));
        tasks.spawn(async move { upload_portion(shared2, uploads2, batch, needed, declared_files).await });
        // завершённые порции — без ожидания: ошибка всплывает сразу
        while let Some(done) = tasks.try_join_next() {
            done.map_err(|e| std::io::Error::other(e.to_string()))??;
        }
    }
    while let Some(done) = tasks.join_next().await {
        done.map_err(|e| std::io::Error::other(e.to_string()))??;
    }
    let p = shared.progress.lock().unwrap_or_else(|e| e.into_inner()).clone();
    Ok(Report {
        shoot_id,
        files: p.files,
        frames: p.frames,
        uploaded_bytes: shared.sent.load(Ordering::Relaxed),
        present_objects,
        skipped_imported: skipped,
        errors: p.errors,
    })
}

fn record_batch(shared: &Shared, batch: &Batch) -> Result<(), ImportError> {
    shared.state.conn().execute(
        "INSERT OR IGNORE INTO uploads (id, server_id, source, volume, shoot_id, shoot_name, state, created_at, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'running', ?7, ?7)",
        rusqlite::params![
            format!("{}:{}", shared.server_id, shared.spec.source.display()),
            shared.server_id,
            shared.spec.source.to_string_lossy(),
            shared.spec.volume,
            batch.shoot_id,
            shared.spec.shoot_name,
            state::now()
        ],
    ).map_err(state::StateError::from)?;
    shared
        .state
        .conn()
        .execute(
            "INSERT OR REPLACE INTO upload_batches (upload_id, batch_id, state) VALUES (?1, ?2, 'open')",
            rusqlite::params![format!("{}:{}", shared.server_id, shared.spec.source.display()), batch.id],
        )
        .map_err(state::StateError::from)?;
    Ok(())
}

async fn hash_files(shared: &Arc<Shared>, files: &[SourceFile]) -> Result<Vec<Hashed>, ImportError> {
    let sem = Arc::new(Semaphore::new(HASH_THREADS));
    let mut set = tokio::task::JoinSet::new();
    for (i, f) in files.iter().cloned().enumerate() {
        let permit = sem.clone().acquire_owned().await.map_err(|e| std::io::Error::other(e.to_string()))?;
        let shared = shared.clone();
        set.spawn_blocking(move || {
            let _permit = permit;
            if shared.control.is_cancelled() {
                return Err(ImportError::Cancelled);
            }
            let spec = &shared.spec;
            let key = if spec.volume.is_empty() {
                scan::absolute(&spec.source, &f.rel).to_string_lossy().into_owned()
            } else {
                f.rel.clone()
            };
            let cached = shared.state.cached_hash(&spec.volume, &key, f.size, f.mtime_ns)?;
            let blake2b = match cached {
                Some(h) => h,
                None => {
                    let (h, n) = hash::hash_file(&scan::absolute(&spec.source, &f.rel))?;
                    if n != f.size {
                        return Err(ImportError::Io(std::io::Error::other(trf(
                            "{path} изменился во время чтения",
                            &[("path", &f.rel)],
                        ))));
                    }
                    shared.state.store_hash(&spec.volume, &key, f.size, f.mtime_ns, &h)?;
                    h
                }
            };
            shared.update(|p| p.hashed += 1);
            Ok((i, Hashed { file: f, blake2b }))
        });
    }
    let mut out: Vec<Option<Hashed>> = vec![None; files.len()];
    while let Some(r) = set.join_next().await {
        let (i, h) = r.map_err(|e| std::io::Error::other(e.to_string()))??;
        out[i] = Some(h);
    }
    Ok(out.into_iter().flatten().collect())
}

async fn upload_portion(
    shared: Arc<Shared>,
    sem: Arc<Semaphore>,
    batch: Batch,
    needed: Vec<(Declared, u64, u64)>,
    files: Vec<(SourceFile, String)>,
) -> Result<(), ImportError> {
    let failed_paths = Arc::new(Mutex::new(HashSet::new()));
    let mut set = tokio::task::JoinSet::new();
    for (decl, offset, size) in needed {
        let permit = sem.clone().acquire_owned().await.map_err(|e| std::io::Error::other(e.to_string()))?;
        let shared = shared.clone();
        let failed = failed_paths.clone();
        set.spawn(async move {
            let _permit = permit;
            match upload_object(&shared, &decl, offset, size).await {
                Ok(()) => {
                    shared.update(|p| p.objects_done += 1);
                    Ok(())
                }
                Err(ImportError::Api(e)) if !e.transient() && e.status() != Some(401) => {
                    shared.error(&decl.client_path, e.to_string());
                    failed.lock().await.insert(decl.client_path.clone());
                    shared.rejected.lock().unwrap_or_else(|e| e.into_inner()).insert(decl.blake2b.clone());
                    Ok(())
                }
                Err(e) => Err(e),
            }
        });
    }
    while let Some(r) = set.join_next().await {
        r.map_err(|e| std::io::Error::other(e.to_string()))??;
    }
    // закрыть порцию: сервер говорит, чего не хватает (например, объект другой порции
    // ещё грузится) — подождать и повторить
    let client = shared.client.clone();
    let path = format!("/api/v1/batches/{}/commit", batch.id);
    let committed = loop {
        match shared
            .retry("закрытие пакета", || {
                let client = client.clone();
                let path = path.clone();
                async move { client.post::<_, BatchEnvelope>(&path, &serde_json::json!({})).await.map(|b| b.batch) }
            })
            .await
        {
            Ok(b) => break b,
            Err(ImportError::Api(ApiError::Status { status: 409, .. })) => {
                // не хватает объекта: наш или другой порции не принят — пакет не закроется
                // (причина уже в отчёте); иначе его ещё грузит другая порция — подождать
                let rejected = shared.rejected.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if !failed_paths.lock().await.is_empty() || batch.objects.keys().any(|o| rejected.contains(o)) {
                    return Ok(());
                }
                sleep_or_cancel(&shared.control, Duration::from_secs(2)).await?;
            }
            Err(e) => return Err(e),
        }
    };
    for f in &committed.failed {
        shared.error(&f.client_path, trf("сервер не смог прочитать файл: {error}", &[("error", &f.error)]));
    }
    let failed = failed_paths.lock().await;
    let rows: Vec<(String, u64, i64, String)> = files
        .iter()
        .filter(|(f, _)| {
            !failed.contains(&format!("{}/{}", shared.spec.client_root, f.rel)) && !failed.contains(&f.rel)
        })
        .map(|(f, h)| (f.rel.clone(), f.size, f.mtime_ns, h.clone()))
        .collect();
    shared.state.mark_imported(&shared.server_id, &shared.spec.volume, &rows, &committed.shoot_id)?;
    shared
        .state
        .conn()
        .execute("UPDATE upload_batches SET state = 'committed' WHERE batch_id = ?1", [&committed.id])
        .map_err(state::StateError::from)?;
    Ok(())
}

async fn upload_object(shared: &Arc<Shared>, decl: &Declared, mut offset: u64, size: u64) -> Result<(), ImportError> {
    let rel = decl
        .client_path
        .strip_prefix(&format!("{}/", shared.spec.client_root))
        .unwrap_or(&decl.client_path)
        .to_string();
    let path = scan::absolute(&shared.spec.source, &rel);
    let mut delay = Duration::from_millis(500);
    loop {
        shared.control.gate().await?;
        if offset >= size && size > 0 {
            return Ok(());
        }
        let chunk = shared.chunk.load(Ordering::Relaxed);
        let len = (size - offset).min(chunk as u64) as usize;
        let data = read_at(&path, offset, len).await?;
        match shared.client.put_chunk(&decl.blake2b, offset, size, data).await {
            Ok(accepted) => {
                shared.sent.fetch_add(accepted.saturating_sub(offset), Ordering::Relaxed);
                offset = accepted;
                delay = Duration::from_millis(500);
                update_chunk(&shared.chunk, |c| (c * 2).min(CHUNK));
                shared.update(|p| {
                    if p.waiting.is_some() {
                        p.waiting = None;
                        p.phase = Phase::Uploading;
                    }
                });
                if offset >= size {
                    return Ok(());
                }
            }
            // сервер принял другое число байт (обрыв посреди куска): продолжить с его места
            Err(ApiError::Status { status: 409, upload_offset: Some(at), .. }) => {
                if at > offset {
                    shared.sent.fetch_add(at - offset, Ordering::Relaxed);
                }
                offset = at;
            }
            // этот же объект сейчас принимается в другом соединении — подождать
            Err(ApiError::Status { status: 409, retry_after, .. }) => {
                sleep_or_cancel(&shared.control, Duration::from_secs(retry_after.unwrap_or(2))).await?;
                let st = shared.retry("состояние объекта", || shared.client.object_status(&decl.blake2b)).await?;
                if st.state == "present" {
                    return Ok(());
                }
                offset = st.offset;
            }
            Err(ApiError::Status { status: 507, message, .. }) => {
                // нет места на сервере: встать с причиной, «продолжить» — после очистки
                shared.update(|p| {
                    p.waiting = Some(trf("на сервере нет места: {message}", &[("message", &message)]));
                    p.phase = Phase::Paused;
                });
                shared.control.pause();
            }
            Err(e) if e.transient() => {
                update_chunk(&shared.chunk, |c| (c / 4).max(MIN_CHUNK));
                let text = trf(
                    "загрузка: {error} — повтор через {s} с",
                    &[("error", &e), ("s", &format!("{:.1}", delay.as_secs_f64()))],
                );
                shared.update(|p| {
                    p.waiting = Some(text);
                    p.phase = Phase::Waiting;
                });
                sleep_or_cancel(&shared.control, delay).await?;
                delay = (delay * 2).min(Duration::from_secs(60));
                // где сервер остановился — по HEAD, а не по своей памяти
                if let Ok(st) = shared.client.object_status(&decl.blake2b).await {
                    if st.state == "present" {
                        return Ok(());
                    }
                    if st.offset < offset {
                        shared.sent.fetch_sub(offset - st.offset, Ordering::Relaxed);
                    }
                    offset = st.offset;
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
}

/// Новый размер куска (общий на все объекты: связь одна). Свой цикл, а не `fetch_update`: в
/// Rust 1.99 он устарел (теперь `try_update`), а `try_update` нет в 1.95 — rust-version проекта.
fn update_chunk(chunk: &std::sync::atomic::AtomicUsize, f: impl Fn(usize) -> usize) {
    let mut current = chunk.load(Ordering::Relaxed);
    while let Err(seen) = chunk.compare_exchange_weak(current, f(current), Ordering::Relaxed, Ordering::Relaxed) {
        current = seen;
    }
}

async fn read_at(path: &Path, offset: u64, len: usize) -> Result<Vec<u8>, ImportError> {
    let mut f = tokio::fs::File::open(path).await?;
    f.seek(SeekFrom::Start(offset)).await?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).await?;
    Ok(buf)
}

/// После перезапуска приложения: незакрытые пакеты этого устройства на сервере — те, где
/// всё на месте, закрываются, прочие бросаются (принятое сервером остаётся и при новом
/// импорте будет `present` — ни байта заново).
pub async fn settle_open_batches(client: &Client) -> Result<(usize, usize), ApiError> {
    #[derive(Deserialize)]
    struct Batches {
        batches: Vec<Batch>,
    }
    let open: Batches = client.get("/api/v1/batches?state=open").await?;
    let (mut committed, mut dropped) = (0, 0);
    for b in open.batches {
        if b.objects.values().all(|o| o.state == "present") {
            client
                .post::<_, serde_json::Value>(&format!("/api/v1/batches/{}/commit", b.id), &serde_json::json!({}))
                .await?;
            committed += 1;
        } else {
            client.delete::<serde_json::Value>(&format!("/api/v1/batches/{}", b.id)).await?;
            dropped += 1;
        }
    }
    Ok((committed, dropped))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_keep_raw_pairs_together() {
        let f = |r: &str| SourceFile { rel: r.into(), size: 1, mtime_ns: 0 };
        let files = vec![f("a/1.CR3"), f("a/1.JPG"), f("a/2.JPG"), f("b/3.NEF")];
        let comp = scan::raw_companions(&files);
        let u: Vec<Vec<String>> =
            units(&files, &comp).into_iter().map(|u| u.into_iter().map(|f| f.rel).collect()).collect();
        assert_eq!(
            u,
            vec![vec!["a/1.CR3".to_string(), "a/1.JPG".into()], vec!["a/2.JPG".into()], vec!["b/3.NEF".into()]]
        );
    }

    #[test]
    fn mtime_is_iso_with_offset() {
        let s = iso_mtime(1_760_000_000_123_000_000).unwrap();
        assert!(
            s.starts_with("2025-10-") && (s.ends_with('Z') || s.contains('+') || s.rfind('-').unwrap() > 10),
            "{s}"
        );
        assert!(s.contains(".123"));
    }

    #[tokio::test]
    async fn control_pause_resume_cancel() {
        let c = Control::default();
        c.pause();
        let c2 = c.clone();
        let waiter = tokio::spawn(async move { c2.gate().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!waiter.is_finished());
        c.resume();
        assert!(waiter.await.unwrap().is_ok());
        c.cancel();
        assert!(matches!(c.gate().await, Err(ImportError::Cancelled)));
    }
}
