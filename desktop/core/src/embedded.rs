//! Встроенный сервер самостоятельной сборки (docs/DESKTOP.md, раздел 14): приложение для
//! Windows несёт среду сервера (`runtime`: Python, пакеты, модели) и поднимает его само — на
//! 127.0.0.1, со своим каталогом данных; окно подключается к нему как к «этому компьютеру».
//!
//! Остановка — закрытием stdin (`serve --stop-on-stdin-eof`): в Windows нет SIGTERM, а сервер
//! дописывает текущий кадр и возвращает задание в очередь. Не остановился за отведённое время —
//! снимается вместе с процессами анализа. В Windows процесс сервера — в объекте задания
//! (Job Object) с «убить при закрытии»: упавшее приложение не оставляет сервера, его процесса
//! моделей и рабочих процессов, держащих видеопамять.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::{Duration, Instant};

use crate::components::{self, CUDA, Layout, OSEDIFF};
use crate::lang::trf;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("{}", trf("сервер не запустился: {e}", &[("e", .0)]))]
    Exited(String),
    #[error("{}", trf("сервер не ответил за {s} с", &[("s", .0)]))]
    Timeout(u64),
}

pub type Result<T> = std::result::Result<T, Error>;

pub const PREFERRED_PORT: u16 = 8766;

/// Что и где запускать.
#[derive(Clone, Debug)]
pub struct Spec {
    /// Среда сервера из установки: `python/`, `app/`, `models/`, `geo/`.
    pub runtime: PathBuf,
    /// Каталог данных сервера (каталог, хранилище, журналы).
    pub data: PathBuf,
    /// Каталог компонентов (CUDA, OSEDiff).
    pub components: PathBuf,
}

impl Spec {
    pub fn python(&self) -> PathBuf {
        self.runtime.join("python").join(if cfg!(windows) { "python.exe" } else { "python" })
    }

    pub fn layout(&self) -> Layout {
        Layout::new(&self.runtime, &self.components)
    }

    pub fn log(&self) -> PathBuf {
        self.data.join("logs").join("embedded.log")
    }

    /// Самостоятельная ли это сборка (в установке есть опись среды сервера).
    pub fn present(&self) -> bool {
        self.runtime.join("manifest.json").is_file()
    }

    /// Цела ли среда: Python, пакеты приложения, ONNX Runtime и модели из описи. Оборванная
    /// установка (в тихом режиме NSIS не проверяет место и при ошибке записи просто
    /// останавливается) — понятная причина, а не «сервер не запустился».
    pub fn verify(&self) -> std::result::Result<(), String> {
        let manifest: serde_json::Value = fs::read_to_string(self.runtime.join("manifest.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        let mut need = vec![
            self.python(),
            self.runtime.join("app").join("photoranker").join("__init__.py"),
            self.runtime.join("python").join("Lib").join("site-packages").join("onnxruntime"),
        ];
        for m in manifest["models"].as_array().into_iter().flatten() {
            if let Some(name) = m["name"].as_str() {
                need.push(self.runtime.join("models").join(name));
            }
        }
        match need.iter().find(|p| !p.exists()) {
            None => Ok(()),
            Some(missing) => Err(trf(
                "установка неполная: нет {path}. Переустановите PhotoRanker и проверьте, хватает ли места на диске (программе нужно около 3 ГБ)",
                &[("path", &missing.display())],
            )),
        }
    }

    /// Команда запуска на порту port: аргументы и окружение (без запуска — проверяемо).
    pub fn command(&self, port: u16) -> Command {
        let mut c = Command::new(self.python());
        c.arg("-m")
            .arg("photoranker.cli")
            .arg("--library")
            .arg(self.data.join("library.db"))
            .arg("serve")
            .arg("--data")
            .arg(&self.data)
            .arg("--port")
            .arg(port.to_string())
            .arg("--no-browser")
            .arg("--stop-on-stdin-eof");
        for (k, v) in self.env() {
            c.env(k, v);
        }
        for k in ["PYTHONHOME", "PYTHONPATH", "PHOTORANKER_DATA"] {
            c.env_remove(k);
        }
        c.current_dir(&self.data);
        c
    }

    /// Окружение сервера: модели и справочник мест установки, компоненты, если стоят и
    /// проверка их не забраковала.
    pub fn env(&self) -> Vec<(String, PathBuf)> {
        let layout = self.layout();
        let mut env = vec![
            ("PHOTORANKER_MODELS_DIR".into(), self.runtime.join("models")),
            ("PHOTORANKER_GEO_DIR".into(), self.runtime.join("geo")),
            ("PHOTORANKER_EMBEDDED".into(), PathBuf::from("1")),
            ("PYTHONUTF8".into(), PathBuf::from("1")),
            ("PYTHONIOENCODING".into(), PathBuf::from("utf-8")),
        ];
        if layout.usable(CUDA) {
            env.push(("PHOTORANKER_MODELS_PYTHON".into(), layout.python(CUDA)));
        }
        if layout.usable(OSEDIFF) {
            env.push(("PHOTORANKER_TORCH_PYTHON".into(), layout.python(OSEDIFF)));
            env.push(("PHOTORANKER_TORCH_MODELS_DIR".into(), layout.osediff_models()));
        }
        env
    }
}

/// Порт: обычный 8766, если свободен (адрес как у сервера, запущенного руками), иначе любой.
pub fn pick_port(preferred: u16) -> Result<u16> {
    let listener = match TcpListener::bind(("127.0.0.1", preferred)) {
        Ok(l) => l,
        Err(_) => TcpListener::bind(("127.0.0.1", 0))?,
    };
    Ok(listener.local_addr()?.port()) // фактический: 0 — «любой свободный»
}

/// Запущенный сервер.
pub struct Server {
    child: Child,
    stdin: Option<ChildStdin>,
    pub port: u16,
    log: PathBuf,
    log_start: u64,
    #[cfg(windows)]
    _job: Option<job::Job>,
}

impl Server {
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Жив ли процесс; нет — код выхода.
    pub fn exited(&mut self) -> Option<String> {
        match self.child.try_wait() {
            Ok(Some(status)) => Some(status.to_string()),
            Ok(None) => None,
            Err(e) => Some(e.to_string()),
        }
    }

    /// Хвост журнала этого запуска — в сообщения об ошибках.
    pub fn log_tail(&self, lines: usize) -> String {
        tail(&self.log, self.log_start, lines)
    }

    /// Плавная остановка: stdin закрывается, сервер дописывает кадр и выходит; не успел за
    /// grace — снимается (с процессами анализа). true — остановился сам.
    pub fn stop(mut self, grace: Duration) -> bool {
        drop(self.stdin.take());
        let started = Instant::now();
        while started.elapsed() < grace {
            if let Ok(Some(_)) = self.child.try_wait() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        false // объект задания (Windows) снимет и процессы анализа при закрытии
    }
}

/// Запустить сервер; готовность — `wait_ready`.
pub fn start(spec: &Spec, port: u16) -> Result<Server> {
    fs::create_dir_all(spec.data.join("logs"))?;
    let log = spec.log();
    let mut file = OpenOptions::new().create(true).append(true).open(&log)?;
    let log_start = file.seek(SeekFrom::End(0))?;
    // журнал не растёт бесконечно: больше 8 МБ — начать заново (прошлый — .1)
    let (file, log_start) = if log_start > 8 << 20 {
        drop(file);
        let _ = fs::rename(&log, log.with_extension("log.1"));
        (File::create(&log)?, 0)
    } else {
        (file, log_start)
    };
    let mut command = spec.command(port);
    command.stdin(Stdio::piped()).stdout(Stdio::from(file.try_clone()?)).stderr(Stdio::from(file));
    components::hide_console(&mut command);
    let mut child = command.spawn()?;
    #[cfg(windows)]
    let job = job::Job::kill_on_close().and_then(|j| j.assign(&child).map(|()| j)).ok();
    let stdin = child.stdin.take();
    Ok(Server {
        child,
        stdin,
        port,
        log,
        log_start,
        #[cfg(windows)]
        _job: job,
    })
}

/// Ждать, пока сервер ответит на `/api/v1/health`; вышел раньше — ошибка с хвостом журнала.
pub async fn wait_ready(server: &mut Server, timeout: Duration) -> Result<()> {
    crate::client::install_crypto();
    let http = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(|e| Error::Exited(e.to_string()))?;
    let url = format!("{}/api/v1/health", server.url());
    let started = Instant::now();
    loop {
        if let Some(code) = server.exited() {
            return Err(Error::Exited(format!("{code}\n{}", server.log_tail(20))));
        }
        if let Ok(r) = http.get(&url).send().await
            && r.status().is_success()
        {
            return Ok(());
        }
        if started.elapsed() > timeout {
            return Err(Error::Timeout(timeout.as_secs()));
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

fn tail(path: &Path, from: u64, lines: usize) -> String {
    let mut text = String::new();
    if let Ok(mut f) = File::open(path) {
        let _ = f.seek(SeekFrom::Start(from));
        let _ = f.read_to_string(&mut text);
    }
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

#[cfg(windows)]
mod job {
    //! Объект задания Windows: процессы в нём завершаются, когда закрыт последний дескриптор
    //! (приложение вышло или упало).
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
    };

    pub struct Job(HANDLE);

    // дескриптор объекта ядра — можно передавать между потоками
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    impl Job {
        pub fn kill_on_close() -> std::io::Result<Self> {
            let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if handle.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let job = Job(handle);
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = unsafe {
                SetInformationJobObject(
                    job.0,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const _,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(job)
        }

        pub fn assign(&self, child: &Child) -> std::io::Result<()> {
            let ok = unsafe { AssignProcessToJobObject(self.0, child.as_raw_handle() as HANDLE) };
            if ok == 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) };
        }
    }
}

#[cfg(test)]
mod tests;
