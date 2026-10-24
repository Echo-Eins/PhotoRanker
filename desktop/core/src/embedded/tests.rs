use std::ffi::OsStr;

use super::*;

/// Python проекта (.venv рядом с исходниками): обёртка-сценарий на месте `runtime/python/python`
/// (символическая ссылка не годится — venv узнаётся по пути запуска).
#[cfg(unix)]
fn repo_python() -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.venv/bin/python");
    p.is_file().then(|| std::path::absolute(&p).unwrap())
}

/// Среда сервера с заглушкой интерпретатора там, где его ищет `Spec::python()` (в Windows —
/// `python.exe`). Сценарий исполняется только в Unix (`/bin/sh`); в Windows заглушка — просто
/// файл: проверки описи (`verify`) запуска не требуют.
fn runtime_with(root: &Path, script: &str) -> Spec {
    let runtime = root.join("runtime");
    let python = runtime.join("python");
    fs::create_dir_all(&python).unwrap();
    fs::create_dir_all(runtime.join("models")).unwrap();
    fs::write(runtime.join("manifest.json"), "{}").unwrap();
    fs::create_dir_all(python.join("Lib/site-packages/onnxruntime")).unwrap();
    fs::create_dir_all(runtime.join("app/photoranker")).unwrap();
    fs::write(runtime.join("app/photoranker/__init__.py"), "").unwrap();
    let spec = Spec { runtime, data: root.join("data"), components: root.join("components") };
    let exe = spec.python();
    fs::write(&exe, format!("#!/bin/sh\n{script}\n")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
    }
    spec
}

fn env_of(c: &Command) -> Vec<(String, Option<String>)> {
    c.get_envs().map(|(k, v)| (k.to_string_lossy().into_owned(), v.map(|v| v.to_string_lossy().into_owned()))).collect()
}

#[test]
fn command_and_environment() {
    let tmp = tempfile::tempdir().unwrap();
    let spec = runtime_with(tmp.path(), "exit 0");
    assert!(spec.present());
    let c = spec.command(9001);
    let args: Vec<&OsStr> = c.get_args().collect();
    let text: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    assert_eq!(&text[..3], ["-m", "photoranker.cli", "--library"]);
    assert!(text.contains(&"--stop-on-stdin-eof".to_string()) && text.contains(&"9001".to_string()));
    assert_eq!(text[text.iter().position(|a| a == "--data").unwrap() + 1], spec.data.to_string_lossy());
    let env = env_of(&c);
    let get = |k: &str| env.iter().find(|(n, _)| n == k).and_then(|(_, v)| v.clone());
    assert_eq!(get("PHOTORANKER_MODELS_DIR"), Some(spec.runtime.join("models").to_string_lossy().into()));
    assert_eq!(get("PHOTORANKER_EMBEDDED").as_deref(), Some("1"));
    // компонентов нет — сервер их не ждёт
    assert!(get("PHOTORANKER_MODELS_PYTHON").is_none() && get("PHOTORANKER_TORCH_PYTHON").is_none());
    // чужие PYTHONPATH/PYTHONHOME не доходят до встроенного Python
    assert!(env.iter().any(|(k, v)| k == "PYTHONPATH" && v.is_none()));

    // компоненты стоят и проверены — их Python в окружении сервера
    let layout = spec.layout();
    for id in [CUDA, OSEDIFF] {
        let python = layout.python(id);
        fs::create_dir_all(python.parent().unwrap()).unwrap();
        fs::write(&python, "").unwrap();
        let c = components::Installed {
            id: id.into(),
            version: "1".into(),
            installed_at: "now".into(),
            bytes: 1,
            verified: Some(true),
            detail: None,
        };
        fs::write(layout.dir(id).join("component.json"), serde_json::to_string(&c).unwrap()).unwrap();
    }
    let env = env_of(&spec.command(9001));
    let get = |k: &str| env.iter().find(|(n, _)| n == k).and_then(|(_, v)| v.clone());
    assert_eq!(get("PHOTORANKER_MODELS_PYTHON"), Some(layout.python(CUDA).to_string_lossy().into()));
    assert_eq!(get("PHOTORANKER_TORCH_PYTHON"), Some(layout.python(OSEDIFF).to_string_lossy().into()));
    assert_eq!(get("PHOTORANKER_TORCH_MODELS_DIR"), Some(layout.osediff_models().to_string_lossy().into()));
    // забракованный проверкой CUDA — не используется (DirectML)
    components::record_check(&layout, CUDA, false, Some("драйвер".into())).unwrap();
    assert!(!env_of(&spec.command(9001)).iter().any(|(k, _)| k == "PHOTORANKER_MODELS_PYTHON"));
}

#[test]
fn port_falls_back_when_the_usual_one_is_taken() {
    let busy = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().port();
    let picked = pick_port(port).unwrap();
    assert!(picked != port && picked != 0);
    drop(busy);
    assert_ne!(pick_port(0).unwrap(), 0, "«любой» — настоящий номер порта");
}

#[cfg(unix)]
// заглушка-сценарий /bin/sh; в Windows интерпретатор — только настоящий .exe
#[tokio::test]
async fn a_server_that_dies_reports_its_log() {
    let tmp = tempfile::tempdir().unwrap();
    let spec = runtime_with(tmp.path(), "echo 'нет модуля photoranker' >&2; exit 3");
    let mut server = start(&spec, pick_port(0).unwrap()).unwrap();
    let err = wait_ready(&mut server, Duration::from_secs(20)).await.unwrap_err();
    assert!(err.to_string().contains("нет модуля photoranker"), "{err}");
}

// обёртка-сценарий вокруг Python проекта; остановку закрытием stdin в Windows проверяет
// tests/test_server_jobs.py::test_server_stops_when_its_stdin_closes
#[cfg(unix)]
#[tokio::test]
async fn real_server_starts_and_stops_gracefully_by_closing_stdin() {
    let Some(python) = repo_python() else {
        eprintln!("нет .venv проекта — пропуск");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let spec = runtime_with(tmp.path(), &format!("exec '{}' \"$@\"", python.display()));
    let port = pick_port(0).unwrap();
    let mut server = start(&spec, port).unwrap();
    wait_ready(&mut server, Duration::from_secs(60)).await.unwrap();
    crate::client::install_crypto();
    let http = reqwest::Client::builder().no_proxy().build().unwrap();
    let health: serde_json::Value =
        http.get(format!("{}/api/v1/health", server.url())).send().await.unwrap().json().await.unwrap();
    assert!(health.is_object(), "{health}");
    assert!(spec.data.join("library.db").is_file());
    let started = Instant::now();
    assert!(server.stop(Duration::from_secs(30)), "остановился сам, а не снят");
    assert!(started.elapsed() < Duration::from_secs(30));
    let log = fs::read_to_string(spec.data.join("logs").join("server.log")).unwrap();
    assert!(log.contains("stdin закрыт") && log.contains("сервер остановлен"), "{log}");
}

#[test]
fn a_truncated_install_is_reported_not_silently_ignored() {
    let tmp = tempfile::tempdir().unwrap();
    let spec = runtime_with(tmp.path(), "exit 0");
    fs::write(spec.runtime.join("manifest.json"), r#"{"models": [{"name": "yolo26m-seg-fp16.onnx"}]}"#).unwrap();
    // модели нет — установка оборвалась
    let err = spec.verify().unwrap_err();
    assert!(err.contains("неполная") && err.contains("yolo26m-seg-fp16.onnx"), "{err}");
    fs::write(spec.runtime.join("models/yolo26m-seg-fp16.onnx"), "").unwrap();
    assert!(spec.verify().is_ok());
    // нет Python — тоже неполная, а сборка по-прежнему самостоятельная (опись на месте)
    fs::remove_file(spec.python()).unwrap();
    assert!(spec.present() && spec.verify().unwrap_err().contains("python"));
}
