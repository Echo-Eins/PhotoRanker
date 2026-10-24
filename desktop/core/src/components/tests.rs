use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write as _};
use std::net::TcpListener;
use std::sync::Mutex;

use zip::write::SimpleFileOptions;

use super::*;

/// HTTP/1.1 на 127.0.0.1 с поддержкой Range; `drop_after` — оборвать первый ответ на этом байте
/// (обрыв посреди загрузки).
struct Files {
    url: String,
    hits: Arc<Mutex<Vec<String>>>,
}

fn serve(files: HashMap<String, Vec<u8>>, drop_after: Option<usize>, range: bool) -> Files {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let hits = Arc::new(Mutex::new(Vec::new()));
    let seen = hits.clone();
    std::thread::spawn(move || {
        let mut dropped = false;
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut first = String::new();
            if reader.read_line(&mut first).is_err() {
                continue;
            }
            let path = first.split_whitespace().nth(1).unwrap_or("/").to_string();
            let mut from = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=")
                    && range
                {
                    from = v.trim().trim_end_matches('-').parse().unwrap_or(0);
                }
            }
            seen.lock().unwrap().push(format!("{path} {from}"));
            let Some(body) = files.get(&path) else {
                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                continue;
            };
            let part = &body[from.min(body.len())..];
            let head = if from > 0 {
                format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {from}-{}/{}\r\nConnection: close\r\n\r\n",
                    part.len(),
                    body.len() - 1,
                    body.len()
                )
            } else {
                format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", part.len())
            };
            let _ = stream.write_all(head.as_bytes());
            match drop_after {
                Some(n) if !dropped && n < part.len() => {
                    dropped = true;
                    let _ = stream.write_all(&part[..n]);
                    let _ = stream.flush();
                    let _ = stream.shutdown(std::net::Shutdown::Both); // обрыв
                }
                _ => {
                    let _ = stream.write_all(part);
                }
            }
        }
    });
    Files { url, hits }
}

fn digest(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn http() -> reqwest::Client {
    crate::client::install_crypto();
    reqwest::Client::builder().build().unwrap()
}

fn wheel_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = std::io::Cursor::new(Vec::new());
    {
        let mut z = zip::ZipWriter::new(&mut out);
        for (name, data) in entries {
            z.start_file(*name, SimpleFileOptions::default()).unwrap();
            z.write_all(data).unwrap();
        }
        z.finish().unwrap();
    }
    out.into_inner()
}

#[test]
fn unsafe_archive_paths_are_rejected() {
    for bad in ["../evil.dll", "/etc/passwd", "a/../../b", "C:\\Windows\\x.dll", "a\\..\\b", "", "."] {
        assert!(safe_relative(bad).is_none(), "{bad}");
    }
    assert_eq!(safe_relative("pkg/sub/m.py"), Some(PathBuf::from("pkg/sub/m.py")));
    assert_eq!(safe_relative("./pkg/m.py"), Some(PathBuf::from("pkg/m.py")));
}

#[test]
fn wheel_data_goes_to_site_packages_root_and_scripts_are_skipped() {
    let tmp = tempfile::tempdir().unwrap();
    let wheel = tmp.path().join("pkg-1.0-py3-none-win_amd64.whl");
    fs::write(
        &wheel,
        wheel_bytes(&[
            ("pkg/__init__.py", b"x = 1\n"),
            ("pkg-1.0.data/platlib/pkg_native.pyd", b"MZ"),
            ("pkg-1.0.data/scripts/run.exe", b"MZ"),
            ("pkg-1.0.dist-info/RECORD", b""),
        ]),
    )
    .unwrap();
    let site = tmp.path().join("site");
    unpack_wheel(&wheel, &site).unwrap();
    assert_eq!(fs::read(site.join("pkg/__init__.py")).unwrap(), b"x = 1\n");
    assert!(site.join("pkg_native.pyd").is_file());
    assert!(!site.join("run.exe").exists() && !site.join("pkg-1.0.data").exists());
    assert!(site.join("pkg-1.0.dist-info/RECORD").is_file());

    let evil = tmp.path().join("evil.whl");
    fs::write(&evil, wheel_bytes(&[("../outside.py", b"boom")])).unwrap();
    assert!(matches!(unpack_wheel(&evil, &site), Err(Error::Pack(_))));
    assert!(!tmp.path().join("outside.py").exists());
}

#[tokio::test]
async fn download_resumes_after_a_drop_and_checks_the_digest() {
    let body: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
    let files = serve(HashMap::from([("/w/pkg-1.whl".to_string(), body.clone())]), Some(100_000), true);
    let tmp = tempfile::tempdir().unwrap();
    let wheel = Wheel {
        name: "pkg".into(),
        version: "1".into(),
        url: format!("{}/w/pkg-1.whl", files.url),
        sha256: digest(&body),
        size: body.len() as u64,
    };
    let mut last = 0;
    let path = download(&http(), &wheel, tmp.path(), &AtomicBool::new(false), |n| last = n).await.unwrap();
    assert_eq!(fs::read(&path).unwrap(), body);
    assert_eq!(last, body.len() as u64);
    // второй запрос продолжил с места обрыва, а не с нуля
    let hits = files.hits.lock().unwrap().clone();
    assert_eq!(hits.len(), 2, "{hits:?}");
    assert!(hits[1].ends_with(" 100000"), "{hits:?}");
    // уже скачанное и верное — без сети
    download(&http(), &wheel, tmp.path(), &AtomicBool::new(false), |_| {}).await.unwrap();
    assert_eq!(files.hits.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn download_with_a_wrong_digest_leaves_nothing() {
    let body = b"payload".to_vec();
    let files = serve(HashMap::from([("/w/x.whl".to_string(), body)]), None, true);
    let tmp = tempfile::tempdir().unwrap();
    let wheel = Wheel {
        name: "x".into(),
        version: "1".into(),
        url: format!("{}/w/x.whl", files.url),
        sha256: digest(b"something else"),
        size: 7,
    };
    let err = download(&http(), &wheel, tmp.path(), &AtomicBool::new(false), |_| {}).await.unwrap_err();
    assert!(matches!(err, Error::Digest(_)), "{err}");
    assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 0);
}

#[tokio::test]
async fn download_restarts_when_the_server_ignores_range() {
    let body: Vec<u8> = (0..50_000u32).map(|i| (i % 7) as u8).collect();
    let files = serve(HashMap::from([("/w/y.whl".to_string(), body.clone())]), Some(10_000), false);
    let tmp = tempfile::tempdir().unwrap();
    let wheel = Wheel {
        name: "y".into(),
        version: "1".into(),
        url: format!("{}/w/y.whl", files.url),
        sha256: digest(&body),
        size: body.len() as u64,
    };
    let path = download(&http(), &wheel, tmp.path(), &AtomicBool::new(false), |_| {}).await.unwrap();
    assert_eq!(fs::read(path).unwrap(), body); // 200 вместо 206 — файл заново, не дописан
}

/// Каталог «установки»: встроенный Python (файлы-заглушки) и components.json.
fn fake_runtime(root: &Path, wheels: &[Wheel]) -> Layout {
    let runtime = root.join("runtime");
    let python = runtime.join("python");
    fs::create_dir_all(python.join("Lib/site-packages")).unwrap();
    for f in ["python.exe", "python", "python314.dll", "vcruntime140.dll", "python314.zip", "_ssl.pyd"] {
        fs::write(python.join(f), f).unwrap();
    }
    fs::write(python.join("python314._pth"), "python314.zip\n.\nLib\\site-packages\n").unwrap();
    fs::create_dir_all(runtime.join("app")).unwrap();
    let catalog = serde_json::json!({ "cuda": { "wheels": wheels } });
    fs::write(runtime.join("components.json"), catalog.to_string()).unwrap();
    Layout::new(runtime, root.join("components"))
}

#[tokio::test]
async fn cuda_component_is_installed_whole_with_its_own_python_first_in_sys_path() {
    let ort = wheel_bytes(&[("onnxruntime/__init__.py", b"# gpu\n"), ("onnxruntime/capi/x.pyd", b"MZ")]);
    let nv = wheel_bytes(&[("nvidia/cudnn/bin/cudnn64_9.dll", b"MZ")]);
    let files =
        serve(HashMap::from([("/ort.whl".to_string(), ort.clone()), ("/nv.whl".to_string(), nv.clone())]), None, true);
    let tmp = tempfile::tempdir().unwrap();
    let wheels = vec![
        Wheel {
            name: "onnxruntime-gpu".into(),
            version: "1.31.0".into(),
            url: format!("{}/ort.whl", files.url),
            sha256: digest(&ort),
            size: ort.len() as u64,
        },
        Wheel {
            name: "nvidia-cudnn-cu13".into(),
            version: "9".into(),
            url: format!("{}/nv.whl", files.url),
            sha256: digest(&nv),
            size: nv.len() as u64,
        },
    ];
    let layout = fake_runtime(tmp.path(), &wheels);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s = seen.clone();
    let installed =
        install_cuda(&layout, Arc::new(AtomicBool::new(false)), move |p| s.lock().unwrap().push(p)).await.unwrap();
    assert_eq!(installed.version, "1.31.0");
    assert_eq!(layout.installed(CUDA), Some(installed));
    let dir = layout.dir(CUDA);
    assert!(dir.join("site-packages/onnxruntime/__init__.py").is_file());
    assert!(dir.join("site-packages/nvidia/cudnn/bin/cudnn64_9.dll").is_file());
    assert!(dir.join("python/python314.dll").is_file() && dir.join("python/_ssl.pyd").is_file());
    let pth = fs::read_to_string(dir.join("python/python314._pth")).unwrap();
    let lines: Vec<&str> = pth.lines().collect();
    // своё site-packages — раньше основного: onnxruntime-gpu заслоняет directml
    let own = lines.iter().position(|l| l.ends_with("site-packages") && l.contains("cuda")).unwrap();
    let base = lines.iter().position(|l| l.contains("runtime") && l.ends_with("site-packages")).unwrap();
    assert!(own < base, "{pth}");
    assert!(lines.iter().any(|l| l.ends_with("app")) && lines.last() == Some(&"import site"));
    assert!(!tmp.path().join("components/cuda.partial").exists());
    assert!(fs::read_dir(layout.downloads()).unwrap().next().is_none(), "скачанное убрано");
    let progress = seen.lock().unwrap();
    assert!(progress.iter().any(|p| p.stage.starts_with("скачивание")));
    assert_eq!(
        progress.iter().filter(|p| p.stage.starts_with("скачивание")).map(|p| p.total).max(),
        Some((ort.len() + nv.len()) as u64)
    );

    // проверка забраковала — компонент стоит, но не используется
    record_check(&layout, CUDA, false, Some("драйвер".into())).unwrap();
    assert!(!layout.usable(CUDA));
    record_check(&layout, CUDA, true, None).unwrap();
    assert!(layout.usable(CUDA));
    layout.remove(CUDA).unwrap();
    assert!(layout.installed(CUDA).is_none() && !layout.dir(CUDA).exists());
}

#[tokio::test]
async fn cancelled_cuda_install_leaves_no_component() {
    let big = vec![7u8; 2_000_000];
    let files = serve(HashMap::from([("/big.whl".to_string(), big.clone())]), None, true);
    let tmp = tempfile::tempdir().unwrap();
    let wheels = vec![Wheel {
        name: "onnxruntime-gpu".into(),
        version: "1".into(),
        url: format!("{}/big.whl", files.url),
        sha256: digest(&big),
        size: big.len() as u64,
    }];
    let layout = fake_runtime(tmp.path(), &wheels);
    let cancel = Arc::new(AtomicBool::new(false));
    let c = cancel.clone();
    let err = install_cuda(&layout, cancel, move |p| {
        if p.done > 0 {
            c.store(true, Ordering::Relaxed);
        }
    })
    .await
    .unwrap_err();
    assert!(matches!(err, Error::Cancelled), "{err}");
    assert!(layout.installed(CUDA).is_none() && !layout.dir(CUDA).exists());
}

fn pack(path: &Path, files: &[(&str, &[u8])], manifest_files: Option<serde_json::Value>, id: &str) {
    let listed = manifest_files.unwrap_or_else(|| {
        serde_json::Value::Object(files.iter().map(|(n, b)| (n.to_string(), digest(b).into())).collect())
    });
    let manifest = serde_json::json!({
        "id": id, "version": "0.1.0", "format": 1, "files": listed,
        "bytes": files.iter().map(|(_, b)| b.len()).sum::<usize>(),
    });
    let mut z = zip::ZipWriter::new(File::create(path).unwrap());
    let stored = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    z.start_file("component.json", stored).unwrap();
    z.write_all(manifest.to_string().as_bytes()).unwrap();
    for (name, data) in files {
        z.start_file(*name, stored).unwrap();
        z.write_all(data).unwrap();
    }
    z.finish().unwrap();
}

const PACK_FILES: &[(&str, &[u8])] = &[
    ("python/python.exe", b"MZ"),
    ("python/python312._pth", b"python312.zip\n.\nLib\\site-packages\nimport site\n"),
    ("python/Lib/site-packages/torch/__init__.py", b"# torch\n"),
    ("model/osediff.json", b"{\"id\": \"abc\"}"),
    ("model/unet/diffusion_pytorch_model.safetensors", b"weights"),
];

#[test]
fn osediff_pack_installs_with_models_where_the_server_looks() {
    let tmp = tempfile::tempdir().unwrap();
    let layout = fake_runtime(tmp.path(), &[]);
    let path = tmp.path().join("PhotoRanker-osediff-0.1.0.zip");
    pack(&path, PACK_FILES, None, OSEDIFF);
    let installed = install_osediff(&layout, &path, &AtomicBool::new(false), |_| {}).unwrap();
    assert_eq!(installed.version, "0.1.0");
    // сервер ищет модель как <каталог моделей>/osediff/osediff.json
    assert!(layout.osediff_models().join("osediff/osediff.json").is_file());
    assert!(layout.dir(OSEDIFF).join("python/Lib/site-packages/torch/__init__.py").is_file());
    assert_eq!(layout.installed(OSEDIFF).map(|c| c.id), Some(OSEDIFF.into()));
}

#[test]
fn broken_osediff_packs_are_refused_without_a_trace() {
    let tmp = tempfile::tempdir().unwrap();
    let layout = fake_runtime(tmp.path(), &[]);
    let check = |name: &str, files: &[(&str, &[u8])], listed: Option<serde_json::Value>, id: &str| {
        let path = tmp.path().join(name);
        pack(&path, files, listed, id);
        let err = install_osediff(&layout, &path, &AtomicBool::new(false), |_| {}).unwrap_err();
        assert!(layout.installed(OSEDIFF).is_none() && !layout.root.join("osediff.partial").exists());
        err
    };
    // подменённый файл
    let mut listed: serde_json::Map<String, serde_json::Value> =
        PACK_FILES.iter().map(|(n, b)| (n.to_string(), digest(b).into())).collect();
    listed.insert("model/osediff.json".into(), digest(b"other").into());
    let err = check("tampered.zip", PACK_FILES, Some(listed.clone().into()), OSEDIFF);
    assert!(matches!(err, Error::Digest(ref n) if n == "model/osediff.json"), "{err}");
    // файла нет в пакете
    listed.insert("model/osediff.json".into(), digest(b"{\"id\": \"abc\"}").into());
    listed.insert("model/vae/x.safetensors".into(), digest(b"x").into());
    let err = check("missing.zip", PACK_FILES, Some(listed.into()), OSEDIFF);
    assert!(matches!(err, Error::Pack(ref m) if m.contains("нет файла")), "{err}");
    // лишний файл, не из описи
    let mut extra: Vec<(&str, &[u8])> = PACK_FILES.to_vec();
    extra.push(("python/evil.dll", b"MZ"));
    let listed: serde_json::Map<String, serde_json::Value> =
        PACK_FILES.iter().map(|(n, b)| (n.to_string(), digest(b).into())).collect();
    let err = check("extra.zip", &extra, Some(listed.into()), OSEDIFF);
    assert!(matches!(err, Error::Pack(ref m) if m.contains("не из описи")), "{err}");
    // чужой пакет
    let err = check("other.zip", PACK_FILES, None, "cuda");
    assert!(matches!(err, Error::Pack(_)), "{err}");
    // опасный путь
    let err = check("evil.zip", &[("../evil.dll", b"MZ")], None, OSEDIFF);
    assert!(matches!(err, Error::Pack(ref m) if m.contains("опасный")), "{err}");
}

#[test]
fn leftovers_of_interrupted_installs_are_cleaned() {
    let tmp = tempfile::tempdir().unwrap();
    let layout = fake_runtime(tmp.path(), &[]);
    fs::create_dir_all(layout.root.join("cuda.partial/site-packages")).unwrap();
    fs::create_dir_all(layout.root.join("osediff.removing/python")).unwrap();
    layout.clean();
    assert!(!layout.root.join("cuda.partial").exists() && !layout.root.join("osediff.removing").exists());
}

#[test]
fn percent_encoded_wheel_names() {
    assert_eq!(
        file_name("https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-win_amd64.whl").unwrap(),
        "torch-2.6.0+cu124-cp312-cp312-win_amd64.whl"
    );
    assert!(file_name("https://x/..").is_err() && file_name("https://x/a%2Fb.whl").is_err());
}

/// «Видит видеокарту» — ещё не «работает»: torch 2.6 видит RTX 5090 (sm_120), но ядер под неё
/// в сборке нет, и первая же операция падает. Прежняя проверка (`is_available`) такой компонент
/// принимала, и «Улучшить детали» падало на каждой задаче.
#[test]
fn osediff_check_requires_a_working_gpu_kernel() {
    let blackwell_on_old_torch = serde_json::json!({
        "torch": "2.6.0+cu124", "cuda": false, "device": "NVIDIA GeForce RTX 5090 Laptop GPU",
        "arch": "sm_120", "built": ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"],
        "error": "CUDA error: no kernel image is available for execution on the device",
    });
    let (ok, detail) = osediff_verdict(&blackwell_on_old_torch);
    assert!(!ok, "{detail}");
    assert!(detail.contains("sm_120") && detail.contains("sm_90") && detail.contains("no kernel image"), "{detail}");

    let working = serde_json::json!({
        "torch": "2.7.1+cu128", "cuda": true, "device": "NVIDIA GeForce RTX 5090 Laptop GPU",
        "arch": "sm_120", "built": ["sm_120"], "error": null,
    });
    assert_eq!(osediff_verdict(&working), (true, "torch 2.7.1+cu128 на NVIDIA GeForce RTX 5090 Laptop GPU".into()));

    let no_gpu = serde_json::json!({"torch": "2.7.1+cu128", "cuda": false, "device": null});
    let (ok, detail) = osediff_verdict(&no_gpu);
    assert!(ok && detail.contains("на процессоре"), "{detail}");
}
