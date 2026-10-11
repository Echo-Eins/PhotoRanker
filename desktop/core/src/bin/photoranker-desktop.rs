//! Командная строка ядра приложения (docs/DESKTOP.md, раздел 1): то же, что делает окно, —
//! для проверок вместе с настоящим сервером и для работы без окна.
//!
//!     photoranker-desktop discover
//!     photoranker-desktop probe https://192.168.1.20:8767
//!     photoranker-desktop pair https://192.168.1.20:8767 --code 123456 --fingerprint <hex>
//!     photoranker-desktop pair --link 'photoranker://pair?code=…'
//!     photoranker-desktop local http://127.0.0.1:8766
//!     photoranker-desktop servers | forget <id>
//!     photoranker-desktop scan <папка>
//!     photoranker-desktop import <сервер> <папка> --shoot «Свадьба» [--json]
//!     photoranker-desktop layout plan|apply|undo|list …
//!
//! Состояние — в каталоге приложения (`PHOTORANKER_DESKTOP_DATA` — подмена).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, Subcommand};
use photoranker_desktop::cards;
use photoranker_desktop::client::{self, fingerprint_text};
use photoranker_desktop::discovery;
use photoranker_desktop::layout::{self, Mode, Options};
use photoranker_desktop::manifest;
use photoranker_desktop::pair::{self, PairLink};
use photoranker_desktop::scan;
use photoranker_desktop::secrets::Secrets;
use photoranker_desktop::state::{self, Server, State};
use photoranker_desktop::upload::{self, Control, ImportSpec, Phase};

#[derive(Parser)]
#[command(name = "photoranker-desktop", version, about = "PhotoRanker на ПК: сопряжение, импорт, раскладка")]
struct Cli {
    /// Каталог состояния приложения.
    #[arg(long, global = true)]
    data: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Серверы в домашней сети (mDNS).
    Discover {
        #[arg(long, default_value_t = 3.0)]
        wait: f64,
    },
    /// Отпечаток сертификата сервера — сверить с экраном сервера до сопряжения.
    Probe { url: String },
    /// Сопряжение кодом с экрана сервера.
    Pair {
        url: Option<String>,
        #[arg(long)]
        code: Option<String>,
        /// Отпечаток, сверенный с экраном сервера (или из ссылки сопряжения).
        #[arg(long)]
        fingerprint: Option<String>,
        /// Ссылка сопряжения `photoranker://pair?…` (QR, кнопка на странице сервера).
        #[arg(long)]
        link: Option<String>,
        /// Имя этого устройства на сервере.
        #[arg(long)]
        name: Option<String>,
    },
    /// Сервер этого компьютера (без сопряжения).
    Local {
        #[arg(default_value = "http://127.0.0.1:8766")]
        url: String,
    },
    /// Сопряжённые серверы.
    Servers,
    /// Выйти: отозвать себя на сервере и забыть его.
    Forget { server: String },
    /// Разбор источника на кадры без хэшей.
    Scan { path: PathBuf },
    /// Карты памяти, вставленные сейчас.
    Cards,
    /// Импорт папки или карты на сервер.
    Import {
        server: String,
        path: PathBuf,
        #[arg(long)]
        shoot: Option<String>,
        /// Дополнить существующую съёмку.
        #[arg(long)]
        shoot_id: Option<String>,
        /// И то, что уже загружалось с этого тома.
        #[arg(long)]
        everything: bool,
        /// Прогресс строками JSON.
        #[arg(long)]
        json: bool,
    },
    /// Закрыть или бросить незакрытые пакеты (после сбоя).
    Settle { server: String },
    /// Манифест съёмки (JSON).
    Manifest { server: String, shoot: String },
    /// Раскладка на диске.
    #[command(subcommand)]
    Layout(LayoutCommand),
}

#[derive(Subcommand)]
enum LayoutCommand {
    /// План: что будет создано (дерево), предупреждения тома.
    Plan(LayoutArgs),
    /// Разложить.
    Apply(LayoutArgs),
    /// Отменить раскладку по журналу.
    Undo { journal: PathBuf },
    /// Раскладки этой папки.
    List { target: PathBuf },
}

#[derive(clap::Args)]
struct LayoutArgs {
    server: String,
    shoot: String,
    /// Папка, в которой появится папка съёмки.
    target: PathBuf,
    /// Где лежат исходные файлы съёмки на этом компьютере (карта, папка).
    #[arg(long)]
    source: PathBuf,
    #[arg(long, value_enum, default_value_t = Mode::Library)]
    mode: Mode,
    /// Набор названий цветных меток: en (Lightroom по-английски) или ru.
    #[arg(long, default_value = "en")]
    labels: String,
    /// XMP внутрь JPEG-копий (не оригиналов).
    #[arg(long)]
    embed_xmp: bool,
    #[arg(long)]
    json: bool,
}

fn open_state(data: &Option<PathBuf>) -> Result<Arc<State>, String> {
    let dir = data.clone().unwrap_or_else(state::default_dir);
    State::open(&dir).map(Arc::new).map_err(|e| e.to_string())
}

fn find_server(state: &State, key: &str) -> Result<Server, String> {
    let all = state.servers().map_err(|e| e.to_string())?;
    all.iter()
        .find(|s| s.id == key || s.name == key || s.url == key)
        .or_else(|| all.iter().find(|s| s.id.starts_with(key)))
        .cloned()
        .ok_or_else(|| format!("нет сопряжённого сервера «{key}» (photoranker-desktop servers)"))
}

fn device_name() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok().map(|s| s.trim().to_string()))
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Приложение PhotoRanker".into())
}

async fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::Discover { wait } => {
            let found = tokio::task::spawn_blocking(move || discovery::discover(Duration::from_secs_f64(wait)))
                .await
                .map_err(|e| e.to_string())??;
            println!("{}", serde_json::to_string_pretty(&found).unwrap());
        }
        Command::Probe { url } => {
            let (fp, health) = client::probe(&url).await.map_err(|e| e.to_string())?;
            println!("{}\t{}\n{}", health.name, health.version, fingerprint_text(&fp));
        }
        Command::Pair { url, code, fingerprint, link, name } => {
            let state = open_state(&cli.data)?;
            let (secrets, warning) = Secrets::system();
            if let Some(w) = warning {
                eprintln!("{w}");
            }
            let (urls, code, fp) = match link {
                Some(l) => {
                    let link = PairLink::parse(&l).map_err(|e| e.to_string())?;
                    let urls = url.map(|u| vec![u]).unwrap_or_else(|| link.urls());
                    (urls, link.code.clone(), link.fingerprint.clone().or(fingerprint))
                }
                None => (vec![url.ok_or("нужен адрес сервера или --link")?], code.ok_or("нужен --code")?, fingerprint),
            };
            let fp = fp.ok_or("нужен отпечаток: сверьте `probe` с экраном сервера и передайте --fingerprint")?;
            let name = name.unwrap_or_else(device_name);
            let mut last = String::from("нет адресов сервера");
            for u in urls {
                match pair::pair(&state, &secrets, &u, &fp, &code, &name).await {
                    Ok(server) => {
                        println!("{}", serde_json::to_string(&server).unwrap());
                        return Ok(());
                    }
                    Err(pair::PairError::Api(client::ApiError::Network(e))) => last = e,
                    Err(e) => return Err(e.to_string()),
                }
            }
            return Err(last);
        }
        Command::Local { url } => {
            let state = open_state(&cli.data)?;
            let server = pair::connect_local(&state, &url).await.map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string(&server).unwrap());
        }
        Command::Servers => {
            let state = open_state(&cli.data)?;
            println!("{}", serde_json::to_string_pretty(&state.servers().map_err(|e| e.to_string())?).unwrap());
        }
        Command::Forget { server } => {
            let state = open_state(&cli.data)?;
            let (secrets, _) = Secrets::system();
            let s = find_server(&state, &server)?;
            pair::forget(&state, &secrets, &s).await.map_err(|e| e.to_string())?;
        }
        Command::Scan { path } => {
            let files = scan::scan(&path).map_err(|e| e.to_string())?;
            let companions = scan::raw_companions(&files);
            let raws = files.iter().filter(|f| scan::is_raw(&f.rel)).count();
            println!(
                "{}",
                serde_json::json!({
                    "files": files.len(),
                    "frames": files.len() - companions.len(),
                    "raw_pairs": companions.len(),
                    "raw_alone": raws - companions.len(),
                    "bytes": files.iter().map(|f| f.size).sum::<u64>(),
                })
            );
        }
        Command::Cards => {
            println!("{}", serde_json::to_string_pretty(&cards::cards()).unwrap());
        }
        Command::Import { server, path, shoot, shoot_id, everything, json } => {
            let state = open_state(&cli.data)?;
            let (secrets, _) = Secrets::system();
            let s = find_server(&state, &server)?;
            let client = pair::client_for(&s, &secrets).map_err(|e| e.to_string())?;
            let source = std::fs::canonicalize(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let (volume, root_name) = cards::source_identity(&source);
            let spec = ImportSpec {
                shoot_name: shoot.unwrap_or_else(|| root_name.clone()),
                source,
                volume,
                client_root: root_name,
                shoot_id,
                everything,
            };
            let control = Control::default();
            let c2 = control.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    c2.cancel();
                }
            });
            let report = upload::run(client, state, &s.id, spec, control, move |p| {
                if json {
                    println!("{}", serde_json::to_string(p).unwrap());
                } else if p.phase != Phase::Done {
                    eprint!(
                        "\r{:?}: файлов {}/{}, {:.1}/{:.1} МБ, {:.1} МБ/с{}        ",
                        p.phase,
                        p.hashed,
                        p.files,
                        p.bytes_sent as f64 / 1e6,
                        p.bytes_total as f64 / 1e6,
                        p.speed_bps / 1e6,
                        p.waiting.as_deref().map(|w| format!(" — {w}")).unwrap_or_default()
                    );
                }
            })
            .await
            .map_err(|e| e.to_string())?;
            if !json {
                eprintln!();
            }
            println!("{}", serde_json::json!({"report": report}));
        }
        Command::Settle { server } => {
            let state = open_state(&cli.data)?;
            let (secrets, _) = Secrets::system();
            let s = find_server(&state, &server)?;
            let client = pair::client_for(&s, &secrets).map_err(|e| e.to_string())?;
            let (committed, dropped) = upload::settle_open_batches(&client).await.map_err(|e| e.to_string())?;
            println!("{}", serde_json::json!({"committed": committed, "dropped": dropped}));
        }
        Command::Manifest { server, shoot } => {
            let state = open_state(&cli.data)?;
            let (secrets, _) = Secrets::system();
            let s = find_server(&state, &server)?;
            let client = pair::client_for(&s, &secrets).map_err(|e| e.to_string())?;
            let m = manifest::fetch(&client, &shoot, None).await.map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string_pretty(&m.raw).unwrap());
        }
        Command::Layout(cmd) => return layout_command(&cli.data, cmd).await,
    }
    Ok(())
}

async fn layout_command(data: &Option<PathBuf>, cmd: LayoutCommand) -> Result<(), String> {
    match cmd {
        LayoutCommand::Plan(a) => {
            let (_, plan) = make_plan(data, &a).await?;
            println!("{}", serde_json::to_string_pretty(&plan.summary()).unwrap());
            if !a.json {
                for line in plan.tree() {
                    println!("{line}");
                }
            }
        }
        LayoutCommand::Apply(a) => {
            let (state, plan) = make_plan(data, &a).await?;
            let json = a.json;
            let report = layout::apply(&plan, Some(&state), &|done, total| {
                if json {
                    println!("{}", serde_json::json!({"done": done, "total": total}));
                }
            })
            .map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
        LayoutCommand::Undo { journal } => {
            let state = open_state(data)?;
            let report = layout::undo(&journal, Some(&state)).map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
        LayoutCommand::List { target } => {
            println!("{}", serde_json::to_string_pretty(&layout::list(&target).map_err(|e| e.to_string())?).unwrap());
        }
    }
    Ok(())
}

async fn make_plan(data: &Option<PathBuf>, a: &LayoutArgs) -> Result<(Arc<State>, layout::Plan), String> {
    let state = open_state(data)?;
    let (secrets, _) = Secrets::system();
    let s = find_server(&state, &a.server)?;
    let client = pair::client_for(&s, &secrets).map_err(|e| e.to_string())?;
    let manifest = manifest::fetch(&client, &a.shoot, None).await.map_err(|e| e.to_string())?;
    let source = std::fs::canonicalize(&a.source).map_err(|e| format!("{}: {e}", a.source.display()))?;
    let (_, root_name) = cards::source_identity(&source);
    let options = Options {
        mode: a.mode,
        labels: layout::LabelSet::parse(&a.labels).ok_or("набор меток — en или ru")?,
        embed_xmp: a.embed_xmp,
        client_root: root_name,
        ..Options::default()
    };
    let csv = client
        .get_bytes(&format!("/api/v1/shoots/{}/manifest?format=csv", a.shoot))
        .await
        .map_err(|e| e.to_string())?;
    let plan = layout::plan(&manifest, &source, &a.target, &options, Some(csv)).map_err(|e| e.to_string())?;
    Ok((state, plan))
}

#[tokio::main]
async fn main() -> ExitCode {
    client::install_crypto();
    let cli = Cli::parse();
    match run(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ошибка: {e}");
            ExitCode::FAILURE
        }
    }
}
