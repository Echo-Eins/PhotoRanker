//! Ф0 (в): то, что приложение на ПК (Tauri, Rust) делает с файлами, — замер, не продукт.
//!
//!     hash <папка> [потоков]       BLAKE2b-128 всех файлов: строки «хэш\tпуть» и скорость
//!     layout <оригиналы> <диск>    раскладка «Библиотека + виды»: оригиналы копируются на диск
//!                                  один раз, вид «Лучшие» — жёсткими ссылками; где ссылок
//!                                  нет — копии; отчёт об ошибке ОС и времени
//!     preview <файл RAW>...        встроенное превью через rawler (preview_image): размер, время, EXIF
//!
//! Сборка — вне репозитория: CARGO_TARGET_DIR=~/.cache/photoranker/f0/target cargo build -r

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;

fn files(root: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = walkdir::WalkDir::new(root)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .collect();
    out.sort();
    out
}

/// BLAKE2b с длиной 16 байт в параметрах — то же, что hashlib.blake2b(digest_size=16), а не
/// обрезка 64-байтного хэша.
fn content_id(path: &Path) -> io::Result<(String, u64)> {
    let mut state = blake2b_simd::Params::new().hash_length(16).to_state();
    let mut file = fs::File::open(path)?;
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        state.update(&buf[..n]);
        total += n as u64;
    }
    Ok((state.finalize().to_hex().to_string(), total))
}

fn hash(root: &Path, threads: usize) -> io::Result<()> {
    let list = files(root);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let t = Instant::now();
    let results: Vec<_> = pool.install(|| list.par_iter().map(|p| content_id(p)).collect());
    let secs = t.elapsed().as_secs_f64();
    let mut bytes = 0u64;
    for (path, r) in list.iter().zip(&results) {
        let (hex, n) = r
            .as_ref()
            .map_err(|e| io::Error::new(e.kind(), e.to_string()))?;
        bytes += n;
        println!("{hex}\t{}", path.strip_prefix(root).unwrap().display());
    }
    eprintln!(
        "{} файлов, {:.0} МБ за {:.2} с в {threads} потоках: {:.0} МБ/с",
        list.len(),
        bytes as f64 / 1e6,
        secs,
        bytes as f64 / 1e6 / secs
    );
    Ok(())
}

fn describe(e: &io::Error) -> String {
    format!("{:?} (код ОС {:?}): {e}", e.kind(), e.raw_os_error())
}

/// Ссылки не поддерживаются: EPERM на FAT и exFAT в Linux, EXDEV — разные тома; в Windows —
/// ERROR_INVALID_FUNCTION (1) и ERROR_NOT_SAME_DEVICE (17) (там не проверено).
fn links_unsupported(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::PermissionDenied
            | io::ErrorKind::CrossesDevices
            | io::ErrorKind::Unsupported
    )
}

/// Копия только в новое имя: существующий файл не перезаписывается никогда.
fn copy_new(from: &Path, to: &Path) -> io::Result<u64> {
    let mut src = fs::File::open(from)?;
    let mut dst = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(to)?;
    io::copy(&mut src, &mut dst)
}

fn layout(originals: &Path, disk: &Path) -> io::Result<()> {
    let list = files(originals);
    let shoot = disk.join("2026-10-07 Проверка");
    if shoot.exists() {
        fs::remove_dir_all(&shoot)?; // остаток прерванного замера
    }
    let (orig_dir, best_dir) = (shoot.join("Оригиналы"), shoot.join("Лучшие"));
    fs::create_dir_all(&orig_dir)?;
    fs::create_dir_all(&best_dir)?;

    // Через границу файловых систем ссылка невозможна: это первое, что приложение узнаёт.
    let probe = best_dir.join("через-границу");
    match fs::hard_link(&list[0], &probe) {
        Ok(()) => {
            println!("  ссылка с другого диска: получилась (тот же том)");
            fs::remove_file(&probe)?;
        }
        Err(e) => println!("  ссылка с другого диска: {}", describe(&e)),
    }

    let t = Instant::now();
    let mut copied = 0u64;
    for p in &list {
        copied += copy_new(p, &orig_dir.join(p.file_name().unwrap()))?;
    }
    let copy_secs = t.elapsed().as_secs_f64();

    let t = Instant::now();
    let (mut linked, mut fallback, mut first_err) = (0, 0, None);
    for p in fs::read_dir(&orig_dir)?.filter_map(Result::ok) {
        let target = best_dir.join(p.file_name());
        match fs::hard_link(p.path(), &target) {
            Ok(()) => linked += 1,
            // Копия — только когда ссылок нет у тома. Занятое имя — не повод писать поверх:
            // там может быть ссылка на этот же файл, и копия обрезала бы оригинал.
            Err(e) if links_unsupported(&e) => {
                first_err.get_or_insert_with(|| describe(&e));
                copy_new(&p.path(), &target)?;
                fallback += 1;
            }
            Err(e) => return Err(e),
        }
    }
    let view_secs = t.elapsed().as_secs_f64();

    // Ссылка — тот же файл: удаление из вида не трогает оригинал.
    let sample = fs::read_dir(&best_dir)?
        .filter_map(Result::ok)
        .next()
        .unwrap()
        .path();
    let same_file = linked > 0 && {
        let a = fs::metadata(&sample)?;
        let b = fs::metadata(orig_dir.join(sample.file_name().unwrap()))?;
        same_inode(&a, &b)
    };
    fs::remove_file(&sample)?;
    let original_alive = orig_dir.join(sample.file_name().unwrap()).exists();

    println!(
        "  оригиналы: {} файлов, {:.0} МБ за {copy_secs:.2} с; вид «Лучшие»: ссылок {linked}, \
         копий {fallback} за {view_secs:.3} с",
        list.len(),
        copied as f64 / 1e6
    );
    if let Some(e) = first_err {
        println!("  ссылка на том же диске не вышла: {e}");
    }
    println!(
        "  ссылка = тот же файл: {same_file}; удаление из вида оставило оригинал: {original_alive}"
    );
    fs::remove_dir_all(&shoot)
}

#[cfg(unix)]
fn same_inode(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    a.ino() == b.ino() && a.dev() == b.dev() && a.nlink() >= 2
}

#[cfg(not(unix))]
fn same_inode(_: &fs::Metadata, _: &fs::Metadata) -> bool {
    false // на Windows — GetFileInformationByHandle; здесь не меряется
}

fn preview(paths: &[PathBuf]) {
    let params = rawler::decoders::RawDecodeParams::default();
    for path in paths {
        let name = path.file_name().unwrap().to_string_lossy();
        let t = Instant::now();
        let result = (|| -> rawler::Result<_> {
            let source = rawler::rawsource::RawSource::new(path)?;
            let decoder = rawler::get_decoder(&source)?;
            let meta = decoder.raw_metadata(&source, &params)?;
            let full = decoder.preview_image(&source, &params)?;
            Ok((meta, full))
        })();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        match result {
            Ok((meta, full)) => {
                let size = full.map_or("нет".into(), |im| {
                    format!("{}×{}", im.width(), im.height())
                });
                let lens = meta.lens.map(|l| l.lens_name).or(meta.exif.lens_model);
                println!(
                    "{name:<58} {size:>11} {ms:6.0} мс  {} {} | {}",
                    meta.exif.date_time_original.unwrap_or_default(),
                    meta.exif.offset_time_original.unwrap_or_default(),
                    lens.unwrap_or_default()
                );
            }
            Err(e) => println!("{name:<58} ошибка: {e}"),
        }
    }
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("hash") => hash(
            Path::new(&args[2]),
            args.get(3).map_or(1, |s| s.parse().unwrap()),
        ),
        Some("layout") => layout(Path::new(&args[2]), Path::new(&args[3])),
        Some("preview") => {
            preview(&args[2..].iter().map(PathBuf::from).collect::<Vec<_>>());
            Ok(())
        }
        _ => {
            eprintln!("hash <папка> [потоков] | layout <оригиналы> <диск> | preview <RAW>...");
            std::process::exit(2)
        }
    }
}
