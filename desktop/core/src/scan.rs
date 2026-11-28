//! Источник — папка или карта памяти: какие файлы кадры, какие RAW — спутники JPEG того же
//! кадра, какие — побайтные копии (docs/DESKTOP.md, раздел 4). Правила — те же, что у
//! импорта папки на сервере (`photoranker.ingest.scan`, `split_raw`).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

/// Расширения RAW — как `photoranker.imaging.sniff.RAW_SUFFIXES`.
pub const RAW_SUFFIXES: &[&str] = &[
    "3fr", "arw", "cr2", "cr3", "crw", "dcr", "dng", "erf", "iiq", "kdc", "mos", "mrw", "nef", "nrw", "orf", "pef",
    "raf", "rw2", "rwl", "sr2", "srf", "srw", "x3f",
];
/// Не RAW: порядок предпочтения основного файла пары (`_PRIMARY_ORDER` сервера).
pub const IMAGE_SUFFIXES: &[(&str, u8)] =
    &[("jpg", 0), ("jpeg", 0), ("heic", 1), ("heif", 1), ("hif", 1), ("avif", 2), ("png", 3)];
/// Служебные папки камер и систем — не кадры.
const SKIP_DIRS: &[&str] = &["system volume information", "$recycle.bin", "misc", "private"];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceFile {
    /// Путь относительно корня источника, через «/».
    pub rel: String,
    pub size: u64,
    /// Время изменения, наносекунды от эпохи.
    pub mtime_ns: i64,
}

fn suffix(rel: &str) -> String {
    let name = rel.rsplit('/').next().unwrap_or(rel);
    match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => ext.to_ascii_lowercase(),
        _ => String::new(),
    }
}

pub fn is_raw(rel: &str) -> bool {
    RAW_SUFFIXES.contains(&suffix(rel).as_str())
}

pub fn is_supported(rel: &str) -> bool {
    let ext = suffix(rel);
    RAW_SUFFIXES.contains(&ext.as_str()) || IMAGE_SUFFIXES.iter().any(|(e, _)| *e == ext)
}

fn primary_rank(rel: &str) -> u8 {
    let ext = suffix(rel);
    IMAGE_SUFFIXES.iter().find(|(e, _)| *e == ext).map_or(9, |(_, r)| *r)
}

pub fn mtime_ns(meta: &fs::Metadata) -> i64 {
    match meta.modified() {
        Ok(t) => match t.duration_since(UNIX_EPOCH) {
            Ok(d) => i64::try_from(d.as_nanos()).unwrap_or(i64::MAX),
            Err(e) => -i64::try_from(e.duration().as_nanos()).unwrap_or(i64::MAX),
        },
        Err(_) => 0,
    }
}

/// Поддерживаемые файлы источника по порядку путей, без скрытых файлов и папок, служебных
/// папок и ссылок (символьные ссылки не разыменовываются: карта не ведёт за свои пределы).
pub fn scan(root: &Path) -> io::Result<Vec<SourceFile>> {
    let meta = fs::metadata(root)?;
    if !meta.is_dir() {
        return Err(io::Error::new(io::ErrorKind::NotADirectory, crate::lang::tr("источник — не папка")));
    }
    let mut out = Vec::new();
    let walker = walkdir::WalkDir::new(root).follow_links(false).sort_by_file_name().into_iter().filter_entry(|e| {
        if e.depth() == 0 {
            return true;
        }
        let name = e.file_name().to_string_lossy();
        !(name.starts_with('.') || (e.file_type().is_dir() && SKIP_DIRS.contains(&name.to_lowercase().as_str())))
    });
    for entry in walker {
        let entry = match entry {
            Ok(e) => e,
            // нечитаемая папка карты — не повод бросать всю карту
            Err(e) if e.io_error().is_some_and(|io| io.kind() == io::ErrorKind::PermissionDenied) => {
                continue;
            }
            Err(e) => return Err(io::Error::other(e)),
        };
        if !entry.file_type().is_file() {
            continue;
        }
        let rel = relative(root, entry.path())?;
        if !is_supported(&rel) {
            continue;
        }
        let meta = entry.metadata().map_err(io::Error::other)?;
        out.push(SourceFile { rel, size: meta.len(), mtime_ns: mtime_ns(&meta) });
    }
    out.sort_by(|a, b| a.rel.cmp(&b.rel));
    Ok(out)
}

pub fn relative(root: &Path, path: &Path) -> io::Result<String> {
    let rel = path.strip_prefix(root).map_err(|_| io::Error::other(crate::lang::tr("файл вне источника")))?;
    let parts: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    Ok(parts.join("/"))
}

pub fn absolute(root: &Path, rel: &str) -> PathBuf {
    rel.split('/').fold(root.to_path_buf(), |p, part| p.join(part))
}

/// Полный путь источника. `fs::canonicalize` в Windows отдаёт `\\?\E:\DCIM` — он не начинается
/// с корня тома `E:\` (карта не узнаётся, `cards::mount_of`), а у корня карты нет имени, и
/// съёмка звалась бы `\\?\E:\`. Поэтому `\\?\` снимается, где путь без него значит то же:
/// буква диска, короче MAX_PATH, без имён, доступных только через `\\?\` (`CON`, конечные
/// точки и пробелы).
pub fn canonical(path: &Path) -> io::Result<PathBuf> {
    let full = fs::canonicalize(path)?;
    #[cfg(windows)]
    let full = plain_windows_path(full);
    Ok(full)
}

#[cfg(windows)]
fn plain_windows_path(verbatim: PathBuf) -> PathBuf {
    use std::path::{Component, Prefix};
    let mut parts = verbatim.components();
    let Some(Component::Prefix(prefix)) = parts.next() else { return verbatim };
    let Prefix::VerbatimDisk(letter) = prefix.kind() else { return verbatim };
    let mut plain = PathBuf::from(format!("{}:\\", letter as char));
    for part in parts {
        match part {
            Component::RootDir => {}
            Component::Normal(name) => {
                let s = name.to_string_lossy();
                if s.ends_with(['.', ' ']) || crate::names::reserved(&s) {
                    return verbatim;
                }
                plain.push(name);
            }
            _ => return verbatim,
        }
    }
    // MAX_PATH = 260 знаков UTF-16 с завершающим нулём
    use std::os::windows::ffi::OsStrExt;
    if plain.as_os_str().encode_wide().count() >= 260 { verbatim } else { plain }
}

/// RAW рядом с JPEG (HEIC, PNG) того же имени в той же папке — спутник этого файла, а не
/// отдельный кадр. Возвращает RAW → его основной файл.
pub fn raw_companions(files: &[SourceFile]) -> BTreeMap<String, String> {
    let mut groups: BTreeMap<(String, String), Vec<&str>> = BTreeMap::new();
    for f in files {
        let (parent, name) = f.rel.rsplit_once('/').unwrap_or(("", &f.rel));
        let stem = name.rsplit_once('.').map_or(name, |(s, _)| s).to_lowercase();
        groups.entry((parent.to_string(), stem)).or_default().push(&f.rel);
    }
    let mut out = BTreeMap::new();
    for group in groups.values() {
        let (raws, others): (Vec<&str>, Vec<&str>) = group.iter().partition(|r| is_raw(r));
        if raws.is_empty() || others.is_empty() {
            continue;
        }
        let primary =
            others.iter().min_by(|a, b| primary_rank(a).cmp(&primary_rank(b)).then(a.cmp(b))).expect("непусто");
        for raw in raws {
            out.insert(raw.to_string(), primary.to_string());
        }
    }
    out
}

/// Роль файла в пакете загрузки (docs/SERVER.md, раздел 6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Primary,
    Copy,
    Raw,
}

/// Файл пакета: что объявляется серверу.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Declared {
    pub client_path: String,
    pub size: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtime: Option<String>,
    pub blake2b: String,
    pub role: Role,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub photo: Option<String>,
}

impl Declared {
    /// Кадр, к которому относится файл.
    pub fn photo_id(&self) -> &str {
        match (self.role, &self.photo) {
            (Role::Raw, Some(p)) => p,
            _ => &self.blake2b,
        }
    }
}

/// Хэшированный файл источника.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hashed {
    pub file: SourceFile,
    pub blake2b: String,
}

/// Роли файлов по хэшам: спутники RAW — `raw` с хэшем своего кадра; среди остальных
/// одинаковые хэши — один `primary` (первый по пути), прочие — `copy`. `hashes` содержит
/// хэши всех файлов источника (спутник ссылается на хэш основного, даже если тот уже
/// объявлен раньше другой порцией).
pub fn declare(
    batch: &[Hashed],
    companions: &BTreeMap<String, String>,
    hashes: &HashMap<String, String>,
    seen_primary: &mut HashMap<String, String>,
    client_root: &str,
    mtime: impl Fn(i64) -> Option<String>,
) -> Vec<Declared> {
    let mut out = Vec::with_capacity(batch.len());
    for h in batch {
        let client_path = join_client(client_root, &h.file.rel);
        let (role, photo) = if let Some(primary) = companions.get(&h.file.rel) {
            (Role::Raw, hashes.get(primary).cloned())
        } else if seen_primary.contains_key(&h.blake2b) {
            (Role::Copy, None)
        } else {
            seen_primary.insert(h.blake2b.clone(), h.file.rel.clone());
            (Role::Primary, None)
        };
        // спутник без хэша основного (основной не прочитался) — сам себе кадр
        let role = if role == Role::Raw && photo.is_none() { Role::Primary } else { role };
        out.push(Declared {
            client_path,
            size: h.file.size,
            mtime: mtime(h.file.mtime_ns),
            blake2b: h.blake2b.clone(),
            role,
            photo,
        });
    }
    out
}

fn join_client(root: &str, rel: &str) -> String {
    if root.is_empty() { rel.to_string() } else { format!("{}/{rel}", root.trim_end_matches('/')) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(root: &Path, rel: &str, data: &[u8]) {
        let p = absolute(root, rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, data).unwrap();
    }

    #[test]
    fn scan_skips_hidden_system_and_unsupported() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        touch(root, "DCIM/100CANON/IMG_0001.JPG", b"a");
        touch(root, "DCIM/100CANON/IMG_0001.CR3", b"r");
        touch(root, "DCIM/100CANON/.IMG_0002.JPG", b"h");
        touch(root, "DCIM/.thumbs/x.jpg", b"t");
        touch(root, "MISC/x.jpg", b"m");
        touch(root, "System Volume Information/x.jpg", b"s");
        touch(root, "notes.txt", b"n");
        touch(root, "DCIM/100CANON/MVI_0003.MP4", b"v");
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.join("DCIM"), root.join("loop")).unwrap();
        let rels: Vec<String> = scan(root).unwrap().into_iter().map(|f| f.rel).collect();
        assert_eq!(rels, ["DCIM/100CANON/IMG_0001.CR3", "DCIM/100CANON/IMG_0001.JPG"]);
    }

    /// Источник импорта и раскладки узнаётся по тому (`cards::mount_of`): в Windows
    /// `fs::canonicalize` отдавал `\\?\C:\…`, который не начинается с `C:\`, — карта памяти не
    /// узнавалась, а съёмка с корня карты получала имя `\\?\E:\`.
    #[test]
    fn canonical_source_is_a_plain_path_under_its_volume() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("Съёмка").join("DCIM");
        fs::create_dir_all(&sub).unwrap();
        let c = canonical(&dir.path().join("Съёмка").join(".").join("DCIM")).unwrap();
        assert!(!c.to_string_lossy().starts_with(r"\\?\"), "{c:?}");
        assert!(c.ends_with(Path::new("Съёмка").join("DCIM")), "{c:?}");
        let mount = crate::cards::mount_of(&c).expect("том источника");
        assert!(c.starts_with(&mount.mount), "{c:?} вне {:?}", mount.mount);
        #[cfg(windows)]
        {
            let root = canonical(Path::new(r"C:\")).unwrap();
            assert_eq!(root, Path::new(r"C:\"));
            assert_eq!(crate::cards::source_identity(&root).1, r"C:\");
        }
    }

    #[test]
    fn companions_follow_server_rules() {
        let files: Vec<SourceFile> =
            ["a/IMG_1.CR3", "a/IMG_1.JPG", "a/IMG_1.HEIC", "a/IMG_2.NEF", "b/IMG_1.CR3", "a/img_3.dng", "a/IMG_3.png"]
                .iter()
                .map(|r| SourceFile { rel: r.to_string(), size: 1, mtime_ns: 0 })
                .collect();
        let c = raw_companions(&files);
        assert_eq!(c.get("a/IMG_1.CR3").unwrap(), "a/IMG_1.JPG"); // JPEG важнее HEIC
        assert_eq!(c.get("a/img_3.dng").unwrap(), "a/IMG_3.png"); // регистр имени не важен
        assert!(!c.contains_key("a/IMG_2.NEF") && !c.contains_key("b/IMG_1.CR3"));
    }

    #[test]
    fn roles_primary_copy_raw() {
        let f = |rel: &str| SourceFile { rel: rel.into(), size: 3, mtime_ns: 0 };
        let all = [
            Hashed { file: f("A/1.JPG"), blake2b: "h1".into() },
            Hashed { file: f("A/1.CR3"), blake2b: "r1".into() },
            Hashed { file: f("B/1 copy.JPG"), blake2b: "h1".into() },
            Hashed { file: f("B/2.NEF"), blake2b: "r2".into() },
        ];
        let files: Vec<SourceFile> = all.iter().map(|h| h.file.clone()).collect();
        let companions = raw_companions(&files);
        let hashes: HashMap<String, String> = all.iter().map(|h| (h.file.rel.clone(), h.blake2b.clone())).collect();
        let mut seen = HashMap::new();
        // две порции: копия во второй узнаётся по первой
        let mut out = declare(&all[..2], &companions, &hashes, &mut seen, "card", |_| None);
        out.extend(declare(&all[2..], &companions, &hashes, &mut seen, "card", |_| None));
        let got: Vec<(&str, Role, Option<&str>, &str)> =
            out.iter().map(|d| (d.client_path.as_str(), d.role, d.photo.as_deref(), d.photo_id())).collect();
        assert_eq!(
            got,
            [
                ("card/A/1.JPG", Role::Primary, None, "h1"),
                ("card/A/1.CR3", Role::Raw, Some("h1"), "h1"),
                ("card/B/1 copy.JPG", Role::Copy, None, "h1"),
                ("card/B/2.NEF", Role::Primary, None, "r2"),
            ]
        );
        let json = serde_json::to_value(&out[1]).unwrap();
        assert_eq!(json["role"], "raw");
        assert!(json.get("mtime").is_none());
    }
}
