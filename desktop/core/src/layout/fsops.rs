//! Действия с диском для раскладки (docs/DESKTOP.md, раздел 6): ничего не перезаписывается
//! никогда — ссылка, копия и перенос идут только в новое имя; копия проверяется хэшем;
//! поддержку ссылок у тома проверяет одна пробная ссылка (F0, раздел в).

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};

use crate::lang::tr;

/// Тот же файл на диске: том и номер файла.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileId {
    pub dev: u64,
    pub ino: u64,
}

impl FileId {
    /// Ещё не известно (файл появится позже в той же порции).
    pub const UNKNOWN: FileId = FileId { dev: 0, ino: 0 };
}

#[cfg(unix)]
pub fn file_id(path: &Path) -> io::Result<FileId> {
    use std::os::unix::fs::MetadataExt;
    let m = fs::symlink_metadata(path)?;
    Ok(FileId { dev: m.dev(), ino: m.ino() })
}

#[cfg(windows)]
pub fn file_id(path: &Path) -> io::Result<FileId> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle};
    let f = File::open(path)?;
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    let ok = unsafe { GetFileInformationByHandle(f.as_raw_handle() as _, &mut info) };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(FileId {
        dev: info.dwVolumeSerialNumber as u64,
        ino: ((info.nFileIndexHigh as u64) << 32) | info.nFileIndexLow as u64,
    })
}

/// Ссылок нет у тома (а не «нет прав» и не «имя занято»): копия вместо ссылки допустима
/// только тогда.
pub fn links_unsupported(e: &io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(e.raw_os_error(), Some(libc::EPERM) | Some(libc::EXDEV) | Some(libc::EOPNOTSUPP) | Some(libc::EMLINK))
    }
    #[cfg(windows)]
    {
        // ERROR_INVALID_FUNCTION, ERROR_NOT_SAME_DEVICE, ERROR_NOT_SUPPORTED
        matches!(e.raw_os_error(), Some(1) | Some(17) | Some(50))
    }
}

/// Поддерживает ли том папки `dir` жёсткие ссылки на `source` (файл того же или другого
/// тома). Пробная ссылка создаётся и сразу убирается. Ok(false) — ссылок нет (копии);
/// Err — нет прав или другая беда (не повод тихо перейти на копии).
pub fn probe_hard_link(source: &Path, dir: &Path) -> io::Result<bool> {
    let probe = dir.join(format!(".~photoranker-probe-{}", std::process::id()));
    match fs::hard_link(source, &probe) {
        Ok(()) => {
            fs::remove_file(&probe)?;
            Ok(true)
        }
        Err(e) if links_unsupported(&e) => Ok(false),
        Err(e) => Err(e),
    }
}

/// Символьные ссылки можно создать в `dir` (Windows без прав разработчика — нельзя).
pub fn probe_symlink(dir: &Path) -> io::Result<bool> {
    let probe = dir.join(format!(".~photoranker-probe-sym-{}", std::process::id()));
    match symlink(Path::new("photoranker-probe-target"), &probe) {
        Ok(()) => {
            fs::remove_file(&probe)?;
            Ok(true)
        }
        Err(e) if links_unsupported(&e) || is_privilege(&e) => Ok(false),
        Err(e) => Err(e),
    }
}

fn is_privilege(e: &io::Error) -> bool {
    // ERROR_PRIVILEGE_NOT_HELD
    cfg!(windows) && e.raw_os_error() == Some(1314)
}

#[cfg(unix)]
pub fn symlink(target: &Path, link: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

#[cfg(windows)]
pub fn symlink(target: &Path, link: &Path) -> io::Result<()> {
    std::os::windows::fs::symlink_file(target, link)
}

/// Переименование без замены: занятое имя — ошибка AlreadyExists, а не потеря файла.
#[cfg(target_os = "linux")]
pub fn rename_noreplace(from: &Path, to: &Path) -> io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let a = CString::new(from.as_os_str().as_bytes())?;
    let b = CString::new(to.as_os_str().as_bytes())?;
    let rc = unsafe { libc::renameat2(libc::AT_FDCWD, a.as_ptr(), libc::AT_FDCWD, b.as_ptr(), libc::RENAME_NOREPLACE) };
    if rc == 0 {
        return Ok(());
    }
    let e = io::Error::last_os_error();
    match e.raw_os_error() {
        // файловая система без RENAME_NOREPLACE (exFAT через FUSE, старые ядра): своя папка
        // раскладки — проверка и переименование, окно гонки — только с самим собой
        Some(libc::EINVAL) | Some(libc::ENOSYS) => {
            if fs::symlink_metadata(to).is_ok() {
                return Err(io::Error::new(io::ErrorKind::AlreadyExists, tr("имя занято")));
            }
            fs::rename(from, to)
        }
        _ => Err(e),
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
pub fn rename_noreplace(from: &Path, to: &Path) -> io::Result<()> {
    if fs::symlink_metadata(to).is_ok() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, tr("имя занято")));
    }
    fs::rename(from, to)
}

#[cfg(windows)]
pub fn rename_noreplace(from: &Path, to: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::MoveFileExW;
    let a: Vec<u16> = from.as_os_str().encode_wide().chain(Some(0)).collect();
    let b: Vec<u16> = to.as_os_str().encode_wide().chain(Some(0)).collect();
    // без MOVEFILE_REPLACE_EXISTING: занятое имя — ошибка
    if unsafe { MoveFileExW(a.as_ptr(), b.as_ptr(), 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

fn temp_name(dir: &Path) -> PathBuf {
    let n: u64 = rand::random();
    dir.join(format!(".~photoranker-{n:016x}.tmp"))
}

/// Копия в новое имя: во временное имя той же папки, `fsync`, сверка BLAKE2b прочитанного
/// и записанного (и с ожидаемым хэшем, если он известен), время изменения — как у
/// исходного, переименование без замены. Возвращает хэш.
pub fn copy_verified(src: &Path, dst: &Path, expected: Option<&str>) -> io::Result<String> {
    let dir = dst.parent().ok_or_else(|| io::Error::other(tr("у пути нет папки")))?;
    let tmp = temp_name(dir);
    let result = (|| {
        let mut input = File::open(src)?;
        let meta = input.metadata()?;
        let mut out = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        let mut state = blake2b_simd::Params::new().hash_length(16).to_state();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = match input.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            state.update(&buf[..n]);
            out.write_all(&buf[..n])?;
        }
        let read_hash = state.finalize().to_hex().to_string();
        if let Ok(mtime) = meta.modified() {
            out.set_modified(mtime)?;
        }
        out.sync_all()?;
        drop(out);
        let (written, _) = crate::hash::hash_file(&tmp)?;
        if written != read_hash {
            return Err(io::Error::other(tr("копия не совпала с прочитанным (диск?)")));
        }
        if let Some(exp) = expected
            && exp != read_hash
        {
            return Err(io::Error::other(tr("исходный файл изменился с загрузки на сервер")));
        }
        rename_noreplace(&tmp, dst)?;
        sync_dir(dir);
        Ok(read_hash)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Записать новый файл (XMP, отчёт) — через временное имя, без замены.
pub fn write_new(dst: &Path, data: &[u8]) -> io::Result<()> {
    let dir = dst.parent().ok_or_else(|| io::Error::other(tr("у пути нет папки")))?;
    let tmp = temp_name(dir);
    let result = (|| {
        let mut out = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        out.write_all(data)?;
        out.sync_all()?;
        drop(out);
        rename_noreplace(&tmp, dst)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Заменить содержимое существующего файла (свой или чужой XMP) атомарно, сохранив права
/// и, если задано, время изменения.
pub fn replace_contents(path: &Path, data: &[u8], mtime: Option<SystemTime>) -> io::Result<()> {
    let dir = path.parent().ok_or_else(|| io::Error::other(tr("у пути нет папки")))?;
    let perms = fs::metadata(path)?.permissions();
    let tmp = temp_name(dir);
    let result = (|| {
        let mut out = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        out.write_all(data)?;
        out.set_permissions(perms)?;
        if let Some(t) = mtime {
            out.set_modified(t)?;
        }
        out.sync_all()?;
        drop(out);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

pub fn mtime_ns(path: &Path) -> Option<i64> {
    fs::metadata(path).ok().map(|m| crate::scan::mtime_ns(&m))
}

pub fn system_time(ns: i64) -> SystemTime {
    if ns >= 0 {
        SystemTime::UNIX_EPOCH + std::time::Duration::from_nanos(ns as u64)
    } else {
        SystemTime::UNIX_EPOCH - std::time::Duration::from_nanos(ns.unsigned_abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_link_and_noreplace() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("a.jpg");
        fs::write(&src, b"photo").unwrap();
        let h = crate::hash::hash_bytes(b"photo");
        let dst = dir.path().join("b.jpg");
        assert_eq!(copy_verified(&src, &dst, Some(&h)).unwrap(), h);
        assert_eq!(fs::read(&dst).unwrap(), b"photo");
        assert_eq!(mtime_ns(&dst), mtime_ns(&src));
        // занятое имя — ошибка, файл не тронут
        fs::write(dir.path().join("c.jpg"), b"other").unwrap();
        let e = copy_verified(&src, &dir.path().join("c.jpg"), None).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(dir.path().join("c.jpg")).unwrap(), b"other");
        // ожидали другой хэш — копии нет
        assert!(copy_verified(&src, &dir.path().join("d.jpg"), Some("00")).is_err());
        assert!(!dir.path().join("d.jpg").exists());
        // временных файлов не осталось
        let left: Vec<_> = fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert!(left.iter().all(|n| !n.to_string_lossy().starts_with(".~")), "{left:?}");
        assert!(probe_hard_link(&src, dir.path()).unwrap());
        fs::hard_link(&src, dir.path().join("e.jpg")).unwrap();
        assert_eq!(file_id(&src).unwrap(), file_id(&dir.path().join("e.jpg")).unwrap());
        assert_ne!(file_id(&src).unwrap(), file_id(&dst).unwrap());
    }

    #[test]
    fn replace_keeps_mode_and_mtime() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.xmp");
        fs::write(&p, b"old").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&p, fs::Permissions::from_mode(0o640)).unwrap();
        }
        let t = mtime_ns(&p).unwrap() - 5_000_000_000;
        replace_contents(&p, b"new", Some(system_time(t))).unwrap();
        assert_eq!(fs::read(&p).unwrap(), b"new");
        assert_eq!(mtime_ns(&p), Some(t));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&p).unwrap().permissions().mode() & 0o777, 0o640);
        }
    }
}
