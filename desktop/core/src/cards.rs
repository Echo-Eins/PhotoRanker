//! Карта памяти и том источника (docs/DESKTOP.md, раздел 4). Карта — том с папкой `DCIM` в
//! корне (стандарт DCF). Появление карты окно замечает опросом `cards()` раз в 2 с — так
//! одинаково на обеих системах и без подписок, которые теряются после сна.
//!
//! Том источника нужен, чтобы помнить импортированное с карты, как бы она ни
//! смонтировалась в следующий раз: Linux — UUID файловой системы (`/dev/disk/by-uuid`; у
//! FAT и exFAT это серийный номер тома), Windows — серийный номер тома.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Card {
    /// Корень тома.
    pub path: PathBuf,
    /// Метка тома или имя точки монтирования.
    pub label: String,
    pub volume: String,
    pub filesystem: String,
}

/// Вставленные сейчас карты памяти.
pub fn cards() -> Vec<Card> {
    let mut out: Vec<Card> = mounts()
        .into_iter()
        .filter(|m| m.removable_place() && m.mount.join("DCIM").is_dir())
        .map(|m| Card { label: m.label(), volume: m.volume_id(), filesystem: m.fstype.clone(), path: m.mount })
        .collect();
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// Том и имя источника: у папки на карте — (id тома, метка карты); у обычной папки —
/// ("", имя папки): импортированное помнится по абсолютному пути.
pub fn source_identity(source: &Path) -> (String, String) {
    let folder_name = source
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| source.to_string_lossy().into_owned());
    match mount_of(source) {
        Some(m) if m.removable_place() && m.mount.join("DCIM").is_dir() => {
            let volume = m.volume_id();
            if volume.is_empty() {
                (String::new(), folder_name)
            } else {
                let rel = source.strip_prefix(&m.mount).unwrap_or(Path::new(""));
                // корень карты — её метка; папка внутри — «метка/путь»
                let label = m.label();
                let name = if rel.as_os_str().is_empty() {
                    label
                } else {
                    format!("{label}/{}", crate::scan::relative(&m.mount, source).unwrap_or_default())
                };
                (volume, name)
            }
        }
        _ => (String::new(), folder_name),
    }
}

#[derive(Debug, Clone)]
pub struct Mount {
    pub mount: PathBuf,
    pub device: String,
    pub fstype: String,
}

impl Mount {
    /// Где ОС монтирует съёмные носители.
    fn removable_place(&self) -> bool {
        #[cfg(windows)]
        {
            self.fstype == "removable"
        }
        #[cfg(not(windows))]
        {
            let p = self.mount.to_string_lossy();
            p.starts_with("/run/media/") || p.starts_with("/media/") || p.starts_with("/mnt/")
        }
    }

    fn label(&self) -> String {
        #[cfg(windows)]
        {
            windows_label(&self.mount)
                .unwrap_or_else(|| self.mount.to_string_lossy().trim_end_matches('\\').to_string())
        }
        #[cfg(not(windows))]
        {
            self.mount.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
        }
    }

    pub fn volume_id(&self) -> String {
        #[cfg(windows)]
        {
            windows_serial(&self.mount).map(|s| format!("serial:{s:08X}")).unwrap_or_default()
        }
        #[cfg(not(windows))]
        {
            linux_uuid(&self.device).map(|u| format!("uuid:{u}")).unwrap_or_default()
        }
    }
}

/// Точка монтирования, в которой лежит путь (самая длинная подходящая).
pub fn mount_of(path: &Path) -> Option<Mount> {
    mounts().into_iter().filter(|m| path.starts_with(&m.mount)).max_by_key(|m| m.mount.as_os_str().len())
}

#[cfg(not(windows))]
pub fn mounts() -> Vec<Mount> {
    let Ok(text) = std::fs::read_to_string("/proc/self/mountinfo") else { return vec![] };
    text.lines().filter_map(parse_mountinfo).collect()
}

/// Строка mountinfo: `36 35 98:0 /mnt1 /mnt2 rw,noatime master:1 - ext3 /dev/root rw`.
#[cfg(not(windows))]
fn parse_mountinfo(line: &str) -> Option<Mount> {
    let (left, right) = line.split_once(" - ")?;
    let mount = unescape(left.split(' ').nth(4)?);
    let mut r = right.split(' ');
    let fstype = r.next()?.to_string();
    let device = unescape(r.next()?);
    Some(Mount { mount: PathBuf::from(mount), device, fstype })
}

/// mountinfo экранирует пробел, таб, перевод строки и `\` восьмеричными кодами.
#[cfg(not(windows))]
fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 3 < b.len() && b[i + 1..i + 4].iter().all(|c| (b'0'..=b'7').contains(c)) {
            out.push(((b[i + 1] - b'0') << 6) | ((b[i + 2] - b'0') << 3) | (b[i + 3] - b'0'));
            i += 4;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(not(windows))]
fn linux_uuid(device: &str) -> Option<String> {
    let dev = std::fs::canonicalize(device).ok()?;
    for entry in std::fs::read_dir("/dev/disk/by-uuid").ok()?.flatten() {
        if std::fs::canonicalize(entry.path()).ok().as_deref() == Some(dev.as_path()) {
            return Some(entry.file_name().to_string_lossy().into_owned());
        }
    }
    None
}

#[cfg(windows)]
pub fn mounts() -> Vec<Mount> {
    use windows_sys::Win32::Storage::FileSystem::{GetDriveTypeW, GetLogicalDrives};
    const DRIVE_REMOVABLE: u32 = 2;
    let mask = unsafe { GetLogicalDrives() };
    let mut out = Vec::new();
    for i in 0..26u32 {
        if mask & (1 << i) == 0 {
            continue;
        }
        let root = format!("{}:\\", (b'A' + i as u8) as char);
        let wide: Vec<u16> = root.encode_utf16().chain(Some(0)).collect();
        let kind = unsafe { GetDriveTypeW(wide.as_ptr()) };
        out.push(Mount {
            mount: PathBuf::from(&root),
            device: root.clone(),
            fstype: if kind == DRIVE_REMOVABLE { "removable".into() } else { "fixed".into() },
        });
    }
    out
}

#[cfg(windows)]
fn volume_info(root: &Path) -> Option<(String, u32)> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetVolumeInformationW;
    let wide: Vec<u16> = root.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut name = [0u16; 261];
    let mut serial = 0u32;
    let ok = unsafe {
        GetVolumeInformationW(
            wide.as_ptr(),
            name.as_mut_ptr(),
            name.len() as u32,
            &mut serial,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        )
    };
    if ok == 0 {
        return None;
    }
    let len = name.iter().position(|&c| c == 0).unwrap_or(0);
    Some((String::from_utf16_lossy(&name[..len]), serial))
}

#[cfg(windows)]
fn windows_label(root: &Path) -> Option<String> {
    volume_info(root).map(|(n, _)| n).filter(|n| !n.is_empty())
}

#[cfg(windows)]
fn windows_serial(root: &Path) -> Option<u32> {
    volume_info(root).map(|(_, s)| s)
}

#[cfg(all(test, not(windows)))]
mod tests {
    use super::*;

    #[test]
    fn mountinfo_lines() {
        let m = parse_mountinfo(
            "98 30 179:1 / /run/media/anna/EOS\\040DIGITAL rw,nosuid,nodev,relatime shared:50 - exfat /dev/mmcblk0p1 rw,fmask=0022",
        )
        .unwrap();
        assert_eq!(m.mount, PathBuf::from("/run/media/anna/EOS DIGITAL"));
        assert_eq!((m.fstype.as_str(), m.device.as_str()), ("exfat", "/dev/mmcblk0p1"));
        assert!(m.removable_place());
        assert_eq!(m.label(), "EOS DIGITAL");
        let root = parse_mountinfo("22 1 259:3 / / rw,relatime shared:1 - btrfs /dev/nvme0n1p3 rw").unwrap();
        assert!(!root.removable_place());
        assert!(mounts().iter().any(|m| m.mount == Path::new("/")));
    }

    #[test]
    fn plain_folder_identity() {
        let dir = tempfile::tempdir().unwrap();
        let (volume, name) = source_identity(dir.path());
        assert_eq!(volume, "");
        assert_eq!(name, dir.path().file_name().unwrap().to_string_lossy());
    }
}
