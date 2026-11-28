//! Токены устройств — в хранилище секретов ОС (docs/DESKTOP.md, раздел 3): Secret Service
//! (GNOME Keyring, KWallet) на Linux, Credential Manager в Windows. Нет хранилища — токен
//! живёт только в памяти до выхода: открытым текстом на диск он не пишется никогда.
//!
//! Для проверок — `PHOTORANKER_DESKTOP_SECRETS=file:<путь>`: файл JSON (только тесты и
//! контейнер сборки без Secret Service; приложение предупреждает в журнале).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use crate::lang::trf;

const SERVICE: &str = "photoranker-desktop";

#[derive(Debug, thiserror::Error)]
pub enum SecretError {
    #[error(
        "{}",
        trf("хранилище секретов ОС недоступно ({e}): сопряжение будет действовать до выхода из приложения", &[("e", .0)])
    )]
    Unavailable(String),
    #[error("{}", trf("хранилище секретов: {e}", &[("e", .0)]))]
    Other(String),
}

/// Где лежат токены.
pub enum Secrets {
    Os,
    File(PathBuf),
    Memory(Mutex<HashMap<String, String>>),
}

impl Secrets {
    /// Хранилище ОС, а если его нет — память (с предупреждением, которое покажет окно).
    pub fn system() -> (Secrets, Option<SecretError>) {
        if let Some(spec) = std::env::var_os("PHOTORANKER_DESKTOP_SECRETS")
            && let Some(path) = spec.to_string_lossy().strip_prefix("file:")
        {
            return (Secrets::File(PathBuf::from(path)), None);
        }
        match os_probe() {
            Ok(()) => (Secrets::Os, None),
            Err(e) => (Secrets::Memory(Mutex::new(HashMap::new())), Some(e)),
        }
    }

    pub fn memory() -> Secrets {
        Secrets::Memory(Mutex::new(HashMap::new()))
    }

    pub fn persistent(&self) -> bool {
        !matches!(self, Secrets::Memory(_))
    }

    fn key(server_id: &str) -> String {
        format!("server:{server_id}")
    }

    pub fn get(&self, server_id: &str) -> Result<Option<String>, SecretError> {
        let key = Self::key(server_id);
        match self {
            Secrets::Os => os_get(&key),
            Secrets::File(path) => Ok(read_file(path)?.remove(&key)),
            Secrets::Memory(m) => Ok(m.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned()),
        }
    }

    pub fn set(&self, server_id: &str, token: &str) -> Result<(), SecretError> {
        let key = Self::key(server_id);
        match self {
            Secrets::Os => os_set(&key, token),
            Secrets::File(path) => {
                let mut all = read_file(path)?;
                all.insert(key, token.to_string());
                write_file(path, &all)
            }
            Secrets::Memory(m) => {
                m.lock().unwrap_or_else(|e| e.into_inner()).insert(key, token.to_string());
                Ok(())
            }
        }
    }

    pub fn delete(&self, server_id: &str) -> Result<(), SecretError> {
        let key = Self::key(server_id);
        match self {
            Secrets::Os => os_delete(&key),
            Secrets::File(path) => {
                let mut all = read_file(path)?;
                all.remove(&key);
                write_file(path, &all)
            }
            Secrets::Memory(m) => {
                m.lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
                Ok(())
            }
        }
    }
}

fn read_file(path: &PathBuf) -> Result<HashMap<String, String>, SecretError> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| SecretError::Other(e.to_string())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(HashMap::new()),
        Err(e) => Err(SecretError::Other(e.to_string())),
    }
}

fn write_file(path: &PathBuf, all: &HashMap<String, String>) -> Result<(), SecretError> {
    let tmp = path.with_extension("tmp");
    let data = serde_json::to_vec(all).map_err(|e| SecretError::Other(e.to_string()))?;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    use std::io::Write;
    let mut f = opts.open(&tmp).map_err(|e| SecretError::Other(e.to_string()))?;
    f.write_all(&data).and_then(|_| f.sync_all()).map_err(|e| SecretError::Other(e.to_string()))?;
    std::fs::rename(&tmp, path).map_err(|e| SecretError::Other(e.to_string()))
}

#[cfg(any(target_os = "linux", windows))]
fn entry(key: &str) -> Result<keyring::Entry, SecretError> {
    keyring::Entry::new(SERVICE, key).map_err(map_err)
}

#[cfg(any(target_os = "linux", windows))]
fn map_err(e: keyring::Error) -> SecretError {
    match e {
        keyring::Error::PlatformFailure(_) | keyring::Error::NoStorageAccess(_) => {
            SecretError::Unavailable(e.to_string())
        }
        other => SecretError::Other(other.to_string()),
    }
}

#[cfg(any(target_os = "linux", windows))]
fn os_probe() -> Result<(), SecretError> {
    match entry("probe")?.get_password() {
        Ok(_) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(map_err(e)),
    }
}

#[cfg(any(target_os = "linux", windows))]
fn os_get(key: &str) -> Result<Option<String>, SecretError> {
    match entry(key)?.get_password() {
        Ok(p) => Ok(Some(p)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(map_err(e)),
    }
}

#[cfg(any(target_os = "linux", windows))]
fn os_set(key: &str, token: &str) -> Result<(), SecretError> {
    entry(key)?.set_password(token).map_err(map_err)
}

#[cfg(any(target_os = "linux", windows))]
fn os_delete(key: &str) -> Result<(), SecretError> {
    match entry(key)?.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(map_err(e)),
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
fn os_probe() -> Result<(), SecretError> {
    Err(SecretError::Unavailable(crate::lang::tr("эта система пока не поддерживается").into()))
}
#[cfg(not(any(target_os = "linux", windows)))]
fn os_get(_: &str) -> Result<Option<String>, SecretError> {
    os_probe().map(|_| None)
}
#[cfg(not(any(target_os = "linux", windows)))]
fn os_set(_: &str, _: &str) -> Result<(), SecretError> {
    os_probe()
}
#[cfg(not(any(target_os = "linux", windows)))]
fn os_delete(_: &str) -> Result<(), SecretError> {
    os_probe()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_and_memory_stores() {
        let dir = tempfile::tempdir().unwrap();
        for s in [Secrets::File(dir.path().join("s.json")), Secrets::memory()] {
            assert_eq!(s.get("a").unwrap(), None);
            s.set("a", "tok").unwrap();
            s.set("b", "tok2").unwrap();
            assert_eq!(s.get("a").unwrap().as_deref(), Some("tok"));
            s.delete("a").unwrap();
            assert_eq!(s.get("a").unwrap(), None);
            assert_eq!(s.get("b").unwrap().as_deref(), Some("tok2"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(dir.path().join("s.json")).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }
}
