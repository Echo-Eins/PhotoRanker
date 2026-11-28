//! Состояние приложения (docs/DESKTOP.md, раздел 12): SQLite в каталоге данных приложения.
//! Серверы (токен — не здесь, а в хранилище секретов ОС), кэш хэшей, импортированное по
//! томам, загрузки, история раскладок, настройки. Миграции — по `user_version`, с копией
//! файла перед ними, как у каталога сервера.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::lang::trf;

const MIGRATIONS: &[&str] = &[
    // 1
    r#"
    CREATE TABLE servers (
        id           TEXT PRIMARY KEY,     -- id сервера (server_id; mDNS «id»)
        name         TEXT NOT NULL,
        url          TEXT NOT NULL,        -- https://адрес:порт или http://127.0.0.1:порт
        fingerprint  TEXT,                 -- SHA-256 DER сертификата; NULL — сервер этого ПК
        device_id    TEXT,
        device_name  TEXT,
        paired_at    TEXT,
        last_used_at TEXT
    ) STRICT;

    CREATE TABLE hashes (
        volume   TEXT NOT NULL,            -- id тома ('' — путь абсолютный)
        path     TEXT NOT NULL,
        size     INTEGER NOT NULL,
        mtime_ns INTEGER NOT NULL,
        blake2b  TEXT NOT NULL,
        PRIMARY KEY (volume, path)
    ) STRICT;

    CREATE TABLE imported (
        server_id TEXT NOT NULL,
        volume    TEXT NOT NULL,
        path      TEXT NOT NULL,
        size      INTEGER NOT NULL,
        mtime_ns  INTEGER NOT NULL,
        blake2b   TEXT NOT NULL,
        shoot_id  TEXT NOT NULL,
        at        TEXT NOT NULL,
        PRIMARY KEY (server_id, volume, path)
    ) STRICT;

    CREATE TABLE uploads (
        id         TEXT PRIMARY KEY,
        server_id  TEXT NOT NULL,
        source     TEXT NOT NULL,          -- корень источника
        volume     TEXT NOT NULL,
        shoot_id   TEXT,
        shoot_name TEXT NOT NULL,
        state      TEXT NOT NULL CHECK (state IN ('running', 'paused', 'done', 'cancelled', 'failed')),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        report     TEXT
    ) STRICT;

    CREATE TABLE upload_batches (
        upload_id TEXT NOT NULL REFERENCES uploads(id) ON DELETE CASCADE,
        batch_id  TEXT NOT NULL,
        state     TEXT NOT NULL,           -- open, committed
        PRIMARY KEY (upload_id, batch_id)
    ) STRICT;

    CREATE TABLE layouts (
        id         TEXT PRIMARY KEY,
        server_id  TEXT NOT NULL,
        shoot_id   TEXT NOT NULL,
        target     TEXT NOT NULL,          -- папка съёмки на диске
        mode       TEXT NOT NULL,
        revision   INTEGER NOT NULL,       -- ревизия манифеста, по которой разложено
        journal    TEXT NOT NULL,          -- путь журнала
        state      TEXT NOT NULL CHECK (state IN ('running', 'done', 'undone', 'failed')),
        created_at TEXT NOT NULL,
        report     TEXT
    ) STRICT;

    CREATE TABLE settings (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    ) STRICT;
    "#,
];

pub const SCHEMA_VERSION: usize = MIGRATIONS.len();

#[derive(Debug, thiserror::Error)]
pub enum StateError {
    #[error("{}", trf("состояние приложения: {e}", &[("e", .0)]))]
    Sql(#[from] rusqlite::Error),
    #[error("{}", trf("состояние приложения: {e}", &[("e", .0)]))]
    Io(#[from] std::io::Error),
    #[error(
        "{}",
        trf("состояние приложения новее этой версии ({found} > {have}): обновите приложение", &[
            ("found", .found),
            ("have", &SCHEMA_VERSION)
        ])
    )]
    TooNew { found: usize },
}

pub type Result<T> = std::result::Result<T, StateError>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Server {
    pub id: String,
    pub name: String,
    pub url: String,
    pub fingerprint: Option<String>,
    pub device_id: Option<String>,
    pub device_name: Option<String>,
    pub paired_at: Option<String>,
    pub last_used_at: Option<String>,
}

pub struct State {
    conn: Mutex<Connection>,
    path: Option<PathBuf>,
}

pub fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

/// Каталог данных приложения: `$XDG_DATA_HOME/photoranker-desktop`, `%APPDATA%\photoranker-desktop`;
/// `PHOTORANKER_DESKTOP_DATA` — подмена (проверки, переносная установка).
pub fn default_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("PHOTORANKER_DESKTOP_DATA") {
        return PathBuf::from(p);
    }
    #[cfg(windows)]
    let base = std::env::var_os("APPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share")));
    base.unwrap_or_else(|| PathBuf::from(".")).join("photoranker-desktop")
}

impl State {
    pub fn open(dir: &Path) -> Result<State> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join("state.db");
        let conn = Connection::open(&path)?;
        let state = State { conn: Mutex::new(conn), path: Some(path) };
        state.migrate()?;
        Ok(state)
    }

    pub fn in_memory() -> Result<State> {
        let state = State { conn: Mutex::new(Connection::open_in_memory()?), path: None };
        state.migrate()?;
        Ok(state)
    }

    fn migrate(&self) -> Result<()> {
        let conn = self.conn();
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;")?;
        let found: usize = conn.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0))? as usize;
        if found > SCHEMA_VERSION {
            return Err(StateError::TooNew { found });
        }
        if found < SCHEMA_VERSION
            && found > 0
            && let Some(path) = &self.path
        {
            let backup = path.with_extension(format!("db.v{found}.bak"));
            conn.execute("VACUUM INTO ?1", [backup.to_string_lossy()])?;
        }
        for (i, sql) in MIGRATIONS.iter().enumerate().skip(found) {
            conn.execute_batch(&format!("BEGIN IMMEDIATE;\n{sql}\nPRAGMA user_version = {};\nCOMMIT;", i + 1))?;
        }
        Ok(())
    }

    /// Каталог состояния (у состояния в памяти — нет).
    pub fn dir(&self) -> Option<&Path> {
        self.path.as_deref().and_then(Path::parent)
    }

    pub fn conn(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    // --- настройки ---

    pub fn setting(&self, key: &str) -> Result<Option<String>> {
        Ok(self.conn().query_row("SELECT value FROM settings WHERE key = ?1", [key], |r| r.get(0)).optional()?)
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        self.conn().execute(
            "INSERT INTO settings (key, value) VALUES (?1, ?2)
             ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            [key, value],
        )?;
        Ok(())
    }

    // --- кэш хэшей ---

    pub fn cached_hash(&self, volume: &str, path: &str, size: u64, mtime_ns: i64) -> Result<Option<String>> {
        Ok(self
            .conn()
            .query_row(
                "SELECT blake2b FROM hashes WHERE volume = ?1 AND path = ?2 AND size = ?3 AND mtime_ns = ?4",
                params![volume, path, size as i64, mtime_ns],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub fn store_hash(&self, volume: &str, path: &str, size: u64, mtime_ns: i64, blake2b: &str) -> Result<()> {
        self.conn().execute(
            "INSERT INTO hashes (volume, path, size, mtime_ns, blake2b) VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT (volume, path) DO UPDATE SET size = excluded.size,
                 mtime_ns = excluded.mtime_ns, blake2b = excluded.blake2b",
            params![volume, path, size as i64, mtime_ns, blake2b],
        )?;
        Ok(())
    }

    // --- импортированное ---

    /// Файлы тома, уже загруженные на этот сервер (тот же путь, размер и время).
    pub fn imported_keys(
        &self,
        server_id: &str,
        volume: &str,
    ) -> Result<std::collections::HashSet<(String, u64, i64)>> {
        let conn = self.conn();
        let mut stmt =
            conn.prepare("SELECT path, size, mtime_ns FROM imported WHERE server_id = ?1 AND volume = ?2")?;
        let rows = stmt.query_map([server_id, volume], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64, r.get::<_, i64>(2)?))
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn mark_imported(
        &self,
        server_id: &str,
        volume: &str,
        files: &[(String, u64, i64, String)],
        shoot_id: &str,
    ) -> Result<()> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let at = now();
        {
            let mut stmt = tx.prepare(
                "INSERT INTO imported (server_id, volume, path, size, mtime_ns, blake2b, shoot_id, at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                 ON CONFLICT (server_id, volume, path) DO UPDATE SET size = excluded.size,
                     mtime_ns = excluded.mtime_ns, blake2b = excluded.blake2b,
                     shoot_id = excluded.shoot_id, at = excluded.at",
            )?;
            for (path, size, mtime_ns, hash) in files {
                stmt.execute(params![server_id, volume, path, *size as i64, mtime_ns, hash, shoot_id, at])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    // --- серверы ---

    pub fn servers(&self) -> Result<Vec<Server>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, name, url, fingerprint, device_id, device_name, paired_at, last_used_at
             FROM servers ORDER BY last_used_at DESC NULLS LAST, name",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(Server {
                id: r.get(0)?,
                name: r.get(1)?,
                url: r.get(2)?,
                fingerprint: r.get(3)?,
                device_id: r.get(4)?,
                device_name: r.get(5)?,
                paired_at: r.get(6)?,
                last_used_at: r.get(7)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn server(&self, id: &str) -> Result<Option<Server>> {
        Ok(self.servers()?.into_iter().find(|s| s.id == id))
    }

    pub fn put_server(&self, s: &Server) -> Result<()> {
        self.conn().execute(
            "INSERT INTO servers (id, name, url, fingerprint, device_id, device_name, paired_at, last_used_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT (id) DO UPDATE SET name = excluded.name, url = excluded.url,
                 fingerprint = excluded.fingerprint, device_id = excluded.device_id,
                 device_name = excluded.device_name, paired_at = excluded.paired_at,
                 last_used_at = excluded.last_used_at",
            params![s.id, s.name, s.url, s.fingerprint, s.device_id, s.device_name, s.paired_at, s.last_used_at],
        )?;
        Ok(())
    }

    pub fn forget_server(&self, id: &str) -> Result<()> {
        self.conn().execute("DELETE FROM servers WHERE id = ?1", [id])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrations_backup_and_too_new() {
        let dir = tempfile::tempdir().unwrap();
        let s = State::open(dir.path()).unwrap();
        s.set_setting("labels", "ru").unwrap();
        assert_eq!(s.setting("labels").unwrap().as_deref(), Some("ru"));
        drop(s);
        // повторное открытие — без миграций и без копии
        let s = State::open(dir.path()).unwrap();
        assert_eq!(s.setting("labels").unwrap().as_deref(), Some("ru"));
        s.conn().execute_batch("PRAGMA user_version = 99").unwrap();
        drop(s);
        assert!(matches!(State::open(dir.path()), Err(StateError::TooNew { found: 99 })));
    }

    #[test]
    fn hash_cache_and_imported() {
        let s = State::in_memory().unwrap();
        assert_eq!(s.cached_hash("vol", "DCIM/a.jpg", 10, 5).unwrap(), None);
        s.store_hash("vol", "DCIM/a.jpg", 10, 5, "h1").unwrap();
        assert_eq!(s.cached_hash("vol", "DCIM/a.jpg", 10, 5).unwrap().as_deref(), Some("h1"));
        assert_eq!(s.cached_hash("vol", "DCIM/a.jpg", 10, 6).unwrap(), None); // файл изменился
        s.mark_imported("srv", "vol", &[("DCIM/a.jpg".into(), 10, 5, "h1".into())], "sht").unwrap();
        let keys = s.imported_keys("srv", "vol").unwrap();
        assert!(keys.contains(&("DCIM/a.jpg".to_string(), 10, 5)));
        assert!(s.imported_keys("other", "vol").unwrap().is_empty());
    }

    #[test]
    fn servers_roundtrip() {
        let s = State::in_memory().unwrap();
        let srv = Server {
            id: "abc".into(),
            name: "Дом-ПК".into(),
            url: "https://192.168.1.20:8767".into(),
            fingerprint: Some("ff".repeat(32)),
            device_id: Some("dev".into()),
            device_name: Some("Ноутбук".into()),
            paired_at: Some(now()),
            last_used_at: None,
        };
        s.put_server(&srv).unwrap();
        assert_eq!(s.server("abc").unwrap().unwrap(), srv);
        s.forget_server("abc").unwrap();
        assert!(s.servers().unwrap().is_empty());
    }
}
