//! Обнаружение серверов в домашней сети: mDNS `_photoranker._tcp` (docs/DESKTOP.md, раздел 3).
//! Свойства службы: `id` — id сервера, `fp` — первые 16 знаков отпечатка сертификата.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use mdns_sd::{ServiceDaemon, ServiceEvent};
use serde::{Deserialize, Serialize};

pub const SERVICE: &str = "_photoranker._tcp.local.";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Found {
    pub id: String,
    pub name: String,
    pub fp_prefix: String,
    pub port: u16,
    pub addresses: Vec<String>,
}

impl Found {
    /// Адреса для подключения: сначала IPv4 (домашние сети), потом IPv6 без ссылочных.
    pub fn urls(&self) -> Vec<String> {
        let mut v4: Vec<&String> = self.addresses.iter().filter(|a| !a.contains(':')).collect();
        let mut v6: Vec<&String> =
            self.addresses.iter().filter(|a| a.contains(':') && !a.starts_with("fe80")).collect();
        v4.sort();
        v6.sort();
        v4.into_iter()
            .map(|a| format!("https://{a}:{}", self.port))
            .chain(v6.into_iter().map(|a| format!("https://[{a}]:{}", self.port)))
            .collect()
    }

    /// Отпечаток сопряжения совпадает с объявленным началом.
    pub fn matches(&self, fingerprint: &str) -> bool {
        !self.fp_prefix.is_empty() && fingerprint.to_ascii_lowercase().starts_with(&self.fp_prefix.to_ascii_lowercase())
    }
}

/// Серверы сети за `wait`.
pub fn discover(wait: Duration) -> Result<Vec<Found>, String> {
    let daemon = ServiceDaemon::new().map_err(|e| e.to_string())?;
    let rx = daemon.browse(SERVICE).map_err(|e| e.to_string())?;
    let deadline = Instant::now() + wait;
    let mut found: BTreeMap<String, Found> = BTreeMap::new();
    while let Some(left) = deadline.checked_duration_since(Instant::now()) {
        match rx.recv_timeout(left) {
            Ok(ServiceEvent::ServiceResolved(info)) => {
                let props = info.get_properties();
                let id = props.get_property_val_str("id").unwrap_or_default().to_string();
                if id.is_empty() {
                    continue;
                }
                let name =
                    info.get_fullname().strip_suffix(&format!(".{SERVICE}")).unwrap_or(info.get_fullname()).to_string();
                let entry = found.entry(id.clone()).or_insert_with(|| Found {
                    id,
                    name,
                    fp_prefix: props.get_property_val_str("fp").unwrap_or_default().to_string(),
                    port: info.get_port(),
                    addresses: Vec::new(),
                });
                for a in info.get_addresses() {
                    let s = a.to_string();
                    if !entry.addresses.contains(&s) {
                        entry.addresses.push(s);
                    }
                }
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
    let _ = daemon.shutdown();
    Ok(found.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_prefer_ipv4_and_skip_link_local() {
        let f = Found {
            id: "x".into(),
            name: "Дом-ПК".into(),
            fp_prefix: "ABCDEF0123456789".into(),
            port: 8767,
            addresses: vec!["fe80::1".into(), "192.168.1.20".into(), "2001:db8::5".into()],
        };
        assert_eq!(f.urls(), ["https://192.168.1.20:8767", "https://[2001:db8::5]:8767"]);
        assert!(f.matches(&format!("abcdef0123456789{}", "0".repeat(48))));
        assert!(!f.matches(&"0".repeat(64)));
    }
}
