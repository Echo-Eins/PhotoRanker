//! Сопряжение и подключение (docs/DESKTOP.md, раздел 3; docs/SERVER.md, раздел 10).

use serde::{Deserialize, Serialize};

use crate::client::{ApiError, Client, Endpoint};
use crate::lang::tr;
use crate::secrets::{SecretError, Secrets};
use crate::state::{self, Server, State, StateError};

#[derive(Debug, thiserror::Error)]
pub enum PairError {
    #[error(transparent)]
    Api(#[from] ApiError),
    #[error(transparent)]
    State(#[from] StateError),
    #[error(transparent)]
    Secret(#[from] SecretError),
    #[error("{0}")]
    Invalid(String),
}

/// Ссылка сопряжения со страницы сервера (QR, кнопка): `photoranker://pair?code=…&name=…&fp=…&port=…&hosts=…`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairLink {
    pub code: String,
    pub name: String,
    pub fingerprint: Option<String>,
    pub port: Option<u16>,
    pub hosts: Vec<String>,
}

impl PairLink {
    pub fn parse(link: &str) -> Result<PairLink, PairError> {
        let bad = || PairError::Invalid(tr("это не ссылка сопряжения PhotoRanker").into());
        let url = url::Url::parse(link.trim()).map_err(|_| bad())?;
        if url.scheme() != "photoranker" || url.host_str() != Some("pair") {
            return Err(bad());
        }
        let mut out =
            PairLink { code: String::new(), name: String::new(), fingerprint: None, port: None, hosts: vec![] };
        for (k, v) in url.query_pairs() {
            match k.as_ref() {
                "code" => out.code = v.into_owned(),
                "name" => out.name = v.into_owned(),
                "fp" => out.fingerprint = Some(v.to_ascii_lowercase()),
                "port" => out.port = v.parse().ok(),
                "hosts" => out.hosts = v.split(',').filter(|h| !h.is_empty()).map(str::to_string).collect(),
                _ => {}
            }
        }
        if !valid_code(&out.code) {
            return Err(PairError::Invalid(tr("в ссылке нет кода сопряжения").into()));
        }
        if out.fingerprint.as_deref().is_some_and(|f| f.len() != 64 || !f.bytes().all(|b| b.is_ascii_hexdigit())) {
            return Err(PairError::Invalid(tr("отпечаток в ссылке испорчен").into()));
        }
        Ok(out)
    }

    /// Адреса сервера из ссылки.
    pub fn urls(&self) -> Vec<String> {
        let Some(port) = self.port else { return vec![] };
        self.hosts
            .iter()
            .map(|h| if h.contains(':') { format!("https://[{h}]:{port}") } else { format!("https://{h}:{port}") })
            .collect()
    }
}

pub fn valid_code(code: &str) -> bool {
    code.len() == 6 && code.bytes().all(|b| b.is_ascii_digit())
}

#[derive(Deserialize)]
struct Paired {
    device: Device,
    token: String,
}

#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct Device {
    pub id: String,
    pub name: String,
}

#[derive(Deserialize, Debug)]
pub struct ServerInfo {
    pub name: String,
    pub version: String,
    pub server_id: String,
    pub local: bool,
    pub device: Option<Device>,
}

/// Обменять код на токен: соединение — с приколотым `fingerprint` (подтверждённым
/// человеком или пришедшим из ссылки сопряжения). Токен — в хранилище секретов, сервер — в
/// состояние приложения.
pub async fn pair(
    state: &State,
    secrets: &Secrets,
    url: &str,
    fingerprint: &str,
    code: &str,
    device_name: &str,
) -> Result<Server, PairError> {
    if !valid_code(code) {
        return Err(PairError::Invalid(tr("код сопряжения — 6 цифр с экрана сервера").into()));
    }
    let endpoint =
        Endpoint { url: url.trim_end_matches('/').to_string(), fingerprint: Some(fingerprint.to_ascii_lowercase()) };
    let client = Client::new(&endpoint, None)?;
    let body = serde_json::json!({"code": code, "name": device_name, "kind": "app"});
    let paired: Paired = client.post("/api/v1/pair", &body).await?;
    let authed = client.with_token(Some(paired.token.clone()));
    let info: ServerInfo = authed.get("/api/v1/server").await?;
    secrets.set(&info.server_id, &paired.token)?;
    let server = Server {
        id: info.server_id,
        name: info.name,
        url: endpoint.url,
        fingerprint: endpoint.fingerprint,
        device_id: Some(paired.device.id),
        device_name: Some(paired.device.name),
        paired_at: Some(state::now()),
        last_used_at: Some(state::now()),
    };
    state.put_server(&server)?;
    Ok(server)
}

/// Сервер этого компьютера (`http://127.0.0.1:порт`): без сопряжения — владелец.
pub async fn connect_local(state: &State, url: &str) -> Result<Server, PairError> {
    let endpoint = Endpoint { url: url.trim_end_matches('/').to_string(), fingerprint: None };
    if !crate::client::is_loopback_url(&endpoint.url) {
        return Err(PairError::Invalid(tr("без сопряжения — только сервер этого компьютера").into()));
    }
    let info: ServerInfo = Client::new(&endpoint, None)?.get("/api/v1/server").await?;
    if !info.local {
        return Err(PairError::Invalid(tr("сервер не признал этот компьютер своим").into()));
    }
    let server = Server {
        id: info.server_id,
        name: info.name,
        url: endpoint.url,
        fingerprint: None,
        device_id: None,
        device_name: None,
        paired_at: None,
        last_used_at: Some(state::now()),
    };
    state.put_server(&server)?;
    Ok(server)
}

/// Клиент сопряжённого сервера.
pub fn client_for(server: &Server, secrets: &Secrets) -> Result<Client, PairError> {
    let token =
        if server.fingerprint.is_some() { Some(secrets.get(&server.id)?.ok_or(ApiError::Unauthorized)?) } else { None };
    let endpoint = Endpoint { url: server.url.clone(), fingerprint: server.fingerprint.clone() };
    Ok(Client::new(&endpoint, token)?)
}

/// Сервер сменил адрес (DHCP): тот же id и тот же отпечаток — новый адрес запоминается.
pub fn moved(state: &State, server: &Server, url: &str) -> Result<Server, PairError> {
    let mut s = server.clone();
    s.url = url.trim_end_matches('/').to_string();
    state.put_server(&s)?;
    Ok(s)
}

/// Выйти: отозвать себя на сервере (если он доступен), удалить токен и сервер.
pub async fn forget(state: &State, secrets: &Secrets, server: &Server) -> Result<(), PairError> {
    if let (Some(device), Ok(client)) = (&server.device_id, client_for(server, secrets)) {
        let _ = client.delete::<serde_json::Value>(&format!("/api/v1/devices/{device}")).await;
    }
    secrets.delete(&server.id)?;
    state.forget_server(&server.id)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_link_parsing() {
        let fp = "ab".repeat(32);
        let link = PairLink::parse(&format!(
            "photoranker://pair?code=123456&name=%D0%94%D0%BE%D0%BC-%D0%9F%D0%9A&fp={}&port=8767&hosts=192.168.1.20,fd00::2",
            fp.to_uppercase()
        ))
        .unwrap();
        assert_eq!(link.code, "123456");
        assert_eq!(link.name, "Дом-ПК");
        assert_eq!(link.fingerprint.as_deref(), Some(fp.as_str()));
        assert_eq!(link.urls(), ["https://192.168.1.20:8767", "https://[fd00::2]:8767"]);
        assert!(PairLink::parse("https://evil/pair?code=123456").is_err());
        assert!(PairLink::parse("photoranker://pair?code=12").is_err());
        assert!(PairLink::parse("photoranker://pair?code=123456&fp=zz").is_err());
        assert!(valid_code("000123") && !valid_code("12345a"));
    }
}
