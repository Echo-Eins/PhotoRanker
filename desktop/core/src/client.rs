//! API v1 сервера (docs/SERVER.md): HTTPS с сертификатом, приколотым при сопряжении, токен
//! устройства, ошибки сервера словами (docs/DESKTOP.md, раздел 3).
//!
//! Прикол: сертификат сервера самоподписанный, доверие к нему — от сопряжения, а не от
//! цепочки и имени. Проверяется равенство SHA-256 DER-кодировки отпечатку, а подписи
//! рукопожатия — как обычно (ключ сертификата у собеседника действительно есть).

use std::sync::{Arc, Mutex, Once};
use std::time::Duration;

use futures_util::StreamExt;
use reqwest::{Method, StatusCode, header};
use rustls::DigitallySignedStruct;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, verify_tls12_signature, verify_tls13_signature};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::lang::{self, Lang, tr, trf};

/// Заголовок против CSRF: без него сервер не примет изменяющий запрос (docs/SERVER.md, 10).
pub const CSRF_HEADER: &str = "X-PhotoRanker";
/// Язык ответов сервера (docs/I18N.md): ошибки, имена групп, причины решений в манифесте.
pub const LANG_HEADER: &str = "x-photoranker-lang";

#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    #[error("{}", trf("сервер не отвечает: {e}", &[("e", .0)]))]
    Network(String),
    #[error("{}", tr("сертификат сервера не тот, что при сопряжении: подмена или сервер переустановлен"))]
    Pinning,
    #[error("{}", tr("нужно сопряжение заново: сервер не принял токен устройства"))]
    Unauthorized,
    #[error("{message}")]
    Status { status: u16, message: String, retry_after: Option<u64>, upload_offset: Option<u64> },
    #[error("{}", trf("ответ сервера не разобрать: {e}", &[("e", .0)]))]
    Decode(String),
}

impl ApiError {
    pub fn status(&self) -> Option<u16> {
        match self {
            ApiError::Status { status, .. } => Some(*status),
            ApiError::Unauthorized => Some(401),
            _ => None,
        }
    }

    /// Стоит ли повторить: сеть, таймаут, перегрузка, ошибки сервера 5xx.
    pub fn transient(&self) -> bool {
        match self {
            ApiError::Network(_) => true,
            ApiError::Status { status, .. } => matches!(status, 408 | 429 | 500..=599),
            _ => false,
        }
    }
}

pub type Result<T> = std::result::Result<T, ApiError>;

/// Провайдер криптографии rustls — ring (один раз на процесс): reqwest собран без своего.
pub fn install_crypto() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

fn provider() -> Arc<CryptoProvider> {
    install_crypto();
    CryptoProvider::get_default().cloned().unwrap_or_else(|| Arc::new(rustls::crypto::ring::default_provider()))
}

/// SHA-256 DER сертификата строчными шестнадцатеричными — как `tls.Certificate.fingerprint`.
pub fn fingerprint(der: &[u8]) -> String {
    hex(&Sha256::digest(der))
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Отпечаток группами по 4 знака — для сверки глазами с экраном сервера.
pub fn fingerprint_text(fp: &str) -> String {
    fp.as_bytes().chunks(4).map(|c| String::from_utf8_lossy(c).into_owned()).collect::<Vec<_>>().join(" ")
}

fn constant_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Проверка сертификата: приколотый отпечаток (Some) или «запомнить любой» (None — только
/// для показа отпечатка человеку до сопряжения; по такому соединению ничего тайного не идёт).
#[derive(Debug)]
struct Pinned {
    expected: Option<String>,
    seen: Mutex<Option<String>>,
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for Pinned {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, rustls::Error> {
        let got = fingerprint(end_entity.as_ref());
        *self.seen.lock().unwrap_or_else(|e| e.into_inner()) = Some(got.clone());
        match &self.expected {
            None => Ok(ServerCertVerified::assertion()),
            Some(exp) if constant_eq(exp.to_ascii_lowercase().as_bytes(), got.as_bytes()) => {
                Ok(ServerCertVerified::assertion())
            }
            Some(_) => Err(rustls::Error::General("pinning".into())),
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(message, cert, dss, &self.provider.signature_verification_algorithms)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(message, cert, dss, &self.provider.signature_verification_algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.provider.signature_verification_algorithms.supported_schemes()
    }
}

/// Как обращаться к серверу.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Endpoint {
    /// `https://адрес:порт` (сеть) или `http://127.0.0.1:порт` (этот компьютер).
    pub url: String,
    /// Приколотый отпечаток; у `http://127.0.0.1` — None.
    pub fingerprint: Option<String>,
}

impl Endpoint {
    pub fn is_https(&self) -> bool {
        self.url.starts_with("https://")
    }
}

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    base: String,
    token: Option<String>,
    /// Язык ответов; None — текущий язык приложения.
    lang: Option<Lang>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct Health {
    pub status: String,
    pub version: String,
    pub name: String,
}

/// Что сервер знает об объекте загрузки.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectStatus {
    pub offset: u64,
    pub state: String,
    pub length: Option<u64>,
}

impl Client {
    /// Клиент сервера. Для HTTPS отпечаток обязателен: без прикола запросы с токеном не
    /// уходят никуда.
    pub fn new(endpoint: &Endpoint, token: Option<String>) -> Result<Client> {
        let (http, _) = build(endpoint, endpoint.fingerprint.clone(), false)?;
        Ok(Client { http, base: endpoint.url.trim_end_matches('/').to_string(), token, lang: None })
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    pub fn token(&self) -> Option<&str> {
        self.token.as_deref()
    }

    pub fn with_token(&self, token: Option<String>) -> Client {
        Client { token, ..self.clone() }
    }

    /// Ответы на заданном языке, а не на текущем (манифест прежней раскладки).
    pub fn with_lang(&self, lang: Lang) -> Client {
        Client { lang: Some(lang), ..self.clone() }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    fn request(&self, method: Method, path: &str) -> reqwest::RequestBuilder {
        let mut rb = self.http.request(method.clone(), self.url(path));
        if let Some(t) = &self.token {
            rb = rb.bearer_auth(t);
        }
        if method != Method::GET && method != Method::HEAD {
            rb = rb.header(CSRF_HEADER, "1");
        }
        rb.header(LANG_HEADER, self.lang.unwrap_or_else(lang::current).code())
    }

    async fn send(&self, rb: reqwest::RequestBuilder) -> Result<reqwest::Response> {
        let resp = rb.send().await.map_err(|e| self.network(e))?;
        check(resp).await
    }

    fn network(&self, e: reqwest::Error) -> ApiError {
        // отказ прикола rustls приходит как ошибка соединения — узнаём по своему тексту
        let mut src: Option<&(dyn std::error::Error + 'static)> = Some(&e);
        while let Some(err) = src {
            if err.to_string().contains("pinning") {
                return ApiError::Pinning;
            }
            src = err.source();
        }
        ApiError::Network(describe(&e))
    }

    pub async fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        json(self.send(self.request(Method::GET, path)).await?).await
    }

    pub async fn post<B: Serialize + ?Sized, T: DeserializeOwned>(&self, path: &str, body: &B) -> Result<T> {
        json(self.send(self.request(Method::POST, path).json(body)).await?).await
    }

    pub async fn put<B: Serialize + ?Sized, T: DeserializeOwned>(&self, path: &str, body: &B) -> Result<T> {
        json(self.send(self.request(Method::PUT, path).json(body)).await?).await
    }

    pub async fn delete<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        json(self.send(self.request(Method::DELETE, path)).await?).await
    }

    /// Сырой ответ (CSV, превью): проверенный по статусу.
    pub async fn get_bytes(&self, path: &str) -> Result<Vec<u8>> {
        let resp = self.send(self.request(Method::GET, path)).await?;
        resp.bytes().await.map(|b| b.to_vec()).map_err(|e| ApiError::Network(describe(&e)))
    }

    /// GET, который можно повторить: обрыв связи посреди ответа и временные ответы сервера
    /// (5xx, 408, 429) — до READ_ATTEMPTS попыток с паузой 0,5, 1, 2… с. Для того, что качается
    /// целиком (манифест, его CSV): одна оборванная передача не обрывает раскладку.
    pub async fn get_retrying<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        retrying(|| self.get(path)).await
    }

    pub async fn get_bytes_retrying(&self, path: &str) -> Result<Vec<u8>> {
        retrying(|| self.get_bytes(path)).await
    }

    pub async fn health(&self) -> Result<Health> {
        self.get("/api/v1/health").await
    }

    /// Состояние объекта загрузки (`HEAD /api/v1/objects/{id}`).
    pub async fn object_status(&self, id: &str) -> Result<ObjectStatus> {
        let resp = self.send(self.request(Method::HEAD, &format!("/api/v1/objects/{id}"))).await?;
        let h = resp.headers();
        Ok(ObjectStatus {
            offset: header_u64(h, "upload-offset").unwrap_or(0),
            state: h.get("upload-state").and_then(|v| v.to_str().ok()).unwrap_or("").to_string(),
            length: header_u64(h, "upload-length"),
        })
    }

    /// Кусок объекта: байты `start..start+data.len()` из `total`. Ответ — принятое смещение.
    pub async fn put_chunk(&self, id: &str, start: u64, total: u64, data: Vec<u8>) -> Result<u64> {
        let end = start + data.len() as u64;
        let range =
            if data.is_empty() { format!("bytes */{total}") } else { format!("bytes {start}-{}/{total}", end - 1) };
        let rb = self
            .request(Method::PUT, &format!("/api/v1/objects/{id}"))
            .header(header::CONTENT_RANGE, range)
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .timeout(Duration::from_secs(600))
            .body(data);
        let resp = self.send(rb).await?;
        Ok(header_u64(resp.headers(), "upload-offset").unwrap_or(end))
    }

    /// Поток событий сервера (SSE) с номера `last_id`.
    pub async fn events(&self, last_id: Option<&str>) -> Result<EventStream> {
        let mut rb = self
            .request(Method::GET, "/api/v1/events")
            .header(header::ACCEPT, "text/event-stream")
            .timeout(Duration::from_secs(24 * 3600));
        if let Some(id) = last_id {
            rb = rb.header("Last-Event-ID", id);
        }
        let resp = self.send(rb).await?;
        Ok(EventStream { inner: Box::pin(resp.bytes_stream()), buf: Vec::new(), last_id: last_id.map(str::to_string) })
    }

    /// Сырой reqwest-клиент с тем же приколом — посреднику окна (app).
    pub fn http(&self) -> &reqwest::Client {
        &self.http
    }
}

fn build(endpoint: &Endpoint, expected: Option<String>, probe: bool) -> Result<(reqwest::Client, Option<Arc<Pinned>>)> {
    install_crypto();
    let mut builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(90))
        .pool_idle_timeout(Duration::from_secs(60))
        .user_agent(concat!("photoranker-desktop/", env!("CARGO_PKG_VERSION")))
        .no_proxy(); // домашняя сеть: системный прокси увёл бы запросы наружу
    let mut pinned = None;
    if endpoint.is_https() {
        if expected.is_none() && !probe {
            return Err(ApiError::Pinning);
        }
        let verifier = Arc::new(Pinned { expected, seen: Mutex::new(None), provider: provider() });
        let mut config = rustls::ClientConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .map_err(|e| ApiError::Network(e.to_string()))?
            .dangerous()
            .with_custom_certificate_verifier(verifier.clone())
            .with_no_client_auth();
        config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        builder = builder.tls_backend_preconfigured(config);
        pinned = Some(verifier);
    } else if !is_loopback_url(&endpoint.url) {
        // токен по открытому HTTP в сети не отправляется никогда
        return Err(ApiError::Network(tr("по сети — только HTTPS").into()));
    }
    let http = builder.build().map_err(|e| ApiError::Network(describe(&e)))?;
    Ok((http, pinned))
}

/// `http://127.0.0.1…`, `http://localhost…`, `http://[::1]…`.
pub fn is_loopback_url(url: &str) -> bool {
    let rest = url.strip_prefix("http://").unwrap_or("");
    let host = if let Some(r) = rest.strip_prefix('[') {
        r.split(']').next().unwrap_or("")
    } else {
        rest.split([':', '/']).next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// Отпечаток сертификата сервера и его имя — до сопряжения, чтобы человек сверил отпечаток
/// с экраном сервера. По этому соединению идёт только открытый `GET /api/v1/health`.
pub async fn probe(url: &str) -> Result<(String, Health)> {
    let endpoint = Endpoint { url: url.to_string(), fingerprint: None };
    let (http, pinned) = build(&endpoint, None, true)?;
    let resp = http
        .get(format!("{}/api/v1/health", url.trim_end_matches('/')))
        .send()
        .await
        .map_err(|e| ApiError::Network(describe(&e)))?;
    let health: Health = json(check(resp).await?).await?;
    let seen = pinned
        .and_then(|p| p.seen.lock().unwrap_or_else(|e| e.into_inner()).clone())
        .ok_or_else(|| ApiError::Network(tr("сертификат не получен").into()))?;
    Ok((seen, health))
}

fn header_u64(h: &header::HeaderMap, name: &str) -> Option<u64> {
    h.get(name)?.to_str().ok()?.trim().parse().ok()
}

fn describe(e: &reqwest::Error) -> String {
    let mut text = e.to_string();
    let mut src = std::error::Error::source(e);
    while let Some(s) = src {
        text = format!("{text}: {s}");
        src = s.source();
    }
    text
}

async fn check(resp: reqwest::Response) -> Result<reqwest::Response> {
    let status = resp.status();
    if status.is_success() || status == StatusCode::NOT_MODIFIED {
        return Ok(resp);
    }
    if status == StatusCode::UNAUTHORIZED {
        return Err(ApiError::Unauthorized);
    }
    let retry_after = header_u64(resp.headers(), "retry-after");
    let upload_offset = header_u64(resp.headers(), "upload-offset");
    let text = resp.text().await.unwrap_or_default();
    let message = serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .and_then(|v| {
            v.get("error").and_then(|e| e.as_str()).map(str::to_string).or_else(|| match v.get("detail") {
                Some(serde_json::Value::String(s)) => Some(s.clone()),
                Some(serde_json::Value::Array(items)) => Some(
                    items.iter().filter_map(|i| i.get("msg").and_then(|m| m.as_str())).collect::<Vec<_>>().join("; "),
                ),
                _ => None,
            })
        })
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| {
            if text.is_empty() { trf("ошибка {status}", &[("status", &status.as_u16())]) } else { text.clone() }
        });
    Err(ApiError::Status { status: status.as_u16(), message, retry_after, upload_offset })
}

const READ_ATTEMPTS: u32 = 5;

async fn retrying<T, F, Fut>(mut call: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    let mut delay = Duration::from_millis(500);
    for _ in 1..READ_ATTEMPTS {
        match call().await {
            Err(e) if e.transient() => {
                tokio::time::sleep(delay).await;
                delay *= 2;
            }
            done => return done,
        }
    }
    call().await
}

async fn json<T: DeserializeOwned>(resp: reqwest::Response) -> Result<T> {
    let bytes = resp.bytes().await.map_err(|e| ApiError::Network(describe(&e)))?;
    serde_json::from_slice(&bytes).map_err(|e| ApiError::Decode(e.to_string()))
}

/// Событие сервера.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub id: Option<String>,
    pub kind: String,
    pub data: String,
}

pub struct EventStream {
    inner: std::pin::Pin<Box<dyn futures_util::Stream<Item = reqwest::Result<bytes::Bytes>> + Send>>,
    buf: Vec<u8>,
    last_id: Option<String>,
}

impl EventStream {
    /// Следующее событие; None — сервер закрыл поток (переподключаться с `last_id`).
    pub async fn next(&mut self) -> Result<Option<Event>> {
        loop {
            if let Some(event) = take_event(&mut self.buf) {
                if let Some(id) = &event.id {
                    self.last_id = Some(id.clone());
                }
                if event.kind.is_empty() && event.data.is_empty() {
                    continue; // пульс-комментарий
                }
                return Ok(Some(event));
            }
            match self.inner.next().await {
                Some(Ok(chunk)) => self.buf.extend_from_slice(&chunk),
                Some(Err(e)) => return Err(ApiError::Network(describe(&e))),
                None => return Ok(None),
            }
        }
    }

    pub fn last_id(&self) -> Option<&str> {
        self.last_id.as_deref()
    }
}

/// Разбор одного события SSE из буфера (до пустой строки; строки — `\n` или `\r\n`).
fn take_event(buf: &mut Vec<u8>) -> Option<Event> {
    let end = find_block_end(buf)?;
    let block: Vec<u8> = buf.drain(..end).collect();
    let text = String::from_utf8_lossy(&block).replace("\r\n", "\n");
    let mut event = Event { id: None, kind: String::new(), data: String::new() };
    let mut data = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        let (field, value) = line.split_once(':').map_or((line, ""), |(f, v)| (f, v.strip_prefix(' ').unwrap_or(v)));
        match field {
            "id" => event.id = Some(value.to_string()),
            "event" => event.kind = value.to_string(),
            "data" => data.push(value.to_string()),
            _ => {}
        }
    }
    event.data = data.join("\n");
    if !event.data.is_empty() && event.kind.is_empty() {
        event.kind = "message".into();
    }
    Some(event)
}

fn find_block_end(buf: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i < buf.len() {
        if buf[i..].starts_with(b"\r\n\r\n") {
            return Some(i + 4);
        }
        if buf[i..].starts_with(b"\n\n") {
            return Some(i + 2);
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_parsing() {
        let mut buf = b": ping\n\nid: 7\nevent: job\ndata: {\"a\":1}\n\nid: 8\r\nevent: revision\r\ndata: x\r\ndata: y\r\n\r\npart".to_vec();
        let ping = take_event(&mut buf).unwrap();
        assert!(ping.kind.is_empty() && ping.data.is_empty());
        let e = take_event(&mut buf).unwrap();
        assert_eq!((e.id.as_deref(), e.kind.as_str(), e.data.as_str()), (Some("7"), "job", "{\"a\":1}"));
        let e = take_event(&mut buf).unwrap();
        assert_eq!((e.kind.as_str(), e.data.as_str()), ("revision", "x\ny"));
        assert!(take_event(&mut buf).is_none());
        assert_eq!(buf, b"part");
    }

    #[test]
    fn loopback_and_fingerprint_text() {
        assert!(is_loopback_url("http://127.0.0.1:8766"));
        assert!(is_loopback_url("http://localhost:8766/"));
        assert!(is_loopback_url("http://[::1]:8766"));
        assert!(!is_loopback_url("http://192.168.1.2:8766"));
        assert!(!is_loopback_url("http://127.0.0.1.evil.com"));
        assert_eq!(fingerprint_text("abcdef0123"), "abcd ef01 23");
        // HTTP в сеть и HTTPS без прикола — отказ, а не запрос
        assert!(Client::new(&Endpoint { url: "http://192.168.1.2:8766".into(), fingerprint: None }, None).is_err());
        assert!(matches!(
            Client::new(&Endpoint { url: "https://192.168.1.2:8767".into(), fingerprint: None }, None),
            Err(ApiError::Pinning)
        ));
    }
}
