//! Местный посредник окна (docs/DESKTOP.md, раздел 2): `http://127.0.0.1:<порт>/` → сервер.
//!
//! Окно открывает посредника, а не сервер: WebView не нужно принимать самоподписанный
//! сертификат (прикол — в клиенте ядра), токен устройства не попадает в страницу, поток
//! событий SSE идёт насквозь. Защита: только 127.0.0.1; `Host` — ровно адрес посредника
//! (против DNS-подмены); вход — по секрету запуска (cookie `HttpOnly`, `SameSite=Strict`),
//! без него — 403; чужие `Authorization` и `Cookie` отбрасываются.

use std::net::SocketAddr;
use std::sync::{Arc, RwLock};

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::TryStreamExt;
use photoranker_desktop::client::{Client, LANG_HEADER};

use crate::lang::{self, Lang, tr};

pub const COOKIE: &str = "pr_session";
/// Cookie языка страницы (src/photoranker/web/static/ui/i18n.js).
const LANG_COOKIE: &str = "photoranker_lang";
/// Секрет запуска в заголовке — для запросов не из страницы (обновление приложения).
pub const KEY_HEADER: &str = "x-pr-key";

/// Куда пересылать: клиент ядра (прикол и токен) — None, пока не подключились.
#[derive(Clone)]
pub struct Target {
    pub client: Client,
    pub server_id: String,
}

pub struct Proxy {
    pub port: u16,
    pub secret: String,
    pub target: RwLock<Option<Target>>,
    /// Куда отправить окно, когда сервер сказал «нужно сопряжение» (адрес стартовой страницы).
    pub start_url: String,
    pub on_unauthorized: Box<dyn Fn(&str) + Send + Sync>,
}

impl Proxy {
    pub fn origin(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn enter_url(&self) -> String {
        format!("{}/__pr/enter?k={}", self.origin(), self.secret)
    }
}

/// Поднять посредника на `preferred` (тот же origin — те же настройки страницы в
/// `localStorage`), занят — на любом свободном порту.
pub async fn start(
    preferred: u16,
    start_url: String,
    on_unauthorized: Box<dyn Fn(&str) + Send + Sync>,
) -> std::io::Result<Arc<Proxy>> {
    let listener = match tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], preferred))).await {
        Ok(l) if preferred != 0 => l,
        _ => tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).await?,
    };
    let port = listener.local_addr()?.port();
    let secret: String = (0..32).map(|_| format!("{:02x}", rand::random::<u8>())).collect();
    let proxy = Arc::new(Proxy { port, secret, target: RwLock::new(None), start_url, on_unauthorized });
    let app = axum::Router::new().fallback(handle).with_state(proxy.clone());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(proxy)
}

fn cookie(headers: &HeaderMap, name: &str) -> Option<String> {
    headers.get_all(header::COOKIE).iter().filter_map(|v| v.to_str().ok()).flat_map(|v| v.split(';')).find_map(|kv| {
        let (k, v) = kv.trim().split_once('=')?;
        (k == name).then(|| v.to_string())
    })
}

fn cookie_secret(headers: &HeaderMap) -> Option<String> {
    cookie(headers, COOKIE)
}

/// Язык страницы для сервера: cookie страницы посредник не пересылает — язык идёт
/// заголовком; без cookie — язык приложения.
fn page_lang(headers: &HeaderMap) -> Lang {
    cookie(headers, LANG_COOKIE).and_then(|c| Lang::parse(&c)).unwrap_or_else(lang::current)
}

fn constant_eq(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn text(status: StatusCode, msg: &str) -> Response {
    (status, [(header::CONTENT_TYPE, "text/plain; charset=utf-8")], msg.to_string()).into_response()
}

const HOP_BY_HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
];

async fn handle(State(p): State<Arc<Proxy>>, req: Request) -> Response {
    // Host — ровно адрес посредника: страница с чужого имени, указывающего на 127.0.0.1
    // (DNS-подмена), сюда не попадёт
    let host_ok =
        req.headers().get(header::HOST).and_then(|h| h.to_str().ok()) == Some(&format!("127.0.0.1:{}", p.port));
    if !host_ok {
        return text(StatusCode::FORBIDDEN, tr("чужой адрес"));
    }
    let path = req.uri().path().to_string();
    if path == "/__pr/enter" {
        let k = req.uri().query().unwrap_or("").split('&').find_map(|kv| kv.strip_prefix("k=")).unwrap_or("");
        if !constant_eq(k, &p.secret) {
            return text(StatusCode::FORBIDDEN, tr("нет входа"));
        }
        // cookie SameSite=Strict не уходит в переходе, начатом на другом сайте (стартовая
        // страница — свой origin Tauri), даже после переадресации: на «/» переходит уже
        // страница посредника
        let cookie = format!("{COOKIE}={}; Path=/; HttpOnly; SameSite=Strict", p.secret);
        let page = "<!doctype html><meta charset=\"utf-8\"><meta http-equiv=\"refresh\" content=\"0;url=/\"><title>PhotoRanker</title>";
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-store")
            .header(header::SET_COOKIE, cookie)
            .body(Body::from(page))
            .unwrap_or_else(|_| text(StatusCode::INTERNAL_SERVER_ERROR, tr("ответ")));
    }
    let authed = cookie_secret(req.headers()).is_some_and(|c| constant_eq(&c, &p.secret))
        || req.headers().get(KEY_HEADER).and_then(|v| v.to_str().ok()).is_some_and(|k| constant_eq(k, &p.secret));
    if !authed {
        return text(StatusCode::FORBIDDEN, tr("нет входа: страницу открывает приложение PhotoRanker"));
    }
    // страница сопряжения браузера — не для приложения: обратно на стартовую
    if path == "/pair" {
        return Response::builder()
            .status(StatusCode::SEE_OTHER)
            .header(header::LOCATION, format!("{}?reason=pair", p.start_url))
            .body(Body::empty())
            .unwrap_or_else(|_| text(StatusCode::INTERNAL_SERVER_ERROR, tr("ответ")));
    }
    let Some(target) = p.target.read().unwrap_or_else(|e| e.into_inner()).clone() else {
        return text(StatusCode::SERVICE_UNAVAILABLE, tr("приложение не подключено к серверу"));
    };
    let pq = req.uri().path_and_query().map(|x| x.as_str().to_string()).unwrap_or_else(|| "/".into());
    let url = format!("{}{}", target.client.base(), pq);
    let method = reqwest::Method::from_bytes(req.method().as_str().as_bytes()).unwrap_or(reqwest::Method::GET);
    let mut headers = reqwest::header::HeaderMap::new();
    for (k, v) in req.headers() {
        let name = k.as_str();
        if HOP_BY_HOP.contains(&name)
            || name == "cookie"
            || name == "authorization"
            || name == KEY_HEADER
            || name == "origin"
            || name == "referer"
        {
            continue;
        }
        if let (Ok(n), Ok(v)) = (
            reqwest::header::HeaderName::from_bytes(name.as_bytes()),
            reqwest::header::HeaderValue::from_bytes(v.as_bytes()),
        ) {
            headers.append(n, v);
        }
    }
    // язык страницы — серверу (страница может прислать и свой заголовок)
    if !headers.contains_key(LANG_HEADER)
        && let Ok(v) = reqwest::header::HeaderValue::from_str(page_lang(req.headers()).code())
    {
        headers.insert(LANG_HEADER, v);
    }
    // свой origin — серверу: адрес файла обновления в ответе он строит через посредника
    if let Ok(v) = reqwest::header::HeaderValue::from_str(&p.origin()) {
        headers.insert("x-photoranker-origin", v);
    }
    if let Some(token) = target.client.token()
        && let Ok(v) = reqwest::header::HeaderValue::from_str(&format!("Bearer {token}"))
    {
        headers.insert(reqwest::header::AUTHORIZATION, v);
    }
    let body = reqwest::Body::wrap_stream(req.into_body().into_data_stream());
    let sent = target.client.http().request(method, &url).headers(headers).body(body).send().await;
    let resp = match sent {
        Ok(r) => r,
        Err(e) => {
            let pinned = {
                let mut s: Option<&(dyn std::error::Error + 'static)> = Some(&e);
                let mut found = false;
                while let Some(x) = s {
                    if x.to_string().contains("pinning") {
                        found = true;
                    }
                    s = x.source();
                }
                found
            };
            return text(
                StatusCode::BAD_GATEWAY,
                if pinned {
                    tr("сертификат сервера не тот, что при сопряжении")
                } else {
                    tr("сервер не отвечает")
                },
            );
        }
    };
    if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
        (p.on_unauthorized)(&target.server_id);
    }
    let mut out = Response::builder().status(resp.status().as_u16());
    for (k, v) in resp.headers() {
        let name = k.as_str();
        if HOP_BY_HOP.contains(&name) || name == "set-cookie" {
            continue;
        }
        if let (Ok(n), Ok(v)) = (HeaderName::from_bytes(name.as_bytes()), HeaderValue::from_bytes(v.as_bytes())) {
            out = out.header(n, v);
        }
    }
    let stream = resp.bytes_stream().map_err(std::io::Error::other);
    out.body(Body::from_stream(stream)).unwrap_or_else(|_| text(StatusCode::BAD_GATEWAY, tr("ответ сервера")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cookie_parsing() {
        let mut h = HeaderMap::new();
        h.insert(header::COOKIE, HeaderValue::from_static("a=1; pr_session=abc; photoranker_lang=en"));
        assert_eq!(cookie_secret(&h).as_deref(), Some("abc"));
        assert_eq!(page_lang(&h), Lang::En);
        assert!(constant_eq("abc", "abc") && !constant_eq("abc", "abd") && !constant_eq("ab", "abc"));
    }
}
