//! Манифест v1 (docs/PLATFORM.md, раздел 4; docs/SERVER.md, раздел 8): то, что раскладке и
//! XMP нужно из ответа сервера, — типами; остальное лежит в `raw` и пишется в отчёт как
//! пришло. Неизвестные поля и значения открытых перечислений не ломают разбор: сервер новее
//! приложения — нормальная ситуация.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::lang::trf;

pub const SCHEMA: &str = "photoranker.manifest/1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub revision: i64,
    pub base_revision: Option<i64>,
    pub shoot: Shoot,
    pub groups: Vec<Group>,
    pub photos: Vec<Photo>,
    pub removed: Removed,
    #[serde(skip)]
    pub raw: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Shoot {
    pub id: String,
    pub name: String,
    pub first: Option<String>,
    pub last: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Removed {
    pub photos: Vec<String>,
    pub groups: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Group {
    pub id: String,
    pub kind: String,
    pub name: String,
    pub parent: Option<String>,
    pub size: i64,
    pub cover: Option<String>,
    #[serde(default)]
    pub time: Option<GroupTime>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupTime {
    pub first: Option<String>,
    pub last: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Photo {
    pub photo_id: String,
    pub revision: i64,
    pub client: Option<Client>,
    pub image: Image,
    pub capture: Capture,
    pub decision: Decision,
    pub series: Option<Series>,
    #[serde(default)]
    pub findings: Vec<Finding>,
    #[serde(default)]
    pub subjects: Option<Vec<Subject>>,
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub groups: Vec<String>,
    pub duplicate_of: Option<String>,
    pub place: Option<Place>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Client {
    pub files: Vec<File>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct File {
    pub path: String,
    /// primary, copy, raw (открытое перечисление).
    pub role: String,
    pub size: i64,
    pub mtime: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Image {
    pub format: String,
    pub source: String,
    pub width: i64,
    pub height: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Capture {
    pub time: Option<String>,
    pub time_zone: Option<String>,
    pub camera: Option<String>,
    pub lens: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Decision {
    /// best, keep, review, reject, duplicate.
    pub value: String,
    /// Итоговые звёзды: −1 у брака, 0…5.
    pub rating: i64,
    pub color: Option<String>,
    pub source: String,
    pub system: SystemDecision,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemDecision {
    pub value: String,
    pub score: Option<f64>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Series {
    pub id: String,
    pub position: i64,
    pub size: i64,
    pub best: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Finding {
    pub code: String,
    pub effect: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Subject {
    pub index: i64,
    pub kind: String,
    pub label: String,
    #[serde(rename = "box")]
    pub bbox: [i64; 4],
    pub face: Option<[i64; 4]>,
    pub person: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Place {
    pub id: String,
    pub name: String,
}

#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("{}", trf("манифест не разобрать: {e}", &[("e", .0)]))]
    Decode(#[from] serde_json::Error),
    #[error("{}", trf("манифест другой версии: {schema} (приложение понимает {have})", &[("schema", .0), ("have", &SCHEMA)]))]
    Schema(String),
    #[error("{}", trf("разница с ревизии {base} не подходит к манифесту ревизии {have}", &[("base", .base), ("have", .have)]))]
    Base { base: i64, have: i64 },
}

impl Manifest {
    pub fn parse(bytes: &[u8]) -> Result<Manifest, ManifestError> {
        let raw: serde_json::Value = serde_json::from_slice(bytes)?;
        Manifest::from_value(raw)
    }

    pub fn from_value(raw: serde_json::Value) -> Result<Manifest, ManifestError> {
        let mut m: Manifest = serde_json::from_value(raw.clone())?;
        if m.schema != SCHEMA {
            return Err(ManifestError::Schema(m.schema));
        }
        m.raw = raw;
        Ok(m)
    }

    pub fn group(&self, id: &str) -> Option<&Group> {
        self.groups.iter().find(|g| g.id == id)
    }

    pub fn groups_by_id(&self) -> BTreeMap<&str, &Group> {
        self.groups.iter().map(|g| (g.id.as_str(), g)).collect()
    }

    /// Применить разницу (`?since=ревизия`): кадры и группы заменяются по id, убранные —
    /// уходят; ревизия — разницы. Разница не с той ревизии — ошибка (нужен целый манифест).
    pub fn apply(&mut self, diff: Manifest) -> Result<(), ManifestError> {
        let base = diff.base_revision.unwrap_or(-1);
        if base != self.revision {
            return Err(ManifestError::Base { base, have: self.revision });
        }
        let removed_p: std::collections::HashSet<&str> = diff.removed.photos.iter().map(String::as_str).collect();
        let removed_g: std::collections::HashSet<&str> = diff.removed.groups.iter().map(String::as_str).collect();
        self.photos.retain(|p| !removed_p.contains(p.photo_id.as_str()));
        self.groups.retain(|g| !removed_g.contains(g.id.as_str()));
        for p in diff.photos {
            match self.photos.iter_mut().find(|x| x.photo_id == p.photo_id) {
                Some(slot) => *slot = p,
                None => self.photos.push(p),
            }
        }
        for g in diff.groups {
            match self.groups.iter_mut().find(|x| x.id == g.id) {
                Some(slot) => *slot = g,
                None => self.groups.push(g),
            }
        }
        self.revision = diff.revision;
        self.shoot = diff.shoot;
        // сырой вид — тоже целый: кадры и группы по итогу
        let photos = raw_list(&self.raw_items("photos", "photo_id"), &diff.raw, "photos", "photo_id", &removed_p);
        let groups = raw_list(&self.raw_items("groups", "id"), &diff.raw, "groups", "id", &removed_g);
        let revision = self.revision;
        if let serde_json::Value::Object(map) = &mut self.raw {
            map.insert("revision".into(), revision.into());
            map.insert("base_revision".into(), serde_json::Value::Null);
            map.insert("photos".into(), photos);
            map.insert("groups".into(), groups);
            if let Some(shoot) = diff.raw.get("shoot") {
                map.insert("shoot".into(), shoot.clone());
            }
        }
        Ok(())
    }

    fn raw_items(&self, key: &str, id: &str) -> Vec<(String, serde_json::Value)> {
        self.raw
            .get(key)
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter().map(|x| (x.get(id).and_then(|i| i.as_str()).unwrap_or("").to_string(), x.clone())).collect()
            })
            .unwrap_or_default()
    }
}

fn raw_list(
    old: &[(String, serde_json::Value)],
    diff: &serde_json::Value,
    key: &str,
    id: &str,
    removed: &std::collections::HashSet<&str>,
) -> serde_json::Value {
    let mut out: Vec<(String, serde_json::Value)> =
        old.iter().filter(|(i, _)| !removed.contains(i.as_str())).cloned().collect();
    for item in diff.get(key).and_then(|v| v.as_array()).into_iter().flatten() {
        let i = item.get(id).and_then(|v| v.as_str()).unwrap_or("").to_string();
        match out.iter_mut().find(|(x, _)| *x == i) {
            Some(slot) => slot.1 = item.clone(),
            None => out.push((i, item.clone())),
        }
    }
    serde_json::Value::Array(out.into_iter().map(|(_, v)| v).collect())
}

/// Манифест съёмки с сервера; `since` — только разница с этой ревизии.
pub async fn fetch(client: &crate::client::Client, shoot: &str, since: Option<i64>) -> Result<Manifest, FetchError> {
    let path = match since {
        Some(r) => format!("/api/v1/shoots/{shoot}/manifest?since={r}"),
        None => format!("/api/v1/shoots/{shoot}/manifest"),
    };
    let raw: serde_json::Value = client.get_retrying(&path).await?;
    Ok(Manifest::from_value(raw)?)
}

#[derive(Debug, thiserror::Error)]
pub enum FetchError {
    #[error(transparent)]
    Api(#[from] crate::client::ApiError),
    #[error(transparent)]
    Manifest(#[from] ManifestError),
}

impl Photo {
    /// Файлы этого устройства по роли.
    pub fn files(&self, role: &str) -> Vec<&File> {
        self.client.iter().flat_map(|c| c.files.iter()).filter(|f| f.role == role).collect()
    }

    pub fn primary(&self) -> Option<&File> {
        self.files("primary").into_iter().next()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn photo(id: &str, value: &str, rating: i64) -> serde_json::Value {
        serde_json::json!({
            "photo_id": id, "revision": 1,
            "client": {"files": [{"path": format!("DCIM/{id}.JPG"), "role": "primary", "size": 10, "mtime": null}]},
            "image": {"format": "jpeg", "source": "file", "width": 600, "height": 400},
            "capture": {"time": "2026-10-07T12:00:00", "time_zone": null, "time_source": "exif", "camera": "Canon EOS R6",
                        "lens": null, "focal_mm": null, "f_number": null, "exposure_s": null, "iso": null, "gps": null},
            "analysis": {}, "decision": {"value": value, "rating": rating, "color": null, "source": "system",
                "system": {"value": value, "rating": rating, "color": null, "rank": 1, "of": 1, "score": 0.5, "contested": false, "reason": "r"}, "user": null},
            "series": null, "main": null, "findings": [], "contributions": [], "subjects": null, "people": null,
            "animals": null, "exposure": null, "keywords": [], "groups": [], "duplicate_of": null, "place": null,
            "ui_path": "/#/x", "future_field": {"ignored": true}
        })
    }

    pub(crate) fn manifest(
        revision: i64,
        base: Option<i64>,
        photos: Vec<serde_json::Value>,
        removed: &[&str],
    ) -> serde_json::Value {
        serde_json::json!({
            "schema": SCHEMA, "generated_at": "2026-10-11T12:00:00+03:00", "revision": revision, "base_revision": base,
            "server": {"name": "Дом-ПК", "version": "0.1", "code": "x", "pipeline": "p"},
            "shoot": {"id": "sht", "name": "Свадьба", "first": null, "last": null},
            "device": {"id": "dev", "name": "Ноутбук"}, "preset": "default", "summary": {},
            "groups": [], "photos": photos, "removed": {"photos": removed, "groups": []}, "errors": []
        })
    }

    #[test]
    fn parse_and_apply_diff() {
        let full = manifest(5, None, vec![photo("a", "best", 4), photo("b", "keep", 2)], &[]);
        let mut m = Manifest::parse(full.to_string().as_bytes()).unwrap();
        assert_eq!(m.photos.len(), 2);
        assert_eq!(m.photos[0].primary().unwrap().path, "DCIM/a.JPG");
        let diff =
            Manifest::from_value(manifest(7, Some(5), vec![photo("b", "reject", -1), photo("c", "keep", 2)], &["a"]))
                .unwrap();
        m.apply(diff).unwrap();
        let got: Vec<(&str, &str)> =
            m.photos.iter().map(|p| (p.photo_id.as_str(), p.decision.value.as_str())).collect();
        assert_eq!(got, [("b", "reject"), ("c", "keep")]);
        assert_eq!(m.revision, 7);
        assert_eq!(m.raw["photos"].as_array().unwrap().len(), 2);
        assert_eq!(m.raw["photos"][0]["future_field"]["ignored"], true); // чужое поле — как пришло
        let stale = Manifest::from_value(manifest(9, Some(3), vec![], &[])).unwrap();
        assert!(matches!(m.apply(stale), Err(ManifestError::Base { base: 3, have: 7 })));
        let mut other = manifest(1, None, vec![], &[]);
        other["schema"] = "photoranker.manifest/2".into();
        assert!(matches!(Manifest::from_value(other), Err(ManifestError::Schema(_))));
    }

    /// Манифест качается целиком: ответ, оборванный посередине, повторяется, а не обрывает
    /// раскладку «сервер не отвечает» (на загрузке обрывы и так повторялись, на манифесте — нет).
    #[tokio::test]
    async fn fetch_survives_a_response_cut_in_the_middle() {
        use std::io::{BufRead, BufReader, Write};
        let body = manifest(5, None, vec![photo("a", "best", 4)], &[]).to_string();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let served = std::thread::spawn(move || {
            for (n, stream) in listener.incoming().take(2).enumerate() {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap() > 2 {
                    line.clear(); // заголовки запроса — до пустой строки
                }
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let part = if n == 0 { &body.as_bytes()[..body.len() / 2] } else { body.as_bytes() };
                stream.write_all(head.as_bytes()).unwrap();
                stream.write_all(part).unwrap();
            }
        });
        let endpoint = crate::client::Endpoint { url: format!("http://127.0.0.1:{port}"), fingerprint: None };
        let client = crate::client::Client::new(&endpoint, None).unwrap();
        let m = fetch(&client, "sht", None).await.unwrap();
        assert_eq!(m.photos.len(), 1);
        served.join().unwrap();
    }
}
