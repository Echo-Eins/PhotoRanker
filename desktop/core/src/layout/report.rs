//! Отчёт по съёмке `_PhotoRanker/index.html` (docs/DESKTOP.md, раздел 8): открывается без
//! сервера — лучшие по сериям, решение и «почему», находки, ссылки на файлы раскладки.

use std::collections::{BTreeMap, HashMap};

use super::{decision_word, on_disk};
use crate::lang::{Lang, fill};
use crate::manifest::{Manifest, Photo};

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Ссылка для href/src: каждая часть пути — в процентной кодировке.
pub fn href(parts: &[&str]) -> String {
    parts
        .iter()
        .map(|p| {
            p.bytes()
                .map(|b| match b {
                    b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
                    _ => format!("%{b:02X}"),
                })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn shown_in_browser(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    [".jpg", ".jpeg", ".png", ".avif", ".webp"].iter().any(|e| n.ends_with(e))
}

/// Цвет значка решения.
const DECISION: &[(&str, &str)] =
    &[("best", "#3fb950"), ("keep", "#3fb950"), ("review", "#d29922"), ("reject", "#f85149"), ("duplicate", "#8b949e")];

/// Кадр отчёта: кадр, ссылка на его файл от папки отчёта, имя файла.
pub type Entry<'a> = (&'a Photo, String, String);

/// HTML отчёта на языке раскладки.
pub fn index_html(m: &Manifest, entries: &[Entry], series_no: &HashMap<String, usize>, lang: Lang) -> String {
    let mut by_series: BTreeMap<(usize, String), Vec<&Entry>> = BTreeMap::new();
    for e in entries {
        let key = match &e.0.series {
            Some(s) if s.size > 1 => (series_no.get(&s.id).copied().unwrap_or(0), s.id.clone()),
            _ => (usize::MAX, String::new()),
        };
        by_series.entry(key).or_default().push(e);
    }
    let count = |v: &str| m.photos.iter().filter(|p| p.decision.value == v).count();
    let counts = fill(
        on_disk(
            lang,
            "кадров {n} · лучших {best} · оставить {keep} · на проверку {review} · брак {reject} · дубликатов {duplicate} · ревизия {revision}",
        ),
        &[
            ("n", &m.photos.len()),
            ("best", &count("best")),
            ("keep", &count("keep")),
            ("review", &count("review")),
            ("reject", &count("reject")),
            ("duplicate", &count("duplicate")),
            ("revision", &m.revision),
        ],
    );
    let mut html = String::new();
    html.push_str(&format!(
        "<!doctype html>\n<html lang=\"{}\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{} — PhotoRanker</title>\n<style>\n\
         :root{{color-scheme:dark;--bg:#0d1117;--fg:#e6edf3;--mute:#8b949e;--card:#161b22;--line:#30363d}}\n\
         body{{margin:0;padding:24px;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}}\n\
         h1{{margin:0 0 4px;font-size:22px}} h2{{margin:28px 0 10px;font-size:17px;border-bottom:1px solid var(--line);padding-bottom:6px}}\n\
         .meta{{color:var(--mute)}} .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}}\n\
         figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}}\n\
         figure.best{{border-color:#3fb950}} img{{width:100%;aspect-ratio:3/2;object-fit:cover;display:block;background:#000}}\n\
         figcaption{{padding:8px 10px;font-size:13px}} .badge{{display:inline-block;padding:1px 7px;border-radius:9px;color:#000;font-weight:600;font-size:12px}}\n\
         .why{{color:var(--mute);margin-top:4px}} ul{{margin:4px 0 0;padding-left:18px;color:#d29922}} a{{color:#58a6ff}}\n\
         .noimg{{aspect-ratio:3/2;display:flex;align-items:center;justify-content:center;color:var(--mute)}}\n\
         </style></head><body>\n<h1>{}</h1>\n<p class=\"meta\">{counts}</p>\n",
        lang.code(),
        esc(&m.shoot.name),
        esc(&m.shoot.name),
    ));
    for ((no, sid), mut items) in by_series {
        let title = if sid.is_empty() {
            on_disk(lang, "Одиночные кадры").to_string()
        } else {
            let g = m.group(&sid).map(|g| g.name.clone()).unwrap_or_default();
            fill(on_disk(lang, "Серия {no} · {name}"), &[("no", &format!("{no:03}")), ("name", &esc(&g))])
        };
        html.push_str(&format!("<h2>{title}</h2>\n<div class=\"grid\">\n"));
        items.sort_by_key(|e| (e.0.decision.value != "best", e.0.series.as_ref().map_or(0, |s| s.position)));
        for (p, link, name) in items {
            let (word, color) = DECISION
                .iter()
                .find(|(k, _)| *k == p.decision.value)
                .map(|(k, c)| (on_disk(lang, decision_word(k)), *c))
                .unwrap_or(("—", "#8b949e"));
            let stars = if p.decision.rating > 0 { "★".repeat(p.decision.rating as usize) } else { String::new() };
            let pic = if shown_in_browser(name) {
                format!("<a href=\"{link}\"><img loading=\"lazy\" src=\"{link}\" alt=\"{}\"></a>", esc(name))
            } else {
                format!("<a class=\"noimg\" href=\"{link}\">{}</a>", esc(name))
            };
            let findings: Vec<String> = p
                .findings
                .iter()
                .filter(|f| f.effect != "info")
                .map(|f| format!("<li>{}</li>", esc(&f.text)))
                .collect();
            html.push_str(&format!(
                "<figure class=\"{}\">{pic}<figcaption><span class=\"badge\" style=\"background:{color}\">{word}</span> {stars} <span class=\"meta\">{}</span>\
                 <div class=\"why\">{}</div>{}</figcaption></figure>\n",
                if p.decision.value == "best" { "best" } else { "" },
                esc(name),
                esc(&p.decision.system.reason),
                if findings.is_empty() { String::new() } else { format!("<ul>{}</ul>", findings.join("")) },
            ));
        }
        html.push_str("</div>\n");
    }
    let footer =
        on_disk(lang, "Отчёт PhotoRanker. Решения хранятся на сервере; эта страница — снимок на момент раскладки.");
    html.push_str(&format!("<p class=\"meta\">{footer}</p>\n</body></html>\n"));
    html
}

#[cfg(test)]
mod tests {
    #[test]
    fn hrefs_are_encoded() {
        assert_eq!(
            super::href(&["..", "Оригиналы", "IMG 1.JPG"]),
            "../%D0%9E%D1%80%D0%B8%D0%B3%D0%B8%D0%BD%D0%B0%D0%BB%D1%8B/IMG%201.JPG"
        );
        assert_eq!(super::esc("<a&\"b\">"), "&lt;a&amp;&quot;b&quot;&gt;");
    }
}
