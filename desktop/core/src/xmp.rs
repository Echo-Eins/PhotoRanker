//! XMP рядом с кадром (docs/DESKTOP.md, раздел 7): правка только своих полей.
//!
//! Существующий XMP разбирается в дерево, где каждый узел помнит свой исходный текст:
//! нетронутые узлы выводятся байт в байт, правленые — заново. Свойства ищутся по URI
//! пространства имён, а не по префиксу (`xap:Rating` старых программ — то же, что
//! `xmp:Rating`), и в виде атрибута, и в виде элемента. Ключевые слова — разница со своими
//! прошлыми (`photoranker:Keywords`): чужие остаются, свои убранные уходят. Области лиц
//! (`mwg-rs:Regions`) пишутся, только если чужих там нет: разметку лиц в digiKam не трогаем.

use std::collections::BTreeMap;

use quick_xml::escape::{escape, unescape};
use quick_xml::events::Event;

use crate::lang::{tr, trf};

pub const NS_RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
pub const NS_X: &str = "adobe:ns:meta/";
pub const NS_XMP: &str = "http://ns.adobe.com/xap/1.0/";
pub const NS_DC: &str = "http://purl.org/dc/elements/1.1/";
pub const NS_LR: &str = "http://ns.adobe.com/lightroom/1.0/";
pub const NS_MWG_RS: &str = "http://www.metadataworkinggroup.com/schemas/regions/";
pub const NS_ST_DIM: &str = "http://ns.adobe.com/xap/1.0/sType/Dimensions#";
pub const NS_ST_AREA: &str = "http://ns.adobe.com/xmp/sType/Area#";
pub const NS_PR: &str = "urn:photoranker:xmp:1.0/";

/// Предпочтительные префиксы — для новых объявлений.
const PREFIXES: &[(&str, &str)] = &[
    (NS_XMP, "xmp"),
    (NS_DC, "dc"),
    (NS_LR, "lr"),
    (NS_MWG_RS, "mwg-rs"),
    (NS_ST_DIM, "stDim"),
    (NS_ST_AREA, "stArea"),
    (NS_PR, "photoranker"),
];

/// Лицо узнанного человека: центр и размер в долях кадра (как показан, с учётом поворота).
#[derive(Debug, Clone, PartialEq)]
pub struct Face {
    pub name: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Что приложение пишет в XMP кадра.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Fields {
    pub rating: i64,
    pub label: Option<String>,
    pub keywords: Vec<String>,
    pub hierarchical: Vec<String>,
    pub faces: Vec<Face>,
    pub image_size: Option<(i64, i64)>,
    pub photo_id: String,
    pub series: Option<String>,
    pub score: Option<f64>,
    pub decision: String,
    pub revision: i64,
}

#[derive(Debug, thiserror::Error)]
#[error("{}", trf("XMP не разобрать: {e}", &[("e", .0)]))]
pub struct XmpError(String);

// --- дерево с исходным текстом ---------------------------------------------------------

#[derive(Debug, Clone)]
enum Node {
    /// Текст, комментарий, инструкция, CDATA, объявление — как были.
    Raw(String),
    Element(Element),
}

#[derive(Debug, Clone)]
struct Element {
    name: String,
    attrs: Vec<(String, String)>, // значения — как в файле (с экранированием)
    children: Vec<Node>,
    empty: bool,
    raw: Option<String>, // исходный текст целиком, пока узел не правили
    raw_start: Option<String>,
    raw_end: Option<String>,
}

impl Element {
    fn new(name: &str) -> Element {
        Element {
            name: name.into(),
            attrs: vec![],
            children: vec![],
            empty: false,
            raw: None,
            raw_start: None,
            raw_end: None,
        }
    }

    fn touch(&mut self) {
        self.raw = None;
    }

    /// Начальный тег текстом: исходный или собранный из атрибутов.
    fn start_text(&self) -> String {
        if let Some(s) = &self.raw_start {
            return s.clone();
        }
        let mut out = format!("<{}", self.name);
        for (k, v) in &self.attrs {
            out.push_str(&format!(" {k}=\"{v}\""));
        }
        out.push_str(if self.empty { "/>" } else { ">" });
        out
    }

    /// Убрать атрибуты (по имени) и добавить новые, сохранив оформление тега: пробелы,
    /// переносы и порядок остальных атрибутов — как были. Пустой элемент `<a/>` становится
    /// `<a>…</a>`.
    fn edit_start(&mut self, remove: &[String], add: &[(String, String)]) {
        let mut text = self.start_text();
        for (start, end, name) in attr_spans(&text).into_iter().rev() {
            if remove.contains(&name) {
                text.replace_range(start..end, "");
            }
        }
        let closing = if text.ends_with("/>") { 2 } else { 1 };
        let body_end = text.len() - closing;
        // разделитель — как перед последним атрибутом
        let sep = attr_spans(&text)
            .last()
            .map(|(s, _, _)| {
                let ws: String = text[*s..].chars().take_while(|c| c.is_whitespace()).collect();
                if ws.is_empty() { " ".to_string() } else { ws }
            })
            .unwrap_or_else(|| " ".to_string());
        let mut ins = String::new();
        for (k, v) in add {
            ins.push_str(&format!("{sep}{k}=\"{v}\""));
        }
        let trailing_ws: usize =
            text[..body_end].chars().rev().take_while(|c| c.is_whitespace()).map(char::len_utf8).sum();
        text.insert_str(body_end - trailing_ws, &ins);
        if closing == 2 {
            let len = text.len();
            text.replace_range(len - 2..len, ">");
            self.raw_end = Some(format!("</{}>", self.name));
            self.empty = false;
        }
        self.attrs.retain(|(k, _)| !remove.contains(k));
        self.attrs.extend(add.iter().cloned());
        self.raw_start = Some(text);
        self.raw = None;
    }

    fn elements(&self) -> impl Iterator<Item = &Element> {
        self.children.iter().filter_map(|c| match c {
            Node::Element(e) => Some(e),
            Node::Raw(_) => None,
        })
    }

    fn write(&self, out: &mut String) {
        if let Some(raw) = &self.raw {
            out.push_str(raw);
            return;
        }
        let start = self.start_text();
        let self_closing = start.ends_with("/>");
        out.push_str(&start);
        if self_closing && self.children.is_empty() {
            return;
        }
        for c in &self.children {
            match c {
                Node::Raw(s) => out.push_str(s),
                Node::Element(e) => e.write(out),
            }
        }
        match &self.raw_end {
            Some(end) => out.push_str(end),
            None => {
                out.push_str("</");
                out.push_str(&self.name);
                out.push('>');
            }
        }
    }
}

/// Атрибуты в тексте начального тега: (начало с пробелами перед ним, конец, имя).
fn attr_spans(tag: &str) -> Vec<(usize, usize, String)> {
    let b = tag.as_bytes();
    let mut i = 1;
    while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'>' && b[i] != b'/' {
        i += 1; // имя элемента
    }
    let mut out = vec![];
    loop {
        let ws = i;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || b[i] == b'>' || b[i] == b'/' {
            break;
        }
        let name_start = i;
        while i < b.len() && b[i] != b'=' && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        let name = tag[name_start..i].to_string();
        while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == b'=') {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        let quote = b[i];
        i += 1;
        while i < b.len() && b[i] != quote {
            i += 1;
        }
        i += 1;
        out.push((ws, i.min(b.len()), name));
    }
    out
}

fn parse(text: &str) -> Result<Vec<Node>, XmpError> {
    let mut reader = quick_xml::Reader::from_str(text);
    reader.config_mut().trim_text(false);
    reader.config_mut().check_end_names = true;
    let mut stack: Vec<(Element, usize)> = vec![];
    let mut top: Vec<Node> = vec![];
    let mut pos = 0usize;
    loop {
        let event = reader.read_event().map_err(|e| XmpError(e.to_string()))?;
        let end = reader.buffer_position() as usize;
        let slice = &text[pos..end];
        let push = |node: Node, stack: &mut Vec<(Element, usize)>, top: &mut Vec<Node>| match stack.last_mut() {
            Some((parent, _)) => parent.children.push(node),
            None => top.push(node),
        };
        match event {
            Event::Eof => break,
            Event::Start(e) => {
                let mut el = Element::new(&String::from_utf8_lossy(e.name().as_ref()));
                el.attrs = attrs(&e)?;
                el.raw_start = Some(slice.to_string());
                stack.push((el, pos));
            }
            Event::Empty(e) => {
                let mut el = Element::new(&String::from_utf8_lossy(e.name().as_ref()));
                el.attrs = attrs(&e)?;
                el.empty = true;
                el.raw = Some(slice.to_string());
                push(Node::Element(el), &mut stack, &mut top);
            }
            Event::End(_) => {
                let (mut el, start) = stack.pop().ok_or_else(|| XmpError(tr("лишний закрывающий тег").into()))?;
                el.raw_end = Some(slice.to_string());
                el.raw = Some(text[start..end].to_string());
                push(Node::Element(el), &mut stack, &mut top);
            }
            _ => push(Node::Raw(slice.to_string()), &mut stack, &mut top),
        }
        pos = end;
    }
    if !stack.is_empty() {
        return Err(XmpError(tr("не закрыт элемент").into()));
    }
    Ok(top)
}

fn attrs(e: &quick_xml::events::BytesStart) -> Result<Vec<(String, String)>, XmpError> {
    e.attributes()
        .map(|a| {
            let a = a.map_err(|e| XmpError(e.to_string()))?;
            Ok((String::from_utf8_lossy(a.key.as_ref()).into_owned(), String::from_utf8_lossy(&a.value).into_owned()))
        })
        .collect()
}

/// Пространства имён по пути: префикс → URI.
#[derive(Clone, Default)]
struct Scope(BTreeMap<String, String>);

impl Scope {
    fn with(&self, el: &Element) -> Scope {
        let mut m = self.0.clone();
        for (k, v) in &el.attrs {
            if let Some(p) = k.strip_prefix("xmlns:") {
                m.insert(p.to_string(), unescape(v).map(|c| c.into_owned()).unwrap_or_else(|_| v.clone()));
            } else if k == "xmlns" {
                m.insert(String::new(), v.clone());
            }
        }
        Scope(m)
    }

    fn resolve<'a>(&self, qname: &'a str) -> (Option<&str>, &'a str) {
        match qname.split_once(':') {
            Some((p, local)) => (self.0.get(p).map(String::as_str), local),
            None => (self.0.get("").map(String::as_str), qname),
        }
    }

    fn prefix_of(&self, uri: &str) -> Option<&str> {
        self.0.iter().find(|(p, u)| *u == uri && !p.is_empty()).map(|(p, _)| p.as_str())
    }
}

/// Путь к `rdf:Description` (индексы детей) и пространства имён на нём.
fn find_descriptions(nodes: &[Node], scope: &Scope, path: &mut Vec<usize>, out: &mut Vec<(Vec<usize>, Scope)>) {
    for (i, n) in nodes.iter().enumerate() {
        if let Node::Element(el) = n {
            let s = scope.with(el);
            path.push(i);
            if s.resolve(&el.name) == (Some(NS_RDF), "Description") {
                out.push((path.clone(), s.clone()));
            } else {
                find_descriptions(&el.children, &s, path, out);
            }
            path.pop();
        }
    }
}

fn element_at<'a>(nodes: &'a mut [Node], path: &[usize]) -> &'a mut Element {
    let mut cur = nodes;
    let mut el = None;
    for &i in path {
        match &mut cur[i] {
            Node::Element(e) => {
                e.touch();
                let ptr: *mut Element = e;
                // SAFETY: идём вниз по дереву, каждый шаг — внутри предыдущего элемента
                el = Some(unsafe { &mut *ptr });
                cur = unsafe { &mut (*ptr).children };
            }
            Node::Raw(_) => unreachable!("путь ведёт к элементу"),
        }
    }
    el.expect("непустой путь")
}

/// Текущее содержимое XMP: то, что правка учтёт.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Existing {
    pub subject: Vec<String>,
    pub hierarchical: Vec<String>,
    pub ours_subject: Vec<String>,
    pub ours_hierarchical: Vec<String>,
    pub foreign_regions: bool,
    pub rating: Option<String>,
}

fn bag_items(el: &Element, scope: &Scope) -> Vec<String> {
    let s = scope.with(el);
    el.elements()
        .filter(|c| {
            let r = s.resolve(&c.name).1;
            r == "Bag" || r == "Seq" || r == "Alt"
        })
        .flat_map(|bag| {
            let bs = s.with(bag);
            bag.elements()
                .filter(move |li| bs.resolve(&li.name) == (Some(NS_RDF), "li"))
                .map(text_of)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn text_of(el: &Element) -> String {
    let mut s = String::new();
    for c in &el.children {
        if let Node::Raw(t) = c {
            if t.starts_with("<![CDATA[") {
                s.push_str(t.trim_start_matches("<![CDATA[").trim_end_matches("]]>"));
            } else if !t.starts_with("<!--") {
                s.push_str(&unescape(t).map(|c| c.into_owned()).unwrap_or_else(|_| t.clone()));
            }
        }
    }
    s.trim().to_string()
}

/// Свойство в Description: (URI, локальное имя) → атрибут или дочерний элемент.
fn read_existing(nodes: &[Node]) -> Existing {
    let mut found = vec![];
    find_descriptions(nodes, &Scope::default(), &mut vec![], &mut found);
    let mut ex = Existing::default();
    for (path, scope) in &found {
        let el = element_ref(nodes, path);
        for (k, v) in &el.attrs {
            if scope.resolve(k) == (Some(NS_XMP), "Rating") {
                ex.rating = Some(v.clone());
            }
        }
        for c in el.elements() {
            let inner = scope.with(c);
            match inner.resolve(&c.name) {
                (Some(NS_DC), "subject") => ex.subject.extend(bag_items(c, scope)),
                (Some(NS_LR), "hierarchicalSubject") => ex.hierarchical.extend(bag_items(c, scope)),
                (Some(NS_PR), "Keywords") => ex.ours_subject.extend(bag_items(c, scope)),
                (Some(NS_PR), "HierarchicalKeywords") => ex.ours_hierarchical.extend(bag_items(c, scope)),
                (Some(NS_MWG_RS), "Regions") => ex.foreign_regions = true,
                (Some(NS_XMP), "Rating") => ex.rating = Some(text_of(c)),
                _ => {}
            }
        }
        for (k, v) in &el.attrs {
            if scope.resolve(k) == (Some(NS_PR), "Regions") && v == "1" {
                ex.foreign_regions = false; // области — наши прошлые
            }
        }
        for c in el.elements() {
            let inner = scope.with(c);
            if inner.resolve(&c.name) == (Some(NS_PR), "Regions") && text_of(c) == "1" {
                ex.foreign_regions = false;
            }
        }
    }
    ex
}

fn element_ref<'a>(nodes: &'a [Node], path: &[usize]) -> &'a Element {
    let mut cur = nodes;
    let mut el = None;
    for &i in path {
        if let Node::Element(e) = &cur[i] {
            el = Some(e);
            cur = &e.children;
        }
    }
    el.expect("путь ведёт к элементу")
}

/// Наши свойства — (URI, имя).
const OURS: &[(&str, &str)] = &[
    (NS_XMP, "Rating"),
    (NS_XMP, "Label"),
    (NS_DC, "subject"),
    (NS_LR, "hierarchicalSubject"),
    (NS_PR, "PhotoId"),
    (NS_PR, "Series"),
    (NS_PR, "Score"),
    (NS_PR, "Decision"),
    (NS_PR, "Revision"),
    (NS_PR, "Keywords"),
    (NS_PR, "HierarchicalKeywords"),
    (NS_PR, "Regions"),
];

/// Новый XMP-файл рядом с кадром.
pub fn new_sidecar(fields: &Fields) -> String {
    let base = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"PhotoRanker\">\n <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n  <rdf:Description rdf:about=\"\">\n  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n";
    merge(base, fields).expect("свой шаблон разбирается")
}

/// Правка существующего XMP: только свои поля, остальное — как было.
pub fn merge(text: &str, fields: &Fields) -> Result<String, XmpError> {
    let text_body = text.strip_prefix('\u{feff}').unwrap_or(text);
    let bom = text.len() != text_body.len();
    let mut nodes = parse(text_body)?;
    let existing = read_existing(&nodes);
    let mut found = vec![];
    find_descriptions(&nodes, &Scope::default(), &mut vec![], &mut found);
    if found.is_empty() {
        return Err(XmpError(tr("нет rdf:Description").into()));
    }
    let write_regions = !fields.faces.is_empty() && !existing.foreign_regions;
    // убрать наши свойства из всех Description
    for (path, scope) in &found {
        let el = element_at(&mut nodes, path);
        let remove: Vec<String> = el
            .attrs
            .iter()
            .filter(|(k, _)| {
                let r = scope.resolve(k);
                OURS.iter().any(|(u, n)| r == (Some(*u), *n))
            })
            .map(|(k, _)| k.clone())
            .collect();
        el.edit_start(&remove, &[]);
        let drop_child = |c: &Element| {
            let inner = scope.with(c);
            let r = inner.resolve(&c.name);
            let ours = OURS.iter().any(|(u, n)| r == (Some(*u), *n));
            ours || (r == (Some(NS_MWG_RS), "Regions") && !existing.foreign_regions)
        };
        let mut kept: Vec<Node> = Vec::with_capacity(el.children.len());
        for c in el.children.drain(..) {
            match &c {
                Node::Element(e) if drop_child(e) => {
                    // и отступ перед ним — иначе пустые строки копились бы с каждой правкой
                    if matches!(kept.last(), Some(Node::Raw(t)) if t.trim().is_empty()) {
                        kept.pop();
                    }
                }
                _ => kept.push(c),
            }
        }
        el.children = kept;
    }
    let (path, scope) = found[0].clone();
    let desc = element_at(&mut nodes, &path);
    // объявления префиксов, которых нет в области видимости
    let mut prefix: BTreeMap<&str, String> = BTreeMap::new();
    for (uri, want) in PREFIXES {
        match scope.prefix_of(uri) {
            Some(p) => {
                prefix.insert(uri, p.to_string());
            }
            None => {
                let mut p = want.to_string();
                let mut n = 2;
                while scope.0.contains_key(&p) || desc.attrs.iter().any(|(k, _)| k == &format!("xmlns:{p}")) {
                    p = format!("{want}{n}");
                    n += 1;
                }
                desc.edit_start(&[], &[(format!("xmlns:{p}"), (*uri).to_string())]);
                prefix.insert(uri, p);
            }
        }
    }
    let rdf = scope.prefix_of(NS_RDF).unwrap_or("rdf").to_string();
    let q = |uri: &str, name: &str| format!("{}:{name}", prefix[uri]);
    // отступ — как у последнего ребёнка или по умолчанию
    let indent = "\n   ";
    let mut add = String::new();
    let mut simple = |name: String, value: &str| {
        add.push_str(&format!("{indent}<{name}>{}</{name}>", escape(value)));
    };
    simple(q(NS_XMP, "Rating"), &fields.rating.to_string());
    if let Some(l) = &fields.label {
        simple(q(NS_XMP, "Label"), l);
    }
    simple(q(NS_PR, "PhotoId"), &fields.photo_id);
    simple(q(NS_PR, "Decision"), &fields.decision);
    simple(q(NS_PR, "Revision"), &fields.revision.to_string());
    if let Some(s) = &fields.series {
        simple(q(NS_PR, "Series"), s);
    }
    if let Some(s) = fields.score {
        simple(q(NS_PR, "Score"), &format!("{s:.4}"));
    }
    if write_regions {
        simple(q(NS_PR, "Regions"), "1");
    }
    let mut bag = |name: String, items: &[String]| {
        if items.is_empty() {
            return;
        }
        add.push_str(&format!("{indent}<{name}>{indent} <{rdf}:Bag>"));
        for i in items {
            add.push_str(&format!("{indent}  <{rdf}:li>{}</{rdf}:li>", escape(i)));
        }
        add.push_str(&format!("{indent} </{rdf}:Bag>{indent}</{name}>"));
    };
    let subject = merge_keywords(&existing.subject, &existing.ours_subject, &fields.keywords);
    let hier = merge_keywords(&existing.hierarchical, &existing.ours_hierarchical, &fields.hierarchical);
    bag(q(NS_DC, "subject"), &subject);
    bag(q(NS_LR, "hierarchicalSubject"), &hier);
    bag(q(NS_PR, "Keywords"), &fields.keywords);
    bag(q(NS_PR, "HierarchicalKeywords"), &fields.hierarchical);
    if write_regions {
        let (w, h) = fields.image_size.unwrap_or((1, 1));
        let rs = |n: &str| q(NS_MWG_RS, n);
        add.push_str(&format!(
            "{indent}<{} {rdf}:parseType=\"Resource\">{indent} <{} {}=\"{w}\" {}=\"{h}\" {}=\"pixel\"/>{indent} <{}>{indent}  <{rdf}:Bag>",
            rs("Regions"),
            rs("AppliedToDimensions"),
            q(NS_ST_DIM, "w"),
            q(NS_ST_DIM, "h"),
            q(NS_ST_DIM, "unit"),
            rs("RegionList"),
        ));
        for f in &fields.faces {
            add.push_str(&format!(
                "{indent}   <{rdf}:li {rdf}:parseType=\"Resource\"><{}>{}</{}><{}>Face</{}><{} {}=\"{:.6}\" {}=\"{:.6}\" {}=\"{:.6}\" {}=\"{:.6}\" {}=\"normalized\"/></{rdf}:li>",
                rs("Name"),
                escape(&f.name),
                rs("Name"),
                rs("Type"),
                rs("Type"),
                rs("Area"),
                q(NS_ST_AREA, "x"),
                f.x,
                q(NS_ST_AREA, "y"),
                f.y,
                q(NS_ST_AREA, "w"),
                f.w,
                q(NS_ST_AREA, "h"),
                f.h,
                q(NS_ST_AREA, "unit"),
            ));
        }
        add.push_str(&format!("{indent}  </{rdf}:Bag>{indent} </{}>{indent}</{}>", rs("RegionList"), rs("Regions")));
    }
    // вставить перед хвостовым пробелом элемента
    let tail = match desc.children.last() {
        Some(Node::Raw(t)) if t.trim().is_empty() => Some(desc.children.pop().unwrap()),
        _ => None,
    };
    desc.children.push(Node::Raw(add));
    desc.children.push(tail.unwrap_or_else(|| Node::Raw("\n  ".into())));
    let mut out = String::new();
    if bom {
        out.push('\u{feff}');
    }
    for n in &nodes {
        match n {
            Node::Raw(s) => out.push_str(s),
            Node::Element(e) => e.write(&mut out),
        }
    }
    Ok(out)
}

/// Чужие слова — на месте и по порядку, свои прошлые — убраны, новые свои — в конце.
fn merge_keywords(existing: &[String], ours_before: &[String], ours_now: &[String]) -> Vec<String> {
    let mut out: Vec<String> = existing.iter().filter(|k| !ours_before.contains(k)).cloned().collect();
    for k in ours_now {
        if !out.contains(k) {
            out.push(k.clone());
        }
    }
    out
}

/// Прочитать то, что раскладка проверяет (для тестов и отчёта).
pub fn read(text: &str) -> Result<Existing, XmpError> {
    let body = text.strip_prefix('\u{feff}').unwrap_or(text);
    Ok(read_existing(&parse(body)?))
}

// --- XMP внутри JPEG (копии) -----------------------------------------------------------

const XMP_APP1: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// JPEG с XMP в сегменте APP1: существующий XMP правится, нового — вставляется после APP0
/// и EXIF. Только для копий (оригиналы не меняются никогда).
pub fn embed_in_jpeg(jpeg: &[u8], fields: &Fields) -> Result<Vec<u8>, XmpError> {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return Err(XmpError(tr("не JPEG").into()));
    }
    let mut pos = 2;
    let mut insert_at = 2;
    let mut existing: Option<(usize, usize, String)> = None;
    while pos + 4 <= jpeg.len() {
        if jpeg[pos] != 0xFF {
            break;
        }
        let marker = jpeg[pos + 1];
        if marker == 0xDA || marker == 0xD9 {
            break; // начались данные
        }
        let len = u16::from_be_bytes([jpeg[pos + 2], jpeg[pos + 3]]) as usize;
        let end = pos + 2 + len;
        if end > jpeg.len() {
            return Err(XmpError(tr("JPEG обрезан").into()));
        }
        let body = &jpeg[pos + 4..end];
        if marker == 0xE1 && body.starts_with(XMP_APP1) {
            let packet = String::from_utf8_lossy(&body[XMP_APP1.len()..]).into_owned();
            existing = Some((pos, end, packet));
            break;
        }
        if marker == 0xE0 || marker == 0xE1 {
            insert_at = end;
        }
        pos = end;
    }
    let (start, end, packet) = match existing {
        Some((s, e, p)) => {
            let inner = packet_body(&p);
            (s, e, wrap_packet(&merge(inner, fields)?))
        }
        None => (
            insert_at,
            insert_at,
            wrap_packet(&new_sidecar(fields).replacen("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n", "", 1)),
        ),
    };
    let mut payload = XMP_APP1.to_vec();
    payload.extend_from_slice(packet.as_bytes());
    if payload.len() + 2 > 0xFFFF {
        return Err(XmpError(tr("XMP больше 64 КБ — в JPEG не помещается").into()));
    }
    let mut out = Vec::with_capacity(jpeg.len() + payload.len() + 4);
    out.extend_from_slice(&jpeg[..start]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&payload);
    out.extend_from_slice(&jpeg[end..]);
    Ok(out)
}

fn packet_body(p: &str) -> &str {
    let start = p.find("<x:xmpmeta").or_else(|| p.find("<rdf:RDF")).unwrap_or(0);
    let end = p.rfind("<?xpacket end").unwrap_or(p.len());
    &p[start..end]
}

fn wrap_packet(body: &str) -> String {
    format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n{}\n{}<?xpacket end=\"w\"?>",
        body.trim_end(),
        " ".repeat(2048)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields() -> Fields {
        Fields {
            rating: 4,
            label: Some("Green".into()),
            keywords: vec!["PhotoRanker".into(), "Лучший".into()],
            hierarchical: vec!["PhotoRanker|Решение|Лучший".into(), "PhotoRanker|Серия|014".into()],
            faces: vec![Face { name: "Анна & Пётр".into(), x: 0.5, y: 0.4, w: 0.1, h: 0.15 }],
            image_size: Some((6000, 4000)),
            photo_id: "ab".repeat(16),
            series: Some("014".into()),
            score: Some(0.734),
            decision: "best".into(),
            revision: 12,
        }
    }

    #[test]
    fn new_sidecar_reads_back() {
        let x = new_sidecar(&fields());
        let ex = read(&x).unwrap();
        assert_eq!(ex.rating.as_deref(), Some("4"));
        assert_eq!(ex.subject, ["PhotoRanker", "Лучший"]);
        assert_eq!(ex.ours_subject, ex.subject);
        assert_eq!(ex.hierarchical.len(), 2);
        assert!(!ex.foreign_regions);
        assert!(x.contains("Анна &amp; Пётр") && x.contains("stArea:x=\"0.500000\""));
    }

    const DARKTABLE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xap="http://ns.adobe.com/xap/1.0/"
    xmlns:darktable="http://darktable.sf.net/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
   xap:Rating="1"
   darktable:xmp_version="5">
   <!-- история правок darktable -->
   <darktable:history>
    <rdf:Seq>
     <rdf:li darktable:operation="exposure" darktable:enabled="1"/>
    </rdf:Seq>
   </darktable:history>
   <dc:subject>
    <rdf:Bag>
     <rdf:li>отпуск</rdf:li>
     <rdf:li>море</rdf:li>
    </rdf:Bag>
   </dc:subject>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"#;

    #[test]
    fn foreign_fields_survive_byte_for_byte() {
        let merged = merge(DARKTABLE, &fields()).unwrap();
        // история darktable и комментарий — те же байты
        let history = &DARKTABLE[DARKTABLE.find("   <!--").unwrap()..DARKTABLE.find("   <dc:subject>").unwrap()];
        assert!(merged.contains(history), "{merged}");
        assert!(merged.contains("darktable:xmp_version=\"5\""));
        // рейтинг — наш, по URI (префикс xap), старый атрибут убран
        assert!(!merged.contains("xap:Rating=\"1\""));
        assert!(merged.contains("<xap:Rating>4</xap:Rating>"), "{merged}");
        assert!(!merged.contains("xmlns:xmp="), "префикс xap уже объявлен");
        let ex = read(&merged).unwrap();
        assert_eq!(ex.subject, ["отпуск", "море", "PhotoRanker", "Лучший"]);
        // повторная правка: «Лучший» ушёл, чужие слова — на месте
        let mut f2 = fields();
        f2.keywords = vec!["PhotoRanker".into(), "Брак".into()];
        f2.rating = -1;
        let again = merge(&merged, &f2).unwrap();
        let ex2 = read(&again).unwrap();
        assert_eq!(ex2.subject, ["отпуск", "море", "PhotoRanker", "Брак"]);
        assert_eq!(ex2.rating.as_deref(), Some("-1"));
        assert!(again.contains(history));
        // идемпотентно
        assert_eq!(merge(&again, &f2).unwrap(), again);
    }

    #[test]
    fn foreign_regions_are_not_touched() {
        let digikam = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:mwg-rs="http://www.metadataworkinggroup.com/schemas/regions/"><mwg-rs:Regions rdf:parseType="Resource"><mwg-rs:RegionList><rdf:Bag><rdf:li rdf:parseType="Resource"><mwg-rs:Name>Бабушка</mwg-rs:Name></rdf:li></rdf:Bag></mwg-rs:RegionList></mwg-rs:Regions></rdf:Description></rdf:RDF></x:xmpmeta>"#;
        let merged = merge(digikam, &fields()).unwrap();
        assert!(merged.contains("Бабушка") && !merged.contains("Анна"));
        assert!(read(&merged).unwrap().foreign_regions);
    }

    #[test]
    fn self_closing_description_and_bad_input() {
        let lr = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Label="Red"/></rdf:RDF></x:xmpmeta>"#;
        let merged = merge(lr, &fields()).unwrap();
        assert!(merged.contains("<xmp:Label>Green</xmp:Label>") && !merged.contains("xmp:Label=\"Red\""), "{merged}");
        assert!(merge("<not xml", &fields()).is_err());
        assert!(merge("<a/>", &fields()).is_err());
    }

    #[test]
    fn jpeg_embedding() {
        // SOI, APP0 (JFIF), DQT…, SOS, EOI — достаточно структуры сегментов
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10];
        jpeg.extend_from_slice(b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
        jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x02, 0x11, 0x22, 0xFF, 0xD9]);
        let once = embed_in_jpeg(&jpeg, &fields()).unwrap();
        assert!(once.windows(XMP_APP1.len()).any(|w| w == XMP_APP1));
        assert!(once.ends_with(&[0x11, 0x22, 0xFF, 0xD9]));
        let mut f2 = fields();
        f2.rating = 2;
        let twice = embed_in_jpeg(&once, &f2).unwrap();
        let count = twice.windows(XMP_APP1.len()).filter(|w| *w == XMP_APP1).count();
        assert_eq!(count, 1, "XMP правится, а не дублируется");
        assert!(String::from_utf8_lossy(&twice).contains(">2</xmp:Rating>"));
        assert!(embed_in_jpeg(b"PNG", &fields()).is_err());
    }
}
