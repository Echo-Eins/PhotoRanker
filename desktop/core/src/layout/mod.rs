//! Раскладка на диске (docs/DESKTOP.md, раздел 6; PLATFORM, раздел 7): план из манифеста и
//! шаблона, исполнение с журналом, отмена, повтор по разнице.
//!
//! План — список действий в порядке исполнения, детерминированный: тот же манифест, те же
//! файлы и настройки — тот же план.

pub mod fsops;
pub mod journal;
pub mod report;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::lang::{self, Lang, tr, trf};
use crate::manifest::{Manifest, Photo};
use crate::names::{clean_name, numbered};
use crate::xmp;

pub use journal::{ApplyReport, LayoutEntry, UndoReport, apply, layout_lang, list, undo};

/// Что раскладка пишет на диск, по-английски: имена папок, запасные имена, слова XMP, отчёт.
/// Имена папок и запасные имена не менять: по ним повтор узнаёт своё прежнее (иначе рядом
/// легло бы второе дерево), и язык у раскладки — свой, записанный в её журнал.
const ON_DISK_EN: &[(&str, &str)] = &[
    // папки
    ("Оригиналы", "Originals"),
    ("Лучшие", "Best"),
    ("Отбор", "Selected"),
    ("На проверку", "Review"),
    ("Брак", "Rejected"),
    ("Серии", "Series"),
    ("События", "Events"),
    ("Люди", "People"),
    ("Места", "Places"),
    ("Животные", "Animals"),
    ("Альбомы", "Albums"),
    ("Коллекции", "Collections"),
    ("отбор.csv", "culling.csv"),
    // запасные имена
    ("без даты", "no date"),
    ("Съёмка", "Shoot"),
    ("Кадр", "Photo"),
    ("Без имени", "Untitled"),
    // слова XMP: решение и разделы ключевых слов
    ("Лучший", "Best"),
    ("Оставить", "Keep"),
    ("Дубликат", "Duplicate"),
    ("Решение", "Decision"),
    ("Серия", "Series"),
    ("Находки", "Issues"),
    // отчёт
    (
        "кадров {n} · лучших {best} · оставить {keep} · на проверку {review} · брак {reject} · дубликатов {duplicate} · ревизия {revision}",
        "{n} photos · {best} best · {keep} keep · {review} to review · {reject} rejected · {duplicate} duplicates · revision {revision}",
    ),
    ("Одиночные кадры", "Single photos"),
    ("Серия {no} · {name}", "Series {no} · {name}"),
    (
        "Отчёт PhotoRanker. Решения хранятся на сервере; эта страница — снимок на момент раскладки.",
        "PhotoRanker report. Decisions are kept on the server; this page is a snapshot taken at layout time.",
    ),
];

/// Текст на диске на языке раскладки.
pub fn on_disk(lang: Lang, ru: &'static str) -> &'static str {
    lang::lookup(lang, ON_DISK_EN, ru)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// «Библиотека + виды»: оригиналы в `Оригиналы/`, виды — жёсткими ссылками на них.
    Library,
    /// Виды — символьными ссылками на исходные файлы (без `Оригиналы/`).
    Symlinks,
    /// Виды — копиями (флешка, отдать клиенту).
    Copies,
    /// Только XMP рядом с исходными файлами и отчёт.
    XmpOnly,
    /// Оригиналы переносятся в `Оригиналы/` (только в пределах тома), виды — ссылками.
    Move,
}

/// Названия цветных меток: Lightroom сверяет метку по тексту набора.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelSet {
    pub name: String,
    pub red: String,
    pub yellow: String,
    pub green: String,
    pub blue: String,
    pub purple: String,
}

impl LabelSet {
    /// `en` — набор Lightroom по умолчанию (английский); `ru` — русский Lightroom Classic.
    pub fn parse(name: &str) -> Option<LabelSet> {
        let (r, y, g, b, p) = match name {
            "en" => ("Red", "Yellow", "Green", "Blue", "Purple"),
            "ru" => ("Красный", "Желтый", "Зеленый", "Синий", "Фиолетовый"),
            _ => return None,
        };
        Some(LabelSet {
            name: name.into(),
            red: r.into(),
            yellow: y.into(),
            green: g.into(),
            blue: b.into(),
            purple: p.into(),
        })
    }

    pub fn label(&self, color: &str) -> Option<&str> {
        Some(match color {
            "red" => &self.red,
            "yellow" => &self.yellow,
            "green" => &self.green,
            "blue" => &self.blue,
            "purple" => &self.purple,
            _ => return None,
        })
    }
}

/// Виды раскладки.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum View {
    Best,
    Selected,
    Review,
    Rejected,
    Series,
    Events,
    People,
    Places,
    Animals,
    Albums,
    Collections,
}

impl View {
    pub const ALL: [View; 11] = [
        View::Best,
        View::Selected,
        View::Review,
        View::Rejected,
        View::Series,
        View::Events,
        View::People,
        View::Places,
        View::Animals,
        View::Albums,
        View::Collections,
    ];

    /// Папка вида на языке раскладки.
    pub fn folder(self, lang: Lang) -> &'static str {
        on_disk(lang, self.folder_ru())
    }

    fn folder_ru(self) -> &'static str {
        match self {
            View::Best => "Лучшие",
            View::Selected => "Отбор",
            View::Review => "На проверку",
            View::Rejected => "Брак",
            View::Series => "Серии",
            View::Events => "События",
            View::People => "Люди",
            View::Places => "Места",
            View::Animals => "Животные",
            View::Albums => "Альбомы",
            View::Collections => "Коллекции",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Options {
    pub mode: Mode,
    pub views: BTreeSet<View>,
    pub labels: LabelSet,
    pub embed_xmp: bool,
    /// Язык имён на диске для новой раскладки (язык интерфейса); у прежней раскладки в той же
    /// папке остаётся её язык.
    pub lang: Lang,
    /// Начало путей клиента в манифесте (имя карты или папки): отрезается, остаток — путь
    /// внутри источника.
    pub client_root: String,
    /// Имя папки съёмки: `{дата} {съёмка}`.
    pub folder_template: String,
    /// Имена файлов: пусто — как в источнике; иначе шаблон, напр. `{дата}_{время}_{серия}-{позиция}`.
    pub file_template: String,
    pub write_xmp: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            mode: Mode::Library,
            views: View::ALL.into_iter().collect(),
            labels: LabelSet::parse("en").expect("набор"),
            embed_xmp: false,
            lang: Lang::Ru,
            client_root: String::new(),
            folder_template: "{дата} {съёмка}".into(),
            file_template: String::new(),
            write_xmp: true,
        }
    }
}

/// Как файл попадает на место.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum How {
    Link,
    Symlink,
    Copy,
    Move,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Action {
    Mkdir {
        path: PathBuf,
    },
    Place {
        src: PathBuf,
        dst: PathBuf,
        how: How,
        size: u64,
        hash: Option<String>,
        embed: Option<usize>,
    },
    /// XMP: новый файл или правка существующего (своего прошлого или чужого).
    Xmp {
        path: PathBuf,
        fields: usize,
        base: Option<PathBuf>,
    },
    Write {
        path: PathBuf,
        content: usize,
    },
}

impl Action {
    pub fn target(&self) -> &Path {
        match self {
            Action::Mkdir { path } | Action::Xmp { path, .. } | Action::Write { path, .. } => path,
            Action::Place { dst, .. } => dst,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Warning {
    pub code: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plan {
    pub shoot_id: String,
    pub revision: i64,
    pub mode: Mode,
    /// Язык имён на диске (пишется в журнал).
    #[serde(default)]
    pub lang: Lang,
    pub root: PathBuf,
    pub actions: Vec<Action>,
    #[serde(skip)]
    pub xmp_fields: Vec<xmp::Fields>,
    #[serde(skip)]
    pub contents: Vec<Vec<u8>>,
    pub warnings: Vec<Warning>,
    /// Байт новых копий (место на диске).
    pub copy_bytes: u64,
    pub missing: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Summary {
    pub root: PathBuf,
    pub mode: Mode,
    pub revision: i64,
    pub folders: usize,
    pub links: usize,
    pub symlinks: usize,
    pub copies: usize,
    pub moves: usize,
    pub xmp: usize,
    pub copy_bytes: u64,
    pub warnings: Vec<Warning>,
    pub missing: Vec<String>,
}

impl Plan {
    pub fn summary(&self) -> Summary {
        let mut s = Summary {
            root: self.root.clone(),
            mode: self.mode,
            revision: self.revision,
            folders: 0,
            links: 0,
            symlinks: 0,
            copies: 0,
            moves: 0,
            xmp: 0,
            copy_bytes: self.copy_bytes,
            warnings: self.warnings.clone(),
            missing: self.missing.clone(),
        };
        for a in &self.actions {
            match a {
                Action::Mkdir { .. } => s.folders += 1,
                Action::Place { how: How::Link, .. } => s.links += 1,
                Action::Place { how: How::Symlink, .. } => s.symlinks += 1,
                Action::Place { how: How::Copy, .. } => s.copies += 1,
                Action::Place { how: How::Move, .. } => s.moves += 1,
                Action::Xmp { .. } => s.xmp += 1,
                Action::Write { .. } => {}
            }
        }
        s
    }

    /// Дерево «что получится» строками: папки с числом файлов (PLATFORM, 7.4).
    pub fn tree(&self) -> Vec<String> {
        let mut dirs: BTreeMap<PathBuf, (usize, usize)> = BTreeMap::new();
        for a in &self.actions {
            match a {
                Action::Mkdir { path } => {
                    dirs.entry(path.clone()).or_default();
                }
                Action::Place { dst, .. } => {
                    if let Some(d) = dst.parent() {
                        dirs.entry(d.to_path_buf()).or_default().0 += 1;
                    }
                }
                Action::Xmp { path, .. } | Action::Write { path, .. } => {
                    if let Some(d) = path.parent() {
                        dirs.entry(d.to_path_buf()).or_default().1 += 1;
                    }
                }
            }
        }
        let base = self.root.parent().unwrap_or(&self.root);
        dirs.into_iter()
            .map(|(d, (files, side))| {
                let rel = d.strip_prefix(base).unwrap_or(&d);
                let depth = rel.components().count().saturating_sub(1);
                let name = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                let extra = if side > 0 { trf(", XMP и отчёт: {n}", &[("n", &side)]) } else { String::new() };
                let line =
                    trf("{name}/ — файлов: {files}{extra}", &[("name", &name), ("files", &files), ("extra", &extra)]);
                format!("{}{line}", "  ".repeat(depth))
            })
            .collect()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LayoutError {
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    State(#[from] crate::state::StateError),
}

/// Поля шаблона для кадра.
fn fields_for(
    m: &Manifest,
    p: &Photo,
    series_no: &HashMap<String, usize>,
    lang: Lang,
) -> BTreeMap<&'static str, String> {
    let mut f = BTreeMap::new();
    let time = p.capture.time.as_deref().unwrap_or("");
    let (date, clock) = time.split_once('T').unwrap_or((time, ""));
    f.insert("дата", if date.is_empty() { on_disk(lang, "без даты").into() } else { date.to_string() });
    f.insert("время", clock.get(..8).unwrap_or("").replace(':', "-"));
    f.insert("съёмка", m.shoot.name.clone());
    f.insert(
        "серия",
        p.series.as_ref().and_then(|s| series_no.get(&s.id)).map(|n| format!("{n:03}")).unwrap_or_else(|| "000".into()),
    );
    f.insert("позиция", p.series.as_ref().map(|s| s.position.to_string()).unwrap_or_else(|| "1".into()));
    f.insert("камера", p.capture.camera.clone().unwrap_or_default());
    f.insert("рейтинг", p.decision.rating.max(0).to_string());
    f
}

pub fn expand(template: &str, fields: &BTreeMap<&'static str, String>) -> String {
    let mut out = template.to_string();
    for (k, v) in fields {
        out = out.replace(&format!("{{{k}}}"), v);
    }
    out
}

/// Имя файла без расширения и расширение.
fn split_ext(name: &str) -> (&str, &str) {
    match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => (stem, ext),
        _ => (name, ""),
    }
}

fn with_ext(stem: &str, ext: &str) -> String {
    if ext.is_empty() { stem.to_string() } else { format!("{stem}.{ext}") }
}

/// Один кадр раскладки: его файлы на этом компьютере и имена.
#[derive(Debug, Clone)]
struct Frame<'a> {
    photo: &'a Photo,
    /// (исходный файл, имя на месте, хэш, если известен, это RAW-спутник).
    files: Vec<(PathBuf, String, Option<String>, u64, bool)>,
}

/// Имя папки съёмки на языке `lang` (запасные «без даты», «Съёмка»).
fn root_name(m: &Manifest, o: &Options, lang: Lang) -> String {
    let first = m.photos.iter().filter_map(|p| p.capture.time.as_deref()).min().unwrap_or("");
    let mut fields = BTreeMap::new();
    let date = first.split('T').next().filter(|d| !d.is_empty()).unwrap_or(on_disk(lang, "без даты"));
    fields.insert("дата", date.to_string());
    fields.insert("съёмка", m.shoot.name.clone());
    clean_name(&expand(&o.folder_template, &fields), on_disk(lang, "Съёмка"))
}

/// Язык прежней раскладки этой съёмки в `target` (по её журналу); None — раскладки там нет.
/// Сначала — папка съёмки на языке `o.lang`, потом на остальных: имя папки различается
/// только запасным «без даты».
pub fn existing_lang(m: &Manifest, target: &Path, o: &Options) -> Option<Lang> {
    let order = std::iter::once(o.lang).chain(Lang::ALL.into_iter().filter(|l| *l != o.lang));
    order.into_iter().find_map(|lang| layout_lang(&target.join(root_name(m, o, lang))))
}

/// Построить план. `source` — где лежат файлы съёмки на этом компьютере; `target` — папка,
/// в которой появится папка съёмки; `csv` — CSV манифеста для отчёта. Имена на диске — на
/// языке прежней раскладки этой съёмки в `target`, если она там есть, иначе на `o.lang`.
pub fn plan(
    m: &Manifest,
    source: &Path,
    target: &Path,
    o: &Options,
    csv: Option<Vec<u8>>,
) -> Result<Plan, LayoutError> {
    if !target.is_dir() {
        return Err(LayoutError::Invalid(trf("нет папки {path}", &[("path", &target.display())])));
    }
    // серии по времени — номера 001, 002…
    let mut series: Vec<(&str, &str)> = m
        .groups
        .iter()
        .filter(|g| g.kind == "series")
        .map(|g| (g.id.as_str(), g.time.as_ref().and_then(|t| t.first.as_deref()).unwrap_or("")))
        .collect();
    series.sort_by(|a, b| a.1.cmp(b.1).then(a.0.cmp(b.0)));
    let series_no: HashMap<String, usize> =
        series.iter().enumerate().map(|(i, (id, _))| (id.to_string(), i + 1)).collect();

    let lang = existing_lang(m, target, o).unwrap_or(o.lang);
    let root = target.join(root_name(m, o, lang));

    let mut warnings = Vec::new();
    let mut missing = Vec::new();

    // кадры по времени, затем по id — порядок имён и « (2)» детерминирован
    let mut photos: Vec<&Photo> = m.photos.iter().collect();
    photos.sort_by(|a, b| a.capture.time.cmp(&b.capture.time).then(a.photo_id.cmp(&b.photo_id)));
    let mut frames: Vec<Frame> = Vec::new();
    let mut taken: HashMap<String, u32> = HashMap::new(); // имя без расширения (без регистра) → занято
    for p in &photos {
        let Some(primary) = p.primary() else { continue };
        let local = |client_path: &str| -> PathBuf {
            let rel = client_path
                .strip_prefix(&format!("{}/", o.client_root))
                .filter(|_| !o.client_root.is_empty())
                .unwrap_or(client_path);
            crate::scan::absolute(source, rel)
        };
        let src = local(&primary.path);
        if !src.is_file() {
            missing.push(primary.path.clone());
            continue;
        }
        let orig_name = primary.path.rsplit('/').next().unwrap_or(&primary.path).to_string();
        let (orig_stem, ext) = split_ext(&orig_name);
        let stem_raw = if o.file_template.is_empty() {
            orig_stem.to_string()
        } else {
            expand(&o.file_template, &fields_for(m, p, &series_no, lang))
        };
        let stem = clean_name(&stem_raw, on_disk(lang, "Кадр"));
        // одно основание имени на кадр — у JPEG и его RAW (Lightroom видит пару)
        let key = stem.to_lowercase();
        let n = taken.entry(key).and_modify(|n| *n += 1).or_insert(1);
        let stem = numbered(&stem, *n);
        let mut files = vec![(src, with_ext(&stem, ext), Some(p.photo_id.clone()), primary.size as u64, false)];
        for raw in p.files("raw") {
            let rsrc = local(&raw.path);
            if !rsrc.is_file() {
                missing.push(raw.path.clone());
                continue;
            }
            let rname = raw.path.rsplit('/').next().unwrap_or(&raw.path);
            files.push((rsrc, with_ext(&stem, split_ext(rname).1), None, raw.size as u64, true));
        }
        frames.push(Frame { photo: p, files });
    }
    if !missing.is_empty() {
        warnings.push(Warning {
            code: "missing".into(),
            text: trf(
                "в источнике {source} нет файлов: {n} — они не разложатся",
                &[("source", &source.display()), ("n", &missing.len())],
            ),
        });
    }

    let mut b = Builder {
        actions: vec![],
        xmp: vec![],
        contents: vec![],
        dirs: BTreeSet::new(),
        copy_bytes: 0,
        existing_dirs: BTreeSet::new(),
        owners: vec![],
    };
    // XMP-поля кадра
    let groups = m.groups_by_id();
    let mut fields_index: HashMap<&str, usize> = HashMap::new();
    for f in &frames {
        fields_index.insert(&f.photo.photo_id, b.xmp.len());
        b.xmp.push(xmp_fields(m, f.photo, &groups, &series_no, &o.labels, lang));
    }
    let any_src = frames.first().map(|f| f.files[0].0.clone());

    // как оригиналы попадают в «Оригиналы/» и виды — на них
    let links_from_source = match &any_src {
        Some(src) => fsops::probe_hard_link(src, target)?,
        None => true,
    };
    let on_card = crate::cards::mount_of(source)
        .is_some_and(|mnt| mnt.mount != Path::new("/") && mnt.mount.join("DCIM").is_dir());
    let (orig_how, view_how) = match o.mode {
        Mode::Library => {
            // с карты — копия (карту вынут); с того же тома — ссылка; с другого — копия
            let orig = if links_from_source && !on_card { How::Link } else { How::Copy };
            let views = if probe_same_dir_links(target)? { How::Link } else { How::Copy };
            if views == How::Copy {
                warnings.push(Warning {
                    code: "no_links".into(),
                    text: tr("на этом диске нет жёстких ссылок (exFAT, FAT32) — виды будут копиями").into(),
                });
            }
            (Some(orig), views)
        }
        Mode::Move => {
            if !links_from_source || on_card {
                return Err(LayoutError::Invalid(
                    tr("перемещение — только в пределах одного диска и не с карты памяти").into(),
                ));
            }
            if !probe_same_dir_links(target)? {
                return Err(LayoutError::Invalid(
                    tr("на этом диске нет жёстких ссылок — перемещение с видами невозможно").into(),
                ));
            }
            (Some(How::Move), How::Link)
        }
        Mode::Symlinks => {
            if !fsops::probe_symlink(target)? {
                return Err(LayoutError::Invalid(
                    tr("символьные ссылки здесь создать нельзя (Windows без режима разработчика, FAT)").into(),
                ));
            }
            if on_card {
                warnings.push(Warning {
                    code: "symlinks_to_card".into(),
                    text: tr("ссылки ведут на карту памяти: когда её вынут, они перестанут открываться").into(),
                });
            }
            (None, How::Symlink)
        }
        Mode::Copies | Mode::XmpOnly => (None, How::Copy),
    };

    b.mkdir_all(&root);
    // где лежит каждый файл кадра после «Оригиналов»: (путь, исходный файл, хэш, размер)
    let mut placed: HashMap<&str, Vec<Placed>> = HashMap::new();
    if let Some(how) = orig_how {
        let dir = root.join(on_disk(lang, "Оригиналы"));
        b.mkdir_all(&dir);
        for f in &frames {
            let idx = fields_index[f.photo.photo_id.as_str()];
            for (src, name, hash, size, _) in &f.files {
                let dst = dir.join(name);
                b.place(src, &dst, how, *size, hash.clone(), None, Some((idx, src.clone())));
                placed.entry(&f.photo.photo_id).or_default().push((dst, src.clone(), hash.clone(), *size));
            }
        }
    } else {
        for f in &frames {
            for (src, name, hash, size, _) in &f.files {
                // имя на месте — по шаблону, сам файл — исходный
                placed.entry(&f.photo.photo_id).or_default().push((
                    src.with_file_name(name),
                    src.clone(),
                    hash.clone(),
                    *size,
                ));
            }
        }
    }

    // виды
    if o.mode != Mode::XmpOnly {
        for (folder, members) in view_members(m, &frames, &series_no, o, lang) {
            let dir = root.join(&folder);
            b.mkdir_all(&dir);
            for pid in &members {
                let idx = fields_index[pid.as_str()];
                for (at, src, hash, size) in placed.get(pid.as_str()).into_iter().flatten() {
                    let name = at.file_name().expect("имя").to_string_lossy().into_owned();
                    let dst = dir.join(&name);
                    // виды ссылаются на «Оригиналы», а без них — на исходные файлы
                    let from = if orig_how.is_some() { at } else { src };
                    let embed = (view_how == How::Copy && o.embed_xmp && is_jpeg(&name)).then_some(idx);
                    b.place(from, &dst, view_how, *size, hash.clone(), embed, Some((idx, src.clone())));
                }
            }
        }
    }

    // XMP рядом с каждым разложенным файлом, а в режиме XMP — рядом с исходными
    if o.write_xmp {
        let targets: Vec<(PathBuf, usize, PathBuf)> = if o.mode == Mode::XmpOnly {
            frames
                .iter()
                .flat_map(|f| {
                    let idx = fields_index[f.photo.photo_id.as_str()];
                    f.files.iter().map(move |(src, _, _, _, _)| (src.clone(), idx, src.clone()))
                })
                .collect()
        } else {
            b.owners.iter().map(|(dst, idx, origin)| (dst.clone(), *idx, origin.clone())).collect()
        };
        let mut written: BTreeSet<PathBuf> = BTreeSet::new();
        for (file, idx, origin) in targets {
            let name = file.file_name().expect("имя").to_string_lossy().into_owned();
            let origin_name = origin.file_name().expect("имя").to_string_lossy().into_owned();
            let mut sidecars =
                vec![(file.with_file_name(format!("{name}.xmp")), origin.with_file_name(format!("{origin_name}.xmp")))];
            if crate::scan::is_raw(&name) {
                // Lightroom ищет XMP у RAW по имени без расширения
                sidecars.push((
                    file.with_file_name(format!("{}.xmp", split_ext(&name).0)),
                    origin.with_file_name(format!("{}.xmp", split_ext(&origin_name).0)),
                ));
            }
            for (side, origin_side) in sidecars {
                if !written.insert(side.clone()) {
                    continue;
                }
                // основа — существующий XMP рядом с исходным файлом: чужая разметка едет
                // вместе с кадром (в режиме XMP он сам и правится)
                let base = (origin_side != side && origin_side.is_file()).then_some(origin_side);
                b.actions.push(Action::Xmp { path: side, fields: idx, base });
            }
        }
    }

    // отчёт
    let report_dir = root.join("_PhotoRanker");
    b.mkdir_all(&report_dir);
    let manifest_json = serde_json::to_vec_pretty(&m.raw).unwrap_or_default();
    b.write(&report_dir.join("manifest.json"), manifest_json);
    if let Some(csv) = csv {
        b.write(&report_dir.join(on_disk(lang, "отбор.csv")), csv);
    }
    // ссылки отчёта: файл в «Оригиналах», иначе в первом виде, иначе исходный (file://)
    let mut first_place: HashMap<String, PathBuf> = HashMap::new();
    for a in &b.actions {
        if let Action::Place { dst, .. } = a
            && let (Some(n), Ok(rel)) = (dst.file_name(), dst.strip_prefix(&root))
        {
            first_place.entry(n.to_string_lossy().into_owned()).or_insert_with(|| rel.to_path_buf());
        }
    }
    let entries: Vec<(&Photo, String, String)> = frames
        .iter()
        .map(|f| {
            let (src, name, ..) = &f.files[0];
            let in_tree = first_place.get(name).cloned();
            let link = match in_tree {
                Some(rel) => {
                    let parts: Vec<String> =
                        rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
                    let mut all = vec![".."];
                    all.extend(parts.iter().map(String::as_str));
                    report::href(&all)
                }
                None => file_url(src),
            };
            (f.photo, link, name.clone())
        })
        .collect();
    let index = report::index_html(m, &entries, &series_no, lang);
    b.write(&report_dir.join("index.html"), index.into_bytes());

    // место: копии плюс запас (журнал, XMP, сама файловая система) — меньшее из 64 МБ и 5 %
    // свободного, чтобы и флешка заполнялась почти до конца
    if b.copy_bytes > 0
        && let Some(free) = free_space(target)
        && b.copy_bytes + (64u64 << 20).min(free / 20) > free
    {
        return Err(LayoutError::Invalid(trf(
            "не хватает места: нужно {need} ГБ, свободно {free} ГБ",
            &[("need", &format!("{:.1}", b.copy_bytes as f64 / 1e9)), ("free", &format!("{:.1}", free as f64 / 1e9))],
        )));
    }
    Ok(Plan {
        shoot_id: m.shoot.id.clone(),
        revision: m.revision,
        mode: o.mode,
        lang,
        root,
        actions: b.actions,
        xmp_fields: b.xmp,
        contents: b.contents,
        warnings,
        copy_bytes: b.copy_bytes,
        missing,
    })
}

fn file_url(path: &Path) -> String {
    let parts: Vec<String> = path
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(n) => Some(n.to_string_lossy().into_owned()),
            std::path::Component::Prefix(p) => Some(p.as_os_str().to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();
    format!("file:///{}", report::href(&parts.iter().map(String::as_str).collect::<Vec<_>>()))
}

fn is_jpeg(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.ends_with(".jpg") || n.ends_with(".jpeg")
}

/// Ссылки внутри папки (между «Оригиналами» и видами): пробный файл и ссылка на него.
fn probe_same_dir_links(dir: &Path) -> std::io::Result<bool> {
    let probe = dir.join(format!(".~photoranker-probe-src-{}", std::process::id()));
    std::fs::write(&probe, b"probe")?;
    let r = fsops::probe_hard_link(&probe, dir);
    let _ = std::fs::remove_file(&probe);
    r
}

/// Где лежит файл кадра после «Оригиналов»: путь, исходный файл, хэш, размер.
type Placed = (PathBuf, PathBuf, Option<String>, u64);

struct Builder {
    actions: Vec<Action>,
    xmp: Vec<xmp::Fields>,
    contents: Vec<Vec<u8>>,
    dirs: BTreeSet<PathBuf>,
    copy_bytes: u64,
    existing_dirs: BTreeSet<PathBuf>,
    /// Разложенный файл → поля XMP его кадра и исходный файл (для чужого XMP рядом).
    owners: Vec<(PathBuf, usize, PathBuf)>,
}

impl Builder {
    fn mkdir_all(&mut self, dir: &Path) {
        if self.dirs.contains(dir) || self.existing_dirs.contains(dir) {
            return;
        }
        if dir.is_dir() {
            self.existing_dirs.insert(dir.to_path_buf());
            return;
        }
        if let Some(parent) = dir.parent() {
            self.mkdir_all(parent);
        }
        self.dirs.insert(dir.to_path_buf());
        self.actions.push(Action::Mkdir { path: dir.to_path_buf() });
    }

    #[allow(clippy::too_many_arguments)]
    fn place(
        &mut self,
        src: &Path,
        dst: &Path,
        how: How,
        size: u64,
        hash: Option<String>,
        embed: Option<usize>,
        owner: Option<(usize, PathBuf)>,
    ) {
        if how == How::Copy {
            self.copy_bytes += size;
        }
        if let Some((idx, origin)) = owner {
            self.owners.push((dst.to_path_buf(), idx, origin));
        }
        self.actions.push(Action::Place { src: src.to_path_buf(), dst: dst.to_path_buf(), how, size, hash, embed });
    }

    fn write(&mut self, path: &Path, data: Vec<u8>) {
        self.actions.push(Action::Write { path: path.to_path_buf(), content: self.contents.len() });
        self.contents.push(data);
    }
}

/// Папки видов и кадры в них (по id), по порядку.
fn view_members(
    m: &Manifest,
    frames: &[Frame],
    series_no: &HashMap<String, usize>,
    o: &Options,
    lang: Lang,
) -> Vec<(PathBuf, Vec<String>)> {
    let ids: Vec<&Photo> = frames.iter().map(|f| f.photo).collect();
    let mut out: Vec<(PathBuf, Vec<String>)> = Vec::new();
    let pick = |f: &dyn Fn(&Photo) -> bool| -> Vec<String> {
        ids.iter().filter(|p| f(p)).map(|p| p.photo_id.clone()).collect()
    };
    // пустой вид — не папка
    for view in &o.views {
        match view {
            View::Best => out.push((
                View::Best.folder(lang).into(),
                pick(&|p| {
                    let single = p.series.as_ref().is_none_or(|s| s.size <= 1);
                    p.decision.value == "best" || (single && p.decision.value == "keep")
                }),
            )),
            View::Selected => out.push((
                View::Selected.folder(lang).into(),
                pick(&|p| matches!(p.decision.value.as_str(), "best" | "keep")),
            )),
            View::Review => out.push((View::Review.folder(lang).into(), pick(&|p| p.decision.value == "review"))),
            View::Rejected => out.push((View::Rejected.folder(lang).into(), pick(&|p| p.decision.value == "reject"))),
            _ => {
                let kind = match view {
                    View::Series => "series",
                    View::Events => "event",
                    View::People => "person",
                    View::Places => "place",
                    View::Animals => "animal",
                    View::Albums => "album",
                    View::Collections => "manual",
                    _ => unreachable!(),
                };
                let mut groups: Vec<&crate::manifest::Group> = m.groups.iter().filter(|g| g.kind == kind).collect();
                groups.sort_by(|a, b| {
                    let ta = a.time.as_ref().and_then(|t| t.first.clone());
                    let tb = b.time.as_ref().and_then(|t| t.first.clone());
                    ta.cmp(&tb).then(a.id.cmp(&b.id))
                });
                let mut names: HashMap<String, u32> = HashMap::new();
                for g in groups {
                    let members: Vec<String> =
                        ids.iter().filter(|p| p.groups.contains(&g.id)).map(|p| p.photo_id.clone()).collect();
                    // серия из одного кадра — не папка
                    if members.is_empty() || (kind == "series" && members.len() < 2) {
                        continue;
                    }
                    let raw = if kind == "series" {
                        format!("{:03} · {}", series_no.get(&g.id).copied().unwrap_or(0), g.name)
                    } else {
                        g.name.clone()
                    };
                    let name = clean_name(&raw, on_disk(lang, "Без имени"));
                    let n = names.entry(name.to_lowercase()).and_modify(|n| *n += 1).or_insert(1);
                    out.push((PathBuf::from(view.folder(lang)).join(numbered(&name, *n)), members));
                }
            }
        }
    }
    out.retain(|(_, members)| !members.is_empty());
    out
}

/// Решение словом (по-русски — ключ `on_disk`): слова XMP и значки отчёта.
pub fn decision_word(value: &str) -> &'static str {
    match value {
        "best" => "Лучший",
        "review" => "На проверку",
        "reject" => "Брак",
        "duplicate" => "Дубликат",
        _ => "Оставить",
    }
}

fn xmp_fields(
    m: &Manifest,
    p: &Photo,
    groups: &BTreeMap<&str, &crate::manifest::Group>,
    series_no: &HashMap<String, usize>,
    labels: &LabelSet,
    lang: Lang,
) -> xmp::Fields {
    let word = |ru| on_disk(lang, ru);
    let decision = word(decision_word(&p.decision.value));
    let mut keywords = vec!["PhotoRanker".to_string(), decision.to_string()];
    let mut hier = vec![format!("PhotoRanker|{}|{decision}", word("Решение"))];
    let series = p.series.as_ref().and_then(|s| series_no.get(&s.id)).map(|n| format!("{n:03}"));
    if let Some(s) = &series {
        hier.push(format!("PhotoRanker|{}|{s}", word("Серия")));
    }
    let mut people: HashMap<&str, &str> = HashMap::new();
    for gid in &p.groups {
        let Some(g) = groups.get(gid.as_str()) else { continue };
        let (top, as_keyword) = match g.kind.as_str() {
            "finding" => (format!("PhotoRanker|{}", word("Находки")), true),
            "person" => {
                people.insert(&g.id, &g.name);
                (word("Люди").to_string(), true)
            }
            "animal" => (word("Животные").to_string(), true),
            "place" => (word("Места").to_string(), true),
            "event" => (word("События").to_string(), false),
            "album" => (word("Альбомы").to_string(), false),
            "manual" => (word("Коллекции").to_string(), false),
            _ => continue,
        };
        if as_keyword && !keywords.contains(&g.name) {
            keywords.push(g.name.clone());
        }
        let h = format!("{top}|{}", g.name.replace('|', "/"));
        if !hier.contains(&h) {
            hier.push(h);
        }
    }
    let (w, h) = (p.image.width.max(1) as f64, p.image.height.max(1) as f64);
    let faces = p
        .subjects
        .iter()
        .flatten()
        .filter_map(|s| {
            let name = people.get(s.person.as_deref()?)?;
            let [x0, y0, x1, y1] = s.face?;
            Some(xmp::Face {
                name: name.to_string(),
                x: ((x0 + x1) as f64 / 2.0 / w).clamp(0.0, 1.0),
                y: ((y0 + y1) as f64 / 2.0 / h).clamp(0.0, 1.0),
                w: ((x1 - x0) as f64 / w).clamp(0.0, 1.0),
                h: ((y1 - y0) as f64 / h).clamp(0.0, 1.0),
            })
        })
        .collect();
    xmp::Fields {
        rating: p.decision.rating,
        label: p.decision.color.as_deref().and_then(|c| labels.label(c)).map(str::to_string),
        keywords,
        hierarchical: hier,
        faces,
        image_size: Some((p.image.width, p.image.height)),
        photo_id: p.photo_id.clone(),
        series,
        score: p.decision.system.score,
        decision: p.decision.value.clone(),
        revision: m.revision,
    }
}

/// Свободное место тома папки.
pub fn free_space(dir: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let c = CString::new(dir.as_os_str().as_bytes()).ok()?;
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
            return None;
        }
        Some(st.f_bavail as u64 * st.f_frsize as u64)
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
        let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
        let mut free = 0u64;
        let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
        (ok != 0).then_some(free)
    }
}

#[cfg(test)]
mod tests;
