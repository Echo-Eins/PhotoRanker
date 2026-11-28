//! Исполнение плана с журналом, отмена, повтор по разнице (docs/DESKTOP.md, раздел 6).
//!
//! Журнал — `<папка съёмки>/_PhotoRanker/journal/<время>.jsonl`. Действия идут порциями по
//! 256: сначала намерения порции с `fsync`, потом действия, потом отметки «сделано» с
//! `fsync`. Оборванная посреди порции раскладка оставляет намерения без отметок; что из них
//! успело случиться, узнаётся по тождеству (inode ссылки, хэш копии), и отмена убирает
//! только своё.
//!
//! Раскладки одной папки — цепочка: повторная раскладка после новых решений пишет свой
//! журнал на разницу. Отмена — всей цепочки, от новых к старым: диск возвращается к тому,
//! что было до первой.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::fsops::{self, FileId};
use super::{Action, How, LayoutError, Mode, Plan};
use crate::hash;
use crate::lang::{Lang, trf};
use crate::names::numbered;
use crate::state::{self, State};
use crate::xmp;

const BATCH: usize = 256;
pub const JOURNAL_DIR: &str = "_PhotoRanker/journal";

/// Что сделано (результат действия) — по нему отмена узнаёт своё.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Done {
    Mkdir {
        path: PathBuf,
    },
    /// `id` — тождество файла; нулевое — ещё не известно (ссылка на файл, который кладётся
    /// в той же порции): сверка тогда — с `src`.
    Link {
        path: PathBuf,
        src: PathBuf,
        id: FileId,
    },
    Symlink {
        path: PathBuf,
        target: PathBuf,
    },
    /// `hash` пуст, пока копия не сделана (RAW без известного хэша): сверка — с `src`.
    Copy {
        path: PathBuf,
        src: PathBuf,
        hash: String,
        size: u64,
    },
    Move {
        from: PathBuf,
        path: PathBuf,
        id: FileId,
    },
    /// Новый файл (XMP, отчёт).
    File {
        path: PathBuf,
        hash: String,
    },
    /// Правка существующего файла: прежнее содержимое — в `backup`.
    Edit {
        path: PathBuf,
        before: String,
        backup: PathBuf,
        mtime_ns: Option<i64>,
        after: String,
    },
    /// Повтор по разнице: убрано своё прошлое (отмена этого не возвращает — дальше по
    /// цепочке оно всё равно убирается).
    Removed {
        path: PathBuf,
    },
}

impl Done {
    fn path(&self) -> &Path {
        match self {
            Done::Mkdir { path }
            | Done::Link { path, .. }
            | Done::Symlink { path, .. }
            | Done::Copy { path, .. }
            | Done::Move { path, .. }
            | Done::File { path, .. }
            | Done::Edit { path, .. }
            | Done::Removed { path } => path,
        }
    }
}

/// Строка журнала. `lang` в начале — язык имён на диске; в журналах до него его нет — русский.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "line", rename_all = "snake_case")]
enum Line {
    Begin { v: u32, shoot_id: String, revision: i64, mode: Mode, root: PathBuf, at: String, lang: Option<Lang> },
    Intent { seq: usize, done: Done },
    Done { seq: usize },
    End { at: String, ok: bool },
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ApplyReport {
    pub journal: PathBuf,
    pub root: PathBuf,
    pub created: usize,
    pub kept: usize,
    pub removed: usize,
    pub renamed: Vec<(PathBuf, PathBuf)>,
    pub warnings: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct UndoReport {
    pub root: PathBuf,
    pub journals: usize,
    pub removed: usize,
    pub restored: usize,
    pub absent: usize,
    /// Изменено человеком после раскладки — оставлено как есть.
    pub kept_changed: Vec<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutEntry {
    pub journal: PathBuf,
    pub shoot_id: String,
    pub revision: i64,
    pub mode: Mode,
    pub at: String,
    pub complete: bool,
    pub actions: usize,
}

struct Writer {
    file: File,
    seq: usize,
}

impl Writer {
    fn line(&mut self, l: &Line) -> Result<(), LayoutError> {
        let mut s = serde_json::to_string(l).map_err(|e| LayoutError::Invalid(e.to_string()))?;
        s.push('\n');
        self.file.write_all(s.as_bytes())?;
        Ok(())
    }
    fn sync(&mut self) -> Result<(), LayoutError> {
        self.file.sync_data()?;
        Ok(())
    }
}

/// Записи журналов папки съёмки, от старых к новым: (журнал, сделанное по порядку).
fn chain(root: &Path) -> Result<Vec<(PathBuf, Vec<Done>, bool)>, LayoutError> {
    let dir = root.join(JOURNAL_DIR);
    let mut files: Vec<PathBuf> = match fs::read_dir(&dir) {
        Ok(rd) => rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "jsonl")).collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => vec![],
        Err(e) => return Err(e.into()),
    };
    files.sort();
    let mut out = vec![];
    for f in files {
        // последняя строка намерения с номером — уточнённый результат
        let mut intents: BTreeMap<usize, Done> = BTreeMap::new();
        let mut complete = false;
        for line in BufReader::new(File::open(&f)?).lines() {
            let line = line?;
            // обрыв посреди строки (сбой питания) — конец журнала
            let Ok(l) = serde_json::from_str::<Line>(&line) else { break };
            match l {
                Line::Intent { seq, done: d } => {
                    intents.insert(seq, d);
                }
                Line::Done { .. } => {}
                Line::End { ok, .. } => complete = ok,
                Line::Begin { .. } => {}
            }
        }
        // намерение без отметки — «может быть, сделано»: решает проверка тождества
        out.push((f, intents.into_values().collect(), complete));
    }
    Ok(out)
}

/// Своё ли это всё ещё (не изменено человеком).
fn still_ours(d: &Done) -> bool {
    match d {
        Done::Mkdir { path } => path.is_dir(),
        Done::Link { path, src, id } => {
            let want = if *id == FileId::UNKNOWN { fsops::file_id(src).ok() } else { Some(*id) };
            want.is_some() && fsops::file_id(path).ok() == want
        }
        Done::Move { path, id, .. } => fsops::file_id(path).ok().as_ref() == Some(id),
        Done::Symlink { path, target } => fs::read_link(path).ok().as_deref() == Some(target.as_path()),
        Done::Copy { path, src, hash: h, size } => {
            if !fs::metadata(path).is_ok_and(|m| m.len() == *size || !h.is_empty()) {
                return false;
            }
            let want = if h.is_empty() { hash::hash_file(src).ok().map(|x| x.0) } else { Some(h.clone()) };
            match want {
                Some(w) => hash::hash_file(path).is_ok_and(|(x, _)| x == w),
                // исходного уже нет (карту вынули), а копия оборвалась до записи хэша: размер
                None => fs::metadata(path).is_ok_and(|m| m.len() == *size),
            }
        }
        Done::File { path, hash: h } | Done::Edit { path, after: h, .. } => {
            hash::hash_file(path).is_ok_and(|(x, _)| &x == h)
        }
        Done::Removed { .. } => false,
    }
}

/// Что сейчас лежит от прежних раскладок папки (путь → запись), без убранного.
fn current(chain: &[(PathBuf, Vec<Done>, bool)]) -> BTreeMap<PathBuf, Done> {
    let mut m = BTreeMap::new();
    for (_, items, _) in chain {
        for d in items {
            match d {
                Done::Removed { path } => {
                    m.remove(path);
                }
                other => {
                    m.insert(other.path().to_path_buf(), other.clone());
                }
            }
        }
    }
    m
}

fn timestamp() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H-%M-%S%.3f").to_string()
}

/// Исполнить план. Повторная раскладка той же папки — разница: совпадающее не трогается,
/// лишнее своё убирается, занятое чужим имя — « (2)».
pub fn apply(plan: &Plan, state: Option<&State>, progress: &dyn Fn(usize, usize)) -> Result<ApplyReport, LayoutError> {
    let root = &plan.root;
    let prev_chain = chain(root)?;
    let prev = current(&prev_chain);
    // папка журнала — первыми действиями (тоже в журнал: отмена её уберёт)
    let mut pre_dirs = vec![];
    for dir in [root.clone(), root.join("_PhotoRanker"), root.join(JOURNAL_DIR)] {
        if !dir.is_dir() {
            fs::create_dir(&dir)?;
            pre_dirs.push(dir);
        }
    }
    let journal = root.join(JOURNAL_DIR).join(format!("{}.jsonl", timestamp()));
    let file = OpenOptions::new().create_new(true).append(true).open(&journal)?;
    let mut w = Writer { file, seq: 0 };
    w.line(&Line::Begin {
        v: 1,
        shoot_id: plan.shoot_id.clone(),
        revision: plan.revision,
        mode: plan.mode,
        root: root.clone(),
        at: state::now(),
        lang: Some(plan.lang),
    })?;
    for d in pre_dirs {
        let seq = w.seq;
        w.seq += 1;
        w.line(&Line::Intent { seq, done: Done::Mkdir { path: d } })?;
        w.line(&Line::Done { seq })?;
    }
    w.sync()?;
    let backups = journal.with_extension("before");
    let mut report = ApplyReport { journal: journal.clone(), root: root.clone(), ..Default::default() };
    report.warnings = plan.warnings.iter().map(|w| w.text.clone()).collect();
    let mut ctx = Ctx {
        plan,
        prev: &prev,
        renamed: HashMap::new(),
        planned: BTreeSet::new(),
        backups,
        edits: 0,
        report: &mut report,
    };
    let total = plan.actions.len();
    let result = (|| -> Result<(), LayoutError> {
        for (i, chunk) in plan.actions.chunks(BATCH).enumerate() {
            // решить, что делать с каждым действием порции, и записать намерения
            let mut todo: Vec<(usize, Done, &Action)> = vec![];
            for a in chunk {
                if let Some(d) = ctx.decide(a)? {
                    let seq = w.seq;
                    w.seq += 1;
                    w.line(&Line::Intent { seq, done: d.clone() })?;
                    todo.push((seq, d, a));
                }
            }
            w.sync()?;
            for (seq, d, a) in todo {
                let d = ctx.perform(a, d)?;
                // результат мог уточниться (хэш копии) — новая строка намерения перед отметкой
                w.line(&Line::Intent { seq, done: d })?;
                w.line(&Line::Done { seq })?;
                ctx.report.created += 1;
            }
            w.sync()?;
            progress(((i + 1) * BATCH).min(total), total);
        }
        // лишнее своё от прежних раскладок
        let planned = ctx.planned.clone();
        let mut stale: Vec<&Done> = prev.values().filter(|d| !planned.contains(d.path())).collect();
        // сначала файлы, потом папки — глубже раньше
        stale.sort_by_key(|d| (matches!(d, Done::Mkdir { .. }), std::cmp::Reverse(d.path().components().count())));
        for d in stale {
            if matches!(d, Done::Mkdir { .. }) && d.path().starts_with(root.join("_PhotoRanker")) {
                continue;
            }
            if let Some(removed) = remove_if_ours(d, &mut UndoReport::default())? {
                let seq = w.seq;
                w.seq += 1;
                w.line(&Line::Intent { seq, done: Done::Removed { path: removed } })?;
                w.line(&Line::Done { seq })?;
                ctx.report.removed += 1;
            }
        }
        w.sync()?;
        Ok(())
    })();
    let ok = result.is_ok();
    if let Err(e) = &result {
        report.error = Some(e.to_string());
    }
    w.line(&Line::End { at: state::now(), ok })?;
    w.sync()?;
    if let Some(st) = state {
        let _ = st.conn().execute(
            "INSERT INTO layouts (id, server_id, shoot_id, target, mode, revision, journal, state, created_at, report)
             VALUES (?1, '', ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            rusqlite::params![
                journal.to_string_lossy(),
                plan.shoot_id,
                root.to_string_lossy(),
                serde_json::to_string(&plan.mode).unwrap_or_default(),
                plan.revision,
                journal.to_string_lossy(),
                if ok { "done" } else { "failed" },
                state::now(),
                serde_json::to_string(&report).unwrap_or_default(),
            ],
        );
    }
    result.map(|_| report)
}

struct Ctx<'a> {
    plan: &'a Plan,
    prev: &'a BTreeMap<PathBuf, Done>,
    /// Планируемое имя → настоящее (занятое чужим получает « (2)»).
    renamed: HashMap<PathBuf, PathBuf>,
    planned: BTreeSet<PathBuf>,
    backups: PathBuf,
    edits: usize,
    report: &'a mut ApplyReport,
}

impl Ctx<'_> {
    /// Имя XMP или файла с учётом переименованного «хозяина».
    fn actual(&self, path: &Path) -> PathBuf {
        if let Some(p) = self.renamed.get(path) {
            return p.clone();
        }
        // XMP рядом с переименованным файлом: «имя.ext.xmp» и «имя.xmp»
        let s = path.to_string_lossy();
        if let Some(owner) = s.strip_suffix(".xmp") {
            if let Some(p) = self.renamed.get(Path::new(owner)) {
                return PathBuf::from(format!("{}.xmp", p.to_string_lossy()));
            }
            for (from, to) in &self.renamed {
                if from.with_extension("xmp") == path {
                    return to.with_extension("xmp");
                }
            }
        }
        path.to_path_buf()
    }

    /// Запомнить настоящее имя файла (XMP рядом пойдёт за ним).
    fn keep_name(&mut self, planned: &Path, actual: &Path) {
        self.planned.insert(actual.to_path_buf());
        if planned != actual {
            self.renamed.insert(planned.to_path_buf(), actual.to_path_buf());
            self.report.renamed.push((planned.to_path_buf(), actual.to_path_buf()));
        }
    }

    /// Что сделать с действием: None — уже на месте (прежняя раскладка), иначе — запись
    /// намерения с ожидаемым результатом.
    fn decide(&mut self, a: &Action) -> Result<Option<Done>, LayoutError> {
        match a {
            Action::Mkdir { path } => {
                self.planned.insert(path.clone());
                if path.is_dir() {
                    return Ok(None);
                }
                Ok(Some(Done::Mkdir { path: path.clone() }))
            }
            Action::Place { src, dst, how, size, hash: h, embed } => {
                let planned = self.actual(dst);
                // имена по порядку: своё прежнее и то же самое — оставить; свободное — занять;
                // чужое — дальше (« (2)», « (3)»…)
                let name = planned.file_name().expect("имя").to_string_lossy().into_owned();
                let mut n = 1;
                loop {
                    let cand = if n == 1 { planned.clone() } else { planned.with_file_name(numbered(&name, n)) };
                    n += 1;
                    if self.planned.contains(&cand) {
                        continue;
                    }
                    if let Some(prev) = self.prev.get(&cand) {
                        let same = match (prev, how) {
                            (Done::Link { .. }, How::Link) => {
                                still_ours(prev) && fsops::file_id(src).ok() == fsops::file_id(&cand).ok()
                            }
                            (Done::Move { id, .. }, How::Move) => {
                                still_ours(prev) && fsops::file_id(&cand).ok().as_ref() == Some(id)
                            }
                            (Done::Symlink { target, .. }, How::Symlink) => target == src && still_ours(prev),
                            (Done::Copy { hash: ph, src: psrc, .. }, How::Copy) if embed.is_none() => {
                                still_ours(prev) && psrc == src && h.as_ref().is_none_or(|h| h == ph)
                            }
                            (Done::Copy { src: psrc, .. }, How::Copy) => {
                                // копия с XMP внутри: тот же источник — правится заново ниже
                                let _ = psrc;
                                false
                            }
                            _ => false,
                        };
                        if same {
                            self.keep_name(&planned, &cand);
                            self.report.kept += 1;
                            return Ok(None);
                        }
                        // своё, но другое (решение изменилось, файл заменён) — убрать и положить заново
                        if still_ours(prev) {
                            remove_if_ours(prev, &mut UndoReport::default())?;
                        }
                    }
                    if fs::symlink_metadata(&cand).is_ok() {
                        continue; // чужое
                    }
                    self.keep_name(&planned, &cand);
                    let _ = size;
                    return Ok(Some(match how {
                        How::Link => Done::Link { path: cand, src: src.clone(), id: FileId::UNKNOWN },
                        How::Symlink => Done::Symlink { path: cand, target: src.clone() },
                        How::Copy => Done::Copy { path: cand, src: src.clone(), hash: String::new(), size: *size },
                        How::Move => Done::Move { from: src.clone(), path: cand, id: fsops::file_id(src)? },
                    }));
                }
            }
            Action::Xmp { path, .. } | Action::Write { path, .. } => {
                let path = self.actual(path);
                self.planned.insert(path.clone());
                let exists = path.is_file();
                // существующий файл — правка с копией прежнего содержимого; не изменилось —
                // не трогать
                if exists {
                    let current = fs::read(&path)?;
                    let before = hash::hash_bytes(&current);
                    if self.content_for(a, &current).is_some_and(|new| hash::hash_bytes(&new) == before) {
                        self.report.kept += 1;
                        return Ok(None);
                    }
                    self.edits += 1;
                    let backup = self.backups.join(format!("{:06}", self.edits));
                    return Ok(Some(Done::Edit {
                        path: path.clone(),
                        before,
                        backup,
                        mtime_ns: fsops::mtime_ns(&path),
                        after: String::new(),
                    }));
                }
                Ok(Some(Done::File { path, hash: String::new() }))
            }
        }
    }

    /// Новое содержимое файла поверх текущего (None — XMP не разобрать).
    fn content_for(&self, a: &Action, current: &[u8]) -> Option<Vec<u8>> {
        match a {
            Action::Xmp { fields, .. } => xmp::merge(&String::from_utf8_lossy(current), &self.plan.xmp_fields[*fields])
                .ok()
                .map(String::into_bytes),
            Action::Write { content, .. } => Some(self.plan.contents[*content].clone()),
            _ => None,
        }
    }

    fn perform(&mut self, a: &Action, d: Done) -> Result<Done, LayoutError> {
        Ok(match (a, d) {
            (Action::Mkdir { .. }, d @ Done::Mkdir { .. }) => {
                fs::create_dir(d.path())?;
                d
            }
            (Action::Place { src, .. }, Done::Link { path, src: s, .. }) => {
                fs::hard_link(src, &path)?;
                let id = fsops::file_id(&path)?;
                Done::Link { path, src: s, id }
            }
            (Action::Place { src, .. }, Done::Symlink { path, target }) => {
                fsops::symlink(src, &path)?;
                Done::Symlink { path, target }
            }
            (Action::Place { src, hash: h, embed, .. }, Done::Copy { path, src: s, .. }) => {
                let hash = fsops::copy_verified(src, &path, h.as_deref())?;
                match embed {
                    Some(idx) => {
                        // XMP внутрь копии JPEG: копия уже своя и проверена — переписывается
                        // через временное имя
                        let data = fs::read(&path)?;
                        let with = xmp::embed_in_jpeg(&data, &self.plan.xmp_fields[*idx])
                            .map_err(|e| LayoutError::Invalid(e.to_string()))?;
                        let mtime = fsops::mtime_ns(&path).map(fsops::system_time);
                        fsops::replace_contents(&path, &with, mtime)?;
                        Done::Copy { path, src: s, hash: hash::hash_bytes(&with), size: with.len() as u64 }
                    }
                    None => Done::Copy { path: path.clone(), src: s, size: fs::metadata(&path)?.len(), hash },
                }
            }
            (Action::Place { src, .. }, Done::Move { from, path, id }) => {
                fsops::rename_noreplace(src, &path)?;
                Done::Move { from, path, id }
            }
            (Action::Xmp { fields, base, .. }, Done::File { path, .. }) => {
                let f = &self.plan.xmp_fields[*fields];
                let text = match base {
                    Some(b) => match fs::read_to_string(b).ok().and_then(|t| xmp::merge(&t, f).ok()) {
                        Some(t) => t,
                        None => {
                            let text = trf("XMP {path} не разобрать — записан новый", &[("path", &b.display())]);
                            self.report.warnings.push(text);
                            xmp::new_sidecar(f)
                        }
                    },
                    None => xmp::new_sidecar(f),
                };
                fsops::write_new(&path, text.as_bytes())?;
                Done::File { path, hash: hash::hash_bytes(text.as_bytes()) }
            }
            (Action::Write { content, .. }, Done::File { path, .. }) => {
                let data = &self.plan.contents[*content];
                fsops::write_new(&path, data)?;
                Done::File { path, hash: hash::hash_bytes(data) }
            }
            (a @ (Action::Xmp { .. } | Action::Write { .. }), Done::Edit { path, before, backup, mtime_ns, .. }) => {
                let old = fs::read(&path)?;
                fs::create_dir_all(backup.parent().expect("папка"))?;
                fsops::write_new(&backup, &old)?;
                let Some(new) = self.content_for(a, &old) else {
                    // чужой нечитаемый XMP не трогается
                    let text = trf("{path}: XMP не разобрать — оставлен как есть", &[("path", &path.display())]);
                    self.report.warnings.push(text);
                    fs::remove_file(&backup)?;
                    return Ok(Done::Edit { path, before: before.clone(), backup, mtime_ns, after: before });
                };
                fsops::replace_contents(&path, &new, None)?;
                Done::Edit { path, before, backup, mtime_ns, after: hash::hash_bytes(&new) }
            }
            (a, d) => {
                let text = trf("внутренняя ошибка: {a} → {d}", &[("a", &format!("{a:?}")), ("d", &format!("{d:?}"))]);
                return Err(LayoutError::Invalid(text));
            }
        })
    }
}

/// Убрать своё, если оно всё ещё своё. Возвращает убранный путь.
fn remove_if_ours(d: &Done, r: &mut UndoReport) -> Result<Option<PathBuf>, LayoutError> {
    let path = d.path().to_path_buf();
    if fs::symlink_metadata(&path).is_err() {
        r.absent += 1;
        return Ok(None);
    }
    match d {
        Done::Removed { .. } => Ok(None),
        Done::Mkdir { .. } => {
            // только пустую
            match fs::remove_dir(&path) {
                Ok(()) => {
                    r.removed += 1;
                    Ok(Some(path))
                }
                Err(_) => {
                    r.kept_changed.push(path);
                    Ok(None)
                }
            }
        }
        Done::Move { from, .. } => {
            if still_ours(d) {
                fsops::rename_noreplace(&path, from)?;
                r.restored += 1;
                Ok(Some(path))
            } else {
                r.kept_changed.push(path);
                Ok(None)
            }
        }
        Done::Edit { backup, mtime_ns, before, .. } => {
            if still_ours(d) {
                if backup.is_file() {
                    let old = fs::read(backup)?;
                    if hash::hash_bytes(&old) != *before {
                        r.kept_changed.push(path);
                        return Ok(None);
                    }
                    fsops::replace_contents(&path, &old, mtime_ns.map(fsops::system_time))?;
                }
                r.restored += 1;
                Ok(Some(path))
            } else {
                r.kept_changed.push(path);
                Ok(None)
            }
        }
        _ => {
            if still_ours(d) {
                fs::remove_file(&path)?;
                r.removed += 1;
                Ok(Some(path))
            } else {
                r.kept_changed.push(path);
                Ok(None)
            }
        }
    }
}

/// Отменить все раскладки папки съёмки (по журналу или самой папке): от новых к старым.
pub fn undo(journal_or_root: &Path, state: Option<&State>) -> Result<UndoReport, LayoutError> {
    let root = find_root(journal_or_root)?;
    let chain = chain(&root)?;
    let mut r = UndoReport { root: root.clone(), journals: chain.len(), ..Default::default() };
    if chain.is_empty() {
        return Err(LayoutError::Invalid(trf("в {path} нет журналов раскладки", &[("path", &root.display())])));
    }
    // история — в состоянии приложения: журналы уйдут вместе с папкой
    let history = state.and_then(State::dir).map(|d| d.join("layouts"));
    if let Some(h) = &history {
        let _ = fs::create_dir_all(h);
        for (j, _, _) in &chain {
            let name = format!(
                "{}-{}",
                hash::hash_bytes(root.to_string_lossy().as_bytes()),
                j.file_name().unwrap().to_string_lossy()
            );
            let _ = fs::copy(j, h.join(name));
        }
    }
    let journal_dir = root.join(JOURNAL_DIR);
    let mut dirs: Vec<Done> = vec![];
    for (_, items, _) in chain.iter().rev() {
        for d in items.iter().rev() {
            match d {
                Done::Mkdir { path } if path.starts_with(root.join("_PhotoRanker")) || *path == root => {
                    dirs.push(d.clone())
                }
                Done::Removed { .. } => {}
                _ => {
                    remove_if_ours(d, &mut r)?;
                }
            }
        }
    }
    // остатки оборванных копий в своих папках
    for (_, items, _) in &chain {
        for d in items {
            if let Done::Mkdir { path } = d {
                for e in fs::read_dir(path).into_iter().flatten().flatten() {
                    if e.file_name().to_string_lossy().starts_with(".~photoranker-") {
                        let _ = fs::remove_file(e.path());
                    }
                }
            }
        }
    }
    // журналы и копии прежнего содержимого — свои, последними
    if journal_dir.is_dir() {
        for (j, _, _) in &chain {
            let _ = fs::remove_file(j);
            let _ = fs::remove_dir_all(j.with_extension("before"));
        }
    }
    for d in dirs {
        remove_if_ours(&d, &mut r)?;
    }
    if let Some(st) = state {
        let _ = st.conn().execute("UPDATE layouts SET state = 'undone' WHERE target = ?1", [root.to_string_lossy()]);
    }
    Ok(r)
}

fn find_root(p: &Path) -> Result<PathBuf, LayoutError> {
    let mut cur = Some(p);
    while let Some(c) = cur {
        if c.join(JOURNAL_DIR).is_dir() {
            return Ok(c.to_path_buf());
        }
        cur = c.parent();
    }
    Err(LayoutError::Invalid(trf("{path} — не раскладка PhotoRanker", &[("path", &p.display())])))
}

/// Язык имён прежней раскладки в папке съёмки (по первому журналу); None — журналов нет.
pub fn layout_lang(root: &Path) -> Option<Lang> {
    let dir = root.join(JOURNAL_DIR);
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "jsonl"))
        .collect();
    files.sort();
    let first = files.into_iter().next()?;
    let line = BufReader::new(File::open(first).ok()?).lines().next()?.ok()?;
    match serde_json::from_str::<Line>(&line) {
        Ok(Line::Begin { lang, .. }) => Some(lang.unwrap_or_default()),
        // начало не прочесть — раскладка всё равно есть, а журналы без языка — русские
        _ => Some(Lang::Ru),
    }
}

/// Раскладки папки (папки съёмки или папки, где лежат папки съёмок).
pub fn list(target: &Path) -> Result<Vec<LayoutEntry>, LayoutError> {
    let mut roots = vec![];
    if target.join(JOURNAL_DIR).is_dir() {
        roots.push(target.to_path_buf());
    } else if let Ok(rd) = fs::read_dir(target) {
        for e in rd.flatten() {
            if e.path().join(JOURNAL_DIR).is_dir() {
                roots.push(e.path());
            }
        }
    }
    roots.sort();
    let mut out = vec![];
    for root in roots {
        for (j, items, complete) in chain(&root)? {
            let begin = BufReader::new(File::open(&j)?)
                .lines()
                .next()
                .and_then(|l| l.ok())
                .and_then(|l| serde_json::from_str::<Line>(&l).ok());
            if let Some(Line::Begin { shoot_id, revision, mode, at, .. }) = begin {
                out.push(LayoutEntry { journal: j, shoot_id, revision, mode, at, complete, actions: items.len() });
            }
        }
    }
    Ok(out)
}
