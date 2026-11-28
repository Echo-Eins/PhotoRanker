//! Свойства раскладки: план детерминирован; раскладка → отмена возвращает дерево бит в бит
//! (имена, содержимое, права, время изменения прежних файлов) во всех режимах; повтор по
//! разнице; чужое не трогается.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use proptest::prelude::*;

use super::*;
use crate::manifest::Manifest;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Entry {
    Dir,
    File { hash: String, mode: u32, mtime: i64 },
    Link(PathBuf),
}

/// Снимок дерева: путь → что там.
pub fn snapshot(root: &Path) -> BTreeMap<PathBuf, Entry> {
    let mut out = BTreeMap::new();
    for e in walkdir::WalkDir::new(root).follow_links(false).sort_by_file_name() {
        let e = e.unwrap();
        let rel = e.path().strip_prefix(root).unwrap().to_path_buf();
        let ft = e.file_type();
        let entry = if ft.is_dir() {
            Entry::Dir
        } else if ft.is_symlink() {
            Entry::Link(fs::read_link(e.path()).unwrap())
        } else {
            let m = e.metadata().unwrap();
            #[cfg(unix)]
            let mode = std::os::unix::fs::PermissionsExt::mode(&m.permissions());
            #[cfg(not(unix))]
            let mode = 0;
            Entry::File { hash: crate::hash::hash_file(e.path()).unwrap().0, mode, mtime: crate::scan::mtime_ns(&m) }
        };
        out.insert(rel, entry);
    }
    out
}

pub struct Photo<'a> {
    pub name: &'a str,
    pub value: &'a str,
    pub rating: i64,
    pub series: Option<(&'a str, i64, i64)>,
    pub groups: Vec<&'a str>,
    pub raw: bool,
    pub color: Option<&'a str>,
}

fn jpeg(seed: u8) -> Vec<u8> {
    let mut v = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10];
    v.extend_from_slice(b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
    v.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x03, seed, seed.wrapping_mul(7), 0xFF, 0xD9]);
    v
}

/// Источник с файлами и манифест про них.
pub fn fixture(dir: &Path, photos: &[Photo], groups: &[(&str, &str, &str)]) -> (PathBuf, Manifest) {
    let source = dir.join("card");
    let mut items = vec![];
    for (i, p) in photos.iter().enumerate() {
        // имя с папкой («101CANON/IMG_0001.JPG») — в своей папке DCIM, иначе — в 100CANON
        let rel = if p.name.contains('/') { p.name.to_string() } else { format!("100CANON/{}", p.name) };
        let path = crate::scan::absolute(&source.join("DCIM"), &rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let data = jpeg(i as u8);
        fs::write(&path, &data).unwrap();
        let id = crate::hash::hash_bytes(&data);
        let mut files = vec![
            serde_json::json!({"path": format!("card/DCIM/{rel}"), "role": "primary", "size": data.len(), "mtime": null}),
        ];
        if p.raw {
            let raw_rel = rel.replace(".JPG", ".CR3");
            let raw = format!("RAW{i}").into_bytes();
            fs::write(crate::scan::absolute(&source.join("DCIM"), &raw_rel), &raw).unwrap();
            files.push(serde_json::json!({"path": format!("card/DCIM/{raw_rel}"), "role": "raw", "size": raw.len(), "mtime": null}));
        }
        let series =
            p.series.map(|(id, pos, size)| serde_json::json!({"id": id, "position": pos, "size": size, "best": []}));
        let mut gs: Vec<String> = p.groups.iter().map(|g| g.to_string()).collect();
        if let Some((sid, _, _)) = p.series {
            gs.push(sid.to_string());
        }
        items.push(serde_json::json!({
            "photo_id": id, "revision": 1, "client": {"files": files},
            "image": {"format": "jpeg", "source": "file", "width": 600, "height": 400},
            "capture": {"time": format!("2026-10-07T12:{:02}:00", i), "time_zone": null, "time_source": "exif", "camera": "Canon EOS R6",
                        "lens": null, "focal_mm": null, "f_number": null, "exposure_s": null, "iso": null, "gps": null},
            "analysis": {}, "decision": {"value": p.value, "rating": p.rating, "color": p.color, "source": "system",
                "system": {"value": p.value, "rating": p.rating, "color": null, "rank": 1, "of": 1, "score": 0.5, "contested": false, "reason": "глаза открыты"}, "user": null},
            "series": series, "main": null, "findings": [{"code": "blur.subject_motion", "effect": "warn", "severity": 0.5, "confidence": 0.9, "subject": null, "region": null, "text": "Смаз объекта", "evidence": {}}],
            "contributions": [], "subjects": [{"index": 0, "kind": "person", "label": "person", "box": [100, 50, 300, 350], "score": 0.9, "prominence": 0.5, "face": [150, 60, 250, 180], "person": "per_1"}],
            "people": null, "animals": null, "exposure": null, "keywords": [], "groups": gs, "duplicate_of": null, "place": null, "ui_path": "/#/x"
        }));
    }
    let groups: Vec<serde_json::Value> = groups
        .iter()
        .map(|(id, kind, name)| serde_json::json!({"id": id, "revision": 1, "kind": kind, "name": name, "name_source": "auto", "parent": null,
            "size": 1, "cover": null, "time": {"first": "2026-10-07T12:00:00", "last": null}, "stats": {}, "geo": null, "rule": null, "ui_path": "/#/"}))
        .collect();
    let m = serde_json::json!({
        "schema": crate::manifest::SCHEMA, "generated_at": "2026-10-11T12:00:00+03:00", "revision": 3, "base_revision": null,
        "server": {"name": "Дом-ПК", "version": "0.1", "code": "x", "pipeline": "p"},
        "shoot": {"id": "sht", "name": "Свадьба Ани", "first": null, "last": null},
        "device": {"id": "dev", "name": "Ноутбук"}, "preset": "default", "summary": {},
        "groups": groups, "photos": items, "removed": {"photos": [], "groups": []}, "errors": []
    });
    (source, Manifest::from_value(m).unwrap())
}

fn sample(dir: &Path) -> (PathBuf, Manifest) {
    fixture(
        dir,
        &[
            Photo {
                name: "IMG_0001.JPG",
                value: "best",
                rating: 4,
                series: Some(("ser_a", 1, 2)),
                groups: vec!["per_1", "evt_1"],
                raw: true,
                color: Some("green"),
            },
            Photo {
                name: "IMG_0002.JPG",
                value: "keep",
                rating: 2,
                series: Some(("ser_a", 2, 2)),
                groups: vec!["evt_1"],
                raw: false,
                color: None,
            },
            Photo {
                name: "IMG_0003.JPG",
                value: "reject",
                rating: -1,
                series: None,
                groups: vec!["fnd_1"],
                raw: false,
                color: None,
            },
            Photo {
                name: "IMG_0004.JPG",
                value: "keep",
                rating: 2,
                series: None,
                groups: vec![],
                raw: false,
                color: Some("red"),
            },
        ],
        &[
            ("ser_a", "series", "12:00 · 2 кадра"),
            ("per_1", "person", "Анна"),
            ("evt_1", "event", "Банкет"),
            ("fnd_1", "finding", "Смаз объекта"),
        ],
    )
}

fn opts(mode: Mode) -> Options {
    Options { mode, client_root: "card".into(), ..Options::default() }
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> =
        fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

#[test]
fn library_layout_then_undo_is_bit_for_bit() {
    let dir = tempfile::tempdir().unwrap();
    let (source, m) = sample(dir.path());
    let target = dir.path().join("Фото");
    fs::create_dir(&target).unwrap();
    let before_src = snapshot(&source);
    let before = snapshot(&target);
    let plan = plan(&m, &source, &target, &opts(Mode::Library), Some(b"csv".to_vec())).unwrap();
    let again = super::plan(&m, &source, &target, &opts(Mode::Library), Some(b"csv".to_vec())).unwrap();
    assert_eq!(plan.actions, again.actions, "план детерминирован");
    assert_eq!(plan.root, target.join("2026-10-07 Свадьба Ани"));
    let report = apply(&plan, None, &|_, _| {}).unwrap();
    assert!(report.error.is_none() && report.renamed.is_empty());
    let root = &plan.root;
    assert_eq!(names(root), ["_PhotoRanker", "Брак", "Лучшие", "Люди", "Оригиналы", "Отбор", "Серии", "События"]);
    // RAW рядом с JPEG — то же основание имени; XMP и у RAW по имени без расширения
    let orig = names(&root.join("Оригиналы"));
    for n in ["IMG_0001.JPG", "IMG_0001.CR3", "IMG_0001.JPG.xmp", "IMG_0001.CR3.xmp", "IMG_0001.xmp", "IMG_0004.JPG"] {
        assert!(orig.contains(&n.to_string()), "{n}: {orig:?}");
    }
    // Лучшие: лучший серии и одиночный без брака; брак отдельно
    assert_eq!(
        names(&root.join("Лучшие")).into_iter().filter(|n| !n.ends_with(".xmp")).collect::<Vec<_>>(),
        ["IMG_0001.CR3", "IMG_0001.JPG", "IMG_0004.JPG"]
    );
    assert!(names(&root.join("Брак")).contains(&"IMG_0003.JPG".to_string()));
    assert_eq!(names(&root.join("Серии")), ["001 · 12：00 · 2 кадра"]);
    // виды — те же файлы, что «Оригиналы» (жёсткие ссылки), а «Оригиналы» — ссылки на источник
    let a = fsops::file_id(&root.join("Лучшие/IMG_0001.JPG")).unwrap();
    assert_eq!(a, fsops::file_id(&root.join("Оригиналы/IMG_0001.JPG")).unwrap());
    assert_eq!(a, fsops::file_id(&source.join("DCIM/100CANON/IMG_0001.JPG")).unwrap());
    // XMP: рейтинг, метка, слова, люди
    let x = crate::xmp::read(&fs::read_to_string(root.join("Лучшие/IMG_0001.JPG.xmp")).unwrap()).unwrap();
    assert_eq!(x.rating.as_deref(), Some("4"));
    assert!(x.subject.contains(&"Анна".to_string()) && x.subject.contains(&"Лучший".to_string()));
    assert!(
        x.hierarchical.contains(&"PhotoRanker|Серия|001".to_string())
            && x.hierarchical.contains(&"Люди|Анна".to_string())
    );
    let text = fs::read_to_string(root.join("Оригиналы/IMG_0001.JPG.xmp")).unwrap();
    assert!(text.contains(">Green<") && text.contains("mwg-rs:Name>Анна<"), "{text}");
    let html = fs::read_to_string(root.join("_PhotoRanker/index.html")).unwrap();
    assert!(html.contains("Серия 001") && html.contains("глаза открыты"));
    // отмена
    let undo_report = undo(&report.journal, None).unwrap();
    assert!(undo_report.kept_changed.is_empty(), "{undo_report:?}");
    assert_eq!(snapshot(&target), before);
    assert_eq!(snapshot(&source), before_src, "источник не тронут");
}

#[test]
fn relayout_by_difference_and_conflicts() {
    let dir = tempfile::tempdir().unwrap();
    let (source, m) = sample(dir.path());
    let target = dir.path().join("Фото");
    fs::create_dir(&target).unwrap();
    // чужой файл с тем же именем, что ляжет в «Лучшие»
    let root = target.join("2026-10-07 Свадьба Ани");
    fs::create_dir_all(root.join("Лучшие")).unwrap();
    fs::write(root.join("Лучшие/IMG_0004.JPG"), b"foreign").unwrap();
    let before = snapshot(&target);
    let first = apply(&plan(&m, &source, &target, &opts(Mode::Library), None).unwrap(), None, &|_, _| {}).unwrap();
    assert_eq!(first.renamed.len(), 1);
    assert!(root.join("Лучшие/IMG_0004 (2).JPG").is_file());
    assert!(root.join("Лучшие/IMG_0004 (2).JPG.xmp").is_file(), "XMP — у переименованного");
    assert_eq!(fs::read(root.join("Лучшие/IMG_0004.JPG")).unwrap(), b"foreign");
    // решение изменилось: лучший — в брак
    let mut raw = m.raw.clone();
    raw["photos"][0]["decision"]["value"] = "reject".into();
    raw["photos"][0]["decision"]["rating"] = (-1).into();
    raw["revision"] = 4.into();
    let m2 = Manifest::from_value(raw).unwrap();
    let second = apply(&plan(&m2, &source, &target, &opts(Mode::Library), None).unwrap(), None, &|_, _| {}).unwrap();
    assert!(second.kept > 0 && second.removed > 0, "{second:?}");
    assert!(!root.join("Лучшие/IMG_0001.JPG").exists() && root.join("Брак/IMG_0001.JPG").is_file());
    let x = crate::xmp::read(&fs::read_to_string(root.join("Оригиналы/IMG_0001.JPG.xmp")).unwrap()).unwrap();
    assert_eq!(x.rating.as_deref(), Some("-1"));
    assert!(x.subject.contains(&"Брак".to_string()) && !x.subject.contains(&"Лучший".to_string()));
    // третий раз — ничего не меняется
    let third = apply(&plan(&m2, &source, &target, &opts(Mode::Library), None).unwrap(), None, &|_, _| {}).unwrap();
    assert_eq!((third.created, third.removed), (0, 0), "ничего нового: {third:?}");
    assert!(third.renamed.iter().all(|(_, to)| to.ends_with("IMG_0004 (2).JPG")), "своё « (2)» узнано: {third:?}");
    // отмена всей цепочки; чужой файл на месте
    let r = undo(&root, None).unwrap();
    assert_eq!(r.journals, 3);
    assert_eq!(snapshot(&target), before);
}

#[test]
fn human_changes_survive_undo() {
    let dir = tempfile::tempdir().unwrap();
    let (source, m) = sample(dir.path());
    let target = dir.path().join("Фото");
    fs::create_dir(&target).unwrap();
    let r = apply(&plan(&m, &source, &target, &opts(Mode::Copies), None).unwrap(), None, &|_, _| {}).unwrap();
    let root = r.root.clone();
    let edited = root.join("Отбор/IMG_0002.JPG");
    fs::write(&edited, b"retouched").unwrap();
    fs::write(root.join("Отбор/notes.txt"), b"mine").unwrap();
    let u = undo(&root, None).unwrap();
    assert!(u.kept_changed.contains(&edited), "{u:?}");
    assert_eq!(fs::read(&edited).unwrap(), b"retouched");
    assert!(root.join("Отбор/notes.txt").is_file());
    assert!(!root.join("Лучшие").exists(), "нетронутое убрано");
}

#[test]
fn xmp_only_merges_foreign_sidecar_and_restores_it() {
    let dir = tempfile::tempdir().unwrap();
    let (source, m) = sample(dir.path());
    let side = source.join("DCIM/100CANON/IMG_0002.JPG.xmp");
    let foreign = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description rdf:about=\"\" xmlns:darktable=\"http://darktable.sf.net/\" darktable:xmp_version=\"5\"/></rdf:RDF></x:xmpmeta>";
    fs::write(&side, foreign).unwrap();
    let target = dir.path().join("Отчёты");
    fs::create_dir(&target).unwrap();
    let before_src = snapshot(&source);
    let before = snapshot(&target);
    let r = apply(&plan(&m, &source, &target, &opts(Mode::XmpOnly), None).unwrap(), None, &|_, _| {}).unwrap();
    let merged = fs::read_to_string(&side).unwrap();
    assert!(
        merged.contains("darktable:xmp_version=\"5\"") && merged.contains("<xmp:Rating>2</xmp:Rating>"),
        "{merged}"
    );
    assert!(source.join("DCIM/100CANON/IMG_0001.JPG.xmp").is_file());
    undo(&r.journal, None).unwrap();
    assert_eq!(snapshot(&source), before_src, "чужой XMP — байт в байт и с прежним временем");
    assert_eq!(snapshot(&target), before);
}

#[test]
fn copies_with_embedded_xmp() {
    let dir = tempfile::tempdir().unwrap();
    let (source, m) = sample(dir.path());
    let target = dir.path().join("Флешка");
    fs::create_dir(&target).unwrap();
    let before = snapshot(&target);
    let o = Options { embed_xmp: true, ..opts(Mode::Copies) };
    let p = plan(&m, &source, &target, &o, None).unwrap();
    assert!(p.copy_bytes > 0);
    let r = apply(&p, None, &|_, _| {}).unwrap();
    let copy = fs::read(r.root.join("Лучшие/IMG_0001.JPG")).unwrap();
    assert!(String::from_utf8_lossy(&copy).contains("<xmp:Rating>4</xmp:Rating>"));
    assert_ne!(copy, fs::read(source.join("DCIM/100CANON/IMG_0001.JPG")).unwrap(), "оригинал не тронут, копия — с XMP");
    assert!(!r.root.join("Оригиналы").exists());
    undo(&r.root, None).unwrap();
    assert_eq!(snapshot(&target), before);
}

#[cfg(unix)]
#[test]
fn symlinks_and_move() {
    let dir = tempfile::tempdir().unwrap();
    let (source, m) = sample(dir.path());
    let target = dir.path().join("Фото");
    fs::create_dir(&target).unwrap();
    let before = (snapshot(&source), snapshot(&target));
    let r = apply(&plan(&m, &source, &target, &opts(Mode::Symlinks), None).unwrap(), None, &|_, _| {}).unwrap();
    assert_eq!(fs::read_link(r.root.join("Лучшие/IMG_0001.JPG")).unwrap(), source.join("DCIM/100CANON/IMG_0001.JPG"));
    undo(&r.root, None).unwrap();
    assert_eq!((snapshot(&source), snapshot(&target)), before);
    let r = apply(&plan(&m, &source, &target, &opts(Mode::Move), None).unwrap(), None, &|_, _| {}).unwrap();
    assert!(!source.join("DCIM/100CANON/IMG_0001.JPG").exists() && r.root.join("Оригиналы/IMG_0001.JPG").is_file());
    undo(&r.root, None).unwrap();
    assert_eq!((snapshot(&source), snapshot(&target)), before, "перенос возвращён");
}

#[test]
fn interrupted_layout_is_undone() {
    let dir = tempfile::tempdir().unwrap();
    let (source, m) = sample(dir.path());
    let target = dir.path().join("Фото");
    fs::create_dir(&target).unwrap();
    let before = snapshot(&target);
    let p = plan(&m, &source, &target, &opts(Mode::Copies), None).unwrap();
    // файл источника пропал после плана (карту вынули): копия падает посреди раскладки
    fs::remove_file(source.join("DCIM/100CANON/IMG_0004.JPG")).unwrap();
    let r = apply(&p, None, &|_, _| {});
    assert!(r.is_err());
    let root = target.join("2026-10-07 Свадьба Ани");
    assert!(root.join("_PhotoRanker/journal").is_dir());
    undo(&root, None).unwrap();
    assert_eq!(snapshot(&target), before);
}

#[test]
fn names_and_template() {
    let dir = tempfile::tempdir().unwrap();
    let (source, m) = fixture(
        dir.path(),
        &[
            Photo {
                name: "IMG_0001.JPG",
                value: "best",
                rating: 4,
                series: Some(("ser_a", 1, 2)),
                groups: vec!["alb"],
                raw: false,
                color: None,
            },
            Photo {
                // в другой папке карты: в одной папке NTFS и APFS не держат имён, разных только
                // регистром, а в «Оригиналах» эти два имени всё равно совпадают
                name: "101CANON/img_0001.jpg",
                value: "keep",
                rating: 2,
                series: Some(("ser_a", 2, 2)),
                groups: vec!["alb"],
                raw: false,
                color: None,
            },
        ],
        &[("ser_a", "series", "CON: «Первый танец»?"), ("alb", "album", "../../etc")],
    );
    let target = dir.path().join("t");
    fs::create_dir(&target).unwrap();
    let p = plan(&m, &source, &target, &opts(Mode::Library), None).unwrap();
    let r = apply(&p, None, &|_, _| {}).unwrap();
    // совпавшие без регистра имена — « (2)»; имена групп очищены
    assert_eq!(
        names(&r.root.join("Оригиналы")).into_iter().filter(|n| !n.ends_with(".xmp")).collect::<Vec<_>>(),
        ["IMG_0001.JPG", "img_0001 (2).jpg"]
    );
    assert_eq!(names(&r.root.join("Серии")), ["001 · CON： «Первый танец»？"]);
    assert_eq!(names(&r.root.join("Альбомы")), ["..⧸..⧸etc"]);
    let o =
        Options { file_template: "{дата}_{время}_{серия}-{позиция}".into(), ..opts(Mode::Copies) };
    let t2 = dir.path().join("t2");
    fs::create_dir(&t2).unwrap();
    let r2 = apply(&plan(&m, &source, &t2, &o, None).unwrap(), None, &|_, _| {}).unwrap();
    assert!(names(&r2.root.join("Отбор")).contains(&"2026-10-07_12-00-00_001-1.JPG".to_string()));
}

/// У всего, что раскладка пишет на диск, есть английское имя (и в таблице нет лишнего).
#[test]
fn on_disk_texts_are_translated() {
    let mut used: Vec<String> = View::ALL.iter().map(|v| v.folder_ru().to_string()).collect();
    used.extend(["best", "keep", "review", "reject", "duplicate", "?"].map(|v| decision_word(v).to_string()));
    // on_disk(lang, "…") — и в одну строку, и разбитый rustfmt; word("…") — то же в XMP
    for src in [include_str!("mod.rs"), include_str!("report.rs")] {
        for open in ["lang,", "word("] {
            used.extend(crate::lang::source_keys(src, open));
        }
    }
    for key in &used {
        assert!(ON_DISK_EN.iter().any(|(k, _)| k == key), "нет перевода: {key}");
    }
    for (ru, _) in ON_DISK_EN {
        assert!(used.iter().any(|u| u == ru), "не используется: {ru}");
    }
}

/// Новая раскладка — с именами на языке интерфейса; прежняя в той же папке остаётся на своём
/// языке: повтор не кладёт второе дерево рядом.
#[test]
fn names_follow_layout_language() {
    let dir = tempfile::tempdir().unwrap();
    let (source, m) = sample(dir.path());
    let en = |mode| Options { lang: Lang::En, ..opts(mode) };
    // новая раскладка по-английски
    let target = dir.path().join("Photos");
    fs::create_dir(&target).unwrap();
    let p = plan(&m, &source, &target, &en(Mode::Library), Some(b"csv".to_vec())).unwrap();
    assert_eq!((p.lang, p.root.clone()), (Lang::En, target.join("2026-10-07 Свадьба Ани")));
    let r = apply(&p, None, &|_, _| {}).unwrap();
    assert_eq!(
        names(&r.root),
        ["Best", "Events", "Originals", "People", "Rejected", "Selected", "Series", "_PhotoRanker"]
    );
    assert!(r.root.join("_PhotoRanker/culling.csv").is_file());
    let x = crate::xmp::read(&fs::read_to_string(r.root.join("Best/IMG_0001.JPG.xmp")).unwrap()).unwrap();
    assert!(x.subject.contains(&"Best".to_string()) && x.hierarchical.contains(&"PhotoRanker|Series|001".to_string()));
    assert!(
        x.hierarchical.contains(&"People|Анна".to_string())
            && x.hierarchical.contains(&"PhotoRanker|Decision|Best".to_string())
    );
    let html = fs::read_to_string(r.root.join("_PhotoRanker/index.html")).unwrap();
    assert!(html.contains("<html lang=\"en\">") && html.contains("Series 001") && html.contains("4 photos"), "{html}");
    assert_eq!(layout_lang(&r.root), Some(Lang::En));
    // русская раскладка, повтор при английском интерфейсе — те же имена, ничего нового
    let ru_target = dir.path().join("Фото");
    fs::create_dir(&ru_target).unwrap();
    let first = apply(&plan(&m, &source, &ru_target, &opts(Mode::Library), None).unwrap(), None, &|_, _| {}).unwrap();
    let tree = snapshot(&ru_target);
    assert_eq!(existing_lang(&m, &ru_target, &en(Mode::Library)), Some(Lang::Ru));
    let again = plan(&m, &source, &ru_target, &en(Mode::Library), None).unwrap();
    assert_eq!((again.lang, &again.root), (Lang::Ru, &first.root));
    let second = apply(&again, None, &|_, _| {}).unwrap();
    assert_eq!((second.created, second.removed), (0, 0), "{second:?}");
    let without_journals = |t: BTreeMap<PathBuf, Entry>| -> BTreeMap<PathBuf, Entry> {
        t.into_iter().filter(|(k, _)| !k.to_string_lossy().contains("journal")).collect()
    };
    assert_eq!(without_journals(snapshot(&ru_target)), without_journals(tree), "дерево то же");
    // журнал до языка (старое приложение) — русский
    let journal = &first.journal;
    let text = fs::read_to_string(journal).unwrap().replacen(",\"lang\":\"ru\"", "", 1);
    fs::write(journal, text).unwrap();
    assert_eq!(layout_lang(&first.root), Some(Lang::Ru));
    // без даты съёмки имя папки различается языком: прежняя находится и по русскому имени
    let mut raw = m.raw.clone();
    for p in raw["photos"].as_array_mut().unwrap() {
        p["capture"]["time"] = serde_json::Value::Null;
    }
    let undated = Manifest::from_value(raw).unwrap();
    let t3 = dir.path().join("t3");
    fs::create_dir(&t3).unwrap();
    let ru = apply(&plan(&undated, &source, &t3, &opts(Mode::Library), None).unwrap(), None, &|_, _| {}).unwrap();
    assert_eq!(ru.root, t3.join("без даты Свадьба Ани"));
    let p3 = plan(&undated, &source, &t3, &en(Mode::Library), None).unwrap();
    assert_eq!((p3.lang, &p3.root), (Lang::Ru, &ru.root));
    // отменили — следующая раскладка снова на языке интерфейса
    undo(&ru.root, None).unwrap();
    let p4 = plan(&undated, &source, &t3, &en(Mode::Library), None).unwrap();
    assert_eq!((p4.lang, p4.root), (Lang::En, t3.join("no date Свадьба Ани")));
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, .. ProptestConfig::default() })]
    #[test]
    fn any_layout_then_undo_restores_tree(
        decisions in prop::collection::vec((0usize..5, any::<bool>(), 0usize..3), 1..9),
        relayout in prop::collection::vec(0usize..5, 0..9),
        mode in 0usize..4,
    ) {
        const VALUES: [(&str, i64); 5] = [("best", 4), ("keep", 2), ("review", 3), ("reject", -1), ("duplicate", 0)];
        let dir = tempfile::tempdir().unwrap();
        let names_: Vec<String> = (0..decisions.len()).map(|i| format!("IMG_{i:04}.JPG")).collect();
        let photos: Vec<Photo> = decisions
            .iter()
            .enumerate()
            .map(|(i, (v, raw, s))| Photo {
                name: &names_[i],
                value: VALUES[*v].0,
                rating: VALUES[*v].1,
                series: if *s == 0 { None } else { Some((if *s == 1 { "ser_a" } else { "ser_b" }, i as i64 + 1, 3)) },
                groups: if i % 2 == 0 { vec!["evt_1"] } else { vec![] },
                raw: *raw,
                color: None,
            })
            .collect();
        let (source, m) = fixture(dir.path(), &photos, &[("ser_a", "series", "A"), ("ser_b", "series", "B"), ("evt_1", "event", "Банкет")]);
        let target = dir.path().join("t");
        fs::create_dir(&target).unwrap();
        let mode = [Mode::Library, Mode::Copies, Mode::XmpOnly, Mode::Library][mode];
        let before = (snapshot(&source), snapshot(&target));
        let r = apply(&plan(&m, &source, &target, &opts(mode), None).unwrap(), None, &|_, _| {}).unwrap();
        if !relayout.is_empty() {
            let mut raw = m.raw.clone();
            for (i, v) in relayout.iter().enumerate().take(decisions.len()) {
                raw["photos"][i]["decision"]["value"] = VALUES[*v].0.into();
                raw["photos"][i]["decision"]["rating"] = VALUES[*v].1.into();
            }
            let m2 = Manifest::from_value(raw).unwrap();
            apply(&plan(&m2, &source, &target, &opts(mode), None).unwrap(), None, &|_, _| {}).unwrap();
        }
        let u = undo(&r.root, None).unwrap();
        prop_assert!(u.kept_changed.is_empty(), "{:?}", u);
        prop_assert_eq!((snapshot(&source), snapshot(&target)), before);
    }
}

/// Раскладка на флешку exFAT (жёстких ссылок нет): план предупреждает, оригиналы и виды —
/// копии, отмена возвращает том бит в бит. Том — `PHOTORANKER_TEST_FLASH`
/// (tests/test_desktop_exfat.py монтирует образ через udisks).
#[test]
#[ignore = "нужен смонтированный том exFAT: tests/test_desktop_exfat.py"]
fn flash_drive_without_links() {
    let Some(flash) = std::env::var_os("PHOTORANKER_TEST_FLASH") else { panic!("PHOTORANKER_TEST_FLASH") };
    let flash = PathBuf::from(flash);
    let dir = tempfile::tempdir().unwrap();
    let (source, m) = sample(dir.path());
    let target = flash.join("Для клиента");
    fs::create_dir_all(&target).unwrap();
    let before = snapshot(&flash);
    let p = plan(&m, &source, &target, &opts(Mode::Library), None).unwrap();
    assert!(p.warnings.iter().any(|w| w.code == "no_links"), "{:?}", p.warnings);
    assert!(p.actions.iter().all(|a| !matches!(a, Action::Place { how: How::Link, .. })), "только копии");
    assert!(p.copy_bytes > 0);
    let r = apply(&p, None, &|_, _| {}).unwrap();
    assert!(r.error.is_none(), "{r:?}");
    let best = r.root.join("Лучшие/IMG_0001.JPG");
    assert_eq!(fs::read(&best).unwrap(), fs::read(source.join("DCIM/100CANON/IMG_0001.JPG")).unwrap());
    assert!(r.root.join("Лучшие/IMG_0001.JPG.xmp").is_file());
    let u = undo(&r.root, None).unwrap();
    assert!(u.kept_changed.is_empty(), "{u:?}");
    assert_eq!(snapshot(&flash), before);
    fs::remove_dir(&target).unwrap();
}

/// Вставленная карта (том с DCIM под /run/media) узнаётся, у неё постоянный id тома.
#[test]
#[ignore = "нужен смонтированный том с DCIM: tests/test_desktop_exfat.py"]
fn mounted_card_is_found() {
    let Some(card) = std::env::var_os("PHOTORANKER_TEST_CARD") else { panic!("PHOTORANKER_TEST_CARD") };
    let card = PathBuf::from(card);
    let found = crate::cards::cards();
    let c = found.iter().find(|c| c.path == card).unwrap_or_else(|| panic!("{card:?} нет в {found:?}"));
    assert!(c.volume.starts_with("uuid:"), "{c:?}");
    assert_eq!(c.filesystem, "exfat");
    let (volume, label) = crate::cards::source_identity(&card);
    assert_eq!((volume.as_str(), label.as_str()), (c.volume.as_str(), c.label.as_str()));
    let (_, inner) = crate::cards::source_identity(&card.join("DCIM"));
    assert_eq!(inner, format!("{}/DCIM", c.label));
}
