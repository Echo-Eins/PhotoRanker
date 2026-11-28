//! Язык текстов для человека (docs/I18N.md): русский — исходный, прямо в коде, английский —
//! таблица `EN` ниже. `tr("русский текст")` — строка на текущем языке, без перевода — русская.
//! Язык общий на процесс: окно приложения ставит его при запуске (настройка `lang` или язык
//! ОС) и когда страница сообщает свой; командная строка остаётся русской. Имена, которые
//! раскладка пишет на диск, идут не отсюда, а от языка самой раскладки (`layout::Options`).

use std::fmt::{Display, Write};
use std::sync::atomic::{AtomicU8, Ordering};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    #[default]
    Ru,
    En,
}

impl Lang {
    pub const ALL: [Lang; 2] = [Lang::Ru, Lang::En];

    pub fn code(self) -> &'static str {
        match self {
            Lang::Ru => "ru",
            Lang::En => "en",
        }
    }

    pub fn parse(code: &str) -> Option<Lang> {
        Lang::ALL.into_iter().find(|l| l.code() == code)
    }

    /// Язык интерфейса по локали ОС (`ru-RU`, `uk_UA.UTF-8`, `en-US`): русский, украинский,
    /// белорусский, казахский — русский, остальные — английский (как у страницы).
    pub fn from_locale(locale: &str) -> Lang {
        let primary = locale.split(['-', '_', '.', '@']).next().unwrap_or("").to_ascii_lowercase();
        if matches!(primary.as_str(), "ru" | "uk" | "be" | "kk") { Lang::Ru } else { Lang::En }
    }
}

static CURRENT: AtomicU8 = AtomicU8::new(Lang::Ru as u8);

/// Текущий язык процесса; пока его не поставили — русский.
pub fn current() -> Lang {
    if CURRENT.load(Ordering::Relaxed) == Lang::En as u8 { Lang::En } else { Lang::Ru }
}

pub fn set(lang: Lang) {
    CURRENT.store(lang as u8, Ordering::Relaxed);
}

/// Строка таблицы на языке `lang`: ключ — русский текст; нет в таблице — он сам.
pub fn lookup(lang: Lang, table: &[(&'static str, &'static str)], ru: &'static str) -> &'static str {
    match lang {
        Lang::Ru => ru,
        Lang::En => table.iter().find(|(k, _)| *k == ru).map_or(ru, |(_, en)| en),
    }
}

/// Текст ядра на текущем языке.
pub fn tr(ru: &'static str) -> &'static str {
    lookup(current(), EN, ru)
}

/// То же с подстановками: `trf("нет папки {path}", &[("path", &p.display())])`.
pub fn trf(ru: &'static str, args: &[(&str, &dyn Display)]) -> String {
    fill(tr(ru), args)
}

/// Подстановки `{имя}` в шаблоне — за один проход (значение с фигурными скобками не
/// подставляется повторно); неизвестное имя остаётся как есть.
pub fn fill(template: &str, args: &[(&str, &dyn Display)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        rest = &rest[open..];
        let found = rest[1..].find('}').and_then(|close| {
            let key = &rest[1..1 + close];
            args.iter().find(|(k, _)| *k == key).map(|(_, v)| (close, v))
        });
        match found {
            Some((close, v)) => {
                let _ = write!(out, "{v}");
                rest = &rest[close + 2..];
            }
            None => {
                out.push('{');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Строки-ключи вызовов в исходнике Rust: `open` — начало вызова до строки (`tr(`), строка —
/// первый аргумент после него. Для проверок, что у каждой строки в коде есть перевод (как
/// tools/i18n_check.py у страницы): понимает перенос `\` в конце строки и `\"`, `\\`, `\n`.
pub fn source_keys(src: &str, open: &str) -> Vec<String> {
    let mut out = vec![];
    let mut rest = src;
    while let Some(i) = rest.find(open) {
        // вызов целиком: `tr(`, а не конец `str(`; аргумент — строка, а не переменная
        let word = |c: char| c.is_alphanumeric() || c == '_';
        let whole = !open.starts_with(word) || rest[..i].chars().next_back().is_none_or(|c| !word(c));
        rest = rest[i + open.len()..].trim_start();
        let Some(after) = rest.strip_prefix('"') else { continue };
        rest = after;
        let mut key = String::new();
        let mut chars = rest.char_indices().peekable();
        while let Some((j, c)) = chars.next() {
            match c {
                '"' => {
                    rest = &rest[j + 1..];
                    break;
                }
                '\\' => match chars.next() {
                    Some((_, 'n')) => key.push('\n'),
                    Some((_, '\n')) => while chars.next_if(|(_, c)| c.is_whitespace()).is_some() {},
                    Some((_, c)) => key.push(c),
                    None => {}
                },
                c => key.push(c),
            }
        }
        if whole {
            out.push(key);
        }
    }
    out
}

/// Английские тексты ядра: ошибки и ход работы, которые окно показывает человеку.
const EN: &[(&str, &str)] = &[
    // сервер и сопряжение
    ("сервер не отвечает: {e}", "the server is not responding: {e}"),
    (
        "сертификат сервера не тот, что при сопряжении: подмена или сервер переустановлен",
        "the server certificate differs from the one seen at pairing: spoofing, or the server was reinstalled",
    ),
    (
        "нужно сопряжение заново: сервер не принял токен устройства",
        "pair again: the server did not accept the device token",
    ),
    ("ответ сервера не разобрать: {e}", "cannot read the server response: {e}"),
    ("по сети — только HTTPS", "only HTTPS over the network"),
    ("сертификат не получен", "no certificate received"),
    ("ошибка {status}", "error {status}"),
    ("это не ссылка сопряжения PhotoRanker", "this is not a PhotoRanker pairing link"),
    ("в ссылке нет кода сопряжения", "the link has no pairing code"),
    ("отпечаток в ссылке испорчен", "the fingerprint in the link is damaged"),
    ("код сопряжения — 6 цифр с экрана сервера", "the pairing code is the 6 digits on the server screen"),
    ("без сопряжения — только сервер этого компьютера", "only the server on this computer works without pairing"),
    ("сервер не признал этот компьютер своим", "the server did not recognize this computer as its own"),
    (
        "хранилище секретов ОС недоступно ({e}): сопряжение будет действовать до выхода из приложения",
        "the OS secret store is unavailable ({e}): pairing will last only until the app exits",
    ),
    ("хранилище секретов: {e}", "secret store: {e}"),
    ("эта система пока не поддерживается", "this system is not supported yet"),
    ("состояние приложения: {e}", "app state: {e}"),
    (
        "состояние приложения новее этой версии ({found} > {have}): обновите приложение",
        "the app state is newer than this version ({found} > {have}): update the app",
    ),
    ("манифест не разобрать: {e}", "cannot read the manifest: {e}"),
    (
        "манифест другой версии: {schema} (приложение понимает {have})",
        "manifest of another version: {schema} (the app understands {have})",
    ),
    (
        "разница с ревизии {base} не подходит к манифесту ревизии {have}",
        "the changes since revision {base} do not fit the manifest of revision {have}",
    ),
    // импорт
    ("отменено", "cancelled"),
    ("источник: {e}", "source: {e}"),
    ("источник — не папка", "the source is not a folder"),
    ("файл вне источника", "the file is outside the source"),
    ("{what}: {error} — повтор через {s} с", "{what}: {error} — retrying in {s} s"),
    ("объявление пакета", "announcing the batch"),
    ("закрытие пакета", "closing the batch"),
    ("состояние объекта", "object status"),
    ("{path} изменился во время чтения", "{path} changed while being read"),
    ("сервер не смог прочитать файл: {error}", "the server could not read the file: {error}"),
    ("на сервере нет места: {message}", "no space left on the server: {message}"),
    ("загрузка: {error} — повтор через {s} с", "upload: {error} — retrying in {s} s"),
    // раскладка на диск
    ("нет папки {path}", "no folder {path}"),
    (
        "в источнике {source} нет файлов: {n} — они не разложатся",
        "files missing from the source {source}: {n} — they will not be laid out",
    ),
    (
        "на этом диске нет жёстких ссылок (exFAT, FAT32) — виды будут копиями",
        "this drive has no hard links (exFAT, FAT32) — views will be copies",
    ),
    (
        "перемещение — только в пределах одного диска и не с карты памяти",
        "moving works only within one drive and not from a memory card",
    ),
    (
        "на этом диске нет жёстких ссылок — перемещение с видами невозможно",
        "this drive has no hard links — moving with views is not possible",
    ),
    (
        "символьные ссылки здесь создать нельзя (Windows без режима разработчика, FAT)",
        "symbolic links cannot be created here (Windows without developer mode, FAT)",
    ),
    (
        "ссылки ведут на карту памяти: когда её вынут, они перестанут открываться",
        "the links point to the memory card: once it is removed, they will stop opening",
    ),
    ("не хватает места: нужно {need} ГБ, свободно {free} ГБ", "not enough space: {need} GB needed, {free} GB free"),
    ("{name}/ — файлов: {files}{extra}", "{name}/ — files: {files}{extra}"),
    (", XMP и отчёт: {n}", ", XMP and report: {n}"),
    ("XMP {path} не разобрать — записан новый", "cannot read XMP {path} — a new one was written"),
    ("{path}: XMP не разобрать — оставлен как есть", "{path}: cannot read XMP — left as is"),
    ("внутренняя ошибка: {a} → {d}", "internal error: {a} → {d}"),
    ("в {path} нет журналов раскладки", "{path} has no layout journals"),
    ("{path} — не раскладка PhotoRanker", "{path} is not a PhotoRanker folder layout"),
    ("имя занято", "the name is taken"),
    ("у пути нет папки", "the path has no folder"),
    ("копия не совпала с прочитанным (диск?)", "the copy does not match what was read (disk problem?)"),
    ("исходный файл изменился с загрузки на сервер", "the source file has changed since it was uploaded to the server"),
    ("XMP не разобрать: {e}", "cannot read XMP: {e}"),
    ("лишний закрывающий тег", "unexpected closing tag"),
    ("не закрыт элемент", "unclosed element"),
    ("нет rdf:Description", "no rdf:Description"),
    ("не JPEG", "not a JPEG"),
    ("JPEG обрезан", "the JPEG is truncated"),
    ("XMP больше 64 КБ — в JPEG не помещается", "XMP is larger than 64 KB — it does not fit into a JPEG"),
    // свой сервер и компоненты
    ("сервер не запустился: {e}", "the server did not start: {e}"),
    ("сервер не ответил за {s} с", "the server did not respond within {s} s"),
    (
        "установка неполная: нет {path}. Переустановите PhotoRanker и проверьте, хватает ли места на диске (программе нужно около 3 ГБ)",
        "incomplete installation: {path} is missing. Reinstall PhotoRanker and check that there is enough disk space (the program needs about 3 GB)",
    ),
    ("сеть: {e}", "network: {e}"),
    (
        "{name}: sha256 не совпал с закреплённым — файл испорчен или подменён",
        "{name}: sha256 does not match the pinned one — the file is damaged or replaced",
    ),
    ("пакет компонента: {e}", "component package: {e}"),
    ("мало места на диске: нужно {need} МБ, свободно {free} МБ", "low disk space: {need} MB needed, {free} MB free"),
    ("непонятное имя файла в адресе {url}", "cannot tell the file name from the URL {url}"),
    ("опасный путь в колесе: {name}", "unsafe path in the wheel: {name}"),
    ("в {path} нет стандартной библиотеки python3*.zip", "{path} has no python3*.zip standard library"),
    ("в этой сборке нет компонента CUDA", "this build has no CUDA component"),
    ("скачивание {name}", "downloading {name}"),
    ("распаковка", "unpacking"),
    ("компонент {id} не стоит", "component {id} is not installed"),
    ("проверка: {e}: {out}", "check: {e}: {out}"),
    ("проверка не уложилась в {s} с", "the check did not finish within {s} s"),
    ("ONNX Runtime {version} на CUDA", "ONNX Runtime {version} on CUDA"),
    (
        "CUDA не поднялась: нужна видеокарта NVIDIA и драйвер 580 или новее",
        "CUDA did not start: an NVIDIA graphics card and driver 580 or newer are required",
    ),
    ("CUDA не поднялась: {e}", "CUDA did not start: {e}"),
    ("нет component.json", "no component.json"),
    ("это пакет «{got}», а не «{want}»", "this is the “{got}” package, not “{want}”"),
    ("формат пакета {got} — приложение понимает {want}", "package format {got} — the app understands {want}"),
    ("опасный путь: {name}", "unsafe path: {name}"),
    ("файл не из описи: {name}", "file not in the package inventory: {name}"),
    ("в пакете нет файла {name}", "the package is missing the file {name}"),
    ("torch не поднялся: {e}", "torch did not start: {e}"),
    ("torch {torch} на {name}", "torch {torch} on {name}"),
    ("операция на видеокарте не выполнилась", "the operation on the graphics card failed"),
    (
        "torch {torch} не считает на {name} ({arch}; сборка — для {built}): {error}. Нужен пакет компонента с torch новее",
        "torch {torch} cannot compute on {name} ({arch}; built for {built}): {error}. A component package with a newer torch is needed",
    ),
    (
        "torch {torch} без видеокарты NVIDIA — будет считаться на процессоре, минуты на область",
        "torch {torch} without an NVIDIA graphics card — it will compute on the CPU, minutes per area",
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn russian_by_default_english_from_table() {
        assert_eq!(current(), Lang::Ru, "до выбора языка — русский (командная строка)");
        assert_eq!(lookup(Lang::Ru, EN, "отменено"), "отменено");
        assert_eq!(lookup(Lang::En, EN, "отменено"), "cancelled");
        // нет перевода — русский текст, а не пустое место
        assert_eq!(lookup(Lang::En, EN, "строка без перевода"), "строка без перевода");
        // у каждой строки таблицы — те же подстановки, что у русской; ключи не повторяются
        let keys = |s: &str| {
            let mut k: Vec<String> =
                s.split('{').skip(1).filter_map(|p| p.split_once('}')).map(|p| p.0.into()).collect();
            k.sort();
            k
        };
        let mut seen = std::collections::BTreeSet::new();
        for (ru, en) in EN {
            assert_eq!(keys(ru), keys(en), "{ru}");
            assert!(seen.insert(*ru), "дважды: {ru}");
        }
    }

    /// У каждой строки `tr("…")`, `trf("…")` ядра есть перевод: опечатка в ключе молча
    /// оставила бы русский текст.
    #[test]
    fn every_core_text_is_translated() {
        let sources = [
            include_str!("client.rs"),
            include_str!("components.rs"),
            include_str!("embedded.rs"),
            include_str!("layout/fsops.rs"),
            include_str!("layout/journal.rs"),
            include_str!("layout/mod.rs"),
            include_str!("manifest.rs"),
            include_str!("pair.rs"),
            include_str!("scan.rs"),
            include_str!("secrets.rs"),
            include_str!("state.rs"),
            include_str!("upload.rs"),
            include_str!("xmp.rs"),
        ];
        let mut found = std::collections::BTreeSet::new();
        for src in sources {
            for open in ["tr(", "trf(", ".retry("] {
                for key in source_keys(src, open) {
                    assert!(EN.iter().any(|(k, _)| *k == key), "нет перевода: {key}");
                    found.insert(key);
                }
            }
        }
        // и наоборот: в таблице нет строк, которых уже нет в коде
        for (ru, _) in EN {
            assert!(found.contains(*ru), "не используется: {ru}");
        }
        let src = "x(tr(\"a \\\"b\\\" \\\n     c\"), str(\"d\"), tr(x), trf(\n    \"e\\n\", &[]))";
        assert_eq!(source_keys(src, "tr("), ["a \"b\" c"]);
        assert_eq!(source_keys(src, "trf("), ["e\n"]);
    }

    #[test]
    fn placeholders() {
        let path = "D:\\{дата}";
        assert_eq!(fill("нет папки {path}", &[("path", &path)]), "нет папки D:\\{дата}");
        assert_eq!(
            fill(
                lookup(Lang::En, EN, "не хватает места: нужно {need} ГБ, свободно {free} ГБ"),
                &[("need", &format!("{:.1}", 2.25)), ("free", &1)]
            ),
            "not enough space: 2.2 GB needed, 1 GB free"
        );
        // неизвестное имя и одиночные скобки — как есть
        assert_eq!(fill("{a} {b} {", &[("a", &1)]), "1 {b} {");
    }

    #[test]
    fn system_locale() {
        for ru in ["ru-RU", "ru", "uk_UA.UTF-8", "be-BY", "kk-KZ", "RU"] {
            assert_eq!(Lang::from_locale(ru), Lang::Ru, "{ru}");
        }
        for en in ["en-US", "de-DE", "C", "", "rue"] {
            assert_eq!(Lang::from_locale(en), Lang::En, "{en}");
        }
        assert_eq!(Lang::parse("en"), Some(Lang::En));
        assert_eq!(Lang::parse("de"), None);
    }
}
