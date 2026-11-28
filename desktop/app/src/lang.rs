//! Язык окна (docs/I18N.md): текущий язык общий с ядром (`photoranker_desktop::lang`) — его
//! ставит запуск (настройка `lang`, до неё — язык ОС) и страница сервера, сообщая свой. Здесь —
//! английские тексты самого приложения: значок, уведомления, ошибки команд, диалоги.

use std::fmt::Display;

pub use photoranker_desktop::lang::{Lang, current, fill, set};

/// Текст приложения на текущем языке: ключ — русский текст, без перевода — он сам.
pub fn tr(ru: &'static str) -> &'static str {
    photoranker_desktop::lang::lookup(current(), EN, ru)
}

/// То же с подстановками: `trf("Карта «{label}»", &[("label", &name)])`.
pub fn trf(ru: &'static str, args: &[(&str, &dyn Display)]) -> String {
    fill(tr(ru), args)
}

/// Язык, пока страница не сообщила свой: язык ОС (русский для ru, uk, be, kk).
pub fn system() -> Lang {
    sys_locale::get_locale().map_or(Lang::En, |l| Lang::from_locale(&l))
}

const EN: &[(&str, &str)] = &[
    // значок и уведомления
    ("Открыть", "Open"),
    ("Пауза / продолжить загрузку", "Pause / resume upload"),
    ("Компоненты…", "Components…"),
    ("Выход", "Quit"),
    ("PhotoRanker — загрузка {done}/{total} · {speed} МБ/с", "PhotoRanker — uploading {done}/{total} · {speed} MB/s"),
    ("Загрузка закончена", "Upload finished"),
    ("«{name}»: {n} кадров на сервере — анализ идёт", "“{name}”: {n} photos on the server — analysis is running"),
    ("Загрузка остановилась", "Upload stopped"),
    ("Раскладка готова", "Folder layout is ready"),
    ("Анализ готов", "Analysis complete"),
    ("Серии и лучшие кадры можно смотреть", "Series and best photos are ready to view"),
    ("Карта «{label}»", "Card “{label}”"),
    (
        "Новых {new} кадров (из {files} на карте {imported} уже импортированы) — обработать на сервере «{name}»?",
        "{new} new photos ({imported} of {files} on the card already imported) — process them on server “{name}”?",
    ),
    ("{n} файлов — подключитесь к серверу, чтобы импортировать", "{n} files — connect to a server to import them"),
    ("Сервер не запустился", "Server did not start"),
    ("Загрузка продолжается", "Upload continues"),
    ("Анализ продолжается", "Analysis continues"),
    ("PhotoRanker работает в значке области уведомлений", "PhotoRanker keeps running in the notification area"),
    ("Сервер остановился", "Server stopped"),
    ("Откройте PhotoRanker — там причина и «Перезапустить»", "Open PhotoRanker to see the reason and “Restart”"),
    // ошибки команд (страница показывает их как есть)
    ("нет подключения к серверу", "not connected to a server"),
    ("нужен адрес сервера", "a server address is needed"),
    ("адрес не разобрать", "cannot read the address"),
    ("в адресе нет имени сервера", "the address has no server name"),
    (
        "адрес — https://… (или http://127.0.0.1 для этого компьютера)",
        "use an https://… address (or http://127.0.0.1 for this computer)",
    ),
    ("в этой сборке нет своего сервера", "this build has no built-in server"),
    ("нет такого сервера", "no such server"),
    ("сервер «{name}» не отвечает: {error}", "server “{name}” is not responding: {error}"),
    (
        "сервер «{name}» отозвал это устройство — нужно сопряжение заново",
        "server “{name}” revoked this device — pair again",
    ),
    ("импорт уже идёт", "an import is already running"),
    ("импорт не идёт", "no import is running"),
    ("pause, resume или cancel", "pause, resume or cancel"),
    ("набор меток — en или ru", "the label set is en or ru"),
    ("план устарел — постройте заново", "the plan is out of date — build it again"),
    ("нет папки", "no folder"),
    ("нет такой настройки", "no such setting"),
    ("язык — ru или en", "the language is ru or en"),
    ("Приложение PhotoRanker", "PhotoRanker app"),
    // диалоги
    ("Пакет компонента PhotoRanker", "PhotoRanker component package"),
    ("Пакет компонента", "Component package"),
    // свой сервер и компоненты
    ("{error}\nЖурнал: {path}", "{error}\nLog: {path}"),
    (
        "Нет распространяемого пакета Visual C++ 2015–2022 (x64): переустановите PhotoRanker (установщик поставит его) или поставьте пакет с сайта Microsoft.",
        "The Visual C++ 2015–2022 (x64) Redistributable is missing: reinstall PhotoRanker (the installer adds it) or install the package from the Microsoft website.",
    ),
    ("сервер завершился ({code})\n{tail}", "the server exited ({code})\n{tail}"),
    ("Ускорение NVIDIA (CUDA)", "NVIDIA acceleration (CUDA)"),
    (
        "Анализ и исправление резкости на CUDA вместо DirectML — на видеокартах NVIDIA заметно быстрее. Нужен драйвер NVIDIA 580 или новее. Скачивается с PyPI.",
        "Analysis and sharpness fixes on CUDA instead of DirectML — noticeably faster on NVIDIA graphics cards. Requires NVIDIA driver 580 or newer. Downloaded from PyPI.",
    ),
    ("Улучшить детали (ИИ)", "Enhance details (AI)"),
    (
        "OSEDiff: резкость мягким областям и увеличение до ×4 (детали дорисовывает нейросеть). Ставится из файла пакета PhotoRanker-osediff-*.zip, около 7 ГБ; нужна видеокарта NVIDIA.",
        "OSEDiff: sharpens soft areas and upscales up to ×4 (a neural net generates the details). Installed from the PhotoRanker-osediff-*.zip package file, about 7 GB; requires an NVIDIA graphics card.",
    ),
    ("уже ставится другой компонент", "another component is being installed"),
    ("не выбран файл пакета", "no package file selected"),
    ("нет компонента {id}", "no component {id}"),
    ("проверка", "checking"),
    ("идёт установка компонента", "a component is being installed"),
    // посредник окна
    ("чужой адрес", "foreign address"),
    ("нет входа", "access denied"),
    (
        "нет входа: страницу открывает приложение PhotoRanker",
        "access denied: this page is opened by the PhotoRanker app",
    ),
    ("приложение не подключено к серверу", "the app is not connected to a server"),
    ("сертификат сервера не тот, что при сопряжении", "the server certificate differs from the one seen at pairing"),
    ("сервер не отвечает", "the server is not responding"),
    ("ответ", "response"),
    ("ответ сервера", "server response"),
];

#[cfg(test)]
mod tests {
    use super::*;
    use photoranker_desktop::lang::lookup;

    #[test]
    fn app_texts() {
        // до выбора языка — русский; строка без перевода — русская
        assert_eq!(lookup(Lang::Ru, EN, "Выход"), "Выход");
        assert_eq!(lookup(Lang::En, EN, "Выход"), "Quit");
        assert_eq!(lookup(Lang::En, EN, "нет такого текста"), "нет такого текста");
        assert_eq!(
            fill(
                lookup(Lang::En, EN, "сервер «{name}» не отвечает: {error}"),
                &[("name", &"Дом-ПК"), ("error", &"timeout")]
            ),
            "server “Дом-ПК” is not responding: timeout"
        );
        // подстановки в переводе — те же, что в русском, и ключи не повторяются
        fn keys(s: &str) -> Vec<&str> {
            let mut k: Vec<&str> = s.split('{').skip(1).filter_map(|p| p.split_once('}')).map(|p| p.0).collect();
            k.sort();
            k
        }
        let mut seen = std::collections::BTreeSet::new();
        for (ru, en) in EN {
            assert_eq!(keys(ru), keys(en), "{ru}");
            assert!(seen.insert(*ru), "дважды: {ru}");
        }
    }

    /// У каждой строки `tr("…")`, `trf("…")` приложения есть перевод, и в таблице нет лишнего.
    #[test]
    fn every_app_text_is_translated() {
        use photoranker_desktop::lang::source_keys;
        let mut used: Vec<String> = crate::TRAY_ITEMS.iter().map(|(_, text)| text.to_string()).collect();
        for src in [include_str!("lib.rs"), include_str!("embedded_host.rs"), include_str!("proxy.rs")] {
            for open in ["tr(", "trf(", "NO_VCREDIST: &str ="] {
                used.extend(source_keys(src, open));
            }
        }
        for key in &used {
            assert!(EN.iter().any(|(k, _)| k == key), "нет перевода: {key}");
        }
        for (ru, _) in EN {
            assert!(used.iter().any(|u| u == ru), "не используется: {ru}");
        }
    }
}
