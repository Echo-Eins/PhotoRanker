//! Имена в файловой системе (docs/DESKTOP.md, раздел 6): имена групп и шаблонов приходят от
//! людей и с сервера — в путь они попадают только очищенными. Правила — для обеих систем
//! сразу: папку, разложенную в Linux, должна принять и Windows (флешка, общий диск).

/// Длина имени в байтах UTF-8: у ext4, btrfs и NTFS предел — 255; запас — на « (12)» и
/// расширение.
pub const MAX_NAME_BYTES: usize = 120;

const RESERVED: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2",
    "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// Одно имя (папки или файла) — безопасное: разделители и запрещённые в Windows знаки
/// заменены похожими полноширинными (`：`, `？`, `⧸`…),
/// без управляющих, не «.» и не «..», не зарезервированное имя Windows (и с расширением:
/// `CON.txt`), без конечных точек и пробелов, не длиннее MAX_NAME_BYTES; пустое —
/// `fallback`.
pub fn clean_name(raw: &str, fallback: &str) -> String {
    let mut s: String = raw
        .chars()
        .map(|c| match c {
            // видимые замены (как у yt-dlp): «12:00» остаётся читаемым и в Windows
            '/' => '⧸',
            '\\' => '⧹',
            ':' => '：',
            '*' => '＊',
            '?' => '？',
            '"' => '＂',
            '<' => '＜',
            '>' => '＞',
            '|' => '｜',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect();
    s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    s = truncate_utf8(&s, MAX_NAME_BYTES).to_string();
    s = s.trim_end_matches(['.', ' ']).trim_start().to_string();
    if s.is_empty() || s.chars().all(|c| c == '.') {
        return fallback.to_string();
    }
    if reserved(&s) {
        s.insert(0, '_');
    }
    s
}

/// Зарезервированное имя устройства Windows (`CON`, `COM1`…), и с расширением: `CON.txt`.
pub fn reserved(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or("").trim_end();
    RESERVED.iter().any(|r| r.eq_ignore_ascii_case(stem))
}

/// Обрезка по границе символа.
pub fn truncate_utf8(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Имя файла с суффиксом « (n)» перед расширением: `IMG.JPG` → `IMG (2).JPG`.
pub fn numbered(name: &str, n: u32) -> String {
    if n <= 1 {
        return name.to_string();
    }
    match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => format!("{stem} ({n}).{ext}"),
        _ => format!("{name} ({n})"),
    }
}

/// Путь клиента → безопасный относительный путь (как `safe_relative` сервера): без корня,
/// диска, «.», «..»; каждое имя очищено.
pub fn safe_relative(client_path: &str) -> Vec<String> {
    let mut parts: Vec<&str> =
        client_path.split(['/', '\\']).filter(|p| !p.is_empty() && *p != "." && *p != "..").collect();
    if parts.first().is_some_and(|p| p.len() == 2 && p.ends_with(':')) {
        parts.remove(0);
    }
    parts.into_iter().map(|p| clean_name(p, "_")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dangerous_names_are_cleaned() {
        assert_eq!(clean_name("Свадьба Ани и Пети", "x"), "Свадьба Ани и Пети");
        assert_eq!(clean_name("a/b\\c:d*e?f\"g<h>i|j", "x"), "a⧸b⧹c：d＊e？f＂g＜h＞i｜j");
        assert_eq!(clean_name("14:03 · Первый танец", "x"), "14：03 · Первый танец");
        assert_eq!(clean_name("..", "Без имени"), "Без имени");
        assert_eq!(clean_name("  ", "Без имени"), "Без имени");
        assert_eq!(clean_name("Брак. ", "x"), "Брак");
        assert_eq!(clean_name("con", "x"), "_con");
        assert_eq!(clean_name("COM1.txt", "x"), "_COM1.txt");
        assert_eq!(clean_name("Console", "x"), "Console");
        assert_eq!(clean_name("a\u{0}b\nc\td", "x"), "a b c d");
        let long = "Я".repeat(100); // 200 байт
        let cut = clean_name(&long, "x");
        assert!(cut.len() <= MAX_NAME_BYTES && cut.chars().all(|c| c == 'Я'));
    }

    #[test]
    fn numbering_and_client_paths() {
        assert_eq!(numbered("IMG_1.JPG", 2), "IMG_1 (2).JPG");
        assert_eq!(numbered("Лучшие", 3), "Лучшие (3)");
        assert_eq!(numbered(".hidden", 2), ".hidden (2)");
        assert_eq!(numbered("a.b.c", 1), "a.b.c");
        assert_eq!(safe_relative("C:\\DCIM\\..\\100CANON\\IMG?.JPG"), ["DCIM", "100CANON", "IMG？.JPG"]);
        assert_eq!(safe_relative("/../../etc/passwd"), ["etc", "passwd"]);
    }
}
