//! BLAKE2b-128 содержимого файла — тот же `content_id`, что у сервера (`photoranker.ingest`):
//! длина 16 байт задаётся в параметрах хэша, а не обрезкой 64-байтного (F0, раздел в).

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

const BLOCK: usize = 1 << 20;

/// Хэш потока и число прочитанных байт.
pub fn hash_reader(mut reader: impl Read) -> io::Result<(String, u64)> {
    let mut state = blake2b_simd::Params::new().hash_length(16).to_state();
    let mut buf = vec![0u8; BLOCK];
    let mut total = 0u64;
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        state.update(&buf[..n]);
        total += n as u64;
    }
    Ok((state.finalize().to_hex().to_string(), total))
}

pub fn hash_file(path: &Path) -> io::Result<(String, u64)> {
    hash_reader(File::open(path)?)
}

pub fn hash_bytes(data: &[u8]) -> String {
    blake2b_simd::Params::new().hash_length(16).hash(data).to_hex().to_string()
}

/// Похоже ли на id кадра: 32 строчные шестнадцатеричные цифры.
pub fn is_photo_id(s: &str) -> bool {
    s.len() == 32 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_blake2b_digest_size_16() {
        // hashlib.blake2b(b"", digest_size=16).hexdigest() и b"abc"
        assert_eq!(hash_bytes(b""), "cae66941d9efbd404e4d88758ea67670");
        assert_eq!(hash_bytes(b"abc"), "cf4ab791c62b8d2b2109c90275287816");
        let (h, n) = hash_reader(&b"abc"[..]).unwrap();
        assert_eq!((h.as_str(), n), ("cf4ab791c62b8d2b2109c90275287816", 3));
        assert!(is_photo_id(&h) && !is_photo_id("CF4A") && !is_photo_id(&"g".repeat(32)));
    }

    #[test]
    fn large_input_crosses_blocks() {
        let data: Vec<u8> = (0..(3 * BLOCK + 17)).map(|i| (i * 31 % 251) as u8).collect();
        assert_eq!(hash_reader(&data[..]).unwrap().0, hash_bytes(&data));
    }
}
