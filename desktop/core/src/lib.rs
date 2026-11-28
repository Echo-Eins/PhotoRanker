//! Ядро приложения PhotoRanker на ПК (docs/DESKTOP.md): всё, что приложение делает с
//! файлами, сетью и диском, — без окна; окно Tauri и командная строка — оболочки над ним.

pub mod cards;
pub mod client;
pub mod components;
pub mod discovery;
pub mod embedded;
pub mod hash;
pub mod lang;
pub mod layout;
pub mod manifest;
pub mod names;
pub mod pair;
pub mod scan;
pub mod secrets;
pub mod state;
pub mod upload;
pub mod xmp;
