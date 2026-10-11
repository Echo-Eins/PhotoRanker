// окно без консоли в Windows
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    photoranker_app::run();
}
