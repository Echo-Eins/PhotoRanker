// Команды приложения объявлены в манифесте: страница посредника (удалённый origin) получает
// только те, что разрешены её возможностью (capabilities/bridge.json).
const COMMANDS: &[&str] = &[
    "app_info",
    "servers",
    "discover",
    "probe",
    "pair_server",
    "parse_pair_link",
    "local_server",
    "connect",
    "forget_server",
    "disconnect",
    "sources",
    "scan_source",
    "import_start",
    "import_control",
    "import_state",
    "layout_plan",
    "layout_apply",
    "layout_list",
    "layout_undo",
    "shoot_source",
    "pick_folder",
    "reveal",
    "settings",
    "set_setting",
    "check_update",
    "embedded_status",
    "embedded_restart",
    "component_install",
    "component_cancel",
    "component_remove",
    "pick_component_pack",
];

fn main() {
    tauri_build::try_build(
        tauri_build::Attributes::new().app_manifest(tauri_build::AppManifest::new().commands(COMMANDS)),
    )
    .expect("tauri-build");
}
