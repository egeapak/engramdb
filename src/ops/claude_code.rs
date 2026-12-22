//! What Claude Code's own files say about the engramdb plugin.
//!
//! `setup` and `doctor` both ask whether the plugin serves a project; one
//! answer, so they cannot disagree. The files are read, never written, here.

use std::path::Path;

use serde_json::Value;

/// Whether the engramdb plugin is installed **for `project`** (`None` = for
/// every project of the user), and not switched off there.
///
/// `claude_home` is Claude Code's config directory
/// ([`crate::storage::transcripts::claude_home`]). An entry of
/// `plugins/installed_plugins.json` counts when its scope covers the project:
/// `user` and `managed` cover all of them, `project` and `local` only the one
/// at `projectPath`. An entry without a scope (the first version of that
/// file) covers all. `enabledPlugins: {"<id>": false}` in the settings that
/// apply (project-local, then project, then user) switches a plugin off.
pub fn plugin_serves(claude_home: &Path, project: Option<&Path>) -> bool {
    let Some(data) = read_json(&claude_home.join("plugins").join("installed_plugins.json")) else {
        return false;
    };
    let Some(plugins) = data.get("plugins").and_then(Value::as_object) else {
        return false;
    };
    plugins
        .iter()
        .filter(|(id, _)| id.starts_with("engramdb@") || id.starts_with("engram@"))
        .any(|(id, entry)| {
            let covers = match entry {
                Value::Array(installs) => installs.iter().any(|i| covers(i, project)),
                one => covers(one, project),
            };
            covers && enabled(claude_home, project, id)
        })
}

fn covers(install: &Value, project: Option<&Path>) -> bool {
    match install.get("scope").and_then(Value::as_str) {
        None | Some("user" | "managed") => true,
        Some(_) => match (install.get("projectPath").and_then(Value::as_str), project) {
            (Some(at), Some(project)) => same_dir(Path::new(at), project),
            _ => false,
        },
    }
}

/// By canonical path: `--dir .`, a symlinked checkout and macOS' `/tmp` all
/// spell one directory differently.
fn same_dir(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn enabled(claude_home: &Path, project: Option<&Path>, id: &str) -> bool {
    let mut files = Vec::new();
    if let Some(project) = project {
        let dir = project.join(".claude");
        files.push(dir.join("settings.local.json"));
        files.push(dir.join("settings.json"));
    }
    files.push(claude_home.join("settings.json"));
    files
        .iter()
        .find_map(|f| read_json(f)?.get("enabledPlugins")?.get(id)?.as_bool())
        .unwrap_or(true)
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::TempDir;

    fn write(path: &Path, value: &Value) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, value.to_string()).unwrap();
    }

    fn install(home: &Path, entry: Value) {
        write(
            &home.join("plugins/installed_plugins.json"),
            &json!({"version": 2, "plugins": {"other@x": [{"scope": "user"}],
                "engram@engramdb": entry}}),
        );
    }

    #[test]
    fn a_project_scope_install_serves_only_its_project() {
        let tmp = TempDir::new().unwrap();
        let (home, a, b) = (
            tmp.path().join("home"),
            tmp.path().join("a"),
            tmp.path().join("b"),
        );
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        for scope in ["project", "local"] {
            install(&home, json!([{"scope": scope, "projectPath": a}]));
            assert!(plugin_serves(&home, Some(&a)));
            assert!(plugin_serves(&home, Some(&a.join("../a"))), "canonical");
            assert!(!plugin_serves(&home, Some(&b)));
            assert!(!plugin_serves(&home, None), "not for every project");
        }
    }

    #[test]
    fn a_user_scope_or_scopeless_install_serves_every_project() {
        let tmp = TempDir::new().unwrap();
        for entry in [
            json!([{"scope": "user"}]),
            json!([{"scope": "managed"}]),
            json!({"version": "1.0.0"}),
        ] {
            install(tmp.path(), entry);
            assert!(plugin_serves(tmp.path(), Some(tmp.path())));
            assert!(plugin_serves(tmp.path(), None));
        }
    }

    #[test]
    fn a_disabled_plugin_does_not_serve() {
        let tmp = TempDir::new().unwrap();
        let (home, p) = (tmp.path().join("home"), tmp.path().join("p"));
        install(&home, json!([{"scope": "user"}]));
        let setting = |on: bool| json!({"enabledPlugins": {"engram@engramdb": on}});
        write(&home.join("settings.json"), &setting(false));
        assert!(!plugin_serves(&home, Some(&p)));
        // The project's own settings win over the user's.
        write(&p.join(".claude/settings.json"), &setting(true));
        assert!(plugin_serves(&home, Some(&p)));
        assert!(!plugin_serves(&home, None));
        write(&p.join(".claude/settings.local.json"), &setting(false));
        assert!(!plugin_serves(&home, Some(&p)));
    }

    #[test]
    fn no_registry_or_no_entry_is_not_installed() {
        let tmp = TempDir::new().unwrap();
        assert!(!plugin_serves(tmp.path(), None));
        write(
            &tmp.path().join("plugins/installed_plugins.json"),
            &json!({"plugins": {"other@x": []}}),
        );
        assert!(!plugin_serves(tmp.path(), None));
    }
}
