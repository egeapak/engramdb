//! Integration tests for output renderers and CLI command handlers.
//!
//! These tests target the highest-CRAP functions identified by `cargo crap`:
//! every cli command handler (`run_*`) and `OutputFormatter::print_*` method
//! has high cyclomatic complexity but landed near 0% coverage because the
//! existing integration suite covers the `add`/`query` flows (which both
//! require live embeddings the sandbox can't reach).
//!
//! Strategy: drive only commands that don't trigger embedding — `init
//! --no-embeddings`, `stats`, `list`, `projects {info,list,stats,clean}`,
//! `daemon {status,stop}`, `delete`, `doctor` — and assert on real stdout
//! via `assert_cmd::Command` so the pretty/plain/JSON rendering branches
//! actually execute under coverage.

use super::helpers;
use predicates::prelude::*;
use std::path::Path;
use tempfile::TempDir;

// =====================================================================
// `engramdb stats` — covers run_stats + print_stats_pretty/_plain +
// print_runtime_pretty + print_embeddings_status
// =====================================================================

#[test]
fn stats_pretty_renders_totals_and_embedding_status_for_empty_store() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "pretty",
            "stats",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stats must succeed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("Total Memories: 0"),
        "missing total: {stdout}"
    );
    assert!(stdout.contains("By Type"), "missing By Type section");
    assert!(stdout.contains("By Status"), "missing By Status section");
    assert!(stdout.contains("Expired: 0"), "missing Expired counter");
    assert!(
        stdout.contains("Average Criticality"),
        "missing avg criticality"
    );
    // The Embeddings line is rendered by print_embeddings_status (CRAP 70,
    // CC 20, previously 0% covered). After `init --no-embeddings` the model
    // isn't available so this branch produces the "Not available" message.
    assert!(
        stdout.contains("Embeddings:"),
        "print_embeddings_status output missing: {stdout}"
    );
}

#[test]
fn stats_plain_renders_without_ansi_escapes() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "plain",
            "stats",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Total"), "plain stats must contain Total");
    assert!(
        !stdout.contains("\x1b["),
        "plain output must not emit ANSI escapes: {stdout}"
    );
}

#[test]
fn stats_json_serializes_full_struct() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "--json", "stats"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    // `stats --json` emits a JSON object followed by a plain-text
    // `Embeddings: ...` line (print_embeddings_status writes outside the
    // JSON envelope by design). Parse only the leading JSON object.
    let json_end = stdout.find("\n}\n").map(|i| i + 3).unwrap_or(stdout.len());
    let json_slice = &stdout[..json_end];
    let value: serde_json::Value = serde_json::from_str(json_slice)
        .unwrap_or_else(|e| panic!("stats --json must parse: {e}\nstdout: {stdout}"));
    // Lock the wire contract: every documented field of `Stats` is present.
    assert!(value.get("total").is_some());
    assert!(value.get("by_type").is_some());
    assert!(value.get("by_status").is_some());
    assert!(value.get("expired").is_some());
    assert!(value.get("avg_criticality").is_some());
}

// =====================================================================
// `engramdb projects info|list|stats|clean` — covers run_projects (CRAP
// 462) + print_project_info, print_project_list, print_aggregate_stats
// =====================================================================

#[test]
fn projects_info_pretty_shows_id_path_and_memory_count() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "pretty",
            "projects",
            "info",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Project:"), "missing Project: header");
    assert!(stdout.contains("ID:"), "missing ID:");
    assert!(stdout.contains("Path:"), "missing Path:");
    assert!(stdout.contains("Memories: 0"), "missing memory count");
    assert!(stdout.contains("Created:"), "missing Created:");
}

#[test]
fn projects_info_json_round_trips() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--json",
            "projects",
            "info",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(v["project_id"].is_string(), "project_id field missing");
    assert!(v["project_name"].is_string(), "project_name field missing");
    assert!(v["memory_count"].is_number(), "memory_count field missing");
    // Optional field is omitted when None.
    assert!(v.get("parent_project_id").is_none());
}

#[test]
fn projects_list_pretty_shows_at_least_current_project() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "pretty",
            "projects",
            "list",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    // The list now renders a directory-grouped tree: a project shows under its
    // folder header (basename) or, for a lone folder, inline on a full-path
    // line. Either way its basename appears. The old `parent:` follow-up line
    // is gone — the tree conveys hierarchy structurally.
    let basename = dir
        .path()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .to_string();
    assert!(
        stdout.contains(&basename) || stdout.contains("No registered"),
        "expected current project (basename {basename}) or empty marker: {stdout}"
    );
    assert!(
        !stdout.contains("parent:"),
        "tree output must not print the old `parent:` line: {stdout}"
    );
}

#[test]
fn projects_list_json_is_array() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--json",
            "projects",
            "list",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let arr = v.as_array().expect("projects list --json must be array");
    if !arr.is_empty() {
        // Every entry has project_id, project_path, exists.
        let first = &arr[0];
        assert!(first["project_id"].is_string());
        assert!(first["project_path"].is_string());
        assert!(first["exists"].is_boolean());
    }
}

#[test]
fn projects_stats_aggregate_renders() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    // `projects stats` renders via OutputFormatter::print_aggregate_stats
    // (CRAP 56, was 0% covered).
    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "pretty",
            "projects",
            "stats",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Total Projects"), "missing total projects");
    assert!(
        stdout.contains("Reachable"),
        "missing Reachable line: {stdout}"
    );
    assert!(stdout.contains("Total Memories"), "missing total memories");
}

#[test]
fn projects_stats_json_includes_counts() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--json",
            "projects",
            "stats",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(v["total_projects"].is_number());
    assert!(v["reachable_projects"].is_number());
    assert!(v["total_memories"].is_number());
    assert!(v["by_type"].is_array());
}

// =====================================================================
// `engramdb daemon status|stop` — covers run_daemon_cmd (CRAP 462)
//
// We exercise the no-daemon-running branches: a fresh socket path that
// no daemon owns. The Run subcommand spawns the event loop and is left
// alone here — it's covered by daemon::tests in-process.
// =====================================================================

#[test]
fn daemon_status_with_no_running_daemon_reports_not_running() {
    let dir = TempDir::new().unwrap();
    let socket = dir.path().join("nonexistent.sock");

    let output = helpers::cmd()
        .args(["daemon", "status", "--socket", socket.to_str().unwrap()])
        .env("ENGRAMDB_DAEMON_SOCKET", &socket)
        .output()
        .unwrap();

    assert!(output.status.success());
    // Piped stdout defaults to JSON mode: the not-running branch emits a
    // single machine-readable object (mirroring `stats --daemon`), not
    // {"message": ...} chatter.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: serde_json::Value =
        serde_json::from_str(stdout.trim()).expect("stdout must be one JSON object");
    assert_eq!(
        parsed["running"],
        serde_json::json!(false),
        "expected running=false: {stdout}"
    );
}

#[test]
fn daemon_stop_with_no_running_daemon_is_graceful() {
    let dir = TempDir::new().unwrap();
    let socket = dir.path().join("nonexistent.sock");

    // `daemon stop` against a missing daemon must not panic / non-zero;
    // it prints "Daemon: not running" (run_daemon_cmd::Stop branch).
    helpers::cmd()
        .args(["daemon", "stop", "--socket", socket.to_str().unwrap()])
        .env("ENGRAMDB_DAEMON_SOCKET", &socket)
        .assert()
        .success();
}

// =====================================================================
// `engramdb list` — exercises the empty-store and JSON branches of
// print_memory_list. The verbose list pretty branch needs a memory in
// the store, but `add` triggers embedding in this sandbox. We at least
// lock down the empty-store text and the JSON serialization shape.
// =====================================================================

#[test]
fn list_empty_store_pretty_reports_no_memories() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "pretty",
            "list",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("No memories"));
}

#[test]
fn list_empty_store_json_is_empty_array() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "--json", "list"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let arr = v.as_array().expect("list --json must be array");
    assert_eq!(arr.len(), 0);
}

// =====================================================================
// `engramdb delete` — exercises run_delete error-path with a missing id.
// =====================================================================

#[test]
fn delete_nonexistent_id_fails_cleanly() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "delete",
            "no-such-id",
            "--force",
        ])
        .output()
        .unwrap();

    // run_delete must surface the not-found error rather than panic. The
    // exit code is non-zero (it's an error condition), but the error
    // message must mention the id can't be found.
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.to_lowercase().contains("not found")
            || combined.to_lowercase().contains("no memor"),
        "delete of unknown id should report not-found: {combined}"
    );
}

// =====================================================================
// `engramdb doctor` extra coverage — drive the embeddings-mismatch and
// uninitialized-store branches that the existing doctor.rs tests miss.
// =====================================================================

#[test]
fn doctor_environment_against_uninitialized_dir_runs() {
    // No `init` here — the doctor must still produce a usable report
    // (it has an "uninitialized" branch in store_check).
    let dir = TempDir::new().unwrap();

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "pretty",
            "doctor",
        ])
        .output()
        .unwrap();

    // An uninitialized store is a hard doctor failure, so the exit code is
    // now non-zero — but the report itself must still render in full.
    assert!(
        !output.status.success(),
        "uninitialized store must exit non-zero"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("EngramDB Environment Check"));
    // The Project section's "Store initialized" check should report not-init.
    // We don't assert specific text — just that the report renders fully.
    assert!(stdout.contains("Project"), "Project section missing");
}

// =====================================================================
// `engramdb projects link|unlink|prune` — exercises the larger uncovered
// branches of `run_projects` (CRAP 394). Both Link and Unlink hit the
// success path; Prune runs against an empty registry to exercise the
// "nothing to prune" early return. Delete with cascade is already
// covered indirectly via the existing tests/cli/projects.rs delete test.
//
// These tests can't use `helpers::cmd()` directly because that hands out
// a process-wide shared registry — concurrent projects mutations cause
// cross-test pollution and flakes (same root cause as CLAUDE.md-flagged
// `test_doctor_many_memories_healthy`). Instead, each test gets a fresh
// per-test registry / data dir / config dir via `isolated_cmd()`.
// =====================================================================

/// A `helpers::cmd()` analog with per-test isolated env so registry
/// mutations don't leak between tests.
#[allow(deprecated)]
fn isolated_cmd(env: &IsolatedEnv) -> assert_cmd::Command {
    let mut c = assert_cmd::Command::cargo_bin("engramdb").expect("engramdb binary missing");
    c.env(
        "ENGRAMDB_REGISTRY_PATH",
        env.registry_dir.path().join("registry.json"),
    );
    c.env("ENGRAMDB_DATA_DIR", env.data_dir.path());
    c.env("ENGRAMDB_CONFIG_DIR", env.config_dir.path());
    c
}

struct IsolatedEnv {
    registry_dir: TempDir,
    data_dir: TempDir,
    config_dir: TempDir,
}

impl IsolatedEnv {
    fn new() -> Self {
        Self {
            registry_dir: TempDir::new().unwrap(),
            data_dir: TempDir::new().unwrap(),
            config_dir: TempDir::new().unwrap(),
        }
    }
}

fn init_isolated(env: &IsolatedEnv, dir: &Path) {
    isolated_cmd(env)
        .args(["--dir", dir.to_str().unwrap(), "init", "--no-embeddings"])
        .assert()
        .success();
}

fn project_id_of(env: &IsolatedEnv, dir: &Path) -> String {
    let output = isolated_cmd(env)
        .args(["--dir", dir.to_str().unwrap(), "--json", "projects", "info"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    v["project_id"].as_str().unwrap().to_string()
}

/// Give `dir` a git remote so `compute_project_id` re-keys it, reproducing the
/// drift `projects repair` exists to fix: `engramdb init` first, remote after.
fn drift_via_git_remote(dir: &Path, url: &str) {
    for args in [vec!["init", "-q"], vec!["remote", "add", "origin", url]] {
        let ok = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(&args)
            .status()
            .expect("git must be available to exercise project-id drift")
            .success();
        assert!(ok, "git {args:?} failed");
    }
}

/// The whole of stdout must parse as ONE object — which is what proves the
/// command emitted a single document rather than several.
fn parse_one_document(stdout: &[u8]) -> serde_json::Value {
    let text = String::from_utf8_lossy(stdout);
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("stdout is not exactly one JSON document ({e}): {text}"))
}

#[test]
fn projects_repair_json_emits_one_document_and_rekeys() {
    let env = IsolatedEnv::new();
    let dir = TempDir::new().unwrap();
    init_isolated(&env, dir.path());
    let old_id = project_id_of(&env, dir.path());
    drift_via_git_remote(dir.path(), "https://example.com/repair-happy.git");
    let new_id = project_id_of(&env, dir.path());
    assert_ne!(old_id, new_id, "the fixture did not actually drift");

    let output = isolated_cmd(&env)
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "json",
            "projects",
            "repair",
            "--force",
            "--no-index",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "repair should succeed on a drifted project"
    );
    let doc = parse_one_document(&output.stdout);
    assert_eq!(doc["repaired"], serde_json::json!(true));
    assert_eq!(doc["old_id"], serde_json::json!(old_id));
    assert_eq!(doc["new_id"], serde_json::json!(new_id));
    // The documented key set. Renaming or dropping one silently breaks any
    // script parsing this.
    for key in [
        "repaired",
        "path",
        "old_id",
        "old_ids",
        "new_id",
        "personal_migrated",
        "personal_superseded",
        "personal_skipped",
        "removed_duplicate_entry",
        "reparented_children",
        "old_data_dir",
        "old_data_dirs",
        "no_index",
        "indexed",
        "embedded",
        "index_error",
        "warnings",
    ] {
        assert!(
            doc.get(key).is_some(),
            "missing documented key {key}: {doc}"
        );
    }

    // And it really re-keyed: a second run has nothing to do.
    let again = isolated_cmd(&env)
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "json",
            "projects",
            "repair",
            "--force",
            "--no-index",
        ])
        .output()
        .unwrap();
    assert!(again.status.success());
    let doc = parse_one_document(&again.stdout);
    assert_eq!(doc["repaired"], serde_json::json!(false));
    assert_eq!(doc["reason"], serde_json::json!("nothing_to_repair"));
}

/// An index rebuild that fails must be REPORTED, not propagated before the
/// document is emitted.
///
/// The re-key is already committed by then, and a retry is a no-op
/// (`plan_repair` returns `None`), so a caller that saw only an error would be
/// left re-keyed, un-indexed, and told there is nothing to repair. Every unit
/// test passes `no_index: true`, so nothing else reaches this path.
#[test]
fn projects_repair_reports_an_index_failure_without_losing_the_document() {
    let env = IsolatedEnv::new();
    let dir = TempDir::new().unwrap();
    init_isolated(&env, dir.path());
    drift_via_git_remote(dir.path(), "https://example.com/repair-index.git");
    let new_id = project_id_of(&env, dir.path());

    // Break the live ID's index by putting a regular file where the index
    // expects its directory. It has to be replaced AFTER the id is resolved:
    // reading the project id opens the store, which creates the directory.
    let lancedb = env
        .data_dir
        .path()
        .join("projects")
        .join(&new_id)
        .join("lancedb");
    // The active backend's index folder (`db/` beside `lancedb/` on LMDB).
    let lancedb = engramdb::storage::paths::index_dir_for(&lancedb);
    let _ = std::fs::remove_dir_all(&lancedb);
    std::fs::write(&lancedb, b"not a directory").unwrap();

    let output = isolated_cmd(&env)
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "json",
            "projects",
            "repair",
            "--force",
        ])
        .output()
        .unwrap();

    // Non-zero, because the repair did not fully succeed...
    assert!(
        !output.status.success(),
        "a failed index rebuild must not report success"
    );
    // ...but the document is still there, and still says the re-key landed.
    let doc = parse_one_document(&output.stdout);
    assert_eq!(doc["repaired"], serde_json::json!(true));
    assert!(
        doc["index_error"].is_string(),
        "the index failure must be named in the document: {doc}"
    );
}

#[test]
fn projects_link_and_unlink_round_trip() {
    let env = IsolatedEnv::new();
    let parent_dir = TempDir::new().unwrap();
    let child_dir = TempDir::new().unwrap();
    init_isolated(&env, parent_dir.path());
    init_isolated(&env, child_dir.path());

    let parent_id = project_id_of(&env, parent_dir.path());
    let child_id = project_id_of(&env, child_dir.path());
    assert_ne!(parent_id, child_id);

    // Link child → parent. Drives ProjectsCommand::Link branch of
    // run_projects (src/cli/commands/projects.rs:107-113).
    isolated_cmd(&env)
        .args(["projects", "link", &child_id, "--parent", &parent_id])
        .assert()
        .success()
        .stdout(predicate::str::contains("Linked"));

    // Verify the link via `projects list --json` (the registry, not the
    // per-project manifest — `link_project` updates the registry only).
    let entries = list_projects_json(&env);
    let child_entry = entries
        .iter()
        .find(|e| e["project_id"].as_str() == Some(child_id.as_str()))
        .expect("child must appear in projects list");
    assert_eq!(
        child_entry["parent_project_id"].as_str(),
        Some(parent_id.as_str()),
        "child entry must report parent after link: {child_entry}"
    );

    // Now unlink. Drives ProjectsCommand::Unlink branch (line 114-120).
    isolated_cmd(&env)
        .args(["projects", "unlink", &child_id])
        .assert()
        .success()
        .stdout(predicate::str::contains("Unlinked"));

    let entries = list_projects_json(&env);
    let child_entry = entries
        .iter()
        .find(|e| e["project_id"].as_str() == Some(child_id.as_str()))
        .expect("child must still be registered after unlink");
    assert!(
        child_entry.get("parent_project_id").is_none()
            || child_entry["parent_project_id"].is_null(),
        "parent link must be gone after unlink: {child_entry}"
    );
}

/// After linking child → parent, the pretty `projects list` renders the child
/// nested beneath its parent with the `↳` marker, and never prints the old
/// `parent:` follow-up line (the tree conveys the relationship structurally).
#[test]
fn projects_list_pretty_nests_worktree_under_parent() {
    let env = IsolatedEnv::new();
    let parent_dir = TempDir::new().unwrap();
    let child_dir = TempDir::new().unwrap();
    init_isolated(&env, parent_dir.path());
    init_isolated(&env, child_dir.path());

    let parent_id = project_id_of(&env, parent_dir.path());
    let child_id = project_id_of(&env, child_dir.path());

    isolated_cmd(&env)
        .args(["projects", "link", &child_id, "--parent", &parent_id])
        .assert()
        .success();

    let output = isolated_cmd(&env)
        .args(["--no-color", "--format", "pretty", "projects", "list"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);

    // Short ids are truncated to 13 chars in the rendered output.
    let child_short = &child_id[..13.min(child_id.len())];
    let parent_short = &parent_id[..13.min(parent_id.len())];

    // The child appears on a nested `↳` row.
    let child_line = stdout
        .lines()
        .find(|l| l.contains(child_short))
        .unwrap_or_else(|| panic!("child must appear in list:\n{stdout}"));
    assert!(
        child_line.contains('↳'),
        "child must render as a nested worktree row: {child_line:?}"
    );

    // The parent appears above the child on a non-nested row.
    let parent_idx = stdout
        .lines()
        .position(|l| l.contains(parent_short) && !l.contains('↳'))
        .unwrap_or_else(|| panic!("parent root row must appear:\n{stdout}"));
    let child_idx = stdout
        .lines()
        .position(|l| l.contains(child_short))
        .unwrap();
    assert!(
        parent_idx < child_idx,
        "parent must be listed above its nested child:\n{stdout}"
    );

    // The old `parent:` follow-up line must be gone.
    assert!(
        !stdout.contains("parent:"),
        "tree output must not print the old `parent:` line:\n{stdout}"
    );
}

/// `[cli].project_list_grouping = "none"` disables directory headers: the
/// list renders as flat full-path rows. Guards the config → renderer wiring.
#[test]
fn projects_list_grouping_none_from_config_is_flat() {
    let env = IsolatedEnv::new();
    let dir = TempDir::new().unwrap();
    init_isolated(&env, dir.path());

    // Force the flat (headerless) mode via the project config.
    std::fs::write(
        dir.path().join(".engramdb").join("config.toml"),
        "[cli]\nproject_list_grouping = \"none\"\n",
    )
    .unwrap();

    let output = isolated_cmd(&env)
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--no-color",
            "--format",
            "pretty",
            "projects",
            "list",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);

    // Exactly one project registered → exactly one full-path row, no header,
    // no blank separators.
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "flat mode → single row, got:\n{stdout}");
    assert!(
        lines[0].contains(dir.path().to_str().unwrap()),
        "flat mode row must carry the full path: {}",
        lines[0]
    );
}

/// The per-invocation `--group` flag overrides the config default: config asks
/// for `always` (headers), the flag forces `none` (flat), and the flag wins.
#[test]
fn projects_list_group_flag_overrides_config() {
    let env = IsolatedEnv::new();
    let dir = TempDir::new().unwrap();
    init_isolated(&env, dir.path());

    // Config says "always" (every folder gets a header line).
    std::fs::write(
        dir.path().join(".engramdb").join("config.toml"),
        "[cli]\nproject_list_grouping = \"always\"\n",
    )
    .unwrap();

    // Sanity: without the flag, "always" prints a header + a basename row (2
    // non-empty lines for the single project).
    let cfg_only = isolated_cmd(&env)
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--no-color",
            "--format",
            "pretty",
            "projects",
            "list",
        ])
        .output()
        .unwrap();
    assert!(cfg_only.status.success());
    let cfg_stdout = String::from_utf8_lossy(&cfg_only.stdout);
    let cfg_lines: Vec<&str> = cfg_stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert_eq!(
        cfg_lines.len(),
        2,
        "always mode → header + basename row, got:\n{cfg_stdout}"
    );

    // With `--group none`, the flag overrides config → a single flat row.
    let overridden = isolated_cmd(&env)
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--no-color",
            "--format",
            "pretty",
            "projects",
            "list",
            "--group",
            "none",
        ])
        .output()
        .unwrap();
    assert!(overridden.status.success());
    let stdout = String::from_utf8_lossy(&overridden.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        1,
        "--group none must override config → single flat row, got:\n{stdout}"
    );
    assert!(
        lines[0].contains(dir.path().to_str().unwrap()),
        "overridden flat row must carry the full path: {}",
        lines[0]
    );
}

/// An invalid `--group` value is rejected at parse time with a helpful error.
#[test]
fn projects_list_group_flag_rejects_invalid() {
    let env = IsolatedEnv::new();
    isolated_cmd(&env)
        .args(["projects", "list", "--group", "bogus"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Invalid project list grouping"));
}

fn list_projects_json(env: &IsolatedEnv) -> Vec<serde_json::Value> {
    let out = isolated_cmd(env)
        .args(["--json", "projects", "list"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    v.as_array().cloned().unwrap_or_default()
}

#[test]
fn projects_prune_when_nothing_stale_prints_nothing_to_prune() {
    let env = IsolatedEnv::new();
    let dir = TempDir::new().unwrap();
    init_isolated(&env, dir.path());

    // The project exists, registry has it, no orphan dirs → Prune's
    // early-return branch. Piped stdout defaults to JSON mode, where the
    // nothing-to-prune case emits the same result-object shape as a real
    // prune (all zeroes) so scripts parse one form.
    let output = isolated_cmd(&env)
        .args(["projects", "prune", "--force"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: serde_json::Value =
        serde_json::from_str(stdout.trim()).expect("stdout must be one JSON object");
    assert_eq!(parsed["stale_removed"], serde_json::json!(0), "{stdout}");
    assert_eq!(parsed["orphans_removed"], serde_json::json!(0), "{stdout}");

    // Pretty mode keeps the human message.
    isolated_cmd(&env)
        .args(["projects", "prune", "--force", "--format", "pretty"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Nothing to prune"));
}

#[test]
fn projects_delete_with_descendants_no_cascade_refuses_non_zero() {
    // Set up a parent + child, then attempt to delete parent without
    // --cascade. Drives the "has sub-projects" refusal branch, which must
    // exit NON-ZERO: nothing was deleted, and reporting success for declined
    // work let a `set -e` script treat the project as gone.
    let env = IsolatedEnv::new();
    let parent_dir = TempDir::new().unwrap();
    let child_dir = TempDir::new().unwrap();
    init_isolated(&env, parent_dir.path());
    init_isolated(&env, child_dir.path());
    let parent_id = project_id_of(&env, parent_dir.path());
    let child_id = project_id_of(&env, child_dir.path());

    isolated_cmd(&env)
        .args(["projects", "link", &child_id, "--parent", &parent_id])
        .assert()
        .success();

    let output = isolated_cmd(&env)
        .args(["projects", "delete", &parent_id, "--force"])
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "a refusal that deleted nothing must not exit 0: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.contains("sub-project") || combined.contains("cascade"),
        "the refusal must say why and how to proceed: {combined}"
    );

    // And it really did decline: both projects are still registered.
    let listed = isolated_cmd(&env)
        .args(["--format", "json", "projects", "list"])
        .output()
        .unwrap();
    let listed = String::from_utf8_lossy(&listed.stdout);
    assert!(
        listed.contains(&parent_id) && listed.contains(&child_id),
        "nothing should have been deleted: {listed}"
    );
}

#[test]
fn projects_link_with_unknown_parent_fails_cleanly() {
    let env = IsolatedEnv::new();
    let dir = TempDir::new().unwrap();
    init_isolated(&env, dir.path());
    let child_id = project_id_of(&env, dir.path());

    // Drives the error path of `projects::link_project` and surfaces it
    // through run_projects without panicking.
    let output = isolated_cmd(&env)
        .args([
            "projects",
            "link",
            &child_id,
            "--parent",
            "does-not-exist-1234",
        ])
        .output()
        .unwrap();
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.to_lowercase().contains("not found")
            || combined.to_lowercase().contains("unknown")
            || combined.to_lowercase().contains("does not exist")
            || combined.contains("Error"),
        "expected error message for unknown parent: {combined}"
    );
}
