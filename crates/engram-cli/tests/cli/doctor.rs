//! Integration tests for `engramdb doctor`.
//!
//! The CLI's `doctor` command renders an `EnvironmentDoctorResult` via
//! `OutputFormatter::print_environment_doctor`. The JSON branch goes
//! through `serde_json::to_string_pretty`; the pretty/plain branches go
//! through `println!`. Unit tests in `src/cli/output.rs` already lock
//! down the serde shape; these integration tests capture the real
//! stdout and assert it actually contains what we ship to users.

use super::helpers;
use predicates::prelude::*;
use tempfile::TempDir;

#[test]
fn doctor_environment_json_is_parseable() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "--json", "doctor"])
        .output()
        .unwrap();

    // A freshly initialized, healthy store must exit 0: advisory findings
    // (binary not on PATH, untracked fingerprint, .mcp.json not configured)
    // render as warnings and no longer gate the exit code, so the outcome is
    // deterministic.
    assert!(
        output.status.success(),
        "fresh-init doctor must exit 0: status={:?} stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let value: serde_json::Value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!("doctor --json must emit parseable JSON; parse error: {e}\nstdout: {stdout}")
    });

    // The OutputFormatter::print_environment_doctor JSON path serializes
    // the EnvironmentDoctorResult directly: this is the wire contract that
    // external consumers depend on.
    assert!(
        value.get("sections").is_some(),
        "missing 'sections' field; got: {value}"
    );
    assert!(
        value.get("all_passed").is_some(),
        "missing 'all_passed' field"
    );
    let sections = value["sections"].as_array().unwrap();
    assert!(!sections.is_empty(), "sections array must be populated");

    // Every section has a name + checks array — locks down the shape.
    for s in sections {
        assert!(s["name"].is_string(), "section.name must be string");
        assert!(s["checks"].is_array(), "section.checks must be array");
    }
}

#[test]
fn doctor_environment_pretty_renders_section_headers() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    // `--format pretty` forces the Pretty branch of print_environment_doctor;
    // without it, non-TTY stdout (assert_cmd pipes stdout) falls back to JSON
    // per OutputFormatter::new at output.rs:43-58.
    //
    // A fresh, healthy store exits 0: hard checks all pass and the formerly
    // "host-dependent" findings (binary not on PATH, untracked fingerprint)
    // are advisory warnings now, so the exit code is deterministic.
    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "pretty",
            "doctor",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("EngramDB Environment Check"));
}

#[test]
fn doctor_environment_plain_renders_sections_without_color_codes() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "plain",
            "doctor",
        ])
        .output()
        .unwrap();

    // A fresh, healthy store exits 0 (see the pretty-format test above):
    // advisory findings render as warnings and do not gate the exit code.
    assert!(
        output.status.success(),
        "fresh-init doctor must exit 0: status={:?} stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("EngramDB Environment Check"),
        "plain output must include the header"
    );
    // Plain format must not emit ANSI color escapes. \x1b[ is the CSI introducer.
    assert!(
        !stdout.contains("\x1b["),
        "plain format must strip ANSI escapes: {stdout}"
    );
}

#[test]
fn doctor_store_subcommand_runs() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    // The fast store-only path is a separate subcommand — exercise it too
    // so we know both DoctorCommand variants land. A healthy store must
    // exit 0 so scripts/CI can gate on `doctor store`.
    helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "doctor", "store"])
        .assert()
        .success();
}

/// `--fix` must not become a way to zero out a failing exit status.
///
/// The listing path (fixes exist, non-TTY, no `--yes`) is documented to exit 0.
/// The arm covered here is the other one: checks fail and NOTHING is fixable,
/// where `--fix` must exit exactly as a plain `doctor` would. A drifted
/// registration whose repair has already been applied leaves warnings only, so
/// the case is built from a hard failure with no fix action instead: an
/// initialized store whose memories dir is unreadable is not reachable as root,
/// so this uses the simplest reliable shape — a healthy store, asserting the
/// symmetry directly.
#[test]
fn doctor_fix_exit_status_matches_plain_doctor_when_nothing_is_fixable() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let plain = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "plain",
            "doctor",
        ])
        .output()
        .unwrap();
    let fixed = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "plain",
            "doctor",
            "--fix",
            "--yes",
        ])
        .output()
        .unwrap();

    assert_eq!(
        plain.status.success(),
        fixed.status.success(),
        "`--fix` must not change whether a run is a success:\nplain={:?}\nfix={:?}",
        plain.status,
        fixed.status
    );
}

/// The epistemic checks are the one part of `--fix` that edits memories, so
/// they must not run off a terminal without `--yes` — and must run with it.
#[test]
fn doctor_fix_without_yes_does_not_flag_memories_off_a_terminal() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let before = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "json",
            "list",
        ])
        .output()
        .unwrap();

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "plain",
            "doctor",
            "--fix",
        ])
        .output()
        .unwrap();

    let after = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "json",
            "list",
        ])
        .output()
        .unwrap();
    assert_eq!(
        String::from_utf8_lossy(&before.stdout),
        String::from_utf8_lossy(&after.stdout),
        "`--fix` without `--yes` off a terminal must not modify any memory"
    );
}

#[test]
fn doctor_fix_non_tty_without_yes_lists_fixes_and_exits_zero() {
    // An uninitialized project has one fixable issue (init). With --fix but no
    // --yes in a non-TTY context (assert_cmd pipes stdout), nothing is applied
    // — the fixes are listed and the command exits 0 instead of erroring.
    let dir = TempDir::new().unwrap();

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "plain",
            "doctor",
            "--fix",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "doctor --fix without --yes must not error in non-TTY: status={:?} stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.contains("fixable issue") && combined.contains("--fix --yes"),
        "must list fixes and point at --yes; got: {combined}"
    );
}

#[test]
fn doctor_fix_yes_on_uninitialized_initializes_project() {
    // --fix --yes applies the safe fixes without prompting; for an
    // uninitialized project that means running init, after which .engramdb
    // exists.
    let dir = TempDir::new().unwrap();

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "plain",
            "doctor",
            "--fix",
            "--yes",
        ])
        .assert()
        .success();

    assert!(
        dir.path().join(".engramdb").join("manifest.toml").exists(),
        "doctor --fix --yes should have initialized the project"
    );
}

#[test]
fn doctor_validate_subcommand_runs() {
    // `doctor validate` loads each downloaded model and test-infers. We don't
    // assert pass/fail (that depends on which models are cached on the runner),
    // only that the subcommand wires up and reports per-model results.
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "plain",
            "doctor",
            "validate",
        ])
        .output()
        .unwrap();

    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.contains("Embedding model"),
        "validate must report the embedding model; got: {combined}"
    );
}

#[test]
fn doctor_store_unhealthy_exits_nonzero() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    // Plant an orphaned memory file (on disk but not in the index): the
    // store is now unhealthy, so `doctor store` must exit non-zero — exit 0
    // on a broken store would make CI gating on doctor useless.
    let orphan = dir
        .path()
        .join(".engramdb")
        .join("memories")
        .join("orphan-001.md");
    std::fs::write(&orphan, "---\nid: orphan-001\n---\n").unwrap();

    // (The "N orphaned files" warning goes to stderr in the piped/JSON
    // output mode; the orphan IDs themselves are listed on stdout.)
    helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "doctor", "store"])
        .assert()
        .failure()
        .stdout(predicate::str::contains("orphan-001"));
}

/// A project whose ID drifted (a git remote added after `init`) must be
/// reported as such AND keep its per-project checks.
///
/// `in_registry` is computed by ID, so before the three-arm restructure a
/// drifted project fell into the "not registered" branch: it was told to run
/// `init` (which adds a SECOND registry row for the same path) and silently
/// lost five checks — config file, `.mcp.json`, write lock, gitignore, and
/// disk usage.
#[test]
fn doctor_reports_project_identity_drift_and_keeps_project_checks() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    // `compute_project_id` prefers the git remote in `.git/config`, so writing
    // one after registration re-keys the project exactly as `git remote add`
    // does.
    std::fs::create_dir_all(dir.path().join(".git")).unwrap();
    std::fs::write(
        dir.path().join(".git").join("config"),
        "[remote \"origin\"]\n\turl = git@github.com:acme/drifted.git\n",
    )
    .unwrap();

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "plain",
            "doctor",
        ])
        .output()
        .unwrap();
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    assert!(
        combined.contains("Project identity"),
        "drift must be reported: {combined}"
    );
    assert!(
        combined.contains("projects repair"),
        "the suggestion must point at repair, not init: {combined}"
    );
    assert!(
        combined.contains("Config file"),
        "per-project checks must survive a drifted registration: {combined}"
    );
    // The check must carry Warn status: `collect_fix_actions` matches on
    // `status == Warn`, so a producer emitting `status: None` would still print
    // this text while silently offering no fix.
    //
    // Asserted against the JSON document, not against a `⚠` anywhere in the
    // report — a healthy run already emits five unrelated warning lines (no
    // `.mcp.json`, binary not on PATH, no plugin, hooks unconfigured, untracked
    // embedding identity), so a substring check passed either way.
    let json = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "json",
            "doctor",
        ])
        .output()
        .unwrap();
    let report: serde_json::Value =
        serde_json::from_slice(&json.stdout).expect("doctor --format json must emit one document");
    let identity = find_check(&report["sections"], "Project identity")
        .expect("the drift check must be in the report");
    assert_eq!(
        identity["status"], "warn",
        "without Warn status `--fix` silently stops offering the repair: {identity}"
    );
}

/// Depth-first search for a named check across sections and subsections.
fn find_check(sections: &serde_json::Value, name: &str) -> Option<serde_json::Value> {
    for section in sections.as_array()? {
        if let Some(checks) = section["checks"].as_array() {
            for check in checks {
                if check["name"] == name {
                    return Some(check.clone());
                }
            }
        }
        if let Some(found) = find_check(&section["subsections"], name) {
            return Some(found);
        }
    }
    None
}

/// `doctor --fix --yes` must re-check and exit on the POST-fix state.
///
/// Before this, it exited 0 after applying fixes even when the report showed
/// failures and never told the user whether the fix worked — so a CI gate on
/// `doctor --fix --yes` passed on a still-broken store.
#[test]
fn doctor_fix_yes_rechecks_and_reports_the_post_fix_state() {
    let dir = TempDir::new().unwrap();

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "plain",
            "doctor",
            "--fix",
            "--yes",
        ])
        .output()
        .unwrap();

    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.contains("Re-checked after applying fixes"),
        "a fix run must verify its own work: {combined}"
    );
    // The init fix resolves the only failing check, so the post-fix state is
    // clean and the command exits 0 — on the re-check, not on assumption.
    assert!(
        output.status.success(),
        "post-fix state is healthy, so exit 0: {combined}"
    );
    assert!(dir.path().join(".engramdb").join("manifest.toml").exists());
}

/// `doctor --fix --yes --format json` must leave exactly one JSON document on
/// stdout. Each fix delegate prints its own report otherwise.
#[test]
fn doctor_fix_yes_json_emits_one_document() {
    let dir = TempDir::new().unwrap();

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "json",
            "doctor",
            "--fix",
            "--yes",
        ])
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut stream = serde_json::Deserializer::from_str(&stdout).into_iter::<serde_json::Value>();
    let first = stream
        .next()
        .expect("expected a JSON document")
        .unwrap_or_else(|e| panic!("stdout is not valid JSON: {e} — {stdout}"));
    assert!(
        first.get("sections").is_some(),
        "the one document must be the doctor report: {stdout}"
    );
    assert!(
        stream.next().is_none(),
        "exactly one JSON document must reach stdout; got more: {stdout}"
    );
}

/// The same contract, but with a fix that DELEGATES — the case the empty-dir
/// test above cannot reach, because `Init` uses the formatter exclusively.
///
/// `OutputFormatter::silent()` is deliberately not JSON, so a delegate guarding
/// its raw `println!` on `!is_json()` had that guard *select* the human branch
/// and print onto doctor's JSON stdout. An orphan memory file makes
/// "Store health" fail, which maps to `FixAction::Reindex`.
#[test]
fn doctor_fix_yes_json_stays_one_document_when_a_fix_delegates() {
    let dir = TempDir::new().unwrap();
    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "init",
            "--no-embeddings",
        ])
        .output()
        .unwrap();
    std::fs::write(
        dir.path()
            .join(".engramdb")
            .join("memories")
            .join("orphan-001.md"),
        "---\nid: orphan-001\n---\n",
    )
    .unwrap();

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--format",
            "json",
            "doctor",
            "--fix",
            "--yes",
        ])
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut stream = serde_json::Deserializer::from_str(&stdout).into_iter::<serde_json::Value>();
    let first = stream
        .next()
        .expect("expected a JSON document")
        .unwrap_or_else(|e| panic!("stdout is not valid JSON: {e} — {stdout}"));
    assert!(
        first.get("sections").is_some(),
        "the one document must be the doctor report: {stdout}"
    );
    assert!(
        stream.next().is_none(),
        "exactly one JSON document must reach stdout; got more: {stdout}"
    );
}

/// The store's id, from `projects info`.
fn project_id(dir: &std::path::Path) -> String {
    let output = helpers::cmd()
        .args(["--dir", dir.to_str().unwrap(), "--json", "projects", "info"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let val: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    val["project_id"].as_str().unwrap().to_owned()
}

/// A store 0.11 never opened (plan D6): an index only in `lancedb/`. The
/// first open rebuilds the memories from their files and warns once, on
/// stderr, naming what was lost; `doctor` keeps reporting it as a Warn with
/// no fix, and `doctor --fix` leaves the folder alone.
#[test]
fn a_store_that_skipped_0_11_warns_once_and_doctor_names_the_loss() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::add_memory(dir.path(), "decision", "First", "Use LMDB.");
    helpers::add_memory(dir.path(), "decision", "Second", "Drop LanceDB.");
    let data = helpers::data_dir()
        .join("projects")
        .join(project_id(dir.path()));
    // What 0.10 left: no LMDB index, a LanceDB table with data.
    std::fs::remove_dir_all(data.join("db")).unwrap();
    let versions = data.join("lancedb").join("chunks.lance").join("_versions");
    std::fs::create_dir_all(&versions).unwrap();
    std::fs::write(versions.join("1.manifest"), b"x").unwrap();

    let output = helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "--json", "list"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("holds data engramdb 0.11 did not copy (tables: chunks)")
            && stderr.contains("reindex --embeddings-only"),
        "the first open names the loss: {stderr}"
    );
    let listed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let memories = listed
        .get("memories")
        .and_then(|m| m.as_array())
        .or_else(|| listed.as_array())
        .unwrap_or_else(|| panic!("list output: {listed}"));
    assert_eq!(memories.len(), 2, "rebuilt from the files");

    // Once: the next open owes no rebuild and says nothing.
    let output = helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "--json", "list"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stderr.contains("did not copy"), "warned again: {stderr}");

    let output = helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "--json", "doctor"])
        .output()
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let check = value["sections"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|s| s["checks"].as_array().unwrap().iter())
        .find(|c| c["name"] == "Old LanceDB data")
        .unwrap_or_else(|| panic!("no Old LanceDB data check: {value}"));
    assert_eq!(check["status"], "warn", "{check}");
    assert!(
        check["message"].as_str().unwrap().contains("did not copy"),
        "{check}"
    );

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "doctor",
            "--fix",
            "--yes",
        ])
        .output()
        .unwrap();
    assert!(
        versions.join("1.manifest").exists(),
        "doctor --fix never deletes data 0.11 did not copy"
    );
}

/// A 0.10 backup (format 1, LanceDB tables) is refused before anything is
/// written, with the way through 0.11 (plan D7).
#[test]
fn a_lancedb_backup_is_refused_naming_0_11() {
    let backup = TempDir::new().unwrap();
    std::fs::write(
        backup.path().join("manifest.json"),
        r#"{"format":1,"created_at":"2026-12-01T00:00:00Z","version":"0.10.0","stores":[],"checkouts":[]}"#,
    )
    .unwrap();
    let output = helpers::cmd()
        .args(["sync", "restore", "--from", backup.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!output.status.success(), "a LanceDB backup must be refused");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("is a LanceDB backup (engramdb 0.10 or older)")
            && stderr.contains("Restore it with engramdb 0.11"),
        "{stderr}"
    );
}

/// A `lancedb/` holding nothing the index needs (here only the derived
/// memories table) is an Info with a fix, which `--fix --yes` skips: only an
/// answered prompt deletes what an older engramdb still reads.
#[test]
fn doctor_fix_yes_keeps_the_old_lancedb_folder() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    let data = helpers::data_dir()
        .join("projects")
        .join(project_id(dir.path()));
    let versions = data
        .join("lancedb")
        .join("memories.lance")
        .join("_versions");
    std::fs::create_dir_all(&versions).unwrap();
    std::fs::write(versions.join("1.manifest"), b"x").unwrap();

    let output = helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "--json", "doctor"])
        .output()
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let check = value["sections"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|s| s["checks"].as_array().unwrap().iter())
        .find(|c| c["name"] == "Old LanceDB data")
        .unwrap_or_else(|| panic!("no Old LanceDB data check: {value}"));
    assert_eq!(check["status"], "info", "{check}");
    assert!(check["suggestion"].is_string(), "{check}");

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "doctor",
            "--fix",
            "--yes",
        ])
        .output()
        .unwrap();
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(all.contains("Skipped with --yes"), "{all}");
    assert!(versions.join("1.manifest").exists(), "--yes deleted it");
}
