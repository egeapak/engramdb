use super::helpers;
use predicates::prelude::*;
use tempfile::TempDir;

#[test]
fn list_empty_store() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    // Empty store should show "No memories" or produce empty output
    let output = helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "list"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    // Should not contain any memory summaries
    assert!(
        !stdout.contains("decision") && !stdout.contains("convention"),
        "Empty store should not list any memories: {}",
        stdout
    );
}

#[test]
fn list_populated_store() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Use Rust"));
}

#[test]
fn list_filter_by_type() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "-t",
            "decision",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Use Rust"));
}

#[test]
fn list_filter_by_tags() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    helpers::add_memory_with_args(
        dir.path(),
        &[
            "-t",
            "convention",
            "-s",
            "Tagged for filter",
            "-c",
            "Content",
            "--tags",
            "filterable",
        ],
    );
    helpers::add_memory(dir.path(), "decision", "Untagged", "No tags here");

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "--tags",
            "filterable",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Tagged for filter"));
}

#[test]
fn list_sort_by_criticality() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    // Sort should still show all seeded memories
    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "--sort",
            "criticality",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Use Rust"));
}

#[test]
fn list_sort_by_created() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "--sort",
            "created",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Use Rust"));
}

#[test]
fn list_sort_by_type() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "--sort",
            "type",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Use Rust"));
}

#[test]
fn list_reverse_order() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    // Reverse sort should still include all memories
    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "--sort",
            "criticality",
            "--reverse",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Use Rust").and(predicate::str::contains("Avoid unwrap")));
}

#[test]
fn list_with_limit() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path()); // 3 memories

    // Use JSON to count results
    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--json",
            "list",
            "--limit",
            "1",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: serde_json::Value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!("Invalid JSON: {} — output: {}", e, stdout);
    });
    let arr = parsed.as_array().expect("Expected JSON array");
    assert_eq!(
        arr.len(),
        1,
        "Expected exactly 1 result with --limit 1, got {}",
        arr.len()
    );
}

#[test]
fn list_json_output_valid() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    let output = helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "--json", "list"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    // Should be valid JSON (array or object)
    let parsed: Result<serde_json::Value, _> = serde_json::from_str(&stdout);
    assert!(
        parsed.is_ok(),
        "list --json should produce valid JSON: {}",
        stdout
    );
}

#[test]
fn list_filter_by_status() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    // All seeded memories are active, so filtering by active should find them
    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "-s",
            "active",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Use Rust"));
}

#[test]
fn list_filter_by_scope() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    helpers::add_memory_with_args(
        dir.path(),
        &[
            "-t",
            "convention",
            "-s",
            "Scoped memory",
            "-c",
            "Scoped content",
            "-l",
            "app.core",
        ],
    );

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "--scope",
            "app.core",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Scoped memory"));
}

#[test]
fn list_multiple_type_filters() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path()); // adds decision, convention, hazard

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "-t",
            "decision",
            "-t",
            "hazard",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("decision")
            || stdout.contains("hazard")
            || stdout.contains("Use Rust")
            || stdout.contains("Avoid unwrap"),
        "Expected to see decision or hazard memories: {}",
        stdout
    );
}

#[test]
fn list_sort_by_updated() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "--sort",
            "updated",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Use Rust"));
}

#[test]
fn list_scope_filter_no_match() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "--scope",
            "nonexistent.scope.xyz",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    // Should not contain any of the seeded memories
    assert!(
        !stdout.contains("Use Rust"),
        "Should not match any memories with nonexistent scope: {}",
        stdout
    );
}

#[test]
fn list_invalid_sort_field_fails() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "list",
            "--sort",
            "nonexistent",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Invalid sort field"),
        "Expected invalid sort field error: {}",
        stderr
    );
}

#[test]
fn list_verbose_output() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());

    // --verbose should produce output (more detail than default)
    helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "--verbose", "list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("Use Rust"));
}

#[test]
fn list_combined_type_scope_limit() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    helpers::add_memory_with_args(
        dir.path(),
        &[
            "-t",
            "decision",
            "-s",
            "Scoped decision",
            "-c",
            "Content",
            "-l",
            "app.auth",
        ],
    );
    helpers::add_memory_with_args(
        dir.path(),
        &[
            "-t",
            "hazard",
            "-s",
            "Scoped hazard",
            "-c",
            "Content",
            "-l",
            "app.auth",
        ],
    );
    helpers::add_memory_with_args(
        dir.path(),
        &["-t", "decision", "-s", "Unscoped decision", "-c", "Content"],
    );

    let output = helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "--json",
            "list",
            "-t",
            "decision",
            "--scope",
            "app.auth",
            "--limit",
            "10",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: serde_json::Value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!("Invalid JSON: {} — output: {}", e, stdout);
    });
    let arr = parsed.as_array().expect("Expected JSON array");
    // Only the scoped decision should match (not the hazard, not the unscoped)
    assert_eq!(
        arr.len(),
        1,
        "Expected 1 result for decision+scope filter, got {}",
        arr.len()
    );
}

/// Run `args` with stdout a pipe whose reader is already closed: every write
/// fails with `EPIPE`.
#[cfg(unix)]
fn run_with_closed_stdout(args: &[&str]) -> std::process::Output {
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let child = helpers::std_cmd()
        .args(args)
        .stdout(writer)
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child.wait_with_output().unwrap()
}

/// DM-3: `engramdb list | head -1` must not abort (a panic on `EPIPE`, which
/// the release profile's `panic = "abort"` made a `SIGABRT`). It exits
/// quietly with the shell's code for a `SIGPIPE` death.
#[cfg(unix)]
#[test]
fn a_closed_stdout_exits_quietly() {
    use std::os::unix::process::ExitStatusExt;
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());
    let d = dir.path().to_str().unwrap();
    for args in [
        vec!["--dir", d, "--format", "plain", "list"],
        vec!["completions", "bash"],
    ] {
        let out = run_with_closed_stdout(&args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.signal(),
            None,
            "{args:?} died on a signal: {stderr}"
        );
        assert_eq!(out.status.code(), Some(141), "{args:?}: {stderr}");
        assert!(!stderr.contains("panicked"), "{args:?}: {stderr}");
    }
}

/// DM-3: any other stdout error (here `ENOSPC` from `/dev/full`) must not be
/// swallowed: the output is truncated, so the command says so and fails.
#[cfg(target_os = "linux")]
#[test]
fn a_stdout_write_error_fails_the_command() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    helpers::seed_store(dir.path());
    let d = dir.path().to_str().unwrap();
    for args in [
        vec!["--dir", d, "--format", "json", "list"],
        vec!["completions", "bash"],
    ] {
        let full = std::fs::OpenOptions::new()
            .write(true)
            .open("/dev/full")
            .unwrap();
        let out = helpers::std_cmd()
            .args(&args)
            .stdout(full)
            .stderr(std::process::Stdio::piped())
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(
            stderr.contains("error writing to stdout"),
            "{args:?}: {stderr}"
        );
        assert!(!stderr.contains("panicked"), "{args:?}: {stderr}");
    }
}
