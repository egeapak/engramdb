//! Upgrade from a released `engramdb` (plan phase 3.4): the release binary
//! named by `ENGRAMDB_UPGRADE_FROM` (0.10.0, on LanceDB) builds a store, then
//! this build (on LMDB) opens it and must find its vectors without embedding
//! anything again, and pick up what the old binary writes afterwards.
//!
//! Ignored by default: it needs the old binary and the staged models. CI's
//! "Upgrade from 0.10.0" job downloads the release and runs it with
//! `--run-ignored only`.

use super::helpers::{extract_id, isolation_env, private_tempdir};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

/// One machine's data, config, registry, home and runtime dirs, shared by
/// the old and the new binary.
struct Machine {
    data: TempDir,
    config: TempDir,
    registry: TempDir,
    home: TempDir,
    runtime: TempDir,
    project: TempDir,
}

impl Machine {
    fn new() -> Self {
        Self {
            data: TempDir::new().unwrap(),
            config: TempDir::new().unwrap(),
            registry: TempDir::new().unwrap(),
            home: TempDir::new().unwrap(),
            runtime: private_tempdir(),
            project: TempDir::new().unwrap(),
        }
    }

    fn run(&self, binary: &Path, args: &[&str]) -> Output {
        let out = self.run_unchecked(binary, args);
        assert!(
            out.status.success(),
            "{} {args:?} failed: {}\n{}",
            binary.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        out
    }

    fn run_unchecked(&self, binary: &Path, args: &[&str]) -> Output {
        let mut c = Command::new(binary);
        c.env(
            "ENGRAMDB_REGISTRY_PATH",
            self.registry.path().join("registry.json"),
        )
        .env("ENGRAMDB_DATA_DIR", self.data.path())
        .env("ENGRAMDB_CONFIG_DIR", self.config.path());
        for (k, v) in isolation_env(self.home.path(), self.runtime.path()) {
            match v {
                Some(v) => c.env(k, v),
                None => c.env_remove(k),
            };
        }
        // The models come from the staged cache; nothing is downloaded.
        c.env("ENGRAMDB_OFFLINE", "1");
        c.arg("--dir").arg(self.project.path()).args(args);
        c.output().expect("run engramdb")
    }

    fn add(&self, binary: &Path, summary: &str, content: &str) -> String {
        let out = self.run(
            binary,
            &["add", "-t", "decision", "-s", summary, "-c", content],
        );
        extract_id(&out.stdout)
    }

    fn doctor(&self, binary: &Path) -> String {
        // An advisory finding does not fail `doctor`; `run` checks the exit.
        let out = self.run(binary, &["--format", "json", "doctor"]);
        String::from_utf8_lossy(&out.stdout).into_owned()
    }
}

fn old_binary() -> PathBuf {
    let path = std::env::var_os("ENGRAMDB_UPGRADE_FROM")
        .map(PathBuf::from)
        .expect("ENGRAMDB_UPGRADE_FROM names the released engramdb to upgrade from");
    assert!(path.is_file(), "{} is not a file", path.display());
    path
}

#[allow(deprecated)]
fn new_binary() -> PathBuf {
    assert_cmd::cargo::cargo_bin("engramdb")
}

#[test]
#[ignore = "needs ENGRAMDB_UPGRADE_FROM (a released engramdb) and the staged models"]
fn a_store_from_the_last_release_keeps_its_vectors_and_usage() {
    let old = old_binary();
    let new = new_binary();
    let version = String::from_utf8_lossy(
        &Command::new(&old)
            .arg("--version")
            .output()
            .expect("old --version")
            .stdout,
    )
    .into_owned();
    eprintln!("upgrading from {}", version.trim());

    let m = Machine::new();
    m.run(&old, &["init"]);
    let ids: Vec<String> = [
        (
            "Use Rust for the backend",
            "The service is written in Rust.",
        ),
        (
            "Snake case for variables",
            "Every variable uses snake_case.",
        ),
        (
            "Deploy on Fridays is off",
            "No production deploys on Fridays.",
        ),
    ]
    .iter()
    .map(|(s, c)| m.add(&old, s, c))
    .collect();
    // A read the old binary records, then its maintenance moves the events
    // into the LanceDB telemetry tables.
    m.run(&old, &["get", &ids[0]]);
    m.run(&old, &["gc"]);

    let lancedb = walk_for(m.data.path(), "lancedb");
    // The first command of the new binary opens the store for writing and
    // copies the LanceDB data.
    let report = m.doctor(&new);
    assert!(
        report.contains("Migrated from LanceDB"),
        "doctor does not report the migration: {report}"
    );
    assert!(
        report.contains("3 memories with vectors"),
        "the vectors were not copied: {report}"
    );
    assert!(
        !report.contains("no vectors and"),
        "a memory lost its vectors: {report}"
    );
    assert!(
        db_dir_beside(&lancedb).is_dir(),
        "the new binary made no LMDB index beside {}",
        lancedb.display()
    );

    // Semantic search runs on the copied vectors.
    let found = m.run(
        &new,
        &[
            "--format",
            "json",
            "query",
            "--mode",
            "filter",
            "which language is the service in",
        ],
    );
    let found = String::from_utf8_lossy(&found.stdout);
    assert!(found.contains(&ids[0]), "query missed the memory: {found}");

    // The read the old binary recorded is still counted.
    let usage = m.run(&new, &["--format", "plain", "stats", "--memory", &ids[0]]);
    let usage = String::from_utf8_lossy(&usage.stdout);
    assert!(
        usage.contains(" fetched=1 "),
        "the old binary's read is not counted: {usage}"
    );

    // An older process keeps writing after the upgrade (an MCP server of an
    // open session): the next writable open of the new binary copies it.
    let late = m.add(&old, "Tabs are off", "Indent with four spaces.");
    // `doctor` fails here, rightly: the new file is not indexed yet (and its
    // copied vectors have no row until it is), which `reindex` fixes.
    let report = m.run_unchecked(&new, &["--format", "json", "doctor"]);
    let report = String::from_utf8_lossy(&report.stdout);
    assert!(
        report.contains("3 memories with vectors (+1 copied later)"),
        "the late memory's vectors were not copied: {report}"
    );
    // The copy made them current: indexing the file embeds nothing.
    m.run(&new, &["reindex"]);
    let found = m.run(
        &new,
        &[
            "--format",
            "json",
            "query",
            "--mode",
            "filter",
            "how do we indent code",
        ],
    );
    let found = String::from_utf8_lossy(&found.stdout);
    assert!(
        found.contains(&late),
        "query missed the late memory: {found}"
    );

    // Going back still works: the old binary reads its own LanceDB tables,
    // which the new binary never writes.
    let back = m.run(&old, &["--format", "json", "get", &ids[1]]);
    assert!(String::from_utf8_lossy(&back.stdout).contains(&ids[1]));
}

/// The one directory named `name` under `root` that holds a `chunks.lance`
/// table (the store's data dir is under a project id the test does not
/// compute; the global store may have a `lancedb/` of its own).
fn walk_for(root: &Path, name: &str) -> PathBuf {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n == name) && p.join("chunks.lance").is_dir() {
                    found.push(p);
                } else {
                    stack.push(p);
                }
            }
        }
    }
    assert_eq!(
        found.len(),
        1,
        "expected one {name} under {}: {found:?}",
        root.display()
    );
    found.pop().unwrap()
}

fn db_dir_beside(lancedb: &Path) -> PathBuf {
    lancedb.parent().unwrap().join("db")
}
