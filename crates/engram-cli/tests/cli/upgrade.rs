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

    /// `reindex` re-embeds no memory: every one's vectors are current.
    fn assert_embeds_nothing(&self, binary: &Path) {
        let out = self.run(binary, &["reindex"]);
        let all = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !all.contains("Embedded"),
            "reindex embedded memories again: {all}"
        );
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
    // (A dry run, the default, moves nothing; fresh memories score above
    // the threshold, so nothing is deleted.)
    m.run(&old, &["gc", "--confirm"]);

    let lancedb = walk_for(m.data.path(), "lancedb");
    // The old binary's maintenance moved the read into its LanceDB table,
    // so the count below can only come from the import (not from this
    // build draining the log itself).
    assert!(
        lancedb.join("memory_events.lance").is_dir(),
        "the old binary wrote no usage table"
    );
    assert!(
        !m.project
            .path()
            .join(".engramdb/state/memory_events.jsonl")
            .exists(),
        "the old binary left its usage log undrained"
    );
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

    // The copied vectors are current: a reindex embeds nothing.
    m.assert_embeds_nothing(&new);

    // Semantic search runs on the copied vectors: the hit has a semantic
    // score (a keyword match alone has none).
    let found = m.run(
        &new,
        &[
            "--format",
            "json",
            "query",
            "--mode",
            "filter",
            "--show-scores",
            "which language is the service in",
        ],
    );
    assert_semantic_hit(&found.stdout, &ids[0]);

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
    m.assert_embeds_nothing(&new);
    let found = m.run(
        &new,
        &[
            "--format",
            "json",
            "query",
            "--mode",
            "filter",
            "--show-scores",
            "how do we indent code",
        ],
    );
    assert_semantic_hit(&found.stdout, &late);

    // Going back still works: the old binary reads its own LanceDB tables,
    // which the new binary never writes, and its index is still whole.
    let back = m.run(&old, &["--format", "json", "get", &ids[1]]);
    assert!(String::from_utf8_lossy(&back.stdout).contains(&ids[1]));
    m.doctor(&old);
    let found = m.run(
        &old,
        &[
            "--format",
            "json",
            "query",
            "--mode",
            "filter",
            "--show-scores",
            "which language is the service in",
        ],
    );
    assert_semantic_hit(&found.stdout, &ids[0]);
}

/// The query's JSON output holds `id` with a semantic score: the vectors
/// were searched, not only the words.
fn assert_semantic_hit(stdout: &[u8], id: &str) {
    let text = String::from_utf8_lossy(stdout);
    let json: serde_json::Value =
        serde_json::from_slice(stdout).unwrap_or_else(|e| panic!("not JSON ({e}): {text}"));
    fn find<'a>(v: &'a serde_json::Value, id: &str) -> Option<&'a serde_json::Value> {
        match v {
            serde_json::Value::Object(o) => {
                if o.get("id").and_then(|i| i.as_str()) == Some(id) {
                    return Some(v);
                }
                o.values().find_map(|c| find(c, id))
            }
            serde_json::Value::Array(a) => a.iter().find_map(|c| find(c, id)),
            _ => None,
        }
    }
    fn semantic(v: &serde_json::Value) -> Option<f64> {
        match v {
            serde_json::Value::Object(o) => o
                .get("semantic")
                .and_then(|s| s.as_f64())
                .or_else(|| o.values().find_map(semantic)),
            serde_json::Value::Array(a) => a.iter().find_map(semantic),
            _ => None,
        }
    }
    // The hit is the object that names the id, or the one around it that
    // holds its score.
    let hit = match &json {
        serde_json::Value::Object(o) => o
            .values()
            .filter_map(|v| v.as_array())
            .flatten()
            .find(|r| find(r, id).is_some()),
        serde_json::Value::Array(a) => a.iter().find(|r| find(r, id).is_some()),
        _ => None,
    }
    .unwrap_or_else(|| panic!("query missed {id}: {text}"));
    assert!(
        semantic(hit).is_some(),
        "{id} was found without a semantic score (no vectors searched): {text}"
    );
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
