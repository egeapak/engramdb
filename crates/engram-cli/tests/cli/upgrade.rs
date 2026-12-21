//! Upgrade from a released `engramdb` that wrote LanceDB (plan phase 4.2):
//! the release binary named by `ENGRAMDB_UPGRADE_FROM` (0.10.0) builds a
//! store, and this build, which no longer reads LanceDB, opens it. The store
//! skipped 0.11, so (plan D6) its memories are rebuilt from their files, the
//! first open warns once naming what was lost, `doctor` keeps reporting it,
//! and `reindex --embeddings-only` brings semantic search back. The old
//! binary still reads its untouched `lancedb/` afterwards.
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
fn a_store_that_skipped_0_11_is_rebuilt_and_embedded_again() {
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
    let lancedb = walk_for(m.data.path(), "lancedb");
    let before = tree(&lancedb);

    // The first command of the new binary opens the store for writing: it
    // rebuilds the rows from the files and says, once, what is lost.
    let listed = m.run(&new, &["--format", "json", "list"]);
    let stderr = String::from_utf8_lossy(&listed.stderr);
    assert!(
        stderr.contains("holds data engramdb 0.11 did not copy")
            && stderr.contains("reindex --embeddings-only"),
        "the first open does not name the loss: {stderr}"
    );
    let text = String::from_utf8_lossy(&listed.stdout);
    for id in &ids {
        assert!(text.contains(id.as_str()), "{id} not rebuilt: {text}");
    }
    assert!(
        db_dir_beside(&lancedb).is_dir(),
        "the new binary made no LMDB index beside {}",
        lancedb.display()
    );
    let again = m.run(&new, &["--format", "json", "list"]);
    assert!(
        !String::from_utf8_lossy(&again.stderr).contains("did not copy"),
        "the warning is repeated on every open"
    );

    // `doctor` keeps naming it, and the memories have no vectors.
    let report = m.doctor(&new);
    assert!(
        report.contains("Old LanceDB data") && report.contains("did not copy"),
        "doctor does not report the old folder: {report}"
    );
    assert!(
        report.contains("no vectors"),
        "doctor does not report the missing vectors: {report}"
    );

    // `reindex --embeddings-only` brings semantic search back.
    let out = m.run(&new, &["reindex", "--embeddings-only"]);
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(all.contains("Embedded"), "nothing was embedded: {all}");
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
    m.assert_embeds_nothing(&new);

    // Nothing in the new binary wrote to the old folder, and `doctor --fix`
    // does not delete data 0.11 never copied.
    m.run_unchecked(&new, &["doctor", "--fix", "--yes"]);
    assert_eq!(tree(&lancedb), before, "the new binary changed lancedb/");

    // Going back still works: the old binary reads its own tables.
    let back = m.run(&old, &["--format", "json", "get", &ids[1]]);
    assert!(String::from_utf8_lossy(&back.stdout).contains(&ids[1]));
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

/// Every file under `dir` with its length and modification time.
fn tree(dir: &Path) -> Vec<(PathBuf, u64, std::time::SystemTime)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            let meta = e.metadata().unwrap();
            if meta.is_dir() {
                stack.push(p);
            } else {
                out.push((p, meta.len(), meta.modified().unwrap()));
            }
        }
    }
    out.sort();
    out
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
