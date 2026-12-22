//! Upgrade from a released `engramdb` that wrote LanceDB (plan phase 4.2):
//! the release binary named by `ENGRAMDB_UPGRADE_FROM` (0.10.0) builds a
//! store, and this build, which no longer reads LanceDB, opens it. The store
//! skipped 0.11, so (plan D6) its memories are rebuilt from their files, the
//! first open warns once naming what was lost, `doctor` keeps reporting it,
//! and `reindex --embeddings-only` brings semantic search back. The old
//! binary still reads its untouched `lancedb/` afterwards.
//!
//! The second test takes the recommended way: the 0.11 release named by
//! `ENGRAMDB_UPGRADE_VIA` opens the 0.10 store once, and this build then finds
//! its vectors, curated summaries and usage counts.
//!
//! Ignored by default: they need the old binaries and the staged models. CI's
//! "Upgrade from 0.10.0" job downloads the releases and runs them with
//! `--run-ignored only`; it leaves the second one out until 0.11.0 is
//! published.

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

    /// Writes a Claude Code transcript of a session in this project.
    fn write_session(&self, session: &str) {
        let cwd = self.project.path().canonicalize().unwrap();
        let encoded: String = cwd
            .to_string_lossy()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
            .collect();
        let dir = self.home.path().join(".claude/projects").join(encoded);
        std::fs::create_dir_all(&dir).unwrap();
        let line = |role: &str, minute: u32, text: &str| {
            serde_json::json!({
                "type": role,
                "cwd": cwd.to_string_lossy(),
                "timestamp": format!("2026-07-01T10:{minute:02}:00Z"),
                "message": { "role": role, "content": [{ "type": "text", "text": text }] }
            })
            .to_string()
        };
        let lines = [
            line("user", 0, "How should the payment webhook retry?"),
            line("assistant", 1, "With exponential backoff and jitter."),
        ];
        std::fs::write(
            dir.join(format!("{session}.jsonl")),
            lines.join("\n") + "\n",
        )
        .unwrap();
    }

    /// How often `stats` says the memory was read with `get`.
    fn fetched(&self, binary: &Path, id: &str) -> u64 {
        let out = self.run(binary, &["--format", "json", "stats", "--memory", id]);
        let text = String::from_utf8_lossy(&out.stdout);
        let json: serde_json::Value = serde_json::from_str(&text).expect("stats' JSON");
        json["fetched"]
            .as_u64()
            .unwrap_or_else(|| panic!("no fetched count: {text}"))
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
    released_binary("ENGRAMDB_UPGRADE_FROM")
}

/// The released binary the environment variable `var` names.
fn released_binary(var: &str) -> PathBuf {
    let path = std::env::var_os(var)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{var} names a released engramdb"));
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

/// The upgrade the release notes recommend: 0.10, then 0.11 once
/// (`engramdb doctor`), then this build. Nothing is lost.
#[test]
#[ignore = "needs ENGRAMDB_UPGRADE_FROM (0.10), ENGRAMDB_UPGRADE_VIA (0.11) and the staged models"]
fn a_store_upgraded_through_0_11_keeps_vectors_summaries_and_usage() {
    const SESSION: &str = "0b2f7c1e-5a4d-4c55-9a51-6f1f6f0c1d2e";
    const SUMMARY: &str = "Chose exponential backoff for the payment webhook.";
    let old = old_binary();
    let via = released_binary("ENGRAMDB_UPGRADE_VIA");
    let new = new_binary();

    let m = Machine::new();
    m.run(&old, &["init"]);
    let id = m.add(
        &old,
        "Use Rust for the backend",
        "The service is written in Rust.",
    );
    m.add(
        &old,
        "Snake case for variables",
        "Every variable uses snake_case.",
    );
    m.write_session(SESSION);
    m.run(&old, &["harvest", "index", SESSION]);
    m.run(&old, &["harvest", "summary", SESSION, SUMMARY]);
    for _ in 0..3 {
        m.run(&old, &["get", &id]);
    }
    // `gc` moves the usage log into the table, which is what 0.11 copies.
    m.run(&old, &["gc", "--confirm"]);
    assert_eq!(m.fetched(&old, &id), 3, "the 0.10 store has the usage");
    let lancedb = walk_for(m.data.path(), "lancedb");
    let before = tree(&lancedb);

    m.run(&via, &["doctor"]);

    let listed = m.run(&new, &["--format", "json", "list"]);
    let stderr = String::from_utf8_lossy(&listed.stderr);
    assert!(
        !stderr.contains("did not copy"),
        "the new binary reports a loss: {stderr}"
    );
    // The vectors are there: found by meaning, and nothing to embed.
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
    assert_semantic_hit(&found.stdout, &id);
    m.assert_embeds_nothing(&new);
    // The conversation, with the summary a person wrote.
    let found = m.run(
        &new,
        &[
            "--format",
            "json",
            "harvest",
            "search",
            "webhook retry policy",
        ],
    );
    let text = String::from_utf8_lossy(&found.stdout);
    assert!(
        text.contains(SESSION) && text.contains(SUMMARY),
        "the conversation or its summary is lost: {text}"
    );
    assert_eq!(m.fetched(&new, &id), 3, "the usage counts are lost");

    let report: serde_json::Value = serde_json::from_str(&m.doctor(&new)).expect("doctor's JSON");
    let check = find_object(&report, "name", "Old LanceDB data")
        .unwrap_or_else(|| panic!("doctor does not name the old folder: {report}"));
    assert_eq!(check["status"], "info", "{check}");
    assert_eq!(tree(&lancedb), before, "lancedb/ was changed");
}

/// The first object in `v` whose `key` is `value`.
fn find_object<'a>(
    v: &'a serde_json::Value,
    key: &str,
    value: &str,
) -> Option<&'a serde_json::Value> {
    match v {
        serde_json::Value::Object(o) if o.get(key).and_then(|k| k.as_str()) == Some(value) => {
            Some(v)
        }
        serde_json::Value::Object(o) => o.values().find_map(|c| find_object(c, key, value)),
        serde_json::Value::Array(a) => a.iter().find_map(|c| find_object(c, key, value)),
        _ => None,
    }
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
