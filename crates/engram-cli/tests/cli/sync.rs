//! Replication end to end: a `serve --listen` server and two devices, each
//! with its own data, config and registry, synced with `remote attach` and
//! `sync` (server plan §6, Phase 3.2).

use super::helpers::{isolation_env, private_tempdir};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;

/// One machine: its own data, config, registry, home and runtime dirs.
struct Machine {
    data: TempDir,
    config: TempDir,
    registry: TempDir,
    home: TempDir,
    runtime: TempDir,
    models: TempDir,
}

impl Machine {
    fn new() -> Self {
        Self {
            data: TempDir::new().unwrap(),
            config: TempDir::new().unwrap(),
            registry: TempDir::new().unwrap(),
            home: TempDir::new().unwrap(),
            runtime: private_tempdir(),
            models: TempDir::new().unwrap(),
        }
    }

    #[allow(deprecated)]
    fn cmd(&self) -> Command {
        let mut c = Command::new(assert_cmd::cargo::cargo_bin("engramdb"));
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
        // No model and no download: memories sync without vectors.
        c.env("ENGRAMDB_MODEL_CACHE_DIR", self.models.path())
            .env("ENGRAMDB_OFFLINE", "1")
            .env("RUST_LOG", "off");
        c
    }

    /// Run to completion; stdout on success, a panic with both streams on
    /// failure.
    fn run(&self, dir: &Path, args: &[&str]) -> String {
        let out = self
            .cmd()
            .arg("--dir")
            .arg(dir)
            .args(args)
            .output()
            .expect("run engramdb");
        assert!(
            out.status.success(),
            "engramdb {args:?} failed\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn json(&self, dir: &Path, args: &[&str]) -> serde_json::Value {
        let mut all = vec!["--format", "json"];
        all.extend_from_slice(args);
        let out = self.run(dir, &all);
        serde_json::from_str(out.trim()).unwrap_or_else(|e| panic!("{e}: {out}"))
    }
}

/// A checkout of the same repository on one machine: a git repository with
/// the shared remote, so every device computes the same project id.
fn checkout(m: &Machine) -> PathBuf {
    folder(m, true)
}

/// A project folder on one machine: a checkout of the shared repository
/// (`git`), or a plain folder, whose id comes from its path and so differs
/// on every machine.
fn folder(m: &Machine, with_git: bool) -> PathBuf {
    let dir = m.home.path().join("repo");
    std::fs::create_dir_all(&dir).unwrap();
    let git = |args: &[&str]| {
        let ok = Command::new("git")
            .args(args)
            .current_dir(&dir)
            .env("HOME", m.home.path())
            .output()
            .expect("git")
            .status
            .success();
        assert!(ok, "git {args:?}");
    };
    if with_git {
        git(&["init", "-q"]);
        git(&[
            "remote",
            "add",
            "origin",
            "https://example.com/team/notes.git",
        ]);
    }
    m.run(&dir, &["init", "--no-embeddings"]);
    // No model is cached and nothing is downloaded: the local backend with
    // no fallback leaves embeddings off rather than trying Ollama.
    let mut config = engramdb::types::EngramConfig::default();
    config.embeddings.backend = engramdb::types::EmbeddingBackend::Burn;
    config.title.strategy = engramdb::types::TitleStrategy::Keyword;
    config.rerank.enabled = false;
    config.nli.enabled = false;
    config.maintenance.enabled = false;
    std::fs::write(
        dir.join(".engramdb").join("config.toml"),
        toml::to_string_pretty(&config).unwrap(),
    )
    .unwrap();
    dir
}

struct Server {
    child: Child,
    url: String,
    _machine: Machine,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_server() -> Server {
    let m = Machine::new();
    let mut child = m
        .cmd()
        .current_dir(m.home.path())
        .args(["serve", "--listen", "127.0.0.1:0", "--no-maintenance"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn serve --listen");
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let line = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("serve --listen printed no startup line");
    let url = line
        .split_whitespace()
        .find(|w| w.starts_with("http://"))
        .map(|w| w.trim_end_matches([',', '.']))
        .expect("a URL in the startup line");
    // The startup line names the MCP endpoint; sync is at the origin.
    let origin = url.split("/mcp").next().unwrap().to_string();
    // Wait for readiness, so the first push meets every store opened.
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let ready = std::net::TcpStream::connect(origin.trim_start_matches("http://"))
            .ok()
            .and_then(|mut s| {
                use std::io::{Read, Write};
                let host = origin.trim_start_matches("http://");
                s.write_all(
                    format!("GET /readyz HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n")
                        .as_bytes(),
                )
                .ok()?;
                let mut buf = String::new();
                s.read_to_string(&mut buf).ok()?;
                Some(buf.starts_with("HTTP/1.1 200"))
            })
            .unwrap_or(false);
        if ready {
            break;
        }
        assert!(Instant::now() < deadline, "the server never got ready");
        std::thread::sleep(Duration::from_millis(100));
    }
    Server {
        child,
        url: origin,
        _machine: m,
    }
}

fn add(m: &Machine, dir: &Path, summary: &str) -> String {
    let v = m.json(
        dir,
        &[
            "add",
            "-t",
            "decision",
            "-s",
            summary,
            "-c",
            &format!("{summary}."),
        ],
    );
    v["message"]
        .as_str()
        .and_then(|m| m.strip_prefix("Created memory "))
        .unwrap_or_else(|| panic!("no id in {v}"))
        .trim()
        .to_string()
}

fn summary_of(m: &Machine, dir: &Path, id: &str) -> Option<String> {
    let out = m
        .cmd()
        .arg("--dir")
        .arg(dir)
        .args(["--format", "json", "get", id])
        .output()
        .unwrap();
    if !out.status.success() {
        return None;
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
    v["summary"]
        .as_str()
        .or_else(|| v["memory"]["summary"].as_str())
        .map(str::to_string)
}

fn store_totals(report: &serde_json::Value, field: &str) -> u64 {
    report["stores"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            assert!(s.get("error").is_none(), "a store failed: {s}");
            s[field].as_u64().unwrap_or(0)
        })
        .sum()
}

/// Find `cursors.json` of the project's op log on a machine.
fn cursors_files(m: &Machine) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.file_name().is_some_and(|n| n == "cursors.json")
                && p.to_string_lossy().contains("projects")
            {
                out.push(p);
            }
        }
    }
    let mut out = Vec::new();
    walk(m.data.path(), &mut out);
    out
}

#[test]
fn two_devices_converge_through_the_server_and_a_lost_cursor_rebootstraps() {
    let server = start_server();
    let a = Machine::new();
    let b = Machine::new();
    let repo_a = checkout(&a);
    let repo_b = checkout(&b);

    // A has a memory from before sync; attaching pushes it.
    let first = add(&a, &repo_a, "Written before sync was on");
    let report = a.json(&repo_a, &["remote", "attach", &server.url]);
    assert!(store_totals(&report, "pushed") >= 1, "{report}");

    // B attaches with a memory of its own: both directions in one cycle.
    let second = add(&b, &repo_b, "Written on the second laptop");
    let report = b.json(&repo_b, &["remote", "attach", &server.url]);
    assert!(store_totals(&report, "pushed") >= 1, "{report}");
    assert!(store_totals(&report, "pulled") >= 1, "{report}");
    assert_eq!(
        summary_of(&b, &repo_b, &first).as_deref(),
        Some("Written before sync was on")
    );

    // Writes after attach: an edit on B, a new memory on A.
    b.run(
        &repo_b,
        &["update", &first, "-s", "Edited on the second laptop"],
    );
    let third = add(&a, &repo_a, "Written after attaching");
    b.json(&repo_b, &["sync"]);
    a.json(&repo_a, &["sync"]);
    b.json(&repo_b, &["sync"]);
    for (m, dir) in [(&a, &repo_a), (&b, &repo_b)] {
        assert_eq!(
            summary_of(m, dir, &first).as_deref(),
            Some("Edited on the second laptop")
        );
        assert_eq!(
            summary_of(m, dir, &second).as_deref(),
            Some("Written on the second laptop")
        );
        assert_eq!(
            summary_of(m, dir, &third).as_deref(),
            Some("Written after attaching")
        );
    }

    // A's cursor goes past the server's head (as after a server restore):
    // the next sync re-bootstraps from the snapshot and keeps A's unsent
    // memory.
    for path in cursors_files(&a) {
        let mut c: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        if c.get("pulled_seq").is_some() {
            c["pulled_seq"] = serde_json::json!(999_999);
            std::fs::write(&path, c.to_string()).unwrap();
        }
    }
    let unsent = add(&a, &repo_a, "Unsent when the cursor was lost");
    let report = a.json(&repo_a, &["sync"]);
    let rebootstrapped = report["stores"]
        .as_array()
        .unwrap()
        .iter()
        .any(|s| s["rebootstrapped"] == serde_json::json!(true));
    assert!(rebootstrapped, "{report}");
    b.json(&repo_b, &["sync"]);
    assert_eq!(
        summary_of(&b, &repo_b, &unsent).as_deref(),
        Some("Unsent when the cursor was lost")
    );
    assert_eq!(
        summary_of(&a, &repo_a, &first).as_deref(),
        Some("Edited on the second laptop")
    );

    // Status names the server and no pending ops; detach keeps the data.
    let status = a.json(&repo_a, &["sync", "status"]);
    assert_eq!(status["remote"], serde_json::json!(server.url));
    assert!(status["stores"]
        .as_array()
        .unwrap()
        .iter()
        .all(|s| s["pending"] == serde_json::json!(0)));
    a.json(&repo_a, &["remote", "detach"]);
    assert_eq!(
        summary_of(&a, &repo_a, &third).as_deref(),
        Some("Written after attaching")
    );

    // An edit made while detached writes no op; attaching again still
    // sends it (the first scan of a sync run compares every file).
    a.run(&repo_a, &["update", &third, "-s", "Edited while detached"]);
    a.json(&repo_a, &["remote", "attach", &server.url]);
    b.json(&repo_b, &["sync"]);
    assert_eq!(
        summary_of(&b, &repo_b, &third).as_deref(),
        Some("Edited while detached")
    );

    // A review recorded on A reaches B's harvest ledger.
    let session = "5b0c3d7e-1f2a-4b6c-8d9e-0a1b2c3d4e5f";
    write_transcript(&a, &repo_a, session);
    a.run(
        &repo_a,
        &["harvest", "mark", session, "--note", "Nothing durable"],
    );
    a.json(&repo_a, &["sync"]);
    b.json(&repo_b, &["sync"]);
    let ledger = b.json(&repo_b, &["harvest", "ledger", "show", session]);
    assert!(ledger.to_string().contains("Nothing durable"), "{ledger}");

    // Usage events and hook calls recorded on A reach B's tables once A's
    // logs are drained (here by `gc`; the daemon or maintenance otherwise).
    let fetched = |m: &Machine, dir: &Path| {
        m.json(dir, &["stats", "--memory", &third])["fetched"]
            .as_u64()
            .unwrap()
    };
    let hook_calls = |m: &Machine, dir: &Path| {
        m.json(dir, &["stats"])["hooks"]["by_hook"]["session-start"]["calls"]
            .as_u64()
            .unwrap_or(0)
    };
    a.run(&repo_a, &["get", &third]);
    let input = serde_json::json!({
        "session_id": session,
        "cwd": repo_a,
        "hook_event_name": "SessionStart",
    });
    run_hook(&a, &repo_a, "session-start", &input);
    a.run(&repo_a, &["gc", "--confirm"]);
    let (on_a, on_b) = (fetched(&a, &repo_a), fetched(&b, &repo_b));
    assert!(on_a >= 1);
    assert_eq!(hook_calls(&b, &repo_b), 0);
    a.json(&repo_a, &["sync"]);
    b.json(&repo_b, &["sync"]);
    assert_eq!(fetched(&b, &repo_b), on_b + on_a, "usage from A");
    assert_eq!(hook_calls(&b, &repo_b), 1, "hook calls from A");
    // A's own rows coming back change nothing (inserts dedupe by id).
    a.json(&repo_a, &["sync"]);
    assert_eq!(fetched(&a, &repo_a), on_a);
    assert_eq!(hook_calls(&a, &repo_a), 1);

    // A transcript copy taken on A reaches the server with its record, and
    // B fetches it when a harvest command needs it.
    let copied = "6c1d4e8f-2a3b-4c5d-9e0f-1a2b3c4d5e6f";
    let transcript = write_transcript(&a, &repo_a, copied);
    run_hook(
        &a,
        &repo_a,
        "session-end",
        &serde_json::json!({
            "session_id": copied,
            "transcript_path": transcript,
            "cwd": repo_a,
            "hook_event_name": "SessionEnd",
            "reason": "exit",
        }),
    );
    a.json(&repo_a, &["sync"]);
    let id = report_project_key(&a.json(&repo_a, &["sync"]));
    let on_server = server
        ._machine
        .data
        .path()
        .join("projects")
        .join(id.strip_prefix("p:").unwrap())
        .join("transcripts")
        .join(format!("{copied}.jsonl.zst"));
    assert!(
        on_server.exists(),
        "the server holds no copy at {on_server:?}"
    );
    b.json(&repo_b, &["sync"]);
    let shown = b.run(&repo_b, &["harvest", "show", copied]);
    assert!(shown.contains("Where is the config?"), "{shown}");
    // A full `ledger rm` on A retracts the server's copy too.
    a.run(&repo_a, &["harvest", "ledger", "rm", copied, "--force"]);
    a.json(&repo_a, &["sync"]);
    assert!(!on_server.exists(), "the server kept a removed copy");

    // A copy taken at the end of a turn stays here until its session is
    // quiet, and then a sync sends it with no further hook.
    let turns = "7d2e5f90-3b4c-4d6e-8f01-2b3c4d5e6f70";
    let transcript = write_transcript(&a, &repo_a, turns);
    let turn_end = serde_json::json!({
        "session_id": turns,
        "transcript_path": transcript,
        "cwd": repo_a,
        "reason": "turn_end",
    });
    run_hook(&a, &repo_a, "session-end", &turn_end);
    a.json(&repo_a, &["sync"]);
    let held = on_server.with_file_name(format!("{turns}.jsonl.zst"));
    assert!(!held.exists(), "a session that may go on was announced");
    let ledger = repo_a.join(".engramdb/state/harvest_ledger.jsonl");
    let quiet: String = std::fs::read_to_string(&ledger)
        .unwrap()
        .lines()
        .map(|line| {
            let mut entry: serde_json::Value = serde_json::from_str(line).unwrap();
            if entry["session_id"] == turns && entry["archive"].is_object() {
                entry["archive"]["archived_at"] = "2026-01-01T00:00:00Z".into();
            }
            format!("{entry}\n")
        })
        .collect();
    std::fs::write(&ledger, quiet).unwrap();
    a.json(&repo_a, &["sync"]);
    assert!(
        held.exists(),
        "a quiet session's copy did not reach the server"
    );

    // Registry facts: a subscription made on A reaches B's registry, and
    // the server learns the project's name for name resolution.
    let registry_of = |m: &Machine| -> serde_json::Value {
        let path = m.registry.path().join("registry.json");
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    };
    let project_key = report_project_key(&a.json(&repo_a, &["sync"]));
    let pid = project_key.strip_prefix("p:").unwrap().to_string();
    let subscribed = |m: &Machine| {
        registry_of(m)["projects"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| e["project_id"] == serde_json::json!(pid))
            .any(|e| e["subscriptions"].as_array().is_some_and(|s| !s.is_empty()))
    };
    a.run(&repo_a, &["groups", "subscribe", "team", "--yes"]);
    a.json(&repo_a, &["sync"]);
    b.json(&repo_b, &["sync"]);
    assert!(subscribed(&b), "{}", registry_of(&b));
    assert!(
        registry_of(&b)["groups"]
            .as_array()
            .unwrap()
            .iter()
            .any(|g| g["name"] == serde_json::json!("team")),
        "{}",
        registry_of(&b)
    );
    assert!(
        subscribed(&server._machine),
        "{}",
        registry_of(&server._machine)
    );
    assert_eq!(
        registry_of(&server._machine)["labels"][&pid],
        serde_json::json!("repo")
    );
    a.run(&repo_a, &["groups", "unsubscribe", "team", "--yes"]);
    a.json(&repo_a, &["sync"]);
    b.json(&repo_b, &["sync"]);
    assert!(!subscribed(&b), "{}", registry_of(&b));

    // Both devices hold what the server holds, also right after a write
    // (the verify's own push must not read as the server moving).
    add(&a, &repo_a, "Written just before verifying");
    for (m, dir) in [(&a, &repo_a), (&b, &repo_b)] {
        let v = m.json(dir, &["sync", "verify"]);
        let stores = v["stores"].as_array().unwrap();
        assert!(!stores.is_empty(), "{v}");
        assert!(
            stores.iter().all(|s| s["same"] == serde_json::json!(true)),
            "{v}"
        );
    }

    // A third machine with no checkout replicates the project into its
    // data dir's `hosted/<id>`, and the hosted-id rule opens it there.
    let project = report_project_key(&a.json(&repo_a, &["sync"]));
    let id = project.strip_prefix("p:").unwrap().to_string();
    let c = Machine::new();
    let elsewhere = c.home.path().to_path_buf();
    c.json(&elsewhere, &["remote", "attach", "--no-sync", &server.url]);
    let report = c.json(&elsewhere, &["sync", "attach-project", &id]);
    assert!(store_totals(&report, "pulled") >= 4, "{report}");
    let hosted = c.data.path().join("hosted").join(&id);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(c.data.path().join("hosted"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o700);
    }
    assert_eq!(
        summary_of(&c, &hosted, &unsent).as_deref(),
        Some("Unsent when the cursor was lost")
    );
    let v = c.json(&elsewhere, &["sync", "verify"]);
    assert!(
        v["stores"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["store"] == serde_json::json!(project)
                && s["same"] == serde_json::json!(true)),
        "{v}"
    );
}

/// Run git in a checkout, as a user with no configuration of their own.
fn git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .current_dir(dir)
        .env("HOME", dir)
        .output()
        .expect("git");
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// SY-1: branch work on one device between two of its cycles (a commit and
/// a checkout, a stash, a cleaned and initialized-again checkout) takes
/// memory files away there. The other device keeps every memory, and a
/// deletion the user made still reaches it.
#[test]
fn branch_work_on_one_device_deletes_nothing_on_the_other() {
    let server = start_server();
    let a = Machine::new();
    let b = Machine::new();
    let repo_a = checkout(&a);
    let repo_b = checkout(&b);
    let memories_a = repo_a.join(".engramdb").join("memories");
    let memories_b = repo_b.join(".engramdb").join("memories");
    git(&repo_a, &["checkout", "-q", "-b", "main"]);
    let base = add(&a, &repo_a, "On main");
    git(&repo_a, &["add", "-A"]);
    git(&repo_a, &["commit", "-q", "-m", "init"]);
    a.json(&repo_a, &["remote", "attach", &server.url]);
    b.json(&repo_b, &["remote", "attach", &server.url]);

    // Committed on a branch and checked away before the next cycle.
    git(&repo_a, &["checkout", "-q", "-b", "feature"]);
    let kept = add(&a, &repo_a, "Only on the feature branch");
    a.json(&repo_a, &["sync"]);
    b.json(&repo_b, &["sync"]);
    assert!(has_memory_file(&memories_b, &kept));
    git(&repo_a, &["add", "-A"]);
    git(&repo_a, &["commit", "-q", "-m", "memory"]);
    git(&repo_a, &["checkout", "-q", "main"]);
    assert!(!has_memory_file(&memories_a, &kept));

    // Stashed before the next cycle.
    let stashed = add(&a, &repo_a, "Stashed");
    a.json(&repo_a, &["sync"]);
    git(&repo_a, &["stash", "-q", "-u"]);
    assert!(!has_memory_file(&memories_a, &stashed));
    let report = a.json(&repo_a, &["sync"]);
    assert_eq!(store_totals(&report, "pushed"), 0, "{report}");
    b.json(&repo_b, &["sync"]);
    for (id, summary) in [
        (&base, "On main"),
        (&kept, "Only on the feature branch"),
        (&stashed, "Stashed"),
    ] {
        assert_eq!(summary_of(&b, &repo_b, id).as_deref(), Some(summary));
    }

    // Both are live again on A once their files are back.
    git(&repo_a, &["stash", "pop", "-q"]);
    git(&repo_a, &["checkout", "-q", "feature"]);
    a.json(&repo_a, &["sync"]);
    for id in [&base, &kept, &stashed] {
        assert!(summary_of(&a, &repo_a, id).is_some());
    }

    // The checkout loses `.engramdb/` whole and is initialized again.
    let config = std::fs::read(repo_a.join(".engramdb/config.toml")).unwrap();
    std::fs::remove_dir_all(repo_a.join(".engramdb")).unwrap();
    a.run(&repo_a, &["init", "--no-embeddings"]);
    std::fs::write(repo_a.join(".engramdb/config.toml"), config).unwrap();
    let report = a.json(&repo_a, &["sync"]);
    assert_eq!(store_totals(&report, "pushed"), 0, "{report}");
    assert!(has_memory_file(&memories_a, &stashed), "not written back");
    b.json(&repo_b, &["sync"]);
    for id in [&base, &kept, &stashed] {
        assert!(has_memory_file(&memories_b, id));
    }

    // A file the user deletes is deleted on both.
    let file = std::fs::read_dir(&memories_a)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.to_string_lossy().contains(stashed.as_str()))
        .unwrap();
    std::fs::remove_file(file).unwrap();
    let report = a.json(&repo_a, &["sync"]);
    assert_eq!(store_totals(&report, "pushed"), 1, "{report}");
    b.json(&repo_b, &["sync"]);
    assert!(!has_memory_file(&memories_b, &stashed));
    assert!(has_memory_file(&memories_b, &kept));
}

/// A memory a checkout took away on one device is named there by `sync
/// status` and `doctor`, and `delete` deletes it on every device.
#[test]
fn a_memory_with_no_file_here_is_named_and_deleted_everywhere() {
    let server = start_server();
    let a = Machine::new();
    let b = Machine::new();
    let repo_a = checkout(&a);
    let repo_b = checkout(&b);
    let memories_b = repo_b.join(".engramdb").join("memories");
    git(&repo_a, &["checkout", "-q", "-b", "main"]);
    let base = add(&a, &repo_a, "On main");
    git(&repo_a, &["add", "-A"]);
    git(&repo_a, &["commit", "-q", "-m", "init"]);
    a.json(&repo_a, &["remote", "attach", &server.url]);
    b.json(&repo_b, &["remote", "attach", &server.url]);
    git(&repo_a, &["checkout", "-q", "-b", "feature"]);
    let gone = add(&a, &repo_a, "Only on the feature branch");
    // Its target is closed on the branch and on B, not in main's file.
    a.run(&repo_a, &["link", &gone, "supersedes", &base]);
    git(&repo_a, &["add", "-A"]);
    git(&repo_a, &["commit", "-q", "-m", "memory"]);
    a.json(&repo_a, &["sync"]);
    b.json(&repo_b, &["sync"]);
    let closed_on_b = || {
        let got = b.json(&repo_b, &["get", &base]);
        assert!(got.to_string().contains(base.as_str()), "{got}");
        got.to_string().contains("\"invalidated_at\":\"")
    };
    assert!(closed_on_b());
    let clean = a.run(&repo_a, &["--format", "plain", "sync", "status"]);
    assert!(!clean.contains("not in this checkout"), "{clean}");

    git(&repo_a, &["checkout", "-q", "main"]);
    a.json(&repo_a, &["sync"]);
    let line = format!("{gone} (Only on the feature branch)");
    let status = a.run(&repo_a, &["--format", "plain", "sync", "status"]);
    assert!(status.contains("1 live in sync, but not in"), "{status}");
    assert!(status.contains(&line), "{status}");
    assert!(status.contains("`engramdb delete <id>`"), "{status}");
    let status = a.json(&repo_a, &["sync", "status"]);
    let stores = status["stores"].as_array().unwrap();
    let store = stores.iter().find(|s| s["absent"] == 1).expect("a store");
    assert_eq!(store["absent_memories"][0]["id"], gone.as_str());
    let out = a
        .cmd()
        .arg("--dir")
        .arg(&repo_a)
        .args(["--format", "plain", "doctor"])
        .output()
        .unwrap();
    let doctor = String::from_utf8_lossy(&out.stdout);
    assert!(doctor.contains("Memories without a file"), "{doctor}");
    assert!(doctor.contains(&line), "{doctor}");

    // Back with its branch, also before the next sync looks.
    git(&repo_a, &["checkout", "-q", "feature"]);
    let status = a.run(&repo_a, &["--format", "plain", "sync", "status"]);
    assert!(!status.contains("not in this checkout"), "{status}");
    git(&repo_a, &["checkout", "-q", "main"]);

    // Not without an answer, and the question says what it is about.
    let out = a
        .cmd()
        .arg("--dir")
        .arg(&repo_a)
        .args(["--format", "plain", "delete", &gone])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!out.status.success());
    let asked = String::from_utf8_lossy(&out.stderr);
    assert!(asked.contains("has no file here"), "{asked}");

    a.run(&repo_a, &["delete", "--force", &gone]);
    a.json(&repo_a, &["sync"]);
    b.json(&repo_b, &["sync"]);
    assert!(!has_memory_file(&memories_b, &gone));
    assert!(has_memory_file(&memories_b, &base));
    assert!(!closed_on_b(), "the reopen was not sent");
    let status = a.run(&repo_a, &["--format", "plain", "sync", "status"]);
    assert!(!status.contains("not in this checkout"), "{status}");
}

/// A plain folder synced from two machines has two project ids, so two
/// stores on the server. `projects alias` on one machine makes the server
/// merge them, and from then on both machines share one memory set.
/// Plan D11: a handoff save pushes its store at once, and a load on
/// another device pulls it first, with no `sync` in between.
#[test]
fn a_handoff_save_pushes_and_a_load_on_another_device_pulls() {
    let server = start_server();
    let a = Machine::new();
    let b = Machine::new();
    let repo_a = checkout(&a);
    let repo_b = checkout(&b);
    a.json(&repo_a, &["remote", "attach", &server.url]);
    b.json(&repo_b, &["remote", "attach", &server.url]);

    let saved = a.json(
        &repo_a,
        &[
            "handoff",
            "save",
            "--no-predecessor",
            "--section",
            "What Was Worked On=the parser, saved on the first laptop",
        ],
    );
    assert_eq!(saved["sync"], serde_json::json!("synced"), "{saved}");
    let id = saved["id"].as_str().unwrap().to_string();

    let loaded = b.json(&repo_b, &["handoff", "load", &id[..8]]);
    assert_eq!(loaded["sync"], serde_json::json!("synced"), "{loaded}");
    assert_eq!(loaded["loaded"]["id"], serde_json::json!(id), "{loaded}");
    assert!(loaded["loaded"]["content"]
        .as_str()
        .unwrap()
        .contains("saved on the first laptop"));

    // --no-pull skips the pull: no sync line.
    let again = b.json(&repo_b, &["handoff", "load", &id[..8], "--no-pull"]);
    assert!(again.get("sync").is_none(), "{again}");
    // Nothing new on the server: the pull is a hello and nothing else.
    let same = b.json(&repo_b, &["handoff", "load", &id[..8]]);
    assert_eq!(same["sync"], serde_json::json!("synced"), "{same}");

    // A machine with no server prints no sync line at all.
    let c = Machine::new();
    let repo_c = checkout(&c);
    let local = c.json(
        &repo_c,
        &[
            "handoff",
            "save",
            "--no-predecessor",
            "--section",
            "What Was Worked On=local only",
        ],
    );
    assert!(local.get("sync").is_none(), "{local}");

    // With the server gone, a save still succeeds and says it was not sent,
    // and a load reads the local copy and says so.
    drop(server);
    let offline = a.json(
        &repo_a,
        &[
            "handoff",
            "save",
            "--no-predecessor",
            "--section",
            "What Was Worked On=saved while the server was down",
        ],
    );
    let note = offline["sync"].as_str().unwrap_or_default();
    assert!(
        note.starts_with("not synced") || note.starts_with("queued"),
        "{offline}"
    );
    let read = a.json(&repo_a, &["handoff", "load", &id]);
    let note = read["sync"].as_str().unwrap_or_default();
    assert!(note.starts_with("not synced"), "{read}");
    assert_eq!(read["loaded"]["id"], serde_json::json!(id), "{read}");
}

#[test]
fn an_alias_joins_one_folder_with_two_ids() {
    let server = start_server();
    let a = Machine::new();
    let b = Machine::new();
    let dir_a = folder(&a, false);
    let dir_b = folder(&b, false);
    let on_a = add(&a, &dir_a, "Written in the folder on the first laptop");
    let on_b = add(&b, &dir_b, "Written in the folder on the second laptop");
    let id_a = report_project_key(&a.json(&dir_a, &["remote", "attach", &server.url]))
        .strip_prefix("p:")
        .unwrap()
        .to_string();
    let id_b = report_project_key(&b.json(&dir_b, &["remote", "attach", &server.url]))
        .strip_prefix("p:")
        .unwrap()
        .to_string();
    assert_ne!(id_a, id_b);
    assert_eq!(summary_of(&b, &dir_b, &on_a), None);

    // A refused alias says why and records nothing.
    let out = b
        .cmd()
        .arg("--dir")
        .arg(&dir_b)
        .args(["projects", "alias", &id_b, &id_b])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("itself"));

    b.run(&dir_b, &["projects", "alias", &id_b, &id_a]);
    b.json(&dir_b, &["sync"]);
    b.json(&dir_b, &["sync"]);
    a.json(&dir_a, &["sync"]);
    for (m, dir) in [(&a, &dir_a), (&b, &dir_b)] {
        assert_eq!(
            summary_of(m, dir, &on_a).as_deref(),
            Some("Written in the folder on the first laptop")
        );
        assert_eq!(
            summary_of(m, dir, &on_b).as_deref(),
            Some("Written in the folder on the second laptop")
        );
    }

    // Later writes on either side reach the other.
    let later = add(&b, &dir_b, "Written on the second laptop after the alias");
    b.json(&dir_b, &["sync"]);
    a.json(&dir_a, &["sync"]);
    assert_eq!(
        summary_of(&a, &dir_a, &later).as_deref(),
        Some("Written on the second laptop after the alias")
    );
    for (m, dir) in [(&a, &dir_a), (&b, &dir_b)] {
        let v = m.json(dir, &["sync", "verify"]);
        assert!(
            v["stores"]
                .as_array()
                .unwrap()
                .iter()
                .all(|s| s["same"] == serde_json::json!(true)),
            "{v}"
        );
    }
}

/// A Claude Code transcript of one short session in `cwd`, where `harvest`
/// looks for it on machine `m`.
/// Run hook `name` on machine `m` with `input` on stdin.
fn run_hook(m: &Machine, dir: &Path, name: &str, input: &serde_json::Value) {
    let mut hook = m
        .cmd()
        .arg("--dir")
        .arg(dir)
        .args(["hook", name])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        let mut stdin = hook.stdin.take().unwrap();
        stdin.write_all(input.to_string().as_bytes()).unwrap();
    }
    assert!(hook.wait().unwrap().success());
}

/// Returns the transcript's path.
fn write_transcript(m: &Machine, cwd: &Path, session: &str) -> PathBuf {
    let encoded: String = cwd
        .to_string_lossy()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let dir = m.home.path().join(".claude").join("projects").join(encoded);
    std::fs::create_dir_all(&dir).unwrap();
    let line = |kind: &str, ts: &str, content: serde_json::Value| {
        serde_json::json!({
            "type": kind,
            "cwd": cwd.to_string_lossy(),
            "timestamp": ts,
            "message": { "role": kind, "content": content },
        })
        .to_string()
    };
    std::fs::write(
        dir.join(format!("{session}.jsonl")),
        format!(
            "{}\n{}\n",
            line(
                "user",
                "2026-12-01T10:00:00Z",
                serde_json::json!("Where is the config?")
            ),
            line(
                "assistant",
                "2026-12-01T10:00:05Z",
                serde_json::json!([{ "type": "text", "text": "In config.toml." }])
            )
        ),
    )
    .unwrap();
    dir.join(format!("{session}.jsonl"))
}

/// The project store's key in a sync report.
fn report_project_key(report: &serde_json::Value) -> String {
    report["stores"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["store"].as_str())
        .find(|k| k.starts_with("p:"))
        .unwrap_or_else(|| panic!("no project store in {report}"))
        .to_string()
}

/// Poll `f` until it is true, for at most `secs` seconds.
fn eventually(secs: u64, mut f: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    false
}

struct Daemon(Child);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn the_daemon_pushes_on_a_hint_and_pulls_at_session_start() {
    let server = start_server();
    let a = Machine::new();
    let b = Machine::new();
    let repo_a = checkout(&a);
    let repo_b = checkout(&b);
    a.json(&repo_a, &["remote", "attach", &server.url]);
    b.json(&repo_b, &["remote", "attach", &server.url]);

    // A's daemon, with a pull interval no test waits for: everything it
    // does after its first cycle comes from a hint or a session start.
    let mut cmd = a.cmd();
    cmd.env_remove("ENGRAMDB_IN_PROCESS")
        .env("ENGRAMDB_REMOTE_PULL_INTERVAL_SECS", "3600")
        .env("ENGRAMDB_REMOTE_PUSH_DEBOUNCE_MS", "100")
        .args(["daemon", "run"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let _daemon = Daemon(cmd.spawn().expect("spawn daemon run"));
    let socket = a.runtime.path().join("d.sock");
    assert!(eventually(30, || socket.exists()), "the daemon never bound");

    // A writes in its own process; the hint makes the daemon push. Hints
    // are a daemon contact, so this run is not `--in-process`.
    let out = a
        .cmd()
        .env_remove("ENGRAMDB_IN_PROCESS")
        .arg("--dir")
        .arg(&repo_a)
        .args([
            "--format",
            "json",
            "add",
            "-t",
            "decision",
            "-s",
            "Pushed by the daemon after a hint",
            "-c",
            "Pushed by the daemon after a hint.",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let from_a = v["message"]
        .as_str()
        .and_then(|m| m.strip_prefix("Created memory "))
        .unwrap()
        .trim()
        .to_string();
    assert!(
        eventually(30, || {
            b.json(&repo_b, &["sync"]);
            summary_of(&b, &repo_b, &from_a).is_some()
        }),
        "the daemon did not push A's memory"
    );

    // B writes and pushes; a session start on A makes its daemon pull.
    let from_b = add(&b, &repo_b, "Pulled by the daemon at session start");
    b.json(&repo_b, &["sync"]);
    let mut hook = a.cmd();
    hook.env_remove("ENGRAMDB_IN_PROCESS")
        .arg("--dir")
        .arg(&repo_a)
        .args(["hook", "session-start"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let mut child = hook.spawn().unwrap();
    {
        use std::io::Write;
        let input = serde_json::json!({
            "session_id": "sync-test-session",
            "cwd": repo_a,
            "hook_event_name": "SessionStart",
        });
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.to_string().as_bytes())
            .unwrap();
    }
    assert!(child.wait().unwrap().success());
    assert!(
        eventually(30, || summary_of(&a, &repo_a, &from_b).is_some()),
        "the daemon did not pull at session start"
    );
}

/// Whether a memory file for `id` is in the directory `memories`.
fn has_memory_file(memories: &Path, id: &str) -> bool {
    std::fs::read_dir(memories).is_ok_and(|entries| {
        entries
            .flatten()
            .any(|e| e.file_name().to_string_lossy().contains(id))
    })
}

/// Whether a memory file for `id` is anywhere under `root`.
fn has_memory_file_under(root: &Path, id: &str) -> bool {
    fn walk(dir: &Path, id: &str, depth: usize) -> bool {
        if depth > 8 {
            return false;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return false;
        };
        entries.flatten().any(|e| {
            let p = e.path();
            if p.is_dir() {
                walk(&p, id, depth + 1)
            } else {
                p.extension().is_some_and(|x| x == "md")
                    && e.file_name().to_string_lossy().contains(id)
            }
        })
    }
    walk(root, id, 0)
}

fn spawn_daemon(m: &Machine, pull_secs: u64) -> Daemon {
    let mut cmd = m.cmd();
    cmd.env_remove("ENGRAMDB_IN_PROCESS")
        .env("ENGRAMDB_REMOTE_PULL_INTERVAL_SECS", pull_secs.to_string())
        // No session heartbeats this daemon, and a run at a 60 s interval
        // outlasts the 15 min idle timeout: keep it for the sync loop, as a
        // connected session would.
        .env("ENGRAMDB_REMOTE_KEEP_DAEMON_FOR_SYNC", "true")
        .env("RUST_LOG", "info")
        .args(["daemon", "run"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(m.home.path().join(format!("daemon-{pull_secs}.log")))
                .unwrap(),
        );
    let d = Daemon(cmd.spawn().expect("spawn daemon run"));
    let socket = m.runtime.path().join("d.sock");
    assert!(eventually(30, || socket.exists()), "the daemon never bound");
    d
}

fn percentile_secs(sorted: &[f64], p: f64) -> f64 {
    let i = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

/// Sync latency (server plan §14, Phase 5), with real processes: a server
/// and two devices with daemons at the default push debounce.
///
/// - push: a write on A, made in its own process (which hints A's daemon),
///   until the server holds the memory file. Budget p95 ≤ 3 s.
/// - visible on B: the same write until B's checkout holds the file, with
///   no session start on B. Budget p50 ≤ interval/2 + 3 s, p95 ≤ interval
///   + 5 s.
/// - with a session start on B: from the hook until B holds the file.
///   Budget p50 ≤ 3 s.
///
/// Ignored (it takes minutes):
/// `cargo nextest run -p engram-cli --test cli --run-ignored only -E
/// 'test(sync_latency)' --no-capture`. `SYNC_LATENCY_WRITES` (default 30)
/// and `SYNC_LATENCY_INTERVAL_SECS` (default 5; the plan also asks for 60)
/// set the run.
#[test]
#[ignore = "takes minutes; run by hand for Phase 5 numbers"]
fn sync_latency() {
    let writes: usize = std::env::var("SYNC_LATENCY_WRITES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30);
    let interval: u64 = std::env::var("SYNC_LATENCY_INTERVAL_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let server = start_server();
    let a = Machine::new();
    let b = Machine::new();
    let repo_a = checkout(&a);
    let repo_b = checkout(&b);
    a.json(&repo_a, &["remote", "attach", &server.url]);
    b.json(&repo_b, &["remote", "attach", &server.url]);
    let _da = spawn_daemon(&a, 3600);
    let _db = spawn_daemon(&b, 3600);
    let server_data = server._machine.data.path().to_path_buf();
    let memories_b = repo_b.join(".engramdb").join("memories");

    let add_hinted = |summary: &str| -> String {
        let out = a
            .cmd()
            .env_remove("ENGRAMDB_IN_PROCESS")
            .arg("--dir")
            .arg(&repo_a)
            .args([
                "--format",
                "json",
                "add",
                "-t",
                "decision",
                "-s",
                summary,
                "-c",
                &format!("{summary}."),
            ])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        v["message"]
            .as_str()
            .and_then(|m| m.strip_prefix("Created memory "))
            .unwrap()
            .trim()
            .to_string()
    };
    let wait_for = |f: &dyn Fn() -> bool, limit: Duration| -> Option<Duration> {
        let t = Instant::now();
        while t.elapsed() < limit {
            if f() {
                return Some(t.elapsed());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        None
    };

    // With a session start on B: B's pull timer is far away.

    let mut at_start = Vec::new();
    for i in 0..writes.min(20) {
        let id = add_hinted(&format!("Session start probe {i}"));
        wait_for(
            &|| has_memory_file_under(&server_data, &id),
            Duration::from_secs(30),
        )
        .expect("the server never got the write");
        // The server writes the file before it numbers the op in its feed
        // (applied before numbered): give the numbering time, or the pull
        // can come between the two and find nothing.
        std::thread::sleep(Duration::from_secs(1));
        let t = Instant::now();
        let mut hook = b.cmd();
        hook.env_remove("ENGRAMDB_IN_PROCESS")
            .arg("--dir")
            .arg(&repo_b)
            .args(["hook", "session-start"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut child = hook.spawn().unwrap();
        {
            use std::io::Write;
            let input = serde_json::json!({
                "session_id": format!("latency-{i}"),
                "cwd": repo_b,
                "hook_event_name": "SessionStart",
            });
            child
                .stdin
                .take()
                .unwrap()
                .write_all(input.to_string().as_bytes())
                .unwrap();
        }
        assert!(child.wait().unwrap().success());
        if wait_for(
            &|| has_memory_file(&memories_b, &id),
            Duration::from_secs(30),
        )
        .is_none()
        {
            let log = std::fs::read_to_string(b.home.path().join("daemon-3600.log"))
                .unwrap_or_default()
                + &std::fs::read_to_string(b.runtime.path().join("daemon.log")).unwrap_or_default();
            let tail: Vec<&str> = log.lines().rev().take(40).collect();
            panic!(
                "B did not pull at session start (probe {i}); daemon log, newest first:\n{}",
                tail.join("\n")
            );
        }
        at_start.push(t.elapsed().as_secs_f64());
    }

    drop(_db);
    // The killed daemon leaves its socket file: remove it, so the wait in
    // `spawn_daemon` sees the new daemon bind.
    let _ = std::fs::remove_file(b.runtime.path().join("d.sock"));
    let _db = spawn_daemon(&b, interval);
    // Its first full cycle runs at start; let it finish before measuring.
    std::thread::sleep(Duration::from_secs(3));
    let (mut push, mut visible) = (Vec::new(), Vec::new());
    let mut seed = 7u64;
    for i in 0..writes {
        // A random phase against B's pull timer.
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        std::thread::sleep(Duration::from_millis((seed >> 33) % (interval * 1000)));
        let t = Instant::now();
        let id = add_hinted(&format!("Latency probe {i}"));
        let limit = Duration::from_secs(interval * 3 + 30);
        wait_for(&|| has_memory_file_under(&server_data, &id), limit)
            .expect("the server never got the write");
        push.push(t.elapsed().as_secs_f64());
        wait_for(&|| has_memory_file(&memories_b, &id), limit).expect("B never got the write");
        visible.push(t.elapsed().as_secs_f64());
    }

    println!(
        "push p50/p95 {:.2}/{:.2} s; visible on B p50/p95 {:.2}/{:.2} s",
        {
            let mut v = push.clone();
            v.sort_by(f64::total_cmp);
            percentile_secs(&v, 0.5)
        },
        {
            let mut v = push.clone();
            v.sort_by(f64::total_cmp);
            percentile_secs(&v, 0.95)
        },
        {
            let mut v = visible.clone();
            v.sort_by(f64::total_cmp);
            percentile_secs(&v, 0.5)
        },
        {
            let mut v = visible.clone();
            v.sort_by(f64::total_cmp);
            percentile_secs(&v, 0.95)
        },
    );

    for v in [&mut push, &mut visible, &mut at_start] {
        v.sort_by(f64::total_cmp);
    }
    let i = interval as f64;
    let rows = [
        ("push p50", percentile_secs(&push, 0.5), f64::INFINITY),
        ("push p95", percentile_secs(&push, 0.95), 3.0),
        (
            "visible on B p50",
            percentile_secs(&visible, 0.5),
            i / 2.0 + 3.0,
        ),
        ("visible on B p95", percentile_secs(&visible, 0.95), i + 5.0),
        (
            "with session start p50",
            percentile_secs(&at_start, 0.5),
            3.0,
        ),
        (
            "with session start p95",
            percentile_secs(&at_start, 0.95),
            f64::INFINITY,
        ),
    ];
    println!("sync latency: {writes} writes, pull interval {interval} s");
    let mut failed = Vec::new();
    for (name, v, bound) in rows {
        let ok = v <= bound;
        println!(
            "{name:<24} {v:>7.2} s   bound {}   {}",
            if bound.is_finite() {
                format!("≤ {bound:.1} s")
            } else {
                "-".into()
            },
            if bound.is_finite() {
                if ok {
                    "ok"
                } else {
                    "FAIL"
                }
            } else {
                ""
            }
        );
        if !ok {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "over budget: {failed:?}");
}

/// The plan's hook budget with sync on (server plan §14, Phase 5): a
/// SessionStart hook that finds no daemon starts one detached, and that
/// costs ≤ 3 ms over the same hook with sync off. Both runs find no daemon
/// and run the hook in their own process; the spawned daemon is stopped
/// between runs, outside the timing.
///
/// Ignored (a timing budget, and slow in a debug build): run it in an
/// optimized build:
/// `cargo nextest run --cargo-profile eval -p engram-cli --test cli
/// --run-ignored only -E 'test(session_start_spawn_cost)' --no-capture`.
#[cfg(unix)]
#[test]
#[ignore = "a timing budget; run by hand for Phase 5 numbers"]
fn session_start_spawn_cost() {
    const RUNS: usize = 25;
    let server = start_server();
    let m = Machine::new();
    let repo = checkout(&m);
    m.json(&repo, &["remote", "attach", &server.url]);
    let socket = m.runtime.path().join("d.sock");
    // A daemon answers on the socket; a stopped one may leave the file.
    let listening = || std::os::unix::net::UnixStream::connect(&socket).is_ok();
    let hook = |sync_on: bool, i: usize| -> f64 {
        let mut cmd = m.cmd();
        cmd.env_remove("ENGRAMDB_IN_PROCESS")
            .arg("--dir")
            .arg(&repo)
            .args(["hook", "session-start"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if !sync_on {
            // An empty value clears `[remote] url`: sync is off.
            cmd.env("ENGRAMDB_REMOTE_URL", "");
        }
        let input = serde_json::json!({
            "session_id": format!("spawn-{sync_on}-{i}"),
            "cwd": repo,
            "hook_event_name": "SessionStart",
        });
        let t = Instant::now();
        let mut child = cmd.spawn().unwrap();
        {
            use std::io::Write;
            child
                .stdin
                .take()
                .unwrap()
                .write_all(input.to_string().as_bytes())
                .unwrap();
        }
        assert!(child.wait().unwrap().success());
        t.elapsed().as_secs_f64() * 1e3
    };
    let (mut off, mut on) = (Vec::new(), Vec::new());
    // Warm the binary and the store once.
    hook(false, usize::MAX);
    for i in 0..RUNS {
        off.push(hook(false, i));
        assert!(!listening(), "a hook with sync off started a daemon");
        on.push(hook(true, i));
        assert!(eventually(30, listening), "the hook did not start a daemon");
        let out = m.cmd().args(["daemon", "stop"]).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        assert!(eventually(30, || !listening()), "the daemon did not stop");
    }
    off.sort_by(f64::total_cmp);
    on.sort_by(f64::total_cmp);
    let (p_off, p_on) = (percentile_secs(&off, 0.5), percentile_secs(&on, 0.5));
    println!(
        "session start, p50: {p_off:.1} ms sync off, {p_on:.1} ms sync on with a spawn \
         (+{:.1} ms, budget +3 ms)",
        p_on - p_off
    );
    assert!(p_on - p_off <= 3.0, "the spawn costs more than 3 ms");
}

/// Every memory file of a checkout, by name, with its bytes.
fn memory_files(repo: &Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(repo.join(".engramdb").join("memories"))
        .map(|entries| {
            entries
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".md"))
                .map(|e| {
                    (
                        e.file_name().to_string_lossy().into_owned(),
                        std::fs::read(e.path()).unwrap(),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The convergence soak (server plan §14, Phase 5): four devices make
/// random creates, edits (often of the same memory on two devices between
/// syncs) and deletes, and sync at random, so a device is often
/// disconnected for many writes; at the end every device syncs until
/// nothing moves, and every checkout holds byte-equal memory files and
/// `sync verify` finds every store equal to the server's.
///
/// Declared: compaction folds only ops older than `[sync] keep_ops_days`
/// (at least a day), so a run on the wall clock compacts nothing; the fold
/// across compactions at every cut is the property tests' job
/// (`compaction_at_any_cut_preserves_the_fold`,
/// `every_device_converges_to_the_server_state`).
///
/// Ignored (it runs for minutes): `SYNC_SOAK_SECS` (default 120; the plan
/// asks for 3600) sets its length. `cargo xtask sync-soak [secs]` runs it.
#[test]
#[ignore = "a soak; run by hand (cargo xtask sync-soak)"]
fn sync_soak() {
    let secs: u64 = std::env::var("SYNC_SOAK_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(120);
    let server = start_server();
    let devices: Vec<(Machine, PathBuf)> = (0..4)
        .map(|_| {
            let m = Machine::new();
            let repo = checkout(&m);
            m.json(&repo, &["remote", "attach", &server.url]);
            (m, repo)
        })
        .collect();
    let mut seed = 0x5eed_u64;
    let mut next = |n: u64| -> u64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    let ids_on = |repo: &Path| -> Vec<String> {
        memory_files(repo)
            .keys()
            .map(|name| {
                engramdb::storage::memory_file::extract_id_from_stem(name.trim_end_matches(".md"))
                    .to_string()
            })
            .collect()
    };
    let (mut creates, mut edits, mut deletes, mut syncs) = (0, 0, 0, 0);
    let t = Instant::now();
    let mut step = 0u64;
    while t.elapsed() < Duration::from_secs(secs) {
        step += 1;
        let (m, repo) = &devices[next(4) as usize];
        match next(100) {
            0..=34 => {
                add(m, repo, &format!("Soak memory {step}"));
                creates += 1;
            }
            35..=64 => {
                let ids = ids_on(repo);
                if !ids.is_empty() {
                    let id = &ids[next(ids.len() as u64) as usize];
                    m.run(
                        repo,
                        &["update", id, "-s", &format!("Edited at step {step}")],
                    );
                    edits += 1;
                }
            }
            65..=74 => {
                let ids = ids_on(repo);
                if !ids.is_empty() {
                    let id = &ids[next(ids.len() as u64) as usize];
                    m.run(repo, &["delete", id, "-f"]);
                    deletes += 1;
                }
            }
            _ => {
                m.json(repo, &["sync"]);
                syncs += 1;
            }
        }
    }
    // Settle: sync every device until two rounds in a row move nothing.
    let mut quiet = 0;
    let mut rounds = 0;
    while quiet < 2 {
        rounds += 1;
        assert!(rounds <= 20, "the devices never settled");
        let mut moved = 0;
        for (m, repo) in &devices {
            let r = m.json(repo, &["sync"]);
            moved += store_totals(&r, "pushed") + store_totals(&r, "pulled");
        }
        quiet = if moved == 0 { quiet + 1 } else { 0 };
    }
    let first = memory_files(&devices[0].1);
    for (i, (m, repo)) in devices.iter().enumerate() {
        let files = memory_files(repo);
        assert_eq!(
            files.keys().collect::<Vec<_>>(),
            first.keys().collect::<Vec<_>>(),
            "device {i} holds other memory files"
        );
        for (name, bytes) in &files {
            assert!(
                first[name] == *bytes,
                "device {i}: {name} differs from device 0's\n{}\n---\n{}",
                String::from_utf8_lossy(bytes),
                String::from_utf8_lossy(&first[name])
            );
        }
        let v = m.json(repo, &["sync", "verify"]);
        assert!(
            v["stores"]
                .as_array()
                .unwrap()
                .iter()
                .all(|s| s["same"] == serde_json::json!(true)),
            "device {i}: {v}"
        );
    }
    println!(
        "sync soak: {secs} s, 4 devices, {creates} creates, {edits} edits, {deletes} deletes, \
         {syncs} syncs; settled in {rounds} rounds; {} memories, byte-equal on every device",
        first.len()
    );
}
