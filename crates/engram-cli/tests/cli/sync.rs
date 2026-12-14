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

/// A plain folder synced from two machines has two project ids, so two
/// stores on the server. `projects alias` on one machine makes the server
/// merge them, and from then on both machines share one memory set.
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
