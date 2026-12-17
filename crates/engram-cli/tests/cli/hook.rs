//! Integration tests for `engramdb hook pre-tool-use` / `session-start`.
//!
//! The hook handlers must never require ML models: the file hooks' queries
//! carry no query text (retrieval is scope_only), and UserPromptSubmit's one
//! model use — the situation classifier — falls back to keyword tables when
//! no model is available. These tests pin that down by running the hooks
//! with an empty `ENGRAMDB_MODEL_CACHE_DIR` and `ENGRAMDB_OFFLINE=1` (see
//! CLAUDE.md "Test isolation"): if a hook ever came to require an
//! embedding/NLI/reranker/T5 model, it could not load one here, and the
//! output below would change.

use crate::helpers::{add_memory_with_args, cmd, init_store};
use tempfile::TempDir;

/// An `engramdb hook ...` command pointed at `dir`, with model presence
/// pinned to "nothing available": empty model cache + offline.
fn hook_cmd(dir: &std::path::Path, args: &[&str], empty_cache: &TempDir) -> assert_cmd::Command {
    let mut c = cmd();
    c.args(["--dir", dir.to_str().unwrap(), "hook"]);
    c.args(args);
    c.env("ENGRAMDB_MODEL_CACHE_DIR", empty_cache.path());
    c.env("ENGRAMDB_OFFLINE", "1");
    c
}

/// Seed a project with one high-criticality memory scoped to src/main.rs.
/// The file is created on disk so the hook's path canonicalization works.
fn seed_project() -> TempDir {
    let project = TempDir::new().unwrap();
    let src = project.path().join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("main.rs"), "").unwrap();

    init_store(project.path());
    add_memory_with_args(
        project.path(),
        &[
            "-t",
            "hazard",
            "-s",
            "Avoid blocking calls in async",
            "-c",
            "Blocking calls in async context cause deadlocks",
            "-p",
            "src/main.rs",
            "--criticality",
            "0.9",
        ],
    );
    project
}

#[test]
fn hook_pre_tool_use_works_with_empty_model_cache_offline() {
    let project = seed_project();
    let empty_cache = TempDir::new().unwrap();

    let input = serde_json::json!({
        "tool_name": "Read",
        "tool_input": { "file_path": project.path().join("src/main.rs") }
    })
    .to_string();

    let output = hook_cmd(project.path(), &["pre-tool-use"], &empty_cache)
        .write_stdin(input)
        .output()
        .expect("failed to run hook pre-tool-use");

    assert!(
        output.status.success(),
        "hook pre-tool-use must succeed without any models: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: serde_json::Value =
        serde_json::from_str(stdout.trim()).expect("hook output must be valid JSON");
    assert_eq!(parsed["hookSpecificOutput"]["hookEventName"], "PreToolUse");
    let ctx = parsed["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .expect("additionalContext must be a string");
    assert!(ctx.contains("[EngramDB]"), "unexpected context: {ctx}");
    assert!(
        ctx.contains("Avoid blocking calls in async"),
        "path-scoped memory must surface without models: {ctx}"
    );
}

#[test]
fn hook_session_start_works_with_empty_model_cache_offline() {
    let project = seed_project();
    let empty_cache = TempDir::new().unwrap();

    let output = hook_cmd(
        project.path(),
        &["session-start", "--min-criticality", "0.7"],
        &empty_cache,
    )
    .output()
    .expect("failed to run hook session-start");

    assert!(
        output.status.success(),
        "hook session-start must succeed without any models: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: serde_json::Value =
        serde_json::from_str(stdout.trim()).expect("hook output must be valid JSON");
    assert_eq!(
        parsed["hookSpecificOutput"]["hookEventName"],
        "SessionStart"
    );
    let ctx = parsed["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .expect("additionalContext must be a string");
    assert!(
        ctx.contains("Avoid blocking calls in async"),
        "high-criticality memory must surface without models: {ctx}"
    );
    assert!(
        ctx.contains("When you finish the task"),
        "reflection nudge must be present: {ctx}"
    );
}

#[test]
fn hook_pre_tool_use_uninitialized_store_is_silent() {
    let project = TempDir::new().unwrap();
    let empty_cache = TempDir::new().unwrap();

    // No `init` — the hook must exit 0 with no output so a missing store
    // never breaks Claude Code.
    let output = hook_cmd(project.path(), &["pre-tool-use"], &empty_cache)
        .write_stdin(r#"{"tool_name":"Read","tool_input":{"file_path":"/tmp/x.rs"}}"#)
        .output()
        .expect("failed to run hook pre-tool-use");

    assert!(output.status.success());
    assert!(
        output.stdout.is_empty(),
        "uninitialized store must produce no output: {}",
        String::from_utf8_lossy(&output.stdout)
    );
}

/// §14.15 process-level robustness: every hook subcommand must exit 0 on
/// empty or garbage stdin — a hook exiting non-zero on malformed input
/// breaks the host Claude Code session, the exact contract these handlers
/// exist to protect. (session-start emits its reflection nudge even on
/// malformed stdin — by design — so only exit codes are asserted here;
/// silence is asserted separately for the handlers that require input.)
#[test]
fn hook_all_subcommands_malformed_stdin_exit_zero() {
    let project = seed_project();
    let empty_cache = TempDir::new().unwrap();

    let subcommands = [
        "pre-tool-use",
        "session-start",
        "user-prompt-submit",
        "post-tool-use",
        "session-end",
        "pre-compact",
    ];
    for sub in subcommands {
        for stdin in ["", "not json at all {{{", "42", "null"] {
            let output = hook_cmd(project.path(), &[sub], &empty_cache)
                .write_stdin(stdin)
                .output()
                .unwrap_or_else(|e| panic!("failed to run hook {sub}: {e}"));
            assert!(
                output.status.success(),
                "hook {sub} must exit 0 on stdin {stdin:?}; stderr: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            // The same event from newer hook wiring that passes a flag this
            // binary does not know: still exit 0, never clap's exit 2.
            let output = hook_cmd(project.path(), &[sub, "--bogus"], &empty_cache)
                .write_stdin(stdin)
                .output()
                .unwrap_or_else(|e| panic!("failed to run hook {sub} --bogus: {e}"));
            assert!(
                output.status.success(),
                "hook {sub} --bogus must exit 0 on stdin {stdin:?}; stderr: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}

/// The event-driven handlers (everything except session-start and
/// pre-compact, which emit static context regardless) must stay SILENT on
/// malformed stdin — garbage in, no additionalContext out.
#[test]
fn hook_event_handlers_malformed_stdin_are_silent() {
    let project = seed_project();
    let empty_cache = TempDir::new().unwrap();

    for sub in [
        "pre-tool-use",
        "user-prompt-submit",
        "post-tool-use",
        "session-end",
    ] {
        for stdin in ["", "not json at all {{{"] {
            let output = hook_cmd(project.path(), &[sub], &empty_cache)
                .write_stdin(stdin)
                .output()
                .unwrap_or_else(|e| panic!("failed to run hook {sub}: {e}"));
            assert!(
                output.stdout.is_empty(),
                "hook {sub} must emit nothing on stdin {stdin:?}: {}",
                String::from_utf8_lossy(&output.stdout)
            );
        }
    }
}

/// UserPromptSubmit with a real prompt and nothing to classify with: no
/// daemon on the (private, empty) socket, and no embedding model in the
/// cache. The situation classifier must give up quietly and the keyword
/// path must still answer — from the prompt itself, and from the agent's
/// previous message for a reply that names no topic.
#[test]
fn hook_user_prompt_submit_without_any_model_uses_keywords() {
    let project = seed_project();
    let empty_cache = TempDir::new().unwrap();
    let no_daemon = TempDir::new().unwrap();
    let transcript = project.path().join("transcript.jsonl");
    let record = serde_json::json!({
        "type": "assistant",
        "message": {"role": "assistant", "content": [
            {"type": "text", "text": "Should I remove the blocking calls in async code next?"}
        ]}
    });
    std::fs::write(&transcript, format!("{record}\n")).unwrap();

    for prompt in ["are blocking calls in async allowed?", "yes"] {
        let input = serde_json::json!({
            "session_id": format!("s-{}", prompt.len()),
            "prompt": prompt,
            "transcript_path": transcript.to_str().unwrap(),
        })
        .to_string();
        let output = hook_cmd(project.path(), &["user-prompt-submit"], &empty_cache)
            .env("ENGRAMDB_DAEMON_SOCKET", no_daemon.path().join("d.sock"))
            .write_stdin(input)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains("Avoid blocking calls in async"),
            "prompt {prompt:?} should surface the memory: {stdout}"
        );
        assert!(
            !no_daemon.path().join("d.sock").exists(),
            "the hook must never start a daemon"
        );
    }
}

/// SessionEnd housekeeping end-to-end: the session→task mapping is cleared,
/// and with `[epistemic] demote_on_session_end = true` the ended task's
/// task-scoped memories are demoted to the 14-day curve (§11.2 via §8.5.3).
#[test]
fn hook_session_end_clears_mapping_and_demotes_when_configured() {
    let project = seed_project();
    let empty_cache = TempDir::new().unwrap();

    let task_mem = add_memory_with_args(
        project.path(),
        &[
            "-t",
            "decision",
            "-s",
            "Pin rc12 for this task",
            "-c",
            "task-scoped decision body",
            "--origin-task",
            "feat-x",
            "--generality",
            "task",
        ],
    );

    // Opt in to demotion-on-session-end.
    std::fs::write(
        project.path().join(".engramdb").join("config.toml"),
        "[epistemic]\ndemote_on_session_end = true\n",
    )
    .unwrap();

    // Declare the mapping the way a session would.
    let out = cmd()
        .args([
            "--dir",
            project.path().to_str().unwrap(),
            "task",
            "current",
            "feat-x",
            "--session-id",
            "sess-end-e2e",
        ])
        .output()
        .expect("task current failed");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let output = hook_cmd(project.path(), &["session-end"], &empty_cache)
        .write_stdin(r#"{"session_id":"sess-end-e2e"}"#)
        .output()
        .expect("failed to run hook session-end");
    assert!(output.status.success());

    // Mapping cleared.
    let mapping = std::fs::read_to_string(
        project
            .path()
            .join(".engramdb")
            .join("state")
            .join("session_tasks.json"),
    )
    .unwrap_or_default();
    assert!(
        !mapping.contains("sess-end-e2e"),
        "session mapping must be cleared: {mapping}"
    );

    // Task-scoped memory demoted to the 14d exponential curve.
    let get = cmd()
        .args([
            "--dir",
            project.path().to_str().unwrap(),
            "get",
            &task_mem,
            "--format",
            "json",
        ])
        .output()
        .expect("get failed");
    assert!(get.status.success());
    let mem: serde_json::Value = serde_json::from_slice(&get.stdout).unwrap();
    let decay = &mem["decay"];
    assert_eq!(
        decay["strategy"].as_str(),
        Some("exponential"),
        "expected demotion curve, got: {decay}"
    );
}

/// A `hook` subcommand this binary does not have must exit 0, not clap's
/// exit 2.
///
/// The hook wiring (`.claude-plugin/plugin.json`, `settings.json`) is
/// installed independently of the binary, so a plugin update alone can name
/// an event an older `engramdb` never shipped. Claude Code treats a non-zero
/// hook exit as *blocking* — that skew used to reject every prompt with
/// `error: unrecognized subcommand`. This is the same §14.15 contract
/// `hook_all_subcommands_malformed_stdin_exit_zero` pins for bad stdin,
/// extended to the argv that clap rejects before dispatch is ever reached.
#[test]
fn hook_unknown_subcommand_fails_open() {
    let project = seed_project();
    let empty_cache = TempDir::new().unwrap();

    for sub in ["future-hook-event", "pre-tool-usee"] {
        let output = hook_cmd(project.path(), &[sub], &empty_cache)
            .write_stdin("{}")
            .output()
            .unwrap_or_else(|e| panic!("failed to run hook {sub}: {e}"));

        assert!(
            output.status.success(),
            "hook {sub} must exit 0; stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        // On UserPromptSubmit and SessionStart, exit-0 stdout is injected into
        // the model's context — a diagnostic written there would poison every
        // prompt. It has to go to stderr.
        assert!(
            output.stdout.is_empty(),
            "hook {sub} must write nothing to stdout, got: {}",
            String::from_utf8_lossy(&output.stdout)
        );

        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(sub) && stderr.contains(env!("CARGO_PKG_VERSION")),
            "stderr should name the hook and this binary's version, got: {stderr}"
        );
    }
}

/// A bare `engramdb hook` is the same class of failure as an unknown
/// subcommand — clap's exit 2 would block the session just as hard.
#[test]
fn hook_with_no_subcommand_fails_open() {
    let project = seed_project();
    let empty_cache = TempDir::new().unwrap();

    let output = hook_cmd(project.path(), &[], &empty_cache)
        .write_stdin("{}")
        .output()
        .expect("failed to run bare hook");

    assert!(
        output.status.success(),
        "bare `hook` must exit 0; stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("no hook event"),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The list the doctor validates against must be the real clap subcommand
/// set — if these drift, doctor starts reporting working hooks as broken.
#[test]
fn supported_hook_subcommands_matches_cli() {
    let names = engram_cli::supported_hook_subcommands();
    for expected in [
        "pre-tool-use",
        "session-start",
        "user-prompt-submit",
        "post-tool-use",
        "session-end",
        "pre-compact",
        "stop",
    ] {
        assert!(
            names.iter().any(|n| n == expected),
            "{expected} missing from {names:?}"
        );
    }
    // The `external_subcommand` catch-all has no name of its own and must not
    // leak into the list.
    assert_eq!(names.len(), 7, "unexpected hook subcommands: {names:?}");
}

/// Claude Code can give up on a hook and close its end of stdout before the
/// hook prints. `println!` panics on that write (exit 101 in debug, an abort
/// under the release profile's `panic = "abort"`); the hook must exit 0.
#[cfg(unix)]
#[test]
fn hook_with_closed_stdout_exits_zero() {
    use std::io::Write as _;
    use std::process::Stdio;

    let project = seed_project();
    let empty_cache = TempDir::new().unwrap();
    let state = TempDir::new().unwrap();
    #[allow(deprecated)]
    let bin = assert_cmd::cargo::cargo_bin("engramdb");
    let mut child = std::process::Command::new(bin)
        .args([
            "--dir",
            project.path().to_str().unwrap(),
            "hook",
            "session-start",
        ])
        .env("ENGRAMDB_REGISTRY_PATH", state.path().join("registry.json"))
        .env("ENGRAMDB_DATA_DIR", state.path().join("data"))
        .env("ENGRAMDB_CONFIG_DIR", state.path().join("config"))
        .env("ENGRAMDB_MODEL_CACHE_DIR", empty_cache.path())
        .env("ENGRAMDB_OFFLINE", "1")
        .env("ENGRAMDB_IN_PROCESS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Close the read end before the hook can write: it is still blocked on
    // stdin, which only reaches EOF below.
    drop(child.stdout.take());
    {
        let mut stdin = child.stdin.take().unwrap();
        let _ = stdin.write_all(b"{\"session_id\":\"s1\"}");
    }
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "hook must exit 0 with stdout closed: {:?}; stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A background `engramdb daemon run`, killed when dropped so a failed
/// assertion never leaves it running.
#[cfg(unix)]
struct DaemonChild(std::process::Child);

#[cfg(unix)]
impl Drop for DaemonChild {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The same environment for the daemon and the hook client: every
/// `HOOK_ENV_KEYS` value must match or the daemon refuses the hook (and the
/// client then runs it in-process, which this test must not mistake for a
/// served hook). No `ENGRAMDB_IN_PROCESS`, which would keep the hook local.
#[cfg(unix)]
fn daemon_env(c: &mut std::process::Command, socket: &std::path::Path, empty_cache: &TempDir) {
    c.env_remove("ENGRAMDB_IN_PROCESS");
    c.env("ENGRAMDB_DAEMON_SOCKET", socket);
    c.env("ENGRAMDB_MODEL_CACHE_DIR", empty_cache.path());
    c.env("ENGRAMDB_OFFLINE", "1");
}

/// `engramdb hook` offers the event to a running daemon (never spawning one)
/// and prints what the daemon answered: the same document the in-process
/// run prints, and the daemon, not this process, records the call.
#[cfg(unix)]
#[test]
fn a_hook_is_served_by_a_running_daemon() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let project = seed_project();
    let empty_cache = TempDir::new().unwrap();
    let sock_dir = crate::helpers::private_tempdir();
    let socket = sock_dir.path().join("d.sock");

    // The in-process answer first, the reference.
    let local = hook_cmd(
        project.path(),
        &["session-start", "--min-criticality", "0.7"],
        &empty_cache,
    )
    .write_stdin(r#"{"session_id":"local"}"#)
    .output()
    .unwrap();
    assert!(local.status.success(), "{local:?}");

    let mut daemon = crate::helpers::std_cmd();
    daemon_env(&mut daemon, &socket, &empty_cache);
    daemon
        .args(["daemon", "run", "--socket", socket.to_str().unwrap()])
        .args(["--idle-timeout", "120"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let _daemon = DaemonChild(daemon.spawn().expect("spawn the daemon"));

    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let mut status = crate::helpers::std_cmd();
        daemon_env(&mut status, &socket, &empty_cache);
        let out = status
            .args(["daemon", "status", "--format", "json"])
            .args(["--socket", socket.to_str().unwrap()])
            .output()
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_default();
        if json["running"] != false && json["pid"].is_number() {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the daemon never answered: {json}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    let mut hook = crate::helpers::std_cmd();
    daemon_env(&mut hook, &socket, &empty_cache);
    let served = hook
        .args(["--dir", project.path().to_str().unwrap()])
        .args(["hook", "session-start", "--min-criticality", "0.7"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            use std::io::Write;
            child
                .stdin
                .take()
                .unwrap()
                .write_all(br#"{"session_id":"local"}"#)?;
            child.wait_with_output()
        })
        .unwrap();
    assert!(served.status.success(), "{served:?}");
    assert_eq!(
        String::from_utf8_lossy(&served.stdout),
        String::from_utf8_lossy(&local.stdout),
        "the daemon's answer differs from the in-process one"
    );

    // Proof the daemon ran it: each path records the call under its own
    // name, `in_process` or `daemon`. The daemon buffers its events and
    // flushes them on shutdown (and it may drain this process's JSONL line
    // into the table meanwhile, so the file alone proves nothing); `stats`
    // reads the table and any undrained lines together.
    let mut stop = crate::helpers::std_cmd();
    daemon_env(&mut stop, &socket, &empty_cache);
    let stopped = stop
        .args(["daemon", "stop", "--socket", socket.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(stopped.status.success(), "{stopped:?}");
    let deadline = Instant::now() + Duration::from_secs(30);
    let by_path = loop {
        let out = crate::helpers::std_cmd()
            .args(["--dir", project.path().to_str().unwrap(), "--json", "stats"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let by_path = find_by_path(&json, "session-start").unwrap_or_default();
        let calls = |p: &str| by_path.get(p).and_then(|v| v["calls"].as_u64());
        if calls("daemon").is_some() || Instant::now() >= deadline {
            break by_path;
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    let calls = |p: &str| by_path.get(p).and_then(|v| v["calls"].as_u64());
    assert_eq!(
        (calls("in_process"), calls("daemon")),
        (Some(1), Some(1)),
        "the reference ran in-process and the second call in the daemon: {by_path:?}"
    );
}

/// The `by_path` object of the hook named `hook` anywhere in a `stats`
/// document.
fn find_by_path(
    v: &serde_json::Value,
    hook: &str,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    match v {
        serde_json::Value::Object(map) => {
            if let Some(found) = map
                .get(hook)
                .and_then(|h| h.get("by_path"))
                .and_then(|b| b.as_object())
            {
                return Some(found.clone());
            }
            map.values().find_map(|c| find_by_path(c, hook))
        }
        serde_json::Value::Array(items) => items.iter().find_map(|c| find_by_path(c, hook)),
        _ => None,
    }
}
