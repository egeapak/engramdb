//! `engramdb serve` over real stdio: what only the binary has (argument
//! handling, a relative `--dir`, the stdio transport with
//! `DiscoverProbeFilter`). The ordering of the handshake against the startup
//! work is held open deterministically by the in-crate MCP tests instead.

use crate::helpers::{init_store, std_cmd};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};
use tempfile::TempDir;

/// The whole exchange must finish inside this (a debug binary on a shared
/// runner, cold).
const DEADLINE: Duration = Duration::from_secs(30);

/// A running `serve`, killed when dropped.
struct Server {
    child: Child,
    /// `None` once a test closed it.
    stdin: Option<ChildStdin>,
    lines: Receiver<String>,
    deadline: Instant,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    /// `engramdb serve --dir .` started in `project`, as the shipped MCP
    /// entry runs it.
    fn start(project: &std::path::Path) -> Self {
        Self::start_with(project, &[])
    }

    /// [`Self::start`] with extra environment variables.
    fn start_with(project: &std::path::Path, env: &[(&str, &str)]) -> Self {
        let mut c = std_cmd();
        c.envs(env.iter().copied());
        c.current_dir(project)
            .args(["serve", "--dir", "."])
            // Startup's model check must not try a download.
            .env("ENGRAMDB_OFFLINE", "1")
            .env("RUST_LOG", "off")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = c.spawn().expect("spawn serve");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            stdin,
            lines,
            deadline: Instant::now() + DEADLINE,
        }
    }

    /// Write `msg` and its newline in one write, as a pipe holds what a
    /// client sent while the server was not reading yet.
    fn send(&mut self, msg: &str) {
        self.stdin
            .as_mut()
            .unwrap()
            .write_all(format!("{msg}\n").as_bytes())
            .unwrap();
        self.stdin.as_mut().unwrap().flush().unwrap();
    }

    /// The next message from the server, within the deadline.
    fn recv(&mut self) -> serde_json::Value {
        let left = self.deadline.saturating_duration_since(Instant::now());
        match self.lines.recv_timeout(left) {
            Ok(line) => {
                serde_json::from_str(&line).unwrap_or_else(|e| panic!("not JSON-RPC ({e}): {line}"))
            }
            Err(RecvTimeoutError::Timeout) => panic!("serve did not answer within {DEADLINE:?}"),
            Err(RecvTimeoutError::Disconnected) => panic!("serve closed its stdout"),
        }
    }

    /// The response to request `id`, skipping notifications.
    fn response(&mut self, id: serde_json::Value) -> serde_json::Value {
        loop {
            let msg = self.recv();
            if msg.get("id") == Some(&id) {
                return msg;
            }
            assert!(
                msg.get("id").is_none(),
                "a response to another request arrived first: {msg}"
            );
        }
    }

    /// Nothing more arrives for `wait`.
    fn quiet_for(&mut self, wait: Duration) -> Option<String> {
        self.lines.recv_timeout(wait).ok()
    }
}

const INITIALIZE: &str = r#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}"#;
const INITIALIZED: &str = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
const TOOLS_LIST: &str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#;
const STATS_CALL: &str =
    r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"stats","arguments":{}}}"#;

fn project() -> TempDir {
    let dir = TempDir::new().unwrap();
    init_store(dir.path());
    dir
}

/// Handshake, list the tools, and run one tool after initialization; every
/// answer must come within the deadline.
fn handshake_and_call(s: &mut Server, init: serde_json::Value) {
    assert!(init["result"]["serverInfo"].is_object(), "{init}");
    s.send(INITIALIZED);
    s.send(TOOLS_LIST);
    let tools = s.response(serde_json::json!(1));
    let names: Vec<&str> = tools["result"]["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("no tools: {tools}"))
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(names.contains(&"query"), "{names:?}");
    s.send(STATS_CALL);
    let stats = s.response(serde_json::json!(2));
    assert!(stats["result"].is_object(), "stats failed: {stats}");
    assert_ne!(stats["result"]["isError"], true, "{stats}");
}

/// The shipped MCP entry is `serve --dir .`: a relative dir, which the
/// registry holds as a canonical absolute path (the case behind the
/// path-comparison deadlock).
#[test]
fn serve_with_a_relative_dir_answers_the_handshake() {
    let project = project();
    let mut s = Server::start(project.path());
    s.send(INITIALIZE);
    let init = s.response(serde_json::json!(0));
    handshake_and_call(&mut s, init);
}

/// A `server/discover` probe immediately followed by `initialize` (the
/// client gave up on the probe) gets no answer of its own, and the session
/// then works on the legacy lifecycle.
#[test]
fn serve_drops_an_abandoned_discover_probe() {
    let project = project();
    let mut s = Server::start(project.path());
    s.send(concat!(
        r#"{"jsonrpc":"2.0","id":"server-discover-probe-1","method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}"#
    ));
    let first = s.recv();
    assert_eq!(
        first["id"], 0,
        "the abandoned probe was answered (or answered first): {first}"
    );
    handshake_and_call(&mut s, first);
    assert_eq!(
        s.quiet_for(Duration::from_millis(300))
            .filter(|l| l.contains("server-discover-probe-1")),
        None,
        "the probe was answered late"
    );
}

// =====================================================================
// serve --listen: network mode
// =====================================================================

/// A running `serve --listen`, killed when dropped, with the addresses its
/// startup line named.
struct Listening {
    child: Child,
    urls: Vec<String>,
    // Kept so the reader threads keep draining the pipes.
    _stdout: Receiver<String>,
    stderr: Receiver<String>,
}

impl Listening {
    /// Wait for a stderr line containing `needle`, within the deadline.
    fn stderr_line(&self, needle: &str) -> String {
        let deadline = Instant::now() + DEADLINE;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.stderr.recv_timeout(left) {
                Ok(line) if line.contains(needle) => return line,
                Ok(_) => {}
                Err(_) => panic!("no stderr line containing {needle:?}"),
            }
        }
    }
}

impl Drop for Listening {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Start `serve` with `args` in `project` and wait for the startup line.
/// `env` is set on top of the isolated environment.
fn start_listening(
    project: &std::path::Path,
    args: &[&str],
    env: &[(&str, &str)],
) -> (Listening, String) {
    let mut c = std_cmd();
    c.current_dir(project)
        .args(["serve", "--dir", "."])
        .args(args)
        .env("ENGRAMDB_OFFLINE", "1")
        .env("RUST_LOG", "off")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env {
        c.env(k, v);
    }
    let mut child = c.spawn().expect("spawn serve --listen");
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let (tx, lines) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let (etx, stderr_lines) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines() {
            let Ok(line) = line else { break };
            if etx.send(line).is_err() {
                break;
            }
        }
    });
    let line = match lines.recv_timeout(DEADLINE) {
        Ok(line) => line,
        Err(_) => {
            let _ = child.kill();
            let err: Vec<String> = stderr_lines.try_iter().collect();
            panic!("serve --listen printed no startup line; stderr: {err:?}");
        }
    };
    let urls = line
        .split_whitespace()
        .filter(|w| w.starts_with("http://"))
        .map(|w| w.trim_end_matches([',', '.']).to_string())
        .collect();
    (
        Listening {
            child,
            urls,
            _stdout: lines,
            stderr: stderr_lines,
        },
        line,
    )
}

/// POST an MCP `initialize` to `url` with `host` as the `Host` header and
/// return the status line.
fn post_initialize(url: &str, host: Option<&str>) -> String {
    use std::io::Read;
    let rest = url.strip_prefix("http://").unwrap();
    let (authority, path) = rest.split_at(rest.find('/').unwrap());
    let mut stream = std::net::TcpStream::connect(authority).expect("connect");
    stream.set_read_timeout(Some(DEADLINE)).unwrap();
    let body = INITIALIZE;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n\
         Accept: application/json, text/event-stream\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        host.unwrap_or(authority),
        body.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut buf = [0u8; 64];
    let n = stream.read(&mut buf).expect("read the status line");
    String::from_utf8_lossy(&buf[..n])
        .lines()
        .next()
        .unwrap_or_default()
        .to_string()
}

#[test]
fn serve_listen_binds_the_flag_address_and_answers_mcp() {
    let project = project();
    let (s, out) = start_listening(project.path(), &["--listen", "127.0.0.1:0"], &[]);
    assert!(out.contains("no authentication"), "{out}");
    assert_eq!(s.urls.len(), 1, "{out}");
    let url = &s.urls[0];
    assert!(url.starts_with("http://127.0.0.1:"), "{url}");
    assert!(!url.contains(":0/"), "the real port is printed: {url}");
    let status = post_initialize(url, None);
    assert!(status.contains(" 200"), "{status}");
    // DNS rebinding: a foreign Host is refused.
    let status = post_initialize(url, Some("evil.example"));
    assert!(status.contains(" 403"), "{status}");
}

#[test]
fn serve_bare_listen_reads_the_environment() {
    let project = project();
    let (s, out) = start_listening(
        project.path(),
        &["--listen"],
        &[("ENGRAMDB_SERVER_LISTEN", " 127.0.0.1:0 ,")],
    );
    assert_eq!(s.urls.len(), 1, "{out}");
    assert!(s.urls[0].starts_with("http://127.0.0.1:"), "{out}");
}

#[test]
fn serve_transport_sse_is_a_deprecated_alias() {
    let project = project();
    let (s, out) = start_listening(project.path(), &["--transport", "sse", "--port", "0"], &[]);
    s.stderr_line("deprecated");
    assert!(s.urls[0].starts_with("http://127.0.0.1:"), "{out}");
}

/// An Ollama stand-in that answers every embed request after `delay`, with
/// one 384-wide vector per input.
#[cfg(unix)]
fn slow_ollama(delay: Duration) -> (String, Receiver<()>) {
    use std::io::Read;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (asked, requests) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let asked = asked.clone();
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let embed = line.contains("/api/embed");
                let mut length = 0;
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap_or(0) <= 2 {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = v.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let answer = if embed {
                    let _ = asked.send(());
                    std::thread::sleep(delay);
                    let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    let n = request["input"].as_array().unwrap().len();
                    serde_json::json!({ "embeddings": vec![vec![0.5; 384]; n] })
                } else {
                    serde_json::json!({ "models": [{ "name": "all-minilm:latest" }] })
                }
                .to_string();
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{answer}",
                    answer.len()
                );
            });
        }
    });
    (url, requests)
}

/// A `serve` that just created a memory whose embed takes `delay`, and has
/// asked the Ollama stand-in for it.
#[cfg(unix)]
fn serve_with_an_embed_running(delay: Duration) -> (TempDir, String, Server) {
    let project = project();
    std::fs::write(
        project.path().join(".engramdb/config.toml"),
        "[embeddings]\nbackend = \"ollama\"\nprovider = \"all-minilm\"\n\
         [title]\nstrategy = \"keyword\"\n",
    )
    .unwrap();
    let (url, requests) = slow_ollama(delay);
    let mut s = Server::start_with(
        project.path(),
        &[("OLLAMA_HOST", &url), ("ENGRAMDB_DAEMON_ENABLED", "false")],
    );
    s.send(INITIALIZE);
    s.response(serde_json::json!(0));
    s.send(INITIALIZED);
    s.send(
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"create","arguments":{"type":"decision","summary":"Kept","content":"Embedded slowly"}}}"#,
    );
    let created = s.response(serde_json::json!(3));
    assert!(created["result"]["isError"] != true, "{created}");
    requests.recv_timeout(DEADLINE).expect("the embed started");
    (project, url, s)
}

#[cfg(unix)]
impl Server {
    fn terminate(&self) {
        self.signal("-TERM");
    }

    fn signal(&self, signal: &str) {
        let kill = std::process::Command::new("kill")
            .args([signal, &self.child.id().to_string()])
            .status()
            .unwrap();
        assert!(kill.success());
    }

    fn wait_for_exit(&mut self) -> std::process::ExitStatus {
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            assert!(Instant::now() < self.deadline, "serve did not end");
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

/// A SIGTERM while a closed session finishes its background work ends the
/// process within the signal's limits, not the session's 10 s and more.
#[cfg(unix)]
#[test]
fn serve_hears_a_sigterm_after_stdin_closed() {
    let (_project, _url, mut s) = serve_with_an_embed_running(Duration::from_secs(60));
    s.stdin = None;
    std::thread::sleep(Duration::from_millis(500));
    assert!(s.child.try_wait().unwrap().is_none(), "still finishing");
    let signalled = Instant::now();
    s.terminate();
    let status = s.wait_for_exit();
    assert_eq!(status.code(), Some(143), "{status:?}");
    let took = signalled.elapsed();
    assert!(took < Duration::from_secs(8), "took {took:?}");
}

/// A second signal does not wait for anything.
#[cfg(unix)]
#[test]
fn serve_exits_at_once_on_a_second_signal() {
    let (_project, _url, mut s) = serve_with_an_embed_running(Duration::from_secs(60));
    s.terminate();
    std::thread::sleep(Duration::from_millis(500));
    assert!(s.child.try_wait().unwrap().is_none(), "still finishing");
    let signalled = Instant::now();
    s.terminate();
    let status = s.wait_for_exit();
    assert_eq!(status.code(), Some(143), "{status:?}");
    let took = signalled.elapsed();
    assert!(took < Duration::from_secs(3), "took {took:?}");
}

/// The other signal right after the first is one request to stop: the embed
/// still finishes. Later it is a second one.
#[cfg(unix)]
#[test]
fn serve_takes_sigint_then_sigterm_as_one_request() {
    let (_project, _url, mut s) = serve_with_an_embed_running(Duration::from_secs(60));
    s.signal("-INT");
    std::thread::sleep(Duration::from_millis(100));
    s.terminate();
    std::thread::sleep(Duration::from_millis(1500));
    assert!(s.child.try_wait().unwrap().is_none(), "the drain was cut");
    let signalled = Instant::now();
    s.terminate();
    let status = s.wait_for_exit();
    assert_eq!(status.code(), Some(143), "{status:?}");
    let took = signalled.elapsed();
    assert!(took < Duration::from_secs(2), "took {took:?}");
}

/// A SIGTERM right after `create` lets the memory's embed finish, although
/// stdin is still open: the memory keeps its vectors, and the process ends by
/// itself with the signal's exit code.
#[cfg(unix)]
#[test]
fn serve_finishes_the_embed_of_a_new_memory_when_it_is_terminated() {
    let (project, url, mut s) = serve_with_an_embed_running(Duration::from_millis(1500));

    s.terminate();
    let status = s.wait_for_exit();
    assert_eq!(status.code(), Some(143), "{status:?}");

    let doctor = crate::helpers::cmd()
        .env("ENGRAMDB_OFFLINE", "1")
        .env("OLLAMA_HOST", &url)
        .args(["--dir", project.path().to_str().unwrap(), "doctor"])
        .output()
        .unwrap();
    let doctor = String::from_utf8_lossy(&doctor.stdout).into_owned();
    assert!(
        doctor.contains("all 1 live memories have vectors"),
        "{doctor}"
    );
}
