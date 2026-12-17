//! Memory-footprint bench: does the daemon (and the MCP store path) give
//! memory back when projects are opened and then closed?
//!
//! This is not a Criterion bench. Criterion measures time; the question here
//! is resident memory (RSS) over a long-lived process, so this binary samples
//! RSS at fixed points of each scenario and prints a table.
//!
//! ```text
//! cargo bench --bench memory_footprint                # every scenario
//! cargo bench --bench memory_footprint -- open_close  # scenarios whose name contains "open_close"
//! cargo bench --bench memory_footprint -- --check     # exit 1 if a scenario fails its bound
//! ```
//!
//! Each daemon scenario runs a **fresh daemon in a child process** (this same
//! binary, re-executed with `ENGRAMDB_MEMBENCH_SOCKET` set) and reads that
//! child's RSS, so the numbers are the daemon's alone — the client half of
//! the bench lives in the parent and is not counted. The `mcp_*` scenario
//! measures the parent itself, because the MCP server opens stores in its
//! own process.
//!
//! Every run points `ENGRAMDB_DATA_DIR` / `ENGRAMDB_CONFIG_DIR` at a temp dir,
//! so the daemon's metrics snapshots and the bench projects never touch the
//! real user data. The model cache is the real one (the bench needs the
//! staged model); when the default embedding model is not available the
//! daemon scenarios are skipped with a message.
//!
//! Scenarios:
//!
//! - `daemon_request_churn` — one project, many small (query-sized) embed
//!   requests. RSS must plateau after warm-up; growth here is a true leak.
//! - `daemon_batch_shapes` — embed requests of growing shape, up to one
//!   memory with many 256-token chunks. Shows how much memory the engine
//!   keeps after the largest request it has served.
//! - `daemon_same_config_projects` — several projects that share the default
//!   model selection. They must share every model: no growth per project.
//! - `daemon_shared_models` — two projects that differ only in their title
//!   strategy (T5 vs keyword). The second must reuse the first's embedding
//!   pool instead of loading its own.
//! - `daemon_pool_grouping` — projects asking for embedding pools of 1, 2 and
//!   3 sessions. They must share one pool of 4 (the largest request, rounded
//!   up to a power of two), and the pool must shrink back to 2 when the
//!   size-3 project closes.
//! - `daemon_open_close` — several projects with *different* model
//!   selections are opened, used, and closed, in cycles. After a close, RSS
//!   must return near the level before the first open.
//! - `mcp_store_open_close` — the MCP server's per-call *store* path (no
//!   model is involved; models are the daemon's): open a project
//!   store, write, query, drop. Cycles over several projects must plateau.

use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Arc;
use std::time::{Duration, Instant};

use engramdb::daemon::{remote_providers, DaemonHandle, ModelSelection};
use engramdb::embeddings::EmbeddingProvider;
use engramdb::types::EngramConfig;

/// Env var that turns this binary into the daemon child.
const ROLE_SOCKET_ENV: &str = "ENGRAMDB_MEMBENCH_SOCKET";

/// The daemon child's bundle window: a bundle nobody used or leased for this
/// long is unloaded. Production uses the daemon's idle timeout (15 minutes by
/// default); the bench shortens it so a "close" is observable in seconds.
const BUNDLE_WINDOW: Duration = Duration::from_secs(3);

/// Longest wait for the daemon to unload every bundle after a close. Far
/// above the window: on a loaded machine the last request ends late, and the
/// window starts only then.
const CLOSE_DEADLINE: Duration = Duration::from_secs(60);

/// Open/close cycles in `daemon_open_close`. Enough that a per-cycle leak
/// adds up to more than the bound.
const OPEN_CLOSE_CYCLES: usize = 8;

/// How long to let the allocator and the daemon settle before a sample.
const SETTLE: Duration = Duration::from_millis(750);

// ---------------------------------------------------------------------------
// RSS sampling
// ---------------------------------------------------------------------------

/// Resident set size of `pid`, in MiB.
fn rss_mib(pid: u32) -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string(format!("/proc/{pid}/status")) {
            if let Some(kib) = status
                .lines()
                .find_map(|l| l.strip_prefix("VmRSS:"))
                .and_then(|v| v.split_whitespace().next())
                .and_then(|v| v.parse::<f64>().ok())
            {
                return kib / 1024.0;
            }
        }
    }
    // macOS (and a Linux without /proc): `ps` reports RSS in KiB.
    let out = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .expect("run ps");
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<f64>()
        .map(|kib| kib / 1024.0)
        .unwrap_or(f64::NAN)
}

/// Anonymous (heap) part of the RSS of `pid`, in MiB — Linux only.
///
/// RSS also counts file-backed pages: the code of every shared library the
/// process has touched. Code pages first touched by a model load (tens of MiB
/// with ONNX Runtime in 0.9 and earlier) stay mapped for the life of the process — that is not memory a
/// close can or should give back. The anonymous part is what the process
/// allocated, so it is the number that shows a leak or a retained arena.
fn heap_mib(pid: u32) -> Option<f64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix("RssAnon:"))
        .and_then(|v| v.split_whitespace().next())
        .and_then(|v| v.parse::<f64>().ok())
        .map(|kib| kib / 1024.0)
}

/// One labelled RSS sample.
struct Sample {
    label: String,
    mib: f64,
    heap: Option<f64>,
}

/// The samples of one scenario, plus its verdict.
struct Report {
    name: &'static str,
    samples: Vec<Sample>,
    /// `Some((passed, explanation))` when the scenario has a bound.
    verdict: Option<(bool, String)>,
    /// Extra lines printed under the table (the daemon's loaded models).
    notes: Vec<String>,
}

impl Report {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            samples: Vec::new(),
            verdict: None,
            notes: Vec::new(),
        }
    }

    async fn sample(&mut self, pid: u32, label: impl Into<String>) -> f64 {
        tokio::time::sleep(SETTLE).await;
        let mib = rss_mib(pid);
        let heap = heap_mib(pid);
        let label = label.into();
        let heap_note = heap.map_or(String::new(), |h| format!(" (heap {h:.1})"));
        eprintln!("  [{}] {label:<44} {mib:>9.1} MiB{heap_note}", self.name);
        self.samples.push(Sample { label, mib, heap });
        mib
    }

    fn print(&self) {
        println!("\n## {}\n", self.name);
        println!("| step | RSS (MiB) | heap (MiB) |");
        println!("|---|---:|---:|");
        for s in &self.samples {
            let heap = s.heap.map_or("n/a".to_string(), |h| format!("{h:.1}"));
            println!("| {} | {:.1} | {heap} |", s.label, s.mib);
        }
        for note in &self.notes {
            println!("\n{note}");
        }
        if let Some((ok, why)) = &self.verdict {
            println!("\n{}: {why}", if *ok { "PASS" } else { "FAIL" });
        }
    }
}

// ---------------------------------------------------------------------------
// Test data
// ---------------------------------------------------------------------------

const WORDS: &[&str] = &[
    "memory",
    "daemon",
    "project",
    "embedding",
    "session",
    "retrieval",
    "scope",
    "vector",
    "index",
    "query",
    "storage",
    "config",
    "hook",
    "model",
    "runtime",
    "allocator",
    "release",
    "cache",
    "bundle",
    "socket",
    "request",
    "worktree",
    "registry",
    "decay",
    "challenge",
];

/// A deterministic text of about `words` words (~1.2 tokens per word).
fn text(seed: usize, words: usize) -> String {
    (0..words)
        .map(|i| WORDS[(seed * 31 + i * 7) % WORDS.len()])
        .collect::<Vec<_>>()
        .join(" ")
}

fn texts(seed: usize, count: usize, words: usize) -> Vec<String> {
    (0..count).map(|i| text(seed + i, words)).collect()
}

/// A project config: the default model selection with the heavy optional
/// models off (NLI and the reranker are not staged by default) and keyword
/// titles, so the only model is the embedding model.
/// [`project_config`] with T5 titles: the T5 model on top of the embedding
/// model.
fn t5_project_config(pool_size: Option<usize>) -> EngramConfig {
    let mut c = project_config(pool_size);
    c.title.strategy = engramdb::title::TitleStrategy::T5;
    c
}

/// The shared pool size the daemon loads for a largest request of
/// `requested` sessions: the next power of two, capped at this machine's
/// cores (mirrors `ops::provider_cache::pool_class`).
fn shared_pool(requested: usize) -> usize {
    requested
        .next_power_of_two()
        .min(engramdb::types::config::available_cores().max(1))
}

fn project_config(pool_size: Option<usize>) -> EngramConfig {
    let mut c = EngramConfig::default();
    c.nli.enabled = false;
    c.rerank.enabled = false;
    c.title.strategy = engramdb::title::TitleStrategy::Keyword;
    c.embeddings.pool_size = pool_size;
    c
}

// ---------------------------------------------------------------------------
// Daemon child process
// ---------------------------------------------------------------------------

/// The daemon role: serve on the socket until the parent sends `Shutdown`.
fn run_daemon_role(socket: PathBuf) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("daemon runtime");
    rt.block_on(async {
        let options = engramdb::daemon::server::DaemonOptions {
            idle_timeout: Duration::from_secs(3600),
            bundle_idle_timeout: BUNDLE_WINDOW,
            sync_loop: false,
        };
        engramdb::daemon::server::run_daemon_with(socket, options)
            .await
            .expect("daemon run");
    });
}

/// A daemon child for one scenario. Shut down and reaped on drop.
struct DaemonChild {
    child: Child,
    socket: PathBuf,
    // Keeps the private socket folder alive for the child's lifetime.
    _dir: tempfile::TempDir,
}

impl DaemonChild {
    async fn start() -> Self {
        let dir = tempfile::TempDir::new().expect("socket dir");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700))
                .expect("chmod socket dir");
        }
        let socket = dir.path().join("membench.sock");
        let child = Command::new(std::env::current_exe().expect("current exe"))
            .env(ROLE_SOCKET_ENV, &socket)
            .spawn()
            .expect("spawn daemon child");
        let deadline = Instant::now() + Duration::from_secs(20);
        while tokio::net::UnixStream::connect(&socket).await.is_err() {
            assert!(Instant::now() < deadline, "daemon child did not bind");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Self {
            child,
            socket,
            _dir: dir,
        }
    }

    fn pid(&self) -> u32 {
        self.child.id()
    }

    /// The daemon's loaded models, as `Status` reports them.
    async fn model_ids(&self) -> Vec<String> {
        engramdb::daemon::query_status(&self.socket)
            .await
            .expect("daemon status")
            .expect("daemon running")
            .model_ids
    }

    /// Wait until the daemon's embedding pool has `sessions` sessions,
    /// running `keep_alive` between polls (to hold other projects' leases).
    /// Returns whether it got there before `deadline`: a daemon that has no
    /// shared pools never does, and the scenario reports that as a failure
    /// instead of hanging.
    async fn wait_for_embedding_pool<F, Fut>(
        &self,
        sessions: usize,
        deadline: Duration,
        mut keep_alive: F,
    ) -> bool
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        let suffix = format!(" x{sessions}");
        let start = Instant::now();
        loop {
            let ids = self.model_ids().await;
            if ids
                .iter()
                .any(|id| id.starts_with("embed=") && id.ends_with(&suffix))
            {
                return true;
            }
            if start.elapsed() >= deadline {
                return false;
            }
            keep_alive().await;
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    /// Wait until the daemon reports no loaded bundle — every project is
    /// closed and unloaded — and return how long that took. Sampling on a
    /// fixed delay instead measured a bundle that was still due to go
    /// whenever the machine was busy. Panics past [`CLOSE_DEADLINE`]: a
    /// bundle that is never unloaded is the defect this bench exists for.
    async fn wait_until_unloaded(&self) -> Duration {
        let start = Instant::now();
        loop {
            let status = engramdb::daemon::query_status(&self.socket)
                .await
                .expect("daemon status")
                .expect("daemon running");
            if status.bundles_loaded == 0 {
                return start.elapsed();
            }
            assert!(
                start.elapsed() < CLOSE_DEADLINE,
                "{} bundle(s) still loaded {CLOSE_DEADLINE:?} after the projects closed",
                status.bundles_loaded
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Open a "project" against this daemon: what an MCP session does on its
    /// first model-backed tool call (a `Meta` that loads the bundle).
    async fn open_project(&self, config: &EngramConfig) -> Arc<dyn EmbeddingProvider> {
        let handle = DaemonHandle::connect_or_spawn(self.socket.clone(), None)
            .await
            .expect("daemon reachable");
        let providers = remote_providers(handle, ModelSelection::from_config(config, None), config)
            .await
            .expect("daemon has an embedding model");
        providers.embedding.expect("embedding provider")
    }
}

impl Drop for DaemonChild {
    fn drop(&mut self) {
        let socket = self.socket.clone();
        // Best effort: a graceful shutdown, then make sure the child is gone.
        let _ = std::thread::spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .ok()
                .map(|rt| rt.block_on(engramdb::daemon::request_shutdown(&socket)))
        })
        .join();
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

async fn embed(provider: &Arc<dyn EmbeddingProvider>, batch: &[String]) {
    let refs: Vec<&str> = batch.iter().map(String::as_str).collect();
    provider.embed_batch(&refs).await.expect("embed");
}

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

/// Allowed RSS growth over a reference point before a bound fails, in MiB.
const TOLERANCE_MIB: f64 = 64.0;

/// Resident code first touched by a model load, for platforms where the heap
/// cannot be measured on its own. Sized for the ONNX Runtime library used
/// in 0.9 and earlier (~78 MiB of file-backed RSS on Linux x86-64); the local
/// engine's own code is far smaller.
const RUNTIME_CODE_ALLOWANCE_MIB: f64 = 128.0;

async fn daemon_request_churn() -> Report {
    let mut r = Report::new("daemon_request_churn");
    let d = DaemonChild::start().await;
    r.sample(d.pid(), "daemon started, nothing loaded").await;
    let p = d.open_project(&project_config(None)).await;
    embed(&p, &texts(0, 1, 12)).await;
    r.sample(d.pid(), "project opened (model loaded)").await;

    // Warm-up: let every pool session see the request shapes once.
    for i in 0..200 {
        embed(&p, &texts(i, 1 + i % 4, 8 + i % 24)).await;
    }
    let warm = r.sample(d.pid(), "after 200 warm-up requests").await;
    let mut last = warm;
    // Time the requests alone (not the samples' settle sleeps), so a change
    // that trades speed for memory shows here too.
    let mut busy = Duration::ZERO;
    for round in 1..=5 {
        let started = Instant::now();
        for i in 0..400 {
            embed(&p, &texts(round * 1000 + i, 1 + i % 4, 8 + i % 24)).await;
        }
        busy += started.elapsed();
        last = r
            .sample(d.pid(), format!("after {} more requests", round * 400))
            .await;
    }
    let growth = last - warm;
    r.verdict = Some((
        growth <= TOLERANCE_MIB,
        format!(
            "{growth:+.1} MiB over 2000 requests after warm-up (bound {TOLERANCE_MIB} MiB); \
             {:.2} ms per request",
            busy.as_secs_f64() * 1000.0 / 2000.0
        ),
    ));
    r
}

async fn daemon_batch_shapes() -> Report {
    let mut r = Report::new("daemon_batch_shapes");
    let d = DaemonChild::start().await;
    r.sample(d.pid(), "daemon started, nothing loaded").await;
    let p = d.open_project(&project_config(None)).await;
    embed(&p, &texts(0, 1, 12)).await;
    let opened = r.sample(d.pid(), "project opened (model loaded)").await;

    // (count, words): a query; a small memory; the engine's EMBED_BATCH_CHUNK
    // of full-window chunks; one large memory whose chunks go in one request.
    let shapes = [(1, 12), (8, 60), (32, 120), (64, 220), (256, 220)];
    let mut after_shape = Vec::new();
    for (count, words) in shapes {
        // Send the shape several times so every pool session serves it.
        for i in 0..8 {
            embed(&p, &texts(i * 7, count, words)).await;
        }
        let mib = r
            .sample(
                d.pid(),
                format!("after 8 × batch of {count} × ~{words} words"),
            )
            .await;
        after_shape.push(mib);
    }
    for i in 0..300 {
        embed(&p, &texts(i, 1, 12)).await;
    }
    // The project is still open here: this is what a long-lived session pays
    // for the largest request it ever made.
    let open = r
        .sample(d.pid(), "after 300 small requests (still open)")
        .await;
    let waited = d.wait_until_unloaded().await;
    r.sample(
        d.pid(),
        format!(
            "project closed, unloaded after {:.1} s",
            waited.as_secs_f64()
        ),
    )
    .await;
    // Once a request fills whole runs of full-window texts, a bigger request
    // must cost nothing more: the 256-text request may not raise memory
    // over the 64-text one. Before the per-run cap, every request size set
    // a new, higher ceiling for every session of the pool.
    let n = after_shape.len();
    let growth = after_shape[n - 1] - after_shape[n - 2];
    r.verdict = Some((
        growth <= TOLERANCE_MIB,
        format!(
            "{growth:+.1} MiB from the 64-text to the 256-text request (bound {TOLERANCE_MIB} MiB); \
             an open project holds {:+.1} MiB over its first load",
            open - opened
        ),
    ));
    r
}

async fn daemon_shared_models() -> Report {
    let mut r = Report::new("daemon_shared_models");
    let d = DaemonChild::start().await;
    r.sample(d.pid(), "daemon started, nothing loaded").await;
    let t5 = d.open_project(&t5_project_config(None)).await;
    embed(&t5, &texts(1, 8, 60)).await;
    let first = r
        .sample(d.pid(), "project A opened (embedding + T5 titles)")
        .await;
    let keyword = d.open_project(&project_config(None)).await;
    embed(&keyword, &texts(2, 8, 60)).await;
    let second = r
        .sample(d.pid(), "project B opened (embedding, keyword titles)")
        .await;
    r.notes
        .push(format!("Loaded models: {}", d.model_ids().await.join(", ")));
    // B selects nothing A did not: with per-model sharing it costs nothing.
    // With one bundle per selection it loaded a second embedding pool.
    let added = second - first;
    r.verdict = Some((
        added <= TOLERANCE_MIB,
        format!(
            "{added:+.1} MiB for project B, whose only model A already loaded (bound {TOLERANCE_MIB} MiB)"
        ),
    ));
    r
}

async fn daemon_pool_grouping() -> Report {
    const DEADLINE: Duration = Duration::from_secs(20);
    let mut r = Report::new("daemon_pool_grouping");
    let d = DaemonChild::start().await;
    r.sample(d.pid(), "daemon started, nothing loaded").await;

    let p1 = d.open_project(&project_config(Some(1))).await;
    embed(&p1, &texts(1, 8, 60)).await;
    r.sample(d.pid(), "project asking for 1 session").await;

    let p2 = d.open_project(&project_config(Some(2))).await;
    embed(&p2, &texts(2, 8, 60)).await;
    let grew_to_2 = d
        .wait_for_embedding_pool(shared_pool(2), DEADLINE, || async {
            embed(&p2, &texts(3, 1, 12)).await
        })
        .await;
    for i in 0..4 {
        embed(&p2, &texts(10 + i, 8, 60)).await;
    }
    let with_two = r
        .sample(
            d.pid(),
            format!("+ project asking for 2 (pool of {})", shared_pool(2)),
        )
        .await;

    let p3 = d.open_project(&project_config(Some(3))).await;
    embed(&p3, &texts(4, 8, 60)).await;
    let grew_to_4 = d
        .wait_for_embedding_pool(shared_pool(3), DEADLINE, || async {
            embed(&p3, &texts(5, 1, 12)).await
        })
        .await;
    for i in 0..8 {
        embed(&p3, &texts(20 + i, 8, 60)).await;
    }
    r.sample(
        d.pid(),
        format!("+ project asking for 3 (pool of {})", shared_pool(3)),
    )
    .await;
    r.notes.push(format!(
        "Loaded models with 3 projects open: {}",
        d.model_ids().await.join(", ")
    ));

    // Close the size-3 project; keep the other two leased with requests.
    drop(p3);
    let shrank_to_2 = d
        .wait_for_embedding_pool(shared_pool(2), DEADLINE, || async {
            embed(&p1, &texts(6, 1, 12)).await;
            embed(&p2, &texts(7, 1, 12)).await;
        })
        .await;
    let after_close = r
        .sample(
            d.pid(),
            format!("size-3 project closed (pool of {})", shared_pool(2)),
        )
        .await;
    r.notes.push(format!(
        "Loaded models after the close: {}",
        d.model_ids().await.join(", ")
    ));

    let back = after_close - with_two;
    r.verdict = Some((
        grew_to_2 && grew_to_4 && shrank_to_2 && back <= TOLERANCE_MIB,
        format!(
            "one shared pool grew to {}: {grew_to_2}, to {}: {grew_to_4}, shrank back to {}: \
             {shrank_to_2}; after the close {back:+.1} MiB against that smaller pool \
             (bound {TOLERANCE_MIB} MiB)",
            shared_pool(2),
            shared_pool(3),
            shared_pool(2),
        ),
    ));
    r
}

async fn daemon_same_config_projects() -> Report {
    let mut r = Report::new("daemon_same_config_projects");
    let d = DaemonChild::start().await;
    r.sample(d.pid(), "daemon started, nothing loaded").await;
    let first = d.open_project(&project_config(None)).await;
    embed(&first, &texts(0, 1, 12)).await;
    let one = r.sample(d.pid(), "1 project opened").await;
    let mut providers = vec![first];
    for n in 2..=8 {
        let p = d.open_project(&project_config(None)).await;
        embed(&p, &texts(n, 4, 20)).await;
        providers.push(p);
    }
    let eight = r.sample(d.pid(), "8 projects opened (same config)").await;
    let growth = eight - one;
    r.verdict = Some((
        growth <= TOLERANCE_MIB,
        format!(
            "{growth:+.1} MiB for 7 more projects sharing one config (bound {TOLERANCE_MIB} MiB)"
        ),
    ));
    r
}

async fn daemon_open_close() -> Report {
    let mut r = Report::new("daemon_open_close");
    let d = DaemonChild::start().await;
    r.sample(d.pid(), "daemon started, nothing loaded").await;
    // Three projects whose configs differ in a model-affecting field
    // (`[embeddings].pool_size`). They share one embedding pool, at the
    // largest request rounded up to a power of two.
    let configs = [
        project_config(Some(1)),
        project_config(Some(2)),
        project_config(Some(3)),
    ];
    let mut closed = Vec::new();
    for cycle in 1..=OPEN_CLOSE_CYCLES {
        {
            let mut open = Vec::new();
            for c in &configs {
                let p = d.open_project(c).await;
                embed(&p, &texts(cycle, 16, 60)).await;
                open.push(p);
            }
            // The shared pool grows to 4 in the background; sample it at
            // its full size, with every session having served a request.
            // (A daemon without shared pools never reports one; give up
            // after a few seconds rather than stall every cycle.)
            let last = open.last().expect("three projects");
            d.wait_for_embedding_pool(shared_pool(3), Duration::from_secs(10), || async {
                embed(last, &texts(cycle, 1, 12)).await
            })
            .await;
            for i in 0..8 {
                embed(last, &texts(cycle * 100 + i, 16, 60)).await;
            }
            r.sample(d.pid(), format!("cycle {cycle}: 3 projects opened"))
                .await;
            // A session that ends sends nothing: it stops renewing its
            // leases, and the daemon unloads its models one window later.
        }
        let waited = d.wait_until_unloaded().await;
        r.sample(
            d.pid(),
            format!(
                "cycle {cycle}: projects closed, unloaded after {:.1} s",
                waited.as_secs_f64()
            ),
        )
        .await;
        closed.push(r.samples.len() - 1);
    }
    r.verdict = Some(open_close_verdict(&r, &closed));
    r
}

/// Bounds for an open/close scenario.
///
/// 1. Closing must not ratchet: the level after the last close is within
///    [`TOLERANCE_MIB`] of the level after the first close.
/// 2. A close must return to the initial level. Measured on the heap (the
///    anonymous RSS) where the OS reports it: the first open touches the
///    model code, and its code pages stay resident for the life of the
///    process — that is not memory a close can return. Where only the total
///    RSS is known, [`RUNTIME_CODE_ALLOWANCE_MIB`] covers those pages.
fn open_close_verdict(r: &Report, closed: &[usize]) -> (bool, String) {
    let initial = &r.samples[0];
    let first = &r.samples[closed[0]];
    let last = &r.samples[*closed.last().expect("at least one cycle")];
    let ratchet = last.mib - first.mib;
    let (held, bound, what) = match (initial.heap, last.heap) {
        (Some(i), Some(l)) => (l - i, TOLERANCE_MIB, "heap"),
        _ => (
            last.mib - initial.mib,
            TOLERANCE_MIB + RUNTIME_CODE_ALLOWANCE_MIB,
            "RSS",
        ),
    };
    (
        ratchet <= TOLERANCE_MIB && held <= bound,
        format!(
            "after the last close: {held:+.1} MiB {what} above the initial level (bound {bound} MiB); \
             {ratchet:+.1} MiB RSS above the first close (bound {TOLERANCE_MIB} MiB)"
        ),
    )
}

async fn mcp_store_open_close() -> Report {
    use engramdb::storage::{InMemoryRegistry, MemoryStore};
    use engramdb::types::{Memory, MemoryType, Provenance};

    let mut r = Report::new("mcp_store_open_close");
    let pid = std::process::id();
    let root = tempfile::TempDir::new().expect("projects dir");
    let registry = InMemoryRegistry::new();
    let projects: Vec<PathBuf> = (0..6)
        .map(|i| {
            let p = root.path().join(format!("project-{i}"));
            std::fs::create_dir_all(&p).expect("project dir");
            p
        })
        .collect();

    async fn use_project(dir: &Path, registry: &InMemoryRegistry, round: usize) {
        let store = MemoryStore::init(dir, registry).await.expect("init store");
        for i in 0..5 {
            let m = Memory::new(
                MemoryType::Context,
                text(round * 100 + i, 8),
                text(round * 100 + i, 60),
                Provenance::human(),
            );
            store.create(&m).await.expect("create memory");
        }
        let engine = engramdb::ops::assemble_engine(
            store,
            project_config(None),
            engramdb::ops::EngineProviders::default(),
        );
        let q = engramdb::retrieval::RetrievalQuery {
            query: Some("daemon memory".to_string()),
            ..Default::default()
        };
        let _ = engine.query(&q).await;
    }

    let initial = r.sample(pid, "before any project is opened").await;
    let mut first_cycle = initial;
    let mut last = initial;
    for cycle in 1..=5 {
        for dir in &projects {
            use_project(dir, &registry, cycle).await;
        }
        last = r
            .sample(pid, format!("cycle {cycle}: 6 projects opened and closed"))
            .await;
        if cycle == 1 {
            first_cycle = last;
        }
    }
    let growth = last - first_cycle;
    r.verdict = Some((
        growth <= TOLERANCE_MIB,
        format!("{growth:+.1} MiB from cycle 1 to cycle 5 (bound {TOLERANCE_MIB} MiB)"),
    ));
    r
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    if let Some(socket) = std::env::var_os(ROLE_SOCKET_ENV) {
        run_daemon_role(PathBuf::from(socket));
        return;
    }

    let args: Vec<String> = std::env::args().skip(1).collect();
    let check = args.iter().any(|a| a == "--check");
    let filters: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let selected = |name: &str| filters.is_empty() || filters.iter().any(|f| name.contains(*f));

    // Isolate every data and config path before anything reads them. The
    // child inherits these, so the daemon persists its metrics in the temp
    // dir too.
    let isolated = tempfile::TempDir::new().expect("isolation dir");
    std::env::set_var("ENGRAMDB_DATA_DIR", isolated.path().join("data"));
    std::env::set_var("ENGRAMDB_CONFIG_DIR", isolated.path().join("config"));
    // Never download a model into the real cache: a model that is not
    // staged is skipped (the embedding model) or reported missing in the
    // scenario's "Loaded models" note (T5).
    std::env::set_var("ENGRAMDB_OFFLINE", "1");

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("bench runtime");

    let model_available = engramdb::embeddings::BurnProvider::try_new().is_some();
    let mut reports = Vec::new();
    rt.block_on(async {
        type Scenario = fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = Report>>>;
        let daemon: [(&str, Scenario); 6] = [
            ("daemon_request_churn", || Box::pin(daemon_request_churn())),
            ("daemon_batch_shapes", || Box::pin(daemon_batch_shapes())),
            ("daemon_same_config_projects", || {
                Box::pin(daemon_same_config_projects())
            }),
            ("daemon_shared_models", || Box::pin(daemon_shared_models())),
            ("daemon_pool_grouping", || Box::pin(daemon_pool_grouping())),
            ("daemon_open_close", || Box::pin(daemon_open_close())),
        ];
        for (name, run) in daemon {
            if !selected(name) {
                continue;
            }
            if !model_available {
                eprintln!("[{name}] SKIP — the default embedding model is not available");
                continue;
            }
            reports.push(run().await);
        }
        if selected("mcp_store_open_close") {
            reports.push(mcp_store_open_close().await);
        }
    });

    println!("# memory_footprint");
    for r in &reports {
        r.print();
    }
    let failed: Vec<&str> = reports
        .iter()
        .filter(|r| matches!(r.verdict, Some((false, _))))
        .map(|r| r.name)
        .collect();
    if !failed.is_empty() {
        println!("\nFailed bounds: {}", failed.join(", "));
        if check {
            std::process::exit(1);
        }
    }
}
