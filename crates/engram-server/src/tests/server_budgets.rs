//! The server's query and memory budgets (server plan §14, Phase 5),
//! measured on a real `engramdb serve --listen` child process.
//!
//! Ignored: it needs an optimized `engramdb` binary and takes minutes.
//!
//! ```text
//! cargo build --profile eval -p engram-cli
//! ENGRAMDB_BIN=target/eval/engramdb cargo nextest run --cargo-profile eval \
//!   -p engram-server --run-ignored only -E 'test(server_query_and_memory_budgets)' \
//!   --no-capture
//! ```
//!
//! `BUDGET_STORES` (default 20) and `BUDGET_PER_STORE` (default 1,000) set
//! the size.

use super::*;
use engramdb::storage::oplog::convert::diff_ops;
use engramdb::types::sync::{DeviceId, Hlc, Op, StoreKey};
use engramdb::types::sync_wire::MAX_PUSH_OPS;
use engramdb::types::{Memory, MemoryType, Provenance};
use std::io::BufRead;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const DEVICE: DeviceId = DeviceId([9; 8]);

/// A `serve --listen` child on its own data, config and registry.
struct ServerChild {
    child: Child,
    port: u16,
}

impl Drop for ServerChild {
    /// A graceful stop first (SIGINT to the child and to its children, so a
    /// profiler wrapping the server saves its profile), then a kill.
    fn drop(&mut self) {
        let pid = self.child.id().to_string();
        let _ = Command::new("pkill").args(["-INT", "-P", &pid]).status();
        let _ = Command::new("kill").args(["-INT", &pid]).status();
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(60) {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl ServerChild {
    fn rss_mib(&self) -> f64 {
        std::fs::read_to_string(format!("/proc/{}/status", self.child.id()))
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmRSS:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|kb| kb.parse::<f64>().ok())
            })
            .map_or(0.0, |kb| kb / 1024.0)
    }

    /// The child's user + system CPU time, in seconds.
    fn cpu_secs(&self) -> f64 {
        std::fs::read_to_string(format!("/proc/{}/stat", self.child.id()))
            .ok()
            .and_then(|s| {
                let rest = s.rsplit_once(')')?.1;
                let f: Vec<&str> = rest.split_whitespace().collect();
                Some((f.get(11)?.parse::<f64>().ok()? + f.get(12)?.parse::<f64>().ok()?) / 100.0)
            })
            .unwrap_or(0.0)
    }
}

fn engramdb(bin: &Path, root: &Path) -> Command {
    let mut c = Command::new(bin);
    c.env("ENGRAMDB_DATA_DIR", root.join("data"))
        .env("ENGRAMDB_CONFIG_DIR", root.join("config"))
        .env("ENGRAMDB_REGISTRY_PATH", root.join("registry.json"))
        .env("ENGRAMDB_DAEMON_SOCKET", root.join("run").join("d.sock"))
        // The real models, from the shared cache, offline.
        .env(
            "ENGRAMDB_MODEL_CACHE_DIR",
            engramdb::storage::paths::model_cache_dir().unwrap(),
        )
        .env("ENGRAMDB_OFFLINE", "1")
        .env("ENGRAMDB_IN_PROCESS", "1")
        .env("HOME", root.join("home"));
    c
}

async fn start(bin: &Path, root: &Path) -> ServerChild {
    let mut child = engramdb(bin, root)
        .args(["serve", "--listen", "127.0.0.1:0", "--no-maintenance"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(match std::env::var_os("BUDGET_SERVER_LOG") {
            Some(p) => Stdio::from(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                    .unwrap(),
            ),
            None => Stdio::null(),
        })
        .spawn()
        .expect("spawn serve --listen");
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let line = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("serve --listen printed no startup line");
    let port = line
        .split_whitespace()
        .find_map(|w| w.strip_prefix("http://127.0.0.1:"))
        .and_then(|rest| rest.split(['/', ',', '.']).next()?.parse().ok())
        .unwrap_or_else(|| panic!("no port in {line:?}"));
    let s = ServerChild { child, port };
    let t = Instant::now();
    loop {
        let r = http()
            .get(format!("http://127.0.0.1:{port}/readyz"))
            .send()
            .await;
        if r.is_ok_and(|r| r.status().is_success()) {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(300), "never ready");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    s
}

fn memory(s: usize, i: usize) -> Memory {
    let mut m = Memory::new(
        if i.is_multiple_of(3) {
            MemoryType::Decision
        } else {
            MemoryType::Convention
        },
        format!("Use the retry wrapper for flaky calls in module {i} of store {s}"),
        format!(
            "Calls to the package registry fail about once in fifty runs. Module {i} wraps \
             them in retry with backoff; keep the wrapper when you move the call. Ticket \
             NET-{i} has the history."
        ),
        Provenance::human(),
    );
    m.title = Some(format!("Retry wrapper, module {i}"));
    m.tags = vec!["ci".into(), format!("module-{}", i % 40)];
    m
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs ENGRAMDB_BIN (an optimized engramdb) and takes minutes"]
async fn server_query_and_memory_budgets() {
    let bin = std::path::PathBuf::from(
        std::env::var("ENGRAMDB_BIN").expect("set ENGRAMDB_BIN to an optimized engramdb"),
    );
    let env = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let stores = env("BUDGET_STORES", 20);
    let per_store = env("BUDGET_PER_STORE", 1_000);
    // `BUDGET_DIR` keeps the filled data between runs (for profiling); a
    // run that finds it filled skips the fill.
    let temp = tempfile::TempDir::new().unwrap();
    let kept = std::env::var_os("BUDGET_DIR").map(std::path::PathBuf::from);
    let root_path = kept.clone().unwrap_or_else(|| temp.path().to_path_buf());
    let filled = root_path.join("data").join("hosted").is_dir();
    struct Root(std::path::PathBuf);
    impl Root {
        fn path(&self) -> &Path {
            &self.0
        }
    }
    let root = Root(root_path);
    for d in ["data", "config", "home", "run"] {
        std::fs::create_dir_all(root.path().join(d)).unwrap();
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(
            root.path().join("run"),
            std::fs::Permissions::from_mode(0o700),
        )
        .unwrap();
    }

    // Fill: each store is a project the server hosts, pushed as a device
    // would push it. The server embeds what it applies in the background.
    if !filled {
        let server = start(&bin, root.path()).await;
        let base_ms = 1_765_000_000_000u64;
        let t_fill = Instant::now();
        let mut ops_total = 0;
        for s in 0..stores {
            let key = StoreKey::project(&format!("{:016x}", 0xb0d6e7000u64 + s as u64)).unwrap();
            let mut ops = Vec::new();
            for i in 0..per_store {
                for (j, body) in diff_ops(None, &memory(s, i))
                    .unwrap()
                    .into_iter()
                    .enumerate()
                {
                    let hlc = Hlc::new(base_ms + i as u64, j as u16, DEVICE);
                    ops.push(Op::new(hlc, key.clone(), body));
                }
            }
            ops_total += ops.len();
            for batch in ops.chunks(MAX_PUSH_OPS) {
                let r = http()
                    .post(format!(
                        "http://127.0.0.1:{}/sync/v1/stores/{key}/ops",
                        server.port
                    ))
                    .json(&json!({ "ops": batch }))
                    .send()
                    .await
                    .unwrap();
                assert!(r.status().is_success(), "push: {}", r.status());
            }
        }
        let fill = t_fill.elapsed().as_secs_f64();
        println!(
        "fill: {stores} × {per_store} memories ({ops_total} ops) pushed and applied in {fill:.1} s \
         ({:.0} ops/s)",
        ops_total as f64 / fill
    );
        drop(server);

        // Embed what the background embeds of the killed server did not reach.
        let t_embed = Instant::now();
        let hosted = root.path().join("data").join("hosted");
        for e in std::fs::read_dir(&hosted).unwrap().flatten() {
            let out = engramdb(&bin, root.path())
                .arg("--dir")
                .arg(e.path())
                .args(["reindex", "--embeddings-only"])
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            // What the server's maintenance timer does between passes: compact
            // the fragments the applies and the embeds wrote.
            let out = engramdb(&bin, root.path())
                .arg("--dir")
                .arg(e.path())
                .args(["gc", "--confirm"])
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
        }
        println!(
            "embeddings completed and stores compacted in {:.1} s",
            t_embed.elapsed().as_secs_f64()
        );
    }

    // A fresh server over the filled data dir: what a restart would see.
    let server = start(&bin, root.path()).await;
    let rss_started = server.rss_mib();
    let c = client(server.port, "/mcp", legacy()).await;
    let words = [
        "retry", "registry", "wrapper", "backoff", "flaky", "ticket", "module", "calls",
    ];
    let query = |i: usize| {
        let c = &c;
        let w = words[i % words.len()];
        async move {
            let t = Instant::now();
            let body = call(c, "query", json!({ "mode": "filter", "query": w }))
                .await
                .unwrap();
            (t.elapsed().as_secs_f64() * 1e3, body)
        }
    };
    let (first, body) = query(0).await;
    assert_eq!(
        body["stores_searched"].as_u64(),
        Some(stores as u64 + 1),
        "{}",
        body["stores_searched"]
    );
    println!("first query (models load): {first:.0} ms");
    // One store alone, for scale.
    {
        let project = format!("{:016x}", 0xb0d6e7000u64);
        let one = client(server.port, &format!("/mcp/p/{project}"), legacy()).await;
        let mut t1 = Vec::new();
        let cpu0 = server.cpu_secs();
        for i in 0..50 {
            let t = Instant::now();
            call(
                &one,
                "query",
                json!({ "mode": "filter", "query": words[i % words.len()] }),
            )
            .await
            .unwrap();
            t1.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let cpu = (server.cpu_secs() - cpu0) * 1e3 / 50.0;
        t1.sort_by(f64::total_cmp);
        println!(
            "one-store query: p50 {:.1} ms, {cpu:.0} ms CPU per query",
            pct(&t1, 0.5)
        );
        one.cancel().await.unwrap();
    }
    let mut times = Vec::new();
    let cpu0 = server.cpu_secs();
    for i in 0..100 {
        times.push(query(i).await.0);
    }
    println!(
        "all-stores query: {:.0} ms CPU per query",
        (server.cpu_secs() - cpu0) * 1e3 / 100.0
    );
    times.sort_by(f64::total_cmp);
    let (p50, p95) = (pct(&times, 0.5), pct(&times, 0.95));
    let rss_ready = server.rss_mib();
    // `BUDGET_HOLD_SECS` keeps the server up after the timed queries, with
    // all-stores queries in a loop, so a profiler or `/proc/<pid>/smaps` can
    // look at it.
    if let Some(hold) = std::env::var("BUDGET_HOLD_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
    {
        println!(
            "holding server pid {} for {hold} s ({rss_ready:.0} MiB)",
            server.child.id()
        );
        let t = Instant::now();
        let mut i = 0;
        while t.elapsed() < Duration::from_secs(hold) {
            query(i).await;
            i += 1;
        }
    }

    // Load: queries and creates across the stores. The plan's hour of load
    // is shortened to this loop (declared).
    let t_load = Instant::now();
    let cpu0 = server.cpu_secs();
    let mut creates = 0;
    let load = env("BUDGET_LOAD", 1_000);
    // A create after every Nth query; 0 means queries only.
    let create_every = env("BUDGET_CREATE_EVERY", 2);
    for i in 0..load {
        query(i).await;
        if create_every > 0 && i % create_every == 0 {
            let project = format!("{:016x}", 0xb0d6e7000u64 + (i % stores) as u64);
            create(
                &c,
                &format!("Load memory {i} about the retry wrapper"),
                Some(&project),
            )
            .await;
            creates += 1;
        }
    }
    let load_secs = t_load.elapsed().as_secs_f64();
    let rss_load = server.rss_mib();
    c.cancel().await.unwrap();

    println!("all-stores query, {stores} × {per_store}: p50 {p50:.1} ms, p95 {p95:.1} ms (budget 80 / 200)");
    println!(
        "server RSS: {rss_started:.0} MiB started, {rss_ready:.0} MiB after 101 queries, \
         {rss_load:.0} MiB after {load} queries and {creates} creates in {load_secs:.0} s \
         ({:.0} s CPU) (budget 400 / 800)",
        server.cpu_secs() - cpu0
    );
    assert!(p50 <= 80.0 && p95 <= 200.0, "query over budget");
    assert!(rss_ready <= 400.0 && rss_load <= 800.0, "RSS over budget");
}
