//! Sync performance budgets (server plan §14, Phase 5).
//!
//! Not Criterion: each scenario measures one budget of the plan's table and
//! prints a row; `-- --check` exits 1 when a row misses its bound.
//!
//! ```text
//! cargo bench --bench sync_budgets                  # every scenario, 1,000 memories
//! cargo bench --bench sync_budgets -- --large       # also 10,000 memories
//! cargo bench --bench sync_budgets -- oplog         # scenarios whose name contains "oplog"
//! cargo bench --bench sync_budgets -- --check       # exit 1 if a bound fails
//! ```
//!
//! Scenarios:
//!
//! - `write_overhead`: `create` and `update_with` on a store with sync on
//!   against the same writes with sync off (shown only: a write without
//!   sync varies by several ms, more than the budget), then the sync step
//!   alone (`StoreSync::record_writes`: diff, append, clock, on the
//!   blocking pool). Budget on the step: p50 ≤ 1 ms, p95 ≤ 3 ms.
//! - `oplog_soak`: 50,000 mixed ops over 90 simulated days, compacted
//!   daily with the default 30-day window. Reports bytes per op kind.
//!   Budgets: compressed segments ≥ 4× smaller than their JSON; no kept
//!   memory segment's newest op is older than the window (a segment is
//!   folded whole, so its oldest op can be older); snapshot ≤ 1 KB
//!   compressed per live memory and ≤ 40 B per deleted-memory marker.
//! - `apply_<n>`: a device applies `n` memories' ops received from another
//!   device (files and index rows, no embeddings), in pull pages of 500.
//!   Budgets: ≥ 500 ops/s; the whole pull ≤ 30 s for 1,000 and ≤ 5 min for
//!   10,000 (the plan's initial sync, without the push and the network).
//! - `initial_embed_<n>`: the receiver's background embeds of those `n`
//!   memories (`spawn_embed_applied`), with the default model when it is in
//!   the cache. Shown, not bounded: the plan's ~100 docs/s is an estimate.
//! - `rebootstrap_<n>`: an empty device re-bootstraps from a snapshot of `n`
//!   memories and writes every file. Budget: ≤ 2 min for 10,000.
//!
//! Every run points `ENGRAMDB_DATA_DIR` / `ENGRAMDB_CONFIG_DIR` at a temp
//! dir. Only `initial_embed_<n>` loads a model (the embedding model, from the cache).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use engram_types::sync::{DeviceId, Family, LinkKey, Op, OpBody, StoreKey};
use engramdb::storage::oplog::{convert, OpLog, OplogOptions};
use engramdb::storage::store::sync::StoreSync;
use engramdb::storage::{InMemoryRegistry, MemoryStore};
use engramdb::types::{Memory, MemoryType, Provenance};
use serde_json::{json, Map, Value};

const MS_PER_DAY: u64 = 86_400_000;

struct Row {
    scenario: String,
    metric: String,
    value: String,
    bound: String,
    ok: bool,
}

fn row(rows: &mut Vec<Row>, scenario: &str, metric: &str, value: String, bound: &str, ok: bool) {
    rows.push(Row {
        scenario: scenario.to_string(),
        metric: metric.to_string(),
        value,
        bound: bound.to_string(),
        ok,
    });
}

fn info(rows: &mut Vec<Row>, scenario: &str, metric: &str, value: String) {
    row(rows, scenario, metric, value, "-", true);
}

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    if sorted.is_empty() {
        return Duration::ZERO;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i]
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// A memory of a realistic size: a one-line summary, a paragraph of
/// content, a few tags.
fn memory(i: usize) -> Memory {
    let mut m = Memory::new(
        if i.is_multiple_of(3) {
            MemoryType::Decision
        } else {
            MemoryType::Convention
        },
        format!("Use the retry wrapper for flaky network calls in module {i}"),
        format!(
            "Calls to the package registry fail about once in fifty runs in CI. \
             Module {i} wraps them in `retry(3, backoff = 200ms)`; a bare call \
             made the nightly job fail twice last week. Keep the wrapper when \
             you move the call, and log the attempt count so a slow registry \
             shows up in the job summary. The wrapper lives in src/net/retry.rs \
             and is covered by tests/net_retry.rs. Ticket NET-{i} has the history."
        ),
        Provenance::human(),
    );
    m.id = format!("{:032x}", 0x5eed_0000_0000u128 + i as u128);
    m.tags = vec!["ci".into(), "network".into(), format!("module-{}", i % 40)];
    m
}

const STORE: &str = "p:00000000000000aa";

fn key() -> StoreKey {
    STORE.parse().unwrap()
}

fn open_log(dir: &Path, keep_unacked_local: bool) -> OpLog {
    OpLog::open(
        dir,
        key(),
        DeviceId::random(),
        OplogOptions {
            keep_unacked_local,
            ..OplogOptions::default()
        },
    )
    .expect("op log")
}

async fn new_store(root: &Path, name: &str, sync: Option<&Path>) -> MemoryStore {
    let dir = root.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let mut store = MemoryStore::init(&dir, &InMemoryRegistry::new())
        .await
        .expect("store");
    if let Some(log_dir) = sync {
        store.attach_sync(StoreSync::shared(open_log(log_dir, true)));
    }
    store
}

// ---------------------------------------------------------------------------
// write_overhead
// ---------------------------------------------------------------------------

async fn write_overhead(rows: &mut Vec<Row>, n: usize) {
    const S: &str = "write_overhead";
    let tmp = tempfile::TempDir::new().unwrap();
    let off = new_store(tmp.path(), "off", None).await;
    let on = new_store(tmp.path(), "on", Some(&tmp.path().join("log"))).await;
    // Warm both (first table writes create files).
    for (i, s) in [&off, &on].into_iter().enumerate() {
        s.create(&memory(1_000_000 + i)).await.unwrap();
    }
    let mut create = (Vec::new(), Vec::new());
    let mut update = (Vec::new(), Vec::new());
    // Interleaved, so drift on the machine hits both sides alike.
    for i in 0..n {
        let m = memory(i);
        let t = Instant::now();
        off.create(&m).await.unwrap();
        create.0.push(t.elapsed());
        let t = Instant::now();
        on.create(&m).await.unwrap();
        create.1.push(t.elapsed());
    }
    for i in 0..n {
        let id = memory(i).id;
        let text = format!("edited content {i}");
        let t = Instant::now();
        off.update_with(&id, |m| {
            m.content = text.clone();
            Ok(())
        })
        .await
        .unwrap();
        update.0.push(t.elapsed());
        let t = Instant::now();
        on.update_with(&id, |m| {
            m.content = text.clone();
            Ok(())
        })
        .await
        .unwrap();
        update.1.push(t.elapsed());
    }
    for (op, (mut a, mut b)) in [("create", create), ("update_with", update)] {
        a.sort();
        b.sort();
        let (a50, a95, b50, b95) = (
            percentile(&a, 0.5),
            percentile(&a, 0.95),
            percentile(&b, 0.5),
            percentile(&b, 0.95),
        );
        info(
            rows,
            S,
            &format!("{op} sync off p50 / p95"),
            format!("{:.2} / {:.2} ms", ms(a50), ms(a95)),
        );
        info(
            rows,
            S,
            &format!("{op} sync on p50 / p95"),
            format!("{:.2} / {:.2} ms", ms(b50), ms(b95)),
        );
        // A write without sync varies by several ms here (index commits),
        // so the difference of the two is shown, not judged: the budget is
        // judged on the sync step alone, below.
        info(
            rows,
            S,
            &format!("{op} difference p50 / p95"),
            format!("{:+.2} / {:+.2} ms", ms(b50) - ms(a50), ms(b95) - ms(a95)),
        );
    }

    // The sync step itself: what a write with sync on does on top of one
    // without (diff against the fold, append, clock), measured the way the
    // write path runs it (on the blocking pool, under the write lock).
    let sync = StoreSync::shared(open_log(&tmp.path().join("step-log"), true));
    let mut steps = (Vec::new(), Vec::new());
    for i in 0..n {
        let m = memory(2_000_000 + i);
        let s = sync.clone();
        let t = Instant::now();
        tokio::task::spawn_blocking(move || s.record_writes(&[m]))
            .await
            .unwrap()
            .unwrap();
        steps.0.push(t.elapsed());
    }
    for i in 0..n {
        let mut m = memory(2_000_000 + i);
        m.content = format!("edited content {i}");
        let s = sync.clone();
        let t = Instant::now();
        tokio::task::spawn_blocking(move || s.record_writes(&[m]))
            .await
            .unwrap()
            .unwrap();
        steps.1.push(t.elapsed());
    }
    for (op, mut d) in [("create", steps.0), ("update", steps.1)] {
        d.sort();
        let (p50, p95) = (ms(percentile(&d, 0.5)), ms(percentile(&d, 0.95)));
        row(
            rows,
            S,
            &format!("{op} sync step p50"),
            format!("{p50:.2} ms"),
            "≤ 1 ms",
            p50 <= 1.0,
        );
        row(
            rows,
            S,
            &format!("{op} sync step p95"),
            format!("{p95:.2} ms"),
            "≤ 3 ms",
            p95 <= 3.0,
        );
    }
}

// ---------------------------------------------------------------------------
// oplog_soak
// ---------------------------------------------------------------------------

/// Sizes of every file under `dir` whose name ends with `suffix`.
fn files_with(dir: &Path, suffix: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.to_string_lossy().ends_with(suffix) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn size(p: &Path) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

/// A tiny deterministic generator, so every run soaks the same ops.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn usage_events(day: u64, n: usize, rng: &mut Lcg) -> Vec<Map<String, Value>> {
    (0..n)
        .map(|_| {
            let v = json!({
                "id": format!("{:032x}", rng.next() as u128 * 7919 + day as u128),
                "ts": format!("2026-01-01T00:00:00.{:06}Z", rng.below(1_000_000)),
                "memory_id": format!("{:032x}", 0x5eed_0000_0000u128 + rng.below(2000) as u128),
                "store_id": "00000000000000aa",
                "kind": "returned",
                "surface": "mcp",
                "session_id": format!("{:08x}-session", rng.below(500)),
            });
            match v {
                Value::Object(m) => m,
                _ => unreachable!(),
            }
        })
        .collect()
}

fn oplog_soak(rows: &mut Vec<Row>) {
    const S: &str = "oplog_soak";
    const DAYS: u64 = 90;
    const OPS: u64 = 50_000;
    const WINDOW_DAYS: u64 = 30;
    let tmp = tempfile::TempDir::new().unwrap();
    let log = open_log(&tmp.path().join("log"), false);
    let start = 1_767_225_600_000u64; // 2026-01-01
    let mut rng = Lcg(42);
    let mut live: Vec<usize> = Vec::new();
    let mut next_mem = 0usize;
    let mut created = 0u64;
    let mut deleted = 0u64;
    let mut bytes: std::collections::BTreeMap<&'static str, (u64, u64)> = Default::default();
    let per_day = OPS / DAYS;
    for day in 0..DAYS {
        for k in 0..per_day {
            let wall = start + day * MS_PER_DAY + k * (MS_PER_DAY / per_day);
            let roll = rng.below(100);
            let (kind, bodies): (&'static str, Vec<OpBody>) = if roll < 12 || live.len() < 20 {
                let m = memory(next_mem);
                live.push(next_mem);
                next_mem += 1;
                created += 1;
                let mut b = convert::diff_ops(None, &m).unwrap();
                b.truncate(1);
                ("create", b)
            } else if roll < 52 {
                let i = live[rng.below(live.len() as u64) as usize];
                (
                    "set (summary)",
                    vec![OpBody::Set {
                        mem: memory(i).id,
                        field: "summary".into(),
                        val: Value::String(format!(
                            "Use the retry wrapper for flaky calls, revision {}",
                            rng.below(1000)
                        )),
                    }],
                )
            } else if roll < 72 {
                let i = live[rng.below(live.len() as u64) as usize];
                (
                    "set (content)",
                    vec![OpBody::Set {
                        mem: memory(i).id,
                        field: "content".into(),
                        val: Value::String(format!(
                            "{} Revision {}.",
                            memory(i).content,
                            rng.below(1000)
                        )),
                    }],
                )
            } else if roll < 80 {
                let i = live[rng.below(live.len() as u64) as usize];
                let j = live[rng.below(live.len() as u64) as usize];
                let mut attrs = Map::new();
                attrs.insert("status".into(), json!("confirmed"));
                attrs.insert("origin".into(), json!("agent"));
                attrs.insert("at".into(), json!("2026-03-01T10:00:00Z"));
                (
                    "link_put",
                    vec![OpBody::LinkPut {
                        mem: memory(i).id,
                        key: LinkKey {
                            to: memory(j).id,
                            kind: "related_to".into(),
                            store: None,
                        },
                        attrs,
                    }],
                )
            } else if roll < 83 {
                let at = rng.below(live.len() as u64) as usize;
                let i = live.swap_remove(at);
                deleted += 1;
                ("delete", vec![OpBody::Delete { mem: memory(i).id }])
            } else {
                (
                    "usage batch (20 events)",
                    vec![OpBody::Events {
                        ns: "usage".into(),
                        events: usage_events(day, 20, &mut rng),
                    }],
                )
            };
            let ops = log.append_local_at(wall, bodies).unwrap();
            let e = bytes.entry(kind).or_default();
            for op in &ops {
                e.0 += 1;
                e.1 += serde_json::to_vec(op).unwrap().len() as u64 + 1;
            }
        }
        log.compact_at(start + (day + 1) * MS_PER_DAY).unwrap();
    }
    for (kind, (n, b)) in &bytes {
        info(
            rows,
            S,
            &format!("bytes per op: {kind}"),
            format!("{} B (n = {n})", b / n),
        );
    }

    // Segments: compressed against raw.
    let mdir = tmp.path().join("log").join(Family::Memory.as_str());
    let tdir = tmp.path().join("log").join(Family::Telemetry.as_str());
    let (mut raw, mut packed) = (0u64, 0u64);
    let mut segment_bytes = 0u64;
    for dir in [&mdir, &tdir] {
        for p in files_with(dir, ".jsonl.zst") {
            let z = size(&p);
            packed += z;
            raw += zstd::decode_all(std::fs::File::open(&p).unwrap())
                .unwrap()
                .len() as u64;
        }
        for p in files_with(dir, ".jsonl") {
            segment_bytes += size(&p);
        }
    }
    segment_bytes += packed;
    let ratio = if packed > 0 {
        raw as f64 / packed as f64
    } else {
        0.0
    };
    row(
        rows,
        S,
        "closed segments, raw / zstd",
        format!("{ratio:.1}× ({} KiB → {} KiB)", raw / 1024, packed / 1024),
        "≥ 4×",
        ratio >= 4.0,
    );

    // Nothing older than the window is left as a segment.
    let now = start + DAYS * MS_PER_DAY;
    let oldest_allowed = now - (WINDOW_DAYS + 1) * MS_PER_DAY;
    let ops_left = log.read_family(Family::Memory).unwrap().ops;
    let oldest = ops_left
        .iter()
        .map(|o| o.hlc.physical_ms)
        .min()
        .unwrap_or(now);
    // Compaction folds a segment once its newest op is out of the window,
    // so a kept segment can still start a few days earlier: the oldest op
    // is shown, and the newest op of every kept segment is judged.
    info(
        rows,
        S,
        "oldest memory op still in a segment",
        format!("{:.1} days old", (now - oldest) as f64 / MS_PER_DAY as f64),
    );
    let mut newest_of_oldest = now;
    for p in files_with(&mdir, ".jsonl.zst")
        .into_iter()
        .chain(files_with(&mdir, ".jsonl"))
    {
        let bytes = if p.extension().is_some_and(|e| e == "zst") {
            zstd::decode_all(std::fs::File::open(&p).unwrap()).unwrap()
        } else {
            std::fs::read(&p).unwrap()
        };
        let newest = bytes
            .split(|b| *b == b'\n')
            .filter_map(|l| serde_json::from_slice::<Op>(l).ok())
            .map(|o| o.hlc.physical_ms)
            .max();
        if let Some(n) = newest {
            newest_of_oldest = newest_of_oldest.min(n);
        }
    }
    row(
        rows,
        S,
        "kept segment whose newest op is oldest",
        format!(
            "{:.1} days old",
            (now - newest_of_oldest) as f64 / MS_PER_DAY as f64
        ),
        "≤ 31 days",
        newest_of_oldest >= oldest_allowed,
    );

    let snap_files = files_with(&tmp.path().join("log").join("snapshot"), ".json.zst");
    let snap = snap_files.last().map(|p| size(p)).unwrap_or(0);
    info(
        rows,
        S,
        "log on disk: snapshot + segments",
        format!("{} KiB + {} KiB", snap / 1024, segment_bytes / 1024),
    );

    // A deleted-memory marker, measured alone.
    let marker = deleted_marker_bytes();
    row(
        rows,
        S,
        "snapshot per deleted-memory marker",
        format!("{marker:.1} B"),
        "≤ 40 B",
        marker <= 40.0,
    );
    let live_n = created - deleted;
    let per_live = (snap as f64 - marker * deleted as f64) / live_n.max(1) as f64;
    row(
        rows,
        S,
        "snapshot per live memory (compressed)",
        format!("{per_live:.0} B ({live_n} live, {deleted} deleted)"),
        "≤ 1 KB",
        per_live <= 1024.0,
    );
}

/// The compressed snapshot bytes one deleted memory costs.
fn deleted_marker_bytes() -> f64 {
    const N: usize = 5_000;
    let tmp = tempfile::TempDir::new().unwrap();
    let measure = |with: bool| -> u64 {
        let dir = tmp.path().join(if with { "with" } else { "without" });
        let log = open_log(&dir, false);
        let t0 = 1_767_225_600_000u64;
        // One live memory, so both snapshots carry the same base.
        log.append_local_at(t0, convert::diff_ops(None, &memory(0)).unwrap())
            .unwrap();
        if with {
            let bodies: Vec<OpBody> = (1..=N)
                .map(|i| OpBody::Delete { mem: memory(i).id })
                .collect();
            log.append_local_at(t0 + 1, bodies).unwrap();
        }
        log.compact_at(t0 + 60 * MS_PER_DAY).unwrap();
        files_with(&dir.join("snapshot"), ".json.zst")
            .last()
            .map(|p| size(p))
            .unwrap_or(0)
    };
    let (a, b) = (measure(true), measure(false));
    (a.saturating_sub(b)) as f64 / N as f64
}

// ---------------------------------------------------------------------------
// apply_<n> and rebootstrap_<n>
// ---------------------------------------------------------------------------

async fn apply_and_rebootstrap(rows: &mut Vec<Row>, n: usize, select: &dyn Fn(&str) -> bool) {
    let apply_name = format!("apply_{n}");
    let reboot_name = format!("rebootstrap_{n}");
    let embed_name = format!("initial_embed_{n}");
    // The embed scenario needs the apply's output, so it runs the apply too.
    let run_apply = select(&apply_name) || select(&embed_name);
    if !run_apply && !select(&reboot_name) {
        return;
    }
    let tmp = tempfile::TempDir::new().unwrap();
    // The sending device's ops, made straight into its log: creating `n`
    // memories through a store one by one would spend minutes on index
    // commits no budget here measures (a real store is compacted by
    // maintenance between them).
    let a_log = tmp.path().join("a-log");
    let a_sync = StoreSync::shared(open_log(&a_log, true));
    for chunk in (0..n).collect::<Vec<_>>().chunks(500) {
        let bodies: Vec<OpBody> = chunk
            .iter()
            .flat_map(|&i| convert::diff_ops(None, &memory(i)).unwrap())
            .collect();
        a_sync.log().append_local(bodies).unwrap();
    }
    let ops: Vec<Op> = a_sync.log().read_family(Family::Memory).unwrap().ops;

    if run_apply {
        let b = new_store(tmp.path(), "b", Some(&tmp.path().join("b-log"))).await;
        let engine = engramdb::retrieval::RetrievalEngine::new(b.clone(), Default::default());
        let t = Instant::now();
        let mut written = Vec::new();
        for page in ops.chunks(500) {
            let (outcome, embeds) = engramdb::ops::sync_apply::apply_remote(&engine, page)
                .await
                .unwrap();
            if let Some(h) = embeds {
                h.await.unwrap();
            }
            written.extend(outcome.written);
        }
        let took = t.elapsed();
        let rate = ops.len() as f64 / took.as_secs_f64();
        row(
            rows,
            &apply_name,
            "apply throughput",
            format!("{rate:.0} ops/s ({} ops)", ops.len()),
            "≥ 500 ops/s",
            rate >= 500.0,
        );
        let limit = if n <= 1_000 { 30.0 } else { 300.0 };
        row(
            rows,
            &apply_name,
            "pull and index (no embeddings)",
            format!("{:.1} s", took.as_secs_f64()),
            if n <= 1_000 { "≤ 30 s" } else { "≤ 5 min" },
            took.as_secs_f64() <= limit,
        );
        let mut ids = b.list_ids().await.unwrap();
        ids.sort();
        row(
            rows,
            &apply_name,
            "memories on the receiver",
            ids.len().to_string(),
            &n.to_string(),
            ids.len() == n,
        );
        initial_embed(rows, &b, written, &embed_name, select).await;
    }

    if select(&reboot_name) {
        let snapshot = a_sync.log().snapshot().unwrap();
        let c = new_store(tmp.path(), "c", Some(&tmp.path().join("c-log"))).await;
        let t = Instant::now();
        let (outcome, _) = c.rebootstrap_remote(snapshot, 1).await.unwrap();
        let took = t.elapsed();
        row(
            rows,
            &reboot_name,
            "re-bootstrap (files and index)",
            format!(
                "{:.1} s ({} files)",
                took.as_secs_f64(),
                outcome.written.len()
            ),
            "≤ 2 min",
            took.as_secs_f64() <= 120.0,
        );
    }
}

/// The receiver's background embeds after an initial sync: the memories the
/// apply wrote, embedded the way `apply_remote` embeds them
/// (`spawn_embed_applied`: in batches of 64 memories).
/// Needs the default embedding model in the model cache; skipped without it.
async fn initial_embed(
    rows: &mut Vec<Row>,
    store: &MemoryStore,
    written: Vec<Memory>,
    name: &str,
    select: &dyn Fn(&str) -> bool,
) {
    if !select(name) || written.is_empty() {
        return;
    }
    let mut config = engramdb::types::EngramConfig::default();
    config.nli.enabled = false;
    let pool = std::thread::available_parallelism().map_or(1, |n| n.get());
    let providers = engramdb::ops::resolve_engine_providers(&config, None, pool);
    let Some(embedding) = providers.embedding else {
        info(
            rows,
            name,
            "embeddings",
            "skipped (no embedding model in the cache)".to_string(),
        );
        return;
    };
    let engine = engramdb::ops::assemble_engine(
        store.clone(),
        config,
        engramdb::ops::EngineProviders {
            embedding: Some(embedding),
            ..Default::default()
        },
    );
    let n = written.len();
    let t = Instant::now();
    if let Some(h) = engine.spawn_embed_applied(written) {
        h.await.unwrap();
    }
    let took = t.elapsed();
    let rate = n as f64 / took.as_secs_f64();
    // The plan's figure is an estimate (~100 docs/s), not a bound: shown.
    info(
        rows,
        name,
        "embed on the receiver",
        format!("{rate:.0} docs/s ({n} in {:.1} s)", took.as_secs_f64()),
    );
}

fn main() {
    engram_test_support::arm();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let check = args.iter().any(|a| a == "--check");
    let large = args.iter().any(|a| a == "--large");
    let filters: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with("--"))
        .cloned()
        .collect();
    let select =
        |name: &str| filters.is_empty() || filters.iter().any(|f| name.contains(f.as_str()));

    let isolated = tempfile::TempDir::new().expect("isolation dir");
    std::env::set_var("ENGRAMDB_DATA_DIR", isolated.path().join("data"));
    std::env::set_var("ENGRAMDB_CONFIG_DIR", isolated.path().join("config"));
    std::env::set_var("ENGRAMDB_OFFLINE", "1");
    std::env::set_var("ENGRAMDB_IN_PROCESS", "1");

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("bench runtime");
    let mut rows = Vec::new();
    rt.block_on(async {
        if select("write_overhead") {
            write_overhead(&mut rows, 300).await;
        }
        if select("oplog_soak") {
            oplog_soak(&mut rows);
        }
        apply_and_rebootstrap(&mut rows, 1_000, &select).await;
        if large {
            apply_and_rebootstrap(&mut rows, 10_000, &select).await;
        }
    });

    let w0 = rows
        .iter()
        .map(|r| r.scenario.len())
        .max()
        .unwrap_or(0)
        .max(8);
    let w1 = rows
        .iter()
        .map(|r| r.metric.len())
        .max()
        .unwrap_or(0)
        .max(6);
    let w2 = rows
        .iter()
        .map(|r| r.value.chars().count())
        .max()
        .unwrap_or(0)
        .max(5);
    println!(
        "{:<w0$}  {:<w1$}  {:<w2$}  {:<10}  result",
        "scenario", "metric", "value", "bound"
    );
    let mut failed = 0;
    for r in &rows {
        let pad = w2 - r.value.chars().count();
        println!(
            "{:<w0$}  {:<w1$}  {}{}  {:<10}  {}",
            r.scenario,
            r.metric,
            r.value,
            " ".repeat(pad),
            r.bound,
            if r.bound == "-" {
                ""
            } else if r.ok {
                "ok"
            } else {
                "FAIL"
            }
        );
        if !r.ok {
            failed += 1;
        }
    }
    if check && failed > 0 {
        eprintln!("{failed} bound(s) failed");
        std::process::exit(1);
    }
}
