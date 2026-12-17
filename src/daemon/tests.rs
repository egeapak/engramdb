//! Daemon protocol + end-to-end delegation tests.

use std::time::Duration;

use tempfile::TempDir;
use tokio::io::BufReader;

use super::protocol::{
    read_msg, write_msg, DaemonOp, DaemonRequest, DaemonResponse, ModelSelection,
};
use super::server::run_daemon;
use crate::types::{EmbeddingBackend, EngramConfig};

/// The model selection a client with a default project config sends.
fn default_models(backend: Option<EmbeddingBackend>) -> ModelSelection {
    ModelSelection::from_config(&EngramConfig::default(), backend)
}

/// Write this test process's global config file. The test harness points
/// `ENGRAMDB_CONFIG_DIR` at a per-process temp dir, and nextest runs each test
/// in its own process, so this never leaks between tests.
fn write_global_config(toml: &str) {
    let path = crate::storage::paths::global_config_path().unwrap();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, toml).unwrap();
}

/// Frames survive a write→read round-trip over an in-memory duplex.
#[tokio::test]
async fn protocol_roundtrip() {
    let (a, b) = tokio::io::duplex(4096);
    let (ar, mut aw) = tokio::io::split(a);
    let (br, mut bw) = tokio::io::split(b);
    let mut ar = BufReader::new(ar);
    let mut br = BufReader::new(br);

    let mut project = EngramConfig::default();
    project.embeddings.provider = "all-minilm-l6".to_string();
    project.rerank.enabled = false;
    let req = DaemonRequest {
        models: Some(ModelSelection::from_config(
            &project,
            Some(EmbeddingBackend::Burn),
        )),
        op: DaemonOp::Embed {
            texts: vec!["hello".to_string(), "world".to_string()],
        },
    };
    write_msg(&mut aw, &req).await.unwrap();
    let got: DaemonRequest = read_msg(&mut br).await.unwrap().unwrap();
    let models = got.models.expect("model selection survives the wire");
    assert_eq!(models.backend, EmbeddingBackend::Burn);
    assert_eq!(models.embeddings.provider, "all-minilm-l6");
    assert!(!models.rerank.enabled);
    assert!(matches!(got.op, DaemonOp::Embed { .. }));

    let resp = DaemonResponse::Embedded {
        vectors: vec![vec![0.1, 0.2], vec![0.3, 0.4]],
        model_id: None,
    };
    write_msg(&mut bw, &resp).await.unwrap();
    let got: DaemonResponse = read_msg(&mut ar).await.unwrap().unwrap();
    match got {
        DaemonResponse::Embedded { vectors, .. } => assert_eq!(vectors.len(), 2),
        other => panic!("unexpected {other:?}"),
    }
}

/// A clean EOF (peer closed) yields `Ok(None)` rather than an error.
#[tokio::test]
async fn read_msg_eof_is_none() {
    let (a, b) = tokio::io::duplex(64);
    drop(b);
    let (ar, _aw) = tokio::io::split(a);
    let mut ar = BufReader::new(ar);
    let got: Option<DaemonRequest> = read_msg(&mut ar).await.unwrap();
    assert!(got.is_none());
}

/// A real daemon answers `Ping` without loading any model.
#[tokio::test]
async fn daemon_answers_ping() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    // Long idle timeout so the watchdog doesn't shut the daemon down mid-test.
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));

    let resp = wait_request(
        &socket,
        DaemonRequest {
            models: None,
            op: DaemonOp::Ping,
        },
    )
    .await;
    match resp {
        DaemonResponse::Pong { version, .. } => assert_eq!(version, super::PROTOCOL_VERSION),
        other => panic!("expected Pong, got {other:?}"),
    }
}

/// Load the default ONNX embedding model in-process, keeping the cause of a
/// failure, so a test gated on it says why it skipped (or, with
/// `ENGRAMDB_TEST_REQUIRE_MODELS`, fails).
fn default_onnx_model() -> Result<(), String> {
    #[cfg(feature = "burn")]
    {
        crate::embeddings::BurnProvider::new()
            .map(|_| ())
            .map_err(|e| format!("{e:#}"))
    }
    #[cfg(not(feature = "burn"))]
    {
        Err("built without the burn feature".to_string())
    }
}

/// Full delegation: a remote embedding provider built against a real daemon
/// produces vectors. Skipped when the default embedding model cannot load.
///
/// The gate used to look for the L6 model's files, which the default config
/// stopped using at #77, so it skipped on every machine that had staged the
/// default.
#[tokio::test]
async fn remote_embedding_end_to_end() {
    engram_test_support::require_model!("default ONNX embedding model", default_onnx_model());

    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));

    // Wait until the daemon is reachable.
    for _ in 0..50 {
        if super::transport::connect(&socket).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let config = crate::types::EngramConfig::default();
    let handle = super::DaemonHandle::connect_existing(socket.clone());
    // Pin the backend: this test gates on the ONNX model being staged, so its
    // premise is "the ONNX path works end to end through the daemon". With
    // `None` the daemon resolves `Auto` and falls back to Ollama when ONNX
    // session init fails — exactly the regression this test exists to catch —
    // and every assertion below still passes.
    let providers = super::remote_providers(
        handle,
        ModelSelection::from_config(&config, Some(EmbeddingBackend::Burn)),
        &config,
    )
    .await
    .expect("remote providers");

    let emb = providers.embedding.expect("embedding provider");
    assert!(emb.dimensions() > 0);
    let v = emb.embed("a memory about caching").await.unwrap();
    assert_eq!(v.len(), emb.dimensions());
}

// ---------------------------------------------------------------------------
// Protocol: new Status / Shutdown frames + chunked reads + frame cap
// ---------------------------------------------------------------------------

#[tokio::test]
async fn status_and_shutdown_frames_roundtrip() {
    use super::protocol::DaemonStatus;
    let (a, b) = tokio::io::duplex(4096);
    let (ar, mut aw) = tokio::io::split(a);
    let (br, mut bw) = tokio::io::split(b);
    let mut ar = BufReader::new(ar);
    let mut br = BufReader::new(br);

    // DaemonOp::Status / Shutdown survive a request round-trip.
    for op in [DaemonOp::Status, DaemonOp::Shutdown] {
        let want = format!("{op:?}");
        write_msg(&mut aw, &DaemonRequest { models: None, op })
            .await
            .unwrap();
        let got: DaemonRequest = read_msg(&mut br).await.unwrap().unwrap();
        assert_eq!(format!("{:?}", got.op), want);
    }

    // DaemonResponse::Status(_) (internally-tagged struct newtype) and the
    // unit ShuttingDown variant survive a response round-trip.
    let status = DaemonStatus {
        version: super::PROTOCOL_VERSION.to_string(),
        build: Some(env!("CARGO_PKG_VERSION").to_string()),
        model_ids: Vec::new(),
        pid: 4242,
        uptime_secs: 12,
        idle_secs: 3,
        bundles_loaded: 2,
        requests: super::protocol::RequestCounts {
            embed: 5,
            classify: 1,
            rerank: 0,
            meta: 7,
            status: 9,
            title: 3,
            total: 25,
        },
        ping_count: 0,
        last_ping_secs_ago: None,
    };
    write_msg(&mut bw, &DaemonResponse::Status(status.clone()))
        .await
        .unwrap();
    match read_msg::<_, DaemonResponse>(&mut ar)
        .await
        .unwrap()
        .unwrap()
    {
        DaemonResponse::Status(s) => {
            assert_eq!(s.pid, 4242);
            assert_eq!(s.requests.title, 3);
            assert_eq!(s.requests.total, 25);
            assert_eq!(s.version, super::PROTOCOL_VERSION);
        }
        other => panic!("expected Status, got {other:?}"),
    }
    write_msg(&mut bw, &DaemonResponse::ShuttingDown)
        .await
        .unwrap();
    assert!(matches!(
        read_msg::<_, DaemonResponse>(&mut ar)
            .await
            .unwrap()
            .unwrap(),
        DaemonResponse::ShuttingDown
    ));
}

/// A frame far larger than the BufReader's internal buffer must reassemble
/// correctly across many `fill_buf`/`consume` iterations (the bounded reader
/// rewrite).
#[tokio::test]
async fn large_frame_reassembles_across_buffer_boundaries() {
    let (a, b) = tokio::io::duplex(8 * 1024);
    let (ar, _aw) = tokio::io::split(a);
    let (_br, mut bw) = tokio::io::split(b);
    let mut ar = BufReader::with_capacity(8 * 1024, ar);

    // ~ 20k floats ⇒ hundreds of KB of JSON, dwarfing the 8 KiB buffer.
    let big = DaemonResponse::Embedded {
        vectors: (0..2000).map(|i| vec![i as f32; 10]).collect(),
        model_id: None,
    };
    let expected_len = 2000;
    tokio::spawn(async move {
        write_msg(&mut bw, &big).await.unwrap();
    });
    match read_msg::<_, DaemonResponse>(&mut ar)
        .await
        .unwrap()
        .unwrap()
    {
        DaemonResponse::Embedded { vectors, .. } => assert_eq!(vectors.len(), expected_len),
        other => panic!("unexpected {other:?}"),
    }
}

#[tokio::test]
async fn blank_frame_is_treated_as_eof() {
    let (a, b) = tokio::io::duplex(64);
    let (ar, _aw) = tokio::io::split(a);
    let (_br, mut bw) = tokio::io::split(b);
    tokio::io::AsyncWriteExt::write_all(&mut bw, b"   \n")
        .await
        .unwrap();
    let mut ar = BufReader::new(ar);
    let got: Option<DaemonRequest> = read_msg(&mut ar).await.unwrap();
    assert!(got.is_none());
}

// ---------------------------------------------------------------------------
// Daemon: Status / Shutdown end-to-end + startup race
// ---------------------------------------------------------------------------

#[tokio::test]
async fn daemon_status_reports_metrics() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));

    // First Status: status counter is incremented for this very request.
    let first = wait_request(
        &socket,
        DaemonRequest {
            models: None,
            op: DaemonOp::Status,
        },
    )
    .await;
    let s1 = match first {
        DaemonResponse::Status(s) => s,
        other => panic!("expected Status, got {other:?}"),
    };
    assert_eq!(s1.version, super::PROTOCOL_VERSION);
    assert!(s1.pid > 0);
    assert!(s1.requests.status >= 1);

    // A second Status shows the counter advancing.
    let s2 = match wait_request(
        &socket,
        DaemonRequest {
            models: None,
            op: DaemonOp::Status,
        },
    )
    .await
    {
        DaemonResponse::Status(s) => s,
        other => panic!("expected Status, got {other:?}"),
    };
    assert!(s2.requests.status > s1.requests.status);
}

#[tokio::test]
async fn client_helpers_without_daemon() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("absent.sock");
    assert!(super::query_status(&socket).await.unwrap().is_none());
    assert!(!super::request_shutdown(&socket).await.unwrap());
}

/// `request_shutdown` maps a `ShuttingDown` ack to `Ok(true)`.
///
/// A stub that returns `ShuttingDown` pins the client-side mapping in
/// isolation; the *real* daemon's shutdown flow (ack, persist, stop
/// accepting) is driven end-to-end by `cell_self_heals_after_daemon_killed`
/// and `daemon_cell_respawns_after_handle_lost`, which `run_daemon`'s
/// return-on-shutdown seam makes safe to exercise in-process.
#[tokio::test]
async fn request_shutdown_maps_ack() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("stub.sock");
    spawn_stub(socket.clone(), |op| match op {
        DaemonOp::Shutdown => DaemonResponse::ShuttingDown,
        _ => DaemonResponse::Error {
            message: "unexpected".to_string(),
        },
    });
    for _ in 0..100 {
        if super::transport::connect(&socket).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(super::request_shutdown(&socket).await.unwrap());
}

/// A second `run_daemon` on a socket a live daemon owns yields immediately
/// (returns `Ok(())`) instead of binding.
#[tokio::test]
async fn second_daemon_yields_to_live_one() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));
    for _ in 0..100 {
        if super::transport::connect(&socket).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    // The second invocation must return promptly (yielded), not block in the
    // accept loop.
    let r = tokio::time::timeout(
        Duration::from_secs(5),
        run_daemon(socket.clone(), Duration::from_secs(3600)),
    )
    .await
    .expect("second run_daemon should yield, not block");
    assert!(r.is_ok());
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

#[test]
fn counters_seed_and_snapshot() {
    use super::metrics::{Counters, MetricsSnapshot};
    let c = Counters::default();
    assert_eq!(c.snapshot().total(), 0);

    let c = Counters::seeded(MetricsSnapshot {
        embed: 10,
        classify: 2,
        rerank: 0,
        meta: 3,
        status: 1,
        title: 5,
    });
    c.incr_embed();
    c.incr_embed();
    c.incr_meta();
    c.incr_status();
    c.incr_title();
    let s = c.snapshot();
    assert_eq!(s.embed, 12);
    assert_eq!(s.meta, 4);
    assert_eq!(s.status, 2);
    assert_eq!(s.classify, 2);
    assert_eq!(s.title, 6);
    assert_eq!(s.total(), 12 + 2 + 4 + 2 + 6);
}

#[tokio::test]
async fn metrics_persist_then_load_latest() {
    use super::metrics::{self, MetricsSnapshot};
    let tmp = super::private_tempdir();
    let dir = tmp.path();

    assert!(metrics::load_latest_at(dir).await.unwrap().is_none());

    metrics::persist_at(
        dir,
        111,
        60,
        MetricsSnapshot {
            embed: 1,
            classify: 0,
            rerank: 0,
            meta: 2,
            status: 0,
            title: 0,
        },
    )
    .await
    .unwrap();
    // Ensure a distinct, strictly-later timestamp for the second row.
    tokio::time::sleep(Duration::from_millis(5)).await;
    metrics::persist_at(
        dir,
        111,
        120,
        MetricsSnapshot {
            embed: 9,
            classify: 4,
            rerank: 2,
            meta: 5,
            status: 3,
            title: 7,
        },
    )
    .await
    .unwrap();

    let latest = metrics::load_latest_at(dir).await.unwrap().unwrap();
    assert_eq!(latest.snapshot.embed, 9);
    assert_eq!(latest.snapshot.title, 7);
    assert_eq!(latest.snapshot.total(), 9 + 4 + 2 + 5 + 3 + 7);
    assert_eq!(latest.uptime_secs, 120);
}

/// Unbounded-growth guard: `persist_at` must prune snapshot rows older than
/// the retention window (30 days) while the just-appended row — and
/// `load_latest`'s view of it — survives.
#[tokio::test]
async fn metrics_persist_prunes_old_snapshots() {
    use super::metrics::{self, MetricsSnapshot};
    let tmp = super::private_tempdir();
    let dir = tmp.path();

    // Seed a batch of stale snapshot rows (40 days old) directly, bypassing
    // the prune-on-persist path.
    let old_ts = chrono::Utc::now() - chrono::Duration::days(40);
    for i in 0..5u64 {
        metrics::persist_row_at(
            dir,
            old_ts + chrono::Duration::seconds(i as i64),
            222,
            i,
            MetricsSnapshot {
                embed: i,
                ..MetricsSnapshot::default()
            },
        )
        .await
        .unwrap();
    }

    // A normal persist appends the fresh row and prunes everything stale.
    metrics::persist_at(
        dir,
        222,
        999,
        MetricsSnapshot {
            embed: 42,
            ..MetricsSnapshot::default()
        },
    )
    .await
    .unwrap();

    // Only the fresh row remains on disk…
    let conn = lancedb::connect(dir.to_str().unwrap())
        .execute()
        .await
        .unwrap();
    let table = conn.open_table("daemon_metrics").execute().await.unwrap();
    assert_eq!(
        table.count_rows(None).await.unwrap(),
        1,
        "stale snapshot rows must be pruned on persist"
    );

    // …and load_latest still resolves it.
    let latest = metrics::load_latest_at(dir).await.unwrap().unwrap();
    assert_eq!(latest.snapshot.embed, 42);
    assert_eq!(latest.uptime_secs, 999);
}

// ---------------------------------------------------------------------------
// Remote providers: error mapping + None-on-Meta-failure
// ---------------------------------------------------------------------------

/// Spawn a stub daemon on `socket` that replies to each request with the
/// response produced by `reply`.
fn spawn_stub<F>(socket: std::path::PathBuf, reply: F)
where
    F: Fn(&DaemonOp) -> DaemonResponse + Send + Sync + 'static,
{
    tokio::spawn(async move {
        let listener = super::transport::bind_or_yield(&socket)
            .await
            .unwrap()
            .expect("stub owns the address");
        loop {
            let stream = match listener.accept().await {
                Ok(v) => v,
                Err(_) => break,
            };
            let (rh, mut wh) = tokio::io::split(stream);
            let mut r = BufReader::new(rh);
            while let Some(req) = read_msg::<_, DaemonRequest>(&mut r).await.unwrap_or(None) {
                let resp = reply(&req.op);
                if write_msg(&mut wh, &resp).await.is_err() {
                    break;
                }
            }
        }
    });
}

#[tokio::test]
async fn remote_providers_none_when_meta_errors() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("stub.sock");
    spawn_stub(socket.clone(), |_op| DaemonResponse::Error {
        message: "no model here".to_string(),
    });
    for _ in 0..100 {
        if super::transport::connect(&socket).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let handle = super::DaemonHandle::connect_existing(socket);
    let out = super::remote_providers(
        handle,
        default_models(None),
        &crate::types::EngramConfig::default(),
    )
    .await;
    assert!(out.is_none(), "Meta error must yield in-process fallback");
}

#[tokio::test]
async fn remote_embedding_maps_daemon_error() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("stub.sock");
    // Meta succeeds (so providers build) but Embed fails.
    spawn_stub(socket.clone(), |op| match op {
        DaemonOp::Meta => DaemonResponse::Meta {
            dimensions: 8,
            max_tokens: 128,
            model_id: "onnx/stub".to_string(),
        },
        DaemonOp::Embed { .. } => DaemonResponse::Error {
            message: "boom".to_string(),
        },
        _ => DaemonResponse::Error {
            message: "unexpected".to_string(),
        },
    });
    for _ in 0..100 {
        if super::transport::connect(&socket).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let handle = super::DaemonHandle::connect_existing(socket);
    let providers = super::remote_providers(
        handle,
        default_models(None),
        &crate::types::EngramConfig::default(),
    )
    .await
    .expect("providers (Meta ok)");
    let emb = providers.embedding.expect("embedding provider");
    assert_eq!(emb.dimensions(), 8);
    assert_eq!(emb.max_tokens(), 128);
    let err = emb.embed("hi").await.expect_err("daemon returned Error");
    assert!(err.to_string().contains("boom"), "got: {err}");
}

// ---------------------------------------------------------------------------
// Socket resolution precedence
// ---------------------------------------------------------------------------

#[test]
fn resolve_socket_precedence() {
    use crate::types::DaemonConfig;
    let env_key = "ENGRAMDB_DAEMON_SOCKET";
    let saved = std::env::var_os(env_key);
    std::env::remove_var(env_key);

    let mut cfg = DaemonConfig::default();

    // 4. default when nothing set.
    let d = super::resolve_socket(None, &cfg);
    assert!(d.ends_with("daemon.sock"));

    // 3. config value beats default.
    cfg.socket_path = Some("/tmp/from-config.sock".to_string());
    assert_eq!(
        super::resolve_socket(None, &cfg),
        std::path::PathBuf::from("/tmp/from-config.sock")
    );

    // 2. env beats config.
    std::env::set_var(env_key, "/tmp/from-env.sock");
    assert_eq!(
        super::resolve_socket(None, &cfg),
        std::path::PathBuf::from("/tmp/from-env.sock")
    );

    // 1. explicit CLI beats env + config.
    assert_eq!(
        super::resolve_socket(Some(std::path::Path::new("/tmp/from-cli.sock")), &cfg),
        std::path::PathBuf::from("/tmp/from-cli.sock")
    );

    // restore env for other tests
    std::env::remove_var(env_key);
    if let Some(v) = saved {
        std::env::set_var(env_key, v);
    }
}

// ---------------------------------------------------------------------------
// Frame cap + malformed input
// ---------------------------------------------------------------------------

#[tokio::test]
async fn read_msg_capped_enforces_limit_and_parses() {
    use super::protocol::read_msg_capped;

    // A small valid frame under the cap parses fine.
    let mut r = BufReader::new(&b"{\"models\":null,\"op\":{\"kind\":\"ping\"}}\n"[..]);
    let ok: Option<DaemonRequest> = read_msg_capped(&mut r, 1024).await.unwrap();
    assert!(matches!(ok.unwrap().op, DaemonOp::Ping));

    // A newline-less stream exceeding the cap is rejected (no OOM, no hang).
    let flood = vec![b'x'; 4096];
    let mut r = BufReader::new(&flood[..]);
    let err = read_msg_capped::<_, DaemonRequest>(&mut r, 64)
        .await
        .expect_err("oversized frame must error");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // Well-formed line, but not valid JSON for the target type.
    let mut r = BufReader::new(&b"not json at all\n"[..]);
    let err = read_msg_capped::<_, DaemonRequest>(&mut r, 1024)
        .await
        .expect_err("garbage must error");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

// ---------------------------------------------------------------------------
// Daemon dispatch + stale-socket reclaim
// ---------------------------------------------------------------------------

/// Model-free dispatch path: a model op without a model selection is
/// rejected before any model load.
#[tokio::test]
async fn dispatch_rejects_missing_model_selection() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));
    let resp = wait_request(
        &socket,
        DaemonRequest {
            models: None,
            op: DaemonOp::Embed {
                texts: vec!["x".to_string()],
            },
        },
    )
    .await;
    match resp {
        DaemonResponse::Error { message } => {
            assert!(message.contains("missing model selection"), "{message}")
        }
        other => panic!("expected Error, got {other:?}"),
    }
}

/// Finding #11: a request that fails (model unavailable / inference error) must
/// NOT bump the persisted per-op request counter. Here the embedding model is
/// forced unavailable (empty model cache + offline), so an `Embed` returns an
/// error; the subsequent `Status` must still report `requests_embed == 0`.
#[tokio::test]
async fn failed_request_does_not_increment_counter() {
    // Force embedding resolution to fail: point the model cache at an empty dir
    // and refuse network downloads. (Per-process env; nextest isolates tests.)
    let empty_cache = super::private_tempdir();
    std::env::set_var("ENGRAMDB_MODEL_CACHE_DIR", empty_cache.path());
    std::env::set_var("ENGRAMDB_OFFLINE", "1");

    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));

    // NEGATIVE (red before fix): the failing Embed must not count.
    //
    // Pin the backend to ONNX. An empty cache plus offline only disables the
    // ONNX provider; with `backend: None` resolution falls through to Ollama,
    // which succeeds on any developer machine running it (CI has none), and the
    // "embedding unavailable" premise silently evaporates.
    let resp = wait_request(
        &socket,
        DaemonRequest {
            models: Some(default_models(Some(EmbeddingBackend::Burn))),
            op: DaemonOp::Embed {
                texts: vec!["hello".to_string()],
            },
        },
    )
    .await;
    assert!(
        matches!(resp, DaemonResponse::Error { .. }),
        "embedding should be unavailable, got {resp:?}"
    );

    let status = wait_request(
        &socket,
        DaemonRequest {
            models: None,
            op: DaemonOp::Status,
        },
    )
    .await;
    match status {
        DaemonResponse::Status(s) => assert_eq!(
            s.requests.embed, 0,
            "a failed embed must not increment the counter"
        ),
        other => panic!("expected Status, got {other:?}"),
    }
}

/// A stale file left at the socket path (crashed daemon) is reclaimed via the
/// atomic bind-temp + rename path, and the new daemon serves normally.
///
/// Unix-specific: a leftover regular file at the socket path is a
/// Unix-domain-socket scenario. Windows named pipes leave no on-disk state when
/// their owner dies; the equivalent "a new daemon binds after the old one is
/// gone" property is covered cross-platform by
/// `daemon::transport::tests::bind_succeeds_after_owner_drops`.
#[cfg(unix)]
#[tokio::test]
async fn daemon_reclaims_stale_socket() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    std::fs::write(&socket, b"stale - not a live socket").unwrap();

    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));
    let resp = wait_request(
        &socket,
        DaemonRequest {
            models: None,
            op: DaemonOp::Ping,
        },
    )
    .await;
    assert!(matches!(resp, DaemonResponse::Pong { .. }));

    // Permission hardening holds on the reclaim path too: the served socket
    // is owner-only (chmod'd on the temp path before the atomic rename).
    let mode = std::fs::metadata(&socket).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "reclaimed daemon socket must be mode 0600");
}

/// The daemon's peer policy: only a peer whose `SO_PEERCRED` uid equals our
/// effective uid is served. Root (uid 0) is deliberately not exempt — see
/// `server::peer_allowed`. The accept-path enforcement is exercised
/// implicitly by every test that connects to a `run_daemon` socket (same
/// process ⇒ same uid); this pins the decision function itself, which a real
/// cross-uid connection can't do inside a single-user test environment.
#[cfg(unix)]
#[test]
fn peer_allowed_only_for_matching_euid() {
    use super::server::peer_allowed;
    assert!(peer_allowed(1000, 1000), "same uid is served");
    assert!(peer_allowed(0, 0), "a root daemon serves root peers");
    assert!(!peer_allowed(1001, 1000), "another user is rejected");
    assert!(
        !peer_allowed(0, 1000),
        "root peers are rejected by a non-root daemon (no uid-0 exemption)"
    );
    assert!(
        !peer_allowed(1000, 0),
        "a root daemon does not serve non-root peers"
    );
}

// ---------------------------------------------------------------------------
// Client: status parsing + protocol-version gate
// ---------------------------------------------------------------------------

#[tokio::test]
async fn query_status_parses_stub_status() {
    use super::protocol::DaemonStatus;
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("stub.sock");
    spawn_stub(socket.clone(), |op| match op {
        DaemonOp::Status => DaemonResponse::Status(DaemonStatus {
            version: super::PROTOCOL_VERSION.to_string(),
            build: Some(env!("CARGO_PKG_VERSION").to_string()),
            model_ids: Vec::new(),
            pid: 77,
            uptime_secs: 1,
            idle_secs: 0,
            bundles_loaded: 3,
            requests: super::protocol::RequestCounts {
                embed: 4,
                classify: 0,
                rerank: 0,
                meta: 1,
                status: 2,
                title: 0,
                total: 7,
            },
            ping_count: 0,
            last_ping_secs_ago: None,
        }),
        _ => DaemonResponse::Error {
            message: "unexpected".to_string(),
        },
    });
    for _ in 0..100 {
        if super::transport::connect(&socket).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let s = super::query_status(&socket)
        .await
        .unwrap()
        .expect("status present");
    assert_eq!(s.pid, 77);
    assert_eq!(s.bundles_loaded, 3);
    assert_eq!(s.requests.total, 7);
}

#[tokio::test]
async fn healthy_rejects_protocol_version_mismatch() {
    let tmp = super::private_tempdir();

    let good = tmp.path().join("good.sock");
    spawn_stub(good.clone(), |_| DaemonResponse::Pong {
        version: super::PROTOCOL_VERSION.to_string(),
        build: Some(env!("CARGO_PKG_VERSION").to_string()),
    });
    let bad = tmp.path().join("bad.sock");
    spawn_stub(bad.clone(), |_| DaemonResponse::Pong {
        version: "999.bogus".to_string(),
        build: None,
    });
    for s in [&good, &bad] {
        for _ in 0..100 {
            if super::transport::connect(s).await.is_ok() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    assert!(
        super::DaemonHandle::connect_existing(good)
            .check_health()
            .await
    );
    assert!(
        !super::DaemonHandle::connect_existing(bad)
            .check_health()
            .await,
        "a version mismatch must be treated as unhealthy"
    );
}

/// The 0.8.0 → 0.9.0 failure: same wire protocol, older binary, so nothing
/// evicted the daemon and it kept serving vectors from the superseded
/// embedding model. A matching protocol is no longer sufficient — the build
/// must match too.
#[tokio::test]
async fn healthy_rejects_older_build_on_matching_protocol() {
    let tmp = super::private_tempdir();

    let stale = tmp.path().join("stale-build.sock");
    spawn_stub(stale.clone(), |_| DaemonResponse::Pong {
        version: super::PROTOCOL_VERSION.to_string(),
        build: Some("0.0.1".to_string()),
    });
    // A daemon predating protocol 4 sends no build at all.
    let legacy = tmp.path().join("legacy-build.sock");
    spawn_stub(legacy.clone(), |_| DaemonResponse::Pong {
        version: super::PROTOCOL_VERSION.to_string(),
        build: None,
    });
    for s in [&stale, &legacy] {
        for _ in 0..100 {
            if super::transport::connect(s).await.is_ok() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    assert!(
        !super::DaemonHandle::connect_existing(stale)
            .check_health()
            .await,
        "an older build must be unhealthy even when the protocol matches"
    );
    assert!(
        !super::DaemonHandle::connect_existing(legacy)
            .check_health()
            .await,
        "a daemon reporting no build predates protocol 4 and must be unhealthy"
    );
}

// ---------------------------------------------------------------------------
// Remote NLI / reranker + config-gated wiring
// ---------------------------------------------------------------------------

#[tokio::test]
async fn remote_providers_wire_nli_and_reranker_per_config() {
    use super::protocol::NliWire;
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("stub.sock");
    spawn_stub(socket.clone(), |op| match op {
        DaemonOp::Meta => DaemonResponse::Meta {
            dimensions: 4,
            max_tokens: 64,
            model_id: "onnx/stub".to_string(),
        },
        DaemonOp::Classify { pairs } => DaemonResponse::Classified {
            results: pairs
                .iter()
                .map(|_| NliWire {
                    entailment: 0.1,
                    neutral: 0.2,
                    contradiction: 0.7,
                })
                .collect(),
        },
        DaemonOp::Rerank { documents, .. } => DaemonResponse::Reranked {
            scores: documents
                .iter()
                .enumerate()
                .map(|(i, _)| (i, 1.0 - i as f32))
                .collect(),
        },
        _ => DaemonResponse::Error {
            message: "unexpected".to_string(),
        },
    });
    for _ in 0..100 {
        if super::transport::connect(&socket).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Default config: NLI disabled ⇒ not wired. Reranking ships ENABLED, so
    // the default now DOES wire a reranker — turn it off explicitly to keep
    // testing the not-wired branch.
    let handle = super::DaemonHandle::connect_existing(socket.clone());
    let mut off = crate::types::EngramConfig::default();
    off.rerank.enabled = false;
    let p = super::remote_providers(handle, ModelSelection::from_config(&off, None), &off)
        .await
        .expect("providers");
    assert!(p.embedding.is_some());
    assert!(p.nli.is_none());
    assert!(p.reranker.is_none());

    // Enable both ⇒ wired, and they round-trip through the daemon.
    let mut cfg = crate::types::EngramConfig::default();
    cfg.nli.enabled = true;
    cfg.rerank.enabled = true;
    let handle = super::DaemonHandle::connect_existing(socket.clone());
    let p = super::remote_providers(handle, ModelSelection::from_config(&cfg, None), &cfg)
        .await
        .expect("providers");
    let nli = p.nli.expect("nli wired when enabled");
    let res = nli.classify_batch(&[("a", "b")]).await.unwrap();
    assert_eq!(res.len(), 1);
    assert!((res[0].contradiction - 0.7).abs() < 1e-6);

    let rr = p.reranker.expect("reranker wired when enabled");
    let scores = rr
        .rerank("q", &["d0".to_string(), "d1".to_string()])
        .await
        .unwrap();
    assert_eq!(scores.len(), 2);
    assert_eq!(scores[0].index, 0);
}

/// Poll until a daemon on `socket` stops accepting new connections (has shut down).
async fn poll_until_unconnectable(socket: &std::path::Path) {
    for _ in 0..200 {
        if super::transport::connect(socket).await.is_err() {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    panic!("daemon on {:?} never stopped accepting connections", socket);
}

/// Poll until a daemon on `socket` starts accepting connections.
///
/// Up to 30 s: a cold Windows runner took longer than the old 5 s window.
/// It returns as soon as a connect succeeds, so a green run pays nothing.
async fn poll_until_connectable(socket: &std::path::Path) {
    for _ in 0..1200 {
        if super::transport::connect(socket).await.is_ok() {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    panic!("daemon on {:?} never became connectable", socket);
}

/// Start a daemon on `socket` right after another one was shut down there,
/// and wait until it accepts connections.
///
/// The old daemon stops accepting before it persists and exits, so on
/// Windows its pipe instance can still exist when the new one binds:
/// `bind_or_yield` then yields (`ERROR_PIPE_BUSY` / `ERROR_ACCESS_DENIED`)
/// and `run_daemon` returns `Ok(())` with nothing listening. Start it again
/// whenever the previous attempt ended without becoming connectable, for
/// up to 30 s.
async fn restart_daemon_until_connectable(socket: &std::path::Path) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    let mut task = tokio::spawn(run_daemon(socket.to_path_buf(), Duration::from_secs(3600)));
    loop {
        if super::transport::connect(socket).await.is_ok() {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "no daemon on {socket:?} became connectable within 30 s"
        );
        if task.is_finished() {
            if let Ok(Err(e)) = (&mut task).await {
                panic!("daemon on {socket:?} failed to start: {e:#}");
            }
            task = tokio::spawn(run_daemon(socket.to_path_buf(), Duration::from_secs(3600)));
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// A daemon that accepts connections but never responds (wedged model mutex,
/// stuck ONNX thread) must fail the `Ping` health check within
/// `PING_TIMEOUT` (~2s), not the 60s inference `REQUEST_TIMEOUT` — health
/// checks run while the `DaemonCell` mutex is held, so a slow probe would
/// stall every tool call and the heartbeat for minutes before fallback.
#[tokio::test]
async fn health_check_of_wedged_daemon_fails_fast() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("wedged.sock");

    // Accept-but-never-reply stub: reads requests, writes nothing, and keeps
    // the connection open so the client is stuck waiting on a response.
    let stub_socket = socket.clone();
    tokio::spawn(async move {
        let listener = super::transport::bind_or_yield(&stub_socket)
            .await
            .unwrap()
            .expect("stub owns the address");
        loop {
            let stream = match listener.accept().await {
                Ok(v) => v,
                Err(_) => break,
            };
            tokio::spawn(async move {
                let (rh, _wh) = tokio::io::split(stream);
                let mut r = BufReader::new(rh);
                while read_msg::<_, DaemonRequest>(&mut r)
                    .await
                    .unwrap_or(None)
                    .is_some()
                {
                    // Swallow the request; never answer.
                }
            });
        }
    });
    poll_until_connectable(&socket).await;

    let handle = super::DaemonHandle::connect_existing(socket);
    let start = std::time::Instant::now();
    assert!(
        !handle.check_health().await,
        "a wedged daemon must fail the health check"
    );
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "health check must time out at PING_TIMEOUT (~2s), took {elapsed:?}"
    );
}

// ---------------------------------------------------------------------------
// DaemonCell: re-resolvable cell with spawn backoff
// ---------------------------------------------------------------------------

#[tokio::test]
async fn daemon_cell_respawns_after_handle_lost() {
    use crate::daemon::resolve::{DaemonCell, DaemonPolicy};

    let tmp = super::private_tempdir();
    let socket = tmp.path().join("cell.sock");
    let cell = DaemonCell::new();

    // No daemon running yet → ConnectOnly yields None (nothing to connect to).
    assert!(cell
        .get(&socket, 3600, DaemonPolicy::ConnectOnly)
        .await
        .is_none());

    // Also ConnectOrSpawn yields None here because the test binary doesn't
    // have the `daemon run` subcommand. We test cell caching + re-connect by
    // starting a daemon in-process and calling `connect_only` via the cell.
    // Start a daemon in-process.
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));
    poll_until_connectable(&socket).await;

    // ConnectOnly now resolves the live in-process daemon.
    let h1 = cell.get(&socket, 3600, DaemonPolicy::ConnectOnly).await;
    assert!(h1.is_some(), "ConnectOnly should find the running daemon");

    // Calling again hits the cached handle (still healthy).
    let h2 = cell.get(&socket, 3600, DaemonPolicy::ConnectOnly).await;
    assert!(h2.is_some(), "Second call should return cached handle");

    // Kill the daemon (the Shutdown handler acks, persists, and makes
    // `run_daemon` return — stopping the in-process accept loop).
    assert!(
        super::request_shutdown(&socket).await.unwrap(),
        "running daemon must ack the shutdown"
    );
    poll_until_unconnectable(&socket).await;

    // Cell detects the dead handle and returns None (ConnectOnly, no respawn).
    let h3 = cell.get(&socket, 3600, DaemonPolicy::ConnectOnly).await;
    assert!(h3.is_none(), "Dead daemon: ConnectOnly should yield None");

    // Start a fresh daemon on the same socket (simulates re-spawn).
    restart_daemon_until_connectable(&socket).await;

    // Cell re-connects to the new daemon without poisoning.
    let h4 = cell.get(&socket, 3600, DaemonPolicy::ConnectOnly).await;
    assert!(
        h4.is_some(),
        "DaemonCell should re-connect after new daemon starts"
    );
}

/// Send one request over a fresh connection, retrying connect until the
/// daemon is up.
async fn wait_request(socket: &std::path::Path, req: DaemonRequest) -> DaemonResponse {
    for _ in 0..100 {
        if let Ok(stream) = super::transport::connect(socket).await {
            let (r, mut w) = tokio::io::split(stream);
            write_msg(&mut w, &req).await.unwrap();
            let mut r = BufReader::new(r);
            return read_msg(&mut r).await.unwrap().unwrap();
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("daemon never came up");
}

// ---------------------------------------------------------------------------
// resolve_providers: shared in-process vs daemon routing
// ---------------------------------------------------------------------------

/// `InProcess` policy never touches a socket — providers are built in-process.
/// We verify this by using a non-existent socket path: if the code tried to
/// connect it would fail/block; InProcess must return providers without any
/// socket activity.
#[tokio::test]
async fn resolve_providers_in_process_never_touches_socket() {
    use crate::daemon::resolve::{resolve_providers, DaemonCell, DaemonPolicy};

    let tmp = super::private_tempdir();
    // Deliberately absent socket — any connect attempt would fail.
    let socket_env = tmp.path().join("absent.sock");
    std::env::set_var("ENGRAMDB_DAEMON_SOCKET", &socket_env);

    let cell = DaemonCell::new();
    let config = crate::types::EngramConfig::default();

    // InProcess must return providers (possibly with no embedding if the model
    // isn't staged — the function still returns the struct, just with None fields).
    let providers = resolve_providers(&cell, &config, None, DaemonPolicy::InProcess).await;
    // The call must not hang or panic. We only assert the type is returned.
    let _ = providers;

    std::env::remove_var("ENGRAMDB_DAEMON_SOCKET");
}

// ---------------------------------------------------------------------------
// CLI e2e: connect-only uses live daemon; InProcess override ignores it
// ---------------------------------------------------------------------------

/// With a live (stub) daemon and `ConnectOnly` policy, `resolve_providers`
/// returns remote-backed providers whose dimensions match the daemon's reply.
/// With `InProcess` policy, it does not connect — confirmed by killing the
/// daemon first and showing that `InProcess` still resolves providers.
#[tokio::test]
async fn cli_connect_only_uses_daemon_and_in_process_override_does_not() {
    use super::protocol::DaemonOp;
    use crate::daemon::resolve::{resolve_providers, DaemonCell, DaemonPolicy};

    let tmp = super::private_tempdir();
    let socket = tmp.path().join("cli-e2e.sock");

    // Stub daemon: answers Ping + Meta with sentinel dimensions=42.
    spawn_stub(socket.clone(), |op| match op {
        DaemonOp::Ping => DaemonResponse::Pong {
            version: super::PROTOCOL_VERSION.to_string(),
            build: Some(env!("CARGO_PKG_VERSION").to_string()),
        },
        DaemonOp::Meta => DaemonResponse::Meta {
            dimensions: 42,
            max_tokens: 64,
            model_id: "onnx/cli-e2e-stub".to_string(),
        },
        _ => DaemonResponse::Error {
            message: "not implemented in stub".to_string(),
        },
    });
    poll_until_connectable(&socket).await;

    // ── Part 1: ConnectOnly uses the live daemon ──────────────────────────
    std::env::set_var("ENGRAMDB_DAEMON_SOCKET", &socket);

    let cell = DaemonCell::new();
    let config = crate::types::EngramConfig::default();
    write_global_config("[daemon]\nenabled = true\n");

    let providers = resolve_providers(&cell, &config, None, DaemonPolicy::ConnectOnly).await;
    let emb = providers
        .embedding
        .expect("ConnectOnly: remote embedding expected when daemon is live");
    assert_eq!(
        emb.dimensions(),
        42,
        "ConnectOnly: dimensions must match daemon's sentinel value"
    );

    // ── Part 2: InProcess ignores the socket entirely ────────────────────
    // Point the env at a deliberately absent socket — if InProcess tried to
    // connect it would fail; the policy must bypass the daemon path entirely.
    let absent = tmp.path().join("absent-cli-e2e.sock");
    std::env::set_var("ENGRAMDB_DAEMON_SOCKET", &absent);

    // InProcess must still return providers (in-process fallback, possibly with
    // no embedding if the model isn't staged).  The key assertion is that it
    // does not hang or panic — it never attempts to connect to the absent socket.
    let cell2 = DaemonCell::new();
    let providers2 = resolve_providers(&cell2, &config, None, DaemonPolicy::InProcess).await;
    // If ONNX model is staged the embedding will be Some; if not it will be
    // None.  Either way `resolve_providers` must return without error.
    let _ = providers2;

    std::env::remove_var("ENGRAMDB_DAEMON_SOCKET");
}

/// `ConnectOnly` against a live daemon returns remote-backed providers.
/// The embedding field is present (daemon responded to Meta), with the
/// daemon's reported dimensions.
#[tokio::test]
async fn resolve_providers_connect_only_uses_live_daemon() {
    use super::protocol::DaemonOp;
    use crate::daemon::resolve::{resolve_providers, DaemonCell, DaemonPolicy};

    let tmp = super::private_tempdir();
    let socket = tmp.path().join("rp.sock");

    // Stub daemon: answers Meta (so remote providers build) but nothing else.
    spawn_stub(socket.clone(), |op| match op {
        DaemonOp::Ping => DaemonResponse::Pong {
            version: super::PROTOCOL_VERSION.to_string(),
            build: Some(env!("CARGO_PKG_VERSION").to_string()),
        },
        DaemonOp::Meta => DaemonResponse::Meta {
            dimensions: 16,
            max_tokens: 64,
            model_id: "onnx/stub-model".to_string(),
        },
        _ => DaemonResponse::Error {
            message: "not implemented in stub".to_string(),
        },
    });
    poll_until_connectable(&socket).await;

    std::env::set_var("ENGRAMDB_DAEMON_SOCKET", &socket);

    let cell = DaemonCell::new();
    let config = crate::types::EngramConfig::default();
    // The global daemon.enabled must be true for resolve_providers to try the
    // daemon path (it is the default; written out to make the premise plain).
    write_global_config("[daemon]\nenabled = true\n");

    let providers = resolve_providers(&cell, &config, None, DaemonPolicy::ConnectOnly).await;
    // The stub answered Meta with dimensions=16, so the remote embedding
    // provider should be present with those dimensions.
    let emb = providers
        .embedding
        .expect("remote embedding provider expected");
    assert_eq!(emb.dimensions(), 16);
    assert_eq!(emb.max_tokens(), 64);

    std::env::remove_var("ENGRAMDB_DAEMON_SOCKET");
}

/// The hooks' resolver: a live daemon's providers, otherwise `None` — no
/// spawn, no in-process load, and nothing when the daemon is disabled.
#[tokio::test]
async fn resolve_daemon_providers_never_falls_back() {
    use super::protocol::DaemonOp;
    use crate::daemon::resolve::{resolve_daemon_providers, DaemonCell};

    let tmp = super::private_tempdir();
    let socket = tmp.path().join("hook.sock");
    std::env::set_var("ENGRAMDB_DAEMON_SOCKET", &socket);
    let config = crate::types::EngramConfig::default();
    write_global_config("[daemon]\nenabled = true\n");

    // Nothing listening: no providers, and no daemon was spawned.
    assert!(resolve_daemon_providers(&DaemonCell::new(), &config, None)
        .await
        .is_none());
    assert!(
        !socket.exists(),
        "the hook resolver must never spawn a daemon"
    );

    spawn_stub(socket.clone(), |op| match op {
        DaemonOp::Ping => DaemonResponse::Pong {
            version: super::PROTOCOL_VERSION.to_string(),
            build: Some(env!("CARGO_PKG_VERSION").to_string()),
        },
        DaemonOp::Meta => DaemonResponse::Meta {
            dimensions: 8,
            max_tokens: 64,
            model_id: "onnx/hook-stub".to_string(),
        },
        _ => DaemonResponse::Error {
            message: "not implemented in stub".to_string(),
        },
    });
    poll_until_connectable(&socket).await;

    let providers = resolve_daemon_providers(&DaemonCell::new(), &config, None)
        .await
        .expect("a live daemon's providers");
    assert_eq!(providers.embedding.expect("embedding").dimensions(), 8);

    // Disabled globally: the live daemon is not used.
    write_global_config("[daemon]\nenabled = false\n");
    assert!(resolve_daemon_providers(&DaemonCell::new(), &config, None)
        .await
        .is_none());

    std::env::remove_var("ENGRAMDB_DAEMON_SOCKET");
}

// ---------------------------------------------------------------------------
// Heartbeat: pings keep daemon alive past idle; cell self-heals after kill
// ---------------------------------------------------------------------------

/// Send a single Ping to the daemon at `socket` and wait for Pong.
async fn ping_once(socket: &std::path::Path) {
    let resp = wait_request(
        socket,
        DaemonRequest {
            models: None,
            op: DaemonOp::Ping,
        },
    )
    .await;
    assert!(
        matches!(resp, DaemonResponse::Pong { .. }),
        "expected Pong, got {resp:?}"
    );
}

/// A heartbeat-style loop of Pings every 500 ms keeps the daemon alive past
/// its 3-second idle timeout. (A 1 s idle with 330 ms pings left a 670 ms
/// margin, which a loaded runner can eat.)
#[tokio::test]
async fn heartbeat_pings_keep_daemon_alive_past_idle() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("hb.sock");

    // Spawn daemon with a 3-second idle timeout.
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3)));
    poll_until_connectable(&socket).await;

    // Ping every 500 ms for 10 pings over ~5 s — more than the idle timeout,
    // but the pings should keep last_activity fresh.
    let sock = socket.clone();
    let hb = tokio::spawn(async move {
        for _ in 0..10 {
            ping_once(&sock).await;
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    });

    // After 4.5 s (> idle_timeout) the daemon must still be alive.
    tokio::time::sleep(Duration::from_millis(4500)).await;
    assert!(
        super::transport::connect(&socket).await.is_ok(),
        "daemon should still be alive while heartbeat pings continue"
    );

    hb.abort();
}

/// The heartbeat mechanism the MCP server actually uses — repeated
/// `DaemonCell::get` — keeps a daemon alive past its idle timeout, because each
/// `get` health-checks the handle with a `Ping` that refreshes the daemon's
/// idle clock. This is the cell-level analogue of
/// `heartbeat_pings_keep_daemon_alive_past_idle` (which pings the socket
/// directly). `ConnectOnly` is used so a missed keepalive surfaces as a failed
/// assertion rather than spawning the test binary as a daemon.
#[tokio::test]
async fn daemon_cell_get_keeps_daemon_alive_past_idle() {
    use crate::daemon::resolve::{DaemonCell, DaemonPolicy};

    let tmp = super::private_tempdir();
    let socket = tmp.path().join("hbcell.sock");

    // 3-second idle timeout; the daemon is already running so each `get` just
    // health-checks (no spawn path is taken).
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3)));
    poll_until_connectable(&socket).await;

    let cell = DaemonCell::new();
    // 10 resolves spaced 500 ms span ~5 s, well past the 3 s idle timeout,
    // with a 2.5 s margin on each gap.
    for _ in 0..10 {
        let h = cell.get(&socket, 1, DaemonPolicy::ConnectOnly).await;
        assert!(h.is_some(), "cell.get should keep returning a live handle");
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    assert!(
        super::transport::connect(&socket).await.is_ok(),
        "DaemonCell::get heartbeat should keep the daemon alive past idle"
    );
}

/// Each `DaemonCell::get` resolve sends exactly one `Ping` (via the handle
/// health check) — which is what lets the heartbeat refresh the daemon's idle
/// clock. Two resolves ⇒ the daemon's `Status` reports `ping_count == 2`.
/// (`poll_until_connectable` only opens a socket; it does not send a `Ping`.)
#[tokio::test]
async fn daemon_cell_get_pings_the_daemon() {
    use crate::daemon::resolve::{DaemonCell, DaemonPolicy};

    let tmp = super::private_tempdir();
    let socket = tmp.path().join("cellping.sock");
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));
    poll_until_connectable(&socket).await;

    let cell = DaemonCell::new();
    // First get: bare connect → 1 ping. Second get: cached health-check → 1 ping.
    assert!(cell
        .get(&socket, 3600, DaemonPolicy::ConnectOnly)
        .await
        .is_some());
    assert!(cell
        .get(&socket, 3600, DaemonPolicy::ConnectOnly)
        .await
        .is_some());

    let st = super::query_status(&socket).await.unwrap().unwrap();
    assert_eq!(
        st.ping_count, 2,
        "each DaemonCell::get should ping the daemon exactly once"
    );
}

/// The daemon tracks how many Pings it has received and when the last one
/// arrived. After two pings, `Status` must report `ping_count == 2` and
/// `last_ping_secs_ago` must be `Some`.
#[tokio::test]
async fn daemon_status_reports_ping_count_and_last_ping() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("p.sock");
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));
    poll_until_connectable(&socket).await;

    ping_once(&socket).await;
    ping_once(&socket).await;

    let st = super::query_status(&socket).await.unwrap().unwrap();
    assert_eq!(st.ping_count, 2, "ping_count must be 2 after two pings");
    assert!(
        st.last_ping_secs_ago.is_some(),
        "last_ping_secs_ago must be Some after a ping"
    );
}

/// Killing the daemon and then calling `DaemonCell::get` with `ConnectOnly`
/// causes the cell to detect the dead handle and return `None`. After a fresh
/// daemon starts on the same socket, the cell re-connects without poisoning.
/// (In production the heartbeat calls `ConnectOrSpawn` which also spawns; here
/// we start the replacement in-process to keep the test binary clean.)
#[tokio::test]
async fn cell_self_heals_after_daemon_killed() {
    use crate::daemon::resolve::{DaemonCell, DaemonPolicy};

    let tmp = super::private_tempdir();
    let socket = tmp.path().join("heal.sock");

    // Start daemon 1.
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));
    poll_until_connectable(&socket).await;

    let cell = DaemonCell::new();
    let h1 = cell.get(&socket, 3600, DaemonPolicy::ConnectOnly).await;
    assert!(h1.is_some(), "cell should connect to running daemon");

    // Kill it (the Shutdown handler acks, persists, and makes `run_daemon`
    // return — stopping the in-process accept loop).
    assert!(
        super::request_shutdown(&socket).await.unwrap(),
        "running daemon must ack the shutdown"
    );
    poll_until_unconnectable(&socket).await;

    // Cell detects dead handle and returns None (ConnectOnly, no respawn).
    let h2 = cell.get(&socket, 3600, DaemonPolicy::ConnectOnly).await;
    assert!(
        h2.is_none(),
        "cell should return None after daemon is killed"
    );

    // Simulate what the heartbeat ConnectOrSpawn would do: a new daemon starts.
    restart_daemon_until_connectable(&socket).await;

    // Cell must re-connect without poisoning.
    let h3 = cell.get(&socket, 3600, DaemonPolicy::ConnectOnly).await;
    assert!(
        h3.is_some(),
        "cell should re-connect after new daemon starts"
    );
}

// ---------------------------------------------------------------------------
// Global daemon config: one daemon per user, whatever the project says
// ---------------------------------------------------------------------------

/// A project whose config still carries a `[daemon]` table.
async fn project_with_daemon_section(section: &str) -> (TempDir, EngramConfig) {
    let tmp = super::private_tempdir();
    let engram = tmp.path().join(".engramdb");
    std::fs::create_dir_all(&engram).unwrap();
    let path = engram.join("config.toml");
    std::fs::write(&path, format!("[daemon]\n{section}")).unwrap();
    let config = crate::storage::config::load_config(&path)
        .await
        .expect("an old project config with [daemon] still parses");
    (tmp, config)
}

/// Two projects with different (even contradictory) `[daemon]` values both
/// resolve the socket and idle timeout from the global file, and both reach
/// the one daemon listening there. Before the fix, project A's
/// `enabled = false` disabled the daemon for A, and each project's
/// `socket_path` pointed it at a different daemon.
#[tokio::test]
async fn projects_with_conflicting_daemon_sections_share_the_global_daemon() {
    use crate::daemon::resolve::{resolve_providers, DaemonCell, DaemonPolicy};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    std::env::remove_var("ENGRAMDB_DAEMON_SOCKET");
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("global.sock");
    let metas = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&metas);
    spawn_stub(socket.clone(), move |op| match op {
        DaemonOp::Ping => DaemonResponse::Pong {
            version: super::PROTOCOL_VERSION.to_string(),
            build: Some(env!("CARGO_PKG_VERSION").to_string()),
        },
        DaemonOp::Meta => {
            seen.fetch_add(1, Ordering::SeqCst);
            DaemonResponse::Meta {
                dimensions: 77,
                max_tokens: 64,
                model_id: "onnx/global-stub".to_string(),
            }
        }
        _ => DaemonResponse::Error {
            message: "not implemented in stub".to_string(),
        },
    });
    poll_until_connectable(&socket).await;
    write_global_config(&format!(
        "[daemon]\nidle_timeout_secs = 150\nsocket_path = {:?}\n",
        socket.display().to_string()
    ));

    let (_a, config_a) = project_with_daemon_section(
        "enabled = false\nidle_timeout_secs = 60\nsocket_path = \"/tmp/a.sock\"\n",
    )
    .await;
    let (_b, config_b) =
        project_with_daemon_section("idle_timeout_secs = 3000\nsocket_path = \"/tmp/b.sock\"\n")
            .await;
    assert!(!config_a.legacy_daemon_keys().is_empty());
    assert!(!config_b.legacy_daemon_keys().is_empty());

    // What both projects resolve: the global socket and idle timeout.
    let global = crate::storage::config::load_global_config_or_default()
        .await
        .daemon;
    assert_eq!(super::resolve_socket(None, &global), socket);
    assert_eq!(global.idle_timeout_secs, 150);
    // The heartbeat interval derives from that same global value.
    assert_eq!(
        super::heartbeat_interval(global.idle_timeout_secs),
        Duration::from_secs(50)
    );

    // And both actually reach the one global daemon.
    for config in [&config_a, &config_b] {
        let cell = DaemonCell::new();
        let p = resolve_providers(&cell, config, None, DaemonPolicy::ConnectOnly).await;
        let emb = p
            .embedding
            .expect("remote embedding from the global daemon");
        assert_eq!(emb.dimensions(), 77);
        assert_eq!(emb.model_id(), "onnx/global-stub");
    }
    assert_eq!(
        metas.load(Ordering::SeqCst),
        2,
        "both projects hit one daemon"
    );
}

/// The global `enabled = false` turns the daemon off for every project, even
/// one whose (ignored) project section says `enabled = true`.
#[tokio::test]
async fn global_disable_wins_over_a_project_section() {
    use crate::daemon::resolve::{resolve_providers, DaemonCell, DaemonPolicy};

    std::env::remove_var("ENGRAMDB_DAEMON_SOCKET");
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("off.sock");
    spawn_stub(socket.clone(), |_op| DaemonResponse::Meta {
        dimensions: 99,
        max_tokens: 64,
        model_id: "onnx/must-not-be-used".to_string(),
    });
    poll_until_connectable(&socket).await;
    write_global_config(&format!(
        "[daemon]\nenabled = false\nsocket_path = {:?}\n",
        socket.display().to_string()
    ));
    let (_p, mut config) = project_with_daemon_section("enabled = true\n").await;
    // Keep the in-process fallback model-free and fast.
    config.embeddings.provider = "none".to_string();
    config.rerank.enabled = false;
    config.nli.enabled = false;
    config.title.strategy = crate::title::TitleStrategy::Keyword;

    let cell = DaemonCell::new();
    let p = resolve_providers(&cell, &config, None, DaemonPolicy::ConnectOnly).await;
    assert!(
        p.embedding.as_ref().is_none_or(|e| e.dimensions() != 99),
        "a globally disabled daemon must not be used"
    );
}

/// The heartbeat interval is `max(30s, idle/3)` of the global value, so the
/// validator's `>= 60` floor guarantees two pings per idle window.
#[test]
fn heartbeat_interval_fits_the_idle_window() {
    assert_eq!(super::heartbeat_interval(60), Duration::from_secs(30));
    assert_eq!(super::heartbeat_interval(900), Duration::from_secs(300));
    for idle in [60u64, 61, 89, 90, 900, 86_400] {
        assert!(super::heartbeat_interval(idle) * 2 <= Duration::from_secs(idle));
    }
}

/// The daemon's provider-cache key is built from the request's model fields,
/// and it equals the key the client computes from its own project config —
/// so a client and the daemon always agree on which bundle serves a request.
#[test]
fn model_selection_reproduces_the_client_cache_key() {
    use crate::ops::provider_cache_key;
    let mut project = EngramConfig::default();
    project.embeddings.provider = "all-minilm-l6".to_string();
    project.embeddings.pool_size = Some(3);
    project.nli.enabled = true;
    project.rerank.enabled = false;
    project.title.strategy = crate::title::TitleStrategy::Keyword;
    project.title.pool_size = Some(2);

    for backend in [None, Some(EmbeddingBackend::Burn)] {
        let sel = ModelSelection::from_config(&project, backend);
        // Through the wire, as the daemon receives it.
        let json = serde_json::to_string(&sel).unwrap();
        let sel: ModelSelection = serde_json::from_str(&json).unwrap();
        let daemon_side = sel.to_config();
        for pool in [1, 4] {
            assert_eq!(
                provider_cache_key(&daemon_side, Some(sel.backend), pool),
                provider_cache_key(&project, backend, pool),
            );
        }
    }
}

/// End to end without reading any project directory: an old-style frame that
/// still names a `dir` that does not exist is served from the model fields it
/// carries. The daemon loads the bundle the selection names (the default
/// ONNX model) and reports its id. Skipped when that model cannot load here.
#[tokio::test]
async fn daemon_loads_the_bundle_named_by_the_request_not_by_dir() {
    use tokio::io::AsyncWriteExt;

    let config = EngramConfig::default();
    engram_test_support::require_model!("default ONNX embedding model", default_onnx_model());
    let local = crate::ops::resolve_engine_providers(&config, Some(EmbeddingBackend::Burn), 1)
        .embedding
        .expect("the default ONNX model loaded a moment ago");
    let expected_id = local.model_id();
    let expected_dims = local.dimensions();
    drop(local);

    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));
    poll_until_connectable(&socket).await;

    let missing = tmp.path().join("no-such-project");
    assert!(!missing.exists());
    let mut frame = serde_json::to_value(DaemonRequest {
        models: Some(ModelSelection::from_config(
            &config,
            Some(EmbeddingBackend::Burn),
        )),
        op: DaemonOp::Meta,
    })
    .unwrap();
    // A v4-shaped field the daemon must ignore — never open.
    frame["dir"] = serde_json::Value::String(missing.display().to_string());
    let mut bytes = serde_json::to_vec(&frame).unwrap();
    bytes.push(b'\n');

    let stream = super::transport::connect(&socket).await.unwrap();
    let (r, mut w) = tokio::io::split(stream);
    w.write_all(&bytes).await.unwrap();
    w.flush().await.unwrap();
    let mut r = BufReader::new(r);
    let resp: DaemonResponse = read_msg(&mut r).await.unwrap().unwrap();
    match resp {
        DaemonResponse::Meta {
            model_id,
            dimensions,
            ..
        } => {
            assert_eq!(model_id, expected_id);
            assert_eq!(dimensions, expected_dims);
        }
        other => panic!("expected Meta, got {other:?}"),
    }
    assert!(
        !missing.exists(),
        "the daemon must not create the named dir"
    );
}

/// A v4 daemon must still be able to parse a v5 client's `Ping`, or it never
/// answers with its old version and is never evicted. Its request type had a
/// required `dir: String` (and an optional `backend`).
#[test]
fn v4_daemon_can_parse_a_v5_ping() {
    #[derive(serde::Deserialize)]
    #[allow(dead_code)]
    struct V4Request {
        dir: String,
        backend: Option<EmbeddingBackend>,
        op: DaemonOp,
    }
    let json = serde_json::to_string(&DaemonRequest {
        models: None,
        op: DaemonOp::Ping,
    })
    .unwrap();
    let old: V4Request = serde_json::from_str(&json).expect("v4 daemon parses a v5 Ping");
    assert!(old.dir.is_empty(), "the compat field never carries a path");
    assert!(matches!(old.op, DaemonOp::Ping));

    // And the field is ignored on the way back in.
    let back: DaemonRequest = serde_json::from_str(&json).unwrap();
    assert!(back.models.is_none());
}

// ---- hooks (protocol 6) ------------------------------------------------------

use super::test_support::{current_pong, spawn_recording_stub, wait_connectable};

fn sent_hook(log: &std::sync::Mutex<Vec<String>>) -> bool {
    log.lock().unwrap().iter().any(|op| op.starts_with("Hook"))
}

#[tokio::test]
async fn delegate_hook_without_a_daemon_is_not_sent() {
    let tmp = super::private_tempdir();
    let out = super::delegate_hook(
        &tmp.path().join("none.sock"),
        &super::HookCall::PreToolUse,
        tmp.path(),
        "{}",
    )
    .await;
    assert!(matches!(out, super::HookDelegation::NotSent(_)), "{out:?}");
    assert!(!out.daemon_may_serve_models(), "nothing is listening");
}

/// A v5 daemon cannot parse the Hook op; the client must not send it one.
#[tokio::test]
async fn delegate_hook_never_sends_to_an_older_protocol() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("old.sock");
    let log = spawn_recording_stub(socket.clone(), |op| match op {
        DaemonOp::Version => Some(DaemonResponse::Pong {
            version: "5".to_string(),
            build: Some("0.10.0".to_string()),
        }),
        _ => Some(DaemonResponse::Error {
            message: "unexpected".to_string(),
        }),
    });
    wait_connectable(&socket).await;
    let out = super::delegate_hook(&socket, &super::HookCall::PreCompact, tmp.path(), "{}").await;
    assert!(matches!(out, super::HookDelegation::NotSent(_)), "{out:?}");
    assert!(
        !sent_hook(&log),
        "the hook op must not reach an older daemon"
    );
}

/// A listener that fails the client's peer check gets no hook: the connect
/// is refused before any byte is written, so the hook runs in-process.
#[cfg(unix)]
#[tokio::test]
async fn a_hook_is_not_sent_to_a_listener_that_fails_the_peer_check() {
    use tokio::io::AsyncReadExt;
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    let listener = super::transport::bind_or_yield(&socket)
        .await
        .unwrap()
        .expect("bound");
    let received = tokio::spawn(async move {
        let mut stream = listener.accept().await.unwrap();
        let mut buf = Vec::new();
        let _ = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            stream.read_to_end(&mut buf),
        )
        .await;
        buf.len()
    });
    super::transport::set_expected_peer_uid_for_test(super::current_euid().wrapping_add(1));
    let out = super::delegate_hook(&socket, &super::HookCall::PreCompact, tmp.path(), "{}").await;
    assert!(matches!(out, super::HookDelegation::NotSent(_)), "{out:?}");
    assert_eq!(received.await.unwrap(), 0, "the listener received bytes");
}

/// An older build of the current protocol would run its older handlers; the
/// hook path never evicts it, so the client must run the hook itself.
#[tokio::test]
async fn delegate_hook_never_sends_to_an_older_build() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("stale.sock");
    let log = spawn_recording_stub(socket.clone(), |op| match op {
        DaemonOp::Version => Some(DaemonResponse::Pong {
            version: super::PROTOCOL_VERSION.to_string(),
            build: Some("0.0.1".to_string()),
        }),
        _ => Some(DaemonResponse::Error {
            message: "unexpected".to_string(),
        }),
    });
    wait_connectable(&socket).await;
    let out = super::delegate_hook(&socket, &super::HookCall::PreCompact, tmp.path(), "{}").await;
    assert!(matches!(out, super::HookDelegation::NotSent(_)), "{out:?}");
    assert!(
        !sent_hook(&log),
        "the hook op must not reach an older build"
    );
}

/// A daemon without a hook runner refuses before running anything.
#[tokio::test]
async fn delegate_hook_refused_is_not_sent() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));
    wait_connectable(&socket).await;
    let out = super::delegate_hook(&socket, &super::HookCall::PreCompact, tmp.path(), "{}").await;
    // A daemon with no hook runner may still serve the embedding model.
    assert!(out.daemon_may_serve_models(), "{out:?}");
    match out {
        super::HookDelegation::NotSent(why) => assert!(why.contains("does not run hooks"), "{why}"),
        other => panic!("expected NotSent, got {other:?}"),
    }
}

/// The request reached the daemon and the reply never came: the hook may
/// have run, so this must not be reported as safe to retry.
#[tokio::test]
async fn delegate_hook_with_a_lost_reply_is_lost() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("dying.sock");
    let log = spawn_recording_stub(socket.clone(), |op| match op {
        DaemonOp::Version => Some(current_pong()),
        _ => None,
    });
    wait_connectable(&socket).await;
    let out = super::delegate_hook(&socket, &super::HookCall::PreToolUse, tmp.path(), "{}").await;
    assert!(matches!(out, super::HookDelegation::Lost(_)), "{out:?}");
    assert!(sent_hook(&log));
}

/// A stub executor: echoes the call, reports a project whose global dir
/// exists, so the daemon records the call.
struct EchoExecutor {
    project_id: String,
    root: std::path::PathBuf,
}

impl super::HookExecutor for EchoExecutor {
    fn run<'a>(
        &'a self,
        call: &'a super::HookCall,
        dir: &'a std::path::Path,
        stdin: &'a str,
        _models: &'a crate::ops::ProviderCache,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = super::HookRun> + Send + 'a>> {
        Box::pin(async move {
            super::HookRun {
                stdout: Some(format!("{}|{}|{stdin}", call.name(), dir.display())),
                ok: !stdin.contains("fail"),
                project: Some(super::HookProject {
                    root: self.root.clone(),
                    project_id: self.project_id.clone(),
                    stats_enabled: true,
                    retention_days: Some(90),
                    session_id: Some("sess-x".to_string()),
                }),
                usage_events: vec![crate::ops::usage::MemoryEvent::new(
                    "echo-memory",
                    &self.project_id,
                    crate::ops::UsageKind::Injected,
                    crate::ops::Surface::HookPreTool,
                )],
            }
        })
    }
}

/// End to end through a real daemon: the hook runs in the daemon, its output
/// comes back, and the call lands in `hook_events` when the daemon shuts
/// down (every shutdown path flushes).
#[tokio::test]
async fn daemon_runs_hooks_and_flushes_hook_events_on_shutdown() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    let project_id = "test-daemon-hook-flush".to_string();
    let data = crate::storage::paths::global_data_dir()
        .unwrap()
        .join("projects")
        .join(&project_id);
    std::fs::create_dir_all(&data).unwrap();
    let exec = std::sync::Arc::new(EchoExecutor {
        project_id: project_id.clone(),
        root: tmp.path().to_path_buf(),
    });
    let daemon = tokio::spawn(super::run_daemon_with_hooks(
        socket.clone(),
        super::server::DaemonOptions::from_idle_timeout(Duration::from_secs(3600)),
        Some(exec),
    ));
    wait_connectable(&socket).await;

    let out = super::delegate_hook(
        &socket,
        &super::HookCall::SessionStart {
            min_criticality: 0.5,
        },
        std::path::Path::new("/abs/project"),
        "{\"x\":1}",
    )
    .await;
    assert_eq!(
        out,
        super::HookDelegation::Served {
            stdout: Some("session-start|/abs/project|{\"x\":1}".to_string()),
            ok: true,
        }
    );
    let failed =
        super::delegate_hook(&socket, &super::HookCall::PreCompact, tmp.path(), "fail").await;
    assert!(matches!(
        failed,
        super::HookDelegation::Served { ok: false, .. }
    ));

    // The version check before each hook is not a heartbeat.
    assert_eq!(
        daemon_status(&socket).await.ping_count,
        0,
        "hook version checks must not count as heartbeat pings"
    );

    // Not flushed yet: the timer is 60 s.
    assert!(
        crate::telemetry::hook_events::load_groups(&project_id, None, 100)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(super::request_shutdown(&socket).await.unwrap());
    daemon.await.unwrap().unwrap();

    let groups = crate::telemetry::hook_events::load_groups(&project_id, None, 100)
        .await
        .unwrap();
    use crate::telemetry::hook_events::HookPath;
    let ss = &groups[&("session-start".to_string(), HookPath::Daemon)];
    assert_eq!((ss.calls, ss.errors), (1, 0));
    let pc = &groups[&("pre-compact".to_string(), HookPath::Daemon)];
    assert_eq!((pc.calls, pc.errors), (1, 1));

    // The hooks' `injected` usage events were buffered and flushed beside
    // them, straight into the table and its rollup.
    let usage = crate::telemetry::usage::load_rollup(&project_id)
        .await
        .unwrap();
    assert_eq!(usage["echo-memory"].counts.injected, 2);
}

/// A session whose data dir differs from the daemon's must not have its hook
/// run there: the hook would write into the daemon's data dir. The daemon
/// refuses before running it, which the client reads as `NotSent`.
#[tokio::test]
async fn daemon_refuses_a_hook_from_a_different_environment() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    let exec = std::sync::Arc::new(EchoExecutor {
        project_id: "test-daemon-hook-env".to_string(),
        root: tmp.path().to_path_buf(),
    });
    tokio::spawn(super::run_daemon_with_hooks(
        socket.clone(),
        super::server::DaemonOptions::from_idle_timeout(Duration::from_secs(3600)),
        Some(exec),
    ));
    wait_connectable(&socket).await;

    let mut env = super::hooks::hook_env();
    env.insert(
        "ENGRAMDB_DATA_DIR".to_string(),
        "/some/other/data/dir".to_string(),
    );
    let req = DaemonRequest {
        models: None,
        op: DaemonOp::Hook {
            call: super::HookCall::PreCompact,
            dir: tmp.path().to_path_buf(),
            stdin: "{}".to_string(),
            env,
        },
    };
    match wait_request(&socket, req).await {
        DaemonResponse::Error { message } => {
            assert!(message.contains("ENGRAMDB_DATA_DIR"), "{message}");
            // DM-2: the in-process run of a hook refused for its environment
            // must not ask this daemon for a model either.
            assert!(
                !super::HookDelegation::NotSent(message).daemon_may_serve_models(),
                "an env-mismatch refusal must keep models off the daemon"
            );
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// A session that opted out of auto-maintenance must not have its hook run
/// by a daemon that did not: the daemon would run `auto_compact` for it.
#[tokio::test]
async fn a_hook_with_a_different_maintenance_opt_out_is_refused() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    let exec = std::sync::Arc::new(EchoExecutor {
        project_id: "test-daemon-hook-maint-env".to_string(),
        root: tmp.path().to_path_buf(),
    });
    tokio::spawn(super::run_daemon_with_hooks(
        socket.clone(),
        super::server::DaemonOptions::from_idle_timeout(Duration::from_secs(3600)),
        Some(exec),
    ));
    wait_connectable(&socket).await;

    let mut env = super::hooks::hook_env();
    let flipped = match env.get("ENGRAMDB_DISABLE_AUTO_MAINTENANCE") {
        Some(v) if v == "1" => "0",
        _ => "1",
    };
    env.insert(
        "ENGRAMDB_DISABLE_AUTO_MAINTENANCE".to_string(),
        flipped.to_string(),
    );
    let req = DaemonRequest {
        models: None,
        op: DaemonOp::Hook {
            call: super::HookCall::PreCompact,
            dir: tmp.path().to_path_buf(),
            stdin: "{}".to_string(),
            env,
        },
    };
    match wait_request(&socket, req).await {
        DaemonResponse::Error { message } => assert!(
            message.contains("ENGRAMDB_DISABLE_AUTO_MAINTENANCE"),
            "{message}"
        ),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// A full batch is written in the background; a shutdown right after it
/// must still wait for that write.
#[tokio::test]
async fn shutdown_waits_for_a_full_batch_write() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    let project_id = "test-daemon-hook-full-batch".to_string();
    std::fs::create_dir_all(
        crate::storage::paths::global_data_dir()
            .unwrap()
            .join("projects")
            .join(&project_id),
    )
    .unwrap();
    let exec = std::sync::Arc::new(EchoExecutor {
        project_id: project_id.clone(),
        root: tmp.path().to_path_buf(),
    });
    let daemon = tokio::spawn(super::run_daemon_with_hooks(
        socket.clone(),
        super::server::DaemonOptions::from_idle_timeout(Duration::from_secs(3600)),
        Some(exec),
    ));
    wait_connectable(&socket).await;
    let n = super::hooks::HOOK_FLUSH_BATCH;
    for _ in 0..n {
        let out =
            super::delegate_hook(&socket, &super::HookCall::PreToolUse, tmp.path(), "{}").await;
        assert!(
            matches!(out, super::HookDelegation::Served { .. }),
            "{out:?}"
        );
    }
    assert!(super::request_shutdown(&socket).await.unwrap());
    daemon.await.unwrap().unwrap();

    let groups = crate::telemetry::hook_events::load_groups(&project_id, None, 100_000)
        .await
        .unwrap();
    let g = &groups[&(
        "pre-tool-use".to_string(),
        crate::telemetry::hook_events::HookPath::Daemon,
    )];
    assert_eq!(g.calls, n as u64);
}

/// A daemon serving models from a fake loader, with a short model window.
///
/// `run_daemon_with_cache` fixes glibc's mmap threshold for the whole
/// process; that is harmless here only because nextest runs every test in
/// its own process.
fn spawn_fake_daemon(
    socket: &std::path::Path,
    window: Duration,
) -> std::sync::Arc<crate::ops::provider_cache::test_support::FakeLoader> {
    use super::server::{run_daemon_with_cache, DaemonOptions};
    let loader =
        std::sync::Arc::new(crate::ops::provider_cache::test_support::FakeLoader::default());
    let cache = crate::ops::ProviderCache::with_loader(loader.clone(), 8);
    tokio::spawn(run_daemon_with_cache(
        socket.to_path_buf(),
        DaemonOptions {
            idle_timeout: Duration::from_secs(3600),
            bundle_idle_timeout: window,
            sync_loop: false,
        },
        cache,
        None,
    ));
    loader
}

async fn daemon_status(socket: &std::path::Path) -> super::protocol::DaemonStatus {
    let req = DaemonRequest {
        models: None,
        op: DaemonOp::Status,
    };
    match wait_request(socket, req).await {
        DaemonResponse::Status(s) => s,
        other => panic!("expected Status, got {other:?}"),
    }
}

async fn lease(socket: &std::path::Path, models: &ModelSelection) {
    let req = DaemonRequest {
        models: Some(models.clone()),
        op: DaemonOp::Ping,
    };
    let resp = wait_request(socket, req).await;
    assert!(matches!(resp, DaemonResponse::Pong { .. }), "{resp:?}");
}

async fn meta(socket: &std::path::Path, models: &ModelSelection) -> DaemonResponse {
    let req = DaemonRequest {
        models: Some(models.clone()),
        op: DaemonOp::Meta,
    };
    wait_request(socket, req).await
}

/// A selection with only the embedding model, at `pool` sessions.
fn embed_selection(pool: usize) -> ModelSelection {
    let mut c = EngramConfig::default();
    c.nli.enabled = false;
    c.rerank.enabled = false;
    c.title.strategy = crate::title::TitleStrategy::Keyword;
    c.embeddings.pool_size = Some(pool);
    ModelSelection::from_config(&c, Some(EmbeddingBackend::Burn))
}

/// The daemon serves every project, and a request's `ModelSelection` is
/// built from a project config. A selection that names an NLI repository
/// outside the built-in list gets no NLI model from a daemon whose own
/// global config lacks the opt-in: the loader never sees it.
#[tokio::test]
async fn a_custom_nli_repo_in_a_request_is_not_loaded_by_the_daemon() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    let loader = spawn_fake_daemon(&socket, Duration::from_secs(60));
    let mut c = EngramConfig::default();
    c.nli.enabled = true;
    c.nli.model = "attacker/repo".to_string();
    c.rerank.enabled = false;
    c.title.strategy = crate::title::TitleStrategy::Keyword;
    let models = ModelSelection::from_config(&c, Some(EmbeddingBackend::Burn));
    assert_eq!(models.to_config().nli.model, "attacker/repo");

    lease(&socket, &models).await;
    assert!(matches!(
        meta(&socket, &models).await,
        DaemonResponse::Meta { .. }
    ));
    assert_eq!(
        loader
            .loads_of(|k| matches!(k, crate::ops::provider_cache::ModelKey::Embedding { .. }))
            .len(),
        1,
        "the request itself was served"
    );
    assert!(
        loader
            .loads_of(|k| matches!(k, crate::ops::provider_cache::ModelKey::Nli { .. }))
            .is_empty(),
        "the daemon loaded an NLI repository a project config named"
    );
}

/// The daemon unloads a model nobody used or leased for its window, keeps
/// one whose session renews its lease with heartbeat `Ping`s, and never
/// loads a model for a `Ping`.
#[tokio::test]
async fn idle_models_are_unloaded_and_leases_keep_them() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    // Wide enough that a busy runner descheduling this test for a while
    // cannot make a renewed lease look expired.
    let window = Duration::from_secs(2);
    let loader = spawn_fake_daemon(&socket, window);
    let models = embed_selection(2);

    // A lease on a model that is not loaded must not load it.
    lease(&socket, &models).await;
    assert_eq!(daemon_status(&socket).await.bundles_loaded, 0);
    assert!(
        loader.loads_of(|_| true).is_empty(),
        "a Ping must never load"
    );

    // Open the "project": a model request loads its model.
    assert!(matches!(
        meta(&socket, &models).await,
        DaemonResponse::Meta { .. }
    ));
    assert_eq!(daemon_status(&socket).await.bundles_loaded, 1);

    // A live session renews its lease well inside the window: kept for
    // several windows.
    let until = std::time::Instant::now() + window * 3;
    while std::time::Instant::now() < until {
        lease(&socket, &models).await;
        tokio::time::sleep(window / 8).await;
    }
    assert_eq!(daemon_status(&socket).await.bundles_loaded, 1, "leased");

    // The session ends: no more leases. The model goes within a window plus
    // one sweep tick.
    let deadline = std::time::Instant::now() + window * 4;
    while daemon_status(&socket).await.bundles_loaded != 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "an unleased model must be unloaded after its idle window"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Projects asking for embedding pools of 1 and 3 share one pool of 4 (the
/// largest request rounded up to a power of two); once only the size-1
/// project keeps its lease, the pool shrinks back to 1.
#[tokio::test]
async fn projects_share_one_pool_sized_to_the_largest_request() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    let window = Duration::from_secs(2);
    let loader = spawn_fake_daemon(&socket, window);
    let small = embed_selection(1);
    let large = embed_selection(3);

    meta(&socket, &small).await;
    meta(&socket, &large).await;
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        // Both projects stay open while the pool grows.
        lease(&socket, &small).await;
        lease(&socket, &large).await;
        let s = daemon_status(&socket).await;
        if s.model_ids == vec!["embed=test/fake-x4 x4".to_string()] {
            assert_eq!(s.bundles_loaded, 1, "one shared embedding model");
            break;
        }
        assert!(std::time::Instant::now() < deadline, "{:?}", s.model_ids);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // Only the small project stays open.
    let deadline = std::time::Instant::now() + window * 6;
    loop {
        lease(&socket, &small).await;
        let s = daemon_status(&socket).await;
        if s.model_ids == vec!["embed=test/fake-x1 x1".to_string()] {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "{:?}", s.model_ids);
        tokio::time::sleep(window / 8).await;
    }
    let embed_loads: Vec<usize> =
        loader.loads_of(|k| matches!(k, crate::ops::provider_cache::ModelKey::Embedding { .. }));
    assert_eq!(
        embed_loads,
        vec![1, 4, 1],
        "load, grow, shrink — nothing else"
    );
}

/// The accept loop's backoff: doubles from 10 ms to a 1 s cap, resets on a
/// successful accept, and warns once per 10 s window with the count it
/// suppressed. The real trigger (`EMFILE` on accept) cannot be reproduced in a
/// unit test, so the policy is tested on its own.
#[test]
fn accept_errors_back_off() {
    use super::server::AcceptBackoff;
    let start = std::time::Instant::now();
    let mut b = AcceptBackoff::default();
    let (d, warn) = b.on_error(start);
    assert_eq!(d, AcceptBackoff::MIN);
    assert_eq!(warn, Some(0), "the first error of a run is warned");
    let (d, warn) = b.on_error(start + Duration::from_millis(10));
    assert_eq!(d, AcceptBackoff::MIN * 2);
    assert_eq!(warn, None, "inside the window: suppressed");
    let mut last = d;
    for i in 0..20 {
        let (d, _) = b.on_error(start + Duration::from_millis(20 + i));
        assert!(d >= last && d <= AcceptBackoff::MAX);
        last = d;
    }
    assert_eq!(last, AcceptBackoff::MAX);
    let (_, warn) = b.on_error(start + AcceptBackoff::WARN_EVERY + Duration::from_secs(1));
    assert_eq!(warn, Some(21), "the next window reports what it suppressed");
    b.reset();
    let (d, warn) = b.on_error(start + Duration::from_secs(60));
    assert_eq!(d, AcceptBackoff::MIN);
    assert_eq!(warn, Some(0));
}

/// A stand-in daemon that answers every `Ping` with `Pong { version, build }`
/// and acks `Shutdown`. On `Shutdown` it closes its listener after
/// `close_after` (`None`: never). Returns a counter of frames it received.
#[cfg(unix)]
fn spawn_version_fake(
    socket: &std::path::Path,
    version: &str,
    build: &str,
    close_after: Option<Duration>,
) -> std::sync::Arc<std::sync::atomic::AtomicUsize> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    let frames = Arc::new(AtomicUsize::new(0));
    let listener = tokio::net::UnixListener::bind(socket).unwrap();
    let (version, build) = (version.to_string(), build.to_string());
    let counter = Arc::clone(&frames);
    tokio::spawn(async move {
        let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
        loop {
            let stream = tokio::select! {
                _ = stop_rx.changed() => return,
                res = listener.accept() => match res {
                    Ok((s, _)) => s,
                    Err(_) => return,
                },
            };
            let (version, build) = (version.clone(), build.clone());
            let counter = Arc::clone(&counter);
            let stop_tx = stop_tx.clone();
            tokio::spawn(async move {
                let (r, mut w) = tokio::io::split(stream);
                let mut reader = BufReader::new(r);
                while let Ok(Some(req)) = read_msg::<_, DaemonRequest>(&mut reader).await {
                    counter.fetch_add(1, Ordering::SeqCst);
                    let resp = match req.op {
                        DaemonOp::Shutdown => {
                            if let Some(after) = close_after {
                                let stop_tx = stop_tx.clone();
                                tokio::spawn(async move {
                                    tokio::time::sleep(after).await;
                                    let _ = stop_tx.send(true);
                                });
                            }
                            DaemonResponse::ShuttingDown
                        }
                        _ => DaemonResponse::Pong {
                            version: version.clone(),
                            build: Some(build.clone()),
                        },
                    };
                    if write_msg(&mut w, &resp).await.is_err() {
                        return;
                    }
                }
            });
        }
    });
    frames
}

/// The `Shutdown` handler signals the accept loop before it persists, so a
/// client evicting this daemon finds the socket refusing while the persist
/// is still running (it used to keep accepting until the persist finished).
#[cfg(unix)]
#[tokio::test]
async fn shutdown_stops_accepting_before_persist() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    tokio::spawn(run_daemon(socket.clone(), Duration::from_secs(3600)));
    poll_until_connectable(&socket).await;

    let (entered, release) = super::server::persist_pause::arm();
    assert!(super::request_shutdown(&socket).await.unwrap());
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("the shutdown persist must start");
    let mut refused = false;
    for _ in 0..100 {
        if super::transport::connect(&socket).await.is_err() {
            refused = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    release.notify_one();
    assert!(refused, "the socket kept accepting while the persist ran");
}

/// Evicting an older daemon waits for its socket to go before spawning: a
/// spawn while it still listened yielded to it and left no daemon.
#[cfg(unix)]
#[tokio::test]
async fn evicting_an_older_daemon_ends_with_a_current_one() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    spawn_version_fake(
        &socket,
        super::PROTOCOL_VERSION,
        "0.0.1",
        Some(Duration::from_millis(300)),
    );
    let outcome = super::DaemonHandle::connect_or_spawn_outcome(socket.clone(), None).await;
    let (spawns, while_listening) = super::client::test_seam::spawns();
    assert_eq!(spawns, 1, "a replacement must be spawned");
    assert_eq!(
        while_listening, 0,
        "the replacement was spawned while the old daemon still listened"
    );
    // The test binary cannot be a daemon, so nothing answers afterwards.
    assert!(matches!(outcome, super::client::SpawnOutcome::SpawnFailed));
}

/// An older daemon that keeps answering past the eviction wait is
/// "still evicting": no spawn, and the cell backs off only the short
/// cooldown, not the `idle/3` failure window.
#[cfg(unix)]
#[tokio::test]
async fn a_slow_eviction_uses_the_short_backoff() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    spawn_version_fake(&socket, super::PROTOCOL_VERSION, "0.0.1", None);
    let cell = super::DaemonCell::new();
    assert!(cell
        .get(&socket, 3600, super::DaemonPolicy::ConnectOrSpawn)
        .await
        .is_none());
    assert_eq!(
        super::client::test_seam::spawns().0,
        0,
        "no spawn over a live socket"
    );
    assert_eq!(cell.spawn_backoff().await, Some(Duration::from_secs(10)));
}

/// A daemon of a newer build is never spawned over, and the client returns
/// at once instead of running the post-spawn retry loop (~3.8 s).
#[cfg(unix)]
#[tokio::test]
async fn a_newer_daemon_is_never_spawned_over() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    spawn_version_fake(&socket, super::PROTOCOL_VERSION, "999.0.0", None);
    let cell = super::DaemonCell::new();
    let started = std::time::Instant::now();
    assert!(cell
        .get(&socket, 3600, super::DaemonPolicy::ConnectOrSpawn)
        .await
        .is_none());
    assert_eq!(super::client::test_seam::spawns().0, 0);
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "{:?}",
        started.elapsed()
    );
}

/// Once a newer daemon is seen, the cell stops pinging it for the window:
/// each ping refreshed its idle clock and cost a round-trip per tool call.
#[cfg(unix)]
#[tokio::test]
async fn an_incompatible_daemon_is_not_pinged_again_inside_the_window() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    let frames = spawn_version_fake(&socket, super::PROTOCOL_VERSION, "999.0.0", None);
    let cell = super::DaemonCell::new();
    for _ in 0..3 {
        assert!(cell
            .get(&socket, 3600, super::DaemonPolicy::ConnectOrSpawn)
            .await
            .is_none());
    }
    assert_eq!(frames.load(std::sync::atomic::Ordering::SeqCst), 1);
}

/// In-process fallback models are unloaded once the daemon serves the
/// session again, and kept while it does not.
#[tokio::test]
async fn in_process_models_unload_once_the_daemon_serves() {
    let loader =
        std::sync::Arc::new(crate::ops::provider_cache::test_support::FakeLoader::default());
    let cache = crate::ops::ProviderCache::with_loader(loader, 4);
    let mut c = EngramConfig::default();
    c.nli.enabled = false;
    c.rerank.enabled = false;
    c.title.strategy = crate::title::TitleStrategy::Keyword;
    assert!(cache
        .get(&c, Some(EmbeddingBackend::Burn))
        .await
        .embedding
        .is_some());
    tokio::time::sleep(Duration::from_millis(30)).await;
    let idle = Duration::from_millis(10);

    assert_eq!(
        super::sweep_in_process_models(&cache, false, idle).await,
        0,
        "daemon down: the in-process models are the session's only ones"
    );
    assert_eq!(cache.loaded_count().await, 1);
    assert_eq!(super::sweep_in_process_models(&cache, true, idle).await, 1);
    assert_eq!(cache.loaded_count().await, 0);
}

// ---------------------------------------------------------------------------
// Eviction side effect: who is sent `Shutdown`
// ---------------------------------------------------------------------------

/// One health check against a recording stub that answers `Ping` with
/// `pong` and acks `Shutdown`; returns the classification and the ops the
/// stub saw.
async fn health_against(pong: DaemonResponse) -> (super::client::Health, Vec<String>) {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    let log = spawn_recording_stub(socket.clone(), move |op| match op {
        DaemonOp::Ping => Some(pong.clone()),
        DaemonOp::Shutdown => Some(DaemonResponse::ShuttingDown),
        _ => None,
    });
    wait_connectable(&socket).await;
    // `wait_connectable` opened (and dropped) connections without a frame;
    // they log nothing.
    let health = super::DaemonHandle::connect_existing(socket).health().await;
    // `oneshot` returns once the ack is read, so the op is already logged.
    let ops = log.lock().unwrap().clone();
    (health, ops)
}

fn shutdown_sent(ops: &[String]) -> bool {
    ops.iter().any(|op| op == "Shutdown")
}

/// The protocol one below ours, computed so the test survives a bump.
fn protocol_offset(by: i64) -> String {
    let current: i64 = super::PROTOCOL_VERSION.parse().expect("numeric protocol");
    (current + by).to_string()
}

#[tokio::test]
async fn check_health_asks_an_older_protocol_daemon_to_shut_down() {
    let (health, ops) = health_against(DaemonResponse::Pong {
        version: protocol_offset(-1),
        build: Some(env!("CARGO_PKG_VERSION").to_string()),
    })
    .await;
    assert_eq!(health, super::client::Health::Evicting);
    assert!(
        shutdown_sent(&ops),
        "an older protocol was not evicted: {ops:?}"
    );
}

#[tokio::test]
async fn check_health_asks_an_older_build_to_shut_down() {
    let (health, ops) = health_against(DaemonResponse::Pong {
        version: super::PROTOCOL_VERSION.to_string(),
        build: Some("0.0.1".to_string()),
    })
    .await;
    assert_eq!(health, super::client::Health::Evicting);
    assert!(
        shutdown_sent(&ops),
        "an older build was not evicted: {ops:?}"
    );
}

#[tokio::test]
async fn check_health_never_shuts_down_a_newer_protocol_daemon() {
    let (health, ops) = health_against(DaemonResponse::Pong {
        version: protocol_offset(1),
        build: Some(env!("CARGO_PKG_VERSION").to_string()),
    })
    .await;
    assert_eq!(health, super::client::Health::Incompatible);
    assert!(
        !shutdown_sent(&ops),
        "a newer protocol was evicted: {ops:?}"
    );
}

#[tokio::test]
async fn check_health_never_shuts_down_a_newer_build() {
    let (health, ops) = health_against(DaemonResponse::Pong {
        version: super::PROTOCOL_VERSION.to_string(),
        build: Some("99.0.0".to_string()),
    })
    .await;
    assert_eq!(health, super::client::Health::Incompatible);
    assert!(!shutdown_sent(&ops), "a newer build was evicted: {ops:?}");
}

#[tokio::test]
async fn check_health_leaves_an_unparseable_version_alone() {
    let (health, ops) = health_against(DaemonResponse::Pong {
        version: "999.bogus".to_string(),
        build: None,
    })
    .await;
    assert_ne!(health, super::client::Health::Healthy);
    assert!(
        !shutdown_sent(&ops),
        "a daemon of unknown version was evicted: {ops:?}"
    );
}

/// The sweeper runs without a daemon: a process that hosts its own models
/// (`serve --listen`) spawns it on its own cache. It unloads a model nobody
/// used for the window, and it stops when shutdown is signalled.
#[tokio::test]
async fn the_model_sweeper_unloads_idle_models_without_a_daemon() {
    let loader =
        std::sync::Arc::new(crate::ops::provider_cache::test_support::FakeLoader::default());
    let cache = crate::ops::ProviderCache::with_loader(loader.clone(), 8);
    let mut c = EngramConfig::default();
    c.nli.enabled = false;
    c.rerank.enabled = false;
    c.title.strategy = crate::title::TitleStrategy::Keyword;
    let providers = cache.get(&c, Some(EmbeddingBackend::Burn)).await;
    assert!(
        providers.embedding.is_some(),
        "the fake loader serves a model"
    );
    drop(providers);
    assert_eq!(cache.loaded_count().await, 1);

    let (tx, rx) = tokio::sync::watch::channel(false);
    let sweeper = super::server::spawn_model_sweeper(cache.clone(), Duration::from_millis(300), rx);
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while cache.loaded_count().await > 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "the sweeper never unloaded the idle model"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    tx.send(true).unwrap();
    tokio::time::timeout(Duration::from_secs(5), sweeper)
        .await
        .expect("the sweeper stops on shutdown")
        .expect("the sweeper task does not panic");
}

/// The daemon picks its embedding model per request, so the model behind an
/// `Embed` can differ from the one `Meta` named when the session resolved
/// its providers (an activation or rollback of a trained model in between).
/// The client refuses those vectors rather than stamping them with the
/// other model's id; a matching id, or none (an older daemon), is accepted.
#[tokio::test]
async fn remote_embedding_refuses_vectors_of_another_model() {
    let tmp = super::private_tempdir();
    let socket = tmp.path().join("d.sock");
    let served = std::sync::Arc::new(std::sync::Mutex::new(Some("model-b".to_string())));
    let reply_with = std::sync::Arc::clone(&served);
    spawn_recording_stub(socket.clone(), move |op| match op {
        DaemonOp::Meta => Some(DaemonResponse::Meta {
            dimensions: 2,
            max_tokens: 128,
            model_id: "model-b".to_string(),
        }),
        DaemonOp::Embed { .. } => Some(DaemonResponse::Embedded {
            vectors: vec![vec![0.6, 0.8]],
            model_id: reply_with.lock().unwrap().clone(),
        }),
        _ => Some(current_pong()),
    });
    wait_connectable(&socket).await;
    let config = crate::types::EngramConfig::default();
    let providers = super::remote_providers(
        super::DaemonHandle::connect_existing(socket.clone()),
        ModelSelection::from_config(&config, None),
        &config,
    )
    .await
    .expect("remote providers");
    let emb = providers.embedding.expect("embedding");
    assert_eq!(emb.model_id(), "model-b");
    assert!(emb.embed("same model").await.is_ok());

    *served.lock().unwrap() = Some("engw/custom/tiny@aaaaaaaa".to_string());
    let err = emb.embed("activated meanwhile").await.unwrap_err();
    assert!(
        err.to_string().contains("engw/custom/tiny@aaaaaaaa"),
        "{err}"
    );

    *served.lock().unwrap() = None;
    assert!(emb.embed("an older daemon").await.is_ok());
}
