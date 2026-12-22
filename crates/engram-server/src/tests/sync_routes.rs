//! The `/sync/v1` routes over real HTTP: a device's push is applied and
//! numbered once, its pull sees the server's own writes, and a snapshot
//! covers its sequence.

use super::*;
use engramdb::storage::oplog::convert::diff_ops;
use engramdb::storage::oplog::Snapshot;
use engramdb::types::sync::{DeviceId, Hlc, Op, StoreKey};
use engramdb::types::sync_wire::{
    Heads, HelloReply, PullReply, PushReply, SnapshotReply, SyncError,
};
use engramdb::types::{Memory, MemoryType, Provenance};

const DEVICE: DeviceId = DeviceId([7; 8]);

/// No model, and no download: the apply path's embeds find nothing to load.
fn no_models() -> tempfile::TempDir {
    let models = tempfile::TempDir::new().unwrap();
    std::env::set_var("ENGRAMDB_MODEL_CACHE_DIR", models.path());
    std::env::set_var("ENGRAMDB_OFFLINE", "1");
    models
}

/// The ops a device would push for a new memory in `store`.
fn create_ops(store: &StoreKey, summary: &str) -> (String, Vec<Op>) {
    let mut m = Memory::new(
        MemoryType::Decision,
        summary,
        format!("{summary}. Pushed by a device."),
        Provenance::agent("test"),
    );
    m.title = Some(summary.to_string());
    let now = 1_765_000_000_000;
    let ops = diff_ops(None, &m)
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(i, body)| Op::new(Hlc::new(now, i as u16, DEVICE), store.clone(), body))
        .collect();
    (m.id, ops)
}

fn url(f: &Fixture, path: &str) -> String {
    format!("http://127.0.0.1:{}{path}", f.port)
}

async fn get_json<T: serde::de::DeserializeOwned>(f: &Fixture, path: &str) -> (u16, T) {
    let r = http().get(url(f, path)).send().await.unwrap();
    let status = r.status().as_u16();
    (status, r.json().await.unwrap())
}

async fn push(f: &Fixture, store: &StoreKey, ops: &[Op]) -> (u16, Value) {
    let r = http()
        .post(url(f, &format!("/sync/v1/stores/{store}/ops")))
        .json(&json!({ "ops": ops }))
        .send()
        .await
        .unwrap();
    let status = r.status().as_u16();
    (status, r.json().await.unwrap())
}

#[tokio::test]
async fn a_push_to_a_new_project_is_applied_and_numbered_once() {
    let _models = no_models();
    let f = fixture().await;
    let store = StoreKey::project("00000000000000aa").unwrap();
    let (id, mut ops) = create_ops(&store, "Pushed from a laptop");
    for n in 0..3 {
        ops.extend(create_ops(&store, &format!("Another pushed memory {n}")).1);
    }

    let (status, body) = push(&f, &store, &ops).await;
    assert_eq!(status, 200, "{body}");
    let reply: PushReply = serde_json::from_value(body).unwrap();
    assert_eq!(reply.new, ops.len());
    assert_eq!(reply.head, ops.len() as u64);
    assert_eq!(reply.acked.len(), ops.len());

    // The server hosts the project now, with the memory as a file.
    let hosted = engramdb::storage::paths::hosted_project_dir("00000000000000aa").unwrap();
    let opened = MemoryStore::open(&hosted).await.unwrap();
    assert_eq!(
        opened.get(&id).await.unwrap().summary,
        "Pushed from a laptop"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(engramdb::storage::paths::hosted_dir().unwrap())
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o700);
    }

    // A retry acknowledges everything and numbers nothing again.
    let (status, body) = push(&f, &store, &ops).await;
    assert_eq!(status, 200);
    let retry: PushReply = serde_json::from_value(body).unwrap();
    assert_eq!((retry.new, retry.head), (0, ops.len() as u64));

    // The heads name the store; a pull pages through the ops in order.
    let (status, heads): (_, Heads) = get_json(&f, "/sync/v1/heads").await;
    assert_eq!(status, 200);
    assert_eq!(heads.heads.get(&store), Some(&(ops.len() as u64)));
    let (_, page): (_, PullReply) =
        get_json(&f, &format!("/sync/v1/stores/{store}/ops?after=0&limit=2")).await;
    assert_eq!(
        page.ops.iter().map(|o| o.seq).collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert!(page.more);
    let (_, rest): (_, PullReply) = get_json(
        &f,
        &format!("/sync/v1/stores/{store}/ops?after={}", page.next),
    )
    .await;
    let mut all: Vec<Op> = page.ops.into_iter().map(|o| o.op).collect();
    all.extend(rest.ops.into_iter().map(|o| o.op));
    assert_eq!(all, ops);
    assert!(!rest.more);
}

#[tokio::test]
async fn a_pull_carries_the_servers_own_writes() {
    let _models = no_models();
    let f = fixture().await;
    let c = client(f.port, "/mcp", discover()).await;
    let id = create(&c, "Written on the server", Some("alpha")).await;

    let store = StoreKey::project(&f.project_id).unwrap();
    let (status, reply): (_, PullReply) =
        get_json(&f, &format!("/sync/v1/stores/{store}/ops?after=0")).await;
    assert_eq!(status, 200);
    assert!(
        reply
            .ops
            .iter()
            .any(|o| o.op.body.mem() == Some(id.as_str())),
        "{reply:?}"
    );
    assert_eq!(reply.next, reply.head);

    // A snapshot stands for that head and holds the memory.
    let (status, snap): (_, SnapshotReply<Snapshot>) =
        get_json(&f, &format!("/sync/v1/stores/{store}/snapshot")).await;
    assert_eq!(status, 200);
    assert_eq!(snap.seq, reply.head);
    assert!(snap.snapshot.state.memories.contains_key(&id));

    // A device that lacks a required feature (one built before it) is
    // refused before anything is recorded.
    let r = http()
        .post(url(&f, "/sync/v1/hello"))
        .json(&json!({ "device": DEVICE, "label": "old", "stores": [store] }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 409);
    let err: serde_json::Value = r.json().await.unwrap();
    assert_eq!(err["error"], "upgrade_required");

    // Hello records the device and answers the same heads.
    let r = http()
        .post(url(&f, "/sync/v1/hello"))
        .json(&json!({
            "device": DEVICE,
            "label": "laptop",
            "stores": [store],
            "features": engramdb::types::sync_wire::FEATURES,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let hello: HelloReply = r.json().await.unwrap();
    assert_eq!(hello.heads.get(&store), Some(&reply.head));
    assert!(engramdb::types::sync_wire::missing_features(&hello.features).is_empty());
    let devices =
        engramdb::storage::oplog::load_devices(&engramdb::storage::oplog::devices_path().unwrap())
            .unwrap();
    assert_eq!(
        devices[&DEVICE.to_string()].label.as_deref(),
        Some("laptop")
    );
}

#[tokio::test]
async fn bad_pushes_and_unknown_stores_are_answered_plainly() {
    let _models = no_models();
    let f = fixture().await;
    let a = StoreKey::project("00000000000000ab").unwrap();
    let b = StoreKey::project("00000000000000ac").unwrap();
    let (_, ops) = create_ops(&b, "For another store");
    let (status, body) = push(&f, &a, &ops).await;
    assert_eq!(status, 400);
    let err: SyncError = serde_json::from_value(body).unwrap();
    assert_eq!(err.error, "store_mismatch");

    let (status, _) = push(&f, &a, &[]).await;
    assert_eq!(status, 200);

    let r = http()
        .get(url(&f, "/sync/v1/stores/not-a-key/ops"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 400);

    // A key that names no store this server could hold: 400, nothing made.
    for bad in ["p:zz", "g:__g_x", "p:00000000000000AD"] {
        let (status, _) = push(
            &f,
            &bad.parse().unwrap(),
            &create_ops(&bad.parse().unwrap(), "Bad key").1,
        )
        .await;
        assert_eq!(status, 400, "{bad}");
    }

    // A store the server never saw: nothing after 0, and 410 after a
    // sequence (the device's cursor is from data this server lost). No
    // directory is made either way.
    let (status, empty): (_, PullReply) =
        get_json(&f, "/sync/v1/stores/p:00000000000000ad/ops?after=0").await;
    assert_eq!(status, 200);
    assert!(empty.ops.is_empty());
    let (status, err): (_, SyncError) =
        get_json(&f, "/sync/v1/stores/p:00000000000000ad/ops?after=5").await;
    assert_eq!((status, err.error.as_str()), (410, "snapshot_required"));
    assert!(
        !engramdb::storage::oplog::oplog_dir(&StoreKey::project("00000000000000ad").unwrap())
            .unwrap()
            .exists()
    );

    // The Host check covers the sync routes too.
    let r = http()
        .get(url(&f, "/sync/v1/heads"))
        .header("host", "evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403);
}

/// SS-3 / SEC-1 / SEC-4: a push whose memory id cannot name a file, or
/// whose ids are unbounded, is refused with a 400 naming the op, before
/// anything is applied, written or numbered.
#[tokio::test]
async fn a_push_with_a_path_hostile_memory_id_is_refused() {
    let _models = no_models();
    let f = fixture().await;
    let key = StoreKey::project("00000000000000ae").unwrap();
    let data = engramdb::storage::paths::global_data_dir().unwrap();
    for hostile in [
        "../../../../escaped".to_string(),
        "/tmp/escaped".to_string(),
        "x".repeat(engramdb::types::sync::MAX_ID_BYTES + 1),
    ] {
        let (_, mut ops) = create_ops(&key, "Hostile");
        for op in &mut ops {
            if let engramdb::types::sync::OpBody::Create { mem, .. }
            | engramdb::types::sync::OpBody::Set { mem, .. } = &mut op.body
            {
                *mem = hostile.clone();
            }
        }
        let (status, body) = push(&f, &key, &ops).await;
        assert_eq!(status, 400, "{hostile}");
        let err: SyncError = serde_json::from_value(body).unwrap();
        assert_eq!(err.error, "invalid_op");
        assert!(
            err.message.contains(&ops[0].id.to_string()),
            "{}",
            err.message
        );
    }
    // Nothing was made: no log, no hosted store, no file outside.
    assert!(!engramdb::storage::oplog::oplog_dir(&key).unwrap().exists());
    assert!(
        !engramdb::storage::paths::hosted_project_dir("00000000000000ae")
            .unwrap()
            .exists()
    );
    assert!(!data.join("escaped.md").exists());
}

/// A memory written while sync was off (before this was a server) becomes
/// ops at start, so devices receive it.
#[tokio::test]
async fn memories_from_before_sync_reach_the_feed_at_start() {
    let _models = no_models();
    let registry: Arc<dyn RegistryBackend> = Arc::new(InMemoryRegistry::new());
    let root = tempfile::TempDir::new().unwrap();
    let alpha = root.path().join("alpha");
    std::fs::create_dir(&alpha).unwrap();
    // The local profile, no remote: no op log.
    let store = MemoryStore::init(&alpha, registry.as_ref()).await.unwrap();
    super::register_on_machine(&alpha, &store.project_id).await;
    assert!(store.sync().is_none());
    let m = Memory::new(
        MemoryType::Decision,
        "Older than the server",
        "Written before sync was on.",
        Provenance::agent("test"),
    );
    let id = store.create(&m).await.unwrap();
    let key = StoreKey::project(&store.project_id).unwrap();
    drop(store);

    engramdb::storage::config::set_security_profile(
        engramdb::types::config::SecurityProfile::Server,
    );
    let server = Server::build_with_registry(options(), registry)
        .await
        .unwrap();
    let router = server.router();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let serve = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    let base = format!("http://127.0.0.1:{port}");
    let mut ready = false;
    for _ in 0..200 {
        let r = http().get(format!("{base}/readyz")).send().await.unwrap();
        if r.status() == 200 {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(ready, "never ready");
    // The scan runs after readiness, so poll.
    let mut reply = PullReply::default();
    for _ in 0..200 {
        reply = http()
            .get(format!("{base}/sync/v1/stores/{key}/ops?after=0"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if reply
            .ops
            .iter()
            .any(|o| o.op.body.mem() == Some(id.as_str()))
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        reply
            .ops
            .iter()
            .any(|o| o.op.body.mem() == Some(id.as_str())),
        "{reply:?}"
    );
    serve.abort();
}

/// A hub of its own, with no HTTP: the epoch, a cursor past the head, and
/// the reconciliation of ops that reached the log some other way.
#[tokio::test]
async fn the_feed_has_an_epoch_and_maintenance_numbers_what_it_missed() {
    let _models = no_models();
    engramdb::storage::config::set_security_profile(
        engramdb::types::config::SecurityProfile::Server,
    );
    let registry: Arc<dyn RegistryBackend> = Arc::new(InMemoryRegistry::new());
    let state = Arc::new(engram_mcp::server::NetworkState::new(registry, 16));
    let hub = crate::sync::SyncHub::new(state, ProviderCache::new(), &Default::default()).unwrap();
    let store = StoreKey::project("00000000000000ba").unwrap();
    let (_, ops) = create_ops(&store, "First");
    let reply = hub
        .push(
            &store,
            engramdb::types::sync_wire::PushBatch {
                ops: ops.clone(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(reply.head, ops.len() as u64);

    let heads = hub.heads().await.unwrap();
    let epoch = heads.epochs.get(&store).cloned().expect("an epoch");
    assert_eq!(epoch.len(), 16);
    let pulled = hub.pull(&store, 0, 100).await.unwrap();
    assert_eq!(pulled.epoch.as_deref(), Some(epoch.as_str()));
    let snap: SnapshotReply = serde_json::from_slice(&hub.snapshot(&store).await.unwrap()).unwrap();
    assert_eq!(snap.epoch.as_deref(), Some(epoch.as_str()));
    assert_eq!(snap.seq, reply.head);

    // A cursor past the head is a cursor from other data: 410.
    let past = hub.pull(&store, reply.head + 5, 100).await.unwrap_err();
    let body = axum::response::IntoResponse::into_response(past);
    assert_eq!(body.status().as_u16(), 410);

    // Ops that reached the log without the hub (another process): numbered
    // at the next maintenance pass, after the ones already fed.
    let (_, later) = create_ops(&store, "Written by another process");
    let log = engramdb::storage::oplog::OpLog::open(
        &engramdb::storage::oplog::oplog_dir(&store).unwrap(),
        store.clone(),
        DEVICE,
        Default::default(),
    )
    .unwrap();
    log.append_received(&later).unwrap();
    assert!(hub
        .pull(&store, reply.head, 100)
        .await
        .unwrap()
        .ops
        .is_empty());
    hub.compact(&store).await;
    let pulled = hub.pull(&store, reply.head, 100).await.unwrap();
    assert_eq!(
        pulled.ops.into_iter().map(|o| o.op).collect::<Vec<_>>(),
        later
    );
    // Once only.
    hub.compact(&store).await;
    assert_eq!(
        hub.pull(&store, 0, 100).await.unwrap().head,
        (ops.len() + later.len()) as u64
    );
}

/// SS-6: a store whose `[maintenance]` is off still has its sync step on
/// the timer, so ops another process wrote are numbered for devices.
#[tokio::test]
async fn the_sync_step_runs_when_a_stores_maintenance_is_off() {
    let _models = no_models();
    engramdb::storage::config::set_security_profile(
        engramdb::types::config::SecurityProfile::Server,
    );
    let registry: Arc<dyn RegistryBackend> = Arc::new(InMemoryRegistry::new());
    let state = Arc::new(engram_mcp::server::NetworkState::new(registry, 16));
    let hub = crate::sync::SyncHub::new(state.clone(), ProviderCache::new(), &Default::default())
        .unwrap();
    let store = StoreKey::project("00000000000000bb").unwrap();
    let (_, ops) = create_ops(&store, "First");
    let reply = hub
        .push(
            &store,
            engramdb::types::sync_wire::PushBatch {
                ops: ops.clone(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let dir = engramdb::storage::paths::hosted_project_dir("00000000000000bb").unwrap();
    std::fs::write(
        dir.join(".engramdb/config.toml"),
        "[maintenance]\nenabled = false\n",
    )
    .unwrap();
    let (_, later) = create_ops(&store, "Written by another process");
    engramdb::storage::oplog::OpLog::open(
        &engramdb::storage::oplog::oplog_dir(&store).unwrap(),
        store.clone(),
        DEVICE,
        Default::default(),
    )
    .unwrap()
    .append_received(&later)
    .unwrap();

    let cache = ProviderCache::new();
    let (_tx, rx) = tokio::sync::watch::channel(false);
    let mut schedule = crate::maintenance::Schedule::default();
    let report = crate::maintenance::tick(&state, &cache, Some(&hub), &mut schedule, &rx).await;
    assert!(
        report
            .sync_only
            .iter()
            .any(|s| s.contains("00000000000000bb")),
        "{report:?}"
    );
    assert!(
        !report.full.iter().any(|s| s.contains("00000000000000bb")),
        "{report:?}"
    );
    let pulled = hub.pull(&store, reply.head, 100).await.unwrap();
    assert_eq!(
        pulled.ops.into_iter().map(|o| o.op).collect::<Vec<_>>(),
        later
    );
}

#[tokio::test]
async fn blobs_are_stored_under_their_digest_and_served_back() {
    let f = fixture().await;
    let bytes = b"compressed transcript bytes".to_vec();
    let sha = engramdb::storage::transcript_archive::sha256_hex(&bytes);
    let put = |name: String, body: Vec<u8>| {
        let u = url(&f, &format!("/sync/v1/blobs/{name}"));
        async move {
            let r = http().put(u).body(body).send().await.unwrap();
            let status = r.status().as_u16();
            (status, r.json::<Value>().await.unwrap())
        }
    };
    // Bytes that do not match their name are refused.
    let wrong = "0".repeat(64);
    assert_eq!(put(wrong.clone(), bytes.clone()).await.0, 422);
    assert_eq!(put("not-a-digest".into(), bytes.clone()).await.0, 400);
    let (status, body) = put(sha.clone(), bytes.clone()).await;
    assert_eq!((status, &body["stored"]), (200, &json!(true)));
    let (status, body) = put(sha.clone(), bytes.clone()).await;
    assert_eq!(
        (status, &body["stored"]),
        (200, &json!(false)),
        "stored once"
    );

    let r = http()
        .get(url(&f, &format!("/sync/v1/blobs/{sha}")))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(r.bytes().await.unwrap().to_vec(), bytes);
    let r = http()
        .get(url(&f, &format!("/sync/v1/blobs/{wrong}")))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 404);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir = engramdb::sync::blobs::blob_dir().unwrap();
        let mode = std::fs::metadata(&dir).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
    }
}

#[tokio::test]
async fn blob_uploads_have_their_own_size_limit() {
    let _models = no_models();
    // Blobs capped at 1 KiB, pushes at 16 MiB.
    let f = fixture_with(ServerOptions {
        max_blob_bytes: 1024,
        ..options()
    })
    .await;
    let put = |body: Vec<u8>| {
        let sha = engramdb::storage::transcript_archive::sha256_hex(&body);
        let u = url(&f, &format!("/sync/v1/blobs/{sha}"));
        async move {
            http()
                .put(u)
                .body(body)
                .send()
                .await
                .unwrap()
                .status()
                .as_u16()
        }
    };
    assert_eq!(put(vec![7u8; 512]).await, 200);
    assert_eq!(put(vec![7u8; 4096]).await, 413, "over max_blob_bytes");

    // A push larger than the blob limit is still under the push limit.
    let store = StoreKey::project("00000000000000bb").unwrap();
    let (_, ops) = create_ops(&store, &"x".repeat(8 * 1024));
    let (status, body) = push(&f, &store, &ops).await;
    assert_eq!(status, 200, "{body}");
}

/// A record op a device would push.
fn record_op(store: &StoreKey, ns: &str, key: &str, fields: Value, n: u16) -> Op {
    let hlc = Hlc::new(1_765_000_100_000, n, DEVICE);
    Op::new(
        hlc,
        store.clone(),
        engramdb::types::sync::OpBody::Record {
            ns: ns.into(),
            key: key.into(),
            at: hlc,
            fields: fields.as_object().unwrap().clone(),
            remove: false,
        },
    )
}

/// `projects alias A B` (§5.3): once the alias reaches the server through
/// the global store, what it held of A is merged into B, and A is served
/// from B in A's name, with B's epoch, so a device of A re-bootstraps into
/// the union.
#[tokio::test]
async fn an_alias_is_merged_once_and_served_from_its_target() {
    let _models = no_models();
    let f = fixture().await;
    let a = StoreKey::project("00000000000000b1").unwrap();
    let b = StoreKey::project("00000000000000b2").unwrap();
    let (in_a, mut ops_a) = create_ops(&a, "Written in the copy with the old id");
    ops_a.push(record_op(
        &a,
        "ledger",
        "0f0e0d0c-0000-4000-8000-000000000001",
        json!({ "decision": "skipped" }),
        90,
    ));
    // A memory deleted in A stays deleted in B.
    let (gone, mut ops_gone) = create_ops(&a, "Deleted in the copy with the old id");
    ops_gone.push(Op::new(
        Hlc::new(1_765_000_050_000, 0, DEVICE),
        a.clone(),
        engramdb::types::sync::OpBody::Delete { mem: gone.clone() },
    ));
    ops_a.extend(ops_gone);
    let (in_b, ops_b) = create_ops(&b, "Written in the copy with the new id");
    let (st, body) = push(&f, &a, &ops_a).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(push(&f, &b, &ops_b).await.0, 200);
    let (_, before): (_, Heads) = get_json(&f, "/sync/v1/heads").await;
    let epoch_a = before.epochs[&a].clone();

    let alias = record_op(
        &StoreKey::global(),
        "registry",
        "alias:00000000000000b1:00000000000000b2",
        json!({ "on": true }),
        91,
    );
    let (status, body) = push(&f, &StoreKey::global(), std::slice::from_ref(&alias)).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        f.registry
            .load()
            .await
            .unwrap()
            .aliases
            .get("00000000000000b1"),
        Some(&"00000000000000b2".to_string())
    );

    // B holds both memories and A's ledger record now.
    let (_, snap_b): (_, SnapshotReply<Snapshot>) =
        get_json(&f, &format!("/sync/v1/stores/{b}/snapshot")).await;
    let state = &snap_b.snapshot.state;
    assert!(state.memories.contains_key(&in_a) && state.memories.contains_key(&in_b));
    assert!(state.records["ledger"].contains_key("0f0e0d0c-0000-4000-8000-000000000001"));
    assert!(state.deleted.contains_key(&gone), "{:?}", state.deleted);
    let hosted_b = engramdb::storage::paths::hosted_project_dir("00000000000000b2").unwrap();
    let opened = MemoryStore::open(&hosted_b).await.unwrap();
    assert_eq!(
        opened.get(&in_a).await.unwrap().summary,
        "Written in the copy with the old id"
    );

    // A is served from B: same head and epoch (a new one for A's devices),
    // and its snapshot and ops carry A's name.
    let (_, heads): (_, Heads) = get_json(&f, "/sync/v1/heads").await;
    assert_eq!(heads.heads[&a], heads.heads[&b]);
    assert_eq!(heads.epochs[&a], heads.epochs[&b]);
    assert_ne!(heads.epochs[&a], epoch_a);
    let (_, snap_a): (_, SnapshotReply<Snapshot>) =
        get_json(&f, &format!("/sync/v1/stores/{a}/snapshot")).await;
    assert_eq!(snap_a.snapshot.store, a);
    assert_eq!(snap_a.seq, snap_b.seq);
    let (_, pulled): (_, PullReply) =
        get_json(&f, &format!("/sync/v1/stores/{a}/ops?after=0&limit=1000")).await;
    assert!(pulled.ops.iter().all(|o| o.op.store == a));
    assert!(pulled
        .ops
        .iter()
        .any(|o| o.op.body.mem() == Some(in_b.as_str())));

    // A push in A's name lands in B.
    let (later, ops) = create_ops(&a, "Written after the alias");
    let (status, body) = push(&f, &a, &ops).await;
    assert_eq!(status, 200, "{body}");
    let (_, snap_b): (_, SnapshotReply<Snapshot>) =
        get_json(&f, &format!("/sync/v1/stores/{b}/snapshot")).await;
    assert!(snap_b.snapshot.state.memories.contains_key(&later));

    // The merge ran once: the alias again merges nothing.
    let head = snap_b.seq;
    let again = record_op(
        &StoreKey::global(),
        "registry",
        "label:00000000000000b2",
        json!({ "name": "notes" }),
        92,
    );
    assert_eq!(push(&f, &StoreKey::global(), &[again]).await.0, 200);
    let (_, heads): (_, Heads) = get_json(&f, "/sync/v1/heads").await;
    assert_eq!(heads.heads[&b], head);
}

/// The plan's idle-pull budget (server plan §14, Phase 5): a device with
/// nothing new sends one `hello` per interval, and the server spends ≤ 1 ms
/// of CPU on the heads it answers with. Measured on the hub (no HTTP) over
/// 20 stores, as process CPU time (every thread, the blocking pool
/// included) per call. Ignored (a timing budget); run it in an optimized
/// build:
/// `cargo nextest run --cargo-profile eval -p engram-server --run-ignored
/// only -E 'test(idle_heads_cost)' --no-capture`.
#[tokio::test]
#[ignore = "a timing budget; run by hand for Phase 5 numbers"]
async fn idle_heads_cost() {
    let _models = no_models();
    engramdb::storage::config::set_security_profile(
        engramdb::types::config::SecurityProfile::Server,
    );
    let registry: Arc<dyn RegistryBackend> = Arc::new(InMemoryRegistry::new());
    let state = Arc::new(engram_mcp::server::NetworkState::new(registry, 16));
    let hub = crate::sync::SyncHub::new(state, ProviderCache::new(), &Default::default()).unwrap();
    const STORES: usize = 20;
    for s in 0..STORES {
        let store = StoreKey::project(&format!("00000000000001{s:02x}")).unwrap();
        let mut ops = Vec::new();
        for n in 0..5 {
            ops.extend(create_ops(&store, &format!("Memory {n} of store {s}")).1);
        }
        hub.push(
            &store,
            engramdb::types::sync_wire::PushBatch {
                ops,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    }
    // Warm: every feed open (the stores pushed to, plus the global store).
    assert_eq!(hub.heads().await.unwrap().heads.len(), STORES + 1);
    const CALLS: u32 = 2_000;
    let (cpu0, t0) = (process_cpu_secs(), std::time::Instant::now());
    for _ in 0..CALLS {
        hub.heads().await.unwrap();
    }
    let cpu_ms = (process_cpu_secs() - cpu0) * 1e3 / f64::from(CALLS);
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(CALLS);
    println!(
        "idle heads over {STORES} stores: {cpu_ms:.3} ms CPU, {wall_ms:.3} ms wall per call (budget 1 ms CPU)"
    );
    assert!(cpu_ms <= 1.0, "heads over budget");
}

/// This process's user + system CPU time, in seconds (Linux; 0 elsewhere).
fn process_cpu_secs() -> f64 {
    // Fields 14 and 15 of /proc/self/stat, in clock ticks (100 per second on
    // Linux). The command name in field 2 can hold spaces: split after it.
    std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| {
            let rest = s.rsplit_once(')')?.1;
            let f: Vec<&str> = rest.split_whitespace().collect();
            let ticks = f.get(11)?.parse::<f64>().ok()? + f.get(12)?.parse::<f64>().ok()?;
            Some(ticks / 100.0)
        })
        .unwrap_or(0.0)
}

/// A removed conversation leaves the server whole: every copy a session
/// uploaded (one each time it ended), also when the server's own copy was
/// evicted before, and only that session's (SY-7).
#[tokio::test]
async fn a_removed_transcript_takes_every_blob_of_its_session() {
    use engramdb::storage::transcript_archive::{archive_path, archive_transcript, sha256_hex};
    let _models = no_models();
    let f = fixture().await;
    let project = "00000000000000ab";
    let store = StoreKey::project(project).unwrap();
    let record = |n: u16, session: &str, plain: Option<&[u8]>| {
        let at = Hlc::new(1_765_000_000_000, n, DEVICE);
        // The device's side, in a project of its own.
        let blob = plain.map(|p| {
            let dir = tempfile::TempDir::new().unwrap();
            let file = dir.path().join("t.jsonl");
            std::fs::write(&file, p).unwrap();
            archive_transcript("00000000000000ac", session, &file).unwrap();
            std::fs::read(archive_path("00000000000000ac", session).unwrap()).unwrap()
        });
        let fields = match (&blob, plain) {
            (Some(b), Some(p)) => json!({
                "blob": sha256_hex(b), "bytes": b.len(), "original_bytes": p.len(),
                "sha256": sha256_hex(p), "archived_at": "2026-12-01T00:00:00Z",
            }),
            _ => json!({}),
        };
        let op = Op::new(
            at,
            store.clone(),
            engramdb::types::sync::OpBody::Record {
                ns: "transcript".into(),
                key: session.into(),
                at,
                fields: fields.as_object().unwrap().clone(),
                remove: plain.is_none(),
            },
        );
        (op, blob)
    };
    let sent = [
        record(0, "s1", Some(b"{\"type\":\"user\"}\n")),
        record(1, "s1", Some(b"{\"type\":\"user\"}\n{\"type\":\"user\"}\n")),
        record(2, "s2", Some(b"{\"type\":\"assistant\"}\n")),
    ];
    let mut names = Vec::new();
    for (op, blob) in sent {
        let blob = blob.unwrap();
        names.push(sha256_hex(&blob));
        let u = url(&f, &format!("/sync/v1/blobs/{}", names.last().unwrap()));
        assert!(http()
            .put(u)
            .body(blob)
            .send()
            .await
            .unwrap()
            .status()
            .is_success());
        assert_eq!(push(&f, &store, &[op]).await.0, 200);
    }
    let held = |name: &String| engramdb::sync::blobs::read_blob(name).unwrap().is_some();
    assert!(names.iter().all(held), "three copies are held");
    // Retention evicted the server's copy.
    let copy = archive_path(project, "s1").unwrap();
    std::fs::remove_file(&copy).unwrap();

    assert_eq!(push(&f, &store, &[record(3, "s1", None).0]).await.0, 200);
    assert_eq!(
        names.iter().map(held).collect::<Vec<_>>(),
        [false, false, true]
    );
    assert!(archive_path(project, "s2").unwrap().exists());
}
