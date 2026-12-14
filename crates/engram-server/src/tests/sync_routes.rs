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

    // Hello records the device and answers the same heads.
    let r = http()
        .post(url(&f, "/sync/v1/hello"))
        .json(&json!({ "device": DEVICE, "label": "laptop", "stores": [store] }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let hello: HelloReply = r.json().await.unwrap();
    assert_eq!(hello.heads.get(&store), Some(&reply.head));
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
