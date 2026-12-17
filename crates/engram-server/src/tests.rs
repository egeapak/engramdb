//! The network server end to end: a real listener, real HTTP, a real rmcp
//! client under both MCP lifecycles.

use super::*;
use engramdb::storage::{InMemoryRegistry, MemoryStore};
use rmcp::model::{CallToolRequestParams, ProtocolVersion};
use rmcp::service::{ClientLifecycleMode, ClientServiceExt, RunningService};
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::RoleClient;
use serde_json::{json, Value};

/// A served server over its own registry, and a project store named
/// `alpha` in it.
struct Fixture {
    port: u16,
    project_id: String,
    registry: Arc<dyn RegistryBackend>,
    _root: tempfile::TempDir,
    serve: tokio::task::JoinHandle<()>,
    cancel: tokio_util::sync::CancellationToken,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.serve.abort();
    }
}

fn options() -> ServerOptions {
    ServerOptions {
        allowed_hosts: vec!["127.0.0.1".into(), "localhost".into()],
        allowed_origins: vec!["https://app.example".into()],
        max_body_bytes: 1024 * 1024,
        max_sync_body_bytes: 16 * 1024 * 1024,
        max_blob_bytes: 16 * 1024 * 1024,
        keep_all_transcripts: true,
        local_daemon: None,
        sync: Default::default(),
        session_keep_alive: Duration::from_secs(60),
        fan_in_max_stores: 1000,
        index_row_cache: true,
        vector_cache: true,
        heap_trim: None,
        max_concurrent_ingests: 2,
        model_idle: Duration::from_secs(60),
        maintenance: false,
    }
}

async fn fixture() -> Fixture {
    fixture_with(options()).await
}

async fn fixture_with(options: ServerOptions) -> Fixture {
    // What `serve --listen` sets first: the server's `[security]` defaults
    // (cross-project writes allowed).
    engramdb::storage::config::set_security_profile(
        engramdb::types::config::SecurityProfile::Server,
    );
    let registry: Arc<dyn RegistryBackend> = Arc::new(InMemoryRegistry::new());
    let root = tempfile::TempDir::new().unwrap();
    let alpha = root.path().join("alpha");
    std::fs::create_dir(&alpha).unwrap();
    let store = MemoryStore::init(&alpha, registry.as_ref()).await.unwrap();
    let project_id = store.project_id.clone();
    register_on_machine(&alpha, &project_id).await;

    let server = Server::build_with_registry(options, registry.clone())
        .await
        .unwrap();
    let cancel = server.cancel.clone();
    let router = server.router();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let ct = cancel.clone();
    let serve = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move { ct.cancelled().await })
            .await;
    });
    Fixture {
        port,
        project_id,
        registry,
        _root: root,
        serve,
        cancel,
    }
}

/// Register a project in the machine's registry too: a writable open asks
/// that one which checkout syncs a project, and syncs none it lacks.
async fn register_on_machine(dir: &std::path::Path, project_id: &str) {
    use engramdb::storage::registry::RegistryBackend as _;
    engramdb::storage::registry::FileRegistry::global()
        .unwrap()
        .update(dir, project_id)
        .await
        .unwrap();
}

/// An HTTP client that never goes through a proxy from the environment.
fn http() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

async fn client(
    port: u16,
    path: &str,
    lifecycle: ClientLifecycleMode,
) -> RunningService<RoleClient, ()> {
    let config =
        StreamableHttpClientTransportConfig::with_uri(format!("http://127.0.0.1:{port}{path}"));
    let transport = StreamableHttpClientTransport::with_client(http(), config);
    ().serve_with_lifecycle(transport, lifecycle)
        .await
        .expect("the client connects")
}

fn legacy() -> ClientLifecycleMode {
    ClientLifecycleMode::Initialize
}

fn discover() -> ClientLifecycleMode {
    ClientLifecycleMode::Discover {
        preferred_versions: vec![ProtocolVersion::V_2026_07_28],
    }
}

/// Call `tool` and return its JSON body, or the error text as `Err`.
async fn call(
    c: &RunningService<RoleClient, ()>,
    tool: &str,
    args: Value,
) -> Result<Value, String> {
    let result = c
        .peer()
        .call_tool(
            CallToolRequestParams::new(tool.to_string())
                .with_arguments(args.as_object().unwrap().clone()),
        )
        .await
        .expect("tools/call");
    let text: String = result
        .content
        .iter()
        .filter_map(|c| c.as_text().map(|t| t.text.clone()))
        .collect::<Vec<_>>()
        .join("\n");
    if result.is_error == Some(true) {
        return Err(text);
    }
    // The first block is the payload; notices may follow it.
    let first = result
        .content
        .first()
        .and_then(|c| c.as_text())
        .map(|t| t.text.clone())
        .unwrap_or_default();
    Ok(serde_json::from_str(&first).unwrap_or(Value::String(first)))
}

async fn create(
    c: &RunningService<RoleClient, ()>,
    summary: &str,
    project: Option<&str>,
) -> String {
    let mut args = json!({
        "type": "decision",
        "summary": summary,
        "content": format!("{summary}. Recorded by the network server test."),
        "title_strategy": "keyword",
    });
    if let Some(p) = project {
        args["project"] = json!(p);
    }
    let out = call(c, "create", args).await.expect("create");
    out["id"].as_str().expect("an id").to_string()
}

fn ids_and_stores(body: &Value) -> Vec<(String, String)> {
    body["memories"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            (
                m["id"].as_str().unwrap().to_string(),
                m["store"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect()
}

#[tokio::test]
async fn health_and_readiness_answer() {
    let f = fixture().await;
    let base = format!("http://127.0.0.1:{}", f.port);
    let r = http().get(format!("{base}/healthz")).send().await.unwrap();
    assert_eq!(r.status(), 200);

    // Two stores (global and alpha): ready almost at once.
    let mut last = None;
    for _ in 0..100 {
        let r = http().get(format!("{base}/readyz")).send().await.unwrap();
        let status = r.status();
        let body: Value = r.json().await.unwrap();
        if status == 200 {
            assert_eq!(body["status"], "ready");
            assert_eq!(body["stores"], 2, "{body}");
            assert_eq!(body["failed"], json!([]));
            return;
        }
        assert_eq!(status, 503);
        assert_eq!(body["reason"], "opening_stores");
        last = Some(body);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("never ready: {last:?}");
}

/// The non-MCP routes check `Host` and `Origin` the way rmcp checks them on
/// `/mcp`: a page in a browser cannot reach them.
#[tokio::test]
async fn the_plain_routes_refuse_foreign_hosts_and_origins() {
    let f = fixture().await;
    let url = format!("http://127.0.0.1:{}/healthz", f.port);
    let r = http()
        .get(&url)
        .header("host", "evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 403);
    let r = http()
        .get(&url)
        .header("origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 403);
    let r = http()
        .get(&url)
        .header("origin", "https://app.example")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200, "a listed origin is let through");
    let r = http()
        .get(&url)
        .header("host", "localhost:1")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200, "a listed name matches any port");
}

/// `/mcp` under the legacy lifecycle: writes without `project` go to the
/// global store, a project is named by its directory name, `query`
/// searches every store and names each result's store, and `get` finds a
/// memory without being told where it is.
#[tokio::test]
async fn mcp_reaches_every_store_under_the_legacy_lifecycle() {
    let f = fixture().await;
    let c = client(f.port, "/mcp", legacy()).await;

    let global_id = create(&c, "Ferrous widgets use the blue queue", None).await;
    let alpha_id = create(&c, "Ferrous gadgets use the red queue", Some("alpha")).await;

    // Where they landed.
    let g = MemoryStore::open_global().await.unwrap();
    assert!(
        g.get(&global_id).await.is_ok(),
        "no project: the global store"
    );

    let body = call(&c, "query", json!({ "mode": "filter", "query": "ferrous" }))
        .await
        .unwrap();
    let found = ids_and_stores(&body);
    assert!(
        found.contains(&(global_id.clone(), "global".to_string())),
        "{found:?}"
    );
    assert!(
        found.contains(&(alpha_id.clone(), f.project_id.clone())),
        "{found:?}"
    );
    assert_eq!(body["stores_searched"], 2, "{body}");

    // `get` with no project finds the project's memory, by full id and by
    // a prefix.
    let got = call(&c, "get", json!({ "id": alpha_id })).await.unwrap();
    assert_eq!(got["id"], json!(alpha_id));
    assert_eq!(got["store"], json!(f.project_id));
    let prefix = &alpha_id[..alpha_id.len() - 4];
    let got = call(&c, "get", json!({ "id": prefix })).await.unwrap();
    assert_eq!(got["id"], json!(alpha_id));

    // A query that names a store searches only it.
    let body = call(
        &c,
        "query",
        json!({ "mode": "filter", "query": "ferrous", "project": "global" }),
    )
    .await
    .unwrap();
    let only: Vec<String> = ids_and_stores(&body).into_iter().map(|(i, _)| i).collect();
    assert_eq!(only, vec![global_id]);

    c.cancel().await.unwrap();
}

/// `/mcp/p/{project}` under the 2026-07-28 lifecycle (stateless: rmcp
/// builds a handler per request): the route's project is the default for
/// writes and reads.
#[tokio::test]
async fn the_project_route_defaults_to_its_project_under_the_new_lifecycle() {
    let f = fixture().await;
    let c = client(f.port, "/mcp/p/alpha", discover()).await;

    let id = create(&c, "Quartz builds run on the night runner", None).await;
    let alpha = MemoryStore::open(&project_dir(&f)).await.unwrap();
    assert!(alpha.get(&id).await.is_ok(), "the route's project");

    let body = call(&c, "query", json!({ "mode": "filter", "query": "quartz" }))
        .await
        .unwrap();
    let found = ids_and_stores(&body);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].0, id);
    assert_eq!(found[0].1, "", "a one-store query names no store");
    assert!(body.get("stores_searched").is_none());

    // The same route by id and by percent-escaped name.
    let by_id = client(f.port, &format!("/mcp/p/{}", f.project_id), discover()).await;
    let body = call(&by_id, "get", json!({ "id": id })).await.unwrap();
    assert_eq!(body["id"], json!(id));

    c.cancel().await.unwrap();
    by_id.cancel().await.unwrap();
}

fn project_dir(f: &Fixture) -> std::path::PathBuf {
    f._root.path().join("alpha")
}

/// An absolute path names a directory on another machine and is refused;
/// an unknown name lists the close ones; an unknown route project fails
/// the call rather than falling back to some other store.
#[tokio::test]
async fn project_resolution_refuses_paths_and_suggests_names() {
    let f = fixture().await;
    let c = client(f.port, "/mcp", legacy()).await;

    let err = call(
        &c,
        "query",
        json!({ "mode": "filter", "query": "x", "project": "/home/someone/alpha" }),
    )
    .await
    .unwrap_err();
    assert!(err.contains("is a path"), "{err}");

    let err = call(
        &c,
        "query",
        json!({ "mode": "filter", "query": "x", "project": "alpah" }),
    )
    .await
    .unwrap_err();
    assert!(err.contains("Close matches: alpha"), "{err}");

    // A label learned from a synced device (registry facts) names the
    // project too, and is offered as a close match.
    let mut reg = f.registry.load().await.unwrap();
    reg.labels.insert(f.project_id.clone(), "notes".into());
    f.registry.save(&reg).await.unwrap();
    call(
        &c,
        "query",
        json!({ "mode": "filter", "query": "x", "project": "notes" }),
    )
    .await
    .unwrap();
    let err = call(
        &c,
        "query",
        json!({ "mode": "filter", "query": "x", "project": "notez" }),
    )
    .await
    .unwrap_err();
    assert!(err.contains("notes"), "{err}");

    // An alias (§5.3) names its target, by id and on its route.
    let mut reg = f.registry.load().await.unwrap();
    reg.aliases
        .insert("00000000000000f1".into(), f.project_id.clone());
    f.registry.save(&reg).await.unwrap();
    call(
        &c,
        "query",
        json!({ "mode": "filter", "query": "x", "project": "00000000000000f1" }),
    )
    .await
    .unwrap();
    let aliased = client(f.port, "/mcp/p/00000000000000f1", legacy()).await;
    call(&aliased, "list", json!({})).await.unwrap();
    aliased.cancel().await.unwrap();

    let wrong = client(f.port, "/mcp/p/nothing-here", legacy()).await;
    let err = call(&wrong, "list", json!({})).await.unwrap_err();
    assert!(err.contains("No project 'nothing-here'"), "{err}");

    c.cancel().await.unwrap();
    wrong.cancel().await.unwrap();
}

/// The tool surface is the local one: same tools, same input schemas (the
/// golden file in engram-mcp pins them; this pins that the network server
/// serves that same router).
#[tokio::test]
async fn the_network_server_lists_the_local_tools() {
    let f = fixture().await;
    let c = client(f.port, "/mcp", discover()).await;
    let mut listed: Vec<String> = c
        .peer()
        .list_all_tools()
        .await
        .unwrap()
        .into_iter()
        .map(|t| t.name.to_string())
        .collect();
    listed.sort();
    let mut local = EngramDbServer::tool_names();
    local.sort();
    assert_eq!(listed, local);
    c.cancel().await.unwrap();
}

/// A maintenance tick gives every store its first full pass, and the next
/// tick does not repeat it inside the interval.
#[tokio::test]
async fn a_maintenance_tick_runs_each_store_once_per_interval() {
    let registry: Arc<dyn RegistryBackend> = Arc::new(InMemoryRegistry::new());
    let root = tempfile::TempDir::new().unwrap();
    let alpha = root.path().join("alpha");
    std::fs::create_dir(&alpha).unwrap();
    let store = MemoryStore::init(&alpha, registry.as_ref()).await.unwrap();
    register_on_machine(&alpha, &store.project_id).await;
    MemoryStore::open_global().await.unwrap();

    // No model: an empty cache, and no download. The pass then runs
    // without the jobs that embed, as it does on a machine without models.
    let models = tempfile::TempDir::new().unwrap();
    std::env::set_var("ENGRAMDB_MODEL_CACHE_DIR", models.path());
    std::env::set_var("ENGRAMDB_OFFLINE", "1");

    let state = NetworkState::new(registry, 1000);
    let cache = ProviderCache::new();
    let (_tx, rx) = tokio::sync::watch::channel(false);
    let mut schedule = maintenance::Schedule::default();
    let first = maintenance::tick(&state, &cache, None, &mut schedule, &rx).await;
    assert_eq!(first.full.len(), 2, "{first:?}");
    assert!(first.registry);
    let second = maintenance::tick(&state, &cache, None, &mut schedule, &rx).await;
    assert!(second.full.is_empty(), "{second:?}");
    assert!(!second.registry);
}

/// With `keep_all_transcripts = false` a project's full pass applies its
/// `[harvest]` retention; by default the server keeps every copy.
#[tokio::test]
async fn transcript_retention_runs_only_when_the_server_does_not_keep_all() {
    use engramdb::storage::transcript_archive::{archive_transcript, list_archives};
    let registry: Arc<dyn RegistryBackend> = Arc::new(InMemoryRegistry::new());
    let root = tempfile::TempDir::new().unwrap();
    let alpha = root.path().join("alpha");
    std::fs::create_dir(&alpha).unwrap();
    let store = MemoryStore::init(&alpha, registry.as_ref()).await.unwrap();
    register_on_machine(&alpha, &store.project_id).await;
    // Retention 0 days: every copy is too old.
    std::fs::write(
        alpha.join(".engramdb/config.toml"),
        "[harvest]\narchive_retention_days = 0\n",
    )
    .unwrap();
    let transcript = root.path().join("t.jsonl");
    std::fs::write(&transcript, "{\"type\":\"user\"}\n").unwrap();
    archive_transcript(&store.project_id, "s1", &transcript).unwrap();
    std::thread::sleep(Duration::from_millis(20));

    let models = tempfile::TempDir::new().unwrap();
    std::env::set_var("ENGRAMDB_MODEL_CACHE_DIR", models.path());
    std::env::set_var("ENGRAMDB_OFFLINE", "1");
    let state = NetworkState::new(registry, 1000);
    let cache = ProviderCache::new();
    let (_tx, rx) = tokio::sync::watch::channel(false);

    let mut keep_all = maintenance::Schedule::default();
    maintenance::tick(&state, &cache, None, &mut keep_all, &rx).await;
    assert_eq!(list_archives(&store.project_id).unwrap().len(), 1);

    let mut prune = maintenance::Schedule::default();
    prune.prune_transcripts = true;
    let report = maintenance::tick(&state, &cache, None, &mut prune, &rx).await;
    assert!(!report.full.is_empty(), "{report:?}");
    assert!(list_archives(&store.project_id).unwrap().is_empty());
}

/// `[server] local_daemon`: the server process answers on the daemon
/// socket, and stops answering when it shuts down.
#[tokio::test]
async fn the_server_serves_the_daemon_socket_when_asked() {
    use engramdb::daemon::client::query_status;
    let dir = tempfile::TempDir::new().unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let socket = dir.path().join("daemon.sock");
    let registry: Arc<dyn RegistryBackend> = Arc::new(InMemoryRegistry::new());
    let server = Server::build_with_registry(
        ServerOptions {
            local_daemon: Some(LocalDaemon {
                socket: socket.clone(),
                hooks: None,
            }),
            ..options()
        },
        registry,
    )
    .await
    .unwrap();

    let mut status = None;
    for _ in 0..100 {
        status = query_status(&socket).await.unwrap();
        if status.is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let status = status.expect("the daemon socket answers");
    assert_eq!(status.pid, std::process::id(), "served by this process");

    server.shutdown().await;
    assert!(query_status(&socket).await.unwrap().is_none());
}

/// A memory this server just created is found by `get` on `/mcp` at once,
/// even right after a miss rebuilt the id map (which a rebuild throttle
/// would otherwise answer with "not found" for 2 s).
#[tokio::test]
async fn get_finds_a_fresh_create_right_after_a_miss() {
    let f = fixture().await;
    let c = client(f.port, "/mcp", discover()).await;
    let miss = call(&c, "get", json!({ "id": "0000000000000000" })).await;
    assert!(miss.is_err(), "{miss:?}");

    let id = create(&c, "Fresh memory in alpha", Some("alpha")).await;
    let got = call(&c, "get", json!({ "id": id })).await.expect("get");
    assert_eq!(got["store"], json!(f.project_id), "{got}");
}

/// Without a session header a network call has no session: `task_current`
/// refuses it instead of keeping a task under a session id that only this
/// one request would ever use. With the header it works.
#[tokio::test]
async fn task_current_needs_a_session_on_the_network_server() {
    let f = fixture().await;
    let c = client(f.port, "/mcp/p/alpha", discover()).await;
    let refused = call(&c, "task_current", json!({ "task": "phase-2" })).await;
    assert!(
        refused
            .as_ref()
            .is_err_and(|e| e.contains("X-EngramDB-Session")),
        "{refused:?}"
    );

    let mut headers = std::collections::HashMap::new();
    headers.insert(
        axum::http::HeaderName::from_static("x-engramdb-session"),
        axum::http::HeaderValue::from_static("session-a"),
    );
    let config = StreamableHttpClientTransportConfig::with_uri(format!(
        "http://127.0.0.1:{}/mcp/p/alpha",
        f.port
    ))
    .custom_headers(headers);
    let transport = StreamableHttpClientTransport::with_client(http(), config);
    let c = ().serve_with_lifecycle(transport, discover()).await.unwrap();
    let set = call(&c, "task_current", json!({ "task": "phase-2" }))
        .await
        .expect("task_current with a session");
    assert_eq!(set["session_id"], "session-a", "{set}");
    let read = call(&c, "task_current", json!({})).await.unwrap();
    assert_eq!(read["task"], "phase-2", "{read}");
}

/// The handoff tools on the network server: `/mcp` with no project is
/// refused (a handoff belongs to a project), the git fields come from the
/// client, and without a session a save must name its predecessors.
#[tokio::test]
async fn handoffs_on_the_network_server() {
    let f = fixture().await;
    let body = "## What Was Worked On\nthe parser\n";
    let c = client(f.port, "/mcp", legacy()).await;
    let refused = call(&c, "handoff_save", json!({ "content": body })).await;
    assert!(
        refused
            .as_ref()
            .is_err_and(|e| e.contains("belong to a project")),
        "{refused:?}"
    );

    let c = client(f.port, "/mcp/p/alpha", discover()).await;
    let no_session = call(&c, "handoff_save", json!({ "content": body })).await;
    assert!(
        no_session.as_ref().is_err_and(|e| e.contains("no session")),
        "{no_session:?}"
    );
    let saved = call(
        &c,
        "handoff_save",
        json!({
            "content": body,
            "no_predecessor": true,
            "branch": "feat/parser",
            "head": "0123456789abcdef0123456789abcdef01234567",
        }),
    )
    .await
    .expect("handoff_save");
    assert_eq!(saved["branch"], "feat/parser", "{saved}");
    let loaded = call(&c, "handoff_load", json!({ "branch": "feat/parser" }))
        .await
        .expect("handoff_load");
    assert_eq!(loaded["loaded"]["id"], saved["id"], "{loaded}");
    // The server reads no git: nothing about a checkout in the drift.
    assert_eq!(loaded["loaded"]["drift"], json!([]), "{loaded}");
    let listed = call(&c, "handoff_list", json!({})).await.unwrap();
    assert_eq!(listed["total"], 1, "{listed}");
}

/// A link's `store` takes the same project names as `project`: a directory
/// name resolves, a path is refused before anything is written.
#[tokio::test]
async fn a_link_store_is_resolved_like_a_project() {
    let f = fixture().await;
    let c = client(f.port, "/mcp", legacy()).await;
    let target = create(&c, "Link target in alpha", Some("alpha")).await;
    let out = call(
        &c,
        "create",
        json!({
            "type": "decision",
            "summary": "Global memory that relates to alpha",
            "content": "Global memory that relates to alpha.",
            "title_strategy": "keyword",
            "links": [{ "to": target, "kind": "related_to", "store": "alpha" }],
        }),
    )
    .await
    .expect("create with a named link store");
    assert!(
        out.get("link_errors")
            .is_none_or(|e| e.as_array().is_some_and(|a| a.is_empty())),
        "{out}"
    );

    let refused = call(
        &c,
        "create",
        json!({
            "type": "decision",
            "summary": "Path link",
            "content": "Path link.",
            "links": [{ "to": target, "kind": "related_to", "store": "/srv/alpha" }],
        }),
    )
    .await;
    assert!(
        refused.as_ref().is_err_and(|e| e.contains("is a path")),
        "{refused:?}"
    );
}

mod server_budgets;
mod sync_routes;
