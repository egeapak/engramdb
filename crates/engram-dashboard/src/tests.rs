//! Router-level tests: the security guard, the API against real temp
//! stores, the embedded assets, and the "no writes on GET" property.
//!
//! Stores, the registry and the data dir are the per-process temp dirs the
//! `engram-test-support` ctor sets up, so each nextest process gets its own
//! machine.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use engramdb::ops::usage::{MemoryEvent, StoreRef, Surface, UsageKind};
use engramdb::storage::{paths, FileRegistry, MemoryStore, RegistryBackend};
use engramdb::types::{Challenge, Memory, MemoryType, Provenance, Status};
use tempfile::TempDir;
use tower::ServiceExt;

use crate::security::{Security, CSRF_HEADER};
use crate::{AppState, CurrentProject};

const TOKEN: &str = "test-token-0123456789abcdef";
const CSRF: &str = "test-csrf";
const HOST: &str = "127.0.0.1:7341";

fn security() -> Security {
    Security::with_secrets(HOST.parse().unwrap(), TOKEN.into(), CSRF.into())
}

fn app(current: Option<CurrentProject>) -> axum::Router {
    app_with(current, None, false)
}

fn app_with(
    current: Option<CurrentProject>,
    assets: Option<PathBuf>,
    writes: bool,
) -> axum::Router {
    crate::router(AppState::new(security(), assets, writes, current))
}

fn bearer() -> String {
    format!("Bearer {TOKEN}")
}

fn req(method: Method, uri: &str) -> axum::http::request::Builder {
    Request::builder()
        .method(method)
        .uri(uri)
        .header(header::HOST, HOST)
}

fn authed(uri: &str) -> Request<Body> {
    req(Method::GET, uri)
        .header(header::AUTHORIZATION, bearer())
        .body(Body::empty())
        .unwrap()
}

struct Res {
    status: StatusCode,
    headers: axum::http::HeaderMap,
    body: Vec<u8>,
}

impl Res {
    fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("not JSON ({e}): {}", String::from_utf8_lossy(&self.body)))
    }
    fn header(&self, name: header::HeaderName) -> &str {
        self.headers
            .get(&name)
            .unwrap_or_else(|| panic!("no {name} header"))
            .to_str()
            .unwrap()
    }
}

async fn send(app: &axum::Router, r: Request<Body>) -> Res {
    let res = app.clone().oneshot(r).await.unwrap();
    let status = res.status();
    let headers = res.headers().clone();
    let body = axum::body::to_bytes(res.into_body(), 16 << 20)
        .await
        .unwrap()
        .to_vec();
    Res {
        status,
        headers,
        body,
    }
}

async fn get_json(app: &axum::Router, uri: &str) -> (StatusCode, serde_json::Value) {
    let r = send(app, authed(uri)).await;
    let v = r.json();
    (r.status, v)
}

// ---------------------------------------------------------------------------
// Fixture: one project with a handful of memories and some usage.
// ---------------------------------------------------------------------------

struct Fixture {
    _tmp: TempDir,
    dir: PathBuf,
    id: String,
    current: CurrentProject,
    ids: Vec<String>,
}

fn memory(type_: MemoryType, summary: &str, logical: &[&str], tags: &[&str]) -> Memory {
    let mut m = Memory::new(
        type_,
        summary,
        format!("Body of **{summary}**."),
        Provenance::human(),
    );
    m.logical = logical.iter().map(|s| s.to_string()).collect();
    m.tags = tags.iter().map(|s| s.to_string()).collect();
    m
}

async fn fixture() -> Fixture {
    let tmp = TempDir::new().unwrap();
    let dir = std::fs::canonicalize(tmp.path()).unwrap().join("proj");
    std::fs::create_dir_all(&dir).unwrap();
    let registry = FileRegistry::global().unwrap();
    let store = MemoryStore::init(&dir, &registry).await.unwrap();

    let a = memory(
        MemoryType::Decision,
        "Use flock for writes",
        &["storage.lock"],
        &["locking"],
    );
    let b = memory(
        MemoryType::Hazard,
        "Never compare paths textually",
        &["storage.paths"],
        &["paths"],
    );
    let mut c = memory(MemoryType::Convention, "Hooks fail open", &["hooks"], &[]);
    c.status = Status::Challenged;
    c.challenges = vec![Challenge::new(
        "<script>alert(1)</script> contradicts the exit-2 rule",
    )];
    let mut d = memory(
        MemoryType::Decision,
        "Ship load-dynamic only",
        &[],
        &["build"],
    );
    d.supersedes = vec![a.id.clone()];
    let mut e = memory(MemoryType::Context, "Old context", &["build"], &[]);
    e.invalidated_at = Some(chrono::Utc::now() - chrono::Duration::days(1));
    let ids: Vec<String> = [&a, &b, &c, &d, &e].iter().map(|m| m.id.clone()).collect();
    for m in [&a, &b, &c, &d, &e] {
        store.create(m).await.unwrap();
    }

    // Usage: `a` fetched twice and retrieved once, `b` injected once.
    let owner = StoreRef::of(&store);
    let ev = |id: &str, kind| MemoryEvent::new(id, &store.project_id, kind, Surface::Cli);
    engramdb::ops::usage::write_events(
        &owner,
        &[
            ev(&a.id, UsageKind::Fetched),
            ev(&a.id, UsageKind::Fetched),
            ev(&a.id, UsageKind::Returned),
            ev(&b.id, UsageKind::Injected),
        ],
    );

    let current = CurrentProject::resolve(&dir).expect("fixture is a project");
    assert_eq!(current.id, store.project_id);
    Fixture {
        id: store.project_id.clone(),
        _tmp: tmp,
        dir,
        current,
        ids,
    }
}

// ---------------------------------------------------------------------------
// Security
// ---------------------------------------------------------------------------

#[tokio::test]
async fn api_requests_without_the_bearer_token_are_refused() {
    let app = app(None);
    for uri in ["/api/session", "/api/projects", "/api/nope"] {
        let r = send(&app, req(Method::GET, uri).body(Body::empty()).unwrap()).await;
        assert_eq!(r.status, StatusCode::UNAUTHORIZED, "{uri}");
        assert_eq!(r.json()["error"]["code"], "unauthorized");
    }
    // A wrong token, and the right one by every carrier but the header: a
    // query string lands in history and logs, and a cookie is shared with
    // every other server on 127.0.0.1, so neither is accepted.
    for r in [
        req(Method::GET, "/api/session")
            .header(header::AUTHORIZATION, "Bearer nope")
            .body(Body::empty())
            .unwrap(),
        req(Method::GET, &format!("/api/session?token={TOKEN}"))
            .body(Body::empty())
            .unwrap(),
        req(Method::GET, "/api/session")
            .header(header::COOKIE, format!("engramdb_dashboard_7341={TOKEN}"))
            .body(Body::empty())
            .unwrap(),
        req(Method::GET, "/api/session")
            .header(header::AUTHORIZATION, TOKEN)
            .body(Body::empty())
            .unwrap(),
    ] {
        assert_eq!(send(&app, r).await.status, StatusCode::UNAUTHORIZED);
    }
    let r = send(&app, authed("/api/session")).await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.json()["csrf"], CSRF);
}

#[tokio::test]
async fn static_files_are_public_and_never_set_a_cookie_or_redirect() {
    let app = app(None);
    // The page must load before it can read the fragment, so the files are
    // served without the token; they are the same for everyone.
    for uri in ["/", "/index.html", "/js/app.js", "/css/app.css"] {
        let r = send(&app, req(Method::GET, uri).body(Body::empty()).unwrap()).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}");
        assert!(r.headers.get(header::SET_COOKIE).is_none(), "{uri}");
    }
    // A stray `?token=` on a page is neither honoured nor traded for a
    // cookie: no redirect, so no `Location` to abuse as an open redirect.
    for uri in [
        format!("/?token={TOKEN}"),
        format!("//evil.example/?token={TOKEN}"),
    ] {
        let r = send(&app, req(Method::GET, &uri).body(Body::empty()).unwrap()).await;
        assert!(r.headers.get(header::LOCATION).is_none(), "{uri}");
        assert!(r.headers.get(header::SET_COOKIE).is_none(), "{uri}");
    }
    let page = send(&app, req(Method::GET, "/").body(Body::empty()).unwrap()).await;
    assert!(!String::from_utf8_lossy(&page.body).contains(TOKEN));
    assert_eq!(page.header(header::REFERRER_POLICY), "no-referrer");
}

#[tokio::test]
async fn the_page_declares_an_icon_it_serves() {
    // Without one a browser asks for `/favicon.ico` and logs its 404 as a
    // console error on every page.
    let index = std::str::from_utf8(crate::assets::find("index.html").unwrap().bytes).unwrap();
    assert!(
        index.contains(r#"<link rel="icon" href="favicon.svg" type="image/svg+xml">"#),
        "index.html must declare the icon"
    );
    let app = app(None);
    let r = send(
        &app,
        req(Method::GET, "/favicon.svg")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.header(header::CONTENT_TYPE), "image/svg+xml");
    let svg = String::from_utf8_lossy(&r.body);
    assert!(svg.starts_with("<svg ") && !svg.contains("<script") && !svg.contains("style"));
}

#[test]
fn the_launch_url_carries_the_token_in_the_fragment_only() {
    let url = security().launch_url();
    let (before, frag) = url.split_once('#').expect("a fragment");
    assert_eq!(before, format!("http://{HOST}/"));
    assert_eq!(frag, format!("token={TOKEN}"));
}

#[tokio::test]
async fn foreign_hosts_are_refused_even_with_the_token() {
    let app = app(None);
    for host in [
        Some("evil.example:7341"),
        Some("127.0.0.1:9999"),
        Some("localhost.evil.example:7341"),
        None,
    ] {
        let mut b = Request::builder().uri("/api/session");
        if let Some(h) = host {
            b = b.header(header::HOST, h);
        }
        let r = send(
            &app,
            b.header(header::AUTHORIZATION, bearer())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(r.status, StatusCode::FORBIDDEN, "{host:?}");
        assert_eq!(r.json()["error"]["code"], "host_not_allowed");
        // Refusals carry the security headers too.
        assert!(r
            .header(header::CONTENT_SECURITY_POLICY)
            .contains("default-src 'self'"));
    }
    for host in ["localhost:7341", "[::1]:7341"] {
        let r = send(
            &app,
            Request::builder()
                .uri("/api/session")
                .header(header::HOST, host)
                .header(header::AUTHORIZATION, bearer())
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(r.status, StatusCode::OK, "{host}");
    }
}

#[tokio::test]
async fn non_get_requests_need_origin_and_csrf() {
    let app = app(None);
    let post = |origin: Option<&str>, csrf: Option<&str>| {
        let mut b = req(Method::POST, "/api/projects").header(header::AUTHORIZATION, bearer());
        if let Some(o) = origin {
            b = b.header(header::ORIGIN, o);
        }
        if let Some(c) = csrf {
            b = b.header(CSRF_HEADER, c);
        }
        b.body(Body::empty()).unwrap()
    };
    let me = format!("http://{HOST}");
    for (origin, csrf) in [
        (None, Some(CSRF)),
        (Some("http://evil.example"), Some(CSRF)),
        (Some("http://localhost:7341"), Some(CSRF)), // not the Host the request named
        (Some(me.as_str()), None),
        (Some(me.as_str()), Some("wrong")),
    ] {
        let r = send(&app, post(origin, csrf)).await;
        assert_eq!(r.status, StatusCode::FORBIDDEN, "{origin:?} {csrf:?}");
        assert_eq!(r.json()["error"]["code"], "csrf");
    }
    // Both right: past the guard, where this path has no POST route.
    let r = send(&app, post(Some(&me), Some(CSRF))).await;
    assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED);
    // The same for a page path.
    let r = send(
        &app,
        req(Method::DELETE, "/")
            .header(header::AUTHORIZATION, bearer())
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(r.status, StatusCode::FORBIDDEN);
}

const PUBLIC: &str = "https://dash.example.com";

fn public_app() -> axum::Router {
    let origin = crate::PublicOrigin::parse(PUBLIC).unwrap();
    crate::router(AppState::new(
        security().with_public_origin(Some(origin)),
        None,
        false,
        None,
    ))
}

#[tokio::test]
async fn the_public_origin_host_is_accepted_and_others_still_refused() {
    let get = |host: &str| {
        Request::builder()
            .uri("/api/session")
            .header(header::HOST, host)
            .header(header::AUTHORIZATION, bearer())
            .body(Body::empty())
            .unwrap()
    };
    let app = public_app();
    for host in ["dash.example.com", "dash.example.com:443", HOST] {
        let r = send(&app, get(host)).await;
        assert_eq!(r.status, StatusCode::OK, "{host}");
    }
    for host in [
        "dash.example.com:80",
        "evil.example:7341",
        "dash.example.com.evil.example",
    ] {
        let r = send(&app, get(host)).await;
        assert_eq!(r.status, StatusCode::FORBIDDEN, "{host}");
        assert_eq!(r.json()["error"]["code"], "host_not_allowed");
    }
    // Without the setting the public name is a foreign host.
    let r = send(&app_with(None, None, false), get("dash.example.com")).await;
    assert_eq!(r.status, StatusCode::FORBIDDEN);
    // The token is still required behind the proxy.
    let r = send(
        &app,
        Request::builder()
            .uri("/api/session")
            .header(header::HOST, "dash.example.com")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(r.status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn non_get_requests_accept_exactly_the_public_origin() {
    let app = public_app();
    // A proxy may pass the public Host through or rewrite it to the bound
    // address; the browser's Origin is the public one either way.
    let post = |host: &str, origin: &str, csrf: &str| {
        Request::builder()
            .method(Method::POST)
            .uri("/api/projects")
            .header(header::HOST, host)
            .header(header::AUTHORIZATION, bearer())
            .header(header::ORIGIN, origin)
            .header(CSRF_HEADER, csrf)
            .body(Body::empty())
            .unwrap()
    };
    for host in ["dash.example.com", HOST] {
        let r = send(&app, post(host, PUBLIC, CSRF)).await;
        assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED, "{host}");
        let r = send(&app, post(host, PUBLIC, "wrong")).await;
        assert_eq!(r.status, StatusCode::FORBIDDEN, "{host}");
        assert_eq!(r.json()["error"]["code"], "csrf");
    }
    for origin in [
        "http://dash.example.com",
        "https://dash.example.com:8443",
        "https://dash.example.com/",
        "https://evil.example",
        "null",
    ] {
        let r = send(&app, post("dash.example.com", origin, CSRF)).await;
        assert_eq!(r.status, StatusCode::FORBIDDEN, "{origin}");
        assert_eq!(r.json()["error"]["code"], "csrf");
    }
    // A local Host keeps the local rule, plus the public origin only.
    let local = format!("http://{HOST}");
    let r = send(&app, post(HOST, &local, CSRF)).await;
    assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED);
    for origin in ["https://evil.example", "http://dash.example.com", "null"] {
        let r = send(&app, post(HOST, origin, CSRF)).await;
        assert_eq!(r.status, StatusCode::FORBIDDEN, "local host, {origin}");
    }
    // Without the setting the public origin is a foreign one.
    let r = send(&app_with(None, None, false), post(HOST, PUBLIC, CSRF)).await;
    assert_eq!(r.status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn every_response_carries_the_security_headers() {
    let app = app(None);
    for uri in ["/", "/js/app.js", "/api/session", "/api/nope", "/nope"] {
        let r = send(&app, authed(uri)).await;
        let csp = r.header(header::CONTENT_SECURITY_POLICY);
        assert!(csp.contains("default-src 'self'"), "{uri}: {csp}");
        assert!(
            csp.contains("script-src 'self'") && !csp.contains("unsafe-inline"),
            "{csp}"
        );
        assert!(csp.contains("frame-ancestors 'none'"), "{csp}");
        assert_eq!(r.header(header::X_FRAME_OPTIONS), "DENY", "{uri}");
        assert_eq!(r.header(header::REFERRER_POLICY), "no-referrer", "{uri}");
        assert_eq!(r.header(header::X_CONTENT_TYPE_OPTIONS), "nosniff", "{uri}");
    }
    let r = send(&app, authed("/api/session")).await;
    assert_eq!(r.header(header::CACHE_CONTROL), "no-store");
    assert_eq!(r.header(header::CONTENT_TYPE), "application/json");
    let r = send(&app, authed("/api/nope")).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND);
    assert_eq!(r.json()["error"]["code"], "unknown_endpoint");
}

#[tokio::test]
async fn embedded_assets_have_types_and_etags() {
    let app = app(None);
    let r = send(&app, authed("/js/app.js")).await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(r
        .header(header::CONTENT_TYPE)
        .starts_with("text/javascript"));
    let etag = r.header(header::ETAG).to_string();
    let r = send(
        &app,
        req(Method::GET, "/js/app.js")
            .header(header::IF_NONE_MATCH, &etag)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(r.status, StatusCode::NOT_MODIFIED);
    for bad in ["/../Cargo.toml", "/js/../../Cargo.toml", "/nope.js"] {
        assert_eq!(
            send(&app, authed(bad)).await.status,
            StatusCode::NOT_FOUND,
            "{bad}"
        );
    }
}

#[tokio::test]
async fn dev_mode_serves_from_disk_without_caching_and_stays_inside() {
    let tmp = TempDir::new().unwrap();
    let web = tmp.path().join("web");
    std::fs::create_dir_all(web.join("js")).unwrap();
    std::fs::write(web.join("index.html"), "<!doctype html><title>dev</title>").unwrap();
    std::fs::write(web.join("js/app.js"), "export {}").unwrap();
    std::fs::write(tmp.path().join("secret.txt"), "no").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(tmp.path().join("secret.txt"), web.join("leak.txt")).unwrap();
    let app = app_with(None, Some(web), false);
    let r = send(&app, authed("/")).await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(String::from_utf8_lossy(&r.body).contains("dev"));
    assert_eq!(r.header(header::CACHE_CONTROL), "no-store");
    assert_eq!(
        send(&app, authed("/../secret.txt")).await.status,
        StatusCode::NOT_FOUND
    );
    #[cfg(unix)]
    assert_eq!(
        send(&app, authed("/leak.txt")).await.status,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn session_reports_the_write_mode() {
    let (_, v) = get_json(&app(None), "/api/session").await;
    assert_eq!(v["allow_writes"], false);
    let (_, v) = get_json(&app_with(None, None, true), "/api/session").await;
    assert_eq!(v["allow_writes"], true);
}

// ---------------------------------------------------------------------------
// API
// ---------------------------------------------------------------------------

fn find<'a>(projects: &'a serde_json::Value, id: &str) -> &'a serde_json::Value {
    projects["projects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == id)
        .unwrap_or_else(|| panic!("no project {id} in {projects}"))
}

#[tokio::test]
async fn projects_lists_every_store_with_links_and_the_current_one() {
    let fx = fixture().await;
    let registry = FileRegistry::global().unwrap();

    // A worktree-like child with no store of its own, under the fixture.
    let child_dir = fx.dir.parent().unwrap().join("child");
    std::fs::create_dir_all(&child_dir).unwrap();
    registry
        .update_with_parent(&child_dir, "child-id-000001", Some(&fx.id))
        .await
        .unwrap();
    // A project whose directory is gone.
    let gone = fx.dir.parent().unwrap().join("gone");
    std::fs::create_dir_all(gone.join(".engramdb")).unwrap();
    registry.update(&gone, "gone-id-0000001").await.unwrap();
    std::fs::remove_dir_all(&gone).unwrap();
    // A group nobody has written to.
    let group = registry.create_group("team").await.unwrap();
    registry.subscribe(&fx.id, &group).await.unwrap();

    let (status, v) = get_json(&app(Some(fx.current.clone())), "/api/projects").await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["current"], fx.id.as_str());
    assert_eq!(v["projects"][0]["id"], fx.id.as_str(), "current first");

    let me = find(&v, &fx.id);
    assert_eq!(me["current"], true);
    assert_eq!(me["available"], true);
    assert_eq!(me["memory_count"], 5);
    assert_eq!(me["children"], serde_json::json!(["child-id-000001"]));
    assert_eq!(me["subscriptions"], serde_json::json!([group.clone()]));
    assert_eq!(me["schema"]["needs_migration"], false);

    let child = find(&v, "child-id-000001");
    assert_eq!(child["available"], false);
    assert_eq!(child["parent_id"], fx.id.as_str());
    assert!(child["unavailable_reason"]
        .as_str()
        .unwrap()
        .contains("sub-project"));
    // Children come right after their parent.
    assert_eq!(v["projects"][1]["id"], "child-id-000001");

    let gone = find(&v, "gone-id-0000001");
    assert_eq!(gone["available"], false);
    assert!(gone["unavailable_reason"]
        .as_str()
        .unwrap()
        .contains("no longer exists"));

    let g = find(&v, &group);
    assert_eq!(g["kind"], "group");
    assert_eq!(g["available"], false);
    assert_eq!(g["subscribers"], serde_json::json!([fx.id.clone()]));

    let global = find(&v, paths::GLOBAL_PROJECT_ID);
    assert_eq!(global["kind"], "global");

    // Unavailable stores answer 409, unknown ones 404.
    let app = app(Some(fx.current.clone()));
    let (s, v) = get_json(&app, "/api/projects/gone-id-0000001/stats").await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    assert_eq!(v["error"]["code"], "unavailable");
    let (s, v) = get_json(&app, "/api/projects/child-id-000001/memories").await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    let (s, v) = get_json(&app, "/api/projects/nope/stats").await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(v["error"]["code"], "unknown_project");
    let (s, v) = get_json(&app, "/api/projects/gone-id-0000001/relations").await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    let (s, v) = get_json(&app, "/api/projects/nope/relations").await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{v}");
    let (s, _) = get_json(
        &app,
        &format!("/api/projects/{}/stats", paths::GLOBAL_PROJECT_ID),
    )
    .await;
    assert_eq!(
        s,
        StatusCode::CONFLICT,
        "a global store never created is unavailable"
    );
}

#[tokio::test]
async fn stats_has_counts_usage_series_and_attention() {
    let fx = fixture().await;
    let (s, v) = get_json(
        &app(Some(fx.current.clone())),
        &format!("/api/projects/{}/stats", fx.id),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["total"], 5);
    assert_eq!(v["live"], 4);
    assert_eq!(v["invalidated"], 1);
    assert_eq!(v["usage"]["fetched"], 2);
    assert_eq!(v["usage"]["returned"], 1);
    assert_eq!(v["usage"]["injected"], 1);
    assert_eq!(v["usage"]["used_memories"], 2);
    // Per signal, never one summed "reads" number.
    assert_eq!(
        v["usage"]["last_7_days"],
        serde_json::json!({"returned": 1, "injected": 1, "fetched": 2})
    );
    assert_eq!(
        v["usage"]["previous_7_days"],
        serde_json::json!({"returned": 0, "injected": 0, "fetched": 0})
    );
    assert!(v["usage"].get("reads_last_7_days").is_none());
    assert_eq!(v["series"].as_array().unwrap().len(), 30);
    assert_eq!(v["project"]["id"], fx.id.as_str());
    let att = v["attention"].as_array().unwrap();
    let ch = att
        .iter()
        .find(|a| a["reason"] == "challenged")
        .expect("challenged item");
    assert_eq!(ch["id"], fx.ids[2].as_str());
    assert_eq!(ch["count"], 1);
    // Untrusted text comes back verbatim, as data.
    assert_eq!(
        ch["detail"],
        "<script>alert(1)</script> contradicts the exit-2 rule"
    );
    let scopes: Vec<&str> = v["by_scope"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l["name"].as_str().unwrap())
        .collect();
    assert_eq!(scopes, ["storage", "", "hooks"]);
    // Slots rank scopes over the whole store (the invalidated `build` scope
    // included): storage 2, then build and hooks 1 each, by name.
    let slots: Vec<serde_json::Value> = v["by_scope"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l["slot"].clone())
        .collect();
    assert_eq!(
        slots,
        [
            serde_json::json!(0),
            serde_json::Value::Null,
            serde_json::json!(2)
        ]
    );
    assert_eq!(ch["color_slot"], 2);
    assert!(v.get("rebuilding").is_none());
}

#[tokio::test]
async fn a_scope_has_one_slot_on_every_endpoint() {
    let fx = fixture().await;
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}", fx.id);
    let (_, list) = get_json(&app, &format!("{base}/memories?status=all")).await;
    let (_, stats) = get_json(&app, &format!("{base}/stats")).await;
    let facet = |name: &str| {
        list["facets"]["scopes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|l| l["name"] == name)
            .map(|l| l["slot"].clone())
    };
    for m in list["items"].as_array().unwrap() {
        let id = m["id"].as_str().unwrap();
        let (_, d) = get_json(&app, &format!("{base}/memories/{id}")).await;
        assert_eq!(m["color_slot"], d["color_slot"], "{id}: list vs detail");
        if let Some(scope) = m["top_scope"].as_str() {
            assert_eq!(
                Some(m["color_slot"].clone()),
                facet(scope),
                "{scope}: list vs facet"
            );
            if let Some(b) = stats["by_scope"]
                .as_array()
                .unwrap()
                .iter()
                .find(|l| l["name"] == scope)
            {
                assert_eq!(m["color_slot"], b["slot"], "{scope}: list vs stats");
            }
        } else {
            assert!(m.get("color_slot").is_none());
        }
    }
}

#[tokio::test]
async fn facets_count_what_the_status_filter_admits() {
    let fx = fixture().await;
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/memories", fx.id);
    let (_, v) = get_json(&app, &format!("{base}?status=invalidated")).await;
    assert_eq!(
        v["facets"]["types"],
        serde_json::json!([{"name": "context", "count": 1}])
    );
    let (_, v) = get_json(&app, &format!("{base}?status=challenged")).await;
    assert_eq!(
        v["facets"]["types"],
        serde_json::json!([{"name": "convention", "count": 1}])
    );
}

#[tokio::test]
async fn paging_is_keyed_so_a_new_row_never_repeats_one() {
    let fx = fixture().await;
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/memories?sort=criticality&limit=2", fx.id);
    let (_, p1) = get_json(&app, &base).await;
    let first: Vec<String> = p1["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    let cursor = p1["next_cursor"].as_str().unwrap().to_string();

    // A row that sorts first lands between the two page loads. An offset
    // cursor would now hand back page 1's last row again.
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    let mut top = memory(MemoryType::Decision, "Now the most critical", &[], &[]);
    top.criticality = 1.0;
    store.create(&top).await.unwrap();

    let (s, p2) = get_json(&app, &format!("{base}&cursor={cursor}")).await;
    assert_eq!(s, StatusCode::OK, "{p2}");
    let second: Vec<String> = p2["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(second.len(), 2);
    for id in &second {
        assert!(!first.contains(id), "{id} repeated across pages");
        assert_ne!(id, &top.id, "a row before the cursor is not on page 2");
    }
    // A cursor is bound to its sort.
    let (s, _) = get_json(
        &app,
        &format!(
            "/api/projects/{}/memories?sort=created&cursor={cursor}",
            fx.id
        ),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn a_long_summary_never_breaks_the_summary_sort_cursor() {
    let fx = fixture().await;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    // Longer than the cursor cap even before hex (multi-byte, escaped), and
    // two sharing their first few thousand characters.
    let long = "é\u{1}".repeat(1500);
    let mut ids = Vec::new();
    for tail in ["a", "b", "c"] {
        let m = memory(MemoryType::Decision, &format!("{long}{tail}"), &[], &[]);
        ids.push(m.id.clone());
        store.create(&m).await.unwrap();
    }
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/memories?sort=summary&limit=1", fx.id);
    let (s, mut page) = get_json(&app, &base).await;
    assert_eq!(s, StatusCode::OK, "{page}");
    let mut seen = Vec::new();
    loop {
        for m in page["items"].as_array().unwrap() {
            seen.push(m["id"].as_str().unwrap().to_string());
        }
        let Some(c) = page["next_cursor"].as_str().map(str::to_string) else {
            break;
        };
        assert!(c.len() <= 4096, "cursor of {} hex digits", c.len());
        let (s, next) = get_json(&app, &format!("{base}&cursor={c}")).await;
        assert_eq!(s, StatusCode::OK, "{next}");
        page = next;
    }
    // Every live row once (4 of the fixture + 3).
    assert_eq!(seen.len(), 7, "{seen:?}");
    let mut uniq = seen.clone();
    uniq.sort();
    uniq.dedup();
    assert_eq!(uniq.len(), 7);
    for id in &ids {
        assert!(seen.contains(id), "{id} never listed");
    }
}

#[tokio::test]
async fn a_store_with_a_genuinely_old_table_answers_409_not_400() {
    let fx = fixture().await;
    // The pre-0.3.0 shape: the epistemic columns are not in the table (on
    // LMDB: the index owes a rebuild, which a read-only handle refuses to
    // read through).
    engramdb::storage::test_support::downgrade_dropping(
        &fx.dir,
        &[
            "epistemic",
            "verified_at",
            "generality",
            "origin_task",
            "valid_from",
            "invalidated_at",
            "watch_paths",
        ],
        "0.2.0",
    )
    .await;
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}", fx.id);
    for path in ["stats", "memories", "doctor"] {
        let (s, v) = get_json(&app, &format!("{base}/{path}")).await;
        match s {
            StatusCode::CONFLICT => {
                assert_eq!(v["error"]["code"], "schema_behind", "{path}: {v}");
                assert!(
                    v["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains("engramdb reindex"),
                    "{path}: {v}"
                );
            }
            // A read that does not touch the missing columns still works,
            // and says the schema is behind.
            StatusCode::OK => assert_eq!(v["schema"]["needs_migration"], true, "{path}: {v}"),
            other => panic!("{path}: {other} {v}"),
        }
    }
    let (s, v) = get_json(&app, &format!("{base}/memories")).await;
    assert_eq!(s, StatusCode::CONFLICT, "listing needs the columns: {v}");
    // Still not migrated.
    let state_path = engramdb::storage::paths::index_state_path(&fx.id).unwrap();
    let m = engramdb::storage::index_state::load(&state_path)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(m.schema_version, "0.2.0");
}

#[tokio::test]
async fn memories_filter_sort_and_page() {
    let fx = fixture().await;
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/memories", fx.id);

    let (s, v) = get_json(&app, &base).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["total"], 5);
    assert_eq!(v["matched"], 4, "invalidated hidden by default");
    let a = v["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == fx.ids[0].as_str())
        .unwrap();
    assert_eq!(a["usage"]["fetched"], 2);
    assert_eq!(a["usage"]["returned"], 1);
    assert_eq!(a["top_scope"], "storage");
    assert_eq!(a["type"], "decision");
    assert!(a["usage"]["last_read_at"].is_string());

    let ids = |v: &serde_json::Value| -> Vec<String> {
        v["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap().to_string())
            .collect()
    };
    let (_, v) = get_json(&app, &format!("{base}?sort=fetched&limit=1")).await;
    assert_eq!(ids(&v), [fx.ids[0].clone()]);
    let cursor = v["next_cursor"].as_str().unwrap().to_string();
    let (_, v2) = get_json(
        &app,
        &format!("{base}?sort=fetched&limit=1&cursor={cursor}"),
    )
    .await;
    assert_eq!(ids(&v2), [fx.ids[1].clone()], "ties break by id");
    // Walk to the end: every live row once, then no cursor.
    let mut seen = ids(&v);
    let mut next = Some(cursor);
    while let Some(c) = next {
        let (_, p) = get_json(&app, &format!("{base}?sort=fetched&limit=1&cursor={c}")).await;
        seen.extend(ids(&p));
        next = p["next_cursor"].as_str().map(str::to_string);
    }
    assert_eq!(seen.len(), 4);
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), 4);

    let (_, v) = get_json(&app, &format!("{base}?kind=hazard")).await;
    assert_eq!(ids(&v), [fx.ids[1].clone()]);
    let (_, v) = get_json(&app, &format!("{base}?status=challenged")).await;
    assert_eq!(ids(&v), [fx.ids[2].clone()]);
    let (_, v) = get_json(&app, &format!("{base}?status=invalidated")).await;
    assert_eq!(ids(&v), [fx.ids[4].clone()]);
    let (_, v) = get_json(&app, &format!("{base}?status=all")).await;
    assert_eq!(v["matched"], 5);
    let (_, v) = get_json(&app, &format!("{base}?q=PATHS")).await;
    assert_eq!(ids(&v), [fx.ids[1].clone()]);
    let (_, v) = get_json(&app, &format!("{base}?tag=build")).await;
    assert_eq!(ids(&v), [fx.ids[3].clone()]);
    let (_, v) = get_json(&app, &format!("{base}?scope=storage")).await;
    assert_eq!(v["matched"], 2);
    let (_, v) = get_json(&app, &format!("{base}?top_scope=hooks,-")).await;
    let mut got = ids(&v);
    got.sort();
    let mut want = vec![fx.ids[2].clone(), fx.ids[3].clone()];
    want.sort();
    assert_eq!(got, want);
    assert_eq!(v["facets"]["types"][0]["name"], "decision");
    let (s, v) = get_json(&app, &format!("{base}?sort=scope")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    // Text sorts ascend, and "no scope" sorts first.
    assert!(v["items"][0].get("top_scope").is_none(), "{v}");
    assert_eq!(v["items"][1]["top_scope"], "hooks", "{v}");

    for bad in [
        "kind=nope",
        "sort=nope",
        // Renamed to `scope` (graph view v1.1).
        "sort=line",
        "dir=up",
        "status=nope",
        "cursor=x",
        "limit=x",
    ] {
        let (s, v) = get_json(&app, &format!("{base}?{bad}")).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}: {v}");
    }
}

#[tokio::test]
async fn memory_detail_has_usage_links_and_timeline() {
    let fx = fixture().await;
    let app = app(Some(fx.current.clone()));
    let (s, v) = get_json(
        &app,
        &format!("/api/projects/{}/memories/{}", fx.id, fx.ids[3]),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["memory"]["id"], fx.ids[3].as_str());
    assert_eq!(v["supersedes"][0]["id"], fx.ids[0].as_str());
    assert_eq!(v["supersedes"][0]["found"], true);
    assert_eq!(v["supersedes"][0]["summary"], "Use flock for writes");
    assert_eq!(v["series"].as_array().unwrap().len(), 30);
    assert_eq!(v["timeline"][0]["kind"], "created");

    // A prefix resolves; usage is exact for the memory.
    let prefix = &fx.ids[0][..28];
    let (s, v) = get_json(&app, &format!("/api/projects/{}/memories/{prefix}", fx.id)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["usage"]["fetched"], 2);
    let kinds: Vec<&str> = v["timeline"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["kind"].as_str().unwrap())
        .collect();
    assert!(
        kinds.contains(&"last_fetched") && kinds.contains(&"created"),
        "{kinds:?}"
    );

    let (s, v) = get_json(&app, &format!("/api/projects/{}/memories/ffffffff", fx.id)).await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{v}");
    assert_eq!(v["error"]["code"], "unknown_memory");
}

#[tokio::test]
async fn doctor_reports_a_healthy_store() {
    let fx = fixture().await;
    let (s, v) = get_json(
        &app(Some(fx.current.clone())),
        &format!("/api/projects/{}/doctor", fx.id),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["result"]["healthy"], true, "{v}");
    assert_eq!(v["result"]["indexed"], 5);
    assert_eq!(v["schema"]["needs_migration"], false);
}

#[tokio::test]
async fn stores_are_cached_and_a_stale_schema_is_reported_not_fixed() {
    let fx = fixture().await;
    let state_path = engramdb::storage::paths::index_state_path(&fx.id).unwrap();
    let mut m = engramdb::storage::index_state::load(&state_path)
        .await
        .unwrap()
        .unwrap();
    m.schema_version = "0.1.0".into();
    engramdb::storage::index_state::save(&state_path, &m)
        .await
        .unwrap();

    let state = AppState::new(security(), None, false, Some(fx.current.clone()));
    let app = crate::router(state.clone());
    for _ in 0..2 {
        let (s, v) = get_json(&app, &format!("/api/projects/{}/stats", fx.id)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["schema"]["needs_migration"], true);
        assert_eq!(v["schema"]["stored"], "0.1.0");
    }
    assert_eq!(state.stores.open_count().await, 1);
    let m = engramdb::storage::index_state::load(&state_path)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(m.schema_version, "0.1.0", "the dashboard never migrates");
}

/// An index can owe a rebuild while its version is current (it was lost, or
/// its rebuild was cut short): the reason names the rebuild, not a version
/// that is "older" than itself, and the project list says so too.
#[tokio::test]
async fn an_index_that_owes_a_rebuild_says_so_not_that_its_version_is_old() {
    let fx = fixture().await;
    let current = engramdb::storage::manifest::CURRENT_SCHEMA_VERSION;
    engramdb::storage::test_support::downgrade_dropping(&fx.dir, &[], current).await;
    let app = app(Some(fx.current.clone()));
    let (s, v) = get_json(&app, &format!("/api/projects/{}/memories", fx.id)).await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    assert_eq!(v["error"]["code"], "schema_behind");
    let said = v["error"]["message"].as_str().unwrap();
    assert!(said.contains("index must be rebuilt"), "{said}");
    assert!(!said.contains("older than"), "{said}");
    assert!(said.contains("engramdb reindex"), "{said}");

    let (_, v) = get_json(&app, "/api/projects").await;
    let schema = &find(&v, &fx.id)["schema"];
    assert_eq!(schema["needs_migration"], true, "{schema}");
    assert_eq!(schema["stored"], current, "{schema}");
}

/// The project list asks an open store, but not one opened under an id its
/// project no longer has: that one speaks for an index left behind.
#[tokio::test]
async fn the_project_list_does_not_ask_a_store_opened_under_an_old_id() {
    let fx = fixture().await;
    let state = AppState::new(security(), None, false, Some(fx.current.clone()));
    let app = crate::router(state.clone());
    let uri = format!("/api/projects/{}/memories", fx.id);
    let (s, v) = get_json(&app, &uri).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(state.stores.open_count().await, 1);
    std::fs::create_dir_all(fx.dir.join(".git")).unwrap();
    std::fs::write(
        fx.dir.join(".git/config"),
        "[remote \"origin\"]\n\turl = https://example.com/acme/moved.git\n",
    )
    .unwrap();
    std::fs::write(fx.dir.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    store.reindex().await.unwrap();
    let (s, v) = get_json(&app, "/api/projects").await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(state.stores.open_count().await, 0, "the old handle is gone");
}

/// A project's id follows its git remote, and its index with it: a dashboard
/// that had the store open shows the new index, not the one left behind.
#[tokio::test]
async fn a_project_whose_id_changed_is_opened_again() {
    let fx = fixture().await;
    let app = app(Some(fx.current.clone()));
    let uri = format!("/api/projects/{}/memories", fx.id);
    let (s, v) = get_json(&app, &uri).await;
    assert_eq!(s, StatusCode::OK, "{v}");

    std::fs::create_dir_all(fx.dir.join(".git")).unwrap();
    std::fs::write(
        fx.dir.join(".git/config"),
        "[remote \"origin\"]\n\turl = https://example.com/acme/moved.git\n",
    )
    .unwrap();
    std::fs::write(fx.dir.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    assert_ne!(store.project_id, fx.id, "the remote names the project");
    store.reindex().await.unwrap();
    let new = memory(MemoryType::Decision, "Added under the new id", &[], &[]);
    store.create(&new).await.unwrap();

    let (s, v) = get_json(&app, &uri).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(v.to_string().contains("Added under the new id"), "{v}");
}

/// ST-2 review: a store with a table but no index state (a stripped
/// committed manifest, nothing seeded on this machine yet) reads as an
/// unknown schema, not as behind: no 409 `schema_behind`, nothing created.
#[tokio::test]
async fn a_store_without_index_state_reads_as_unknown_not_behind() {
    let fx = fixture().await;
    let state_path = engramdb::storage::paths::index_state_path(&fx.id).unwrap();
    std::fs::remove_file(&state_path).unwrap();

    let app = app(Some(fx.current.clone()));
    let (s, v) = get_json(&app, "/api/projects").await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let me = find(&v, &fx.id);
    assert_eq!(me["schema"]["needs_migration"], false, "{me}");
    assert!(me["schema"]["stored"].is_null(), "{me}");

    let base = format!("/api/projects/{}", fx.id);
    for path in ["stats", "memories"] {
        let (s, v) = get_json(&app, &format!("{base}/{path}")).await;
        assert_eq!(s, StatusCode::OK, "{path}: {v}");
        if path == "stats" {
            assert_eq!(v["schema"]["needs_migration"], false, "{v}");
        }
    }
    assert!(!state_path.exists(), "the dashboard creates no index state");
}

#[tokio::test]
async fn the_cache_evicts_at_capacity_and_never_caches_a_failure() {
    use crate::projects::{Location, StoreKind};
    use crate::stores::StoreCache;
    let fx = fixture().await;
    let loc = |id: &str, root: &Path| Location {
        id: id.to_string(),
        kind: StoreKind::Project,
        root: root.to_path_buf(),
    };
    let other = TempDir::new().unwrap();
    let other_dir = std::fs::canonicalize(other.path()).unwrap();
    let cache = StoreCache::new(1);

    // Not a store yet: refused, and the refusal is not remembered...
    let b = loc("b", &other_dir);
    assert!(cache.get(&b).await.is_err());
    assert_eq!(cache.open_count().await, 0);
    // ...so once it becomes one, the next request opens it.
    MemoryStore::init(&other_dir, &FileRegistry::global().unwrap())
        .await
        .unwrap();
    let opened_b = cache.get(&b).await.unwrap();
    assert_eq!(opened_b.root(), other_dir.as_path());

    // Capacity 1: opening the fixture evicts `b`, and `b` reopens fine.
    let a = loc(&fx.id, &fx.dir);
    let opened_a = cache.get(&a).await.unwrap();
    assert_eq!(cache.open_count().await, 1);
    assert_eq!(opened_a.root(), fx.dir.as_path());
    assert!(!std::sync::Arc::ptr_eq(
        &opened_b,
        &cache.get(&b).await.unwrap()
    ));
    assert_eq!(cache.open_count().await, 1);
}

#[tokio::test]
async fn group_and_global_stores_with_memories_are_listed_and_readable() {
    let fx = fixture().await;
    let registry = FileRegistry::global().unwrap();
    let group = registry.create_group("team").await.unwrap();
    let gs = MemoryStore::init_group(&group).await.unwrap();
    gs.create(&memory(MemoryType::Convention, "Team rule", &["team"], &[]))
        .await
        .unwrap();
    let global = MemoryStore::init_global().await.unwrap();
    for n in ["Global one", "Global two"] {
        global
            .create(&memory(MemoryType::Context, n, &[], &[]))
            .await
            .unwrap();
    }

    let app = app(Some(fx.current.clone()));
    let (_, v) = get_json(&app, "/api/projects").await;
    let g = find(&v, &group);
    assert_eq!(g["available"], true, "{g}");
    assert_eq!(g["memory_count"], 1);
    let gl = find(&v, paths::GLOBAL_PROJECT_ID);
    assert_eq!(gl["available"], true, "{gl}");
    assert_eq!(gl["memory_count"], 2);

    for (id, n) in [(group.as_str(), 1), (paths::GLOBAL_PROJECT_ID, 2)] {
        let (s, v) = get_json(&app, &format!("/api/projects/{id}/stats")).await;
        assert_eq!(s, StatusCode::OK, "{id}: {v}");
        assert_eq!(v["total"], n, "{id}");
        assert_eq!(v["project"]["id"], id);
        let (s, v) = get_json(&app, &format!("/api/projects/{id}/memories")).await;
        assert_eq!(s, StatusCode::OK, "{id}: {v}");
        assert_eq!(v["matched"], n, "{id}");
    }
}

#[tokio::test]
async fn the_current_project_of_a_linked_worktree_is_its_main_checkout() {
    let tmp = TempDir::new().unwrap();
    let base = std::fs::canonicalize(tmp.path()).unwrap();
    let main = base.join("main");
    std::fs::create_dir_all(&main).unwrap();
    let git = |dir: &Path, args: &[&str]| {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(dir)
            .env("GIT_AUTHOR_NAME", "t")
            .env("GIT_AUTHOR_EMAIL", "t@example.com")
            .env("GIT_COMMITTER_NAME", "t")
            .env("GIT_COMMITTER_EMAIL", "t@example.com")
            .output()
            .expect("git");
        assert!(out.status.success(), "git {args:?}: {out:?}");
    };
    git(&main, &["init", "-q"]);
    git(&main, &["commit", "-q", "--allow-empty", "-m", "init"]);
    let wt = base.join("wt");
    git(&main, &["worktree", "add", "-q", wt.to_str().unwrap()]);
    MemoryStore::init(&main, &FileRegistry::global().unwrap())
        .await
        .unwrap();

    let cur = CurrentProject::resolve(&wt).expect("the worktree routes to main");
    assert_eq!(cur.root, main);
    assert_eq!(
        cur.id,
        engramdb::storage::project_id::compute_project_id(&main)
    );
    // And nothing was created in the worktree.
    assert!(!wt.join(".engramdb").exists());
}

#[cfg(unix)]
#[test]
fn the_launch_page_is_private_and_removed_on_drop() {
    use std::os::unix::fs::PermissionsExt as _;
    let url = security().launch_url();
    let page = crate::LaunchPage::write(&url).unwrap();
    let path = page.path();
    let dir = path.parent().unwrap().to_path_buf();
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&dir), 0o700);
    assert_eq!(mode(&path), 0o600);
    let html = std::fs::read_to_string(&path).unwrap();
    assert!(
        html.contains(&format!("content=\"0;url={url}\"")),
        "the redirect target"
    );
    drop(page);
    assert!(!dir.exists(), "deleted with the guard");
}

// ---------------------------------------------------------------------------
// No writes on GET
// ---------------------------------------------------------------------------

type Snapshot = BTreeMap<PathBuf, (u64, std::time::SystemTime)>;

fn tree(root: &Path, out: &mut Snapshot) {
    let Ok(rd) = std::fs::read_dir(root) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        let Ok(meta) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        // LMDB's reader table changes on every read, a read-only one too:
        // its presence counts, never its size or time.
        if p.file_name().is_some_and(|n| n == "lock.mdb") {
            out.insert(p.clone(), (0, std::time::UNIX_EPOCH));
            continue;
        }
        out.insert(p.clone(), (meta.len(), meta.modified().unwrap()));
        if meta.is_dir() {
            tree(&p, out);
        }
    }
}

fn machine(project: &Path) -> Snapshot {
    let mut out = Snapshot::new();
    tree(project, &mut out);
    tree(&paths::global_data_dir().unwrap(), &mut out);
    tree(&paths::global_config_dir().unwrap(), &mut out);
    out
}

#[tokio::test]
async fn no_endpoint_writes_anything() {
    let fx = fixture().await;
    // `open` would backfill this file; the dashboard must not.
    std::fs::remove_file(fx.dir.join(".engramdb").join(".gitignore")).unwrap();
    let before = machine(&fx.dir);
    let app = app(Some(fx.current.clone()));
    let id = &fx.id;
    for uri in [
        "/".to_string(),
        "/js/app.js".into(),
        "/api/session".into(),
        "/api/projects".into(),
        format!("/api/projects/{id}/stats"),
        format!("/api/projects/{id}/memories"),
        format!("/api/projects/{id}/memories?sort=fetched&q=a"),
        format!("/api/projects/{id}/memories/{}", fx.ids[0]),
        format!("/api/projects/{id}/memories/{}", fx.ids[2]),
        format!("/api/projects/{id}/doctor"),
        format!("/api/projects/{id}/graph"),
        format!("/api/projects/{id}/graph?include_invalidated=true&kinds=contradicts"),
        format!("/api/projects/{id}/relations"),
        format!("/api/projects/{id}/relations?subs=1&status=all&include_invalidated=true"),
        format!("/api/projects/{}/stats", paths::GLOBAL_PROJECT_ID),
    ] {
        let r = send(&app, authed(&uri)).await;
        assert!(
            r.status.is_success() || r.status == StatusCode::CONFLICT,
            "{uri}: {}",
            r.status
        );
    }
    assert_eq!(before, machine(&fx.dir), "a GET changed something on disk");
}

// ---------------------------------------------------------------------------
// Frontend guard rails
// ---------------------------------------------------------------------------

/// Every relative `import … from '…'` / `import('…')` / `export … from '…'`
/// / `new URL('…', import.meta.url)` (a module worker) in an embedded
/// module, resolved against the module's directory.
fn imports(path: &str, src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let dir = match path.rfind('/') {
        Some(i) => &path[..i],
        None => "",
    };
    for line in src.lines() {
        let t = line.trim_start();
        if t.starts_with("//") || t.starts_with('*') {
            continue;
        }
        let is_static =
            (t.starts_with("import ") || t.starts_with("export ")) && t.contains(" from ");
        let candidates: Vec<&str> = if is_static {
            vec![t.rsplit(" from ").next().unwrap()]
        } else if let Some(i) = t.find("import(") {
            vec![&t[i + 7..]]
        } else if t.starts_with("import '") || t.starts_with("import \"") {
            vec![&t[7..]]
        } else if let Some(i) = t.find("new URL(").filter(|_| t.contains("import.meta.url")) {
            // A module worker: `new Worker(new URL('./w.js', import.meta.url))`.
            vec![&t[i + 8..]]
        } else {
            vec![]
        };
        for c in candidates {
            let c = c.trim();
            let q = c.chars().next().unwrap_or(' ');
            if q != '\'' && q != '"' {
                continue;
            }
            let spec: String = c[1..].chars().take_while(|ch| *ch != q).collect();
            out.push(resolve(dir, &spec));
        }
    }
    out
}

fn resolve(dir: &str, spec: &str) -> String {
    assert!(
        spec.starts_with("./") || spec.starts_with("../"),
        "bare or absolute import {spec:?}: no bundler, no CDN"
    );
    let mut parts: Vec<&str> = dir.split('/').filter(|p| !p.is_empty()).collect();
    for seg in spec.split('/') {
        match seg {
            "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

#[test]
fn every_import_resolves_to_an_embedded_file() {
    let assets = crate::assets::embedded();
    let mut checked = 0;
    for a in assets.iter().filter(|a| a.path.ends_with(".js")) {
        let src = std::str::from_utf8(a.bytes).unwrap();
        for target in imports(a.path, src) {
            assert!(
                crate::assets::find(&target).is_some(),
                "{} imports {target}, which is not embedded",
                a.path
            );
            checked += 1;
        }
    }
    assert!(
        checked >= 10,
        "the import scan found only {checked} imports"
    );
    // And the page's own references.
    let index = std::str::from_utf8(crate::assets::find("index.html").unwrap().bytes).unwrap();
    for needle in ["src=\"", "href=\""] {
        for part in index.split(needle).skip(1) {
            let target: String = part.chars().take_while(|c| *c != '"').collect();
            if target.starts_with('#') {
                continue;
            }
            assert!(
                crate::assets::find(&target).is_some(),
                "index.html references {target}"
            );
        }
    }
}

/// What the core graph view calls on a style (`js/graph/themes/index.js`).
const GRAPH_STYLE_INTERFACE: &[&str] = &[
    "id",
    "name",
    "strings",
    "layout",
    "drawBackdrop",
    "drawNode",
    "drawEdge",
    "edgeSample",
    "legend",
];

/// Every graph style is a folder `js/graph/themes/<id>/` whose `index.js`
/// exports the whole interface as named exports (`export const` /
/// `export function`, never `= undefined` / `= null`), declares
/// `id = '<id>'`, names a layout the server computes (`graph/layouts.js`
/// `LAYOUTS`; a layout takes no options), and is listed in
/// the registry's `STYLES` (imported is not enough: only a listed style can
/// be picked). A missing export would only fail at run time, on the one page
/// that picks the style.
#[test]
fn every_graph_style_exports_the_interface() {
    let dirs = style_dirs();
    assert!(
        dirs.contains(&"grid") && dirs.contains(&"plain"),
        "styles found: {dirs:?}"
    );
    let registry_path = format!("{STYLE_ROOT}index.js");
    let registry = asset_text(&registry_path);
    let listed = registered_styles(&registry_path, registry);
    let layouts_js = asset_text("js/graph/layouts.js");
    let server = object_keys(layouts_js, "export const LAYOUTS = Object.freeze({");
    for dir in &dirs {
        let path = format!("{STYLE_ROOT}{dir}/index.js");
        let src = asset_text(&path);
        for name in GRAPH_STYLE_INTERFACE {
            assert!(exports(src, name), "{path} does not export {name:?}");
        }
        assert!(
            src.contains(&format!("export const id = '{dir}';")),
            "{path}: `id` must be its folder name, {dir:?}"
        );
        let layout = quoted_after(src, "export const layout = { name: ")
            .unwrap_or_else(|| panic!("{path}: `layout` must start `{{ name: '<layout>'`"));
        assert!(
            server.contains(&layout),
            "{path} names layout {layout:?}, which graph/layouts.js does not have ({server:?})"
        );
        assert!(
            [
                crate::layout::LayoutName::ScopeForce,
                crate::layout::LayoutName::Grid
            ]
            .iter()
            .any(|n| n.as_str() == layout),
            "{path} names layout {layout:?}, which the server does not compute"
        );
        assert!(
            src.contains(&format!(
                "export const layout = {{ name: '{layout}', options: {{}} }};"
            )),
            "{path}: a layout takes no options"
        );
        assert!(
            listed.contains(&path),
            "{path} is not listed in STYLES in {registry_path}: {listed:?}"
        );
    }
    assert_eq!(
        listed.len(),
        dirs.len(),
        "STYLES lists a style with no folder: {listed:?}"
    );
    // The checkers themselves.
    let probe = "export const identity = 1;\nexport function drawNodes() {}\n\
                 // export const legend = 1;\nexport const name = undefined;\nexport const strings = null;\n";
    for name in ["id", "drawNode", "legend", "name", "strings"] {
        assert!(!exports(probe, name), "{name}");
    }
    assert!(exports("export const id = 'x';", "id"));
    assert!(exports("export function legend(g, t) {", "legend"));
    assert_eq!(
        object_keys(
            "export const LAYOUTS = Object.freeze({ grid, 'force-scoped': f });",
            "export const LAYOUTS = Object.freeze({"
        ),
        ["grid", "force-scoped"]
    );
    let reg = "import * as a from './a/index.js';\nimport * as b from './b/index.js';\nexport const STYLES = [a];\n";
    assert_eq!(
        registered_styles("js/graph/themes/index.js", reg),
        ["js/graph/themes/a/index.js"]
    );
}

/// What the core canvas host (`js/graph/canvas/host.js`) calls on a style
/// that draws on a canvas: the style's `canvas` export, a frozen object.
const CANVAS_HOOKS: &[&str] = &[
    "look",
    "tokens",
    "backdrop",
    "drawBelow",
    "drawAbove",
    "edge",
    "drawEdges",
    "drawNodes",
];

/// Hooks the core calls only when a style defines them (`hooks.<name> ?`).
const CANVAS_OPTIONAL_HOOKS: &[&str] = &["edgeRank"];

/// Every `<prefix><name>` read in `src`, sorted and deduplicated.
fn names_after<'a>(src: &'a str, prefix: &str) -> Vec<&'a str> {
    let mut out: Vec<&str> = src
        .split(prefix)
        .skip(1)
        .map(|rest| {
            let end = rest
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .unwrap_or(rest.len());
            &rest[..end]
        })
        .filter(|n| !n.is_empty())
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// A style that asks for the canvas surface (`export const renderer =
/// 'canvas'`) exports `canvas`, imported from its own `canvas.js`, whose
/// `Object.freeze({ … })` names every hook in [`CANVAS_HOOKS`], each defined
/// in that file; the core calls nothing else on it (every `hooks.<name>` in
/// host.js and scene.js is listed, the optional ones in
/// [`CANVAS_OPTIONAL_HOOKS`] guarded at their call), and every field of
/// `look` the core reads is in the style's `look`, so the list cannot drift
/// from what the core needs. Plain draws on a canvas; Grid stays SVG (its
/// pictures are pinned pixel-identical to the SVG they were).
#[test]
fn a_canvas_style_exports_every_canvas_hook() {
    let host = asset_text("js/graph/canvas/host.js");
    let scene = asset_text("js/graph/canvas/scene.js");
    let mut called = names_after(host, "hooks.");
    called.extend(names_after(scene, "hooks."));
    called.sort_unstable();
    called.dedup();
    assert!(called.len() > 4, "the core calls too few hooks: {called:?}");
    for name in &called {
        assert!(
            CANVAS_HOOKS.contains(name) || CANVAS_OPTIONAL_HOOKS.contains(name),
            "the canvas core calls hooks.{name}, which CANVAS_HOOKS does not list"
        );
    }
    for name in CANVAS_OPTIONAL_HOOKS {
        assert!(
            host.contains(&format!("hooks.{name} ?")),
            "host.js calls the optional hook {name} without checking it exists"
        );
    }
    // The look fields the core reads (`look.x` in host.js, `lk.x` in scene.js).
    let mut fields = names_after(host, "look.");
    fields.extend(names_after(scene, "lk."));
    fields.sort_unstable();
    fields.dedup();
    assert!(
        fields.contains(&"fadeEdge") && fields.contains(&"hitWidth"),
        "no look fields found: {fields:?}"
    );
    let mut canvas_styles = Vec::new();
    for dir in style_dirs() {
        let path = format!("{STYLE_ROOT}{dir}/index.js");
        let src = asset_text(&path);
        let renderer = quoted_after(src, "export const renderer = ");
        assert!(
            matches!(renderer.as_deref(), None | Some("canvas") | Some("svg")),
            "{path}: renderer {renderer:?}"
        );
        if renderer.as_deref() != Some("canvas") {
            continue;
        }
        canvas_styles.push(dir);
        assert!(exports(src, "canvas"), "{path} does not export `canvas`");
        assert!(
            src.contains("from './canvas.js';"),
            "{path}: the canvas hooks live in ./canvas.js"
        );
        let hooks_path = format!("{STYLE_ROOT}{dir}/canvas.js");
        let hooks = asset_text(&hooks_path);
        let keys = object_keys(hooks, "export const canvas = Object.freeze({");
        let look = object_keys(hooks, "const look = Object.freeze({");
        for f in &fields {
            assert!(
                look.iter().any(|k| k == f),
                "{hooks_path}: `look` lacks {f:?}, which the canvas core reads ({look:?})"
            );
        }
        for name in CANVAS_OPTIONAL_HOOKS {
            if keys.iter().any(|k| k == name) {
                assert!(
                    hooks.contains(&format!("function {name}(")),
                    "{hooks_path} lists {name} but does not define it"
                );
            }
        }
        for name in CANVAS_HOOKS {
            assert!(
                keys.iter().any(|k| k == name),
                "{hooks_path}: `canvas` lacks {name:?} ({keys:?})"
            );
            assert!(
                hooks.contains(&format!("function {name}("))
                    || hooks.contains(&format!("const {name} = ")),
                "{hooks_path} does not define {name}"
            );
        }
    }
    assert_eq!(canvas_styles, ["plain"], "styles on the canvas surface");
}

/// The canvas surface's accessible list: one button per drawn memory
/// (`g.nodes`, every one, built in host.js), named by the same `nodeAria`
/// the SVG surface puts on a memory's `<g>`, so a screen reader hears the
/// same words whichever surface draws; and the picture has a role and a
/// label that counts the relations the filters leave.
#[test]
fn the_canvas_accessible_list_covers_every_memory() {
    let host = asset_text("js/graph/canvas/host.js");
    let scene = asset_text("js/graph/canvas/scene.js");
    assert!(
        host.contains("const nodes = S.nodes;") && scene.contains("const nodes = g.nodes.map("),
        "host.js: the memories it lists are every g.nodes entry (scene.js)"
    );
    // Built in idle slices after the first paint, or the rest at once when
    // the view moves focus to a memory (ensureList), every one in index order.
    let at = host
        .find("function makeButtons(deadline) {")
        .expect("host.js builds one button per memory");
    let body = &host[at..at + host[at..].find("\n  }\n").expect("unclosed makeButtons")];
    assert!(
        body.contains("while (made.length < nodes.length")
            && body.contains("const nd = nodes[made.length];")
            && body.contains("if (made.length === nodes.length) buttons = made;"),
        "makeButtons builds every memory's button, in index order"
    );
    assert!(
        host.contains("function ensureList() {\n    if (!buttons) makeButtons(null);"),
        "ensureList finishes the list at once"
    );
    for needle in [
        "document.createElement('button')",
        "'g-a11y-node'",
        "nodeAria(nd.n)",
        "dataset.i = nd.i",
    ] {
        assert!(body.contains(needle), "makeButtons lacks {needle}");
    }
    assert!(host.contains("import { nodeAria } from '../a11y.js';"));
    // The picture's role and label sit on an element that is never hidden
    // (the canvases take turns), and the label follows the filters.
    assert!(
        host.contains(
            "const pic = h('div', { class: 'g-cv-pic', role: 'img', 'aria-label': o.ariaLabel("
        ) && host.contains("pic.setAttribute('aria-label', o.ariaLabel(shown));"),
        "the picture has role img and the view's label, kept current"
    );
    assert!(
        !host.contains("pic.hidden"),
        "the picture element is never hidden"
    );
    let svg = asset_text("js/graph/surface-svg.js");
    assert!(svg.contains("import { nodeAria } from './a11y.js';"));
    assert!(svg.contains("'aria-label': nodeAria(n)"));
    // One place words a memory for assistive technology.
    let view = asset_text("js/views/graph.js");
    assert!(
        !view.contains("plural(n.degree, 'relation')"),
        "views/graph.js words a memory itself; use graph/a11y.js"
    );
}

const STYLE_ROOT: &str = "js/graph/themes/";

/// The style folders under [`STYLE_ROOT`], sorted.
fn style_dirs() -> Vec<&'static str> {
    let mut dirs: Vec<&str> = crate::assets::embedded()
        .iter()
        .filter_map(|a| a.path.strip_prefix(STYLE_ROOT))
        .filter_map(|rest| rest.split_once('/').map(|(dir, _)| dir))
        .collect();
    dirs.sort_unstable();
    dirs.dedup();
    dirs
}

fn asset_text(path: &str) -> &'static str {
    let a = crate::assets::find(path).unwrap_or_else(|| panic!("{path} is not embedded"));
    std::str::from_utf8(a.bytes).unwrap()
}

/// Whether `src` has a top-level named export `name` (`export const name …`
/// or `export [async] function name(`) that is not `undefined` / `null`.
fn exports(src: &str, name: &str) -> bool {
    src.lines().any(|l| {
        [
            "export const ",
            "export function ",
            "export async function ",
        ]
        .iter()
        .filter_map(|kw| l.strip_prefix(kw))
        .filter_map(|rest| rest.strip_prefix(name))
        .any(|after| {
            let value = after.trim_start().strip_prefix('=').map(str::trim_start);
            after.starts_with([' ', '(', '='])
                && !value.is_some_and(|v| {
                    v.starts_with("undefined") || v.starts_with("null") || v.starts_with("void")
                })
        })
    })
}

/// The first single-quoted string after `prefix` in `src`.
fn quoted_after(src: &str, prefix: &str) -> Option<String> {
    let rest = &src[src.find(prefix)? + prefix.len()..];
    let rest = rest.strip_prefix('\'')?;
    Some(rest[..rest.find('\'')?].to_string())
}

/// The keys of the object literal that follows `opener` (`{ a, 'b-c': f }`
/// gives `a`, `b-c`); flat objects only.
fn object_keys(src: &str, opener: &str) -> Vec<String> {
    let at = src.find(opener).unwrap_or_else(|| panic!("no {opener:?}")) + opener.len();
    let body = &src[at..at + src[at..].find('}').expect("unclosed object")];
    body.split(',')
        .map(|part| {
            part.split(':')
                .next()
                .unwrap()
                .trim()
                .trim_matches(['\'', '"'])
        })
        .filter(|k| !k.is_empty())
        .map(str::to_string)
        .collect()
}

/// The style modules `STYLES` lists, resolved through the registry's
/// `import * as <alias> from '…'` lines.
fn registered_styles(path: &str, src: &str) -> Vec<String> {
    let dir = &path[..path.rfind('/').unwrap()];
    let aliases: std::collections::HashMap<&str, String> = src
        .lines()
        .filter_map(|l| l.trim().strip_prefix("import * as "))
        .filter_map(|rest| rest.split_once(" from "))
        .map(|(alias, spec)| {
            let spec = spec.trim().trim_end_matches(';').trim_matches(['\'', '"']);
            (alias.trim(), resolve(dir, spec))
        })
        .collect();
    let at =
        src.find("export const STYLES = [").expect("no STYLES") + "export const STYLES = [".len();
    let body = &src[at..at + src[at..].find(']').expect("unclosed STYLES")];
    body.split(',')
        .map(str::trim)
        .filter(|a| !a.is_empty())
        .map(|a| {
            aliases
                .get(a)
                .unwrap_or_else(|| panic!("STYLES names {a}, not an imported style"))
                .clone()
        })
        .collect()
}

/// The server is the only source of every layout (`src/layout/`): the page
/// has no JS copy of scope-force, the scope overview or Grid's layout to
/// fall back on or to drift from, and no layout worker. `graph/layouts.js`
/// only names the layouts a style may pick.
#[test]
fn the_server_layouts_have_no_browser_copy() {
    let src = asset_text("js/graph/layouts.js");
    let names = object_keys(src, "export const LAYOUTS = Object.freeze({");
    assert_eq!(names, ["scope-force", "grid"], "layouts: {names:?}");
    for gone in [
        "js/graph/scope-force.js",
        "js/graph/scope-overview.js",
        "js/graph/themes/grid/layout.js",
        "js/graph/layout-worker.js",
    ] {
        assert!(crate::assets::find(gone).is_none(), "{gone} is embedded");
    }
    for a in crate::assets::embedded() {
        if a.path.ends_with(".js") {
            let text = std::str::from_utf8(a.bytes).unwrap();
            assert!(!text.contains("new Worker("), "{} starts a worker", a.path);
        }
    }
    assert!(
        asset_text("js/graph/themes/index.js").contains("export const DEFAULT_STYLE = 'plain';"),
        "Plain is the default style"
    );
}

/// The layout bench (`crates/engram-dashboard/bench/`) is a developer tool
/// that must not ship. build.rs embeds `web/` only, so today this cannot
/// fail by itself: it is a tripwire for the two ways that could change — the
/// embed root widening to the crate (a `bench/` path, or any `.mjs`, would
/// then be embedded) and the bench moving under `web/` (where every file is
/// embedded and scanned) — and it checks the bench is still where the docs
/// say.
#[test]
fn the_layout_bench_is_not_embedded() {
    for a in crate::assets::embedded() {
        assert!(
            !a.path.starts_with("bench/") && !a.path.ends_with(".mjs"),
            "{} is embedded",
            a.path
        );
    }
    let bench = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/layout.mjs");
    assert!(bench.is_file(), "{} is missing", bench.display());
}

/// Each style's CSS is `css/themes/<id>.css`, linked from index.html, and
/// every rule in it is under `[data-graph-style="<id>"]`, so picking another
/// style switches all of it off and two styles can never fight over a rule.
#[test]
fn every_graph_style_css_is_linked_and_scoped() {
    let index = asset_text("index.html");
    for dir in style_dirs() {
        let path = format!("css/themes/{dir}.css");
        let css = asset_text(&path);
        assert!(
            index.contains(&format!("href=\"{path}\"")),
            "index.html does not link {path}"
        );
        let scope = format!("[data-graph-style=\"{dir}\"] ");
        let selectors = css_selectors(css);
        assert!(!selectors.is_empty(), "{path} has no rules");
        for sel in selectors {
            for part in sel.split(',') {
                assert!(
                    part.trim().starts_with(&scope),
                    "{path}: selector {:?} is not under {scope:?}",
                    part.trim()
                );
            }
        }
    }
    assert_eq!(
        css_selectors("/* a { } */ .a, .b { x: 1 } @media (max-width: 9px) { .c { y: 2 } }"),
        [".a, .b", ".c"]
    );
}

/// Plain draws relations with its own tapered shapes (phase D), not with the
/// copy of Grid's arrowhead glyphs it started from: no `glyphs.js` under
/// Plain, no import of one, and none of Grid's relation-glyph rules
/// (`.cn` stroke, halo, chevron, ⊣ bar, ⚠ sign, stub caps) left in its CSS.
/// Grid keeps its own glyphs, untouched.
#[test]
fn plain_draws_relations_without_grid_glyphs() {
    for a in crate::assets::embedded() {
        if a.path.starts_with("js/graph/themes/plain/") {
            assert!(!a.path.ends_with("glyphs.js"), "{} is back", a.path);
            let src = std::str::from_utf8(a.bytes).unwrap();
            assert!(!src.contains("glyphs.js"), "{} imports glyphs", a.path);
            assert!(
                !src.contains("<marker") && !src.contains("'marker'"),
                "{}: arrowhead marker",
                a.path
            );
        }
    }
    let css = asset_text("css/themes/plain.css");
    for sel in css_selectors(css) {
        for glyph in [
            " .cn", " .halo", " .chev", " .term", " .wsign", " .cap", ".cap ",
        ] {
            assert!(
                !sel.contains(glyph),
                "plain.css keeps Grid's {glyph:?}: {sel}"
            );
        }
    }
    assert!(asset_text("js/graph/themes/grid/index.js").contains("from './glyphs.js'"));
}

/// The legend can never drift from the graph: Plain's relation samples
/// (legend, filter chips, tables, other pages) and its graph relations are
/// all built by the one geometry function, `relationPath`, and the legend is
/// handed exactly those samplers.
#[test]
fn plain_legend_swatches_share_the_relation_drawing() {
    let rel = asset_text("js/graph/themes/plain/relations.js");
    let body = |name: &str| {
        let at = rel
            .find(&format!("export function {name}("))
            .unwrap_or_else(|| panic!("relations.js has no {name}"));
        let rest = &rel[at..];
        // Up to the next top-level declaration.
        let end = rest[1..]
            .find("\nexport ")
            .or_else(|| rest[1..].find("\nfunction "))
            .map_or(rest.len(), |e| e + 1);
        &rest[..end]
    };
    for f in ["drawRelation", "relationSample", "stubSwatch"] {
        assert!(
            body(f).contains("relationPath("),
            "{f} does not draw with relationPath"
        );
    }
    let index = asset_text("js/graph/themes/plain/index.js");
    for want in [
        "export const edgeSample = relationSample;",
        "edgeSample: relationSample,",
        "stubSample: stubSwatch,",
        "direction: true,",
        "drawRelation(e, pts, ends)",
    ] {
        assert!(index.contains(want), "plain/index.js lacks {want:?}");
    }
    // The direction sentence is core wording, shown only for a tapered style.
    assert!(asset_text("js/graph/strings.js")
        .contains("legendDirection: 'Wide end: the memory that supports"));
    assert!(asset_text("js/graph/legend.js").contains("direction ? h('li'"));
    assert!(!asset_text("js/graph/themes/grid/index.js").contains("direction: true"));
}

/// The selector of every style rule in `css` (comments dropped, `@media` /
/// `@supports` blocks entered, other at-rules skipped).
fn css_selectors(css: &str) -> Vec<String> {
    let mut text = String::new();
    let mut rest = css;
    while let Some(i) = rest.find("/*") {
        text.push_str(&rest[..i]);
        rest = rest[i..].find("*/").map_or("", |j| &rest[i + j + 2..]);
    }
    text.push_str(rest);
    let mut out = Vec::new();
    let mut s = text.as_str();
    while let Some(open) = s.find('{') {
        let close_before = s.find('}').filter(|c| *c < open);
        if let Some(c) = close_before {
            // The end of an @media block.
            s = &s[c + 1..];
            continue;
        }
        let prelude = s[..open].trim();
        s = &s[open + 1..];
        if prelude.starts_with("@media") || prelude.starts_with("@supports") {
            continue;
        }
        if !prelude.starts_with('@') {
            out.push(prelude.to_string());
        }
        s = &s[s.find('}').map_or(s.len(), |c| c + 1)..];
    }
    out
}

#[test]
fn the_frontend_never_parses_html_or_inlines_script_or_style() {
    for a in crate::assets::embedded() {
        let src = String::from_utf8_lossy(a.bytes);
        for banned in [
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write",
            "eval(",
            "new Function",
        ] {
            // The DOM helper names the APIs it refuses in a comment.
            let hits = src
                .lines()
                .filter(|l| l.contains(banned) && !l.trim_start().starts_with("//"))
                .count();
            assert_eq!(hits, 0, "{} uses {banned}", a.path);
        }
        if a.path.ends_with(".html") {
            assert!(
                !src.contains("style="),
                "{}: inline style attribute",
                a.path
            );
            assert!(!src.contains("<style"), "{}: inline <style>", a.path);
            for script in src.split("<script").skip(1) {
                assert!(script.contains("src="), "{}: inline <script>", a.path);
            }
            assert!(
                !src.contains("http://") && !src.contains("https://"),
                "{}: external URL",
                a.path
            );
        }
    }
}

/// The single-quoted strings in the array literal that follows `opener`.
fn quoted_list(src: &str, opener: &str) -> Vec<String> {
    let at = src.find(opener).unwrap_or_else(|| panic!("no {opener:?}")) + opener.len();
    let body = &src[at..at + src[at..].find(']').expect("unclosed array")];
    body.split('\'')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect()
}

/// The details panel (graph/details.js) states every relation kind in words,
/// both directions of a directed one, contradictions first, through keys
/// graph/strings.js defines (a missing key would print the key itself).
#[test]
fn the_details_panel_words_every_relation_kind() {
    let kinds = quoted_list(asset_text("js/relations.js"), "export const KINDS = [");
    assert!(kinds.len() >= 6, "KINDS: {kinds:?}");
    let details = asset_text("js/graph/details.js");
    let table_at = details
        .find("export const PANEL_GROUPS = Object.freeze([")
        .expect("PANEL_GROUPS");
    let table = &details[table_at..table_at + details[table_at..].find("]);").unwrap()];
    let rows: Vec<(String, String, String)> = table
        .lines()
        .filter_map(|l| {
            let kind = quoted_after(l, "kind: ")?;
            let out = quoted_after(l, "out: ")?;
            let inn = quoted_after(l, "in: ")?;
            Some((kind, out, inn))
        })
        .collect();
    let listed: Vec<&str> = rows.iter().map(|r| r.0.as_str()).collect();
    for k in &kinds {
        assert!(
            listed.contains(&k.as_str()),
            "PANEL_GROUPS has no row for {k:?}"
        );
    }
    assert_eq!(
        listed.first(),
        Some(&"contradicts"),
        "contradictions come first"
    );
    let strings = asset_text("js/graph/strings.js");
    let words = |key: &str| {
        quoted_after(strings, &format!("\n  {key}: "))
            .unwrap_or_else(|| panic!("graph/strings.js has no {key:?}"))
    };
    let mut table_words = BTreeMap::new();
    for (kind, out, inn) in &rows {
        table_words.insert(kind.as_str(), (words(out), words(inn)));
    }
    let want = [
        ("contradicts", "Contradicts", "Contradicts"),
        ("supports", "Supports", "Supported by"),
        ("supersedes", "Supersedes", "Superseded by"),
        ("derived_from", "Derived from", "Source of"),
        ("duplicates", "Duplicates", "Duplicates"),
        ("related_to", "Related to", "Related to"),
        ("continues", "Continues", "Continued by"),
        ("learned", "Learned", "Learned in"),
    ];
    for (kind, out, inn) in want {
        assert_eq!(
            table_words.get(kind),
            Some(&(out.to_string(), inn.to_string())),
            "{kind}"
        );
    }
    assert!(
        strings.contains("\n  relOther: "),
        "a kind with no words is named"
    );
    // Direction, structurally: a memory reads `out` only for a relation it is
    // the source of. Swapping either expression flips every directed label
    // and would still pass the word table above; `node bench/details.mjs`
    // runs `groupRelations` from both ends of every kind.
    for needle in [
        "const incoming = !e.symmetric && e.src !== n.id;",
        "t(incoming ? known.in : known.out)",
        "const oid = e.src === n.id ? e.dst : e.src;",
    ] {
        assert!(
            details.contains(needle),
            "details.js no longer has {needle:?}"
        );
    }
}

/// Where code in `code` reaches the browser dialog `name` (`confirm`,
/// `alert`, `prompt`): through a global (`window.`, `globalThis.`, `self.`,
/// with or without a call, so `const ask = window.confirm` counts), or as a
/// bare call (`confirm(`, `confirm (`, `confirm?.(`) that is neither a method
/// (`x.confirm(`), part of a longer name (`confirmEdge(`, `$confirm(`) nor a
/// definition (`function confirm(`).
fn dialog_uses(code: &str, name: &str) -> Vec<usize> {
    let ident = |c: char| c.is_alphanumeric() || c == '_' || c == '$';
    let mut out = Vec::new();
    for (at, _) in code.match_indices(name) {
        let end = at + name.len();
        if code[end..].chars().next().is_some_and(ident) {
            continue;
        }
        let before = code[..at].trim_end();
        if let Some(obj) = before.strip_suffix('.').map(str::trim_end) {
            if ["window", "globalThis", "self"].iter().any(|g| {
                obj.ends_with(g)
                    && !obj[..obj.len() - g.len()].ends_with(|c: char| ident(c) || c == '.')
            }) {
                out.push(at);
            }
            continue;
        }
        if code[..at].ends_with(ident) || before.ends_with("function") {
            continue;
        }
        let rest = code[end..].trim_start();
        let rest = rest.strip_prefix("?.").unwrap_or(rest).trim_start();
        if rest.starts_with('(') {
            out.push(at);
        }
    }
    out
}

/// A confirm step is in the page (views/review.js), never a browser dialog:
/// `window.confirm` / `alert` / `prompt` block the page, cannot be styled or
/// read back by tests, and a browser may suppress them.
#[test]
fn the_frontend_never_opens_a_browser_dialog() {
    for a in crate::assets::embedded() {
        if !a.path.ends_with(".js") {
            continue;
        }
        let code = js_scan(std::str::from_utf8(a.bytes).unwrap()).code;
        for name in ["confirm", "alert", "prompt"] {
            assert_eq!(
                dialog_uses(&code, name),
                Vec::<usize>::new(),
                "{} uses {name}",
                a.path
            );
        }
    }
    // The checker itself.
    for hit in [
        "window.confirm(x)",
        "confirm(x)",
        "confirm (x)",
        "window.confirm?.(x)",
        "const ask = window.confirm; ask();",
        "globalThis.alert(1)",
        "self . prompt('x')",
        "if (a) alert(b);",
    ] {
        let name = ["confirm", "alert", "prompt"]
            .into_iter()
            .find(|n| hit.contains(n))
            .unwrap();
        assert_eq!(dialog_uses(hit, name).len(), 1, "missed {hit:?}");
    }
    for miss in [
        "api.confirmEdge(pid)",
        "box.confirm(x)",
        "$confirm(x)",
        "showConfirm(x)",
        "function confirm(x) {}",
        "myself.confirm(x)",
        "const confirmed = 1;",
    ] {
        assert!(
            dialog_uses(miss, "confirm").is_empty(),
            "false positive {miss:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Neutral wording: the core speaks of graph, memory, relation and scope
// ---------------------------------------------------------------------------

/// Metaphor words the core frontend must not use. Graph view v1.1 moved the
/// transit-map look into an optional theme: the core says graph, memory,
/// relation and scope, and only a theme's own strings may add flavour.
/// Matched case-insensitively anywhere in a file, comments included, since
/// none of them has an innocent meaning in this frontend. In a phrase, the
/// space stands for any run of whitespace, `-` or `_`, so "route-map",
/// "route_map" and a phrase broken across lines all count.
const BANNED_TERMS: &[&str] = &[
    "station",
    "metro",
    "route map",
    "connector",
    "interchange",
    "disruption",
    "network",
    "night map",
    "day map",
];

/// Names retired by the "line" → "scope" rename (API fields, the module,
/// its helper, the CSS colour tokens). Matched case-sensitively anywhere, so
/// a stale API field or import fails here rather than as an `undefined` on
/// the page.
const RETIRED_LINE_NAMES: &[&str] = &[
    "line_slot",
    "all_lines",
    "by_line",
    "facets.lines",
    "lineName",
    "lines.js",
    "--l-",
];

/// `x.line` / `x.lines` reads that are allowed in core JS. Every API object
/// names the field `top_scope` / `scopes`, so a bare read is a stale one that
/// would quietly draw "No scope" (or throw on `.filter`). The Grid layout's
/// own `lay.lines` output is read only inside the Grid style, which the scan
/// skips, so nothing is allowed in core today.
const LINE_READS_ALLOWED: &[&str] = &[];

/// Folders the wording scan skips: the Grid graph style, the one place that
/// may keep flavour words ("Night map", "<project> network") and its
/// layout's internal names (stations, `routes`, `lines`). Every other style
/// is core-scanned like the rest, so a new one starts neutral.
const WORDING_EXEMPT: &[&str] = &["js/graph/themes/grid/"];

/// Visible text where "line" means a line of text, not a scope.
const LINE_TEXT_ALLOWED: &[&str] = &["usage log lines"];

/// A JS module split for the wording scan.
struct JsScan {
    /// Quoted strings and the text parts of template literals (`${…}` is
    /// code again, nested templates included), with the byte offset each
    /// starts at.
    strings: Vec<(usize, String)>,
    /// The source with comments, string and template text and regex
    /// literals blanked to spaces (newlines kept, so offsets and line
    /// numbers still match): what is left is code.
    code: String,
}

/// Split a JS module into string literals and code (see [`JsScan`]).
///
/// A `/` opens a regex when the previous significant token cannot end an
/// expression: after an operator or opening punctuation (but not a postfix
/// `++`/`--`) and after a keyword such as `return`, `typeof` or `else`.
/// After `)`, `]`, `}`, an identifier or a literal it is a division. That is
/// the usual heuristic, and it has two declared blind spots: a regex right
/// after a control-flow `)` (`if (x) /re/.test(s)`) or after a block's `}`
/// is read as a division, so the strings after it on that line can be
/// misread. This frontend writes neither, and
/// `the_wording_scan_reads_strings_not_code` pins the shapes it does write.
fn js_scan(src: &str) -> JsScan {
    let b = src.as_bytes();
    let mut strings = Vec::new();
    let mut blank: Vec<(usize, usize)> = Vec::new();
    // Brace depth at each open `${`, innermost last.
    let mut open_exprs: Vec<usize> = Vec::new();
    let mut depth = 0usize;
    // The last two significant bytes and the last identifier: decide regex
    // vs division.
    let (mut prev, mut prev2) = (b'(', b'(');
    let mut word = String::new();
    let mut i = 0;
    // Reads template text from `start` to the closing backtick or the next
    // `${`; returns where code resumes and whether an expression opened.
    let template = |start: usize,
                    strings: &mut Vec<(usize, String)>,
                    blank: &mut Vec<(usize, usize)>|
     -> (usize, bool) {
        let mut j = start;
        while j < b.len() {
            match b[j] {
                b'\\' => j += 2,
                b'`' => {
                    strings.push((start, src[start..j].to_string()));
                    blank.push((start, j));
                    return (j + 1, false);
                }
                b'$' if b.get(j + 1) == Some(&b'{') => {
                    strings.push((start, src[start..j].to_string()));
                    blank.push((start, j));
                    return (j + 2, true);
                }
                _ => j += 1,
            }
        }
        blank.push((start, b.len()));
        (b.len(), false)
    };
    while i < b.len() {
        let c = b[i];
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            let start = i;
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            blank.push((start, i));
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'*') {
            let start = i;
            i = src[i + 2..].find("*/").map_or(b.len(), |k| i + 2 + k + 2);
            blank.push((start, i));
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_alphanumeric() || c == b'_' || c == b'$' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'$') {
                i += 1;
            }
            word = src[start..i].to_string();
            (prev2, prev) = (prev, b'a');
            continue;
        }
        let was_word = std::mem::take(&mut word);
        let resume_template = |at: usize,
                               strings: &mut Vec<(usize, String)>,
                               blank: &mut Vec<(usize, usize)>,
                               open_exprs: &mut Vec<usize>| {
            let (next, opened) = template(at, strings, blank);
            if opened {
                open_exprs.push(depth);
            }
            next
        };
        match c {
            b'\'' | b'"' => {
                let start = i + 1;
                let mut j = start;
                while j < b.len() && b[j] != c && b[j] != b'\n' {
                    j += if b[j] == b'\\' { 2 } else { 1 };
                }
                let end = j.min(b.len());
                strings.push((start, src[start..end].to_string()));
                blank.push((start, end));
                i = j + 1;
                (prev2, prev) = (prev, b'"');
            }
            b'`' => {
                i = resume_template(i + 1, &mut strings, &mut blank, &mut open_exprs);
                (prev2, prev) = (prev, b'"');
            }
            b'}' if open_exprs.last() == Some(&depth) => {
                open_exprs.pop();
                i = resume_template(i + 1, &mut strings, &mut blank, &mut open_exprs);
                (prev2, prev) = (prev, b'"');
            }
            b'/' => {
                let postfix = matches!((prev2, prev), (b'+', b'+') | (b'-', b'-'));
                let regex = (b"(,=:[!&|?{};+-*%<>~^".contains(&prev) && !postfix)
                    || matches!(
                        was_word.as_str(),
                        "return"
                            | "typeof"
                            | "case"
                            | "of"
                            | "in"
                            | "else"
                            | "void"
                            | "throw"
                            | "delete"
                            | "await"
                            | "yield"
                            | "new"
                            | "do"
                            | "instanceof"
                    );
                let start = i;
                i += 1;
                if regex {
                    let mut class = false;
                    while i < b.len() && b[i] != b'\n' {
                        match b[i] {
                            b'\\' => i += 1,
                            b'[' => class = true,
                            b']' => class = false,
                            b'/' if !class => break,
                            _ => {}
                        }
                        i += 1;
                    }
                    i += 1;
                    blank.push((start, i.min(b.len())));
                    (prev2, prev) = (prev, b'"');
                } else {
                    (prev2, prev) = (prev, b'/');
                }
            }
            _ => {
                if c == b'{' {
                    depth += 1;
                } else if c == b'}' {
                    depth = depth.saturating_sub(1);
                }
                (prev2, prev) = (prev, c);
                i += 1;
            }
        }
    }
    let mut code = b.to_vec();
    for (s, e) in blank {
        for ch in &mut code[s..e.min(b.len())] {
            if *ch != b'\n' {
                *ch = b' ';
            }
        }
    }
    JsScan {
        strings,
        // Only ASCII bytes became spaces, but a blanked range can split a
        // multi-byte character; lossy keeps the offsets.
        code: String::from_utf8_lossy(&code).into_owned(),
    }
}

/// Whether `text` uses the word "line"/"lines" on its own (not `line-height`,
/// `-webkit-line-clamp`, `online`, `inline`, `timeline`, `outlined`, …).
fn says_line(text: &str) -> bool {
    let mut t = text.to_lowercase();
    for ok in LINE_TEXT_ALLOWED {
        t = t.replace(ok, "");
    }
    let edge = |c: Option<char>| c.is_none_or(|c| !(c.is_alphanumeric() || c == '_' || c == '-'));
    t.match_indices("line").any(|(at, _)| {
        let rest = &t[at + 4..];
        let rest = rest.strip_prefix('s').unwrap_or(rest);
        edge(t[..at].chars().next_back()) && edge(rest.chars().next())
    })
}

/// Byte offsets where `term` occurs in `lower` (already lowercased); a space
/// in `term` matches any run of whitespace, `-` or `_`.
fn term_hits(lower: &str, term: &str) -> Vec<usize> {
    let mut words = term.split(' ');
    let first = words.next().unwrap_or_default();
    let rest: Vec<&str> = words.collect();
    lower
        .match_indices(first)
        .filter(|(at, _)| {
            let mut tail = &lower[at + first.len()..];
            rest.iter().all(|w| {
                let sep = tail.len()
                    - tail
                        .trim_start_matches(|c: char| c.is_whitespace() || c == '-' || c == '_')
                        .len();
                tail = &tail[sep..];
                let ok = sep > 0 && tail.starts_with(w);
                tail = tail.get(w.len()..).unwrap_or("");
                ok
            })
        })
        .map(|(at, _)| at)
        .collect()
}

/// The visible strings of one asset that say "line": a JS module's string
/// literals, an HTML page's text. CSS has no visible text (only property
/// names like `line-height`), and an `s('line', …)` call names the SVG
/// element, not a scope.
fn visible_line_words(path: &str, src: &str) -> Vec<(usize, String)> {
    if path.ends_with(".html") {
        return src
            .lines()
            .enumerate()
            .filter(|(_, l)| says_line(l))
            .map(|(n, l)| (n + 1, l.trim().to_string()))
            .collect();
    }
    if !path.ends_with(".js") {
        return Vec::new();
    }
    js_scan(src)
        .strings
        .into_iter()
        .filter(|(at, text)| !(text == "line" && src[..*at].ends_with("s('")))
        .filter(|(_, text)| says_line(text))
        .map(|(at, text)| (src[..at].matches('\n').count() + 1, text))
        .collect()
}

/// Bare `.line` / `.lines` property reads in a JS module's code (strings
/// and comments excluded), less [`LINE_READS_ALLOWED`], as (line, read).
fn line_reads(src: &str) -> Vec<(usize, String)> {
    let code = js_scan(src).code;
    let ident = |c: char| c.is_alphanumeric() || c == '_' || c == '$';
    let mut out = Vec::new();
    for (at, _) in code.match_indices(".line") {
        let after = &code[at + 5..];
        let after = after.strip_prefix('s').unwrap_or(after);
        if after.chars().next().is_some_and(ident) {
            continue;
        }
        let end = code.len() - after.len();
        let owner_start = code[..at]
            .char_indices()
            .rev()
            .take_while(|(_, c)| ident(*c))
            .last()
            .map_or(at, |(i, _)| i);
        let read = code[owner_start..end].to_string();
        if !LINE_READS_ALLOWED.contains(&read.as_str()) {
            out.push((code[..at].matches('\n').count() + 1, read));
        }
    }
    out
}

#[test]
fn the_wording_scan_reads_strings_not_code() {
    let src = "// one line per comment\n\
               const lines = src.split('\\n');\n\
               nodes.push(s('line', { class: 'grid' }));\n\
               const fence = /^\\s*```/.test(lines[i]) ? 'line-through' : a / b;\n\
               h('b', { title: `${name} line` }, 'All lines', 'inline', `${`x`}`);\n\
               /* 'lines' in a block comment */ const half = (a + b) / 2, t1 = 'A line';\n\
               const k = i++ / 2, t2 = 'B lines', m = arr[0] / 3, t3 = 'C line';\n\
               function f(s) { if (!s) return /'/.test(s) ? 'D lines' : ''; else return void /x'/ }\n";
    let hits: Vec<String> = visible_line_words("t.js", src)
        .into_iter()
        .map(|(n, t)| format!("{n}:{t}"))
        .collect();
    assert_eq!(
        hits,
        [
            "5: line",
            "5:All lines",
            "6:A line",
            "7:B lines",
            "7:C line",
            "8:D lines"
        ]
    );
    assert!(visible_line_words("t.css", ".a { line-height: 1 }").is_empty());
    assert_eq!(
        visible_line_words("t.html", "<p>\nOne line\n</p>"),
        [(2, "One line".to_string())]
    );
    // Property reads: code only, the allowed ones skipped.
    let reads = line_reads(
        "for (const l of lay.lines) f(n.line, g.lines.length, 'x.lines', o.lineup);\n\
         // m.line in a comment\n\
         const input = { line: n.top_scope }; badge(m.line);\n",
    );
    assert_eq!(
        reads,
        [
            (1, "lay.lines".to_string()),
            (1, "n.line".to_string()),
            (1, "g.lines".to_string()),
            (3, "m.line".to_string())
        ]
    );
    // Phrases match across `-`, `_` and line breaks.
    assert_eq!(
        term_hits("a route-map, a route\n  map, a router map", "route map"),
        [2, 15]
    );
}

#[test]
fn the_core_frontend_uses_neutral_words() {
    let mut problems = Vec::new();
    let mut scanned = 0;
    let mut saw_plain = false;
    for a in crate::assets::embedded() {
        if WORDING_EXEMPT.iter().any(|dir| a.path.starts_with(dir)) {
            continue;
        }
        saw_plain |= a.path.starts_with("js/graph/themes/plain/");
        let Ok(src) = std::str::from_utf8(a.bytes) else {
            continue;
        };
        scanned += 1;
        let line_of = |at: usize| src[..at].matches('\n').count() + 1;
        let lower = src.to_lowercase();
        for term in BANNED_TERMS {
            for at in term_hits(&lower, term) {
                problems.push(format!("{}:{}: banned word {term:?}", a.path, line_of(at)));
            }
        }
        for name in RETIRED_LINE_NAMES {
            for (at, _) in src.match_indices(name) {
                problems.push(format!(
                    "{}:{}: retired name {name:?} (renamed to a scope name)",
                    a.path,
                    line_of(at)
                ));
            }
        }
        for (n, text) in visible_line_words(a.path, src) {
            problems.push(format!(
                "{}:{n}: \"line\" in visible text {text:?}: say \"scope\" (or add a \
                 line-of-text phrase to LINE_TEXT_ALLOWED)",
                a.path
            ));
        }
        if a.path.ends_with(".js") {
            for (n, read) in line_reads(src) {
                problems.push(format!(
                    "{}:{n}: bare read {read:?}: the API field is `top_scope` (or \
                     `scopes`); add it to LINE_READS_ALLOWED only if it is not API data",
                    a.path
                ));
            }
        }
    }
    assert!(scanned >= 15, "the wording scan saw only {scanned} assets");
    assert!(saw_plain, "the Plain graph style must be scanned like core");
    assert!(
        problems.is_empty(),
        "metaphor words in the core frontend (only a theme may use them):\n  {}",
        problems.join("\n  ")
    );
}

// ---------------------------------------------------------------------------
// Edges: the graph endpoint and the confirm/reject writes
// ---------------------------------------------------------------------------

use engramdb::ops::links::{self as ops_links, LinkKind, LinkOrigin, LinkParams, LinkStatus};

/// The base fixture plus edges of every review state: a proposed NLI
/// contradiction `b ⊣ c`, a confirmed `b supports d`, a proposed similarity
/// `c related_to d`, and `b derived_from` a memory that was then deleted.
struct EdgeFixture {
    fx: Fixture,
    gone: String,
}

async fn edge_fixture() -> EdgeFixture {
    let fx = fixture().await;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    let edge = |src: &str, kind, dst: &str, origin, status, confidence| LinkParams {
        src: src.to_string(),
        kind,
        dst: dst.to_string(),
        dst_store: None,
        confidence: Some(confidence),
        origin,
        status: Some(status),
        note: None,
    };
    let (b, c, d) = (&fx.ids[1], &fx.ids[2], &fx.ids[3]);
    let gone = memory(MemoryType::Context, "Deleted later", &[], &[]);
    store.create(&gone).await.unwrap();
    for p in [
        edge(
            b,
            LinkKind::Contradicts,
            c,
            LinkOrigin::Nli,
            LinkStatus::Proposed,
            0.91,
        ),
        edge(
            b,
            LinkKind::Supports,
            d,
            LinkOrigin::Human,
            LinkStatus::Confirmed,
            1.0,
        ),
        edge(
            c,
            LinkKind::RelatedTo,
            d,
            LinkOrigin::Similarity,
            LinkStatus::Proposed,
            0.84,
        ),
        edge(
            b,
            LinkKind::DerivedFrom,
            &gone.id,
            LinkOrigin::Human,
            LinkStatus::Confirmed,
            1.0,
        ),
    ] {
        ops_links::link(&store, p, Surface::Cli).await.unwrap();
    }
    store.delete(&gone.id).await.unwrap();
    // The challenge NLI wrote alongside the proposed contradiction.
    engramdb::nli::challenge_memory(
        &store,
        c,
        &format!(
            "NLI contradiction (score: 0.91): new memory 'x' ({b}) contradicts this observation"
        ),
        None,
    )
    .await
    .unwrap();
    EdgeFixture { fx, gone: gone.id }
}

fn edge_of<'a>(edges: &'a serde_json::Value, kind: &str) -> &'a serde_json::Value {
    edges
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["kind"] == kind)
        .unwrap_or_else(|| panic!("no {kind} edge in {edges}"))
}

#[tokio::test]
async fn a_store_without_an_edges_table_still_has_a_graph() {
    // No `link` ever ran, so there is no edges table: the graph is the
    // memories plus the one edge a memory file itself declares
    // (`d.supersedes = [a]`), never an error.
    let fx = fixture().await;
    let (s, v) = get_json(
        &app(Some(fx.current.clone())),
        &format!("/api/projects/{}/graph", fx.id),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let edges = v["edges"].as_array().unwrap();
    assert!(edges.iter().all(|e| e["kind"] == "supersedes"), "{v}");
    assert_eq!(v["counts"]["proposed"], 0);
    // Invalidated memories are hidden by default (the fixture has one).
    assert_eq!(v["shown_nodes"], 4);
    assert_eq!(v["truncated"], false);
    let (_, v) = get_json(
        &app(Some(fx.current.clone())),
        &format!("/api/projects/{}/graph?include_invalidated=true", fx.id),
    )
    .await;
    assert_eq!(v["shown_nodes"], 5);
}

/// The banner's total counts what the graph can draw: a proposed
/// contradiction whose other end was deleted or lives in another store too,
/// in an opened scope and in the totals-only answer alike.
#[tokio::test]
async fn the_total_of_contradictions_counts_dangling_and_cross_store_ones() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    let gone = memory(MemoryType::Context, "Deleted later too", &[], &[]);
    store.create(&gone).await.unwrap();
    for (dst, dst_store) in [
        (gone.id.clone(), None),
        ("far-1".to_string(), Some("aaaabbbbccccdddd".to_string())),
    ] {
        store
            .update_with(&fx.ids[3], |m| {
                let mut link =
                    engramdb::types::Link::new(&dst, LinkKind::Contradicts, LinkOrigin::Nli);
                link.store = dst_store;
                link.status = LinkStatus::Proposed;
                m.links.push(link);
                Ok(())
            })
            .await
            .unwrap();
    }
    store.delete(&gone.id).await.unwrap();
    let app = app(Some(fx.current.clone()));
    for query in ["", "?limit=1", "?top_scope=storage", "?summary_over=1"] {
        let uri = format!("/api/projects/{}/graph{query}", fx.id);
        let (s, v) = get_json(&app, &uri).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let all = &v["counts"]["all_proposed_contradictions"];
        assert_eq!(all, 3, "{query}: {}", v["counts"]);
        if query.is_empty() {
            assert_eq!(v["counts"]["proposed_contradictions"], 3);
        }
    }
}

#[tokio::test]
async fn the_graph_has_nodes_edges_states_and_bounds() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/graph", fx.id);
    let (s, v) = get_json(&app, &base).await;
    assert_eq!(s, StatusCode::OK, "{v}");

    let c = edge_of(&v["edges"], "contradicts");
    assert_eq!(c["status"], "proposed");
    assert_eq!(c["origin"], "nli");
    assert!((c["confidence"].as_f64().unwrap() - 0.91).abs() < 1e-9);
    assert_eq!(c["state"], "live");
    assert_eq!(edge_of(&v["edges"], "supports")["status"], "confirmed");
    assert_eq!(edge_of(&v["edges"], "related_to")["origin"], "similarity");
    let dangling = edge_of(&v["edges"], "derived_from");
    assert_eq!(dangling["state"], "dangling");
    assert_eq!(dangling["dst"], ef.gone.as_str());
    assert_eq!(v["counts"]["proposed"], 2);
    assert_eq!(v["counts"]["proposed_contradictions"], 1);
    assert_eq!(v["counts"]["dangling"], 1);
    // In one order whatever the index scan returned (it is the drawing's
    // stacking): by source, far store, target, kind.
    let order: Vec<(String, String, String, String)> = v["edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            let s = |k: &str| e[k].as_str().unwrap_or("").to_string();
            (s("src"), s("dst_store"), s("dst"), s("kind"))
        })
        .collect();
    let mut sorted = order.clone();
    sorted.sort();
    assert_eq!(order, sorted, "{v}");

    let node = v["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["id"] == fx.ids[1].as_str())
        .unwrap();
    assert_eq!(node["degree"], 3);
    assert!(node["top_scope"].is_string(), "{node}");
    assert!(node["color_slot"].is_u64(), "{node}");

    // `top_scope=` narrows to some top-level scopes (`-` is "no logical scope"), and
    // `scopes` still offers every one, so the picker never shrinks.
    let (_, v) = get_json(&app, &format!("{base}?top_scope=hooks,-")).await;
    let mut got: Vec<&str> = v["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n["id"].as_str().unwrap())
        .collect();
    got.sort();
    let mut want = vec![fx.ids[2].as_str(), fx.ids[3].as_str()];
    want.sort();
    assert_eq!(got, want);
    let names = |key: &str| -> Vec<String> {
        v[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l["name"].as_str().unwrap().to_string())
            .collect()
    };
    assert!(names("scopes").contains(&"storage".to_string()), "{v}");
    let storage = v["scopes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["name"] == "storage")
        .unwrap();
    assert_eq!(storage["shown"], 0, "{v}");

    // Filters: kinds, proposed.
    let (_, v) = get_json(&app, &format!("{base}?kinds=supports")).await;
    assert_eq!(v["edges"].as_array().unwrap().len(), 1);
    let (_, v) = get_json(&app, &format!("{base}?include_proposed=false")).await;
    assert!(v["edges"]
        .as_array()
        .unwrap()
        .iter()
        .all(|e| e["status"] != "proposed"));

    // Bounded: the best-connected memory survives a limit of 1, and the
    // page says it is partial.
    let (_, v) = get_json(&app, &format!("{base}?limit=1")).await;
    assert_eq!(v["truncated"], true);
    assert_eq!(v["shown_nodes"], 1);
    assert_eq!(v["nodes"][0]["id"], fx.ids[1].as_str());
    for bad in ["kinds=nope", "limit=many", "include_proposed=maybe"] {
        let (s, v) = get_json(&app, &format!("{base}?{bad}")).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}: {v}");
    }
}

/// `v[key]` as `name → entry` (scope lists) or `"a|b|directed" → entry`.
fn by_name(v: &serde_json::Value, key: &str) -> BTreeMap<String, serde_json::Value> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("no {key} in {v}"))
        .iter()
        .map(|x| {
            let k = if x.get("a").is_some() {
                format!(
                    "{}|{}|{}",
                    x["a"].as_str().unwrap(),
                    x["b"].as_str().unwrap(),
                    x["directed"]
                )
            } else if x.get("node").is_some() {
                format!(
                    "{}|{}",
                    x["node"].as_str().unwrap(),
                    x["scope"].as_str().unwrap()
                )
            } else {
                x["name"].as_str().unwrap().to_string()
            };
            (k, x.clone())
        })
        .collect()
}

#[tokio::test]
async fn scope_totals_are_counted_before_the_limit() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let app = app(Some(fx.current.clone()));
    // A limit of one memory: the totals still cover all four admitted ones
    // (the invalidated `build` memory is not admitted by default).
    let (s, v) = get_json(&app, &format!("/api/projects/{}/graph?limit=1", fx.id)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["shown_nodes"], 1);
    let scopes = by_name(&v, "scopes");
    assert_eq!(
        scopes.keys().map(String::as_str).collect::<Vec<_>>(),
        ["", "hooks", "storage"],
        "{v}"
    );
    assert_eq!(scopes["storage"]["count"], 2);
    assert_eq!(
        scopes["storage"]["shown"], 1,
        "the best-connected memory, b"
    );
    assert_eq!(scopes["hooks"]["shown"], 0);
    let subs: Vec<(&str, u64)> = scopes["storage"]["subs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| (x["name"].as_str().unwrap(), x["count"].as_u64().unwrap()))
        .collect();
    assert_eq!(subs, [("storage.lock", 1), ("storage.paths", 1)]);
    assert!(scopes["hooks"]["subs"].as_array().unwrap().is_empty());

    // Symmetric kinds per unordered pair, directed ones per ordered pair; a
    // relation to a deleted memory has no far scope and is not counted.
    let pairs = by_name(&v, "scope_edges");
    assert_eq!(
        pairs.keys().map(String::as_str).collect::<Vec<_>>(),
        [
            "hooks|storage|false",
            "storage||true",
            "|hooks|false",
            "|storage|true"
        ],
        "{v}"
    );
    let c = &pairs["hooks|storage|false"];
    assert_eq!(c["count"], 1);
    assert_eq!(c["contradictions"], 1);
    assert_eq!(c["proposed"], 1);
    assert_eq!(c["kinds"]["contradicts"]["proposed"], 1);
    assert_eq!(pairs["storage||true"]["kinds"]["supports"]["confirmed"], 1);
    assert_eq!(
        pairs["|storage|true"]["kinds"]["supersedes"]["confirmed"],
        1
    );
    assert_eq!(pairs["|hooks|false"]["proposed"], 1);
    // Only an opened scope has stubs.
    assert!(
        v.get("stubs").is_none() && v.get("stub_scopes").is_none(),
        "{v}"
    );
}

#[tokio::test]
async fn an_opened_scope_has_its_memories_and_one_stub_per_far_scope() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let (b, c) = (&fx.ids[1], &fx.ids[2]);
    let app = app(Some(fx.current.clone()));
    let (s, v) = get_json(
        &app,
        &format!("/api/projects/{}/graph?top_scope=storage", fx.id),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let mut ids: Vec<&str> = v["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n["id"].as_str().unwrap())
        .collect();
    ids.sort();
    let mut want = vec![fx.ids[0].as_str(), b.as_str()];
    want.sort();
    assert_eq!(ids, want, "only the opened scope's memories");
    // No relation inside storage; the dangling derived_from stays a stub of b.
    let kinds: Vec<&str> = v["edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["derived_from"], "{v}");
    // Leaving relations: b ⊣ c (hooks), b supports d and d supersedes a ("").
    let stubs = by_name(&v, "stubs");
    assert_eq!(stubs.len(), 3, "{v}");
    let bc = &stubs[&format!("{b}|hooks")];
    assert_eq!(
        (bc["count"].clone(), bc["contradictions"].clone()),
        (1.into(), 1.into())
    );
    assert_eq!(stubs[&format!("{b}|")]["kinds"]["supports"]["confirmed"], 1);
    assert_eq!(
        stubs[&format!("{}|", fx.ids[0])]["kinds"]["supersedes"]["confirmed"],
        1
    );
    let tags = by_name(&v, "stub_scopes");
    assert_eq!(tags["hooks"]["count"], 1);
    assert_eq!(tags["hooks"]["contradictions"], 1);
    // Stubbed relations are not "hidden", and neither is c related_to d
    // (both ends outside storage).
    assert_eq!(v["counts"]["hidden"], 0, "{v}");
    assert_eq!(tags[""]["count"], 2);
    assert!(tags["hooks"]["slot"].is_u64());

    // A far scope's total counts the whole opened scope, a stub only a drawn
    // memory: with a limit of one, b is drawn and a is not.
    let (_, v) = get_json(
        &app,
        &format!("/api/projects/{}/graph?top_scope=storage&limit=1", fx.id),
    )
    .await;
    assert_eq!(by_name(&v, "stub_scopes")[""]["count"], 2, "{v}");
    assert_eq!(by_name(&v, "stubs").len(), 2, "{v}");
    // a's `d supersedes a` is in `stub_scopes` already: not hidden as well.
    assert_eq!(v["counts"]["hidden"], 0, "{v}");

    // The other side: hooks sees c's two relations leave for storage and "".
    let (_, v) = get_json(
        &app,
        &format!("/api/projects/{}/graph?top_scope=hooks", fx.id),
    )
    .await;
    let stubs = by_name(&v, "stubs");
    assert_eq!(
        stubs[&format!("{c}|storage")]["kinds"]["contradicts"]["proposed"],
        1
    );
    assert_eq!(
        stubs[&format!("{c}|")]["kinds"]["related_to"]["proposed"],
        1
    );
}

#[tokio::test]
async fn scope_totals_keep_both_kinds_inside_a_scope_and_follow_invalidated() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    // Inside storage: a symmetric (a ⊣ b, proposed) and a directed (a supports b) relation.
    for (kind, status) in [
        (LinkKind::Contradicts, LinkStatus::Proposed),
        (LinkKind::Supports, LinkStatus::Confirmed),
    ] {
        ops_links::link(
            &store,
            LinkParams {
                src: fx.ids[0].clone(),
                kind,
                dst: fx.ids[1].clone(),
                dst_store: None,
                confidence: Some(0.9),
                origin: LinkOrigin::Human,
                status: Some(status),
                note: None,
            },
            Surface::Cli,
        )
        .await
        .unwrap();
    }
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/graph", fx.id);
    let (_, v) = get_json(&app, &base).await;
    let pairs = by_name(&v, "scope_edges");
    let sym = &pairs["storage|storage|false"];
    assert_eq!(sym["kinds"]["contradicts"]["proposed"], 1, "{v}");
    assert_eq!(sym["contradictions"], 1);
    assert_eq!(
        pairs["storage|storage|true"]["kinds"]["supports"]["confirmed"], 1,
        "{v}"
    );
    // The invalidated `build` memory is counted only when admitted.
    assert!(!by_name(&v, "scopes").contains_key("build"), "{v}");
    let (_, v) = get_json(&app, &format!("{base}?include_invalidated=true")).await;
    let scopes = by_name(&v, "scopes");
    assert_eq!(scopes["build"]["count"], 1, "{v}");
    assert_eq!(scopes["build"]["shown"], 1, "{v}");
}

#[tokio::test]
async fn summary_over_answers_with_totals_only_above_the_threshold() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/graph", fx.id);
    // Four admitted memories: over 2 is a summary, under 10 the ordinary graph.
    let (s, v) = get_json(&app, &format!("{base}?summary_over=2")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["summary"], true);
    assert_eq!(v["total_nodes"], 4);
    assert!(
        v["nodes"].as_array().unwrap().is_empty() && v["edges"].as_array().unwrap().is_empty(),
        "{v}"
    );
    assert_eq!(by_name(&v, "scopes")["storage"]["count"], 2);
    assert_eq!(
        by_name(&v, "scope_edges")["hooks|storage|false"]["contradictions"],
        1
    );
    let (_, v) = get_json(&app, &format!("{base}?summary_over=10")).await;
    assert_eq!(v["summary"], false);
    assert_eq!(v["shown_nodes"], 4);
    let (s, _) = get_json(&app, &format!("{base}?summary_over=lots")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn scope_totals_follow_include_rejected() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    // A rejected relation between storage (a) and hooks (c).
    ops_links::link(
        &store,
        LinkParams {
            src: fx.ids[0].clone(),
            kind: LinkKind::RelatedTo,
            dst: fx.ids[2].clone(),
            dst_store: None,
            confidence: Some(0.8),
            origin: LinkOrigin::Similarity,
            status: Some(LinkStatus::Rejected),
            note: None,
        },
        Surface::Cli,
    )
    .await
    .unwrap();
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/graph", fx.id);
    let (_, v) = get_json(&app, &base).await;
    let pair = &by_name(&v, "scope_edges")["hooks|storage|false"];
    assert_eq!(pair["count"], 1, "rejected hidden by default: {v}");
    assert!(pair["kinds"].get("related_to").is_none());
    let (_, v) = get_json(&app, &format!("{base}?include_rejected=true")).await;
    let pair = &by_name(&v, "scope_edges")["hooks|storage|false"];
    assert_eq!(pair["count"], 2, "{v}");
    assert_eq!(pair["kinds"]["related_to"]["rejected"], 1);
    assert_eq!(
        pair["contradictions"], 1,
        "a rejected relation is no contradiction"
    );
    let (_, v) = get_json(
        &app,
        &format!("{base}?include_rejected=true&top_scope=hooks"),
    )
    .await;
    assert_eq!(by_name(&v, "stub_scopes")["storage"]["count"], 2, "{v}");
}

#[tokio::test]
async fn the_graph_and_detail_views_write_nothing() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    std::fs::remove_file(fx.dir.join(".engramdb").join(".gitignore")).ok();
    let before = machine(&fx.dir);
    // Writes enabled: a GET still writes nothing.
    let app = app_with(Some(fx.current.clone()), None, true);
    for uri in [
        format!("/api/projects/{}/graph", fx.id),
        format!(
            "/api/projects/{}/graph?include_invalidated=true&include_rejected=true",
            fx.id
        ),
        format!("/api/projects/{}/graph?top_scope=storage", fx.id),
        format!("/api/projects/{}/graph?limit=1&top_scope=hooks,-", fx.id),
        format!("/api/projects/{}/graph?summary_over=1", fx.id),
        // The server-side layout writes only its own cache (never a store).
        format!(
            "/api/projects/{}/graph?layout=scope-force&layout_aspect=0.6&layout_width=1280",
            fx.id
        ),
        format!(
            "/api/projects/{}/graph?summary_over=1&layout=scope-overview,scope-force&layout_aspect=0.55&layout_width=400",
            fx.id
        ),
        format!("/api/projects/{}/relations", fx.id),
        format!(
            "/api/projects/{}/relations?status=all&subs=1&include_invalidated=true&q=a",
            fx.id
        ),
        format!(
            "/api/projects/{}/relations?from_scope=storage&to_scope=hooks&kind=contradicts&limit=1",
            fx.id
        ),
        format!("/api/projects/{}/memories/{}", fx.id, fx.ids[1]),
        format!("/api/projects/{}/stats", fx.id),
    ] {
        let r = send(&app, authed(&uri)).await;
        assert_eq!(r.status, StatusCode::OK, "{uri}");
    }
    assert_eq!(before, machine(&fx.dir), "a GET changed something on disk");
}

#[tokio::test]
async fn a_zero_layout_width_is_refused() {
    // E13: 0 was laid out at a default width, one more cache key for a box
    // nobody measured. The page sends 800 for an unmeasured box instead.
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let app = app(Some(fx.current.clone()));
    for w in ["0", "20"] {
        let uri = format!(
            "/api/projects/{}/graph?layout=grid&layout_aspect=0.6&layout_width={w}",
            fx.id
        );
        let (s, v) = get_json(&app, &uri).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{w}: {v}");
        assert!(v.to_string().contains("from 40 to 20000"), "{v}");
    }
    let uri = format!(
        "/api/projects/{}/graph?layout=grid&layout_aspect=0.6&layout_width=40",
        fx.id
    );
    let (s, v) = get_json(&app, &uri).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["layout"]["name"], "grid");
}

#[tokio::test]
async fn the_server_layout_fits_the_response_and_is_cached_outside_the_store() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let before = machine(&fx.dir);
    let app = app(Some(fx.current.clone()));
    let lay = "layout=scope-overview,scope-force&layout_aspect=0.6&layout_width=1280";
    let uri = format!("/api/projects/{}/graph?{lay}", fx.id);
    let (s, v) = get_json(&app, &uri).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    // A graph response carries scope-force, parallel to its nodes and edges.
    let l = &v["layout"];
    assert_eq!(l["v"], crate::layout::LAYOUT_VERSION);
    assert_eq!(l["name"], "scope-force");
    assert_eq!(l["groups"], "top");
    let n = v["nodes"].as_array().unwrap().len();
    let e = v["edges"].as_array().unwrap().len();
    let b64_len = |k: &str| {
        let t = l[k].as_str().unwrap();
        t.len() / 4 * 3 - t.matches('=').count()
    };
    assert_eq!(b64_len("pos"), 16 * n, "{l}");
    assert_eq!(b64_len("label_xy"), 16 * n);
    assert_eq!(b64_len("label_flags"), n);
    assert_eq!(b64_len("routes"), 32 * e);
    assert_eq!(l["group"].as_array().unwrap().len(), n);
    assert_eq!(l["aspect"], 0.6);
    assert_eq!(l["width"], 1280.0);
    let key = l["key"].as_str().unwrap().to_string();
    // The same request again: the same layout (from the cache).
    let (_, again) = get_json(&app, &uri).await;
    assert_eq!(again["layout"], v["layout"]);
    // Another width: the same cached (width-free) layout, finished for it.
    let (_, narrow) = get_json(
        &app,
        &format!(
            "/api/projects/{}/graph?layout=scope-force&layout_aspect=0.6&layout_width=360",
            fx.id
        ),
    )
    .await;
    assert_eq!(narrow["layout"]["key"], key.as_str());
    assert_eq!(narrow["layout"]["width"], 360.0);
    assert_eq!(narrow["layout"]["pos"], v["layout"]["pos"]);
    // A summary carries the overview instead.
    let (_, sum) = get_json(
        &app,
        &format!("/api/projects/{}/graph?summary_over=1&{lay}", fx.id),
    )
    .await;
    assert_eq!(sum["summary"], true);
    assert_eq!(sum["layout"]["name"], "scope-overview");
    // Named discs and bands: the page matches them by name.
    let ids = sum["layout"]["ids"].as_array().unwrap();
    assert_eq!(
        sum["layout"]["pos"].as_array().unwrap().len(),
        2 * ids.len()
    );
    for l in sum["scopes"].as_array().unwrap() {
        if l["count"].as_u64().unwrap() > 0 {
            assert!(ids.contains(&l["name"]), "{l} has no disc");
        }
    }
    assert_eq!(
        sum["layout"]["pairs"].as_array().unwrap().len(),
        sum["layout"]["routes"].as_array().unwrap().len()
    );
    // The overview alone on a graph response: nothing fits, nothing sent.
    let (_, none) = get_json(
        &app,
        &format!(
            "/api/projects/{}/graph?layout=scope-overview&layout_aspect=0.6&layout_width=1280",
            fx.id
        ),
    )
    .await;
    assert!(none.get("layout").is_none());
    // One scope picked: grouped by sub-scope only when the store is past
    // `layout_open_over` (the page's opened scope), else the style's own
    // when it asked, else nothing.
    let one = |extra: &str| {
        format!(
            "/api/projects/{}/graph?top_scope=storage&layout_aspect=0.6&layout_width=1280&{extra}",
            fx.id
        )
    };
    let (_, sub) = get_json(&app, &one("layout=scope-force,opened&layout_open_over=1")).await;
    assert_eq!(sub["layout"]["groups"], "sub", "{sub}");
    // Its tags' directions: one per far scope the overview has a disc for.
    if sub["stub_scopes"].as_array().is_some_and(|f| !f.is_empty()) {
        assert!(sub["layout"]["dirs"].is_object(), "{}", sub["layout"]);
    }
    let (_, top) = get_json(
        &app,
        &one("layout=scope-force,opened&layout_open_over=1000"),
    )
    .await;
    assert_eq!(top["layout"]["groups"], "top", "{top}");
    let (_, neither) = get_json(&app, &one("layout=opened&layout_open_over=1000")).await;
    assert!(neither.get("layout").is_none());
    // Grid's layout: parallel to the nodes, every edge's points counted.
    let (_, grid) = get_json(
        &app,
        &format!(
            "/api/projects/{}/graph?layout=scope-overview,grid&layout_aspect=0.6&layout_width=1280",
            fx.id
        ),
    )
    .await;
    let gl = &grid["layout"];
    assert_eq!(gl["name"], "grid", "{gl}");
    let b64 = |k: &str| {
        let t = gl[k].as_str().unwrap();
        t.len() / 4 * 3 - t.matches('=').count()
    };
    assert_eq!(b64("pos"), 16 * n);
    assert_eq!(b64("label_flags"), n);
    assert_eq!(b64("route_points"), e);
    assert!(b64("routes") >= 32 * e);
    assert!(gl["chains"].is_array());
    // The cache file is in the cache dir (the harness's temp dir), 0600, and
    // nothing changed anywhere a store lives.
    let dir = paths::dashboard_layout_cache_dir().unwrap();
    let file = dir.join(format!("{key}.bin"));
    assert!(file.is_file(), "{}", file.display());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }
    assert!(!dir.starts_with(&fx.dir));
    assert!(!dir.starts_with(paths::global_data_dir().unwrap()));
    assert_eq!(before, machine(&fx.dir), "a layout GET changed a store");
    // Bad parameters are the caller's fault, including an aspect or width
    // the page would have rounded (each would be a new cache key).
    for bad in [
        "layout=nope&layout_aspect=0.6&layout_width=1280",
        "layout=scope-force&layout_aspect=9&layout_width=1280",
        "layout=scope-force&layout_width=1280",
        "layout=scope-force&layout_aspect=0.6&layout_width=wide",
        "layout=scope-force&layout_aspect=0.61&layout_width=1280",
        "layout=scope-force&layout_aspect=0.6&layout_width=1290",
        "layout=opened&layout_aspect=0.6&layout_width=1280",
    ] {
        let r = send(
            &app,
            authed(&format!("/api/projects/{}/graph?{bad}", fx.id)),
        )
        .await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{bad}");
    }
}

/// With `--assets-dir` the server lays out as with the embedded assets:
/// there is no page copy of its layouts for the files on disk to differ from.
#[tokio::test]
async fn disk_assets_get_the_server_layout_too() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let web = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("web");
    let disk = app_with(Some(fx.current.clone()), Some(web), false);
    let uri = format!(
        "/api/projects/{}/graph?layout=scope-force&layout_aspect=0.6&layout_width=1280",
        fx.id
    );
    let (_, v) = get_json(&disk, &uri).await;
    assert_eq!(v["layout"]["name"], "scope-force", "{v}");
}

/// A full layout queue is a 503 the page retries: it says when.
#[test]
fn a_busy_answer_says_when_to_retry() {
    use axum::response::IntoResponse;
    let r = crate::ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "layout_busy", "busy")
        .into_response();
    assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(r.headers()[header::RETRY_AFTER], "1");
    let other = crate::ApiError::internal("x").into_response();
    assert!(other.headers().get(header::RETRY_AFTER).is_none());
}

#[tokio::test]
async fn detail_and_attention_carry_the_proposals() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let app = app(Some(fx.current.clone()));
    let (s, v) = get_json(
        &app,
        &format!("/api/projects/{}/memories/{}", fx.id, fx.ids[2]),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    // `c` holds the related_to edge and is the target of the contradiction
    // (symmetric, so it may be stored on either side: look in both).
    let all: Vec<&serde_json::Value> = v["edges"]["outbound"]
        .as_array()
        .unwrap()
        .iter()
        .chain(v["edges"]["inbound"].as_array().unwrap())
        .collect();
    assert!(all
        .iter()
        .any(|e| e["kind"] == "contradicts" && e["other_id"] == fx.ids[1].as_str()));
    assert!(all
        .iter()
        .any(|e| e["kind"] == "related_to" && e["other_id"] == fx.ids[3].as_str()));

    let (_, v) = get_json(&app, &format!("/api/projects/{}/stats", fx.id)).await;
    let att = v["attention"].as_array().unwrap();
    assert_eq!(att[0]["reason"], "proposed_contradiction", "{att:?}");
    assert_eq!(att[0]["edge"]["kind"], "contradicts");
    assert_eq!(att[0]["edge"]["origin"], "nli");
    assert!(att.iter().any(|a| a["reason"] == "proposed_edge"));
    assert_eq!(v["edges"]["proposed_contradictions"], 1);
    assert_eq!(v["edges"]["proposed"], 2);
}

fn post_edge(path: &str, body: serde_json::Value) -> Request<Body> {
    req(Method::POST, path)
        .header(header::AUTHORIZATION, bearer())
        .header(header::ORIGIN, format!("http://{HOST}"))
        .header(CSRF_HEADER, CSRF)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn edge_status(dir: &Path, src: &str, kind: LinkKind, dst: &str) -> Option<LinkStatus> {
    let store = MemoryStore::open_read_only(dir).await.unwrap();
    for id in [src, dst] {
        let m = store.get(id).await.unwrap();
        let other = if id == src { dst } else { src };
        if let Some(l) = m.links.iter().find(|l| l.kind == kind && l.to == other) {
            return Some(l.status.clone());
        }
    }
    None
}

#[tokio::test]
async fn writes_are_refused_unless_enabled_and_same_origin() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let uri = format!("/api/projects/{}/edges/confirm", fx.id);
    let body = serde_json::json!({
        "src": fx.ids[2], "kind": "related_to", "dst": fx.ids[3],
    });

    // Read-only dashboard: 403 read_only, nothing written.
    let ro = app(Some(fx.current.clone()));
    let r = send(&ro, post_edge(&uri, body.clone())).await;
    assert_eq!(r.status, StatusCode::FORBIDDEN);
    assert_eq!(r.json()["error"]["code"], "read_only");
    let r = send(
        &ro,
        post_edge(
            &format!("/api/projects/{}/edges/reject", fx.id),
            body.clone(),
        ),
    )
    .await;
    assert_eq!(r.json()["error"]["code"], "read_only");

    // Writes enabled, but no CSRF header / a foreign Origin: the guard.
    let rw = app_with(Some(fx.current.clone()), None, true);
    let no_csrf = req(Method::POST, &uri)
        .header(header::AUTHORIZATION, bearer())
        .header(header::ORIGIN, format!("http://{HOST}"))
        .body(Body::from(body.to_string()))
        .unwrap();
    let foreign = req(Method::POST, &uri)
        .header(header::AUTHORIZATION, bearer())
        .header(header::ORIGIN, "http://evil.example")
        .header(CSRF_HEADER, CSRF)
        .body(Body::from(body.to_string()))
        .unwrap();
    let no_token = req(Method::POST, &uri)
        .header(header::ORIGIN, format!("http://{HOST}"))
        .header(CSRF_HEADER, CSRF)
        .body(Body::from(body.to_string()))
        .unwrap();
    for (r, code) in [
        (no_csrf, StatusCode::FORBIDDEN),
        (foreign, StatusCode::FORBIDDEN),
        (no_token, StatusCode::UNAUTHORIZED),
    ] {
        assert_eq!(send(&rw, r).await.status, code);
    }
    assert_eq!(
        edge_status(&fx.dir, &fx.ids[2], LinkKind::RelatedTo, &fx.ids[3]).await,
        Some(LinkStatus::Proposed),
        "a refused write changed the edge"
    );

    // Malformed requests are 400, before any store is opened for writing.
    for bad in [
        serde_json::json!({"src": fx.ids[1], "kind": "supersedes", "dst": fx.ids[2]}),
        serde_json::json!({"src": fx.ids[1], "kind": "nope", "dst": fx.ids[2]}),
        serde_json::json!({"src": fx.ids[1], "kind": "contradicts", "dst": fx.ids[2], "verdict": "maybe"}),
        serde_json::json!({"src": fx.ids[2], "kind": "related_to", "dst": fx.ids[3], "verdict": "both_stand"}),
        serde_json::json!({"src": fx.ids[2], "kind": "related_to", "dst": fx.ids[3], "extra": 1}),
    ] {
        let r = send(&rw, post_edge(&uri, bad.clone())).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{bad}");
    }
    // An edge that does not exist is 404.
    let r = send(
        &rw,
        post_edge(
            &uri,
            serde_json::json!({"src": fx.ids[3], "kind": "related_to", "dst": fx.ids[0]}),
        ),
    )
    .await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.json());
    assert_eq!(r.json()["error"]["code"], "unknown_edge");
}

fn dashboard_events(dir: &Path, kind: UsageKind) -> Vec<MemoryEvent> {
    engramdb::telemetry::usage::load_memory_events(dir)
        .unwrap()
        .events
        .into_iter()
        .filter(|e| e.kind == kind && e.surface == Surface::Dashboard)
        .collect()
}

#[tokio::test]
async fn confirm_and_reject_write_through_ops_and_refresh_the_cache() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let (b, c, d) = (&fx.ids[1], &fx.ids[2], &fx.ids[3]);
    let state = AppState::new(security(), None, true, Some(fx.current.clone()));
    let app = crate::router(state.clone());
    let graph = format!("/api/projects/{}/graph", fx.id);
    let (_, before) = get_json(&app, &graph).await;
    assert_eq!(before["counts"]["proposed"], 2);
    assert_eq!(state.stores.open_count().await, 1);

    // Reject the similarity proposal: kept as rejected.
    let r = send(
        &app,
        post_edge(
            &format!("/api/projects/{}/edges/reject", fx.id),
            serde_json::json!({"src": c, "kind": "related_to", "dst": d}),
        ),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.json());
    assert_eq!(
        edge_status(&fx.dir, c, LinkKind::RelatedTo, d).await,
        Some(LinkStatus::Rejected)
    );
    // The write dropped the cached read-only handle.
    assert_eq!(state.stores.open_count().await, 0);
    let (_, after) = get_json(&app, &graph).await;
    assert_eq!(after["counts"]["proposed"], 1);
    assert!(after["edges"]
        .as_array()
        .unwrap()
        .iter()
        .all(|e| e["kind"] != "related_to"));
    assert!(!dashboard_events(&fx.dir, UsageKind::Linked).is_empty());

    // Supersede: `c` wins over `b`; only `b` closes, the contradiction
    // becomes `c supersedes b`, and `b` records `resolved`.
    let r = send(
        &app,
        post_edge(
            &format!("/api/projects/{}/edges/confirm", fx.id),
            serde_json::json!({
                "src": b, "kind": "contradicts", "dst": c,
                "verdict": "supersedes", "winner": c,
            }),
        ),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.json());
    let store = MemoryStore::open_read_only(&fx.dir).await.unwrap();
    assert!(store.get(b).await.unwrap().invalidated_at.is_some());
    assert!(store.get(c).await.unwrap().invalidated_at.is_none());
    assert_eq!(
        edge_status(&fx.dir, b, LinkKind::Contradicts, c).await,
        None
    );
    let resolved = dashboard_events(&fx.dir, UsageKind::Resolved);
    assert!(resolved.iter().any(|e| &e.memory_id == b), "{resolved:?}");
    let (_, after) = get_json(&app, &graph).await;
    assert_eq!(after["counts"]["proposed_contradictions"], 0);
    // The same supersede again (a double click): a no-op, not an error.
    let r = send(
        &app,
        post_edge(
            &format!("/api/projects/{}/edges/confirm", fx.id),
            serde_json::json!({
                "src": b, "kind": "contradicts", "dst": c,
                "verdict": "supersedes", "winner": c,
            }),
        ),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.json());
    assert_eq!(r.json()["changed"], false);
}

#[tokio::test]
async fn both_stand_confirms_the_contradiction() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let (b, c) = (&fx.ids[1], &fx.ids[2]);
    let app = app_with(Some(fx.current.clone()), None, true);
    let r = send(
        &app,
        post_edge(
            &format!("/api/projects/{}/edges/confirm", fx.id),
            serde_json::json!({"src": c, "kind": "contradicts", "dst": b, "verdict": "both_stand"}),
        ),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.json());
    let v = r.json();
    assert_eq!(v["outcome"], "confirmed");
    assert_eq!(v["changed"], true);
    // The NLI challenge on `c` about `b` is resolved, and the page is told.
    assert_eq!(v["resolved_challenges"], serde_json::json!([c]));
    assert_eq!(
        edge_status(&fx.dir, b, LinkKind::Contradicts, c).await,
        Some(LinkStatus::Confirmed)
    );
    let store = MemoryStore::open_read_only(&fx.dir).await.unwrap();
    assert!(store.get(b).await.unwrap().invalidated_at.is_none());
    let cm = store.get(c).await.unwrap();
    assert!(cm.invalidated_at.is_none());
    // Only the fixture's unrelated (hand-written) challenge is left.
    assert_eq!(cm.challenges.len(), 1);
    assert!(!cm.challenges[0].evidence.contains("NLI"));
    assert!(dashboard_events(&fx.dir, UsageKind::Resolved)
        .iter()
        .any(|e| &e.memory_id == c));

    // A double submit is a no-op; a different verdict on the reviewed edge
    // is 409, and nothing changes.
    let confirm = format!("/api/projects/{}/edges/confirm", fx.id);
    let reject = format!("/api/projects/{}/edges/reject", fx.id);
    let both =
        serde_json::json!({"src": c, "kind": "contradicts", "dst": b, "verdict": "both_stand"});
    let r = send(&app, post_edge(&confirm, both)).await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.json()["changed"], false);
    let r = send(
        &app,
        post_edge(
            &reject,
            serde_json::json!({"src": c, "kind": "contradicts", "dst": b}),
        ),
    )
    .await;
    assert_eq!(r.status, StatusCode::CONFLICT, "{}", r.json());
    assert_eq!(r.json()["error"]["code"], "not_proposed");
    let r = send(
        &app,
        post_edge(
            &confirm,
            serde_json::json!({"src": c, "kind": "contradicts", "dst": b, "verdict": "supersedes", "winner": c}),
        ),
    )
    .await;
    assert_eq!(r.status, StatusCode::CONFLICT, "{}", r.json());
    assert_eq!(
        edge_status(&fx.dir, b, LinkKind::Contradicts, c).await,
        Some(LinkStatus::Confirmed)
    );
    // A confirmed human edge cannot be flipped from a stale tab.
    let r = send(
        &app,
        post_edge(
            &reject,
            serde_json::json!({"src": b, "kind": "supports", "dst": fx.ids[3]}),
        ),
    )
    .await;
    assert_eq!(r.status, StatusCode::CONFLICT);
    // A contradiction must be confirmed with a verdict.
    let r = send(
        &app,
        post_edge(
            &format!("/api/projects/{}/edges/confirm", fx.id),
            serde_json::json!({"src": b, "kind": "contradicts", "dst": c}),
        ),
    )
    .await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
}

// ---------------------------------------------------------------------------
// /relations
// ---------------------------------------------------------------------------

/// `(kind, status)` of each listed relation, in order.
fn rel_kinds(v: &serde_json::Value) -> Vec<(String, String)> {
    v["items"]
        .as_array()
        .unwrap_or_else(|| panic!("no items in {v}"))
        .iter()
        .map(|r| {
            (
                r["kind"].as_str().unwrap().to_string(),
                r["status"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

fn rel_kind_set(v: &serde_json::Value) -> Vec<String> {
    let mut k: Vec<String> = rel_kinds(v).into_iter().map(|(k, _)| k).collect();
    k.sort();
    k
}

#[tokio::test]
async fn relations_list_in_review_order_with_ends_and_states() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/relations", fx.id);
    let (s, v) = get_json(&app, &base).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    // Proposed first, contradictions first among them, then the rest.
    let got = rel_kinds(&v);
    assert_eq!(got.len(), 5, "{v}");
    assert_eq!(got[0], ("contradicts".into(), "proposed".into()));
    assert_eq!(got[1], ("related_to".into(), "proposed".into()));
    assert!(got[2..].iter().all(|(_, s)| s == "confirmed"), "{got:?}");
    // Plus supports, the dangling derived_from and the supersedes mirror.
    assert_eq!(v["total"], 5, "{v}");
    assert_eq!(v["counts"]["proposed"], 2);
    assert_eq!(v["counts"]["contradictions"], 1);
    assert_eq!(v["next_cursor"], serde_json::Value::Null);

    let (_, all) = get_json(&app, &format!("{base}?limit=500")).await;
    let items = all["items"].as_array().unwrap();
    assert_eq!(items.len(), 5);
    let c = &items[0];
    assert_eq!(c["src_summary"], "Never compare paths textually");
    assert_eq!(c["from"]["top_scope"], "storage");
    assert_eq!(c["from"]["scope"], "storage.paths");
    assert!(c["from"]["color_slot"].is_u64(), "{c}");
    assert_eq!(c["to"]["top_scope"], "hooks");
    assert_eq!(c["origin"], "nli");
    assert_eq!(c["state"], "live");
    let dangling = items.iter().find(|r| r["kind"] == "derived_from").unwrap();
    assert_eq!(dangling["state"], "dangling");
    assert_eq!(dangling["dst"], ef.gone.as_str());
    assert!(dangling.get("dst_summary").is_none(), "{dangling}");
    // Ids are unique.
    let mut ids: Vec<&str> = items.iter().map(|r| r["id"].as_str().unwrap()).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 5);

    // The matrix: a directed relation in its (source, target) cell, a
    // symmetric one in both; the dangling one is unplaced.
    let m = &v["matrix"];
    assert_eq!(m["level"], "top");
    assert_eq!(m["relations"], 5);
    assert_eq!(m["unplaced"], 1);
    let cells: BTreeMap<String, serde_json::Value> = m["cells"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            (
                format!(
                    "{}>{}",
                    c["from"].as_str().unwrap(),
                    c["to"].as_str().unwrap()
                ),
                c.clone(),
            )
        })
        .collect();
    assert_eq!(
        cells.keys().map(String::as_str).collect::<Vec<_>>(),
        [
            ">hooks",
            ">storage",
            "hooks>",
            "hooks>storage",
            "storage>",
            "storage>hooks"
        ],
        "{m}"
    );
    assert_eq!(cells["storage>hooks"]["contradictions"], 1);
    assert_eq!(cells["hooks>storage"]["count"], 1);
    assert_eq!(cells["storage>"]["kinds"]["supports"]["confirmed"], 1);
    assert_eq!(cells[">storage"]["kinds"]["supersedes"]["confirmed"], 1);
    let names: Vec<&str> = m["scopes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["name"].as_str().unwrap())
        .collect();
    assert_eq!(names.last(), Some(&""), "no scope sorts last: {m}");
}

#[tokio::test]
async fn relations_filter_by_kind_status_text_and_scope_pair() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    // A rejected relation, hidden unless asked for.
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    ops_links::link(
        &store,
        LinkParams {
            src: fx.ids[0].clone(),
            kind: LinkKind::Duplicates,
            dst: fx.ids[2].clone(),
            dst_store: None,
            confidence: Some(0.97),
            origin: LinkOrigin::Similarity,
            status: Some(LinkStatus::Rejected),
            note: Some("not the same rule".into()),
        },
        Surface::Cli,
    )
    .await
    .unwrap();
    drop(store);
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/relations?limit=500", fx.id);
    let get = |qs: &str| {
        let app = app.clone();
        let uri = format!("{base}&{qs}");
        async move {
            let (s, v) = get_json(&app, &uri).await;
            assert_eq!(s, StatusCode::OK, "{uri}: {v}");
            v
        }
    };

    // Kinds: repeatable or a comma list.
    let v = get("kind=supports&kind=contradicts").await;
    assert_eq!(rel_kind_set(&v), ["contradicts", "supports"]);
    let v = get("kind=supports,contradicts").await;
    assert_eq!(rel_kind_set(&v), ["contradicts", "supports"]);

    // Status: rejected only when asked for.
    let v = get("").await;
    assert!(!rel_kind_set(&v).contains(&"duplicates".to_string()), "{v}");
    let v = get("include_rejected=true").await;
    assert_eq!(v["total"], 6);
    let v = get("status=rejected").await;
    assert_eq!(rel_kinds(&v), [("duplicates".into(), "rejected".into())]);
    let v = get("status=proposed").await;
    assert_eq!(rel_kind_set(&v), ["contradicts", "related_to"]);
    let v = get("status=confirmed,proposed").await;
    assert_eq!(v["total"], 5);
    let v = get("status=all").await;
    assert_eq!(v["total"], 6);

    // Text: both ends' summaries and the note.
    let v = get("q=FLOCK").await;
    assert_eq!(rel_kind_set(&v), ["supersedes"], "a's summary, any case");
    let v = get("q=same%20rule&include_rejected=1").await;
    assert_eq!(rel_kind_set(&v), ["duplicates"], "the note");
    let v = get("q=hooks%20fail").await;
    assert_eq!(
        rel_kind_set(&v),
        ["contradicts", "related_to"],
        "the far end"
    );

    // Scope pair: a symmetric kind in either order, a directed one only
    // source → target. The matrix ignores it.
    let v = get("from_scope=storage&to_scope=hooks").await;
    assert_eq!(rel_kind_set(&v), ["contradicts"]);
    assert_eq!(v["matrix"]["relations"], 5, "the matrix ignores the pair");
    let v = get("from_scope=hooks&to_scope=storage").await;
    assert_eq!(rel_kind_set(&v), ["contradicts"]);
    let v = get("from_scope=storage&to_scope=-").await;
    assert_eq!(rel_kind_set(&v), ["supports"]);
    let v = get("from_scope=-&to_scope=storage").await;
    assert_eq!(rel_kind_set(&v), ["supersedes"]);
    let v = get("from_scope=storage").await;
    assert_eq!(
        rel_kind_set(&v),
        ["contradicts", "derived_from", "supports"]
    );
    let v = get("touches=hooks").await;
    assert_eq!(rel_kind_set(&v), ["contradicts", "related_to"]);
    // Sub-scopes, for the pair and the matrix alike.
    let v = get("subs=1&from_scope=hooks&to_scope=storage.paths").await;
    assert_eq!(rel_kind_set(&v), ["contradicts"]);
    assert_eq!(v["matrix"]["level"], "sub");
    let cells: Vec<String> = v["matrix"]["cells"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            format!(
                "{}>{}",
                c["from"].as_str().unwrap(),
                c["to"].as_str().unwrap()
            )
        })
        .collect();
    assert!(
        cells.contains(&"hooks>storage.paths".to_string()),
        "{cells:?}"
    );
    assert!(
        cells.contains(&"storage.paths>hooks".to_string()),
        "{cells:?}"
    );
    let v = get("subs=1&from_scope=storage&to_scope=hooks").await;
    assert_eq!(
        v["total"], 0,
        "at the sub level `storage` is no memory's scope"
    );

    for bad in [
        "kind=nope",
        "status=maybe",
        "limit=many",
        "include_rejected=perhaps",
        "subs=2",
        "cursor=zz",
        "cursor=7b7d",
    ] {
        let (s, v) = get_json(&app, &format!("{base}&{bad}")).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}: {v}");
    }
}

#[tokio::test]
async fn relations_page_by_keyset_without_repeats_or_gaps() {
    let fx = fixture().await;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    // 24 memories over three scopes, 30 relations, a third of them proposed.
    let mut ids = Vec::new();
    for i in 0..24 {
        let scope = ["storage.lock", "hooks", "retrieval.rank"][i % 3];
        let m = memory(MemoryType::Decision, &format!("Rule {i:02}"), &[scope], &[]);
        store.create(&m).await.unwrap();
        ids.push(m.id.clone());
    }
    let link = |src: &str, kind, dst: &str, status| LinkParams {
        src: src.to_string(),
        kind,
        dst: dst.to_string(),
        dst_store: None,
        confidence: Some(0.8),
        origin: LinkOrigin::Similarity,
        status: Some(status),
        note: None,
    };
    for i in 0..30 {
        let (a, b) = (&ids[i % 24], &ids[(i * 7 + 5) % 24]);
        if a == b {
            continue;
        }
        let kind = [
            LinkKind::Supports,
            LinkKind::RelatedTo,
            LinkKind::Contradicts,
        ][i % 3]
            .clone();
        let status = if i % 3 == 0 {
            LinkStatus::Proposed
        } else {
            LinkStatus::Confirmed
        };
        // A pair linked twice is refused or folded; either way the list
        // below is the reference.
        let _ = ops_links::link(&store, link(a, kind, b, status), Surface::Cli).await;
    }
    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/relations", fx.id);
    let (_, whole) = get_json(&app, &format!("{base}?limit=500")).await;
    let want: Vec<String> = whole["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap().to_string())
        .collect();
    assert!(want.len() > 20, "{whole}");
    assert_eq!(whole["total"].as_u64().unwrap() as usize, want.len());

    // Page by 7. Between the first and second page a new proposed
    // relation appears; it sorts before the cursor, so the rest of the walk
    // is unchanged.
    let mut got = Vec::new();
    let mut cursor: Option<String> = None;
    let mut pages = 0;
    let mut reviewed: Option<String> = None;
    loop {
        let uri = match &cursor {
            Some(c) => format!("{base}?limit=7&cursor={c}"),
            None => format!("{base}?limit=7"),
        };
        let (s, v) = get_json(&app, &uri).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            v.get("matrix").is_some(),
            cursor.is_none(),
            "matrix on page one only"
        );
        for r in v["items"].as_array().unwrap() {
            got.push(r["id"].as_str().unwrap().to_string());
        }
        pages += 1;
        if pages == 1 {
            // A review of a relation already listed: the ones that stayed
            // are still listed once each (the reviewed one may come again).
            let first = &v["items"][0];
            reviewed = Some(first["id"].as_str().unwrap().to_string());
            ops_links::set_link_status(
                &store,
                ops_links::EdgeRef {
                    src: first["src"].as_str().unwrap().to_string(),
                    kind: LinkKind::parse_known(first["kind"].as_str().unwrap()).unwrap(),
                    dst: first["dst"].as_str().unwrap().to_string(),
                    dst_store: None,
                },
                LinkStatus::Confirmed,
                None,
                Surface::Cli,
            )
            .await
            .unwrap();
            ops_links::link(
                &store,
                link(&ids[1], LinkKind::Supports, &ids[23], LinkStatus::Proposed),
                Surface::Cli,
            )
            .await
            .unwrap();
        }
        match v["next_cursor"].as_str() {
            Some(c) => cursor = Some(c.to_string()),
            None => break,
        }
    }
    let reviewed = reviewed.unwrap();
    let stayed: Vec<&String> = got.iter().filter(|id| **id != reviewed).collect();
    let want_stayed: Vec<&String> = want.iter().filter(|id| **id != reviewed).collect();
    assert_eq!(
        stayed, want_stayed,
        "the relations that stayed are listed once each, in order"
    );
    assert!(got.contains(&reviewed));

    // A cursor is bound to its filters.
    let (_, v) = get_json(&app, &format!("{base}?limit=3")).await;
    let c = v["next_cursor"].as_str().unwrap();
    let (s, _) = get_json(&app, &format!("{base}?limit=3&cursor={c}")).await;
    assert_eq!(s, StatusCode::OK);
    let (s, _) = get_json(&app, &format!("{base}?limit=50&cursor={c}")).await;
    assert_eq!(s, StatusCode::OK, "the limit is not a filter");
    for other in [
        "status=proposed",
        "q=rule",
        "from_scope=hooks",
        "subs=1",
        "kind=supports",
    ] {
        let (s, v) = get_json(&app, &format!("{base}?limit=3&{other}&cursor={c}")).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{other}: {v}");
    }
    // Spelled differently, the same filters keep the cursor.
    let (_, v) = get_json(&app, &format!("{base}?limit=3&kind=supports,related_to")).await;
    let c = v["next_cursor"].as_str().unwrap();
    let (s, _) = get_json(
        &app,
        &format!("{base}?limit=3&kind=related_to&kind=supports&cursor={c}"),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
}

/// Review pG-server #1 and #4: a symmetric relation stored in both files is
/// one row with one id however it is read, a newer binary's status is listed
/// by default and with `status=all` but not under an explicit list, and a
/// cross-store relation is `live` or `unknown`, never `dangling` for a store
/// that could not be checked.
#[tokio::test]
async fn relations_fold_both_copies_keep_unknown_statuses_and_probe_far_stores() {
    use engramdb::types::Link;
    let fx = fixture().await;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    // The pair, each file naming the other (a hand edit, or pre-dedupe).
    let mut m1 = memory(MemoryType::Decision, "Pair one", &["storage"], &[]);
    let mut m2 = memory(MemoryType::Decision, "Pair two", &["hooks"], &[]);
    let mut l = Link::new(m2.id.clone(), LinkKind::RelatedTo, LinkOrigin::Similarity);
    l.status = LinkStatus::Proposed;
    m1.links.push(l);
    let mut l = Link::new(m1.id.clone(), LinkKind::RelatedTo, LinkOrigin::Similarity);
    l.status = LinkStatus::Proposed;
    m2.links.push(l);
    // A status this binary does not know.
    let mut m3 = memory(MemoryType::Decision, "From a newer binary", &["hooks"], &[]);
    let mut l = Link::new(m1.id.clone(), LinkKind::Supports, LinkOrigin::Human);
    l.status = LinkStatus::Other(Box::new("held".into()));
    m3.links.push(l);
    // Into a store that cannot be opened, and into a group store.
    let mut ext = Link::new(
        memory(MemoryType::Context, "never stored", &[], &[]).id,
        LinkKind::DerivedFrom,
        LinkOrigin::Human,
    );
    ext.store = Some("0123456789abcdef".into());
    m1.links.push(ext);
    let name = "rel-test";
    let gid = paths::compute_group_id(name);
    let group = MemoryStore::open_group(&gid).await.unwrap();
    let g = memory(MemoryType::Decision, "In the group", &[], &[]);
    group.create(&g).await.unwrap();
    let mut gl = Link::new(g.id.clone(), LinkKind::Supports, LinkOrigin::Human);
    gl.store = Some(gid.clone());
    m2.links.push(gl);
    for m in [&m1, &m2, &m3] {
        store.create(m).await.unwrap();
    }

    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/relations?limit=500", fx.id);
    let ids_of = |v: &serde_json::Value, kind: &str| -> Vec<String> {
        v["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["kind"] == kind)
            .map(|r| r["id"].as_str().unwrap().to_string())
            .collect()
    };
    let (lo, hi) = if m1.id < m2.id {
        (&m1.id, &m2.id)
    } else {
        (&m2.id, &m1.id)
    };
    let want = format!("{lo}|related_to|{hi}|");
    let (s, v) = get_json(&app, &base).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(
        ids_of(&v, "related_to"),
        std::slice::from_ref(&want),
        "one row, sorted id: {v}"
    );

    // A review rewrites both files; the id and the row stay.
    ops_links::set_link_status(
        &store,
        ops_links::EdgeRef {
            src: m2.id.clone(),
            kind: LinkKind::RelatedTo,
            dst: m1.id.clone(),
            dst_store: None,
        },
        LinkStatus::Confirmed,
        None,
        Surface::Cli,
    )
    .await
    .unwrap();
    for _ in 0..3 {
        let (_, v) = get_json(&app, &base).await;
        assert_eq!(ids_of(&v, "related_to"), std::slice::from_ref(&want), "{v}");
    }

    // Unknown status: default and `all` list it, an explicit list does not.
    let held = |v: &serde_json::Value| {
        v["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["status"] == "held")
    };
    assert!(held(&get_json(&app, &base).await.1));
    assert!(held(&get_json(&app, &format!("{base}&status=all")).await.1));
    assert!(!held(
        &get_json(&app, &format!("{base}&status=proposed,confirmed"))
            .await
            .1
    ));

    // Far stores: the unopenable one is unknown, the group's memory live.
    let (_, v) = get_json(&app, &base).await;
    let state = |kind: &str| -> String {
        v["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["kind"] == kind && r.get("dst_store").is_some())
            .unwrap_or_else(|| panic!("no external {kind}: {v}"))["state"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert_eq!(state("derived_from"), "unknown");
    assert_eq!(state("supports"), "live");
    // Only the page's rows are probed: a page without the external rows
    // answers them nowhere, and the matrix leaves them unplaced.
    assert_eq!(v["matrix"]["unplaced"], 2, "{v}");
    let (_, v) = get_json(&app, &format!("{base}&kind=related_to")).await;
    assert!(v["items"]
        .as_array()
        .unwrap()
        .iter()
        .all(|r| r.get("dst_store").is_none()));

    // A q= past the cap is refused.
    let long = "x".repeat(257);
    let (s, _) = get_json(&app, &format!("{base}&q={long}")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

/// A hung probe holds its key until it returns, so reloading a page over a
/// hung mount starts no second thread for it, and once it timed out the key
/// is refused at once rather than waited on again (review: blocked threads
/// piling up in the blocking pool).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hung_probe_is_single_flight_and_not_retried_at_once() {
    use crate::projects::{off_runtime, Refused};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;
    let started = Arc::new(AtomicUsize::new(0));
    let release = Arc::new(std::sync::Barrier::new(2));
    let hang = {
        let (started, release) = (started.clone(), release.clone());
        move || {
            let (started, release) = (started.clone(), release.clone());
            async move {
                started.fetch_add(1, Ordering::SeqCst);
                // A synchronous wait, like a stat on a hung mount.
                release.wait();
            }
        }
    };
    let key = "test:hung".to_string();
    let limit = Duration::from_millis(150);
    let (a, b) = tokio::join!(
        off_runtime(key.clone(), limit, hang()),
        off_runtime(key.clone(), limit, hang()),
    );
    assert_eq!(a, Err(Refused::TimedOut(limit)));
    assert_eq!(b, Err(Refused::TimedOut(limit)));
    assert_eq!(started.load(Ordering::SeqCst), 1, "one thread per key");
    // Refused at once, without a new probe.
    let t0 = std::time::Instant::now();
    let c = off_runtime(key.clone(), Duration::from_secs(5), hang()).await;
    assert_eq!(c, Err(Refused::RecentlyTimedOut));
    assert!(t0.elapsed() < Duration::from_secs(1));
    assert_eq!(started.load(Ordering::SeqCst), 1);
    // Another key is not affected, and a finished probe answers.
    let other = off_runtime("test:fine".into(), limit, async { 7 }).await;
    assert_eq!(other, Ok(7));
    release.wait();
}

// ---------------------------------------------------------------------------
// Counts and values a page must be able to trust
// ---------------------------------------------------------------------------

/// Every id of a `/memories` walk by `next_cursor`, page size 1; panics on
/// a non-200 answer or a criticality that is not a JSON number.
async fn walk_memories(app: &axum::Router, id: &str, extra: &str) -> Vec<String> {
    let mut ids = Vec::new();
    let mut cursor: Option<String> = None;
    for _ in 0..100 {
        let uri = format!(
            "/api/projects/{id}/memories?limit=1{extra}{}",
            cursor
                .as_ref()
                .map_or(String::new(), |c| format!("&cursor={c}"))
        );
        let (s, p) = get_json(app, &uri).await;
        assert_eq!(s, StatusCode::OK, "{uri}: {p}");
        for m in p["items"].as_array().unwrap() {
            assert!(
                m["criticality"].is_number(),
                "criticality not a number: {m}"
            );
            ids.push(m["id"].as_str().unwrap().to_string());
        }
        match p["next_cursor"].as_str() {
            Some(c) => cursor = Some(c.to_string()),
            None => return ids,
        }
    }
    panic!("the walk never ended: {ids:?}");
}

/// An index row can hold a `NaN` or `inf` criticality (one written before
/// the parser read non-finite scores as absent). serde_json writes those as
/// `null`: the page's `toFixed` threw on it, and the keyset cursor built
/// from it could not be read back, so page 2 was a 400.
#[tokio::test]
async fn a_non_finite_criticality_never_breaks_the_list_or_its_cursor() {
    let fx = fixture().await;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    // `MemoryStore::create` writes the row from the value as given.
    let mut nan = memory(MemoryType::Decision, "Not a number", &["storage"], &[]);
    nan.criticality = f64::NAN;
    let mut inf = memory(MemoryType::Hazard, "Infinitely critical", &["storage"], &[]);
    inf.criticality = f64::INFINITY;
    for m in [&nan, &inf] {
        store.create(m).await.unwrap();
    }
    let app = app(Some(fx.current.clone()));
    for sort in [
        "",
        "&sort=criticality&dir=asc",
        "&sort=criticality&dir=desc",
    ] {
        let ids = walk_memories(&app, &fx.id, sort).await;
        let unique: std::collections::BTreeSet<&String> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len(), "an id repeated: {ids:?}");
        for m in [&nan, &inf] {
            assert!(ids.contains(&m.id), "{} missing from {sort:?}", m.summary);
        }
    }
    let (s, g) = get_json(&app, &format!("/api/projects/{}/graph", fx.id)).await;
    assert_eq!(s, StatusCode::OK, "{g}");
    for n in g["nodes"].as_array().unwrap() {
        assert!(n["criticality"].is_number(), "{n}");
    }
    let (_, st) = get_json(&app, &format!("/api/projects/{}/stats", fx.id)).await;
    assert!(
        st["avg_criticality"].is_number(),
        "{}",
        st["avg_criticality"]
    );
}

/// `attention` lists at most a dozen items per reason; the tile and the
/// banner used to count that list, so 15 challenged memories read as 12.
#[tokio::test]
async fn attention_totals_count_the_store_not_the_capped_list() {
    let fx = fixture().await;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    // The fixture has one challenged memory; 14 more make 15.
    for i in 0..14 {
        let mut m = memory(MemoryType::Decision, &format!("Contested {i}"), &[], &[]);
        m.status = Status::Challenged;
        m.challenges = vec![Challenge::new(format!("seen otherwise {i}"))];
        store.create(&m).await.unwrap();
    }
    let app = app(Some(fx.current.clone()));
    let (s, st) = get_json(&app, &format!("/api/projects/{}/stats", fx.id)).await;
    assert_eq!(s, StatusCode::OK, "{st}");
    let listed = st["attention"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|a| a["reason"] == "challenged")
        .count();
    assert_eq!(listed, 12, "the list stays capped");
    let totals = &st["attention_totals"];
    assert_eq!(totals["challenged"], 15, "{totals}");
    for reason in [
        "proposed_contradiction",
        "proposed_edge",
        "needs_review",
        "stale",
        "never_read",
    ] {
        assert!(totals[reason].is_u64(), "{reason} missing from {totals}");
    }
}

/// "N of `live` read at least once": reads of an invalidated memory and of
/// an id with no row were counted in N, so N could exceed `live`.
#[tokio::test]
async fn memories_in_use_never_exceeds_live() {
    let fx = fixture().await;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    let owner = StoreRef::of(&store);
    let ev = |id: &str| MemoryEvent::new(id, &store.project_id, UsageKind::Fetched, Surface::Cli);
    // The fixture read `a` and `b` (live); `e` is invalidated.
    engramdb::ops::usage::write_events(
        &owner,
        &[ev(&fx.ids[4]), ev("0bdeadbe-0000-7000-8000-000000000000")],
    );
    let app = app(Some(fx.current.clone()));
    let (_, st) = get_json(&app, &format!("/api/projects/{}/stats", fx.id)).await;
    assert_eq!(st["usage"]["used_memories"], 2, "{}", st["usage"]);
    assert!(st["usage"]["used_memories"].as_u64() <= st["live"].as_u64());
    // The lifetime sums still count every read.
    assert_eq!(st["usage"]["fetched"], 4, "{}", st["usage"]);
}

/// Overview's relation total used to count every stored edge, rejected ones
/// and ones with an invalidated end included, so it never matched the
/// Relations tab it links to.
#[tokio::test]
async fn the_overview_relation_total_is_what_the_relations_tab_lists() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    let params = |src: &str, kind, dst: &str, status| LinkParams {
        src: src.to_string(),
        kind,
        dst: dst.to_string(),
        dst_store: None,
        confidence: Some(0.7),
        origin: LinkOrigin::Human,
        status: Some(status),
        note: None,
    };
    // A rejected relation, and one whose end (`e`) is invalidated.
    for p in [
        params(
            &fx.ids[0],
            LinkKind::RelatedTo,
            &fx.ids[1],
            LinkStatus::Rejected,
        ),
        params(
            &fx.ids[1],
            LinkKind::RelatedTo,
            &fx.ids[4],
            LinkStatus::Confirmed,
        ),
    ] {
        ops_links::link(&store, p, Surface::Cli).await.unwrap();
    }
    let app = app(Some(fx.current.clone()));
    let (_, st) = get_json(&app, &format!("/api/projects/{}/stats", fx.id)).await;
    let (s, rel) = get_json(&app, &format!("/api/projects/{}/relations", fx.id)).await;
    assert_eq!(s, StatusCode::OK, "{rel}");
    assert_eq!(
        st["edges"]["total"], rel["total"],
        "stats {} vs relations {}",
        st["edges"], rel["total"]
    );
    assert!(st["edges"]["total"].as_u64().unwrap() > 0);
}

/// "Not drawn here" counted every undrawn-end relation, rejected ones too,
/// whatever the chips showed. The count now comes by kind and status.
#[tokio::test]
async fn hidden_relations_are_counted_by_kind_and_status() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    ops_links::link(
        &store,
        LinkParams {
            src: fx.ids[1].clone(),
            kind: LinkKind::RelatedTo,
            dst: fx.ids[0].clone(),
            dst_store: None,
            confidence: Some(0.6),
            origin: LinkOrigin::Human,
            status: Some(LinkStatus::Rejected),
            note: None,
        },
        Surface::Cli,
    )
    .await
    .unwrap();
    let app = app(Some(fx.current.clone()));
    let (s, g) = get_json(
        &app,
        &format!(
            "/api/projects/{}/graph?limit=1&include_rejected=true",
            fx.id
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{g}");
    let counts = &g["counts"];
    let hidden = counts["hidden"].as_u64().unwrap();
    let by: &serde_json::Map<String, serde_json::Value> =
        counts["hidden_kinds"].as_object().unwrap();
    let mut sum = 0;
    let mut statuses = std::collections::BTreeSet::new();
    for per in by.values() {
        for (st, n) in per.as_object().unwrap() {
            sum += n.as_u64().unwrap();
            statuses.insert(st.clone());
        }
    }
    assert!(hidden > 0, "{counts}");
    assert_eq!(sum, hidden, "{counts}");
    assert!(statuses.contains("rejected"), "{counts}");
    assert!(
        statuses.contains("confirmed") || statuses.contains("proposed"),
        "{counts}"
    );
}

/// A relation kind is any string, and the server sends it as written: a
/// kind named like an `Object.prototype` member reaches the page's tallies
/// (which is why tally.js keeps null-prototype maps; bench/unit.mjs).
#[tokio::test]
async fn a_kind_named_constructor_reaches_the_scope_tallies() {
    let ef = edge_fixture().await;
    let fx = &ef.fx;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    // `link` refuses a kind it does not know; a newer binary (or a hand
    // edit) writes it into the file, as this does.
    let mut m = memory(
        MemoryType::Context,
        "Names a future kind",
        &["storage"],
        &[],
    );
    let mut l = engramdb::types::Link::new(
        fx.ids[1].clone(),
        LinkKind::parse_lenient("constructor"),
        LinkOrigin::Human,
    );
    l.status = LinkStatus::Confirmed;
    m.links.push(l);
    store.create(&m).await.unwrap();
    let app = app(Some(fx.current.clone()));
    let (s, g) = get_json(&app, &format!("/api/projects/{}/graph", fx.id)).await;
    assert_eq!(s, StatusCode::OK, "{g}");
    let carried = g["scope_edges"]
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["kinds"]["constructor"]["confirmed"] == 1);
    assert!(carried, "{}", g["scope_edges"]);
}

/// `-` names "no scope" in `top_scope=` lists, and the list is
/// comma-joined: a scope named `-` was filtered with the scope-less
/// memories, and one named `a,b` matched nothing. Names now travel
/// percent-encoded (`scopes.js::scopeKey`; `%2D` for a literal `-`), and
/// the query string encodes that once more.
#[tokio::test]
async fn a_scope_named_dash_or_with_a_comma_filters_alone() {
    let fx = fixture().await;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    let dash = memory(MemoryType::Decision, "In the dash scope", &["-"], &[]);
    let comma = memory(MemoryType::Decision, "In the comma scope", &["a,b"], &[]);
    let none = memory(MemoryType::Decision, "In no scope at all", &[], &[]);
    for m in [&dash, &comma, &none] {
        store.create(m).await.unwrap();
    }
    ops_links::link(
        &store,
        LinkParams {
            src: dash.id.clone(),
            kind: LinkKind::RelatedTo,
            dst: comma.id.clone(),
            dst_store: None,
            confidence: Some(1.0),
            origin: LinkOrigin::Human,
            status: Some(LinkStatus::Confirmed),
            note: None,
        },
        Surface::Cli,
    )
    .await
    .unwrap();
    let app = app(Some(fx.current.clone()));
    let ids = |v: &serde_json::Value, key: &str| -> Vec<String> {
        v[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap().to_string())
            .collect()
    };
    for (param, want, not) in [
        ("%252D", &dash, vec![&none, &comma]),
        ("a%252Cb", &comma, vec![&none, &dash]),
        ("-", &none, vec![&dash, &comma]),
    ] {
        let (s, p) = get_json(
            &app,
            &format!("/api/projects/{}/memories?top_scope={param}", fx.id),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{p}");
        let got = ids(&p, "items");
        assert!(got.contains(&want.id), "{param}: {got:?}");
        for m in &not {
            assert!(!got.contains(&m.id), "{param} listed {}", m.summary);
        }
        let (s, g) = get_json(
            &app,
            &format!("/api/projects/{}/graph?top_scope={param}", fx.id),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{g}");
        let got = ids(&g, "nodes");
        assert!(got.contains(&want.id), "graph {param}: {got:?}");
        for m in &not {
            assert!(!got.contains(&m.id), "graph {param} drew {}", m.summary);
        }
    }
    // Both escaped names in one list.
    let (_, p) = get_json(
        &app,
        &format!("/api/projects/{}/memories?top_scope=%252D,a%252Cb", fx.id),
    )
    .await;
    let got = ids(&p, "items");
    assert!(
        got.contains(&dash.id) && got.contains(&comma.id) && !got.contains(&none.id),
        "{got:?}"
    );
    // The Relations tab's scope filters read the same keys.
    let listed = |v: &serde_json::Value| -> bool {
        v["items"].as_array().unwrap().iter().any(|r| {
            (r["src"] == dash.id.as_str() || r["dst"] == dash.id.as_str())
                && r["kind"] == "related_to"
        })
    };
    for (param, want) in [("%252D", true), ("a%252Cb", true), ("-", false)] {
        let (s, r) = get_json(
            &app,
            &format!("/api/projects/{}/relations?from_scope={param}", fx.id),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{r}");
        assert_eq!(listed(&r), want, "from_scope={param}: {r}");
    }
    // An invalid escape is the caller's mistake.
    let (s, _) = get_json(
        &app,
        &format!("/api/projects/{}/memories?top_scope=%25zz", fx.id),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

/// A review's delayed refresh must not run once the user has moved on: it
/// would render the view they left over the one they went to (a second
/// fetch; on the graph, a second layout). Every `setTimeout(...)` call in a
/// view that refreshes checks `isStale` inside it (or goes through
/// `ctx.refreshSoon`, which does).
#[test]
fn views_never_refresh_from_a_bare_timer() {
    let mut problems = Vec::new();
    let mut scanned = 0;
    for a in crate::assets::embedded() {
        if !(a.path.starts_with("js/views/") && a.path.ends_with(".js")) {
            continue;
        }
        scanned += 1;
        let src = std::str::from_utf8(a.bytes).unwrap();
        let mut from = 0;
        while let Some(at) = src[from..].find("setTimeout(") {
            let start = from + at + "setTimeout".len();
            // The call's own parentheses, balanced.
            let mut depth = 0usize;
            let mut end = src.len();
            for (i, c) in src[start..].char_indices() {
                match c {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            end = start + i + 1;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let call = &src[start..end];
            if call.contains("ctx.refresh(") && !call.contains("isStale") {
                let line = src[..start].matches('\n').count() + 1;
                problems.push(format!("{}:{line}: {}", a.path, call.trim()));
            }
            from = start;
        }
    }
    assert!(scanned >= 8, "only {scanned} view modules scanned");
    assert!(
        problems.is_empty(),
        "a timer refreshes without checking isStale (use ctx.refreshSoon):\n  {}",
        problems.join("\n  ")
    );
}

/// The Health page lists the files the parser refuses from
/// `result.unparseable` (id + reason): this pins the contract it reads.
#[tokio::test]
async fn doctor_names_unparseable_files() {
    let fx = fixture().await;
    let id = &fx.ids[1];
    let mdir = paths::memories_dir(&fx.dir);
    let file = std::fs::read_dir(&mdir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| std::fs::read_to_string(p).is_ok_and(|t| t.contains(id.as_str())))
        .expect("the memory's file");
    let text = std::fs::read_to_string(&file).unwrap();
    let start = text.find("<!-- engramdb").expect("a hidden block");
    let block = &text[start..];
    std::fs::write(
        &file,
        format!(
            "{}<<<<<<< HEAD\n{block}=======\n{block}>>>>>>> topic\n",
            &text[..start]
        ),
    )
    .unwrap();
    let app = app(Some(fx.current.clone()));
    let (s, d) = get_json(&app, &format!("/api/projects/{}/doctor", fx.id)).await;
    assert_eq!(s, StatusCode::OK, "{d}");
    let bad = d["result"]["unparseable"].as_array().unwrap();
    assert_eq!(bad.len(), 1, "{d}");
    assert_eq!(bad[0]["id"], id.as_str());
    assert!(
        bad[0]["error"].as_str().unwrap().contains("merge conflict"),
        "{}",
        bad[0]
    );
}

// ---------------------------------------------------------------------------
// Values a newer binary wrote (review DB-1..DB-4) and the bounded write open
// (DB-5)
// ---------------------------------------------------------------------------

/// DB-1: a type this binary does not know (storage keeps it) is offered by
/// the type facet, and filtering by it lists its memories instead of a 400.
/// A name no row holds and no type has is still a 400, whose message names
/// every known type, `handoff` included.
#[tokio::test]
async fn an_unknown_memory_type_is_offered_and_filterable() {
    let fx = fixture().await;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    let runbook = MemoryType::from_stored("runbook").expect("a storable name");
    assert!(!runbook.is_known());
    let r = memory(runbook, "From a newer binary", &["ops"], &[]);
    store.create(&r).await.unwrap();

    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/memories", fx.id);
    let (s, v) = get_json(&app, &base).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(
        v["facets"]["types"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "runbook" && t["count"] == 1),
        "{v}"
    );
    let (s, v) = get_json(&app, &format!("{base}?kind=runbook")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["matched"], 1, "{v}");
    assert_eq!(v["items"][0]["id"], r.id.as_str());
    // Known and unknown together, and a known one in any case.
    let (s, v) = get_json(&app, &format!("{base}?kind=runbook,HAZARD")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["matched"], 2, "{v}");

    let (s, v) = get_json(&app, &format!("{base}?kind=nosuchtype")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(msg.contains("handoff"), "{msg}");
}

/// DB-2: "By type" and "By status" count the live memories, like the
/// headline: the fixture's one invalidated memory (a `context`) is in
/// neither.
#[tokio::test]
async fn stats_by_type_and_status_count_live_memories_only() {
    let fx = fixture().await;
    let (s, v) = get_json(
        &app(Some(fx.current.clone())),
        &format!("/api/projects/{}/stats", fx.id),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["live"], 4);
    assert_eq!(
        v["by_type"],
        serde_json::json!([
            {"name": "decision", "count": 2},
            {"name": "convention", "count": 1},
            {"name": "hazard", "count": 1},
        ])
    );
    let sum = |key: &str| -> u64 {
        v[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["count"].as_u64().unwrap())
            .sum()
    };
    assert_eq!(sum("by_type"), 4);
    assert_eq!(sum("by_status"), 4);
}

/// DB-4: `kind=other` lists the relations of every kind this binary does
/// not know, alone or next to known kinds, so the Relations tab's "Other
/// kinds" chip can keep them while another kind is hidden.
#[tokio::test]
async fn relations_kind_other_lists_unknown_kinds() {
    use engramdb::types::Link;
    let fx = fixture().await;
    let store = MemoryStore::open(&fx.dir).await.unwrap();
    let m1 = memory(MemoryType::Decision, "Refined", &["storage"], &[]);
    let mut m2 = memory(MemoryType::Decision, "Refines it", &["storage"], &[]);
    let mut l = Link::new(
        m1.id.clone(),
        LinkKind::Other(Box::new("refines".into())),
        LinkOrigin::Human,
    );
    l.status = LinkStatus::Proposed;
    m2.links.push(l);
    let mut l = Link::new(m1.id.clone(), LinkKind::RelatedTo, LinkOrigin::Human);
    l.status = LinkStatus::Confirmed;
    m2.links.push(l);
    for m in [&m1, &m2] {
        store.create(m).await.unwrap();
    }

    let app = app(Some(fx.current.clone()));
    let base = format!("/api/projects/{}/relations", fx.id);
    let kinds = |v: &serde_json::Value| -> Vec<String> {
        let mut k: Vec<String> = v["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["kind"].as_str().unwrap().to_string())
            .collect();
        k.sort();
        k.dedup();
        k
    };
    let (s, v) = get_json(&app, &base).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(kinds(&v).contains(&"refines".to_string()), "{v}");
    let (s, v) = get_json(&app, &format!("{base}?kind=related_to")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(kinds(&v), ["related_to"]);
    let (s, v) = get_json(&app, &format!("{base}?kind=related_to,other")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(kinds(&v), ["refines", "related_to"]);
    let (s, v) = get_json(&app, &format!("{base}?kind=other")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(kinds(&v), ["refines"]);
    // The matrix follows the kind filter too.
    assert_eq!(v["matrix"]["relations"], 1, "{}", v["matrix"]);
    let (s, v) = get_json(&app, &format!("{base}?kind=refines")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
}

/// DB-3: the review controls offer no buttons for a kind this version does
/// not know (the server refuses to review it), and the Relations tab has a
/// chip for those kinds (DB-4).
#[test]
fn review_controls_and_kind_chips_cover_unknown_kinds() {
    let review = asset_text("js/views/review.js");
    let gate = review
        .find("if (!KINDS.includes(edge.kind))")
        .expect("reviewControls checks the kind against KINDS");
    let buttons = review
        .find("function showChoices")
        .expect("the buttons are built in showChoices");
    assert!(gate < buttons, "the kind check comes before any button");
    let relations = asset_text("js/views/relations.js");
    assert!(
        relations.contains("const CHIPS = [...KINDS, OTHER];"),
        "the kind chips include one for unknown kinds"
    );
    assert_eq!(
        quoted_after(relations, "const OTHER = ").as_deref(),
        Some(crate::relations::OTHER_KINDS)
    );
}

/// DB-5: the writable open runs off the runtime workers under a bound; one
/// that does not finish in time is a 409 `unavailable`, not a stuck worker.
#[tokio::test]
async fn the_writable_open_is_bounded() {
    let fx = fixture().await;
    let loc = crate::projects::locate(&fx.id, Some(&fx.current))
        .await
        .unwrap();
    // Hold the key's one slot with a hung "open" (as a stuck mount would), so
    // the real open waits behind it and the request answers when the bound
    // passes. A zero bound alone raced a fast open on a quick runner.
    let key = format!("write-open:{}:{}", loc.id, loc.root.display());
    let (release, hung) = tokio::sync::oneshot::channel::<()>();
    let holder = tokio::spawn(crate::projects::off_runtime(
        key,
        std::time::Duration::from_secs(60),
        async move {
            let _ = hung.await;
        },
    ));
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let e = crate::writes::open_writable_within(&loc, std::time::Duration::from_millis(50))
        .await
        .err()
        .expect("times out");
    let r = axum::response::IntoResponse::into_response(e);
    assert_eq!(r.status(), StatusCode::CONFLICT);
    // Like a read probe, the timed-out key is refused for a while without
    // starting another open over the same (hung) path.
    let e = crate::writes::open_writable_within(&loc, crate::writes::WRITE_OPEN_TIMEOUT)
        .await
        .err()
        .expect("refused while the timed-out open may still run");
    let r = axum::response::IntoResponse::into_response(e);
    assert_eq!(r.status(), StatusCode::CONFLICT);
    let _ = release.send(());
    let _ = holder.await;
}
