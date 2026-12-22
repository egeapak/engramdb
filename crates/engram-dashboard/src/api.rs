//! The JSON API. Every GET is a pure read: see the crate docs ("No writes on
//! GET") and [`crate::stores::ReadStore`]. The only writes are the two edge
//! review POSTs in [`crate::writes`], behind `--allow-writes`.
//!
//! Memory text, titles, challenge evidence, tags and paths are returned as
//! data, unescaped: HTML escaping is the frontend's job (it renders through
//! `textContent` only), and escaping here as well would double-escape.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use axum::extract::{Path, RawQuery, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use chrono::{DateTime, Duration, Utc};
use engramdb::ops::parsing::{parse_epistemic, parse_memory_type, parse_status};
use engramdb::ops::usage::{DailyUsage, UsageCounts};
use engramdb::storage::index::IndexFilterable;
use engramdb::types::{Memory, Status};
use serde::Serialize;

use crate::projects::{self, Location};
use crate::stores::ReadStore;
use crate::{ApiError, AppState};

pub(crate) type ApiResult = Result<Response, ApiError>;

/// Serialize `body` as a JSON response with `no-store`.
pub fn json_response<T: Serialize + ?Sized>(status: StatusCode, body: &T) -> Response {
    match serde_json::to_vec(body) {
        Ok(bytes) => {
            let mut r = (status, bytes).into_response();
            let h = r.headers_mut();
            h.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            r
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

pub(crate) fn ok<T: Serialize>(body: &T) -> ApiResult {
    Ok(json_response(StatusCode::OK, body))
}

/// The query string as a map (last value wins; empty values dropped).
pub(crate) fn query(raw: Option<String>) -> HashMap<String, String> {
    raw.map(|q| {
        form_urlencoded::parse(q.as_bytes())
            .filter(|(_, v)| !v.trim().is_empty())
            .map(|(k, v)| (k.into_owned(), v.trim().to_string()))
            .collect()
    })
    .unwrap_or_default()
}

/// One top-scope key from a query value (`top_scope=`, `from_scope=`, …):
/// `-` is "no logical scope" (`""`), anything else a percent-encoded name
/// (the page writes them with `scopes.js::scopeKey`), so a scope literally
/// named `-`, or one holding a comma, is told apart (`%2D`, `%2C`). An
/// unencoded name decodes to itself unless it holds a `%`.
pub(crate) fn scope_key(raw: &str) -> Result<String, ApiError> {
    let raw = raw.trim();
    if raw == "-" {
        return Ok(String::new());
    }
    let bad =
        || ApiError::bad_request(format!("{raw:?} is not a valid percent-encoded scope name"));
    let b = raw.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = b.get(i + 1..i + 3).ok_or_else(bad)?;
            let hex = std::str::from_utf8(hex).map_err(|_| bad())?;
            out.push(u8::from_str_radix(hex, 16).map_err(|_| bad())?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| bad())
}

/// A comma-joined list of [`scope_key`]s.
pub(crate) fn scope_keys(raw: &str) -> Result<Vec<String>, ApiError> {
    raw.split(',').map(scope_key).collect()
}

pub fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/session", get(session))
        .route("/api/projects", get(list_projects))
        .route("/api/projects/{id}/stats", get(project_stats))
        .route("/api/projects/{id}/memories", get(list_memories))
        .route("/api/projects/{id}/memories/{mid}", get(memory_detail))
        .route("/api/projects/{id}/doctor", get(project_doctor))
        .route("/api/projects/{id}/graph", get(crate::graph::project_graph))
        .route(
            "/api/projects/{id}/relations",
            get(crate::relations::project_relations),
        )
        .route(
            "/api/projects/{id}/edges/confirm",
            post(crate::writes::confirm_edge),
        )
        .route(
            "/api/projects/{id}/edges/reject",
            post(crate::writes::reject_edge),
        )
}

pub(crate) async fn open(
    state: &AppState,
    id: &str,
) -> Result<(Location, Arc<ReadStore>), ApiError> {
    let loc = projects::locate(id, state.current.as_ref()).await?;
    let store = state.stores.get(&loc).await?;
    Ok((loc, store))
}

// ---------------------------------------------------------------------------
// /api/session
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct Session<'a> {
    version: &'static str,
    allow_writes: bool,
    current_project: Option<&'a str>,
    /// For the `X-EngramDB-CSRF` header on non-GET calls (phase 4).
    csrf: &'a str,
    schema_version: &'static str,
}

async fn session(State(state): State<Arc<AppState>>) -> ApiResult {
    ok(&Session {
        version: env!("CARGO_PKG_VERSION"),
        allow_writes: state.allow_writes,
        current_project: state.current.as_ref().map(|c| c.id.as_str()),
        csrf: state.security.csrf(),
        schema_version: engramdb::storage::manifest::CURRENT_SCHEMA_VERSION,
    })
}

async fn list_projects(State(state): State<Arc<AppState>>) -> ApiResult {
    let mut catalog = projects::catalog(state.current.as_ref()).await?;
    // Whether an index owes a rebuild is recorded inside the index, which a
    // listing does not open: a store that is open already can say so.
    for p in catalog.projects.iter_mut().filter(|p| p.available) {
        let location = Location {
            id: p.id.clone(),
            kind: p.kind,
            root: p.path.clone().into(),
        };
        if let Some(store) = state.stores.current(&location).await {
            p.schema = Some(store.schema_state().await);
        }
    }
    ok(&catalog)
}

// ---------------------------------------------------------------------------
// Shared row shapes
// ---------------------------------------------------------------------------

/// The newest read of any kind. The three signals are never summed into one
/// count, but "when was it last read at all" is a fair question.
fn last_read(c: &UsageCounts) -> Option<DateTime<Utc>> {
    [c.last_returned_at, c.last_injected_at, c.last_fetched_at]
        .into_iter()
        .flatten()
        .max()
}

#[derive(Serialize, Default, Clone)]
struct UsageCols {
    returned: u64,
    injected: u64,
    fetched: u64,
    updated: u64,
    challenged: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_read_at: Option<DateTime<Utc>>,
}

impl From<&UsageCounts> for UsageCols {
    fn from(c: &UsageCounts) -> Self {
        Self {
            returned: c.returned,
            injected: c.injected,
            fetched: c.fetched,
            updated: c.updated,
            challenged: c.challenged,
            last_read_at: last_read(c),
        }
    }
}

/// Borrowed form of [`top_scope_of`]: avoids allocating a `String` on every
/// row when only a lookup or comparison is needed.
pub(crate) fn top_scope_str(logical: &[String]) -> Option<&str> {
    logical
        .first()
        .and_then(|l| l.split('.').next())
        .filter(|s| !s.is_empty())
}

/// The first segment of a memory's first logical scope: its top scope, the
/// unit the dashboard colours and groups by. `None` for a memory with no
/// logical scope.
pub(crate) fn top_scope_of(logical: &[String]) -> Option<String> {
    top_scope_str(logical).map(str::to_string)
}

/// Each top scope's colour slot: its rank in the whole store (invalidated
/// memories included, so a status filter never recolours a scope), by memory
/// count, most first, then by name. The frontend paints `slot % 7` from its
/// palette and varies the pattern by `slot / 7`, so the seven biggest scopes
/// get seven distinct solid colours and an eighth never repeats one exactly.
///
/// **The one place a slot is decided**: the list, its facets, the overview
/// and the detail page all call this over the same rows, so one scope has
/// one colour on every page. A slot can move when scope sizes change rank.
pub(crate) fn color_slots(all: &[IndexFilterable]) -> HashMap<String, u32> {
    let mut n: HashMap<&str, usize> = HashMap::new();
    for e in all {
        if let Some(l) = top_scope_str(&e.logical) {
            *n.entry(l).or_insert(0) += 1;
        }
    }
    let mut v: Vec<(&str, usize)> = n.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    v.into_iter()
        .enumerate()
        .map(|(i, (l, _))| (l.to_string(), i as u32))
        .collect()
}

fn slot_of(slots: &HashMap<String, u32>, top_scope: Option<&String>) -> Option<u32> {
    top_scope.and_then(|l| slots.get(l).copied())
}

pub(crate) fn status_str(s: Status) -> &'static str {
    match s {
        Status::Active => "active",
        Status::NeedsReview => "needs_review",
        Status::Challenged => "challenged",
    }
}

#[derive(Serialize)]
struct MemoryRow {
    id: String,
    summary: String,
    #[serde(rename = "type")]
    type_: String,
    epistemic: &'static str,
    status: &'static str,
    visibility: String,
    criticality: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_scope: Option<String>,
    /// See [`color_slots`]; absent with `top_scope`.
    #[serde(skip_serializing_if = "Option::is_none")]
    color_slot: Option<u32>,
    logical: Vec<String>,
    physical: Vec<String>,
    tags: Vec<String>,
    created_at: DateTime<Utc>,
    updated_at: DateTime<Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    invalidated_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expires_at: Option<DateTime<Utc>>,
    usage: UsageCols,
}

/// A unit enum's serde name (`"decision"`, `"shared"`), so the API speaks
/// the same words as the memory files and the MCP tools.
pub(crate) fn wire<T: Serialize>(v: &T) -> String {
    match serde_json::to_value(v) {
        Ok(serde_json::Value::String(s)) => s,
        _ => String::new(),
    }
}

fn row(
    e: &IndexFilterable,
    usage: Option<&UsageCounts>,
    slots: &HashMap<String, u32>,
) -> MemoryRow {
    let top_scope = top_scope_of(&e.logical);
    MemoryRow {
        color_slot: slot_of(slots, top_scope.as_ref()),
        id: e.id.clone(),
        summary: e.summary.clone(),
        type_: wire(&e.type_),
        epistemic: e.epistemic.as_str(),
        status: status_str(e.status),
        visibility: wire(&e.visibility).to_lowercase(),
        criticality: finite(e.criticality),
        top_scope,
        logical: e.logical.clone(),
        physical: e.physical.clone(),
        tags: e.tags.clone(),
        created_at: e.created_at,
        updated_at: e.updated_at,
        invalidated_at: e.invalidated_at,
        expires_at: e.expires_at,
        usage: usage.map(UsageCols::from).unwrap_or_default(),
    }
}

/// A score as the API sends it: a non-finite one (`NaN`, `inf`) is `0.0`.
///
/// The parser reads a non-finite score in a file as absent, but an index
/// row written before that keeps its `NaN` until the next reindex.
/// serde_json writes a non-finite `f64` as `null`, which the page cannot
/// format and a keyset cursor cannot read back, so every score leaves here
/// finite. No clamp: an out-of-range finite value renders and pages fine.
pub(crate) fn finite(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn is_invalidated(e: &IndexFilterable, now: DateTime<Utc>) -> bool {
    e.invalidated_at.is_some_and(|t| t <= now)
}

// ---------------------------------------------------------------------------
// /api/projects/{id}/memories
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct Count {
    name: String,
    count: usize,
    /// Top-scope counts only: see [`color_slots`].
    #[serde(skip_serializing_if = "Option::is_none")]
    slot: Option<u32>,
}

fn counts(map: BTreeMap<String, usize>) -> Vec<Count> {
    let mut v: Vec<Count> = map
        .into_iter()
        .map(|(name, count)| Count {
            name,
            count,
            slot: None,
        })
        .collect();
    v.sort_by(|a, b| b.count.cmp(&a.count).then(a.name.cmp(&b.name)));
    v
}

/// [`counts`] for top scopes (`""` is "no logical scope"), with their
/// slots.
fn scope_counts(map: BTreeMap<String, usize>, slots: &HashMap<String, u32>) -> Vec<Count> {
    let mut v = counts(map);
    for c in &mut v {
        c.slot = slots.get(&c.name).copied();
    }
    v
}

#[derive(Serialize)]
struct Facets {
    types: Vec<Count>,
    scopes: Vec<Count>,
    tags: Vec<Count>,
}

#[derive(Serialize)]
struct MemoryPage {
    /// Memories in the store (invalidated ones included).
    total: usize,
    /// Memories matching the filters.
    matched: usize,
    items: Vec<MemoryRow>,
    /// Opaque; pass back as `cursor` with the same sort and dir.
    #[serde(skip_serializing_if = "Option::is_none")]
    next_cursor: Option<String>,
    /// Over the memories the status filter admits, before the other filters.
    facets: Facets,
    /// The index is empty while the manifest records memories: a reindex is
    /// rebuilding it elsewhere, and the page should say so, not "no memories".
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    rebuilding: bool,
    /// Usage log lines that could not be read (torn or from a newer binary).
    #[serde(skip_serializing_if = "is_zero")]
    usage_lines_skipped: u64,
}

/// One `kind=` value of `/memories` as the stored type name it matches: a
/// type this binary knows (any case), else a name some row holds verbatim.
fn type_filter(name: &str, all: &[IndexFilterable]) -> Result<String, ApiError> {
    match parse_memory_type(name) {
        Ok(t) => Ok(wire(&t)),
        Err(e) => {
            // Stored names of unknown types are lowercase (`UnknownType`), so
            // match case-insensitively like the known ones.
            let name = name.to_ascii_lowercase();
            if all.iter().any(|row| wire(&row.type_) == name) {
                Ok(name)
            } else {
                Err(ApiError::bad_request(e.to_string()))
            }
        }
    }
}

fn is_zero(v: &u64) -> bool {
    *v == 0
}

const DEFAULT_LIMIT: usize = 50;
const MAX_LIMIT: usize = 500;

async fn list_memories(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    RawQuery(raw): RawQuery,
) -> ApiResult {
    let q = query(raw);
    let (_, store) = open(&state, &id).await?;
    let all = store.list().await?;
    let usage = store.usage_all().await?;
    let now = Utc::now();

    // Validate every filter up front: a typo is a 400, never "no results".
    // A type is matched by its stored name, so a type this binary does not
    // know (a newer binary's, kept by storage as `MemoryType::Other`) can
    // be filtered too: the type facet offers it. A name that is neither
    // known nor held by any row is the 400.
    let kinds = q
        .get("kind")
        .map(|k| {
            k.split(',')
                .map(|s| type_filter(s.trim(), &all))
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    let epistemic = q
        .get("epistemic")
        .map(|k| {
            k.split(',')
                .map(|s| parse_epistemic(s.trim()))
                .collect::<anyhow::Result<Vec<_>>>()
        })
        .transpose()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let status = q.get("status").map(String::as_str);
    let status_filter = match status {
        None | Some("all") | Some("invalidated") => None,
        Some(s) => Some(parse_status(s).map_err(|e| ApiError::bad_request(e.to_string()))?),
    };
    // `top_scope=`, not `scope=`: `scope` is the older substring filter over
    // every physical and logical scope, kept as it was.
    let top_scopes: Option<Vec<String>> = q.get("top_scope").map(|l| scope_keys(l)).transpose()?;
    let scope = q.get("scope");
    let tag = q.get("tag");
    let text = q.get("q").map(|s| s.to_lowercase());

    let total = all.len();
    let slots = color_slots(&all);
    let admitted = |e: &&IndexFilterable| -> bool {
        let by_validity = match status {
            Some("invalidated") => is_invalidated(e, now),
            Some("all") => true,
            _ => !is_invalidated(e, now),
        };
        by_validity && status_filter.is_none_or(|s| e.status == s)
    };
    let mut facet_types = BTreeMap::new();
    let mut facet_scopes = BTreeMap::new();
    let mut facet_tags = BTreeMap::new();
    for e in all.iter().filter(admitted) {
        *facet_types.entry(wire(&e.type_)).or_insert(0) += 1;
        *facet_scopes
            .entry(top_scope_of(&e.logical).unwrap_or_default())
            .or_insert(0) += 1;
        for t in &e.tags {
            *facet_tags.entry(t.clone()).or_insert(0) += 1;
        }
    }
    let mut tags = counts(facet_tags);
    tags.truncate(30);

    let matched: Vec<&IndexFilterable> = all
        .iter()
        .filter(admitted)
        .filter(|e| kinds.as_ref().is_none_or(|k| k.contains(&wire(&e.type_))))
        .filter(|e| epistemic.as_ref().is_none_or(|k| k.contains(&e.epistemic)))
        .filter(|e| {
            top_scopes.as_ref().is_none_or(|ls| {
                // `""` is "no logical scope" (`-` in the query).
                ls.contains(&top_scope_of(&e.logical).unwrap_or_default())
            })
        })
        .filter(|e| {
            scope.is_none_or(|s| {
                e.physical.iter().any(|p| p.contains(s.as_str()))
                    || e.logical.iter().any(|l| l.contains(s.as_str()))
            })
        })
        .filter(|e| tag.is_none_or(|t| e.tags.iter().any(|x| x == t)))
        .filter(|e| {
            text.as_ref().is_none_or(|t| {
                e.summary.to_lowercase().contains(t)
                    || e.id.starts_with(t.as_str())
                    || e.tags.iter().any(|x| x.to_lowercase().contains(t))
                    || e.logical.iter().any(|x| x.to_lowercase().contains(t))
                    || e.physical.iter().any(|x| x.to_lowercase().contains(t))
            })
        })
        .collect();

    let sort = q.get("sort").map(String::as_str).unwrap_or("criticality");
    let u = |e: &IndexFilterable| usage.by_memory.get(&e.id).map(|m| &m.counts);
    let num = |e: &IndexFilterable, f: fn(&UsageCounts) -> u64| {
        SortKey::Num(u(e).map(f).unwrap_or(0) as f64)
    };
    let micros = |t: DateTime<Utc>| SortKey::Num(t.timestamp_micros() as f64);
    let key = |e: &IndexFilterable| -> Option<SortKey> {
        Some(match sort {
            "criticality" => SortKey::Num(finite(e.criticality)),
            "created" => micros(e.created_at),
            "updated" => micros(e.updated_at),
            "summary" => SortKey::text(e.summary.to_lowercase()),
            "type" => SortKey::text(wire(&e.type_)),
            "scope" => SortKey::text(top_scope_of(&e.logical).unwrap_or_default()),
            "returned" => num(e, |c| c.returned),
            "injected" => num(e, |c| c.injected),
            "fetched" => num(e, |c| c.fetched),
            "updated_n" => num(e, |c| c.updated),
            // Never read sorts below every real time (all are after 1970).
            "last_read" => SortKey::Num(
                u(e).and_then(last_read)
                    .map(|t| t.timestamp_micros() as f64)
                    .unwrap_or(-1.0),
            ),
            _ => return None,
        })
    };
    if !matches!(
        sort,
        "criticality"
            | "created"
            | "updated"
            | "summary"
            | "type"
            | "scope"
            | "returned"
            | "injected"
            | "fetched"
            | "updated_n"
            | "last_read"
    ) {
        return Err(ApiError::bad_request(format!(
            "unknown sort {sort:?}: use criticality, created, updated, summary, type, \
             scope, returned, injected, fetched, updated_n or last_read"
        )));
    }
    let text_sort = matches!(sort, "summary" | "type" | "scope");
    let desc = match q.get("dir").map(String::as_str) {
        Some("asc") => false,
        Some("desc") => true,
        None => !text_sort,
        Some(other) => {
            return Err(ApiError::bad_request(format!(
                "unknown dir {other:?}: use asc or desc"
            )))
        }
    };
    let mut keyed: Vec<(SortKey, &IndexFilterable)> = matched
        .into_iter()
        .filter_map(|e| key(e).map(|k| (k, e)))
        .collect();
    keyed.sort_by(|a, b| order(&a.0, &a.1.id, &b.0, &b.1.id, desc));

    // Keyset paging: the cursor is the last row's (sort key, id), and the
    // next page starts strictly after it. An offset would skip or repeat
    // rows whenever an earlier row moved (a usage sort moves with every
    // read); a key does not depend on what came before.
    let start = match q.get("cursor") {
        Some(c) => {
            let cur = Cursor::decode(c)
                .ok_or_else(|| ApiError::bad_request("cursor must come from next_cursor"))?;
            if cur.sort != sort || cur.desc != desc {
                return Err(ApiError::bad_request(
                    "cursor belongs to another sort; start again without it",
                ));
            }
            keyed.partition_point(|(k, e)| {
                order(k, &e.id, &cur.key, &cur.id, desc) != std::cmp::Ordering::Greater
            })
        }
        None => 0,
    };
    let limit: usize = match q.get("limit") {
        Some(l) => l
            .parse::<usize>()
            .map_err(|_| ApiError::bad_request("limit must be a number"))?
            .clamp(1, MAX_LIMIT),
        None => DEFAULT_LIMIT,
    };
    let matched_n = keyed.len();
    let page = &keyed[start.min(matched_n)..(start + limit).min(matched_n)];
    let next_cursor = (start + page.len() < matched_n)
        .then(|| page.last())
        .flatten()
        .map(|(k, e)| {
            Cursor {
                sort: sort.to_string(),
                desc,
                key: k.clone(),
                id: e.id.clone(),
            }
            .encode()
        });
    let items: Vec<MemoryRow> = page.iter().map(|(_, e)| row(e, u(e), &slots)).collect();
    let rebuilding = total == 0 && store.manifest_memory_count().await.unwrap_or(0) > 0;
    ok(&MemoryPage {
        total,
        matched: matched_n,
        items,
        next_cursor,
        facets: Facets {
            types: counts(facet_types),
            scopes: scope_counts(facet_scopes, &slots),
            tags,
        },
        rebuilding,
        usage_lines_skipped: usage.skipped_lines + usage.unknown_lines,
    })
}

/// A memories-table sort value.
#[derive(Clone, PartialEq, Serialize, serde::Deserialize)]
#[serde(untagged)]
enum SortKey {
    Num(f64),
    Text(String),
}

/// A text sort key keeps this many characters. The cursor carries the key,
/// and [`unhex_json`] refuses a cursor over 4,096 hex digits, so a whole
/// long summary (or one full of JSON-escaped characters) made page 2 a 400.
/// Rows sharing these first characters are ordered by id, which is still
/// one total order for the cursor to point into.
const TEXT_KEY_CHARS: usize = 200;

impl SortKey {
    fn text(mut s: String) -> Self {
        if let Some((cut, _)) = s.char_indices().nth(TEXT_KEY_CHARS) {
            s.truncate(cut);
        }
        SortKey::Text(s)
    }
}

fn cmp_key(a: &SortKey, b: &SortKey) -> std::cmp::Ordering {
    match (a, b) {
        (SortKey::Num(x), SortKey::Num(y)) => x.total_cmp(y),
        (SortKey::Text(x), SortKey::Text(y)) => x.cmp(y),
        (SortKey::Num(_), SortKey::Text(_)) => std::cmp::Ordering::Less,
        (SortKey::Text(_), SortKey::Num(_)) => std::cmp::Ordering::Greater,
    }
}

/// The table order: the key in the asked direction, then the id ascending,
/// so equal keys still have one total order for the cursor to point into.
fn order(ka: &SortKey, ida: &str, kb: &SortKey, idb: &str, desc: bool) -> std::cmp::Ordering {
    let o = cmp_key(ka, kb);
    let o = if desc { o.reverse() } else { o };
    o.then_with(|| ida.cmp(idb))
}

/// `next_cursor`: the last row's position, hex-encoded JSON (URL-safe, and
/// opaque to the frontend).
#[derive(Serialize, serde::Deserialize)]
struct Cursor {
    sort: String,
    desc: bool,
    key: SortKey,
    id: String,
}

impl Cursor {
    fn encode(&self) -> String {
        hex_json(self)
    }

    fn decode(s: &str) -> Option<Self> {
        unhex_json(s)
    }
}

/// An opaque paging cursor: `v` as hex-encoded JSON (URL-safe, and opaque
/// to the frontend). Shared by `/memories` and `/relations`.
pub(crate) fn hex_json<T: Serialize>(v: &T) -> String {
    engramdb::types::hex::lower_hex(&serde_json::to_vec(v).unwrap_or_default())
}

/// The inverse of [`hex_json`]; `None` for anything it did not produce.
pub(crate) fn unhex_json<T: serde::de::DeserializeOwned>(s: &str) -> Option<T> {
    // Only hex digits: `from_str_radix` also takes a leading `+`, so a pair
    // such as `+7` would decode.
    if !s.len().is_multiple_of(2) || s.len() > 4096 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let bytes: Option<Vec<u8>> = (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect();
    serde_json::from_slice(&bytes?).ok()
}

// ---------------------------------------------------------------------------
// /api/projects/{id}/stats
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct AttentionItem {
    id: String,
    summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    color_slot: Option<u32>,
    /// Why it is listed, as data for the frontend to word.
    reason: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    count: Option<usize>,
    /// A proposed edge (`proposed_contradiction`, `proposed_edge`): the edge
    /// as the review POSTs name it, `id` being its source.
    #[serde(skip_serializing_if = "Option::is_none")]
    edge: Option<AttentionEdge>,
}

#[derive(Serialize)]
struct AttentionEdge {
    kind: engramdb::ops::links::LinkKind,
    dst: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    dst_store: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dst_summary: Option<String>,
    origin: engramdb::ops::links::LinkOrigin,
    confidence: f64,
}

/// The store's edges at a glance.
#[derive(Serialize, Default)]
struct EdgeTotals {
    /// What the Relations tab lists by default: no rejected relation and
    /// none with an invalidated end (dangling ones included).
    total: usize,
    proposed: usize,
    proposed_contradictions: usize,
}

#[derive(Serialize)]
struct UsageTotals {
    returned: u64,
    injected: u64,
    fetched: u64,
    updated: u64,
    challenged: u64,
    /// Live memories with at least one read of any kind (the page prints
    /// it as "N of `live`"). The lifetime sums above count every memory's
    /// reads, invalidated and deleted ones included.
    used_memories: usize,
    /// Per signal, never summed: a retrieval, a hook injection and a fetch
    /// by id are three different things (see `stats` in the CLI reference).
    last_7_days: Signals,
    previous_7_days: Signals,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_read_at: Option<DateTime<Utc>>,
}

/// The three read signals over a window, side by side.
#[derive(Serialize, Default, Debug, PartialEq, Eq)]
struct Signals {
    returned: u64,
    injected: u64,
    fetched: u64,
}

impl Signals {
    fn of(days: &[DailyUsage]) -> Self {
        days.iter().fold(Self::default(), |mut a, d| {
            a.returned += d.returned;
            a.injected += d.injected;
            a.fetched += d.fetched;
            a
        })
    }
}

#[derive(Serialize)]
struct StatsPage {
    project: Option<projects::ProjectView>,
    total: usize,
    live: usize,
    invalidated: usize,
    expired: usize,
    /// `by_type`, `by_status`, `by_epistemic` and `by_scope` count the
    /// `live` memories only.
    by_type: Vec<Count>,
    by_status: Vec<Count>,
    by_epistemic: Vec<Count>,
    by_scope: Vec<Count>,
    #[serde(skip_serializing_if = "Option::is_none")]
    oldest: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    newest: Option<DateTime<Utc>>,
    avg_criticality: f64,
    usage: UsageTotals,
    edges: EdgeTotals,
    /// Oldest first; the last 30 days, today included.
    series: Vec<DailyUsage>,
    attention: Vec<AttentionItem>,
    /// Per attention reason, how many items the store has: `attention`
    /// lists at most [`ATTENTION_PER_KIND`] of each.
    attention_totals: BTreeMap<&'static str, usize>,
    /// See `MemoryPage::rebuilding`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    rebuilding: bool,
    schema: engramdb::storage::SchemaState,
    #[serde(skip_serializing_if = "Option::is_none")]
    staleness: Option<String>,
}

/// A memory nobody has read for this long, and older than this, is stale.
const STALE_DAYS: i64 = 30;
const ATTENTION_PER_KIND: usize = 12;

async fn project_stats(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> ApiResult {
    let (_, store) = open(&state, &id).await?;
    let stats = store.stats().await?;
    let all = store.list().await?;
    let usage = store.usage_all().await?;
    let series = store.series(None).await?;
    let now = Utc::now();

    let slots = color_slots(&all);
    let live: Vec<&IndexFilterable> = all.iter().filter(|e| !is_invalidated(e, now)).collect();
    let live_ids: std::collections::HashSet<&str> = live.iter().map(|e| e.id.as_str()).collect();
    let mut by_epistemic = BTreeMap::new();
    let mut by_scope = BTreeMap::new();
    // By type and by status count the live memories, like the headline,
    // by_scope and by_epistemic: `compute_stats` counts every index row,
    // superseded and invalidated ones included.
    let mut by_type = BTreeMap::new();
    let mut by_status = BTreeMap::new();
    for e in &live {
        *by_type.entry(wire(&e.type_)).or_insert(0) += 1;
        *by_status
            .entry(status_str(e.status).to_string())
            .or_insert(0) += 1;
        *by_epistemic
            .entry(e.epistemic.as_str().to_string())
            .or_insert(0) += 1;
        *by_scope
            .entry(top_scope_of(&e.logical).unwrap_or_default())
            .or_insert(0) += 1;
    }

    let mut totals = UsageTotals {
        returned: 0,
        injected: 0,
        fetched: 0,
        updated: 0,
        challenged: 0,
        used_memories: 0,
        last_7_days: Signals::default(),
        previous_7_days: Signals::default(),
        last_read_at: None,
    };
    for (mid, m) in &usage.by_memory {
        let c = &m.counts;
        totals.returned += c.returned;
        totals.injected += c.injected;
        totals.fetched += c.fetched;
        totals.updated += c.updated;
        totals.challenged += c.challenged;
        if c.returned + c.injected + c.fetched > 0 && live_ids.contains(mid.as_str()) {
            totals.used_memories += 1;
        }
        totals.last_read_at = totals.last_read_at.max(last_read(c));
    }
    let n = series.len();
    totals.last_7_days = Signals::of(&series[n.saturating_sub(7)..]);
    totals.previous_7_days = Signals::of(&series[n.saturating_sub(14)..n.saturating_sub(7)]);

    // Needs attention: proposed contradictions (the review queue), then
    // challenged (with the newest evidence), needs review, other proposed
    // edges, then stale.
    let mut attention = Vec::new();
    let edges = store.edges().await?;
    let by_id: HashMap<&str, &IndexFilterable> = all.iter().map(|e| (e.id.as_str(), e)).collect();
    // The Relations tab's default list (`relations.rs`): every kind,
    // proposed included, no rejected one, no invalidated end.
    let listed = engramdb::ops::links::graph_of(
        &all,
        edges.clone(),
        &engramdb::ops::links::GraphFilter {
            kinds: None,
            include_proposed: true,
            include_rejected: false,
            include_invalidated: false,
        },
    );
    let mut edge_totals = EdgeTotals {
        total: listed.edges.len() + listed.dangling_edges.len(),
        ..EdgeTotals::default()
    };
    let mut attention_totals: BTreeMap<&'static str, usize> = BTreeMap::new();
    let proposed_items = |contradictions: bool, out: &mut Vec<AttentionItem>| {
        let mut n = 0;
        for e in edges.iter().filter(|e| {
            e.status == engramdb::ops::links::LinkStatus::Proposed
                && (e.kind == engramdb::ops::links::LinkKind::Contradicts) == contradictions
        }) {
            // A proposal between memories a reader no longer sees is not a
            // review anyone needs to do now.
            let Some(src) = by_id
                .get(e.src_id.as_str())
                .filter(|r| !is_invalidated(r, now))
            else {
                continue;
            };
            let dst = by_id
                .get(e.dst_id.as_str())
                .filter(|_| e.dst_store.is_none());
            if dst.is_some_and(|d| is_invalidated(d, now)) {
                continue;
            }
            n += 1;
            if n > ATTENTION_PER_KIND {
                continue;
            }
            out.push(AttentionItem {
                id: src.id.clone(),
                summary: src.summary.clone(),
                top_scope: top_scope_of(&src.logical),
                color_slot: slot_of(&slots, top_scope_of(&src.logical).as_ref()),
                reason: if contradictions {
                    "proposed_contradiction"
                } else {
                    "proposed_edge"
                },
                at: Some(e.created_at),
                detail: e.note.clone(),
                count: None,
                edge: Some(AttentionEdge {
                    kind: e.kind.clone(),
                    dst: e.dst_id.clone(),
                    dst_store: e.dst_store.clone(),
                    dst_summary: dst.map(|d| d.summary.clone()),
                    origin: e.origin.clone(),
                    confidence: finite(e.confidence),
                }),
            });
        }
        n
    };
    edge_totals.proposed_contradictions = proposed_items(true, &mut attention);
    attention_totals.insert(
        "proposed_contradiction",
        edge_totals.proposed_contradictions,
    );
    let count_status = |status: Status| live.iter().filter(|e| e.status == status).count();
    attention_totals.insert("challenged", count_status(Status::Challenged));
    attention_totals.insert("needs_review", count_status(Status::NeedsReview));
    let challenged: Vec<String> = live
        .iter()
        .filter(|e| e.status == Status::Challenged)
        .take(ATTENTION_PER_KIND)
        .map(|e| e.id.clone())
        .collect();
    let mut loaded: HashMap<String, Memory> =
        store.get_batch(&challenged).await?.into_iter().collect();
    for cid in &challenged {
        let Some(e) = live.iter().find(|e| &e.id == cid) else {
            continue;
        };
        let m = loaded.remove(cid);
        let newest = m
            .as_ref()
            .and_then(|m| m.challenges.iter().max_by_key(|c| c.timestamp));
        attention.push(AttentionItem {
            id: e.id.clone(),
            summary: e.summary.clone(),
            top_scope: top_scope_of(&e.logical),
            color_slot: slot_of(&slots, top_scope_of(&e.logical).as_ref()),
            reason: "challenged",
            at: newest.map(|c| c.timestamp),
            detail: newest.map(|c| c.evidence.clone()),
            count: m.as_ref().map(|m| m.challenges.len()),
            edge: None,
        });
    }
    for e in live
        .iter()
        .filter(|e| e.status == Status::NeedsReview)
        .take(ATTENTION_PER_KIND)
    {
        attention.push(AttentionItem {
            id: e.id.clone(),
            summary: e.summary.clone(),
            top_scope: top_scope_of(&e.logical),
            color_slot: slot_of(&slots, top_scope_of(&e.logical).as_ref()),
            reason: "needs_review",
            at: Some(e.updated_at),
            detail: None,
            count: None,
            edge: None,
        });
    }
    let other_proposed = proposed_items(false, &mut attention);
    attention_totals.insert("proposed_edge", other_proposed);
    edge_totals.proposed = edge_totals.proposed_contradictions + other_proposed;
    let cutoff = now - Duration::days(STALE_DAYS);
    let mut stale: Vec<(&IndexFilterable, Option<DateTime<Utc>>)> = live
        .iter()
        .filter(|e| e.status == Status::Active && e.created_at < cutoff)
        .map(|e| {
            let lr = usage
                .by_memory
                .get(&e.id)
                .and_then(|m| last_read(&m.counts));
            (*e, lr)
        })
        .filter(|(_, lr)| lr.is_none_or(|t| t < cutoff))
        .collect();
    let stale_read = stale.iter().filter(|(_, lr)| lr.is_some()).count();
    attention_totals.insert("stale", stale_read);
    attention_totals.insert("never_read", stale.len() - stale_read);
    // Never read first (oldest first), then the longest unread.
    stale.sort_by(|a, b| match (a.1, b.1) {
        (None, None) => a.0.created_at.cmp(&b.0.created_at),
        (None, Some(_)) => std::cmp::Ordering::Less,
        (Some(_), None) => std::cmp::Ordering::Greater,
        (Some(x), Some(y)) => x.cmp(&y),
    });
    for (e, lr) in stale.into_iter().take(ATTENTION_PER_KIND) {
        attention.push(AttentionItem {
            id: e.id.clone(),
            summary: e.summary.clone(),
            top_scope: top_scope_of(&e.logical),
            color_slot: slot_of(&slots, top_scope_of(&e.logical).as_ref()),
            reason: if lr.is_some() { "stale" } else { "never_read" },
            at: Some(lr.unwrap_or(e.created_at)),
            detail: None,
            count: None,
            edge: None,
        });
    }

    // This store's row only: probing every registered project per page
    // load would put the slowest mount on the machine in front of it.
    let project = projects::view(&id, state.current.as_ref())
        .await
        .ok()
        .flatten();
    let rebuilding = all.is_empty() && store.manifest_memory_count().await.unwrap_or(0) > 0;
    ok(&StatsPage {
        project,
        total: stats.total,
        live: live.len(),
        invalidated: all.len() - live.len(),
        expired: stats.expired,
        by_type: counts(by_type),
        by_status: counts(by_status),
        by_epistemic: counts(by_epistemic),
        by_scope: scope_counts(by_scope, &slots),
        oldest: stats.oldest,
        newest: stats.newest,
        avg_criticality: finite(stats.avg_criticality),
        usage: totals,
        edges: edge_totals,
        series,
        attention,
        attention_totals,
        rebuilding,
        schema: store.schema_state().await,
        staleness: store.staleness().await,
    })
}

// ---------------------------------------------------------------------------
// /api/projects/{id}/memories/{mid}
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct Link {
    id: String,
    /// `None` when the other memory is not in this store (deleted, or in
    /// another store).
    #[serde(skip_serializing_if = "Option::is_none")]
    summary: Option<String>,
    found: bool,
}

#[derive(Serialize)]
struct TimelineEntry {
    at: DateTime<Utc>,
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
}

#[derive(Serialize)]
struct MemoryDetail {
    store_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_scope: Option<String>,
    /// See [`color_slots`].
    #[serde(skip_serializing_if = "Option::is_none")]
    color_slot: Option<u32>,
    memory: Memory,
    /// Exact (a raw scan of this memory's events); the list's counts come
    /// from the rollup and can lag these until its next refresh.
    usage: UsageCounts,
    series: Vec<DailyUsage>,
    /// Newest first. Built from the memory's own lifecycle fields and the
    /// usage rollup's last-seen times; the raw per-event log is not read
    /// here (the rollup is the cheap read).
    timeline: Vec<TimelineEntry>,
    supersedes: Vec<Link>,
    #[serde(skip_serializing_if = "Option::is_none")]
    superseded_by: Option<Link>,
    /// Every edge in and out (`ops::links::links_of`), all states and
    /// statuses, with the far ends checked; `proposed` ones are the review
    /// section.
    edges: engramdb::ops::links::LinksView,
}

fn timeline(m: &Memory, u: &UsageCounts) -> Vec<TimelineEntry> {
    let mut t = vec![TimelineEntry {
        at: m.created_at,
        kind: "created",
        detail: m.provenance.reason.clone(),
    }];
    if m.updated_at > m.created_at {
        t.push(TimelineEntry {
            at: m.updated_at,
            kind: "updated",
            detail: None,
        });
    }
    if let Some(v) = m.verified_at {
        t.push(TimelineEntry {
            at: v,
            kind: "verified",
            detail: None,
        });
    }
    for c in &m.challenges {
        t.push(TimelineEntry {
            at: c.timestamp,
            kind: "challenged",
            detail: Some(c.evidence.clone()),
        });
    }
    if let Some(v) = m.invalidated_at {
        t.push(TimelineEntry {
            at: v,
            kind: "invalidated",
            detail: m.superseded_by.clone(),
        });
    }
    if let Some(v) = m.expires_at {
        t.push(TimelineEntry {
            at: v,
            kind: "expires",
            detail: None,
        });
    }
    for (at, kind) in [
        (u.last_returned_at, "last_returned"),
        (u.last_injected_at, "last_injected"),
        (u.last_fetched_at, "last_fetched"),
    ] {
        if let Some(at) = at {
            t.push(TimelineEntry {
                at,
                kind,
                detail: None,
            });
        }
    }
    t.sort_by_key(|e| std::cmp::Reverse(e.at));
    t
}

async fn memory_detail(
    State(state): State<Arc<AppState>>,
    Path((id, mid)): Path<(String, String)>,
) -> ApiResult {
    let (_, store) = open(&state, &id).await?;
    let memory = store.get(&mid).await?;
    let usage = store
        .usage_of(&memory.id)
        .await?
        .by_memory
        .remove(&memory.id)
        .map(|u| u.counts)
        .unwrap_or_default();
    let series = store.series(Some(&memory.id)).await?;
    let slots = color_slots(&store.list().await?);
    let top_scope = top_scope_of(&memory.logical);

    let mut wanted: Vec<String> = memory.supersedes.clone();
    if let Some(s) = &memory.superseded_by {
        wanted.push(s.clone());
    }
    let found: HashMap<String, String> = store
        .get_batch(&wanted)
        .await?
        .into_iter()
        .map(|(id, m)| (id, m.summary))
        .collect();
    let link = |id: &String| Link {
        id: id.clone(),
        summary: found.get(id).cloned(),
        found: found.contains_key(id),
    };
    let supersedes = memory.supersedes.iter().map(link).collect();
    let superseded_by = memory.superseded_by.as_ref().map(link);
    let edges = store.links_of(&memory.id).await?;
    ok(&MemoryDetail {
        store_id: store.store_id().to_string(),
        color_slot: slot_of(&slots, top_scope.as_ref()),
        top_scope,
        timeline: timeline(&memory, &usage),
        usage,
        series,
        supersedes,
        superseded_by,
        edges,
        memory,
    })
}

// ---------------------------------------------------------------------------
// /api/projects/{id}/doctor
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct DoctorPage {
    result: engramdb::ops::DoctorResult,
    schema: engramdb::storage::SchemaState,
    #[serde(skip_serializing_if = "Option::is_none")]
    staleness: Option<String>,
    /// Another live checkout shares this project id (see `doctor`).
    #[serde(skip_serializing_if = "Option::is_none")]
    checkout_conflict: Option<String>,
}

async fn project_doctor(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> ApiResult {
    let (_, store) = open(&state, &id).await?;
    ok(&DoctorPage {
        result: store.doctor().await?,
        schema: store.schema_state().await,
        staleness: store.staleness().await,
        checkout_conflict: store
            .checkout_conflict()
            .await
            .map(|p| p.display().to_string()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64*: a reproducible stream of garbage.
    struct Gen(u64);

    impl Gen {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// `from_str_radix` takes a leading `+`, so `+9` decoded to a tab and
    /// `31+9` (`1` then a tab) parsed as the JSON number 1. Only hex digits
    /// are accepted.
    #[test]
    fn unhex_json_accepts_only_hex_digits() {
        assert_eq!(unhex_json::<u32>("3109"), Some(1));
        assert_eq!(unhex_json::<u32>("31+9"), None);
        assert_eq!(unhex_json::<u32>("+931"), None);
    }

    /// A cursor arrives in a query string, so `unhex_json` sees whatever a
    /// client sends: odd lengths, non-hex, multibyte text, over the cap, and
    /// valid hex of invalid JSON. None of it may panic, and none of it may be
    /// accepted except what decodes to JSON within the cap. What `hex_json`
    /// writes always comes back.
    #[test]
    fn unhex_json_rejects_generated_garbage_without_panicking() {
        let alphabet: Vec<char> = "0123456789abcdefABCDEF+- xzé中\u{0}".chars().collect();
        let mut g = Gen(0x1234_5678_9abc_def0);
        for case in 0..5000 {
            let len = g.below(80);
            let s: String = (0..len)
                .map(|_| alphabet[g.below(alphabet.len())])
                .collect();
            if let Some(v) = unhex_json::<serde_json::Value>(&s) {
                assert!(
                    s.len().is_multiple_of(2)
                        && s.len() <= 4096
                        && s.bytes().all(|b| b.is_ascii_hexdigit()),
                    "case {case}: accepted {s:?} as {v}"
                );
            }
        }
        // Over the cap, even when it is valid.
        let big = hex_json(&"x".repeat(2100));
        assert!(big.len() > 4096);
        assert_eq!(unhex_json::<String>(&big), None);
        // Odd length of otherwise valid hex.
        let ok = hex_json(&serde_json::json!({"k": [1, 2]}));
        assert_eq!(unhex_json::<serde_json::Value>(&ok[..ok.len() - 1]), None);
        // Valid hex, invalid JSON.
        let not_json: String = b"{\"k\": [1, 2"
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(unhex_json::<serde_json::Value>(&not_json), None);
        // Random bytes, hex-encoded: JSON or nothing, never a panic.
        for case in 0..2000 {
            let bytes: Vec<u8> = (0..g.below(64)).map(|_| g.next() as u8).collect();
            let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            let decoded = unhex_json::<serde_json::Value>(&hex);
            assert_eq!(
                decoded.is_some(),
                serde_json::from_slice::<serde_json::Value>(&bytes).is_ok(),
                "case {case}: {hex}"
            );
        }
        // Round trip.
        for case in 0..500 {
            let v = serde_json::json!({
                "f": format!("{:016x}", g.next()),
                "key": [g.next() % 1000, g.below(7)],
                "s": "é中\u{1b}",
            });
            assert_eq!(
                unhex_json::<serde_json::Value>(&hex_json(&v)),
                Some(v),
                "case {case}"
            );
        }
    }
}
