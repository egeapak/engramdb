//! The network server's MCP endpoint (`engramdb serve --listen`): one MCP
//! service for every store on the machine.
//!
//! The local server has a project of its own (the directory it was started
//! in). The network server has none: `/mcp` is the person's endpoint for all
//! of their projects, and `/mcp/p/{project}` the same endpoint with a
//! default project. So, per request:
//!
//! - **Writes** without `project` go to the default project, else to the
//!   global store.
//! - **`query`** without `project` on `/mcp` searches the global store, every
//!   project and every group, ranked together ([`NetworkState::stores`]).
//! - **`get`** without `project` on `/mcp` finds the memory's store through
//!   the id → store map ([`NetworkState::locate`]).
//! - **`project`** may be `global`, `group:<name>` (or a group id), a project
//!   id, a git remote URL or a project's directory name
//!   ([`NetworkState::resolve_project`]). An absolute path is refused: it
//!   names a directory on another machine.
//!
//! The request facts (default project, session id) come from the HTTP
//! request rmcp hands the handler, and ride a task-local
//! ([`RequestScope`]) for the length of the call, so every store lookup
//! below the tool body honours them without a parameter of its own.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use engramdb::embeddings::EmbeddingProvider;
use engramdb::storage::{MemoryStore, OpenMode, RegistryBackend, StoreTarget};

use super::*;

/// The session tool-call statistics record for a network call that names
/// no session.
pub const NETWORK_SESSION: &str = "network";

/// Header a client sets to name its session for telemetry and usage
/// counts. Read before `Mcp-Session-Id`, which a 2026-07-28 client does not
/// send (that lifecycle has no sessions).
pub const SESSION_HEADER: &str = "x-engramdb-session";

/// Shortest time between two rebuilds of the id → store map: a burst of
/// `get` calls for ids that exist nowhere rebuilds it once.
const ID_MAP_REBUILD_AFTER: Duration = Duration::from_secs(2);

tokio::task_local! {
    /// The facts of the network request being served. Unset outside a
    /// network request (stdio, the local HTTP alias, tests).
    static REQUEST: Arc<RequestScope>;
}

/// What one network request asks of the server, read from its HTTP request.
#[derive(Debug, Clone, Default)]
pub struct RequestScope {
    /// The default target of the request: a project id from
    /// `/mcp/p/{project}`, else `"global"` on `/mcp`.
    pub default: String,
    /// `true` on `/mcp` (no default project): `query` and `get` without
    /// `project` reach every store.
    pub all_projects: bool,
    /// The session the client named in a header, if any.
    pub session_id: Option<String>,
}

impl RequestScope {
    /// The scope of the request being served, if this is a network request.
    pub(crate) fn current() -> Option<Arc<RequestScope>> {
        REQUEST.try_with(Arc::clone).ok()
    }

    /// Run `fut` with this scope as the request's.
    pub(crate) async fn run<F: std::future::Future>(self: Arc<Self>, fut: F) -> F::Output {
        REQUEST.scope(self, fut).await
    }
}

/// One store the network server serves.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum StoreKey {
    /// The global (everyone) store.
    Global,
    /// A group store: its id and the name it was minted from.
    Group { id: String, name: String },
    /// A project store: its id and its directory (a checkout or a hosted
    /// directory).
    Project { id: String, dir: PathBuf },
}

impl StoreKey {
    /// The value a client passes as `project` to name this store, and the
    /// value results carry as their `store`.
    pub fn spec(&self) -> String {
        match self {
            Self::Global => "global".to_string(),
            Self::Group { name, .. } => format!("group:{name}"),
            Self::Project { id, .. } => id.clone(),
        }
    }

    /// The store's root directory.
    fn dir(&self) -> Option<PathBuf> {
        match self {
            Self::Global => engramdb::storage::paths::global_store_dir().ok(),
            Self::Group { id, .. } => engramdb::storage::paths::group_store_dir(id).ok(),
            Self::Project { dir, .. } => Some(dir.clone()),
        }
    }

    fn target(&self) -> StoreTarget {
        match self {
            Self::Global => StoreTarget::Global,
            Self::Group { id, .. } => StoreTarget::Group(id.clone()),
            Self::Project { dir, .. } => StoreTarget::project(dir),
        }
    }

    /// Open the store. Read-only opens create, migrate and lock nothing.
    pub async fn open(&self, mode: OpenMode) -> engramdb::storage::Result<MemoryStore> {
        MemoryStore::open_target(&self.target(), mode).await
    }
}

/// The id → store map behind `get` on `/mcp`.
#[derive(Default)]
struct IdMap {
    ids: BTreeMap<String, StoreKey>,
    built_at: Option<Instant>,
    /// Ids remembered while a rebuild runs, added to its result.
    during_build: Option<Vec<(String, StoreKey)>>,
}

/// State shared by every network request: the registry, the id → store map
/// and the fan-in bound.
pub struct NetworkState {
    registry: Arc<dyn RegistryBackend>,
    fan_in_max_stores: usize,
    id_map: tokio::sync::Mutex<IdMap>,
    /// Held by the one rebuild of `id_map` in flight.
    id_map_build: tokio::sync::Mutex<()>,
    /// Read-only store handles of the all-stores query, kept for
    /// [`READ_STORE_TTL`] so back-to-back queries reuse their LanceDB
    /// connections. Every LanceDB call still reopens its table (latest
    /// version) and memory files are read from disk, so a cached handle
    /// sees every write.
    read_stores: std::sync::Mutex<HashMap<StoreKey, (MemoryStore, Instant)>>,
}

/// How long the all-stores query keeps a read-only store handle.
const READ_STORE_TTL: std::time::Duration = std::time::Duration::from_secs(30);

impl std::fmt::Debug for NetworkState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetworkState")
            .field("fan_in_max_stores", &self.fan_in_max_stores)
            .finish()
    }
}

/// The error a request gets for a `project` it cannot use.
/// The project an alias `id` is served as (§5.3): its target, once the
/// target is registered here and the sync hub merged `id` into it (or holds
/// no log and no store of `id`, so there is nothing to merge). Before
/// that, `id` is served as itself, so its memories are never out of every
/// route. Reads one small marker file per aliased project.
fn alias_target(registry: &engramdb::storage::Registry, id: &str) -> Option<String> {
    let to = registry.aliases.get(id)?;
    if !registry.projects.iter().any(|e| e.project_id == *to) {
        return None;
    }
    let key = engramdb::types::sync::StoreKey::project(id).ok()?;
    let dir = engramdb::storage::oplog::oplog_dir(&key).ok()?;
    if !dir.is_dir() {
        // No log, so nothing was merged: only a project with no store of
        // its own here is served as its target. A checkout of `from` on
        // this server with sync off is served as itself.
        let has_store = registry.projects.iter().any(|e| {
            e.project_id == id
                && engramdb::storage::paths::project_dir(std::path::Path::new(&e.project_path))
                    .is_dir()
        });
        return (!has_store).then(|| to.clone());
    }
    let merged = engramdb::storage::oplog::merged_into(&dir).ok().flatten()?;
    (merged == format!("p:{to}")).then(|| to.clone())
}

fn not_found(msg: String) -> String {
    error_response(ErrorCode::ProjectNotFound, &msg)
}

fn internal(e: impl std::fmt::Display) -> String {
    error_response(ErrorCode::InternalError, &e.to_string())
}

/// Whether `s` reads as a git remote URL rather than a name.
fn looks_like_remote_url(s: &str) -> bool {
    s.contains("://") || s.starts_with("git@") || s.ends_with(".git")
}

/// Whether `s` is an absolute path on any platform.
fn looks_like_absolute_path(s: &str) -> bool {
    let b = s.as_bytes();
    s.starts_with('/')
        || s.starts_with('\\')
        || (b.len() >= 3
            && b[0].is_ascii_alphabetic()
            && b[1] == b':'
            && matches!(b[2], b'\\' | b'/'))
}

/// Edit distance, for "did you mean" lists. Inputs are short names.
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != *cb);
            cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Percent-decode one path segment. An invalid escape is kept as written.
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = std::str::from_utf8(&b[i + 1..i + 3]).ok();
            if let Some(v) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The project a request path names: `Some(segment)` for `/p/{project}`
/// (under the `/mcp` mount, with or without the mount prefix), `None` for
/// the bare endpoint. A path with more segments names nothing.
pub fn project_from_path(path: &str) -> Option<String> {
    let path = path.strip_prefix("/mcp").unwrap_or(path);
    let rest = path.strip_prefix("/p/")?;
    let segment = rest.strip_suffix('/').unwrap_or(rest);
    (!segment.is_empty() && !segment.contains('/')).then(|| percent_decode(segment))
}

impl NetworkState {
    pub fn new(registry: Arc<dyn RegistryBackend>, fan_in_max_stores: usize) -> Self {
        Self {
            registry,
            fan_in_max_stores: fan_in_max_stores.max(1),
            id_map: tokio::sync::Mutex::new(IdMap::default()),
            id_map_build: tokio::sync::Mutex::new(()),
            read_stores: std::sync::Mutex::new(HashMap::new()),
        }
    }

    /// `key` opened read-only, from [`Self::read_stores`] when fresh.
    async fn read_store(&self, key: &StoreKey) -> engramdb::storage::Result<MemoryStore> {
        {
            let mut cache = self.read_stores.lock().unwrap_or_else(|e| e.into_inner());
            // An LMDB index folder deleted and created again is opened anew:
            // the old handle maps the unlinked file.
            cache.retain(|_, (store, at)| at.elapsed() < READ_STORE_TTL && !store.index_replaced());
            if let Some((store, _)) = cache.get(key) {
                return Ok(store.clone());
            }
        }
        let store = key.open(OpenMode::ReadOnly).await?;
        self.read_stores
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key.clone(), (store.clone(), Instant::now()));
        Ok(store)
    }

    pub fn registry(&self) -> &Arc<dyn RegistryBackend> {
        &self.registry
    }

    /// The scope of the request `parts` describes: its default project (from
    /// `/mcp/p/{project}`) and the session it names.
    pub async fn request_scope(
        &self,
        parts: Option<&axum::http::request::Parts>,
    ) -> Result<RequestScope, String> {
        let path_project = parts.and_then(|p| project_from_path(p.uri.path()));
        let session_id = parts.and_then(|p| {
            [SESSION_HEADER, "mcp-session-id"].iter().find_map(|h| {
                p.headers
                    .get(*h)
                    .and_then(|v| v.to_str().ok())
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(str::to_string)
            })
        });
        Ok(match path_project {
            Some(p) => RequestScope {
                default: self.resolve_project(&p).await?,
                all_projects: false,
                session_id,
            },
            None => RequestScope {
                default: "global".to_string(),
                all_projects: true,
                session_id,
            },
        })
    }

    /// Resolve what a client wrote as `project` to the one form every tool
    /// accepts: `global`, `group:<name>` or a root project id.
    ///
    /// Accepted: `global`; `group:<name>` or a group id; a 16-hex project id
    /// (a worktree's id resolves to its root); a git remote URL, hashed as
    /// [`compute_project_id`](engramdb::storage::project_id::compute_project_id)
    /// hashes a checkout's origin; a project's directory name. An absolute
    /// path is refused.
    pub async fn resolve_project(&self, input: &str) -> Result<String, String> {
        let input = input.trim();
        if input == "global" {
            return Ok(input.to_string());
        }
        if let Some(name) = input.strip_prefix("group:") {
            if name.is_empty() {
                return Err(not_found("`group:` needs a group name".to_string()));
            }
            return Ok(input.to_string());
        }
        let registry = self.registry.load().await.map_err(internal)?;
        if engramdb::storage::paths::is_group_id(input) {
            return registry
                .groups
                .iter()
                .find(|g| g.group_id == input)
                .map(|g| format!("group:{}", g.name))
                .ok_or_else(|| not_found(format!("No group with id '{input}' on this server.")));
        }
        if looks_like_absolute_path(input) {
            return Err(error_response(
                ErrorCode::ValidationError,
                &format!(
                    "'{input}' is a path. On the network server a path names a directory on \
                     another machine; pass the project's id, git remote URL or name instead, \
                     or \"global\" / \"group:<name>\"."
                ),
            ));
        }
        // A project that is an alias of another (§5.3) is served by it.
        let root_of = |id: &str| {
            if let Some(to) = alias_target(&registry, id) {
                return Some(to);
            }
            let root = engramdb::storage::resolve_root_project_id(&registry, id);
            registry
                .projects
                .iter()
                .any(|e| e.project_id == root)
                .then(|| alias_target(&registry, &root).unwrap_or(root))
        };
        if input.len() == 16 && input.chars().all(|c| c.is_ascii_hexdigit()) {
            let id = input.to_ascii_lowercase();
            return root_of(&id).ok_or_else(|| self.unknown(input, &registry));
        }
        if looks_like_remote_url(input) {
            let id = engramdb::storage::project_id::id_from_remote_url(input);
            return root_of(&id).ok_or_else(|| {
                not_found(format!(
                    "No project for the git remote '{input}' (id {id}) on this server."
                ))
            });
        }
        let matches: Vec<&engramdb::storage::RegistryEntry> = registry
            .projects
            .iter()
            .filter(|e| {
                e.parent_project_id.is_none()
                    && (dir_name(&e.project_path) == input
                        // A project with no checkout here goes by the name
                        // its checkouts elsewhere have (registry facts).
                        || registry.labels.get(&e.project_id).map(String::as_str) == Some(input))
            })
            .collect();
        let mut served: Vec<String> = matches
            .iter()
            .map(|e| alias_target(&registry, &e.project_id).unwrap_or_else(|| e.project_id.clone()))
            .collect();
        served.sort();
        served.dedup();
        if let [one] = served.as_slice() {
            return Ok(one.clone());
        }
        match matches.as_slice() {
            [one] => Ok(one.project_id.clone()),
            [] => Err(self.unknown(input, &registry)),
            many => Err(error_response(
                ErrorCode::ValidationError,
                &format!(
                    "'{input}' names {} projects; pass one of their ids: {}",
                    many.len(),
                    many.iter()
                        .map(|e| format!("{} ({})", e.project_id, e.project_path))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )),
        }
    }

    /// The error for a `project` nothing matched, listing close names.
    fn unknown(&self, input: &str, registry: &engramdb::storage::Registry) -> String {
        let lower = input.to_ascii_lowercase();
        let mut close: Vec<(usize, String)> = registry
            .projects
            .iter()
            .filter(|e| e.parent_project_id.is_none())
            .flat_map(|e| {
                let name = dir_name(&e.project_path).to_string();
                let label = registry.labels.get(&e.project_id).cloned();
                [
                    Some((edit_distance(&lower, &name.to_ascii_lowercase()), name)),
                    Some((edit_distance(&lower, &e.project_id), e.project_id.clone())),
                    label.map(|l| (edit_distance(&lower, &l.to_ascii_lowercase()), l)),
                ]
                .into_iter()
                .flatten()
            })
            .filter(|(d, name)| {
                *d <= 3 || name.to_ascii_lowercase().contains(&lower) && !lower.is_empty()
            })
            .collect();
        close.sort();
        close.dedup_by(|a, b| a.1 == b.1);
        let hint = if close.is_empty() {
            String::new()
        } else {
            format!(
                " Close matches: {}.",
                close
                    .into_iter()
                    .take(5)
                    .map(|(_, n)| n)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        not_found(format!(
            "No project '{input}' on this server.{hint} Only the global store is created \
             on first use."
        ))
    }

    /// Every store this server serves: the global store, every group with a
    /// store and every root project with a store, most recently active
    /// first, cut to `[server] fan_in_max_stores`. The second value is how
    /// many were cut.
    pub async fn stores(&self) -> Result<(Vec<StoreKey>, usize), String> {
        self.stores_up_to(self.fan_in_max_stores).await
    }

    /// Every store this server serves, uncut, most recently active first.
    pub async fn all_stores(&self) -> Result<Vec<StoreKey>, String> {
        Ok(self.stores_up_to(usize::MAX).await?.0)
    }

    async fn stores_up_to(&self, max: usize) -> Result<(Vec<StoreKey>, usize), String> {
        let registry = self.registry.load().await.map_err(internal)?;
        let mut keys = vec![StoreKey::Global];
        for g in &registry.groups {
            keys.push(StoreKey::Group {
                id: g.group_id.clone(),
                name: g.name.clone(),
            });
        }
        let mut seen = HashSet::new();
        for e in &registry.projects {
            // An alias's memories were merged into its target (§5.3);
            // searching both would list them twice.
            if e.parent_project_id.is_none()
                && alias_target(&registry, &e.project_id).is_none()
                && seen.insert(e.project_id.clone())
            {
                keys.push(StoreKey::Project {
                    id: e.project_id.clone(),
                    dir: PathBuf::from(&e.project_path),
                });
            }
        }
        // Stat every candidate off the runtime: a registry can list
        // hundreds, and a far mount can stall a stat.
        let ranked = tokio::task::spawn_blocking(move || {
            let mut live: Vec<(Option<SystemTime>, StoreKey)> = keys
                .into_iter()
                .filter_map(|k| {
                    let dot = engramdb::storage::paths::project_dir(&k.dir()?);
                    match (&k, dot.is_dir()) {
                        // The global store is created on first use.
                        (StoreKey::Global, _) | (_, true) => {}
                        _ => return None,
                    }
                    let active = std::fs::metadata(dot.join("memories"))
                        .or_else(|_| std::fs::metadata(&dot))
                        .and_then(|m| m.modified())
                        .ok();
                    Some((active, k))
                })
                .collect();
            // Newest first; the global store always stays.
            live.sort_by(|a, b| {
                let g = |k: &StoreKey| !matches!(k, StoreKey::Global);
                g(&a.1).cmp(&g(&b.1)).then(b.0.cmp(&a.0))
            });
            let skipped = live.len().saturating_sub(max);
            live.truncate(max);
            (
                live.into_iter().map(|(_, k)| k).collect::<Vec<_>>(),
                skipped,
            )
        })
        .await
        .map_err(internal)?;
        Ok(ranked)
    }

    /// The store that holds memory `id` (or the one memory an id prefix
    /// names), for `get` without `project` on `/mcp`.
    ///
    /// The map is built from every store's ids. This server's own creates
    /// add to it ([`remember_store`](Self::remember_store)); a miss
    /// rebuilds it (at most every [`ID_MAP_REBUILD_AFTER`]), so a memory a
    /// CLI on the server wrote is found too. The build runs outside the map
    /// lock, so hits never wait for it, and one build at a time.
    pub async fn locate(&self, id: &str) -> Result<StoreKey, String> {
        engramdb::storage::StorageError::refuse_blank_id("memory", id)
            .map_err(|e| error_response(ErrorCode::ValidationError, &e.to_string()))?;
        let fresh = {
            let map = self.id_map.lock().await;
            if let Some(found) = Self::lookup(&map, id)? {
                return Ok(found);
            }
            map.built_at
                .is_some_and(|t| t.elapsed() < ID_MAP_REBUILD_AFTER)
        };
        if !fresh {
            let _building = self.id_map_build.lock().await;
            // Another caller may have rebuilt while this one waited.
            let rebuilt = {
                let mut map = self.id_map.lock().await;
                if map
                    .built_at
                    .is_some_and(|t| t.elapsed() < ID_MAP_REBUILD_AFTER)
                {
                    false
                } else {
                    map.during_build = Some(Vec::new());
                    true
                }
            };
            if rebuilt {
                let built = self.build_id_map().await;
                let mut map = self.id_map.lock().await;
                let during = map.during_build.take().unwrap_or_default();
                match built {
                    Ok(mut fresh) => {
                        // Creates that landed while the build ran.
                        fresh.ids.extend(during);
                        *map = fresh;
                    }
                    Err(e) => return Err(e),
                }
            }
            let map = self.id_map.lock().await;
            if let Some(found) = Self::lookup(&map, id)? {
                return Ok(found);
            }
        }
        Err(error_response(
            ErrorCode::MemoryNotFound,
            &format!("No memory '{id}' in any store on this server."),
        ))
    }

    /// Record that memory `id` now lives in `store` (after a create).
    pub async fn remember_store(&self, id: &str, store: &MemoryStore) {
        let key = if store.project_id == engramdb::storage::paths::GLOBAL_PROJECT_ID {
            StoreKey::Global
        } else if engramdb::storage::paths::is_group_id(&store.project_id) {
            let Ok(registry) = self.registry.load().await else {
                return;
            };
            let Some(g) = registry
                .groups
                .iter()
                .find(|g| g.group_id == store.project_id)
            else {
                return;
            };
            StoreKey::Group {
                id: g.group_id.clone(),
                name: g.name.clone(),
            }
        } else {
            StoreKey::Project {
                id: store.project_id.clone(),
                dir: store.project_dir.clone(),
            }
        };
        let mut map = self.id_map.lock().await;
        if let Some(during) = map.during_build.as_mut() {
            during.push((id.to_string(), key.clone()));
        }
        map.ids.insert(id.to_string(), key);
    }

    fn lookup(map: &IdMap, id: &str) -> Result<Option<StoreKey>, String> {
        if let Some(k) = map.ids.get(id) {
            return Ok(Some(k.clone()));
        }
        let mut stores: Vec<&StoreKey> = map
            .ids
            .range(id.to_string()..)
            .take_while(|(k, _)| k.starts_with(id))
            .map(|(_, s)| s)
            .collect();
        stores.dedup();
        let distinct: HashSet<&StoreKey> = stores.iter().copied().collect();
        match distinct.len() {
            0 => Ok(None),
            1 => Ok(Some(stores[0].clone())),
            _ => Err(error_response(
                ErrorCode::ValidationError,
                &format!(
                    "The id prefix '{id}' matches memories in {} stores ({}); pass more of the \
                     id, or `project`.",
                    distinct.len(),
                    distinct
                        .iter()
                        .map(|k| k.spec())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )),
        }
    }

    async fn build_id_map(&self) -> Result<IdMap, String> {
        // Every store, not only the fan-in's cut.
        let stores = self.all_stores().await?;
        use futures_util::StreamExt;
        let lists: Vec<(StoreKey, Vec<String>)> = futures_util::stream::iter(stores)
            .map(|k| async move {
                let ids = match k.open(OpenMode::ReadOnly).await {
                    Ok(store) => store.list_ids().await.unwrap_or_default(),
                    Err(_) => Vec::new(),
                };
                (k, ids)
            })
            .buffer_unordered(FAN_IN_OPEN_CONCURRENCY)
            .collect()
            .await;
        let mut ids = BTreeMap::new();
        for (k, list) in lists {
            for id in list {
                ids.insert(id, k.clone());
            }
        }
        Ok(IdMap {
            ids,
            built_at: Some(Instant::now()),
            during_build: None,
        })
    }
}

impl EngramDbServer {
    /// `project`, or, when it is absent on the network server, the
    /// request's default target (its alias-route project, else `global`).
    /// Every store lookup goes through this, so a tool body that passes its
    /// `project` on unchanged honours the request's default.
    pub(super) fn targeted<'a>(
        &self,
        project: Option<&'a str>,
    ) -> Option<std::borrow::Cow<'a, str>> {
        match (project, &self.network) {
            (Some(p), _) => Some(std::borrow::Cow::Borrowed(p)),
            (None, None) => None,
            (None, Some(_)) => Some(std::borrow::Cow::Owned(
                RequestScope::current()
                    .map(|r| r.default.clone())
                    .unwrap_or_else(|| "global".to_string()),
            )),
        }
    }

    /// The scope of a resource or prompt request on the network server;
    /// `None` elsewhere.
    pub(super) async fn network_request_scope(
        &self,
        parts: Option<&axum::http::request::Parts>,
    ) -> Result<Option<Arc<RequestScope>>, rmcp::ErrorData> {
        let Some(net) = &self.network else {
            return Ok(None);
        };
        net.request_scope(parts)
            .await
            .map(|s| Some(Arc::new(s)))
            .map_err(|e| rmcp::ErrorData::invalid_params(e, None))
    }

    /// Whether this call, with this `project`, reaches every store: the
    /// network server's `/mcp` with no `project`.
    pub(super) fn all_stores(&self, project: Option<&str>) -> bool {
        project.is_none()
            && self.network.is_some()
            && RequestScope::current().is_some_and(|r| r.all_projects)
    }

    /// The session this call belongs to: the one the request named in a
    /// header, else this server's own. `None` on the network server when the
    /// request names none: rmcp builds a server per 2026-07-28 request, so
    /// "this server's own" would be a new session on every call, and each
    /// call would count as another session for promotion.
    pub(super) fn call_session(&self) -> Option<String> {
        if let Some(id) = RequestScope::current().and_then(|r| r.session_id.clone()) {
            return Some(id);
        }
        self.network.is_none().then(|| self.session_id.clone())
    }

    /// The session a handoff tool acts for (plan D19): the `session_id`
    /// argument EngramDB's PreToolUse hook fills in, else the request's
    /// session header, else on stdio a `CLAUDE_SESSION_ID` / `MCP_SESSION_ID`
    /// from the server's environment. Never this server's own generated id,
    /// which outlives `/clear`. Declared: an environment variable is fixed
    /// when the server starts, so a harness that sets it and keeps the server
    /// across a `/clear` names the earlier session; the hook's argument,
    /// when installed, always wins.
    pub(super) fn handoff_session(&self, given: Option<String>) -> Option<String> {
        if let Some(given) = given
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            // An explicit id that is malformed is refused by the save.
            return Some(given);
        }
        let fallback = match RequestScope::current().and_then(|r| r.session_id.clone()) {
            Some(id) => Some(id),
            // Only a session id the environment names: the server's own
            // generated id outlives `/clear` and would chain unrelated work.
            None if self.network.is_none() => engramdb::ops::usage::session_id_from_env(),
            None => None,
        };
        // A header or variable that is not a usable id counts as none, so
        // it cannot make every save and load fail.
        fallback.filter(|s| engramdb::storage::transcripts::is_valid_session_id(s))
    }

    /// Refuse a handoff call whose store is a group or the global store
    /// before anything is opened (`/mcp` with no project defaults to the
    /// global store).
    pub(super) fn refuse_shared_handoff_store(&self, project: Option<&str>) -> Result<(), String> {
        if engramdb::storage::StoreSpec::parse(self.targeted(project).as_deref()).is_shared() {
            return Err(super::handoff_store_refused());
        }
        Ok(())
    }

    /// Where a local handoff call reads git: the directory this server
    /// serves (a worktree's own, not its main checkout) when the call names
    /// no project or names this server's own one, else the named project.
    /// `None` on the network server, which cannot see the client's checkout.
    pub(super) async fn handoff_checkout(&self, project: Option<&str>) -> Option<PathBuf> {
        if self.network.is_some() {
            return None;
        }
        let Some(project) = project else {
            return Some(self.dir.clone());
        };
        let dir = self.resolve_dir(Some(project)).await.ok()?;
        let same = |a: &std::path::Path, b: &std::path::Path| match (
            std::fs::canonicalize(a),
            std::fs::canonicalize(b),
        ) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        };
        Some(if same(&dir, &self.effective_dir) {
            self.dir.clone()
        } else {
            dir
        })
    }

    /// [`call_session`](Self::call_session) for tool-call statistics, which
    /// need some id: a sessionless network call counts under
    /// [`NETWORK_SESSION`].
    pub(super) fn stats_session(&self) -> String {
        self.call_session()
            .unwrap_or_else(|| NETWORK_SESSION.to_string())
    }
}

/// What an all-stores `query` found.
pub(super) struct AllStoresQuery {
    /// The global store's engine: the primary of the fan-in.
    pub(super) engine: RetrievalEngine,
    pub(super) result: engramdb::retrieval::engine::RetrievalResult,
    /// The owning store of every result not in the global store.
    pub(super) owners: HashMap<String, ops::usage::StoreRef>,
    /// Every result's store, as a client names it (`StoreKey::spec`).
    pub(super) store_of: HashMap<String, String>,
    /// Stores searched, including the global store (not those that would
    /// not open, which are in `unreadable`).
    pub(super) searched: usize,
    /// Stores left out by `[server] fan_in_max_stores`.
    pub(super) skipped: usize,
    /// Stores whose query failed (by `StoreKey::spec`).
    pub(super) unreadable: Vec<String>,
}

/// Engines built at once for an all-stores query. Bounds open files and
/// LanceDB connections on a server with many stores.
const FAN_IN_OPEN_CONCURRENCY: usize = 16;

impl EngramDbServer {
    /// `query` over the global store, every group and every project, ranked
    /// together with the cross-store fan-in (`/mcp` without `project`).
    ///
    /// The query text is embedded once per model, not once per store. No
    /// audience filter applies: this is the owner's own view.
    pub(super) async fn query_all_stores(
        &self,
        query: &RetrievalQuery,
    ) -> Result<AllStoresQuery, String> {
        use futures_util::StreamExt;

        let net = self
            .network
            .as_ref()
            .ok_or_else(|| internal("an all-stores query needs the network server"))?;
        let (stores, skipped) = net.stores().await?;
        let once = EmbedOnce::default();
        let mut engine = self.fan_in_engine(&StoreKey::Global, &once).await?;
        // Start the query's one embedding now, so it runs while the stores
        // open and read their indexes instead of after (every store's vector
        // search waits for it). The same `EmbedOnce` serves it to them.
        let prefetch = match (query.query.as_deref(), engine.embedding_provider()) {
            (Some(q), Some(p)) if !q.trim().is_empty() => {
                let (p, q) = (Arc::clone(p), q.to_string());
                Some(tokio::spawn(async move {
                    let _ = p.embed(&q).await;
                }))
            }
            _ => None,
        };
        // Stopped when the query ends, on every path.
        let _prefetch =
            ops::query::AbortOnDrop(prefetch.iter().map(|h| h.abort_handle()).collect());
        let extras: Vec<StoreKey> = stores
            .into_iter()
            .filter(|k| *k != StoreKey::Global)
            .collect();
        let mut spec_of_store: HashMap<String, String> =
            extras.iter().map(|k| (store_id(k), k.spec())).collect();
        spec_of_store.insert(store_id(&StoreKey::Global), StoreKey::Global.spec());

        let equalize = equalization_needed(engine.config(), &extras).await;
        // One rerank of the merged answer, not one per store: every extra
        // store's reranker is taken off below, and the global engine's (the
        // models are shared, so it is the same one) reranks the union once.
        // Equalization reranks the whole union itself, with the global
        // engine's reranker, on top of each store's own rerank (as before
        // the rerank-once change), so with it every store keeps its reranker:
        // taking only the extras' would blend the global hits twice and the
        // others once.
        let reranker = if equalize {
            None
        } else {
            engine.take_reranker()
        };
        let viewer: HashSet<String> = HashSet::from([ops::query::ALL_VIEWERS.to_string()]);
        // In registry order (`buffered` keeps it), so ties and duplicates
        // fold the same way on every call. Built here, not in the closure:
        // a closure that borrows `self` into its future fails the tool
        // future's higher-ranked `Send` check.
        let built: Vec<(String, Result<RetrievalEngine, String>)> =
            futures_util::stream::iter(extras.clone())
                .map(|k: StoreKey| {
                    let once = once.clone();
                    async move { (k.spec(), self.fan_in_engine(&k, &once).await) }
                })
                .buffered(FAN_IN_OPEN_CONCURRENCY)
                .collect()
                .await;
        // A store that will not open is reported, not silently left out.
        let mut unopened = Vec::new();
        let mut engines: Vec<(String, RetrievalEngine)> = Vec::with_capacity(built.len());
        for (label, result) in built {
            match result {
                Ok(mut e) => {
                    if !equalize {
                        e.take_reranker();
                    }
                    engines.push((label, e));
                }
                Err(e) => {
                    tracing::warn!(store = %label, "fan-in: store not opened: {e}");
                    unopened.push(label);
                }
            }
        }
        let searched = engines.len() + 1;
        let outcome = ops::query_memories_with_extra_stores_reranked_once(
            &engine,
            query,
            &viewer,
            equalize,
            reranker,
            || async move { engines },
        )
        .await
        .map_err(internal)?;

        let global = StoreKey::Global.spec();
        let store_of = outcome
            .result
            .memories
            .iter()
            .map(|sm| {
                let spec = outcome
                    .owners
                    .get(&sm.memory.id)
                    .and_then(|o| spec_of_store.get(&o.id).cloned())
                    .unwrap_or_else(|| global.clone());
                (sm.memory.id.clone(), spec)
            })
            .collect();
        Ok(AllStoresQuery {
            engine,
            result: outcome.result,
            owners: outcome.owners,
            store_of,
            searched: searched.saturating_sub(outcome.unreadable.len()),
            skipped,
            unreadable: unopened.into_iter().chain(outcome.unreadable).collect(),
        })
    }

    /// The engine for one store of an all-stores query: the store's own
    /// config, the process's read models (embedding and reranker, never NLI
    /// or T5: [`ops::read_model_config`]), the query's shared embedding.
    /// Non-enforcing on a model mismatch, like the group fan-in: one
    /// store's state must not fail the whole query.
    async fn fan_in_engine(
        &self,
        key: &StoreKey,
        once: &EmbedOnce,
    ) -> Result<RetrievalEngine, String> {
        // Only the global store opens writable (it is created on first use).
        // The others were opened writable (and migrated) at start; a read
        // here skips the migration check and the directory mode fix-up that
        // a writable open makes, once per store per query.
        let mode = if *key == StoreKey::Global {
            OpenMode::ReadWrite
        } else {
            OpenMode::ReadOnly
        };
        let store = match (mode, self.network.as_ref()) {
            (OpenMode::ReadOnly, Some(net)) => net.read_store(key).await,
            _ => key.open(mode).await,
        }
        .map_err(|e| error_response(ErrorCode::StoreNotInitialized, &e.to_string()))?;
        let config_path =
            engramdb::storage::paths::project_dir(&store.project_dir).join("config.toml");
        let config = load_config_or_default(&config_path).await;
        let mut providers = Self::resolve_providers(
            &self.provider_cache,
            self.model_daemon(),
            self.embedding_backend,
            &ops::read_model_config(&config),
        )
        .await;
        providers.embedding = providers.embedding.map(|p| once.wrap(p));
        Ok(self.finish_engine(store, config, providers, store_id(key)))
    }

    /// `get` without `project` on `/mcp`: the store that holds `id`, open.
    pub(super) async fn open_store_holding(
        &self,
        id: &str,
    ) -> Result<(StoreKey, MemoryStore), String> {
        let net = self
            .network
            .as_ref()
            .ok_or_else(|| internal("an all-stores get needs the network server"))?;
        let key = net.locate(id).await?;
        let store = key
            .open(OpenMode::ReadWrite)
            .await
            .map_err(|e| error_response(ErrorCode::StoreNotInitialized, &e.to_string()))?;
        Ok((key, store))
    }
}

/// The id a store records itself under (`MemoryStore::project_id`).
fn store_id(key: &StoreKey) -> String {
    match key {
        StoreKey::Global => engramdb::storage::paths::GLOBAL_PROJECT_ID.to_string(),
        StoreKey::Group { id, .. } | StoreKey::Project { id, .. } => id.clone(),
    }
}

/// Whether any store's recorded embedding model differs from the global
/// store's, so the merged scores need the cross-encoder pass (the rule of
/// `ops::cross_store_equalization_needed`, for every kind of store).
async fn equalization_needed(config: &engramdb::types::EngramConfig, stores: &[StoreKey]) -> bool {
    let Some(primary) = ops::expected_embedding_fingerprint(config) else {
        return false;
    };
    for key in stores {
        let Some(dir) = key.dir() else { continue };
        // This machine's index state, never the committed manifest (ST-2).
        let Ok(path) = engramdb::storage::paths::index_state_path(&store_id(key)) else {
            continue;
        };
        if let Some(state) = engramdb::storage::index_state::read(&path, &dir).await {
            if state.embedding.is_some_and(|fp| fp != primary) {
                return true;
            }
        }
    }
    false
}

/// The last component of a registry path, the project's "name".
fn dir_name(path: &str) -> &str {
    std::path::Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(path)
}

/// One embedding per distinct text for the life of one fan-in query, so the
/// query is embedded once however many stores it searches. Keyed by model
/// in [`EmbedOnce::wrap`], so stores on different models each get their own.
#[derive(Default, Clone)]
pub(crate) struct EmbedOnce {
    by_model: Arc<std::sync::Mutex<HashMap<String, Arc<OnceEmbedding>>>>,
}

impl EmbedOnce {
    /// `provider`, sharing embeddings with every other provider this
    /// wrapped for the same model.
    pub(crate) fn wrap(&self, provider: Arc<dyn EmbeddingProvider>) -> Arc<dyn EmbeddingProvider> {
        let key = format!("{}#{}", provider.model_id(), provider.dimensions());
        let mut map = self.by_model.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(key)
            .or_insert_with(|| {
                Arc::new(OnceEmbedding {
                    inner: provider,
                    cache: tokio::sync::Mutex::new(HashMap::new()),
                })
            })
            .clone()
    }
}

/// An embedding provider that embeds each distinct single text once.
pub(crate) struct OnceEmbedding {
    inner: Arc<dyn EmbeddingProvider>,
    cache: tokio::sync::Mutex<HashMap<String, Vec<f32>>>,
}

#[async_trait::async_trait]
impl EmbeddingProvider for OnceEmbedding {
    async fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        // Held across the embed: concurrent stores wait for the first one's
        // vector instead of computing their own.
        let mut cache = self.cache.lock().await;
        if let Some(v) = cache.get(text) {
            return Ok(v.clone());
        }
        let v = self.inner.embed(text).await?;
        cache.insert(text.to_string(), v.clone());
        Ok(v)
    }

    async fn embed_batch(&self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.inner.embed_batch(texts).await
    }

    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    fn max_tokens(&self) -> usize {
        self.inner.max_tokens()
    }

    fn model_id(&self) -> String {
        self.inner.model_id()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_alias_route_names_its_project() {
        assert_eq!(project_from_path("/p/abc"), Some("abc".to_string()));
        assert_eq!(project_from_path("/mcp/p/abc/"), Some("abc".to_string()));
        assert_eq!(
            project_from_path("/p/group%3Aops"),
            Some("group:ops".to_string())
        );
        assert_eq!(project_from_path("/"), None);
        assert_eq!(project_from_path(""), None);
        assert_eq!(project_from_path("/mcp"), None);
        assert_eq!(project_from_path("/p/"), None);
        assert_eq!(project_from_path("/p/a/b"), None);
    }

    #[test]
    fn percent_decoding_keeps_a_bad_escape() {
        assert_eq!(percent_decode("a%2"), "a%2");
        assert_eq!(percent_decode("a%zz"), "a%zz");
        assert_eq!(percent_decode("%41b"), "Ab");
    }

    #[test]
    fn paths_and_urls_are_told_apart_from_names() {
        assert!(looks_like_absolute_path("/srv/repo"));
        assert!(looks_like_absolute_path("C:\\repo"));
        assert!(looks_like_absolute_path("c:/repo"));
        assert!(!looks_like_absolute_path("repo"));
        assert!(looks_like_remote_url("https://github.com/a/b"));
        assert!(looks_like_remote_url("git@github.com:a/b.git"));
        assert!(!looks_like_remote_url("engramdb"));
    }

    #[test]
    fn edit_distance_counts_edits() {
        assert_eq!(edit_distance("engramdb", "engramdb"), 0);
        assert_eq!(edit_distance("engramd", "engramdb"), 1);
        assert_eq!(edit_distance("", "ab"), 2);
    }
}
