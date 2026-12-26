//! Reading handoffs: the store's handoffs at one moment, lookup by name or
//! id, `handoff list` and `handoff load` (plan "Operations").

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

use anyhow::Result;
use chrono::{DateTime, Duration, Utc};
use serde::Serialize;

use super::{git, sections, status, HandoffStatus};
use crate::ops::usage::Surface;
use crate::storage::MemoryStore;
use crate::types::{EngramConfig, Memory, MemoryType};

/// Every readable handoff of a store, and the ids of every handoff row
/// (readable or not), read once.
pub struct Handoffs {
    /// Newest first (`created_at`, then id).
    pub all: Vec<Memory>,
    /// Handoff ids the index holds: what "live" means for openness.
    pub live: HashSet<String>,
}

impl Handoffs {
    /// Read them. Side-effect free.
    pub async fn read(store: &MemoryStore) -> Result<Self> {
        let rows = store.list_filterable_here().await?;
        let ids: Vec<&str> = rows
            .iter()
            .filter(|r| r.type_ == MemoryType::Handoff)
            .map(|r| r.id.as_str())
            .collect();
        let live: HashSet<String> = ids.iter().map(|s| s.to_string()).collect();
        let mut all: Vec<Memory> = store
            .get_batch(&ids)
            .await?
            .into_iter()
            .map(|(_, m)| m)
            .filter(|m| m.type_ == MemoryType::Handoff)
            .collect();
        all.sort_by(|a, b| b.created_at.cmp(&a.created_at).then(b.id.cmp(&a.id)));
        Ok(Self { all, live })
    }

    /// The status of `m` against these live ids.
    pub fn status(&self, m: &Memory) -> HandoffStatus {
        status(m, |id| self.live.contains(id))
    }

    /// The handoff with this full id.
    pub fn get(&self, id: &str) -> Option<&Memory> {
        self.all.iter().find(|m| m.id == id)
    }

    /// The names in use.
    pub fn names(&self) -> HashSet<String> {
        self.all
            .iter()
            .filter_map(|m| m.handoff.as_ref().map(|h| h.name.clone()))
            .collect()
    }

    /// Find a handoff by name (exact), else by id prefix.
    pub fn lookup(&self, query: &str) -> Lookup<'_> {
        let q = query.trim();
        let by_name: Vec<&Memory> = self
            .all
            .iter()
            .filter(|m| m.handoff.as_ref().is_some_and(|h| h.name == q))
            .collect();
        let found = if by_name.is_empty() && q.len() >= 4 {
            let q = q.to_ascii_lowercase();
            self.all.iter().filter(|m| m.id.starts_with(&q)).collect()
        } else {
            by_name
        };
        match found.len() {
            1 => Lookup::One(found[0]),
            0 => Lookup::None(self.close_matches(q)),
            _ => Lookup::Many(found),
        }
    }

    /// Up to five names that share a word with `q` or contain it.
    fn close_matches(&self, q: &str) -> Vec<String> {
        let q = q.to_lowercase();
        let words: Vec<&str> = q.split(['-', ' ']).filter(|w| w.len() > 2).collect();
        let mut out: Vec<String> = self
            .all
            .iter()
            .filter_map(|m| m.handoff.as_ref().map(|h| h.name.as_str()))
            .filter(|n| n.contains(&q) || n.split('-').any(|w| words.contains(&w)))
            .map(str::to_string)
            .collect();
        out.dedup();
        out.truncate(5);
        out
    }

    /// Resolve `query` to one handoff, or fail naming the choices.
    pub fn resolve(&self, query: &str) -> Result<&Memory> {
        match self.lookup(query) {
            Lookup::One(m) => Ok(m),
            Lookup::Many(ms) => anyhow::bail!(
                "{query:?} names {} handoffs; use an id: {}",
                ms.len(),
                ms.iter()
                    // Names come from files: quoted, so a control character
                    // cannot reach the terminal raw.
                    .map(|m| format!("{} ({:?})", short(&m.id), name_of(m)))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Lookup::None(close) if close.is_empty() => {
                anyhow::bail!("no handoff is named {query:?} or has an id starting with it")
            }
            Lookup::None(close) => anyhow::bail!(
                "no handoff is named {query:?}; close matches: {}",
                close
                    .iter()
                    .map(|c| format!("{c:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }

    /// What lists show of `m`.
    pub fn summary(&self, m: &Memory) -> HandoffSummary {
        let meta = m.handoff.as_ref();
        HandoffSummary {
            id: m.id.clone(),
            name: name_of(m).to_string(),
            title: m.title.clone().unwrap_or_else(|| m.summary.clone()),
            status: self.status(m).as_str(),
            branch: meta.and_then(|h| h.branch.clone()),
            saved_at: meta.map_or(m.created_at, |h| h.saved_at),
            origin: meta.map(|h| h.origin.clone()),
            session_id: meta.and_then(|h| h.session_id.clone()),
            device: meta.and_then(|h| h.device.clone()),
            task: meta.and_then(|h| h.task.clone()),
            open_tasks: sections::open_task_count(&m.content),
            predecessors: m.predecessors.clone(),
            successors: m
                .successors
                .iter()
                .filter(|s| self.live.contains(*s))
                .cloned()
                .collect(),
            closed_at: m.closed_at,
            closed_reason: m.closed_at.and(m.closed_reason.clone()),
            visibility: m.visibility.as_str(),
        }
    }
}

/// The result of [`Handoffs::lookup`].
pub enum Lookup<'a> {
    One(&'a Memory),
    Many(Vec<&'a Memory>),
    /// No match; the close names.
    None(Vec<String>),
}

/// The first 8 characters of an id.
pub fn short(id: &str) -> &str {
    id.get(..8).unwrap_or(id)
}

/// A handoff's name, or its short id when it has none (a hand-made file).
pub fn name_of(m: &Memory) -> &str {
    m.handoff
        .as_ref()
        .map(|h| h.name.as_str())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| short(&m.id))
}

/// One handoff in a list.
#[derive(Debug, Clone, Serialize)]
pub struct HandoffSummary {
    pub id: String,
    pub name: String,
    pub title: String,
    /// `open`, `continued` or `closed`.
    pub status: &'static str,
    pub branch: Option<String>,
    pub saved_at: DateTime<Utc>,
    pub origin: Option<String>,
    pub session_id: Option<String>,
    pub device: Option<String>,
    pub task: Option<String>,
    /// `[ ]` and `[~]` items of the Open Task List.
    pub open_tasks: usize,
    pub predecessors: Vec<String>,
    /// Live successors only.
    pub successors: Vec<String>,
    pub closed_at: Option<DateTime<Utc>>,
    pub closed_reason: Option<String>,
    pub visibility: &'static str,
}

/// What `handoff list` shows.
#[derive(Debug, Clone, Default)]
pub struct ListFilter {
    /// Only handoffs saved on this branch.
    pub branch: Option<String>,
    /// Only open ones.
    pub open_only: bool,
}

/// Every handoff that `filter` admits, newest first.
pub async fn list(store: &MemoryStore, filter: &ListFilter) -> Result<Vec<HandoffSummary>> {
    let hs = Handoffs::read(store).await?;
    Ok(hs
        .all
        .iter()
        .filter(|m| {
            filter
                .branch
                .as_deref()
                .is_none_or(|b| m.handoff.as_ref().and_then(|h| h.branch.as_deref()) == Some(b))
        })
        .filter(|m| !filter.open_only || hs.status(m) == HandoffStatus::Open)
        .map(|m| hs.summary(m))
        .collect())
}

/// What `handoff load` reads.
#[derive(Debug, Clone, Default)]
pub struct LoadQuery {
    /// A name or id prefix; `None` = the open handoffs of the branch.
    pub target: Option<String>,
    /// The branch to load for; `None` = the checkout's current branch.
    pub branch: Option<String>,
    /// Open handoffs of every branch, not only the current one.
    pub all_branches: bool,
    /// Add the Pending Items and Lessons Learned of up to this many
    /// predecessors.
    pub ancestry: usize,
    /// The loading session, recorded in `loaded_by_sessions` (plan D20).
    pub session_id: Option<String>,
    /// The checkout the drift report reads; `None` = the store's project.
    pub git_dir: Option<std::path::PathBuf>,
    /// Read no git at all (the network server: its checkout, if any, is not
    /// the client's). The branch then comes only from `branch`, and the
    /// drift report keeps only the age.
    pub no_git: bool,
}

/// One loaded handoff: its full note, with Current State rendered.
#[derive(Debug, Clone, Serialize)]
pub struct LoadedHandoff {
    #[serde(flatten)]
    pub summary: HandoffSummary,
    pub content: String,
    /// What changed since the save; empty when nothing did or git is
    /// unknown.
    pub drift: Vec<String>,
    pub ancestry: Vec<Ancestor>,
    /// Whether this load was written into `loaded_by_sessions`.
    pub recorded: bool,
}

/// The parts of a predecessor that `--ancestry` adds.
#[derive(Debug, Clone, Serialize)]
pub struct Ancestor {
    pub id: String,
    pub name: String,
    pub title: String,
    pub pending_items: Option<String>,
    pub lessons_learned: Option<String>,
}

/// What `handoff load` found.
#[derive(Debug, Clone, Serialize)]
pub struct LoadResult {
    /// The branch it looked at.
    pub branch: Option<String>,
    /// The one handoff it loaded.
    pub loaded: Option<LoadedHandoff>,
    /// Several matched: the caller picks one and loads it by id.
    pub candidates: Vec<HandoffSummary>,
    /// No open handoff on the branch: `loaded` is the project's newest open
    /// one instead.
    pub fallback: bool,
    /// How the pull before the load went; set by the front end, `None` when
    /// sync is off or no pull ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sync: Option<String>,
}

/// `handoff load`: one handoff by name or id, or the open handoffs of the
/// branch (one is loaded, several are listed), else the project's newest
/// open one. Records the load in the handoff's `loaded_by_sessions` when a
/// session is known.
pub async fn load(
    store: &MemoryStore,
    config: &EngramConfig,
    query: &LoadQuery,
    surface: Surface,
) -> Result<LoadResult> {
    if let Some(s) = query.session_id.as_deref().filter(|s| !s.is_empty()) {
        super::save::check_session_id(s)?;
    }
    let hs = Handoffs::read(store).await?;
    let dir = query.git_dir.as_deref().unwrap_or(&store.project_dir);
    let current = if query.no_git {
        None
    } else {
        git::current_branch(dir).await
    };
    let branch = query.branch.clone().or_else(|| current.clone());
    let mut result = LoadResult {
        branch: branch.clone(),
        loaded: None,
        candidates: Vec::new(),
        fallback: false,
        sync: None,
    };
    let chosen: &Memory = if let Some(target) = &query.target {
        match hs.lookup(target) {
            Lookup::One(m) => m,
            Lookup::Many(ms) => {
                result.candidates = ms.into_iter().map(|m| hs.summary(m)).collect();
                return Ok(result);
            }
            Lookup::None(_) => {
                return Err(hs.resolve(target).err().unwrap_or_else(|| {
                    anyhow::anyhow!("no handoff is named {target:?} or has an id starting with it")
                }))
            }
        }
    } else {
        // An automatic draft nobody loaded within `max_age_days` is left
        // out of the choice (the digest stops showing it at the same age):
        // drafts of short sessions would otherwise pile up as open
        // handoffs and turn every load into a list. It still loads by name.
        let stale_draft = super::digest_cutoff(config, Utc::now());
        let open: Vec<&Memory> = hs
            .all
            .iter()
            .filter(|m| hs.status(m) == HandoffStatus::Open)
            .filter(|m| !super::is_stale_draft(m, stale_draft))
            .collect();
        let on_branch: Vec<&Memory> = open
            .iter()
            .copied()
            .filter(|m| {
                query.all_branches
                    || m.handoff.as_ref().and_then(|h| h.branch.as_deref()) == branch.as_deref()
            })
            .collect();
        match on_branch.len() {
            1 => on_branch[0],
            0 => match open.first() {
                Some(m) => {
                    result.fallback = true;
                    m
                }
                None => return Ok(result),
            },
            _ => {
                result.candidates = on_branch
                    .into_iter()
                    .take(config.handoff.max_loaded)
                    .map(|m| hs.summary(m))
                    .collect();
                return Ok(result);
            }
        }
    };

    let summary = hs.summary(chosen);
    let meta = chosen.handoff.clone().unwrap_or_else(|| {
        let mut meta = crate::types::HandoffMeta::new(name_of(chosen), "");
        meta.saved_at = chosen.created_at;
        meta
    });
    let content = sections::with_current_state(&chosen.content, &meta, &config.handoff.sections);
    let drift = drift(
        (!query.no_git).then_some(dir),
        chosen,
        &meta,
        current.as_deref(),
        Utc::now(),
    )
    .await;
    let ancestry = ancestry(&hs, chosen, query.ancestry);

    // A fallback (no open handoff on this branch, so another branch's) is
    // shown, not recorded: recorded, it would become this session's default
    // predecessor, and a save here would mark another branch's work continued.
    let mut recorded = false;
    if let Some(session) = query
        .session_id
        .as_deref()
        .filter(|s| !s.is_empty() && !result.fallback)
    {
        if !chosen.loaded_by_sessions.iter().any(|s| s == session) {
            store
                .update_with(&chosen.id, |m| {
                    if !m.loaded_by_sessions.iter().any(|s| s == session) {
                        m.loaded_by_sessions.push(session.to_string());
                    }
                    Ok(())
                })
                .await?;
        }
        recorded = true;
    }
    crate::ops::usage::record_fetched(store, &chosen.id, surface, query.session_id.as_deref())
        .await;
    result.loaded = Some(LoadedHandoff {
        summary,
        content,
        drift,
        ancestry,
        recorded,
    });
    Ok(result)
}

/// The drift report: what changed in the checkout since the save. With no
/// checkout (`dir` is `None`), only the age.
async fn drift(
    dir: Option<&Path>,
    m: &Memory,
    meta: &crate::types::HandoffMeta,
    current: Option<&str>,
    now: DateTime<Utc>,
) -> Vec<String> {
    let mut out = Vec::new();
    let age = now - meta.saved_at;
    if age > Duration::hours(24) {
        let days = age.num_days();
        out.push(if days >= 2 {
            format!("saved {days} days ago")
        } else {
            format!("saved {} hours ago", age.num_hours())
        });
    }
    let Some(dir) = dir else {
        return out;
    };
    match (meta.branch.as_deref(), current) {
        (Some(saved), Some(now)) if saved != now => out.push(format!(
            "saved on branch {saved}; this checkout is on {now}"
        )),
        _ => {}
    }
    let head_now = git::head(dir).await;
    // A saved HEAD comes from a file: only a hex id is handed to git.
    let saved_head = meta
        .head
        .as_deref()
        .filter(|h| !h.is_empty() && h.bytes().all(|b| b.is_ascii_hexdigit()));
    if let (Some(saved), Some(head_now)) = (saved_head, head_now.as_deref()) {
        if saved != head_now {
            match git::commits_since(dir, saved).await {
                Some(0) => out.push(format!(
                    "HEAD moved from {} to {} (no new commits on top)",
                    sections::short_sha(saved),
                    sections::short_sha(head_now)
                )),
                Some(n) => out.push(format!(
                    "{n} commit(s) since the save (HEAD was {})",
                    sections::short_sha(saved)
                )),
                None => out.push(format!(
                    "the saved HEAD {} is not in this checkout (rebased, or not fetched)",
                    sections::short_sha(saved)
                )),
            }
        }
    }
    if head_now.is_some() {
        if let Some(state) = git::status(dir).await.filter(|s| s != "clean") {
            out.push(format!("the working tree has {state} changes now"));
        }
    }
    let missing: Vec<String> = sections::important_files(&m.content)
        .into_iter()
        .filter(|p| std::fs::symlink_metadata(dir.join(p)).is_err())
        .collect();
    if !missing.is_empty() {
        out.push(format!(
            "Important Files no longer there: {}",
            missing.join(", ")
        ));
    }
    out
}

/// The Pending Items and Lessons Learned of up to `n` predecessors, nearest
/// first. A predecessor that is gone is skipped.
fn ancestry(hs: &Handoffs, m: &Memory, n: usize) -> Vec<Ancestor> {
    let by_id: HashMap<&str, &Memory> = hs.all.iter().map(|m| (m.id.as_str(), m)).collect();
    let mut out = Vec::new();
    let mut seen: HashSet<&str> = HashSet::from([m.id.as_str()]);
    let mut queue: VecDeque<&str> = m.predecessors.iter().map(String::as_str).collect();
    while let Some(id) = queue.pop_front() {
        if out.len() >= n {
            break;
        }
        if !seen.insert(id) {
            continue;
        }
        let Some(p) = by_id.get(id) else { continue };
        let parts = sections::parse(&p.content);
        let part = |name| {
            sections::find(&parts, name)
                .filter(|b| !sections::is_blank(b))
                .map(str::to_string)
        };
        out.push(Ancestor {
            id: p.id.clone(),
            name: name_of(p).to_string(),
            title: p.title.clone().unwrap_or_else(|| p.summary.clone()),
            pending_items: part(sections::PENDING_ITEMS),
            lessons_learned: part(sections::LESSONS_LEARNED),
        });
        queue.extend(p.predecessors.iter().map(String::as_str));
    }
    out
}
