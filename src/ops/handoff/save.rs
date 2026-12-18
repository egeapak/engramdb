//! `handoff save` (plan "Operations", D2, D3, D4, D15, D16).

use std::collections::HashSet;

use anyhow::Result;
use serde::Serialize;

use super::read::{name_of, HandoffSummary, Handoffs};
use super::{git, names, sections, HandoffStatus};
use crate::ops::create::{create_memory, CreateParams};
use crate::ops::links::{link, LinkParams};
use crate::ops::usage::{self, Surface, UsageKind};
use crate::retrieval::RetrievalEngine;
use crate::storage::MemoryStore;
use crate::title::TitleStrategy;
use crate::types::{
    EngramConfig, HandoffMeta, LinkKind, LinkOrigin, Memory, MemoryType, Provenance, Visibility,
};

/// The `HandoffMeta::extra` key holding an imported file's SHA-256.
pub const IMPORT_SHA256: &str = "import_sha256";

/// Which handoffs the new one continues.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Predecessors {
    /// Plan D15: this session's last save, else the handoffs it loaded. With
    /// no session known, the save is refused: the caller must choose.
    #[default]
    Default,
    /// These names or id prefixes.
    Named(Vec<String>),
    /// It continues nothing.
    None,
}

/// One hard-learned fact a save turns into a normal memory (plan D3).
#[derive(Debug, Clone)]
pub struct LearnedInput {
    pub content: String,
    /// `None` = the first line of `content`.
    pub summary: Option<String>,
    /// `None` = `hazard`.
    pub type_: Option<MemoryType>,
}

/// What `handoff save` writes.
#[derive(Debug, Clone)]
pub struct SaveInput {
    /// The `##` sections. A Current State section is dropped: its values
    /// come from git.
    pub content: String,
    /// `None` = the first line of What Was Worked On.
    pub title: Option<String>,
    pub predecessors: Predecessors,
    /// The saving session.
    pub session_id: Option<String>,
    pub task: Option<String>,
    /// [`HandoffMeta::ORIGIN_AGENT`] and the like.
    pub origin: String,
    pub learned: Vec<LearnedInput>,
    /// The Current State; `None` = read from the store's checkout.
    pub git: Option<git::GitState>,
    /// `None` = `[handoff] visibility`.
    pub visibility: Option<Visibility>,
    /// Embed in the background (MCP) instead of before returning (CLI).
    pub embed_async: bool,
    /// Record this machine's sync device id. Off on the network server,
    /// whose device is not the client's.
    pub record_device: bool,
    /// For an automatic draft: the handoffs it would have continued
    /// ([`HandoffMeta::draft_predecessors`]).
    pub draft_predecessors: Vec<String>,
    /// For `handoff import`: what the file recorded, kept instead of what a
    /// new save would make up.
    pub imported: Option<Imported>,
}

/// What an imported handoff file recorded (`handoff import`).
#[derive(Debug, Clone)]
pub struct Imported {
    /// The file's name, when it is free; `None` = a new name.
    pub name: Option<String>,
    /// The file's Saved at; also the memory's `created_at`, so an old note
    /// reads as old.
    pub saved_at: Option<chrono::DateTime<chrono::Utc>>,
    /// The sessions that loaded it (`loaded-by-sessions`).
    pub loaded_by_sessions: Vec<String>,
    /// A close reason for an archived file; `None` = open.
    pub closed_reason: Option<String>,
    /// The file's SHA-256, kept in `HandoffMeta::extra` so a second import
    /// skips it.
    pub sha256: String,
}

impl SaveInput {
    /// An agent's save of `content`, everything else defaulted.
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            title: None,
            predecessors: Predecessors::Default,
            session_id: None,
            task: None,
            origin: HandoffMeta::ORIGIN_AGENT.to_string(),
            learned: Vec::new(),
            git: None,
            visibility: None,
            embed_async: false,
            record_device: true,
            draft_predecessors: Vec::new(),
            imported: None,
        }
    }
}

/// Where the predecessors came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PredecessorSource {
    Named,
    /// The session's last save.
    SessionSave,
    /// The handoffs the session loaded.
    SessionLoads,
    /// None asked for, or the session saved and loaded nothing.
    None,
}

/// What a save did.
#[derive(Debug, Clone, Serialize)]
pub struct SaveResult {
    pub id: String,
    pub name: String,
    pub title: String,
    pub branch: Option<String>,
    pub visibility: &'static str,
    pub predecessor_source: PredecessorSource,
    /// The handoffs it continues (as they read before the save).
    pub continues: Vec<HandoffSummary>,
    /// Other open handoffs on the same branch, so the caller can see what
    /// else is in flight.
    pub other_open: Vec<HandoffSummary>,
    /// Ids of the learned memories, in input order.
    pub learned: Vec<String>,
    pub warnings: Vec<String>,
    /// How the push after the save went (`synced`, `queued (…)`, `not
    /// synced (…)`); set by the front end, `None` when sync is off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sync: Option<String>,
}

/// Save a handoff: check its sections, resolve and check its predecessors,
/// write it and each predecessor's successor marker under one lock, embed
/// it, then create its learned memories and link them from it.
pub async fn save(
    store: &MemoryStore,
    engine: Option<&RetrievalEngine>,
    config: &EngramConfig,
    input: SaveInput,
    surface: Surface,
) -> Result<SaveResult> {
    let cfg = &config.handoff;
    if store.is_group() || store.is_global() {
        anyhow::bail!("handoffs belong to a project; this is a shared store");
    }
    let content = sections::strip_current_state(&input.content);
    let mut warnings = sections::check(&content, cfg)?;
    let title = match input.title.as_deref().map(str::trim) {
        Some(t) if !t.is_empty() => sections::truncate_chars(t, 100),
        _ => sections::default_title(&content).unwrap_or_else(|| "Handoff".to_string()),
    };
    let visibility = input.visibility.unwrap_or(cfg.visibility);
    let session = input
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(s) = session {
        check_session_id(s)?;
    }

    let hs = Handoffs::read(store).await?;
    let (mut predecessors, source, skipped) =
        resolve_predecessors(&hs, &input.predecessors, session, visibility)?;
    warnings.extend(skipped);
    // A save that continues an automatic draft continues what the draft
    // would have named too (plan D10), when those are still open and of
    // this visibility: the draft itself named none, so it hid nothing.
    let drafted: Vec<String> = predecessors
        .iter()
        .filter_map(|p| p.handoff.as_ref())
        .filter(|h| h.origin == HandoffMeta::ORIGIN_AUTO)
        .flat_map(|h| h.draft_predecessors.iter().cloned())
        .collect();
    for id in drafted {
        if predecessors.iter().any(|p| p.id == id) {
            continue;
        }
        if let Some(m) = hs.all.iter().find(|m| m.id == id) {
            if hs.status(m) == HandoffStatus::Open && m.visibility == visibility {
                predecessors.push(m);
            }
        }
    }
    for p in &predecessors {
        check_visibility(p, visibility)?;
    }

    let state = match input.git {
        Some(s) => s,
        None => git::probe(&store.project_dir).await,
    };
    let taken = hs.names();
    let name = free_name(
        input.imported.as_ref().and_then(|i| i.name.as_deref()),
        &taken,
    );
    let mut meta = HandoffMeta::new(name, input.origin.clone());
    meta.branch = state.branch.clone();
    meta.base_branch = state.base_branch;
    meta.head = state.head;
    meta.status = state.status;
    meta.commits_since_base = state.commits_since_base;
    meta.session_id = session.map(str::to_string);
    meta.task = input
        .task
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string);
    meta.draft_predecessors = input.draft_predecessors.clone();
    if let Some(imp) = &input.imported {
        if let Some(t) = imp.saved_at {
            meta.saved_at = t;
        }
        meta.extra.insert(
            IMPORT_SHA256.to_string(),
            serde_json::Value::String(imp.sha256.clone()),
        );
    }
    meta.device = if input.record_device {
        device_id()
    } else {
        None
    };

    let summary_max = engine
        .map(RetrievalEngine::summary_max_chars)
        .unwrap_or(crate::types::DEFAULT_SUMMARY_MAX_CHARS);
    let mut provenance = Provenance::agent("handoff");
    if let Some(s) = session {
        provenance = provenance.with_session(s);
    }
    let mut memory = Memory::new(
        MemoryType::Handoff,
        sections::truncate_chars(&title, summary_max),
        content,
        provenance,
    );
    memory.title = Some(title.clone());
    memory.visibility = visibility;
    memory.handoff = Some(meta.clone());
    memory.predecessors = predecessors.iter().map(|p| p.id.clone()).collect();
    if let Some(imp) = &input.imported {
        if let Some(t) = imp.saved_at {
            memory.created_at = t;
        }
        memory.loaded_by_sessions = imp.loaded_by_sessions.clone();
        if let Some(r) = &imp.closed_reason {
            // Closed now, not when it was saved: gc counts
            // `keep_closed_days` from the close.
            memory.closed_at = Some(chrono::Utc::now());
            memory.closed_reason = Some(r.clone());
        }
    }
    let new_id = memory.id.clone();

    store
        .create_with_updates(&memory, &memory.predecessors, |p| {
            // Again under the lock: a predecessor with no chain yet can still
            // change visibility, and a shared file must never name a
            // personal handoff.
            check_visibility(p, visibility)?;
            if !p.successors.iter().any(|s| s == &new_id) {
                p.successors.push(new_id.clone());
            }
            Ok(())
        })
        .await?;
    usage::record_write(store, &new_id, UsageKind::Created, surface, None).await;
    if let Some(engine) = engine.filter(|e| e.embeddings_available()) {
        if input.embed_async {
            let _ = engine.spawn_ingest(memory.clone(), None);
        } else if let Err(e) = engine.embed_memory(&memory).await {
            warnings.push(format!(
                "saved, but not embedded (run `engramdb reindex --embeddings-only`): {e}"
            ));
        }
    }

    let mut learned = Vec::new();
    for item in input.learned {
        match save_learned(
            store,
            engine,
            &new_id,
            session,
            input.embed_async,
            item,
            surface,
        )
        .await
        {
            Ok((id, None)) => learned.push(id),
            Ok((id, Some(e))) => {
                warnings.push(format!(
                    "learned memory saved as {id} but not linked from the handoff: {e:#}"
                ));
                learned.push(id);
            }
            Err(e) => warnings.push(format!("a learned memory was not saved: {e:#}")),
        }
    }

    let continued: HashSet<&str> = predecessors.iter().map(|p| p.id.as_str()).collect();
    let other_open = hs
        .all
        .iter()
        .filter(|m| !continued.contains(m.id.as_str()))
        .filter(|m| hs.status(m) == HandoffStatus::Open)
        .filter(|m| m.handoff.as_ref().and_then(|h| h.branch.as_ref()) == meta.branch.as_ref())
        .map(|m| hs.summary(m))
        .collect();
    Ok(SaveResult {
        id: new_id,
        name: meta.name,
        title,
        branch: meta.branch,
        visibility: visibility.as_str(),
        predecessor_source: source,
        continues: predecessors.iter().map(|p| hs.summary(p)).collect(),
        other_open,
        learned,
        warnings,
        sync: None,
    })
}

/// `wanted` when it is free, else `wanted-2`, `-3`, …; with no `wanted`, a
/// new generated name.
pub(super) fn free_name(wanted: Option<&str>, taken: &HashSet<String>) -> String {
    match wanted {
        Some(n) if !taken.contains(n) => n.to_string(),
        Some(n) => (2..)
            .map(|k| format!("{n}-{k}"))
            .find(|c| !taken.contains(c))
            .expect("an unbounded range always finds a free name"),
        None => names::new_name(taken),
    }
}

/// A session id names files nowhere here, but it is stored and compared, so
/// it gets the same narrow shape every other session id gets.
pub(super) fn check_session_id(s: &str) -> Result<()> {
    if !crate::storage::transcripts::is_valid_session_id(s) {
        anyhow::bail!("invalid session id {s:?}");
    }
    Ok(())
}

/// A handoff continues only handoffs of its own visibility.
fn check_visibility(p: &Memory, visibility: Visibility) -> Result<()> {
    if p.visibility != visibility {
        anyhow::bail!(
            "handoff {:?} is {} and this one would be {}; a handoff continues only handoffs of its own visibility",
            name_of(p),
            p.visibility.as_str(),
            visibility.as_str()
        );
    }
    Ok(())
}

/// Plan D15, and the checks every named predecessor passes. The third value
/// holds warnings for loaded handoffs the default left out.
fn resolve_predecessors<'a>(
    hs: &'a Handoffs,
    choice: &Predecessors,
    session: Option<&str>,
    visibility: Visibility,
) -> Result<(Vec<&'a Memory>, PredecessorSource, Vec<String>)> {
    let mut out: Vec<&Memory> = Vec::new();
    let mut skipped = Vec::new();
    let source = match choice {
        Predecessors::None => PredecessorSource::None,
        Predecessors::Named(names) => {
            for n in names {
                let m = hs.resolve(n)?;
                if !out.iter().any(|o| o.id == m.id) {
                    out.push(m);
                }
            }
            if out.is_empty() {
                PredecessorSource::None
            } else {
                PredecessorSource::Named
            }
        }
        Predecessors::Default => {
            let Some(session) = session else {
                anyhow::bail!(
                    "no session is known, so the handoff this one continues cannot be chosen: name the predecessors, or say it continues none"
                );
            };
            let saved_by = |m: &&Memory| {
                m.handoff.as_ref().and_then(|h| h.session_id.as_deref()) == Some(session)
            };
            // `all` is newest first. The session's newest save of this
            // visibility; a newer one of the other visibility (an automatic
            // draft is personal; `[handoff] visibility` may be shared) is
            // skipped with a note, like a loaded one below, rather than
            // refusing the whole save. With none, the loads decide.
            let newest = hs.all.iter().find(saved_by);
            if let Some(m) = newest.filter(|m| m.visibility != visibility) {
                skipped.push(format!(
                    "this session's last handoff {:?} is {}, so this {} one does not continue it",
                    name_of(m),
                    m.visibility.as_str(),
                    visibility.as_str()
                ));
            }
            let last = hs
                .all
                .iter()
                .filter(saved_by)
                .find(|m| m.visibility == visibility);
            if let Some(last) = last {
                out.push(last);
                PredecessorSource::SessionSave
            } else {
                // Only open ones: a closed handoff loaded by name, or one
                // another session has continued since, would fork the chain.
                for m in hs
                    .all
                    .iter()
                    .filter(|m| m.loaded_by_sessions.iter().any(|s| s == session))
                    .filter(|m| hs.status(m) == HandoffStatus::Open)
                {
                    if m.visibility == visibility {
                        out.push(m);
                    } else {
                        skipped.push(format!(
                            "loaded handoff {:?} is {}, so this {} one does not continue it",
                            name_of(m),
                            m.visibility.as_str(),
                            visibility.as_str()
                        ));
                    }
                }
                if out.is_empty() {
                    PredecessorSource::None
                } else {
                    PredecessorSource::SessionLoads
                }
            }
        }
    };
    Ok((out, source, skipped))
}

/// Create one learned memory and link it from the handoff (plan D3). The
/// link goes from the handoff, because a shared memory may not name a
/// personal one. A memory that was created but not fully recorded comes
/// back with the error, so its id is still reported.
async fn save_learned(
    store: &MemoryStore,
    engine: Option<&RetrievalEngine>,
    handoff_id: &str,
    session: Option<&str>,
    embed_async: bool,
    item: LearnedInput,
    surface: Surface,
) -> Result<(String, Option<anyhow::Error>)> {
    let type_ = item.type_.unwrap_or(MemoryType::Hazard);
    let summary_max = engine
        .map(RetrievalEngine::summary_max_chars)
        .unwrap_or(crate::types::DEFAULT_SUMMARY_MAX_CHARS);
    let summary = match item.summary.as_deref().map(str::trim) {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => sections::default_title(&item.content)
            .map(|t| sections::truncate_chars(&t, summary_max))
            .unwrap_or_default(),
    };
    let mut provenance = Provenance::agent("handoff");
    if let Some(s) = session {
        provenance = provenance.with_session(s);
    }
    let created = create_memory(
        store,
        CreateParams {
            type_,
            content: item.content,
            summary,
            title: None,
            physical: vec!["/".to_string()],
            logical: vec![],
            tags: vec!["from-handoff".to_string()],
            criticality: 0.5,
            confidence: 0.8,
            details: None,
            visibility: Visibility::Shared,
            provenance,
            supersedes: vec![],
            audience: None,
            epistemic: None,
            premise: None,
            invalidated_by: vec![],
            origin_task: None,
            generality: None,
            valid_from: None,
            decay_strategy: None,
            decay_half_life: None,
            decay_ttl: None,
            decay_floor: None,
            title_strategy: TitleStrategy::None,
            embed_async,
        },
        engine,
        surface,
    )
    .await?;
    if let Some(s) = session {
        // The session it was learned in, so it can be traced without naming
        // the (personal) handoff.
        if let Err(e) = store
            .update_with(&created.id, |m| {
                if !m.source_sessions.iter().any(|x| x == s) {
                    m.source_sessions.push(s.to_string());
                }
                Ok(())
            })
            .await
        {
            return Ok((created.id, Some(e.into())));
        }
    }
    let linked = link(
        store,
        LinkParams {
            src: handoff_id.to_string(),
            kind: LinkKind::Learned,
            dst: created.id.clone(),
            dst_store: None,
            confidence: None,
            origin: LinkOrigin::Agent,
            status: None,
            note: None,
        },
        surface,
    )
    .await;
    Ok((created.id, linked.err()))
}

/// This machine's sync device id, when it has one. Never creates one: a
/// machine that does not sync has no device to name.
pub(super) fn device_id() -> Option<String> {
    let path = crate::storage::oplog::device_id_path().ok()?;
    if !path.exists() {
        return None;
    }
    crate::storage::oplog::load_or_create_device_id(&path)
        .ok()
        .map(|d| d.to_string())
}
