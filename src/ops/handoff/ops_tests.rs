//! `handoff save`, `load`, `list`, `close` and `reopen` against a real store.

use super::*;
use crate::ops::usage::Surface;
use crate::storage::InMemoryRegistry;
use crate::types::{EngramConfig, LinkKind, Visibility};
use tempfile::TempDir;

async fn store() -> (TempDir, MemoryStore) {
    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path(), &InMemoryRegistry::new())
        .await
        .unwrap();
    (dir, store)
}

fn body(what: &str) -> String {
    format!(
        "## What Was Worked On\n{what}\n\n## Open Task List\n- [x] a\n- [ ] b\n\n## Current State\n- Branch: typed by hand\n\n## Pending Items\nnext for {what}\n\n## Lessons Learned\nlesson of {what}\n"
    )
}

fn on_branch(branch: &str) -> git::GitState {
    git::GitState {
        branch: Some(branch.into()),
        ..Default::default()
    }
}

fn input(what: &str, session: Option<&str>, preds: Predecessors) -> SaveInput {
    let mut i = SaveInput::new(body(what));
    i.session_id = session.map(str::to_string);
    i.predecessors = preds;
    i.git = Some(on_branch("feat"));
    i
}

async fn save_one(store: &MemoryStore, i: SaveInput) -> SaveResult {
    save(store, None, &EngramConfig::default(), i, Surface::Cli)
        .await
        .unwrap()
}

#[tokio::test]
async fn a_save_with_no_session_must_name_its_predecessors() {
    let (_d, store) = store().await;
    let cfg = EngramConfig::default();
    let err = save(
        &store,
        None,
        &cfg,
        input("a", None, Predecessors::Default),
        Surface::Cli,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("no session"), "{err}");
    let a = save_one(&store, input("a", None, Predecessors::None)).await;
    assert!(a.continues.is_empty());
    assert_eq!(a.predecessor_source, PredecessorSource::None);
    assert_eq!(a.title, "a");
    assert_eq!(a.visibility, "personal");
    assert!(names::looks_like_name(&a.name), "{}", a.name);
    // Current State is never stored as text.
    let m = store.get(&a.id).await.unwrap();
    assert!(!m.content.contains("typed by hand"));
    assert_eq!(m.handoff.unwrap().branch.as_deref(), Some("feat"));
    // A missing required section is refused before anything is written.
    let mut bad = input("x", None, Predecessors::None);
    bad.content = "## Notes\nonly notes".into();
    assert!(save(&store, None, &cfg, bad, Surface::Cli).await.is_err());
    assert_eq!(list(&store, &ListFilter::default()).await.unwrap().len(), 1);
}

/// Plan D15: a second save in a session continues its first; a session that
/// saved nothing continues what it loaded.
#[tokio::test]
async fn the_default_predecessor_follows_the_session() {
    let (d, store) = store().await;
    let cfg = EngramConfig::default();
    let a = save_one(&store, input("a", Some("s1"), Predecessors::Default)).await;
    assert_eq!(a.predecessor_source, PredecessorSource::None);
    let b = save_one(&store, input("b", Some("s1"), Predecessors::Default)).await;
    assert_eq!(b.predecessor_source, PredecessorSource::SessionSave);
    assert_eq!(b.continues[0].id, a.id);
    let stored_a = store.get(&a.id).await.unwrap();
    assert_eq!(stored_a.successors, vec![b.id.clone()]);

    let listed = list(&store, &ListFilter::default()).await.unwrap();
    let status_of = |id: &str| listed.iter().find(|h| h.id == id).unwrap().status;
    assert_eq!(status_of(&a.id), "continued");
    assert_eq!(status_of(&b.id), "open");
    assert_eq!(listed[0].id, b.id, "newest first");
    assert_eq!(listed[0].open_tasks, 1);

    // Session s2 loads b by name, then saves: it continues b.
    let q = LoadQuery {
        target: Some(b.name.clone()),
        session_id: Some("s2".into()),
        git_dir: Some(d.path().to_path_buf()),
        ..Default::default()
    };
    let loaded = load(&store, &cfg, &q, Surface::Cli).await.unwrap();
    let lh = loaded.loaded.unwrap();
    assert!(lh.recorded);
    assert!(lh.content.contains("## Current State\n- Branch: feat"));
    assert_eq!(
        store.get(&b.id).await.unwrap().loaded_by_sessions,
        vec!["s2".to_string()]
    );
    let c = save_one(&store, input("c", Some("s2"), Predecessors::Default)).await;
    assert_eq!(c.predecessor_source, PredecessorSource::SessionLoads);
    assert_eq!(c.continues[0].id, b.id);
    // A second load by the same session records nothing new.
    load(&store, &cfg, &q, Surface::Cli).await.unwrap();
    assert_eq!(store.get(&b.id).await.unwrap().loaded_by_sessions.len(), 1);
    assert!(marker_health(&store).await.unwrap().is_clean());
}

#[tokio::test]
async fn a_predecessor_must_share_the_visibility_and_exist() {
    let (_d, store) = store().await;
    let cfg = EngramConfig::default();
    let a = save_one(&store, input("a", None, Predecessors::None)).await;
    let mut shared = input("b", None, Predecessors::Named(vec![a.name.clone()]));
    shared.visibility = Some(Visibility::Shared);
    let err = save(&store, None, &cfg, shared, Surface::Cli)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("visibility"), "{err}");
    let missing = input("b", None, Predecessors::Named(vec!["no-such-name".into()]));
    assert!(save(&store, None, &cfg, missing, Surface::Cli)
        .await
        .is_err());
    assert_eq!(list(&store, &ListFilter::default()).await.unwrap().len(), 1);
    assert!(store.get(&a.id).await.unwrap().successors.is_empty());
    // By id prefix works too.
    let ok = input("b", None, Predecessors::Named(vec![a.id[..8].to_string()]));
    assert_eq!(save_one(&store, ok).await.continues[0].id, a.id);
}

#[tokio::test]
async fn load_picks_the_branch_then_falls_back_to_the_project() {
    let (d, store) = store().await;
    let cfg = EngramConfig::default();
    let q = |branch: &str| LoadQuery {
        branch: Some(branch.into()),
        git_dir: Some(d.path().to_path_buf()),
        ..Default::default()
    };
    assert!(load(&store, &cfg, &q("feat"), Surface::Cli)
        .await
        .unwrap()
        .loaded
        .is_none());
    let a = save_one(&store, input("a", None, Predecessors::None)).await;
    let r = load(&store, &cfg, &q("feat"), Surface::Cli).await.unwrap();
    assert_eq!(r.loaded.as_ref().unwrap().summary.id, a.id);
    assert!(!r.fallback);
    assert!(!r.loaded.unwrap().recorded, "no session, nothing recorded");
    let r = load(&store, &cfg, &q("other"), Surface::Cli).await.unwrap();
    assert!(r.fallback);
    assert_eq!(r.loaded.unwrap().summary.id, a.id);
    // Two open on the branch: listed, none loaded.
    let b = save_one(&store, input("b", None, Predecessors::None)).await;
    let r = load(&store, &cfg, &q("feat"), Surface::Cli).await.unwrap();
    assert!(r.loaded.is_none());
    assert_eq!(r.candidates.len(), 2);
    assert_eq!(r.candidates[0].id, b.id);
    // An unknown name fails and names close matches.
    let mut q2 = q("feat");
    q2.target = Some(a.name.split('-').next().unwrap().to_string() + "-x-y");
    let err = load(&store, &cfg, &q2, Surface::Cli).await.unwrap_err();
    assert!(err.to_string().contains("no handoff"), "{err}");
    let filtered = list(
        &store,
        &ListFilter {
            branch: Some("other".into()),
            open_only: false,
        },
    )
    .await
    .unwrap();
    assert!(filtered.is_empty());
}

#[tokio::test]
async fn the_load_reports_drift_and_ancestry() {
    let (d, store) = store().await;
    let cfg = EngramConfig::default();
    let a = save_one(&store, input("a", None, Predecessors::None)).await;
    let mut i = input("b", None, Predecessors::Named(vec![a.id.clone()]));
    i.content
        .push_str("\n## Important Files\n- `src/gone.rs` - the parser\n- `here.txt`\n");
    let b = save_one(&store, i).await;
    std::fs::write(d.path().join("here.txt"), "x").unwrap();
    let q = LoadQuery {
        target: Some(b.id.clone()),
        branch: Some("main".into()),
        ancestry: 3,
        git_dir: Some(d.path().to_path_buf()),
        ..Default::default()
    };
    let r = load(&store, &cfg, &q, Surface::Cli).await.unwrap();
    let h = r.loaded.unwrap();
    assert_eq!(
        h.drift,
        vec!["Important Files no longer there: src/gone.rs"]
    );
    assert_eq!(h.ancestry.len(), 1);
    assert_eq!(h.ancestry[0].id, a.id);
    assert_eq!(h.ancestry[0].pending_items.as_deref(), Some("next for a"));
    assert_eq!(
        h.ancestry[0].lessons_learned.as_deref(),
        Some("lesson of a")
    );
}

#[tokio::test]
async fn close_and_reopen_change_only_the_status() {
    let (_d, store) = store().await;
    let cfg = EngramConfig::default();
    let a = save_one(&store, input("a", None, Predecessors::None)).await;
    assert!(close(&store, &cfg, &a.name, "done", false).await.is_err());
    let r = close(&store, &cfg, &a.name, "merged", false).await.unwrap();
    assert!(r.changed);
    assert_eq!(r.handoff.status, "closed");
    assert_eq!(r.handoff.closed_reason.as_deref(), Some("merged"));
    let r = close(&store, &cfg, &a.name, "merged", false).await.unwrap();
    assert!(!r.changed);
    let open = ListFilter {
        open_only: true,
        ..Default::default()
    };
    assert!(list(&store, &open).await.unwrap().is_empty());
    let r = reopen(&store, &a.id[..8]).await.unwrap();
    assert!(r.changed);
    assert_eq!(r.handoff.status, "open");
    assert!(r.handoff.closed_at.is_none());
    assert!(!reopen(&store, &a.id).await.unwrap().changed);
}

/// Plan D3: each learned fact is a normal memory, linked from the handoff.
#[tokio::test]
async fn learned_facts_become_linked_memories() {
    let (_d, store) = store().await;
    let mut i = input("a", Some("s1"), Predecessors::Default);
    i.learned = vec![LearnedInput {
        content: "The build needs protoc".into(),
        summary: None,
        type_: None,
    }];
    let a = save_one(&store, i).await;
    assert_eq!(a.learned.len(), 1, "{:?}", a.warnings);
    let fact = store.get(&a.learned[0]).await.unwrap();
    assert_eq!(fact.type_, MemoryType::Hazard);
    assert_eq!(fact.summary, "The build needs protoc");
    assert_eq!(fact.tags, vec!["from-handoff".to_string()]);
    assert_eq!(fact.visibility, Visibility::Shared);
    assert_eq!(fact.source_sessions, vec!["s1".to_string()]);
    let h = store.get(&a.id).await.unwrap();
    assert!(h
        .links
        .iter()
        .any(|l| l.kind == LinkKind::Learned && l.to == fact.id));
    // The shared fact names nothing personal.
    assert!(fact.links.is_empty());
}

/// The session-load default takes only open handoffs of the save's own
/// visibility: a closed or continued one would fork the chain, and one of
/// the other visibility is skipped with a warning rather than failing.
#[tokio::test]
async fn the_session_loads_default_takes_only_open_handoffs_of_its_visibility() {
    let (d, store) = store().await;
    let cfg = EngramConfig::default();
    let closed = save_one(&store, input("closed", Some("s0"), Predecessors::None)).await;
    close(&store, &cfg, &closed.id, "finished", false)
        .await
        .unwrap();
    let continued = save_one(&store, input("cont", Some("s0"), Predecessors::None)).await;
    save_one(
        &store,
        input(
            "next",
            Some("s0"),
            Predecessors::Named(vec![continued.id.clone()]),
        ),
    )
    .await;
    let mut shared = input("shared", Some("s0"), Predecessors::None);
    shared.visibility = Some(Visibility::Shared);
    let shared = save_one(&store, shared).await;
    let open = save_one(&store, input("open", Some("s0"), Predecessors::None)).await;

    for id in [&closed.id, &continued.id, &shared.id, &open.id] {
        let q = LoadQuery {
            target: Some(id.clone()),
            session_id: Some("s9".into()),
            git_dir: Some(d.path().to_path_buf()),
            ..Default::default()
        };
        load(&store, &cfg, &q, Surface::Cli).await.unwrap();
    }
    let r = save_one(&store, input("mine", Some("s9"), Predecessors::Default)).await;
    assert_eq!(r.predecessor_source, PredecessorSource::SessionLoads);
    let ids: Vec<&str> = r.continues.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, vec![open.id.as_str()]);
    assert!(
        r.warnings.iter().any(|w| w.contains("shared")),
        "{:?}",
        r.warnings
    );

    // A session id with a path in it is refused on save and on load.
    let err = save(
        &store,
        None,
        &cfg,
        input("bad", Some("../x"), Predecessors::None),
        Surface::Cli,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("invalid session id"), "{err}");
    let q = LoadQuery {
        target: Some(open.id.clone()),
        session_id: Some("a/b".into()),
        ..Default::default()
    };
    assert!(load(&store, &cfg, &q, Surface::Cli).await.is_err());
}

#[tokio::test]
async fn the_digest_shows_the_open_handoffs_of_the_branch() {
    let (_d, store) = store().await;
    let cfg = EngramConfig::default();
    let now = chrono::Utc::now();
    assert_eq!(
        digest(
            &store,
            &cfg.handoff,
            DigestScope::Branch(Some("feat")),
            800,
            now
        )
        .await
        .unwrap(),
        None
    );
    let a = save_one(&store, input("parser", Some("s-1"), Predecessors::None)).await;
    let mut other = input("docs", Some("s-2"), Predecessors::None);
    other.git = Some(on_branch("main"));
    let b = save_one(&store, other).await;

    let d = digest(
        &store,
        &cfg.handoff,
        DigestScope::Branch(Some("feat")),
        800,
        now,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(d.ids, vec![a.id.clone()]);
    assert!(d.text.contains(&a.name), "{}", d.text);
    assert!(d.text.contains("Open Task List: [ ] b"), "{}", d.text);
    assert!(d.text.contains("lesson of parser"), "{}", d.text);
    assert!(d.text.ends_with(LOAD_HINT));
    assert!(d.text.chars().count() <= cfg.handoff.digest_chars);

    // A continued handoff is not shown: its successor is.
    let c = save_one(
        &store,
        input(
            "parser 2",
            Some("s-3"),
            Predecessors::Named(vec![a.id.clone()]),
        ),
    )
    .await;
    let d = digest(
        &store,
        &cfg.handoff,
        DigestScope::Branch(Some("feat")),
        800,
        now,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(d.ids, vec![c.id.clone()]);

    // No open handoff on the branch: the project's newest, with its branch.
    let d = digest(
        &store,
        &cfg.handoff,
        DigestScope::Branch(Some("other")),
        800,
        now,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(d.ids.len(), 1);
    assert!(d.text.contains("saved on branch"), "{}", d.text);

    // A carry-over names its own handoffs, whatever the branch.
    let carried = vec![b.id.clone()];
    let d = digest(
        &store,
        &cfg.handoff,
        DigestScope::Carried(&carried, Some("feat")),
        800,
        now,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(d.ids, carried);

    // Older than max_age_days: not shown (but a carry-over still is).
    let later = now + chrono::Duration::days(cfg.handoff.max_age_days as i64 + 1);
    assert_eq!(
        digest(
            &store,
            &cfg.handoff,
            DigestScope::Branch(Some("feat")),
            800,
            later
        )
        .await
        .unwrap(),
        None
    );
}

#[tokio::test]
async fn a_session_carries_what_it_saved_else_what_it_loaded() {
    let (_d, store) = store().await;
    let cfg = EngramConfig::default();
    assert!(session_handoffs(&store, "s-1").await.unwrap().is_empty());
    let a = save_one(&store, input("parser", Some("s-1"), Predecessors::None)).await;
    let q = LoadQuery {
        target: Some(a.id.clone()),
        session_id: Some("s-2".into()),
        no_git: true,
        ..Default::default()
    };
    load(&store, &cfg, &q, Surface::Cli).await.unwrap();
    assert_eq!(
        session_handoffs(&store, "s-1").await.unwrap(),
        vec![a.id.clone()]
    );
    assert_eq!(session_handoffs(&store, "s-2").await.unwrap(), vec![a.id]);
}

/// Plan D10: a session that ended without a handoff gets a draft from its
/// transcript copy; the draft continues nothing, and a save that continues
/// the draft also continues what the session had loaded.
#[tokio::test]
async fn a_session_that_ended_without_a_handoff_gets_a_draft() {
    let dir = TempDir::new().unwrap();
    let registry = InMemoryRegistry::new();
    let store = MemoryStore::init(dir.path(), &registry).await.unwrap();
    let cfg = EngramConfig::default();
    let a = save_one(&store, input("the parser", Some("s-0"), Predecessors::None)).await;
    let q = LoadQuery {
        target: Some(a.name.clone()),
        session_id: Some("s-1".into()),
        no_git: true,
        ..Default::default()
    };
    load(&store, &cfg, &q, Surface::Cli).await.unwrap();

    // Nothing pending: nothing built.
    let now = chrono::Utc::now();
    let r = build_drafts(&store, None, &cfg, &registry, now)
        .await
        .unwrap();
    assert!(r.built.is_empty() && r.settled == 0);

    // The session s-1 ended without a save; its transcript copy is here.
    let root = store.project_dir.clone();
    let scope = crate::ops::harvest::session_scope(&root, &registry)
        .await
        .unwrap();
    let path = dir.path().join("s-1.jsonl");
    let lines = [
        serde_json::json!({
            "type": "user", "cwd": root.to_string_lossy(), "gitBranch": "feat",
            "timestamp": "2026-08-01T10:00:00Z",
            "message": {"role": "user", "content": "finish the lexer"},
        }),
        serde_json::json!({
            "type": "assistant", "timestamp": "2026-08-01T10:01:00Z",
            "message": {"role": "assistant", "content": [
                {"type": "text", "text": "the lexer half done, tests red"},
                {"type": "tool_use", "id": "t1", "name": "Edit", "input": {"file_path": "src/lexer.rs"}},
                {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "cargo test"}},
            ]},
        }),
        serde_json::json!({
            "type": "user", "timestamp": "2026-08-01T10:02:00Z",
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "is_error": false, "content": "ok"},
                {"type": "tool_result", "tool_use_id": "t2", "is_error": true, "content": "1 failed"},
            ]},
        }),
    ];
    let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
    std::fs::write(&path, text).unwrap();
    let archive = crate::storage::transcript_archive::archive_transcript(
        &scope.root_project_id,
        "s-1",
        &path,
    )
    .unwrap();
    crate::storage::harvest_state::set_archive(&scope.root_dir, "s-1", archive).unwrap();
    crate::storage::handoff_state::record_ended_without_handoff(&root, "s-1").unwrap();
    assert!(drafts_pending(&store, &cfg));

    let r = build_drafts(&store, None, &cfg, &registry, now)
        .await
        .unwrap();
    assert_eq!(r.built.len(), 1, "{r:?}");
    assert!(!drafts_pending(&store, &cfg), "settled once built");
    let hs = Handoffs::read(&store).await.unwrap();
    let draft = hs.resolve(&r.built[0]).unwrap();
    let meta = draft.handoff.as_ref().unwrap();
    assert_eq!(meta.origin, crate::types::HandoffMeta::ORIGIN_AUTO);
    assert_eq!(meta.session_id.as_deref(), Some("s-1"));
    assert_eq!(meta.branch.as_deref(), Some("feat"));
    assert_eq!(meta.draft_predecessors, vec![a.id.clone()]);
    assert!(draft.predecessors.is_empty(), "a draft continues nothing");
    assert!(
        draft.content.contains("finish the lexer"),
        "{}",
        draft.content
    );
    assert!(draft.content.contains("src/lexer.rs"), "{}", draft.content);
    assert!(
        draft.content.contains("`cargo test` failed"),
        "{}",
        draft.content
    );
    assert_eq!(hs.status(hs.resolve(&a.name).unwrap()), HandoffStatus::Open);

    // A later session loads the draft and saves: it continues both.
    let q = LoadQuery {
        target: Some(r.built[0].clone()),
        session_id: Some("s-2".into()),
        no_git: true,
        ..Default::default()
    };
    load(&store, &cfg, &q, Surface::Cli).await.unwrap();
    let next = save_one(
        &store,
        input("the lexer", Some("s-2"), Predecessors::Default),
    )
    .await;
    let mut continued: Vec<String> = next.continues.iter().map(|c| c.name.clone()).collect();
    continued.sort();
    let mut expected = vec![a.name.clone(), r.built[0].clone()];
    expected.sort();
    assert_eq!(continued, expected);

    // Disabled: nothing is pending.
    crate::storage::handoff_state::record_ended_without_handoff(&root, "s-3").unwrap();
    let mut off = cfg.clone();
    off.handoff.auto_draft = false;
    assert!(!drafts_pending(&store, &off));
}
