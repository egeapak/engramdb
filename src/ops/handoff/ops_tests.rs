//! `handoff save`, `load`, `list`, `close` and `reopen` against a real store.

use super::*;
use crate::ops::usage::Surface;
use crate::storage::{InMemoryRegistry, RegistryBackend as _};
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

const PLUGIN_FILE: &str = "---\nsaved-by-session: 11111111-2222-3333-4444-555555555555\nloaded-by-sessions:\n  - 66666666-7777-8888-9999-000000000000\n---\n# Session Handoff\n\n## What Was Worked On\nThe parser.\n\n## Lessons Learned\nNone\n\n## Open Task List\n- [ ] write tests\n\n## In Progress\nNone\n\n## Current State\n- **Branch**: feat/parser\n- **HEAD**: 0123456789abcdef0123456789abcdef01234567\n- **Saved at**: 2026-11-30T10:00:00Z\n\n## Pending Items\nNone\n";

/// Plan D17: the plugin's files become handoffs once; a second run adds
/// nothing, archived files come in closed, names and sessions are kept.
#[tokio::test]
async fn import_brings_plugin_files_in_once() {
    let (_d, store) = store().await;
    let cfg = EngramConfig::default();
    let src = TempDir::new().unwrap();
    let dir = src.path().join(".claude/handoffs");
    std::fs::create_dir_all(dir.join("archive")).unwrap();
    std::fs::write(dir.join("fuzzy-sleeping-peach.md"), PLUGIN_FILE).unwrap();
    std::fs::write(
        dir.join("archive/old-notes.md"),
        "## What Was Worked On\nOld work.\n",
    )
    .unwrap();
    std::fs::write(dir.join("notes.txt"), "ignored").unwrap();
    std::fs::write(
        src.path().join(".claude/handoff.md"),
        "## What Was Worked On\nLegacy.\n",
    )
    .unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink("/etc/hostname", dir.join("link.md")).unwrap();

    let dry = import(&store, None, &cfg, src.path(), true).await.unwrap();
    assert_eq!(dry.imported.len(), 3, "{dry:?}");
    assert!(list(&store, &ListFilter::default())
        .await
        .unwrap()
        .is_empty());

    let r = import(&store, None, &cfg, src.path(), false).await.unwrap();
    assert_eq!(r.imported.len(), 3, "{r:?}");
    #[cfg(unix)]
    assert!(
        r.skipped.iter().any(|s| s.path.ends_with("link.md")),
        "{r:?}"
    );
    let all = list(&store, &ListFilter::default()).await.unwrap();
    let peach = all
        .iter()
        .find(|h| h.name == "fuzzy-sleeping-peach")
        .unwrap();
    assert_eq!(peach.origin.as_deref(), Some("import"));
    assert_eq!(peach.branch.as_deref(), Some("feat/parser"));
    assert_eq!(peach.status, "open");
    assert_eq!(peach.saved_at.to_rfc3339(), "2026-11-30T10:00:00+00:00");
    assert_eq!(
        peach.session_id.as_deref(),
        Some("11111111-2222-3333-4444-555555555555")
    );
    let m = store.get(&peach.id).await.unwrap();
    assert_eq!(
        m.loaded_by_sessions,
        ["66666666-7777-8888-9999-000000000000"]
    );
    assert!(m.content.contains("- [ ] write tests"));
    let archived = all.iter().find(|h| h.title == "Old work.").unwrap().clone();
    // Closed at import, so gc keeps it `keep_closed_days` from now.
    assert!(chrono::Utc::now() - archived.closed_at.unwrap() < chrono::Duration::minutes(5));
    assert_eq!(archived.status, "closed");
    assert_eq!(archived.closed_reason.as_deref(), Some("archived"));
    assert!(all
        .iter()
        .any(|h| h.title == "Legacy." && h.status == "open"));

    let again = import(&store, None, &cfg, src.path(), false).await.unwrap();
    assert!(again.imported.is_empty(), "{again:?}");
    assert_eq!(again.already, 3);

    // The plugin rewrites the frontmatter on each load: not a new file.
    std::fs::write(
        dir.join("fuzzy-sleeping-peach.md"),
        PLUGIN_FILE.replace(
            "  - 66666666-7777-8888-9999-000000000000\n",
            "  - 66666666-7777-8888-9999-000000000000\n  - 77777777-7777-8888-9999-000000000000\n",
        ),
    )
    .unwrap();
    // A handoff gc deleted stays imported.
    store.delete(&archived.id).await.unwrap();
    let again = import(&store, None, &cfg, src.path(), false).await.unwrap();
    assert!(again.imported.is_empty(), "{again:?}");
    assert_eq!(again.already, 3);
    assert_eq!(list(&store, &ListFilter::default()).await.unwrap().len(), 2);

    // A changed file is a new handoff; its taken name gets a number.
    std::fs::write(
        dir.join("fuzzy-sleeping-peach.md"),
        PLUGIN_FILE.replace("The parser.", "The parser, again."),
    )
    .unwrap();
    let dry = import(&store, None, &cfg, src.path(), true).await.unwrap();
    assert_eq!(dry.imported[0].name, "fuzzy-sleeping-peach-2");
    let third = import(&store, None, &cfg, src.path(), false).await.unwrap();
    assert_eq!(third.imported.len(), 1);
    assert_eq!(third.imported[0].name, "fuzzy-sleeping-peach-2");
}

fn git_in(dir: &std::path::Path, args: &[&str]) -> String {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .output()
        .unwrap();
    assert!(out.status.success(), "git {args:?}: {out:?}");
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

/// Each tidy signal on a real repository, and `--apply` closing with the
/// suggested reason.
#[tokio::test]
async fn tidy_finds_finished_merged_gone_and_superseded_handoffs() {
    let (d, store) = store().await;
    let cfg = EngramConfig::default();
    let repo = d.path();
    git_in(repo, &["init", "-q", "-b", "main"]);
    git_in(repo, &["commit", "-q", "--allow-empty", "-m", "base"]);
    git_in(repo, &["checkout", "-q", "-b", "feat/done"]);
    git_in(repo, &["commit", "-q", "--allow-empty", "-m", "work"]);
    let merged_head = git_in(repo, &["rev-parse", "HEAD"]);
    git_in(repo, &["checkout", "-q", "main"]);
    git_in(repo, &["merge", "-q", "--ff-only", "feat/done"]);
    // Merged, then deleted: the usual end of a pull request.
    git_in(repo, &["checkout", "-q", "-b", "feat/shipped"]);
    git_in(repo, &["commit", "-q", "--allow-empty", "-m", "shipped"]);
    let shipped_head = git_in(repo, &["rev-parse", "HEAD"]);
    git_in(repo, &["checkout", "-q", "main"]);
    git_in(repo, &["merge", "-q", "--ff-only", "feat/shipped"]);
    git_in(repo, &["branch", "-q", "-d", "feat/shipped"]);
    let main_head = git_in(repo, &["rev-parse", "HEAD"]);

    let state = |branch: &str, head: Option<&str>| git::GitState {
        branch: Some(branch.into()),
        head: head.map(str::to_string),
        commits_since_base: Some(1),
        ..Default::default()
    };
    let mut merged = input("merged work", None, Predecessors::None);
    merged.git = Some(state("feat/done", Some(&merged_head)));
    let merged = save_one(&store, merged).await;
    let mut shipped = input("shipped work", None, Predecessors::None);
    shipped.git = Some(state("feat/shipped", Some(&shipped_head)));
    let shipped = save_one(&store, shipped).await;
    // Saved before the branch had a commit of its own, count unknown: its
    // HEAD is the base's tip, which is no sign of a merge.
    git_in(repo, &["branch", "feat/new"]);
    let mut fresh = input("fresh branch", None, Predecessors::None);
    fresh.git = Some(git::GitState {
        branch: Some("feat/new".into()),
        head: Some(main_head.clone()),
        commits_since_base: None,
        ..Default::default()
    });
    let fresh = save_one(&store, fresh).await;
    let mut gone = input("gone work", None, Predecessors::None);
    gone.git = Some(state("feat/deleted", None));
    let gone = save_one(&store, gone).await;
    let mut finished_input = input("finished work", None, Predecessors::None);
    finished_input.content = "## What Was Worked On\nfinished work\n\n## Key Decisions\n- Keep the parser small\n\n## Lessons Learned\nNone\n\n## Open Task List\n- [x] a\n\n## In Progress\nNone\n\n## Pending Items\nNone\n".into();
    finished_input.git = Some(state("main", None));
    let finished = save_one(&store, finished_input).await;
    let mut old = input("old main work", None, Predecessors::None);
    old.git = Some(state("feat/x", None));
    let old = save_one(&store, old).await;
    git_in(repo, &["branch", "feat/x"]);
    let mut newer = input("new main work", None, Predecessors::None);
    newer.git = Some(state("feat/x", None));
    let newer = save_one(&store, newer).await;

    let report = tidy(&store, Some(repo), chrono::Utc::now()).await.unwrap();
    assert_eq!(report.checked, 7);
    let signals = |id: &str| -> Vec<&str> {
        report
            .candidates
            .iter()
            .find(|c| c.handoff.id == id)
            .map(|c| c.signals.iter().map(|s| s.name).collect())
            .unwrap_or_default()
    };
    assert_eq!(signals(&merged.id), ["merged"]);
    assert_eq!(signals(&gone.id), ["branch-gone"]);
    assert_eq!(signals(&shipped.id), ["merged", "branch-gone"]);
    assert!(signals(&fresh.id).is_empty());
    let suggested = report
        .candidates
        .iter()
        .find(|c| c.handoff.id == shipped.id)
        .unwrap()
        .suggested_reason;
    assert_eq!(suggested, "merged");
    assert_eq!(signals(&finished.id), ["finished"]);
    assert_eq!(signals(&old.id), ["superseded"]);
    assert!(signals(&newer.id).is_empty());
    let f = report
        .candidates
        .iter()
        .find(|c| c.handoff.id == finished.id)
        .unwrap();
    assert_eq!(f.learnable[0].text, "Keep the parser small");

    // No checkout: only the signals that need no git.
    let no_git = tidy(&store, None, chrono::Utc::now()).await.unwrap();
    assert!(no_git.git_note.is_some());
    let mut ids: Vec<&str> = no_git
        .candidates
        .iter()
        .map(|c| c.handoff.id.as_str())
        .collect();
    ids.sort();
    let mut want = vec![finished.id.as_str(), old.id.as_str()];
    want.sort();
    assert_eq!(ids, want);

    let closed = tidy_apply(
        &store,
        &cfg,
        Some(repo),
        &[merged.name.clone(), "no-such-handoff".into()],
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        closed[0]
            .1
            .as_ref()
            .unwrap()
            .handoff
            .closed_reason
            .as_deref(),
        Some("merged")
    );
    assert!(closed[1].1.is_err());
    // Only open handoffs: a second apply leaves the closed one's reason.
    let again = tidy_apply(
        &store,
        &cfg,
        Some(repo),
        std::slice::from_ref(&merged.name),
        Some("abandoned"),
    )
    .await
    .unwrap();
    assert!(again[0].1.is_err());
    let m = store.get(&merged.id).await.unwrap();
    assert_eq!(m.closed_reason.as_deref(), Some("merged"));
}

/// `list --all-projects` reads every registered root project read-only and
/// marks a handoff older than `max_age_days` stale.
#[tokio::test]
async fn all_projects_lists_each_store_with_flags() {
    let registry = InMemoryRegistry::new();
    let a_dir = TempDir::new().unwrap();
    let a = MemoryStore::init(a_dir.path(), &registry).await.unwrap();
    let empty_dir = TempDir::new().unwrap();
    MemoryStore::init(empty_dir.path(), &registry)
        .await
        .unwrap();
    // A linked sub-project keeps its own store and handoffs.
    let sub_dir = TempDir::new().unwrap();
    let sub = MemoryStore::init(sub_dir.path(), &registry).await.unwrap();
    let mut reg = registry.load().await.unwrap();
    let sub_id = sub.project_id.clone();
    let parent_id = a.project_id.clone();
    for e in reg.projects.iter_mut().filter(|e| e.project_id == sub_id) {
        e.parent_project_id = Some(parent_id.clone());
    }
    registry.save(&reg).await.unwrap();
    save_one(&sub, input("sub work", None, Predecessors::None)).await;
    let mut old = input("old", None, Predecessors::None);
    old.imported = Some(Imported {
        name: None,
        saved_at: Some(chrono::Utc::now() - chrono::Duration::days(90)),
        loaded_by_sessions: Vec::new(),
        closed_reason: None,
        sha256: "x".into(),
    });
    let old = save_one(&a, old).await;
    let fresh = save_one(&a, input("fresh", None, Predecessors::None)).await;

    let list = list_all_projects(&registry, &ListFilter::default(), chrono::Utc::now())
        .await
        .unwrap();
    assert_eq!(
        list.len(),
        2,
        "a project with no handoff is left out: {list:?}"
    );
    assert!(list.iter().any(|p| p.project_id == sub_id));
    let list: Vec<_> = list
        .into_iter()
        .filter(|p| p.project_id == parent_id)
        .collect();
    assert!(list[0].error.is_none());
    let flags = |id: &str| {
        list[0]
            .handoffs
            .iter()
            .find(|h| h.summary.id == id)
            .unwrap()
            .flags
            .clone()
    };
    assert_eq!(flags(&old.id), ["stale", "superseded"]);
    assert!(flags(&fresh.id).is_empty());
}

/// A fallback load (another branch's handoff) is shown but not recorded, so
/// it never becomes the session's default predecessor.
#[tokio::test]
async fn a_fallback_load_records_nothing() {
    let (d, store) = store().await;
    let cfg = EngramConfig::default();
    let a = save_one(&store, input("a", None, Predecessors::None)).await;
    let q = LoadQuery {
        branch: Some("other".into()),
        session_id: Some("s-fallback".into()),
        git_dir: Some(d.path().to_path_buf()),
        ..Default::default()
    };
    let r = load(&store, &cfg, &q, Surface::Cli).await.unwrap();
    assert!(r.fallback);
    assert!(!r.loaded.unwrap().recorded);
    assert!(store
        .get(&a.id)
        .await
        .unwrap()
        .loaded_by_sessions
        .is_empty());
    // Named by the caller, the same load is recorded.
    let named = LoadQuery {
        target: Some(a.name.clone()),
        ..q
    };
    let r = load(&store, &cfg, &named, Surface::Cli).await.unwrap();
    assert!(r.loaded.unwrap().recorded);
}

/// `update` keeps a handoff's save rules: required sections and the line
/// limit, Current State stripped, and no `supersedes`.
#[tokio::test]
async fn update_keeps_the_handoff_rules() {
    let (_d, store) = store().await;
    let a = save_one(&store, input("a", None, Predecessors::None)).await;
    let upd = |content: Option<&str>, supersedes: Option<Vec<String>>| {
        let mut p = crate::ops::update::tests::empty_update_params();
        p.content = content.map(str::to_string);
        p.supersedes = supersedes;
        p
    };
    let err = crate::ops::update_memory(
        &store,
        &a.id,
        upd(Some("## Notes\nonly"), None),
        None,
        Surface::Cli,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("must fill"), "{err}");
    crate::ops::update_memory(
        &store,
        &a.id,
        upd(Some(&body("edited")), None),
        None,
        Surface::Cli,
    )
    .await
    .unwrap();
    let m = store.get(&a.id).await.unwrap();
    assert!(m.content.contains("edited"));
    assert!(
        !m.content.contains("typed by hand"),
        "Current State stripped"
    );
    let b = save_one(&store, input("b", None, Predecessors::None)).await;
    assert!(crate::ops::update_memory(
        &store,
        &a.id,
        upd(None, Some(vec![b.id.clone()])),
        None,
        Surface::Cli
    )
    .await
    .is_err());
    // Nor does another memory supersede a handoff.
    let mut other = Memory::new(
        crate::types::MemoryType::Decision,
        "s",
        "a decision",
        crate::types::Provenance::human(),
    );
    other.id = "dec-1".into();
    store.create(&other).await.unwrap();
    let err = crate::ops::update_memory(
        &store,
        "dec-1",
        upd(None, Some(vec![a.id.clone()])),
        None,
        Surface::Cli,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("is a handoff"), "{err}");
    // Nor through `link`, in either direction.
    for (src, dst) in [("dec-1", a.id.as_str()), (a.id.as_str(), "dec-1")] {
        let err = crate::ops::links::link(
            &store,
            crate::ops::links::LinkParams {
                src: src.into(),
                kind: LinkKind::Supersedes,
                dst: dst.into(),
                dst_store: None,
                confidence: None,
                origin: crate::types::LinkOrigin::Human,
                status: None,
                note: None,
            },
            Surface::Cli,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("is a handoff"), "{err}");
    }
    assert!(store.get(&a.id).await.unwrap().invalidated_at.is_none());
}

/// `doctor --fix` never adds a marker across visibilities: a shared file
/// must not name a personal handoff.
#[tokio::test]
async fn marker_repair_skips_a_pair_of_different_visibility() {
    let (_d, store) = store().await;
    let p = save_one(&store, input("p", None, Predecessors::None)).await;
    let s = save_one(
        &store,
        input("s", None, Predecessors::Named(vec![p.name.clone()])),
    )
    .await;
    // Lose the marker, then make the predecessor shared behind the rules'
    // back (a crash between the two writes, then a hand edit).
    store
        .update_with(&p.id, |m| {
            m.successors.clear();
            m.visibility = Visibility::Shared;
            Ok(())
        })
        .await
        .unwrap();
    let health = repair_markers(&store).await.unwrap();
    assert_eq!(health.missing.len(), 1);
    assert!(!store.get(&p.id).await.unwrap().successors.contains(&s.id));
}

/// The session's own last save of the other visibility (an automatic draft
/// is personal) is skipped with a warning, never a refused save.
#[tokio::test]
async fn a_last_save_of_the_other_visibility_is_skipped() {
    let (_d, store) = store().await;
    let personal = save_one(&store, input("draft", Some("s1"), Predecessors::None)).await;
    let mut shared = input("shared", Some("s1"), Predecessors::Default);
    shared.visibility = Some(Visibility::Shared);
    let r = save_one(&store, shared).await;
    assert_eq!(r.predecessor_source, PredecessorSource::None);
    assert!(r.continues.is_empty());
    assert!(
        r.warnings.iter().any(|w| w.contains("personal")),
        "{:?}",
        r.warnings
    );
    assert!(store.get(&personal.id).await.unwrap().successors.is_empty());
}

/// A load without a name leaves out open drafts older than `max_age_days`
/// that nobody loaded; one still loads by name.
#[tokio::test]
async fn a_load_leaves_out_stale_drafts() {
    let (d, store) = store().await;
    let cfg = EngramConfig::default();
    let mut ids = Vec::new();
    for what in ["d1", "d2"] {
        let r = save_one(&store, input(what, None, Predecessors::None)).await;
        store
            .update_with(&r.id, |m| {
                m.created_at = chrono::Utc::now() - chrono::Duration::days(60);
                m.handoff.as_mut().unwrap().origin = crate::types::HandoffMeta::ORIGIN_AUTO.into();
                Ok(())
            })
            .await
            .unwrap();
        ids.push(r.id);
    }
    let q = LoadQuery {
        branch: Some("feat".into()),
        no_git: true,
        git_dir: Some(d.path().to_path_buf()),
        ..Default::default()
    };
    let r = load(&store, &cfg, &q, Surface::Cli).await.unwrap();
    assert!(r.loaded.is_none() && r.candidates.is_empty(), "{r:?}");
    let fresh = save_one(&store, input("fresh", None, Predecessors::None)).await;
    let r = load(&store, &cfg, &q, Surface::Cli).await.unwrap();
    assert_eq!(r.loaded.unwrap().summary.id, fresh.id);
    let by_name = LoadQuery {
        target: Some(ids[0].clone()),
        ..q
    };
    assert!(load(&store, &cfg, &by_name, Surface::Cli)
        .await
        .unwrap()
        .loaded
        .is_some());
}

/// A branch with no commit yet is in no ref, and it is where the work is.
#[tokio::test]
async fn tidy_does_not_call_an_unborn_branch_gone() {
    let (d, store) = store().await;
    git_in(d.path(), &["init", "-q", "-b", "main"]);
    let mut saved = input("first work", None, Predecessors::None);
    saved.git = Some(git::GitState {
        branch: Some("main".into()),
        ..Default::default()
    });
    save_one(&store, saved).await;
    let report = tidy(&store, Some(d.path()), chrono::Utc::now())
        .await
        .unwrap();
    assert!(
        report.candidates.is_empty(),
        "{:?}",
        report.candidates.len()
    );
}
