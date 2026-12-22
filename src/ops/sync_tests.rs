//! Every `ops::*` memory write produces the ops that describe it (server
//! plan §6.5, Phase 1.1), and the fold always equals the files.

use crate::ops::usage::Surface;
use crate::ops::{self, EdgeRef, LinkParams};
use crate::storage::oplog::convert::{challenge_id, link_key};
use crate::storage::oplog::{OpLog, OplogOptions};
use crate::storage::store::sync::StoreSync;
use crate::storage::{InMemoryRegistry, MemoryStore};
use crate::types::{LinkKind, LinkOrigin, LinkStatus, MemoryType, Provenance, Visibility};
use engram_types::sync::{DeviceId, Family, Op, OpBody, StoreKey};
use std::sync::Arc;
use tempfile::TempDir;

struct Synced {
    _tmp: TempDir,
    store: MemoryStore,
    sync: Arc<StoreSync>,
    seen: usize,
}

async fn synced() -> Synced {
    let tmp = TempDir::new().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut store = MemoryStore::init(&project, &InMemoryRegistry::new())
        .await
        .unwrap();
    let log = OpLog::open(
        &tmp.path().join("oplog"),
        "p:test".parse::<StoreKey>().unwrap(),
        DeviceId::random(),
        OplogOptions::default(),
    )
    .unwrap();
    let sync = StoreSync::shared(log);
    store.attach_sync(sync.clone());
    Synced {
        _tmp: tmp,
        store,
        sync,
        seen: 0,
    }
}

impl Synced {
    fn ops(&self) -> Vec<Op> {
        self.sync.log().read_family(Family::Memory).unwrap().ops
    }

    /// The op kinds appended since the last call (`set:<field>` for sets),
    /// sorted, since the order inside one write does not matter.
    fn new_kinds(&mut self) -> Vec<String> {
        let ops = self.ops();
        let mut got: Vec<String> = ops[self.seen..]
            .iter()
            .map(|o| match &o.body {
                OpBody::Set { field, .. } => format!("set:{field}"),
                b => b.kind().to_string(),
            })
            .collect();
        self.seen = ops.len();
        got.sort();
        got
    }

    async fn assert_fold_matches_files(&self) {
        let fold = self.sync.log().fold().unwrap();
        let mut ids = self.store.list_ids().await.unwrap();
        ids.sort();
        let live: Vec<String> = fold.live().map(|(id, _)| id.clone()).collect();
        assert_eq!(live, ids);
        for id in ids {
            let norm = |mut m: crate::types::Memory| {
                m.links.sort_by_key(link_key);
                m.supersedes.sort();
                m.source_sessions.sort();
                m.challenges.sort_by_key(challenge_id);
                serde_json::to_value(m).unwrap()
            };
            let file = self.store.get(&id).await.unwrap();
            let folded = crate::storage::oplog::convert::materialize(&fold, &id).unwrap();
            assert_eq!(norm(folded), norm(file), "memory {id}");
        }
    }
}

fn create_params(summary: &str) -> ops::CreateParams {
    ops::CreateParams {
        type_: MemoryType::Decision,
        content: "content".to_string(),
        summary: summary.to_string(),
        title: None,
        physical: vec!["/".to_string()],
        logical: vec![],
        tags: vec![],
        criticality: 0.5,
        confidence: 0.8,
        details: None,
        visibility: Visibility::Shared,
        provenance: Provenance::human(),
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
        title_strategy: crate::title::TitleStrategy::None,
        embed_async: false,
    }
}

fn update_params() -> ops::UpdateParams {
    ops::UpdateParams {
        type_: None,
        content: None,
        summary: None,
        title: None,
        physical: None,
        logical: None,
        tags: None,
        tags_add: None,
        tags_remove: None,
        criticality: None,
        confidence: None,
        details: None,
        visibility: None,
        status: None,
        supersedes: None,
        audience: None,
        epistemic: None,
        premise: None,
        invalidated_by: None,
        origin_task: None,
        generality: None,
        valid_from: None,
        clear_validity: false,
        clear_invalidated: false,
        decay_strategy: None,
        decay_half_life: None,
        decay_ttl: None,
        decay_floor: None,
        embed_async: false,
    }
}

fn link_params(src: &str, kind: LinkKind, dst: &str, status: Option<LinkStatus>) -> LinkParams {
    LinkParams {
        src: src.into(),
        kind,
        dst: dst.into(),
        dst_store: None,
        confidence: None,
        origin: LinkOrigin::Human,
        status,
        note: None,
    }
}

fn eref(src: &str, kind: LinkKind, dst: &str) -> EdgeRef {
    EdgeRef {
        src: src.into(),
        kind,
        dst: dst.into(),
        dst_store: None,
    }
}

fn s(v: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = v.iter().map(|s| s.to_string()).collect();
    v.sort();
    v
}

#[tokio::test]
async fn every_ops_write_produces_its_ops() {
    let mut t = synced().await;
    let st = t.store.clone();
    let st = &st;

    // (what, expected op kinds) for each write, in order.
    let a = ops::create_memory(st, create_params("first"), None, Surface::Cli)
        .await
        .unwrap()
        .id;
    assert_eq!(t.new_kinds(), s(&["create"]), "create");
    let b = ops::create_memory(st, create_params("second"), None, Surface::Cli)
        .await
        .unwrap()
        .id;
    let c = ops::create_memory(st, create_params("third"), None, Surface::Cli)
        .await
        .unwrap()
        .id;
    assert_eq!(t.new_kinds(), s(&["create", "create"]));

    let mut up = update_params();
    up.summary = Some("first, changed".into());
    up.tags = Some(vec!["x".into()]);
    ops::update_memory(st, &a, up, None, Surface::Cli)
        .await
        .unwrap();
    assert_eq!(
        t.new_kinds(),
        s(&["set:summary", "set:tags", "set:updated_at"]),
        "update"
    );

    ops::link(
        st,
        link_params(&a, LinkKind::Supports, &b, None),
        Surface::Cli,
    )
    .await
    .unwrap();
    assert_eq!(t.new_kinds(), s(&["link_put", "set:updated_at"]), "link");

    ops::link(
        st,
        link_params(&a, LinkKind::RelatedTo, &c, Some(LinkStatus::Proposed)),
        Surface::Cli,
    )
    .await
    .unwrap();
    assert_eq!(
        t.new_kinds(),
        s(&["link_propose", "set:updated_at"]),
        "a proposal"
    );

    ops::set_link_status(
        st,
        eref(&a, LinkKind::RelatedTo, &c),
        LinkStatus::Confirmed,
        Some("checked".into()),
        Surface::Cli,
    )
    .await
    .unwrap();
    assert_eq!(
        t.new_kinds(),
        s(&["link_put", "set:updated_at"]),
        "confirming a proposal"
    );

    ops::unlink(st, eref(&a, LinkKind::Supports, &b), Surface::Cli)
        .await
        .unwrap();
    assert_eq!(t.new_kinds(), s(&["link_del", "set:updated_at"]), "unlink");

    ops::challenge_memory(st, &b, "it is wrong", None, Surface::Cli)
        .await
        .unwrap();
    assert_eq!(
        t.new_kinds(),
        s(&["challenge_add", "set:status", "set:updated_at"]),
        "challenge"
    );

    ops::resolve_memory(
        st,
        ops::ResolveParams {
            id: b.clone(),
            action: ops::ResolveAction::Keep,
            updated_content: None,
            updated_summary: None,
            superseded_by: None,
        },
        Surface::Cli,
    )
    .await
    .unwrap();
    let kinds = t.new_kinds();
    assert!(
        kinds.contains(&"challenge_clear".to_string()) && kinds.contains(&"set:status".to_string()),
        "resolve keep: {kinds:?}"
    );

    ops::verify_memory(st, &c, Surface::Cli).await.unwrap();
    assert!(
        t.new_kinds().contains(&"set:verified_at".to_string()),
        "verify"
    );

    ops::link_memories(st, "session-1", std::slice::from_ref(&c))
        .await
        .unwrap();
    assert!(
        t.new_kinds().contains(&"elem_add".to_string()),
        "harvest provenance"
    );

    ops::link(
        st,
        link_params(&a, LinkKind::Supersedes, &c, None),
        Surface::Cli,
    )
    .await
    .unwrap();
    let kinds = t.new_kinds();
    for k in ["elem_add", "set:invalidated_at", "set:superseded_by"] {
        assert!(kinds.contains(&k.to_string()), "supersedes: {kinds:?}");
    }

    ops::delete_memory(st, &b, Surface::Cli).await.unwrap();
    assert_eq!(t.new_kinds(), s(&["delete"]), "delete");

    t.assert_fold_matches_files().await;
}

#[tokio::test]
async fn a_visibility_change_is_one_field() {
    let mut t = synced().await;
    let st = t.store.clone();
    let id = ops::create_memory(&st, create_params("p"), None, Surface::Cli)
        .await
        .unwrap()
        .id;
    t.new_kinds();
    let mut up = update_params();
    up.visibility = Some(Visibility::Personal);
    ops::update_memory(&st, &id, up, None, Surface::Cli)
        .await
        .unwrap();
    assert_eq!(t.new_kinds(), s(&["set:updated_at", "set:visibility"]));
    t.assert_fold_matches_files().await;
}

#[tokio::test]
async fn a_store_with_sync_off_has_no_log() {
    let tmp = TempDir::new().unwrap();
    let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
        .await
        .unwrap();
    assert!(store.sync().is_none());
    let id = ops::create_memory(&store, create_params("x"), None, Surface::Cli)
        .await
        .unwrap()
        .id;
    assert!(!id.is_empty());
    let dir = crate::storage::oplog::oplog_dir(
        &crate::storage::store::sync::store_key(&store.project_id).unwrap(),
    )
    .unwrap();
    assert!(!dir.exists(), "no op log is created while sync is off");
}

// ---------------------------------------------------------------------------
// The apply path (Phase 1.2)
// ---------------------------------------------------------------------------

/// Counts embedded texts; vectors are a function of the text.
struct CountingEmbedder {
    calls: std::sync::atomic::AtomicUsize,
}

#[async_trait::async_trait]
impl crate::embeddings::EmbeddingProvider for CountingEmbedder {
    async fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        Ok(self.embed_batch(&[text]).await?.remove(0))
    }
    async fn embed_batch(&self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.calls
            .fetch_add(texts.len(), std::sync::atomic::Ordering::SeqCst);
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0.0f32; 384];
                v[t.len() % 384] = 1.0;
                v
            })
            .collect())
    }
    fn dimensions(&self) -> usize {
        384
    }
    fn max_tokens(&self) -> usize {
        256
    }
    fn model_id(&self) -> String {
        "test/counting".into()
    }
}

/// Applied memories are embedded, once per text: a change that leaves the
/// embedding text alone costs no model call. Nothing else runs after the
/// embed (no usage events).
#[tokio::test]
async fn applied_memories_are_embedded_once_per_text() {
    let a = synced().await;
    let b = {
        let tmp = TempDir::new().unwrap();
        let project = tmp.path().join("project");
        std::fs::create_dir_all(&project).unwrap();
        let mut store = MemoryStore::init(&project, &InMemoryRegistry::new())
            .await
            .unwrap();
        let log = OpLog::open(
            &tmp.path().join("oplog"),
            "p:test".parse::<StoreKey>().unwrap(),
            DeviceId::random(),
            OplogOptions::default(),
        )
        .unwrap();
        store.attach_sync(StoreSync::unshared(log));
        (tmp, store)
    };
    let embedder = Arc::new(CountingEmbedder {
        calls: Default::default(),
    });
    let engine = crate::retrieval::RetrievalEngine::new(b.1.clone(), Default::default())
        .with_embedding_provider(embedder.clone());

    let mut m = crate::types::Memory::new(
        MemoryType::Decision,
        "applied summary",
        "applied content",
        Provenance::human(),
    );
    m.id = "m1".into();
    a.store.create(&m).await.unwrap();
    let (out, embeds) = ops::sync_apply::apply_remote(&engine, &a.ops())
        .await
        .unwrap();
    assert_eq!(out.written.len(), 1);
    embeds.unwrap().await.unwrap();
    let first = embedder.calls.load(std::sync::atomic::Ordering::SeqCst);
    assert!(first > 0);
    assert!(b.1.has_chunks_for("m1").await.unwrap());

    a.store
        .update_with("m1", |m| {
            m.criticality = 0.9;
            Ok(())
        })
        .await
        .unwrap();
    // Everything again: the duplicates fold to nothing.
    let (out, embeds) = ops::sync_apply::apply_remote(&engine, &a.ops())
        .await
        .unwrap();
    assert_eq!(out.written.len(), 1);
    embeds.unwrap().await.unwrap();
    assert_eq!(
        embedder.calls.load(std::sync::atomic::Ordering::SeqCst),
        first,
        "an unchanged text is not embedded again"
    );
    assert_eq!(b.1.get("m1").await.unwrap().criticality, 0.9);
}

/// `delete` on the CLI and over MCP accepts a memory that is live in sync
/// and has no file here. With a file or without one, what it superseded is
/// open again: the delete's own op takes `superseded_by` out of the target.
#[tokio::test]
async fn deleting_a_superseding_memory_reopens_its_targets_with_or_without_a_file() {
    for with_file in [true, false] {
        let s = synced().await;
        let old = crate::types::Memory::new(MemoryType::Decision, "old", "C", Provenance::human());
        s.store.create(&old).await.unwrap();
        let mut new =
            crate::types::Memory::new(MemoryType::Decision, "new", "C", Provenance::human());
        new.supersedes = vec![old.id.clone()];
        s.store.create(&new).await.unwrap();
        let new_id = new.id.clone();
        s.store
            .update_with(&old.id, |m| {
                m.superseded_by = Some(new_id);
                m.invalidated_at = Some(chrono::Utc::now());
                Ok(())
            })
            .await
            .unwrap();
        if !with_file {
            let dir = crate::storage::paths::memories_dir(&s.store.project_dir);
            let file = std::fs::read_dir(dir)
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .find(|p| p.to_string_lossy().contains(&new.id))
                .unwrap();
            std::fs::remove_file(file).unwrap();
        }

        ops::delete_memory(&s.store, &new.id, Surface::Mcp)
            .await
            .unwrap();
        assert!(s.sync.log().fold().unwrap().deleted.contains_key(&new.id));
        assert!(
            !s.store.get(&old.id).await.unwrap().is_invalidated(),
            "with_file: {with_file}"
        );
        s.assert_fold_matches_files().await;
    }
}

/// What the fold holds of `old`, closed by `new`, while this checkout has a
/// branch's version of `old` that nothing supersedes, or no file of it. The
/// reopen must be an op, or `old` stays closed on every other device.
async fn delete_new_on_a_branch_without_it(old_file: bool, third: bool) -> (bool, Option<String>) {
    use crate::storage::store::sync::Baseline;
    let s = synced().await;
    let old = crate::types::Memory::new(MemoryType::Decision, "old", "C", Provenance::human());
    s.store.create(&old).await.unwrap();
    let mut new = crate::types::Memory::new(MemoryType::Decision, "new", "C", Provenance::human());
    new.supersedes = vec![old.id.clone()];
    s.store.create(&new).await.unwrap();
    let mut gone = vec![new.id.clone()];
    if third {
        let mut m = crate::types::Memory::new(MemoryType::Decision, "n3", "C", Provenance::human());
        m.supersedes = vec![old.id.clone()];
        s.store.create(&m).await.unwrap();
        gone.push(m.id);
    }
    let by = new.id.clone();
    s.store
        .update_with(&old.id, |m| {
            m.superseded_by = Some(by);
            m.invalidated_at = Some(chrono::Utc::now());
            Ok(())
        })
        .await
        .unwrap();
    // The checkout of a branch from before `new`, as the scan records it.
    let dir = crate::storage::paths::memories_dir(&s.store.project_dir);
    let path_of = |id: &str| {
        std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().contains(id))
            .unwrap()
    };
    for id in &gone {
        std::fs::remove_file(path_of(id)).unwrap();
        s.sync.set_baseline(id, &Baseline::Absent).unwrap();
    }
    if old_file {
        let text = crate::storage::memory_file::write_memory_file(&old).unwrap();
        std::fs::write(path_of(&old.id), text).unwrap();
        let base = Baseline::File(Box::new(old.clone()));
        s.sync.set_baseline(&old.id, &base).unwrap();
    } else {
        std::fs::remove_file(path_of(&old.id)).unwrap();
        s.sync.set_baseline(&old.id, &Baseline::Absent).unwrap();
    }

    ops::delete_memory(&s.store, &new.id, Surface::Cli)
        .await
        .unwrap();
    let fold = s.sync.log().fold().unwrap();
    let there = crate::storage::oplog::convert::materialize(&fold, &old.id).unwrap();
    if old_file {
        let here = s.store.get(&old.id).await.unwrap();
        assert_eq!(here.is_invalidated(), there.is_invalidated(), "{here:?}");
    }
    let by = there.superseded_by.clone();
    (
        there.is_invalidated(),
        by.map(|by| if gone.contains(&by) { "n3".into() } else { by }),
    )
}

#[tokio::test]
async fn deleting_an_absent_superseder_reopens_its_target_for_every_device() {
    for old_file in [true, false] {
        assert_eq!(
            delete_new_on_a_branch_without_it(old_file, false).await,
            (false, None),
            "old_file: {old_file}"
        );
    }
}

/// Another memory that is absent here too still supersedes it.
#[tokio::test]
async fn a_target_another_absent_memory_supersedes_stays_closed() {
    assert_eq!(
        delete_new_on_a_branch_without_it(false, true).await,
        (true, Some("n3".to_string()))
    );
}

/// `beta` replaced `alpha`, and `gamma` replaced `beta`. Deleting `beta`
/// hands `alpha` to `gamma` on every device, whether `beta` has a file here
/// or not, and deleting `gamma` then reopens it.
#[tokio::test]
async fn deleting_the_middle_of_a_chain_hands_its_target_over_for_every_device() {
    use crate::storage::store::sync::Baseline;
    for with_file in [true, false] {
        let s = synced().await;
        for (id, target) in [
            ("alpha-1", None),
            ("beta-1", Some("alpha-1")),
            ("gamma-1", Some("beta-1")),
        ] {
            let mut m =
                crate::types::Memory::new(MemoryType::Decision, id, "C", Provenance::human());
            m.id = id.into();
            s.store.create(&m).await.unwrap();
            if let Some(target) = target {
                let mut update = update_params();
                update.supersedes = Some(vec![target.into()]);
                ops::update_memory(&s.store, id, update, None, Surface::Cli)
                    .await
                    .unwrap();
            }
        }
        if !with_file {
            // As the scan records a memory that git took away.
            let dir = crate::storage::paths::memories_dir(&s.store.project_dir);
            let file = crate::storage::paths::find_memory_in_dir(&dir, "beta-1")
                .await
                .unwrap();
            std::fs::remove_file(file).unwrap();
            s.sync.set_baseline("beta-1", &Baseline::Absent).unwrap();
        }
        let synced = |id: &str| {
            let fold = s.sync.log().fold().unwrap();
            crate::storage::oplog::convert::materialize(&fold, id).unwrap()
        };

        ops::delete_memory(&s.store, "beta-1", Surface::Cli)
            .await
            .unwrap();
        for alpha in [s.store.get("alpha-1").await.unwrap(), synced("alpha-1")] {
            assert!(alpha.is_invalidated(), "with_file: {with_file}");
            assert_eq!(alpha.superseded_by.as_deref(), Some("gamma-1"));
        }
        for gamma in [s.store.get("gamma-1").await.unwrap(), synced("gamma-1")] {
            assert!(!gamma.is_invalidated());
            assert!(gamma.supersedes.contains(&"alpha-1".to_string()));
        }
        s.assert_fold_matches_files().await;

        ops::delete_memory(&s.store, "gamma-1", Surface::Cli)
            .await
            .unwrap();
        for alpha in [s.store.get("alpha-1").await.unwrap(), synced("alpha-1")] {
            assert!(!alpha.is_invalidated(), "with_file: {with_file}");
            assert_eq!(alpha.superseded_by, None);
        }
    }
}
