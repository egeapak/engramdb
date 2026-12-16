//! Handoffs in the store (plan D4, D16): one locked write for a handoff
//! and its predecessors' markers, the create op first; a deleted successor
//! takes its marker with it; and the write-once fields never change in the
//! op log.

use super::sync::StoreSync;
use super::*;
use crate::oplog::{OpLog, OplogOptions};
use crate::registry::InMemoryRegistry;
use engram_types::sync::{DeviceId, Family, Op, OpBody, StoreKey};
use engram_types::{HandoffMeta, MemoryType, Provenance};
use std::sync::Arc;
use tempfile::TempDir;

struct Fixture {
    _tmp: TempDir,
    store: MemoryStore,
    sync: Arc<StoreSync>,
}

async fn fixture() -> Fixture {
    let tmp = TempDir::new().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut store = MemoryStore::init(&project, &InMemoryRegistry::new())
        .await
        .unwrap();
    let log = OpLog::open(
        &tmp.path().join("oplog"),
        "p:handoffs".parse::<StoreKey>().unwrap(),
        DeviceId::random(),
        OplogOptions::default(),
    )
    .unwrap();
    let sync = StoreSync::unshared(log);
    store.attach_sync(sync.clone());
    Fixture {
        _tmp: tmp,
        store,
        sync,
    }
}

impl Fixture {
    fn ops(&self) -> Vec<Op> {
        self.sync.log().read_family(Family::Memory).unwrap().ops
    }
}

fn handoff(name: &str, predecessors: &[&str]) -> Memory {
    let mut m = Memory::new(
        MemoryType::Handoff,
        name,
        "## In Progress\n\nwork",
        Provenance::human(),
    );
    m.visibility = Visibility::Personal;
    m.handoff = Some(HandoffMeta::new(name, HandoffMeta::ORIGIN_AGENT));
    m.predecessors = predecessors.iter().map(|s| s.to_string()).collect();
    m
}

/// Save `m` with a successor marker on each of its predecessors.
async fn save(store: &MemoryStore, m: &Memory) -> Vec<Memory> {
    let id = m.id.clone();
    store
        .create_with_updates(m, &m.predecessors.clone(), |p| {
            if !p.successors.contains(&id) {
                p.successors.push(id.clone());
            }
            Ok(())
        })
        .await
        .unwrap()
}

#[tokio::test]
async fn a_save_writes_the_handoff_and_its_markers_create_first() {
    let f = fixture().await;
    let a = handoff("a", &[]);
    f.store.create(&a).await.unwrap();
    let before = f.ops().len();

    let b = handoff("b", &[&a.id]);
    let written = save(&f.store, &b).await;
    assert_eq!(written[0].id, b.id);
    assert_eq!(written[1].id, a.id);

    // Both files carry the link.
    assert_eq!(
        f.store.get(&b.id).await.unwrap().predecessors,
        vec![a.id.clone()]
    );
    assert_eq!(
        f.store.get(&a.id).await.unwrap().successors,
        vec![b.id.clone()]
    );

    // One append: the create, then the marker, in HLC order.
    let ops = f.ops()[before..].to_vec();
    let create = ops
        .iter()
        .position(|o| matches!(&o.body, OpBody::Create { mem, .. } if *mem == b.id))
        .expect("a create for the new handoff");
    let marker = ops
        .iter()
        .position(|o| {
            matches!(&o.body, OpBody::ElemAdd { mem, set, elem }
                if *mem == a.id && set == "successors" && *elem == b.id)
        })
        .expect("an elem_add on the predecessor's successors");
    assert!(create < marker);
    assert!(ops[create].hlc < ops[marker].hlc);
}

#[tokio::test]
async fn a_failing_update_writes_nothing() {
    let f = fixture().await;
    let a = handoff("a", &[]);
    f.store.create(&a).await.unwrap();
    let before = f.ops().len();

    // A predecessor that does not exist fails the whole save.
    let b = handoff("b", &[&a.id, "no-such-handoff"]);
    let err = f
        .store
        .create_with_updates(&b, &b.predecessors.clone(), |_| Ok(()))
        .await;
    assert!(err.is_err());
    // So does a failing closure.
    let c = handoff("c", &[&a.id]);
    let err = f
        .store
        .create_with_updates(&c, &c.predecessors.clone(), |_| anyhow::bail!("no"))
        .await;
    assert!(err.is_err());

    assert_eq!(f.ops().len(), before);
    assert!(f.store.get(&b.id).await.is_err());
    assert!(f.store.get(&c.id).await.is_err());
    assert!(f.store.get(&a.id).await.unwrap().successors.is_empty());
}

#[tokio::test]
async fn deleting_a_successor_removes_its_marker() {
    let f = fixture().await;
    let a = handoff("a", &[]);
    f.store.create(&a).await.unwrap();
    let b = handoff("b", &[&a.id]);
    save(&f.store, &b).await;
    let c = handoff("c", &[&a.id]);
    save(&f.store, &c).await;
    let mut both = f.store.get(&a.id).await.unwrap().successors;
    both.sort();
    let mut want = vec![b.id.clone(), c.id.clone()];
    want.sort();
    assert_eq!(both, want);

    f.store.delete(&b.id).await.unwrap();
    assert_eq!(
        f.store.get(&a.id).await.unwrap().successors,
        vec![c.id.clone()]
    );
    assert!(f.ops().iter().any(|o| matches!(&o.body,
        OpBody::ElemDel { mem, set, elem, .. }
            if *mem == a.id && set == "successors" && *elem == b.id)));

    // The batch path (gc) does the same.
    let (deleted, _) = f
        .store
        .delete_batch_if(std::slice::from_ref(&c.id), |_| true)
        .await
        .unwrap();
    assert_eq!(deleted, vec![c.id.clone()]);
    assert!(f.store.get(&a.id).await.unwrap().successors.is_empty());
}

#[tokio::test]
async fn the_write_once_fields_never_change_in_the_op_log() {
    let f = fixture().await;
    let a = handoff("a", &[]);
    f.store.create(&a).await.unwrap();
    let before = f.ops().len();

    // A write that changes the `handoff` block and the predecessors (a hand
    // edit, or a binary that dropped a key) sends no set for either.
    f.store
        .update_with(&a.id, |m| {
            m.handoff.as_mut().unwrap().name = "renamed".into();
            m.predecessors = vec!["someone-else".into()];
            m.closed_reason = Some("finished".into());
            Ok(())
        })
        .await
        .unwrap();
    let fields: Vec<String> = f.ops()[before..]
        .iter()
        .filter_map(|o| match &o.body {
            OpBody::Set { field, .. } => Some(field.clone()),
            _ => None,
        })
        .collect();
    assert!(fields.contains(&"closed_reason".to_string()), "{fields:?}");
    assert!(!fields.contains(&"handoff".to_string()), "{fields:?}");
    assert!(!fields.contains(&"predecessors".to_string()), "{fields:?}");
}

#[tokio::test]
async fn successor_view_reads_two_levels() {
    let f = fixture().await;
    let a = handoff("a", &[]);
    f.store.create(&a).await.unwrap();
    let b = handoff("b", &[&a.id]);
    save(&f.store, &b).await;
    let c = handoff("c", &[&b.id]);
    save(&f.store, &c).await;

    let mut seen = None;
    f.store
        .delete_batch_if_with_successors(std::slice::from_ref(&a.id), |_, view| {
            seen = Some((
                view.memories.keys().cloned().collect::<Vec<_>>(),
                view.live.contains(&c.id),
            ));
            false
        })
        .await
        .unwrap();
    let (memories, c_live) = seen.unwrap();
    assert_eq!(memories, vec![b.id.clone()]);
    assert!(c_live);
}

#[tokio::test]
async fn a_successor_whose_file_does_not_parse_is_live_but_unread() {
    let f = fixture().await;
    let a = handoff("a", &[]);
    f.store.create(&a).await.unwrap();
    let b = handoff("b", &[&a.id]);
    save(&f.store, &b).await;

    // A merge conflict in b's hidden block.
    let dir = paths::personal_memories_dir(&f.store.project_id).unwrap();
    let path = find_memory_files(&dir, &b.id).await.unwrap().remove(0);
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(
        &path,
        text.replace("<!-- engramdb", "<<<<<<< HEAD\n<!-- engramdb"),
    )
    .unwrap();
    assert!(f.store.get(&b.id).await.is_err());

    let mut seen = None;
    f.store
        .delete_batch_if_with_successors(std::slice::from_ref(&a.id), |_, view| {
            seen = Some((view.memories.contains_key(&b.id), view.live.contains(&b.id)));
            false
        })
        .await
        .unwrap();
    assert_eq!(seen, Some((false, true)));
}
