//! Two clones of one repository on one index (ST-1), and the pin check that
//! does not trust the rows alone (ST-1, ST-3).

use super::*;
use engram_types::Provenance;
use tempfile::TempDir;

const A_ID: &str = "018f2a1b-3c4d-7e5f-8a9b-00000000000a";
const B_ID: &str = "018f2a1b-3c4d-7e5f-8a9b-00000000000b";

fn memory(id: &str, session: &str) -> Memory {
    let mut m = Memory::new(MemoryType::Decision, "s", "c", Provenance::human());
    m.id = id.to_owned();
    m.visibility = Visibility::Shared;
    m.source_sessions = vec![session.to_owned()];
    m.supersedes = vec![format!("old-of-{id}")];
    m
}

fn clone_dir(parent: &Path, name: &str) -> PathBuf {
    let dir = parent.join(name);
    std::fs::create_dir_all(dir.join(".git")).unwrap();
    std::fs::write(
        dir.join(".git/config"),
        "[remote \"origin\"]\n\turl = https://github.com/example/two-clones.git\n",
    )
    .unwrap();
    dir
}

/// Clones A (registered) and B, each with one memory, its vectors, an edge
/// and a cited session. No handle is left open.
async fn two_clones(tmp: &TempDir) -> (PathBuf, PathBuf, PathBuf) {
    let registry = registry::FileRegistry::global().unwrap();
    let a = clone_dir(tmp.path(), "a");
    let b = clone_dir(tmp.path(), "b");
    let mut data = PathBuf::new();
    for (dir, id, session) in [(&a, A_ID, "sess-a"), (&b, B_ID, "sess-b")] {
        let store = MemoryStore::init(dir, &registry).await.unwrap();
        store.create(&memory(id, session)).await.unwrap();
        store
            .upsert_chunks(id, vec![vec![0.5f32; 384]])
            .await
            .unwrap();
        data = store
            .index_state_path()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
    }
    (a, b, data)
}

async fn assert_whole(store: &MemoryStore, vectors: bool, label: &str) {
    assert_eq!(store.list_ids().await.unwrap(), [A_ID, B_ID], "{label}");
    let mut sessions: Vec<String> = store
        .list_source_session_links()
        .await
        .unwrap()
        .into_iter()
        .flat_map(|l| l.sessions)
        .collect();
    sessions.sort();
    sessions.dedup();
    assert_eq!(sessions, ["sess-a", "sess-b"], "{label}");
    for id in [A_ID, B_ID] {
        assert_eq!(
            store.has_chunks_for(id).await.unwrap(),
            vectors,
            "{label}: vectors of {id}"
        );
        assert!(
            store
                .list_edges()
                .await
                .unwrap()
                .iter()
                .any(|e| e.owner_id == id),
            "{label}: edges of {id}"
        );
    }
}

/// The upgrade from 0.10: there is no index yet, and the first clone to open
/// builds it from its own files. The second one's memories must follow.
#[tokio::test]
async fn both_clones_are_indexed_after_an_upgrade_whichever_opens_first() {
    let tmp = TempDir::new().unwrap();
    let (a, b, data) = two_clones(&tmp).await;
    for order in [[&a, &b], [&b, &a]] {
        std::fs::remove_dir_all(data.join("db")).unwrap();
        std::fs::remove_file(data.join(paths::INDEX_STATE_FILE)).unwrap();
        std::fs::create_dir_all(data.join("lancedb")).unwrap();
        for dir in order {
            drop(MemoryStore::open(dir).await.unwrap());
        }
        for dir in order {
            let store = MemoryStore::open(dir).await.unwrap();
            assert_whole(&store, false, &format!("{order:?}")).await;
        }
    }
}

/// A rebuild of an index that is there (a schema or normalizer change, a
/// lost state file) keeps the other clone's rows, vectors and edges, and the
/// other clone derives its rows again at its next open.
#[tokio::test]
async fn a_rebuild_in_one_clone_keeps_the_others_rows_and_vectors() {
    let tmp = TempDir::new().unwrap();
    let (a, b, data) = two_clones(&tmp).await;
    let state_path = data.join(paths::INDEX_STATE_FILE);
    for (first, second, id) in [(&a, &b, B_ID), (&b, &a, A_ID)] {
        let mut state = crate::index_state::load(&state_path)
            .await
            .unwrap()
            .unwrap();
        state.schema_version = "0.8.0".into();
        crate::index_state::save(&state_path, &state).await.unwrap();

        let store = MemoryStore::open(first).await.unwrap();
        assert_whole(&store, true, "after the first open").await;
        // The normalizer that made the kept rows' stems is unknown.
        store
            .index_for_test()
            .null_keyword_stems_for_test(&[id.to_owned()])
            .await
            .unwrap();
        drop(store);

        let store = MemoryStore::open(second).await.unwrap();
        assert_whole(&store, true, "after the second open").await;
        let row = store
            .list_for_filtering()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.id == id)
            .unwrap();
        assert!(row.keyword_stems.is_some(), "derived again");
    }
}

/// The same loss without an upgrade: a plain reindex in the registered
/// clone took the other's row for a deleted memory.
#[tokio::test]
async fn a_reindex_removes_a_row_only_when_no_clone_has_its_file() {
    let tmp = TempDir::new().unwrap();
    let (a, b, _) = two_clones(&tmp).await;
    let store = MemoryStore::open(&a).await.unwrap();
    // Nothing is stale here, and no warning advises a reindex.
    for check in [
        StalenessCheck::Counts,
        StalenessCheck::Size,
        StalenessCheck::Content,
    ] {
        let cfg = IndexConfig {
            staleness_check: check,
            ..IndexConfig::default()
        };
        assert_eq!(store.check_staleness(&cfg).await.unwrap(), None);
    }
    store.reindex().await.unwrap();
    assert_whole(&store, true, "full").await;
    store.reindex_incremental().await.unwrap();
    assert_whole(&store, true, "incremental").await;

    // B deletes its memory by hand: now nobody has it.
    let gone = std::fs::read_dir(paths::memories_dir(&b))
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    std::fs::remove_file(gone.path()).unwrap();
    let warning = store
        .check_staleness(&IndexConfig::default())
        .await
        .unwrap();
    assert!(warning.unwrap().contains("indexed with no file"));
    store.reindex().await.unwrap();
    assert_eq!(store.list_ids().await.unwrap(), [A_ID]);
    assert!(!store.has_chunks_for(B_ID).await.unwrap());
}

/// The second clone is told about a memory of its own that is not indexed.
#[tokio::test]
async fn the_unregistered_clone_is_warned_about_its_own_missing_row() {
    let tmp = TempDir::new().unwrap();
    let (_, b, _) = two_clones(&tmp).await;
    let store = MemoryStore::open(&b).await.unwrap();
    store.index_for_test().delete(B_ID).await.unwrap();
    let warning = store
        .check_staleness(&IndexConfig::default())
        .await
        .unwrap();
    assert!(warning.unwrap().contains("1 memory not indexed"));
}

/// A checkout on a drive that is not plugged in may hold any memory; one
/// that was deleted holds none.
#[cfg(unix)]
#[test]
fn an_unmounted_checkout_is_unreadable_and_a_deleted_one_gone() {
    let tmp = TempDir::new().unwrap();
    let deleted = tmp.path().join("deleted").display().to_string();
    let unplugged = "/media/nobody-here/usb/repo".to_string();
    let others = classify("id", vec![deleted.clone(), unplugged.clone()]);
    assert_eq!(others.gone, [deleted]);
    assert_eq!(others.unreadable, [PathBuf::from(unplugged)]);
    assert!(others.live.is_empty());
}

/// While a recorded checkout cannot be read, a reindex removes nothing, and
/// the pins are unknown until its memories were indexed.
#[cfg(unix)]
#[tokio::test]
async fn an_unreadable_checkout_stops_the_removal_and_the_pin_check() {
    let tmp = TempDir::new().unwrap();
    let (a, b, data) = two_clones(&tmp).await;
    let state_path = data.join(paths::INDEX_STATE_FILE);
    let unplugged = "/media/nobody-here/usb/repo".to_string();
    let mut state = crate::index_state::load(&state_path)
        .await
        .unwrap()
        .unwrap();
    state.checkouts.insert(unplugged.clone(), true);
    crate::index_state::save(&state_path, &state).await.unwrap();
    std::fs::remove_dir_all(&b).unwrap();

    let store = MemoryStore::open(&a).await.unwrap();
    store.reindex().await.unwrap();
    assert_whole(&store, true, "one checkout is not mounted").await;

    state.checkouts.insert(unplugged, false);
    crate::index_state::save(&state_path, &state).await.unwrap();
    let err = store.list_source_session_links().await.unwrap_err();
    assert!(err.to_string().contains("nobody-here"), "{err}");
}

/// ST-3: rows that are missing (a reindex an older version was killed in)
/// must not read as "cites nothing".
#[tokio::test]
async fn the_pin_check_reads_the_files_the_index_does_not_describe() {
    let tmp = TempDir::new().unwrap();
    let store = MemoryStore::init(tmp.path(), &registry::InMemoryRegistry::new())
        .await
        .unwrap();
    store.create(&memory(A_ID, "sess-a")).await.unwrap();
    store.create(&memory(B_ID, "sess-b")).await.unwrap();
    store.index_for_test().clear_memories().await.unwrap();
    assert_eq!(store.list_source_session_links().await.unwrap().len(), 2);

    // An edit nobody indexed yet.
    store.reindex().await.unwrap();
    let file = find_memory_files(&paths::memories_dir(tmp.path()), A_ID)
        .await
        .unwrap()
        .remove(0);
    let text = std::fs::read_to_string(&file).unwrap();
    std::fs::write(&file, text.replace("- sess-a\n", "- sess-a\n- sess-c\n")).unwrap();
    let links = store.list_source_session_links().await.unwrap();
    assert!(links.iter().any(|l| l.sessions == ["sess-a", "sess-c"]));

    // Unparseable: its row answers for it, and without one nothing does.
    std::fs::write(&file, text.replace("-->", "<<<<<<< HEAD\n-->")).unwrap();
    assert_eq!(store.list_source_session_links().await.unwrap().len(), 2);
    store.index_for_test().delete(A_ID).await.unwrap();
    let err = store.list_source_session_links().await.unwrap_err();
    assert!(err.to_string().contains(A_ID), "{err}");
}
