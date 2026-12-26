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
#[tokio::test]
async fn an_unmounted_checkout_is_unreadable_and_a_deleted_one_gone() {
    let tmp = TempDir::new().unwrap();
    let deleted = tmp.path().join("deleted").display().to_string();
    let unplugged = "/media/nobody-here/usb/repo".to_string();
    let others = classify("id", vec![deleted.clone(), unplugged.clone()]).await;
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

    // The same for a link in a memory file's place, whatever it leads to.
    #[cfg(unix)]
    for target in ["nowhere", "/dev/null"] {
        std::fs::remove_file(&file).unwrap();
        std::os::unix::fs::symlink(target, &file).unwrap();
        let err = store.list_source_session_links().await.unwrap_err();
        assert!(err.to_string().contains("a link"), "{err}");
    }
}

/// Puts the schema stamp behind, so the next writable open migrates.
async fn put_schema_behind(state_path: &Path) {
    let mut state = crate::index_state::load(state_path).await.unwrap().unwrap();
    state.schema_version = "0.8.0".into();
    crate::index_state::save(state_path, &state).await.unwrap();
}

/// Marks a row as one only its checkout can derive again.
async fn spoil_row(store: &MemoryStore, id: &str) {
    store
        .index_for_test()
        .null_keyword_stems_for_test(&[id.to_owned()])
        .await
        .unwrap();
}

async fn row_is_derived(store: &MemoryStore, id: &str) -> bool {
    store
        .list_for_filtering()
        .await
        .unwrap()
        .iter()
        .any(|r| r.id == id && r.keyword_stems.is_some())
}

/// B and C both have a memory A lacks, and A migrates. Each of B and C is
/// owed, so neither may leave the row to the other.
#[tokio::test]
async fn an_owed_row_two_other_clones_have_is_derived_by_the_first_to_open() {
    let tmp = TempDir::new().unwrap();
    let (a, b, data) = two_clones(&tmp).await;
    let c = clone_dir(tmp.path(), "c");
    std::fs::create_dir_all(paths::memories_dir(&c)).unwrap();
    for name in ["manifest.toml", "config.toml"] {
        std::fs::copy(
            paths::project_dir(&b).join(name),
            paths::project_dir(&c).join(name),
        )
        .unwrap();
    }
    for file in std::fs::read_dir(paths::memories_dir(&b)).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), paths::memories_dir(&c).join(file.file_name())).unwrap();
    }
    drop(MemoryStore::open(&c).await.unwrap());
    put_schema_behind(&data.join(paths::INDEX_STATE_FILE)).await;

    let store = MemoryStore::open(&a).await.unwrap();
    spoil_row(&store, B_ID).await;
    drop(store);
    let store = MemoryStore::open(&b).await.unwrap();
    assert!(row_is_derived(&store, B_ID).await);
}

/// Two clones are enough when one cannot be read: it may have every file,
/// but it does not derive anything while it is away.
#[cfg(unix)]
#[tokio::test]
async fn an_owed_clone_derives_its_rows_while_another_is_unreadable() {
    let tmp = TempDir::new().unwrap();
    let (a, b, data) = two_clones(&tmp).await;
    let state_path = data.join(paths::INDEX_STATE_FILE);
    let mut state = crate::index_state::load(&state_path)
        .await
        .unwrap()
        .unwrap();
    state
        .checkouts
        .insert("/media/nobody-here/usb/repo".into(), true);
    crate::index_state::save(&state_path, &state).await.unwrap();
    put_schema_behind(&state_path).await;

    let store = MemoryStore::open(&a).await.unwrap();
    spoil_row(&store, B_ID).await;
    drop(store);
    let store = MemoryStore::open(&b).await.unwrap();
    assert!(row_is_derived(&store, B_ID).await);
}

/// A file that is no memory cites nothing. One that names a memory and does
/// not parse still stops the check.
#[tokio::test]
async fn a_stray_file_does_not_stop_the_pin_check() {
    let tmp = TempDir::new().unwrap();
    let store = MemoryStore::init(tmp.path(), &registry::InMemoryRegistry::new())
        .await
        .unwrap();
    store.create(&memory(A_ID, "sess-a")).await.unwrap();
    let dir = paths::memories_dir(tmp.path());
    std::fs::write(dir.join("README.md"), "# Our memories\n").unwrap();
    assert_eq!(store.list_source_session_links().await.unwrap().len(), 1);

    std::fs::write(dir.join("LISEZMOI.md"), b"# M\xe9moires\n").unwrap();
    assert_eq!(store.list_source_session_links().await.unwrap().len(), 1);
    let latin1 = dir.join(format!("caf_{B_ID}.md"));
    std::fs::write(&latin1, b"M\xe9moire\n").unwrap();
    assert!(store.list_source_session_links().await.is_err());
    std::fs::remove_file(latin1).unwrap();

    // The id is only in the text.
    std::fs::write(
        dir.join("renamed.md"),
        format!("---\nid: {B_ID}\n<<<<<<< HEAD\n"),
    )
    .unwrap();
    let err = store.list_source_session_links().await.unwrap_err();
    assert!(err.to_string().contains("renamed.md"), "{err}");
}

/// The relations of B's memory do not decode. A cannot derive them again,
/// and must not be stuck on them: B does it at its next open.
#[tokio::test]
async fn an_undecodable_edge_of_another_clone_does_not_block_the_migration() {
    let tmp = TempDir::new().unwrap();
    let (a, b, data) = two_clones(&tmp).await;
    let store = MemoryStore::open(&a).await.unwrap();
    crate::test_support::damage_edge_rows_of(&store, B_ID).await;
    drop(store);
    put_schema_behind(&data.join(paths::INDEX_STATE_FILE)).await;

    drop(MemoryStore::open(&a).await.expect("migrates"));
    let store = MemoryStore::open(&b).await.unwrap();
    assert_whole(&store, true, "after B opened").await;

    // The same in an explicit reindex, with no migration to owe anything.
    crate::test_support::damage_edge_rows_of(&store, B_ID).await;
    drop(store);
    let store = MemoryStore::open(&a).await.unwrap();
    store.reindex().await.unwrap();
    drop(store);
    let store = MemoryStore::open(&b).await.unwrap();
    assert_whole(&store, true, "after a reindex in A").await;
}

/// Linux allows any bytes in a path.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_checkout_whose_path_is_not_utf8_is_recorded() {
    use std::os::unix::ffi::OsStrExt;
    let tmp = TempDir::new().unwrap();
    let parent = tmp.path().join(std::ffi::OsStr::from_bytes(b"caf\xe9"));
    let tmp_a = TempDir::new().unwrap();
    let registry = registry::FileRegistry::global().unwrap();
    let a = clone_dir(tmp_a.path(), "a");
    let b = clone_dir(&parent, "b");
    for (dir, id, session) in [(&a, A_ID, "sess-a"), (&b, B_ID, "sess-b")] {
        let store = MemoryStore::init(dir, &registry).await.unwrap();
        store.create(&memory(id, session)).await.unwrap();
        store
            .upsert_chunks(id, vec![vec![0.5f32; 384]])
            .await
            .unwrap();
    }
    let store = MemoryStore::open(&a).await.unwrap();
    store.reindex().await.unwrap();
    assert_whole(&store, true, "a reindex in A").await;
}

#[cfg(unix)]
#[test]
fn a_checkout_key_gives_its_path_back() {
    use std::os::unix::ffi::OsStrExt;
    for bytes in [&b"/home/me/repo"[..], b"/caf\xe9/repo", b"/path-bytes:zz"] {
        let path = Path::new(std::ffi::OsStr::from_bytes(bytes));
        assert_eq!(key_path(&checkout_key(path).unwrap()), path);
    }
}

/// A clone deleted from a plain folder under `/media` looks unmounted for
/// ever. Forgetting it changes the record and nothing else.
#[cfg(unix)]
#[tokio::test]
async fn a_forgotten_checkout_no_longer_holds_the_index() {
    let tmp = TempDir::new().unwrap();
    let (a, b, data) = two_clones(&tmp).await;
    let state_path = data.join(paths::INDEX_STATE_FILE);
    let unplugged = "/media/nobody-here/usb/repo";
    let mut state = crate::index_state::load(&state_path)
        .await
        .unwrap()
        .unwrap();
    state.checkouts.insert(unplugged.into(), false);
    crate::index_state::save(&state_path, &state).await.unwrap();

    let store = MemoryStore::open(&a).await.unwrap();
    for (path, why) in [
        (Path::new("/media/nobody-here/other"), "recorded: "),
        (&a, "in use"),
        (&b, "can be read"),
    ] {
        let err = store.forget_checkout(path, true).await.unwrap_err();
        assert!(err.to_string().contains(why), "{err}");
    }
    let err = store.list_source_session_links().await.unwrap_err();
    assert!(
        err.to_string()
            .contains(&format!("projects forget-checkout '{unplugged}'")),
        "{err}"
    );

    // Not all its memories are in the index: the refusal above was the only
    // thing that kept the copies they cite.
    let gone = Path::new(unplugged);
    let asked = store.forget_checkout(gone, false).await.unwrap();
    assert_eq!(asked, Forgotten::NeedsConsent);
    assert!(store.list_source_session_links().await.is_err());
    let done = store.forget_checkout(gone, true).await.unwrap();
    assert_eq!(done, Forgotten::Done);
    assert_whole(&store, true, "nothing is removed yet").await;
    let after = crate::index_state::load(&state_path)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(after.checkouts.len(), 2, "{:?}", after.checkouts);
    std::fs::remove_dir_all(&b).unwrap();
    store.reindex().await.unwrap();
    assert_eq!(store.list_ids().await.unwrap(), [A_ID]);
}

/// A checkout on a mount that hangs (a dead NFS server) makes a read wait
/// once, briefly, and stops every removal.
#[tokio::test]
async fn a_hanging_checkout_does_not_block_a_read() {
    let tmp = TempDir::new().unwrap();
    let (a, b, _) = two_clones(&tmp).await;
    let store = MemoryStore::open(&a).await.unwrap();
    *HANGING_DIR.lock().unwrap() = Some(std::fs::canonicalize(&b).unwrap());
    let cfg = IndexConfig::default();
    let read = tokio::time::timeout(PROBE_WAIT * 5, store.check_staleness(&cfg));
    assert_eq!(read.await.expect("a bounded read").unwrap(), None);
    // The stuck look is still there: the next one does not wait for it.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let again = Instant::now();
    store
        .check_staleness(&IndexConfig::default())
        .await
        .unwrap();
    assert!(again.elapsed() < PROBE_WAIT, "{:?}", again.elapsed());
    assert!(store.held_elsewhere().await.unwrap().covers("any"));
    *HANGING_DIR.lock().unwrap() = None;
}

/// The pin check asks for the size of every file, which can take longer than
/// a read may wait.
#[tokio::test]
async fn the_pin_check_waits_for_a_slow_listing() {
    let tmp = TempDir::new().unwrap();
    let (a, b, _) = two_clones(&tmp).await;
    let store = MemoryStore::open(&a).await.unwrap();
    let slow = paths::memories_dir(&std::fs::canonicalize(&b).unwrap());
    *HANGING_DIR.lock().unwrap() = Some(slow);
    std::thread::spawn(|| {
        std::thread::sleep(PROBE_WAIT + Duration::from_millis(500));
        *HANGING_DIR.lock().unwrap() = None;
    });
    assert_eq!(store.list_source_session_links().await.unwrap().len(), 2);
}

/// A slow look at the only clone must not make it another checkout.
#[tokio::test]
async fn a_store_is_never_its_own_other_checkout() {
    let tmp = TempDir::new().unwrap();
    let a = clone_dir(tmp.path(), "a");
    let store = MemoryStore::init(&a, &registry::FileRegistry::global().unwrap())
        .await
        .unwrap();
    *HANGING_DIR.lock().unwrap() = Some(std::fs::canonicalize(&a).unwrap());
    let conflict = store.checkout_conflict().await;
    *HANGING_DIR.lock().unwrap() = None;
    assert_eq!(conflict, None);
}

/// "No file here" decides what a query leaves out.
#[tokio::test]
async fn a_memory_directory_that_does_not_list_is_an_error() {
    let tmp = TempDir::new().unwrap();
    let store = MemoryStore::init(tmp.path(), &registry::InMemoryRegistry::new())
        .await
        .unwrap();
    let dir = paths::memories_dir(tmp.path());
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(store.local_file_ids().await.unwrap().is_empty());
    std::fs::write(&dir, "not a directory").unwrap();
    assert!(store.local_file_ids().await.is_err());
}

/// Another clone whose store became a link is refused by every open, so
/// nothing is listed or read through the link here either: its memories are
/// unknown, which removes nothing.
#[cfg(unix)]
#[tokio::test]
async fn a_linked_store_of_another_checkout_is_not_read() {
    let tmp = TempDir::new().unwrap();
    let (a, b, _) = two_clones(&tmp).await;
    let real = tmp.path().join("elsewhere");
    std::fs::rename(b.join(".engramdb"), &real).unwrap();
    std::os::unix::fs::symlink(&real, b.join(".engramdb")).unwrap();
    std::fs::remove_dir_all(real.join("memories")).unwrap();

    let store = MemoryStore::open(&a).await.unwrap();
    let state = store.index_state().await;
    let others = store.other_checkouts(state.as_ref()).await.unwrap();
    assert!(others.live.is_empty(), "{others:?}");
    assert_eq!(others.unreadable.len(), 1, "{others:?}");
    store.reindex().await.unwrap();
    assert_eq!(store.list_ids().await.unwrap(), [A_ID, B_ID]);
}

#[tokio::test]
async fn a_listing_names_only_the_memories_of_its_own_clone() {
    let tmp = TempDir::new().unwrap();
    let (a, b, data) = two_clones(&tmp).await;
    for (dir, id) in [(&a, A_ID), (&b, B_ID)] {
        let store = MemoryStore::open(dir).await.unwrap();
        assert_eq!(store.list_ids().await.unwrap(), [A_ID, B_ID]);
        let rows = store.list_filterable_here().await.unwrap();
        assert_eq!(rows.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), [id]);
        let rows = store.list_summary_here().await.unwrap();
        assert_eq!(rows.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), [id]);
    }

    let id = data.file_name().unwrap().to_str().unwrap().to_owned();
    assert_eq!(data_dir_use(&id, &data).await, DataDirUse::InUse);
    std::fs::remove_dir_all(&a).unwrap();
    assert_eq!(
        data_dir_use(&id, &data).await,
        DataDirUse::InUse,
        "b is still there"
    );
    std::fs::remove_dir_all(&b).unwrap();
    assert_eq!(data_dir_use(&id, &data).await, DataDirUse::Gone);
}
