//! The repair of a damaged index file (LM-2).

use super::*;
use engram_types::Provenance;
use tempfile::TempDir;

const ID: &str = "018f2a1b-3c4d-7e5f-8a9b-0000000000c1";
const STAMP: &str = r#"{"at":"2026-12-01T00:00:00Z"}"#;

/// A store with one memory, vectors, 0.11's import record and a
/// conversation index beside it. No handle is left open.
async fn imported_store(tmp: &TempDir) -> (String, PathBuf) {
    let registry = registry::InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &registry).await.unwrap();
    let mut m = Memory::new(MemoryType::Decision, "s", "c", Provenance::human());
    m.id = ID.to_owned();
    store.create(&m).await.unwrap();
    store
        .upsert_chunks(ID, vec![vec![0.5f32; 384]])
        .await
        .unwrap();
    store
        .index
        .set_lance_import_stamp_for_test(STAMP)
        .await
        .unwrap();
    let id = store.project_id.clone();
    let db = crate::backend::index_dir(&paths::store_data_dir(&id).unwrap().join("lancedb"));
    drop(store);
    drop(
        crate::backend::lmdb::conversations::LmdbConversationIndex::open_at(&db, 4)
            .await
            .unwrap(),
    );
    // The writable open that copies the record.
    drop(MemoryStore::open(tmp.path()).await.unwrap());
    (id, db)
}

/// Every page but the two meta pages reads as zeros: the file opens, and
/// the first look at a table fails.
fn zero_the_pages(file: &Path) {
    let mut bytes = std::fs::read(file).unwrap();
    bytes[2 * 4096..].fill(0);
    std::fs::write(file, bytes).unwrap();
}

fn zero_the_file(file: &Path) {
    let len = std::fs::metadata(file).unwrap().len();
    std::fs::write(file, vec![0u8; len as usize]).unwrap();
}

async fn open_error(dir: &Path) -> StorageError {
    MemoryStore::open(dir).await.map(|_| ()).unwrap_err()
}

#[tokio::test]
async fn a_damaged_index_is_moved_aside_and_built_again() {
    for damage in [zero_the_pages, zero_the_file] {
        let tmp = TempDir::new().unwrap();
        let (id, db) = imported_store(&tmp).await;
        let conversations = std::fs::read(db.join("conversations/data.mdb")).unwrap();
        let data = db.join("index/data.mdb");
        damage(&data);
        let damaged = std::fs::read(&data).unwrap();

        let err = open_error(tmp.path()).await;
        assert!(err.is_index_damaged(), "{err:#}");
        let aside = MemoryStore::rebuild_damaged_index(&id, &err)
            .await
            .unwrap()
            .expect("moved aside");
        assert_eq!(std::fs::read(&aside).unwrap(), damaged);

        // Two opens: the record must outlive the rebuild it owes, too.
        for _ in 0..2 {
            let store = MemoryStore::open(tmp.path()).await.unwrap();
            assert_eq!(store.list_ids().await.unwrap(), [ID]);
            assert_eq!(store.index.import_stamp_at_open(), Some(STAMP));
        }
        assert_eq!(
            std::fs::read(db.join("conversations/data.mdb")).unwrap(),
            conversations
        );
        // The same error again finds another file and does nothing.
        let again = MemoryStore::rebuild_damaged_index(&id, &err).await.unwrap();
        assert_eq!(again, None);
        let store = MemoryStore::open(tmp.path()).await.unwrap();
        assert_eq!(store.list_ids().await.unwrap(), [ID]);
    }
}

/// Moving the file from under a process that maps it would leave that
/// process writing into a file nobody reads.
#[tokio::test]
async fn a_damaged_index_another_process_has_open_is_left_alone() {
    let tmp = TempDir::new().unwrap();
    let (id, db) = imported_store(&tmp).await;
    let data = db.join("index/data.mdb");
    zero_the_file(&data);
    let err = open_error(tmp.path()).await;
    let lock = std::fs::File::open(db.join("index/open.lock")).unwrap();
    lock.lock_shared().unwrap();
    let refused = MemoryStore::rebuild_damaged_index(&id, &err)
        .await
        .unwrap_err();
    assert!(format!("{refused:#}").contains("still has it open"));
    assert!(data.exists());
    assert!(!db.join("index/data.mdb.damaged").exists());
    lock.unlock().unwrap();
    assert!(MemoryStore::rebuild_damaged_index(&id, &err)
        .await
        .unwrap()
        .is_some());
}

/// The conversations hold summaries and the telemetry counts that nothing
/// can build again.
#[tokio::test]
async fn a_damaged_kept_environment_is_never_moved() {
    let tmp = TempDir::new().unwrap();
    let (id, db) = imported_store(&tmp).await;
    let data = db.join("conversations/data.mdb");
    zero_the_file(&data);
    let err = crate::backend::lmdb::conversations::LmdbConversationIndex::open_at(&db, 4)
        .await
        .map(|_| ())
        .unwrap_err();
    assert!(format!("{err:#}").contains("damaged"), "{err:#}");
    assert!(!crate::error::damaged_index_in(err.as_ref()));
    let moved = MemoryStore::rebuild_damaged_index(&id, err.as_ref())
        .await
        .unwrap();
    assert_eq!(moved, None);
    assert!(data.exists());
}

/// Deleting `db/` deletes what 0.11 imported, so its record must not come
/// back from the copy.
#[tokio::test]
async fn the_import_record_does_not_outlive_a_deleted_db_folder() {
    let tmp = TempDir::new().unwrap();
    let (id, db) = imported_store(&tmp).await;
    let state = paths::store_data_dir(&id)
        .unwrap()
        .join(paths::INDEX_STATE_FILE);
    let copy = || {
        std::fs::read_to_string(&state)
            .unwrap()
            .contains("2026-12-01")
    };
    assert!(copy());
    std::fs::remove_dir_all(&db).unwrap();
    drop(MemoryStore::open(tmp.path()).await.unwrap());
    assert!(!copy());
}

/// `reindex --discard-index`: the file goes aside although nothing said it is
/// damaged, and nothing reads it first.
#[tokio::test]
async fn an_index_is_discarded_unread_and_built_again() {
    let tmp = TempDir::new().unwrap();
    let (id, db) = imported_store(&tmp).await;
    let data = db.join("index/data.mdb");
    let conversations = std::fs::read(db.join("conversations/data.mdb")).unwrap();
    // Random bytes, as LMDB must never see them.
    let mut noise = 0x9e37_79b9_u32;
    let bytes: Vec<u8> = (0..std::fs::metadata(&data).unwrap().len())
        .map(|_| {
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            noise.to_le_bytes()[0]
        })
        .collect();
    std::fs::write(&data, &bytes).unwrap();

    let aside = MemoryStore::discard_index(&id).await.unwrap().unwrap();
    assert_eq!(std::fs::read(&aside).unwrap(), bytes);
    let store = MemoryStore::open(tmp.path()).await.unwrap();
    assert_eq!(store.list_ids().await.unwrap(), [ID]);
    assert_eq!(store.index.import_stamp_at_open(), Some(STAMP));
    assert_eq!(
        std::fs::read(db.join("conversations/data.mdb")).unwrap(),
        conversations
    );
    drop(store);
    // A second time: the first file stays.
    let again = MemoryStore::discard_index(&id).await.unwrap().unwrap();
    assert_ne!(again, aside);
    assert_eq!(std::fs::read(&aside).unwrap(), bytes);
    std::fs::remove_file(&data).unwrap();
    assert_eq!(MemoryStore::discard_index(&id).await.unwrap(), None);

    // A project that has no store gets no data directory.
    let none = "00000000deadbeef";
    assert_eq!(MemoryStore::discard_index(none).await.unwrap(), None);
    assert!(!paths::store_data_dir(none).unwrap().exists());
}
