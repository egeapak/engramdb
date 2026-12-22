//! In-process tests of the LMDB foundation. The multi-process cases (two
//! writers, killed writers and readers, growth under a reader in another
//! process) are in `process_tests.rs`.

use std::path::Path;

use super::codec;
use super::env::{layout_error, LayoutError, Tables};
use super::env::{EnvOptions, LmdbEnv, Opened, LAYOUT_KEY, START_MAP_SIZE};
use super::spec::{EnvClass, EnvSpec, Step, INDEX, TELEMETRY};

/// A 2 MiB map: a multiple of every platform's page size, and small enough
/// that a few writes outgrow it.
pub(super) const SMALL_MAP: usize = 2 << 20;

pub(super) fn small() -> EnvOptions {
    EnvOptions {
        map_size: SMALL_MAP,
        ..EnvOptions::default()
    }
}

static DERIVED_V1: EnvSpec = EnvSpec {
    dir: "t",
    tables: &["rows"],
    layout: 1,
    class: EnvClass::Derived,
    migrations: &[],
};

static DERIVED_V2: EnvSpec = EnvSpec {
    layout: 2,
    ..DERIVED_V1
};

static KEPT_V1: EnvSpec = EnvSpec {
    dir: "k",
    tables: &["rows", "other"],
    layout: 1,
    class: EnvClass::Kept,
    migrations: &[],
};

/// Layout 2 doubles every value of `rows` and leaves `other` alone.
fn double_rows(wtxn: &mut heed::RwTxn<'_>, tables: &Tables) -> heed::Result<()> {
    let rows = tables.get("rows").expect("created");
    let all: Vec<(Vec<u8>, Vec<u8>)> = rows
        .iter(wtxn)?
        .map(|kv| kv.map(|(k, v)| (k.to_vec(), v.to_vec())))
        .collect::<heed::Result<_>>()?;
    for (k, v) in all {
        rows.put(wtxn, &k, &[v.clone(), v].concat())?;
    }
    Ok(())
}

static KEPT_V2: EnvSpec = EnvSpec {
    layout: 2,
    migrations: &[Step::Rewrite(double_rows)],
    ..KEPT_V1
};

pub(super) fn put(env: &LmdbEnv, table: &'static str, key: &[u8], value: &[u8]) {
    env.write("test put", |w, t| t.get(table).unwrap().put(w, key, value))
        .unwrap();
}

pub(super) fn get(env: &LmdbEnv, table: &'static str, key: &[u8]) -> Option<Vec<u8>> {
    env.read("test get", |r, t| match t.get(table) {
        Some(db) => Ok(db.get(r, key)?.map(<[u8]>::to_vec)),
        None => Ok(None),
    })
    .unwrap()
}

fn count(env: &LmdbEnv, table: &'static str) -> u64 {
    env.read("test count", |r, t| match t.get(table) {
        Some(db) => db.len(r),
        None => Ok(0),
    })
    .unwrap()
}

fn set_layout(env: &LmdbEnv, layout: u32) {
    env.write("test layout", |w, t| {
        t.meta().unwrap().put(w, LAYOUT_KEY, &layout.to_be_bytes())
    })
    .unwrap();
}

#[test]
fn a_writable_open_creates_owner_only_folders_and_stamps_the_layout() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("store").join("db");
    let (env, opened) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    assert_eq!(opened, Opened::Created);
    assert!(env.is_writable());
    assert_eq!(env.layout().unwrap(), Some(INDEX.layout));
    assert!(db.join("index").join("data.mdb").is_file());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for dir in [db.clone(), db.join("index")] {
            let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700, "{}", dir.display());
        }
    }
    for table in INDEX.tables {
        assert_eq!(count(&env, table), 0, "{table}");
    }
    drop(env);
    let (_env, opened) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    assert_eq!(opened, Opened::Existing);
}

#[test]
fn one_folder_has_one_open_copy_and_reopens_after_the_last_handle() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (a, _) = LmdbEnv::open_writable(&db, &TELEMETRY).unwrap();
    // A second open in the same process shares the copy (heed itself would
    // refuse a second open of the path).
    let (b, opened) = LmdbEnv::open_writable(&db, &TELEMETRY).unwrap();
    assert_eq!(opened, Opened::Existing);
    let c = LmdbEnv::open_read_only(&db, &TELEMETRY).unwrap().unwrap();
    assert_eq!(a.path(), b.path());
    put(&a, "hook_events", b"k", b"v");
    assert_eq!(get(&c, "hook_events", b"k").as_deref(), Some(&b"v"[..]));
    // The same folder by another spelling is the same copy.
    let d = LmdbEnv::open_read_only(&db.join("..").join("db"), &TELEMETRY)
        .unwrap()
        .unwrap();
    assert_eq!(d.path(), a.path());
    drop(d);
    drop((a, b, c));
    // Closed: the next open opens a new copy and sees the data.
    for _ in 0..20 {
        let (d, opened) = LmdbEnv::open_writable(&db, &TELEMETRY).unwrap();
        assert_eq!(opened, Opened::Existing);
        assert_eq!(get(&d, "hook_events", b"k").as_deref(), Some(&b"v"[..]));
    }
}

// Windows refuses to delete a folder whose data file is mapped, so the
// case cannot arise there.
#[cfg(unix)]
#[test]
fn a_folder_deleted_and_created_again_is_never_served_by_the_old_copy() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (a, _) = LmdbEnv::open_writable(&db, &TELEMETRY).unwrap();
    put(&a, "hook_events", b"k", b"v");
    assert!(!a.is_replaced());
    // `projects delete --purge` while a long-lived process (the daemon)
    // still holds the copy.
    std::fs::remove_dir_all(&db).unwrap();
    assert!(a.is_replaced(), "a deleted folder");
    // The store is created again: the open is refused rather than handing
    // out the old copy, whose file no path names any more.
    let err = LmdbEnv::open_writable(&db, &TELEMETRY).unwrap_err();
    assert!(format!("{err:#}").contains("replaced"), "{err:#}");
    // Once the old handles are gone, the new folder opens, empty.
    drop(a);
    let (b, opened) = LmdbEnv::open_writable(&db, &TELEMETRY).unwrap();
    assert_eq!(opened, Opened::Created);
    assert_eq!(get(&b, "hook_events", b"k"), None);
    assert!(!b.is_replaced());
}

#[test]
fn threads_opening_and_dropping_one_folder_never_see_a_second_copy() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    LmdbEnv::open_writable(&db, &TELEMETRY).unwrap();
    std::thread::scope(|s| {
        for t in 0..8u8 {
            let db = &db;
            s.spawn(move || {
                for i in 0..25u8 {
                    let (env, _) = LmdbEnv::open_writable(db, &TELEMETRY).unwrap();
                    put(&env, "stats_events", &[t, i], b"x");
                }
            });
        }
    });
    let env = LmdbEnv::open_read_only(&db, &TELEMETRY).unwrap().unwrap();
    assert_eq!(count(&env, "stats_events"), 8 * 25);
}

#[test]
fn a_read_only_open_creates_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    assert!(LmdbEnv::open_read_only(&db, &INDEX).unwrap().is_none());
    assert!(!db.exists(), "a read-only open made the db folder");
    std::fs::create_dir_all(db.join("index")).unwrap();
    assert!(LmdbEnv::open_read_only(&db, &INDEX).unwrap().is_none());
    let entries: Vec<_> = std::fs::read_dir(db.join("index")).unwrap().collect();
    assert!(entries.is_empty(), "a read-only open wrote {entries:?}");
}

#[test]
fn a_read_only_handle_reads_and_cannot_write() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    {
        let (env, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
        put(&env, "memories", b"id", b"row");
    }
    let env = LmdbEnv::open_read_only(&db, &INDEX).unwrap().unwrap();
    assert!(!env.is_writable());
    assert_eq!(get(&env, "memories", b"id").as_deref(), Some(&b"row"[..]));
    let generation = env.generation().unwrap();
    let err = env
        .write("test put", |w, t| {
            t.get("memories").unwrap().put(w, b"x", b"y")
        })
        .unwrap_err();
    assert!(err.to_string().contains("read-only"), "{err}");
    assert_eq!(env.generation().unwrap(), generation);
}

#[test]
fn a_read_only_handle_finds_tables_a_writer_creates_later() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    // An environment with a data file but no tables: a writer that died
    // between LMDB's own setup and ours.
    std::fs::create_dir_all(db.join("index")).unwrap();
    {
        // SAFETY: a test-only open of a fresh folder no handle has open; it
        // is dropped (closed) before the registry opens the folder.
        let env = unsafe {
            heed::EnvOpenOptions::new()
                .read_txn_without_tls()
                .open(db.join("index"))
                .unwrap()
        };
        env.write_txn().unwrap().commit().unwrap();
    }
    let reader = LmdbEnv::open_read_only(&db, &INDEX).unwrap().unwrap();
    assert_eq!(get(&reader, "memories", b"id"), None);
    assert_eq!(reader.generation().unwrap(), 0);
    let (writer, opened) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    assert_eq!(opened, Opened::Created);
    put(&writer, "memories", b"id", b"row");
    assert_eq!(
        get(&reader, "memories", b"id").as_deref(),
        Some(&b"row"[..])
    );
}

#[test]
fn every_committed_write_moves_the_generation_and_nothing_else_does() {
    let tmp = tempfile::tempdir().unwrap();
    let (env, _) = LmdbEnv::open_writable(&tmp.path().join("db"), &INDEX).unwrap();
    let start = env.generation().unwrap();
    assert!(start >= 1, "the setup transaction counts");
    put(&env, "memories", b"a", b"1");
    put(&env, "memories", b"b", b"2");
    assert_eq!(env.generation().unwrap(), start + 2);
    get(&env, "memories", b"a");
    assert_eq!(env.generation().unwrap(), start + 2, "a read moved it");
    // A failed write commits nothing: neither its rows nor the counter.
    let err = env
        .write("test fail", |w, t| {
            t.get("memories").unwrap().put(w, b"c", b"3")?;
            Err::<(), _>(heed::Error::Encoding("refused".into()))
        })
        .unwrap_err();
    assert!(err.to_string().contains("refused"), "{err}");
    assert_eq!(get(&env, "memories", b"c"), None);
    assert_eq!(env.generation().unwrap(), start + 2);
}

#[test]
fn a_full_map_grows_and_the_write_lands() {
    let tmp = tempfile::tempdir().unwrap();
    let (env, _) = LmdbEnv::open_writable_with(&tmp.path().join("db"), &INDEX, &small()).unwrap();
    assert_eq!(env.map_size(), SMALL_MAP);
    let value = vec![7u8; 256 << 10];
    // One transaction bigger than the whole map, then many small ones.
    let mut runs = 0;
    env.write("test big", |w, t| {
        runs += 1;
        let db = t.get("vectors").unwrap();
        for i in 0..24u32 {
            db.put(w, &i.to_be_bytes(), &value)?;
        }
        Ok(())
    })
    .unwrap();
    assert!(runs > 1, "the write never hit a full map");
    for i in 24..40u32 {
        put(&env, "vectors", &i.to_be_bytes(), &value);
    }
    assert!(env.map_size() >= 16 * SMALL_MAP / 2, "{}", env.map_size());
    assert_eq!(count(&env, "vectors"), 40);
    // A new copy keeps the grown size the file records.
    let grown = env.map_size();
    let path = tmp.path().join("db");
    drop(env);
    let (env, _) = LmdbEnv::open_writable_with(&path, &INDEX, &small()).unwrap();
    assert_eq!(env.map_size(), grown);
}

#[test]
fn a_newer_layout_is_refused_and_never_stamped_down() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    {
        let (env, _) = LmdbEnv::open_writable(&db, &DERIVED_V1).unwrap();
        put(&env, "rows", b"a", b"1");
        set_layout(&env, 7);
    }
    let err = LmdbEnv::open_writable(&db, &DERIVED_V1).unwrap_err();
    assert_eq!(
        layout_error(&err),
        Some(&LayoutError::Ahead {
            env: "t",
            found: 7,
            supported: 1
        })
    );
    let err = LmdbEnv::open_read_only(&db, &DERIVED_V1).unwrap_err();
    assert!(matches!(
        layout_error(&err),
        Some(LayoutError::Ahead { .. })
    ));
    // Nothing was cleared or stamped: a binary that knows layout 7 reads on.
    static DERIVED_V7: EnvSpec = EnvSpec {
        layout: 7,
        ..DERIVED_V1
    };
    let (env, opened) = LmdbEnv::open_writable(&db, &DERIVED_V7).unwrap();
    assert_eq!(opened, Opened::Existing);
    assert_eq!(get(&env, "rows", b"a").as_deref(), Some(&b"1"[..]));
}

#[test]
fn a_behind_derived_environment_is_cleared_for_a_rebuild() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    {
        let (env, _) = LmdbEnv::open_writable(&db, &DERIVED_V1).unwrap();
        put(&env, "rows", b"a", b"1");
    }
    // A reader with the new layout refuses the old one until a writer updates it.
    let err = LmdbEnv::open_read_only(&db, &DERIVED_V2).unwrap_err();
    assert_eq!(
        layout_error(&err),
        Some(&LayoutError::Behind {
            env: "t",
            found: 1,
            current: 2
        })
    );
    let (env, opened) = LmdbEnv::open_writable(&db, &DERIVED_V2).unwrap();
    assert_eq!(opened, Opened::Cleared { from: 1 });
    assert_eq!(count(&env, "rows"), 0);
    assert_eq!(env.layout().unwrap(), Some(2));
    drop(env);
    // The old binary now finds a newer layout and leaves it alone.
    let err = LmdbEnv::open_writable(&db, &DERIVED_V1).unwrap_err();
    assert!(matches!(
        layout_error(&err),
        Some(LayoutError::Ahead { .. })
    ));
}

static DERIVED_TWO: EnvSpec = EnvSpec {
    dir: "d",
    tables: &["rows", "vectors"],
    layout: 1,
    class: EnvClass::Derived,
    migrations: &[],
};

/// Layout 2 rewrites `rows` in place: nothing is lost or owed.
static DERIVED_TWO_V2: EnvSpec = EnvSpec {
    layout: 2,
    migrations: &[Step::Rewrite(double_rows)],
    ..DERIVED_TWO
};

/// Layout 3 cannot rewrite `rows`: it clears them and keeps the vectors.
fn rebuild_rows(wtxn: &mut heed::RwTxn<'_>, tables: &Tables) -> heed::Result<()> {
    tables.clear_for_rebuild(wtxn, &["rows"])
}

static DERIVED_TWO_V3: EnvSpec = EnvSpec {
    layout: 3,
    migrations: &[Step::Rewrite(double_rows), Step::Rewrite(rebuild_rows)],
    ..DERIVED_TWO
};

/// Layout 2 with no way to keep anything.
static DERIVED_TWO_REBUILD: EnvSpec = EnvSpec {
    layout: 2,
    migrations: &[Step::Rebuild],
    ..DERIVED_TWO
};

fn rebuild_pending(env: &LmdbEnv) -> bool {
    env.read("test pending", |r, t| {
        Ok(t.meta()
            .unwrap()
            .get(r, super::env::REBUILD_PENDING_KEY)?
            .is_some())
    })
    .unwrap()
}

#[test]
fn a_behind_derived_environment_keeps_what_its_steps_keep() {
    let tmp = tempfile::tempdir().unwrap();
    let fill = |db: &Path| {
        let (env, _) = LmdbEnv::open_writable(db, &DERIVED_TWO).unwrap();
        put(&env, "rows", b"a", b"1");
        put(&env, "vectors", b"a", b"v");
    };
    // A rewrite keeps every row and owes nothing.
    let db = tmp.path().join("rewrite").join("db");
    fill(&db);
    let (env, opened) = LmdbEnv::open_writable(&db, &DERIVED_TWO_V2).unwrap();
    assert_eq!(opened, Opened::Migrated { from: 1 });
    assert_eq!(get(&env, "rows", b"a").as_deref(), Some(&b"11"[..]));
    assert_eq!(get(&env, "vectors", b"a").as_deref(), Some(&b"v"[..]));
    assert!(!rebuild_pending(&env));
    drop(env);
    // Two steps run in order; the second clears the rows and keeps the
    // vectors, and the rebuild is owed.
    let db = tmp.path().join("partial").join("db");
    fill(&db);
    let (env, opened) = LmdbEnv::open_writable(&db, &DERIVED_TWO_V3).unwrap();
    assert_eq!(opened, Opened::Migrated { from: 1 });
    assert_eq!(count(&env, "rows"), 0);
    assert_eq!(get(&env, "vectors", b"a").as_deref(), Some(&b"v"[..]));
    assert!(rebuild_pending(&env));
    assert_eq!(env.layout().unwrap(), Some(3));
    drop(env);
    // A rebuild step clears everything.
    let db = tmp.path().join("rebuild").join("db");
    fill(&db);
    let (env, opened) = LmdbEnv::open_writable(&db, &DERIVED_TWO_REBUILD).unwrap();
    assert_eq!(opened, Opened::Cleared { from: 1 });
    assert_eq!(count(&env, "rows") + count(&env, "vectors"), 0);
    assert!(rebuild_pending(&env));
}

#[test]
fn a_kept_environment_refuses_a_layout_it_has_no_step_for() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    {
        let (env, _) = LmdbEnv::open_writable(&db, &KEPT_V2).unwrap();
        put(&env, "rows", b"a", b"1");
        set_layout(&env, 0);
    }
    let err = LmdbEnv::open_writable(&db, &KEPT_V2).unwrap_err();
    assert!(matches!(
        layout_error(&err),
        Some(LayoutError::Unreadable { .. })
    ));
}

#[test]
fn a_behind_kept_environment_is_migrated_once() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    {
        let (env, _) = LmdbEnv::open_writable(&db, &KEPT_V1).unwrap();
        put(&env, "rows", b"a", b"1");
        put(&env, "other", b"a", b"1");
    }
    let (env, opened) = LmdbEnv::open_writable(&db, &KEPT_V2).unwrap();
    assert_eq!(opened, Opened::Migrated { from: 1 });
    assert_eq!(get(&env, "rows", b"a").as_deref(), Some(&b"11"[..]));
    assert_eq!(get(&env, "other", b"a").as_deref(), Some(&b"1"[..]));
    drop(env);
    let (env, opened) = LmdbEnv::open_writable(&db, &KEPT_V2).unwrap();
    assert_eq!(opened, Opened::Existing);
    assert_eq!(get(&env, "rows", b"a").as_deref(), Some(&b"11"[..]));
}

#[test]
fn a_network_file_system_is_refused_before_anything_is_created() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let options = EnvOptions {
        network_check: |_: &Path| Some("nfs"),
        ..EnvOptions::default()
    };
    let err = LmdbEnv::open_writable_with(&db, &INDEX, &options).unwrap_err();
    assert!(
        err.to_string().contains("network file system (nfs)"),
        "{err}"
    );
    assert!(!db.exists());
    // A reader takes a slot in lock.mdb too: refused the same way.
    LmdbEnv::open_writable(&db, &INDEX).unwrap();
    let err = LmdbEnv::open_read_only_with(&db, &INDEX, &options).unwrap_err();
    assert!(
        err.to_string().contains("network file system (nfs)"),
        "{err}"
    );
}

#[test]
fn a_stale_table_refresh_never_drops_handles_a_setup_stored() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (writer, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    // A read-only refresh that opened before the setup finished stores fewer
    // tables; the handles the setup stored must survive it.
    writer.shared_for_test().store_empty_tables_for_test();
    put(&writer, "memories", b"id", b"row");
    assert_eq!(
        get(&writer, "memories", b"id").as_deref(),
        Some(&b"row"[..])
    );
}

#[test]
fn values_written_with_the_codec_read_back() {
    let tmp = tempfile::tempdir().unwrap();
    let (env, _) = LmdbEnv::open_writable(&tmp.path().join("db"), &TELEMETRY).unwrap();
    let key = codec::event_key(1_766_000_000_000_000, b"event-id");
    let value = ("hook".to_string(), 12.5f64, Some(true));
    let bytes = codec::encode(&value).unwrap();
    put(&env, "hook_events", &key, &bytes);
    let back: (String, f64, Option<bool>) = env
        .read("test decode", |r, t| {
            let raw = t.get("hook_events").unwrap().get(r, &key)?.unwrap();
            codec::decode(raw)
        })
        .unwrap();
    assert_eq!(back, value);
}

/// D11's open question for Windows: the map is address space, so a new
/// environment with the 1 GiB map must not take 1 GiB of disk. mdb.master
/// maps a Windows file with `SEC_RESERVE` and grows it as pages are written;
/// this runs on every platform (CI's Windows and macOS jobs include it).
#[test]
fn a_new_environment_takes_little_disk() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (env, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    assert_eq!(env.map_size(), START_MAP_SIZE);
    put(&env, "memories", b"id", &[1u8; 4096]);
    let len = std::fs::metadata(db.join("index").join("data.mdb"))
        .unwrap()
        .len();
    assert!(len < 16 << 20, "data.mdb is {len} bytes with a 1 GiB map");
}

#[tokio::test]
async fn a_read_only_index_that_is_behind_says_so_and_returns_nothing() {
    use super::memories::{mark_rebuild_pending_for_test, LmdbIndex};
    use crate::error::StorageError;
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("store").join("db");
    let writer = LmdbIndex::new(&db, 4).await.unwrap();
    assert_eq!(writer.count().await.unwrap(), 0);
    drop(writer);

    // A rebuild owed: a read-only handle refuses its reads, and says the
    // index is behind, also when the rebuild was recorded after its open.
    let reader = LmdbIndex::open_existing(&db, 4).await.unwrap().unwrap();
    assert!(!reader.memories_schema_was_behind());
    mark_rebuild_pending_for_test(&db);
    assert!(reader.memories_schema_was_behind());
    let err = StorageError::index("count")(reader.count().await.unwrap_err());
    assert!(err.is_index_behind(), "{err}");
    // A writable handle reads on (it is the one that rebuilds).
    let writer = LmdbIndex::new(&db, 4).await.unwrap();
    assert_eq!(writer.count().await.unwrap(), 0);
    writer.schema_rebuilt().await.unwrap();
    assert!(!reader.memories_schema_was_behind());
    assert_eq!(reader.count().await.unwrap(), 0);
    drop((reader, writer));

    // An older layout: the read-only open itself is refused as behind.
    {
        let (env, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
        set_layout(&env, 0);
    }
    let err = StorageError::index("open")(LmdbIndex::open_existing(&db, 4).await.unwrap_err());
    assert!(err.is_index_behind(), "{err}");
    // Other failures are not "behind".
    assert!(!StorageError::index("x")(anyhow::anyhow!("disk")).is_index_behind());
}

fn failing_step(_: &mut heed::RwTxn<'_>, _: &Tables) -> heed::Result<()> {
    Err(heed::Error::Mdb(heed::MdbError::Incompatible))
}

static DERIVED_TWO_FAILS: EnvSpec = EnvSpec {
    layout: 2,
    migrations: &[Step::Rewrite(failing_step)],
    ..DERIVED_TWO
};

static KEPT_FAILS: EnvSpec = EnvSpec {
    layout: 2,
    migrations: &[Step::Rewrite(failing_step)],
    ..KEPT_V1
};

#[test]
fn a_failed_rewrite_clears_a_derived_environment_and_refuses_a_kept_one() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("derived").join("db");
    {
        let (env, _) = LmdbEnv::open_writable(&db, &DERIVED_TWO).unwrap();
        put(&env, "rows", b"a", b"1");
        put(&env, "vectors", b"a", b"v");
    }
    // Refusing would refuse every writable open for good: it is rebuilt.
    let (env, opened) = LmdbEnv::open_writable(&db, &DERIVED_TWO_FAILS).unwrap();
    assert_eq!(opened, Opened::Cleared { from: 1 });
    assert_eq!(count(&env, "rows") + count(&env, "vectors"), 0);
    assert!(rebuild_pending(&env));
    assert_eq!(env.layout().unwrap(), Some(2));
    drop(env);

    let db = tmp.path().join("kept").join("db");
    {
        let (env, _) = LmdbEnv::open_writable(&db, &KEPT_V1).unwrap();
        put(&env, "rows", b"a", b"1");
    }
    assert!(LmdbEnv::open_writable(&db, &KEPT_FAILS).is_err());
    // Nothing was written: the old binary reads on.
    let (env, opened) = LmdbEnv::open_writable(&db, &KEPT_V1).unwrap();
    assert_eq!(opened, Opened::Existing);
    assert_eq!(get(&env, "rows", b"a").as_deref(), Some(&b"1"[..]));
}

#[test]
fn a_write_is_refused_once_a_newer_binary_moved_the_layout_on() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (env, _) = LmdbEnv::open_writable(&db, &DERIVED_V1).unwrap();
    put(&env, "rows", b"a", b"1");
    // As a newer binary's open does, in another process, while this
    // handle stays open.
    set_layout(&env, 2);
    let err = env
        .write("test put", |w, t| t.get("rows").unwrap().put(w, b"b", b"2"))
        .unwrap_err();
    assert_eq!(
        layout_error(&err),
        Some(&LayoutError::Ahead {
            env: "t",
            found: 2,
            supported: 1
        })
    );
    assert_eq!(get(&env, "rows", b"b"), None);
}

pub(super) fn data_len(db: &Path) -> u64 {
    std::fs::metadata(db.join("index").join("data.mdb"))
        .unwrap()
        .len()
}

/// Writes 2,000 values of 4 KiB, then deletes all but `keep` of them: a
/// file of about 8 MiB that is nearly all free pages.
pub(super) fn fill_and_empty(env: &LmdbEnv, keep: u32) {
    env.write("test fill", |w, t| {
        let db = t.get("memories").unwrap();
        for i in 0u32..2000 {
            db.put(w, &i.to_be_bytes(), &[7u8; 4096])?;
        }
        Ok(())
    })
    .unwrap();
    env.write("test empty", |w, t| {
        let db = t.get("memories").unwrap();
        for i in keep..2000 {
            db.delete(w, &i.to_be_bytes())?;
        }
        Ok(())
    })
    .unwrap();
}

#[test]
fn worth_compacting_needs_a_large_file_a_quarter_free() {
    use super::env::{worth_compacting, COMPACT_MIN_FILE};
    let big = COMPACT_MIN_FILE * 4;
    assert!(worth_compacting(big, big - big / 4));
    assert!(!worth_compacting(big, big - big / 4 + 1));
    assert!(!worth_compacting(COMPACT_MIN_FILE - 1, 0));
    assert!(worth_compacting(COMPACT_MIN_FILE, 0));
}

#[test]
fn a_marked_environment_is_compacted_at_the_next_open_nobody_else_holds() {
    use super::env::COMPACT_WANTED;
    super::env::allow_compaction();
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (env, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    fill_and_empty(&env, 3);
    let (file, used) = env.space().unwrap();
    assert_eq!(file, data_len(&db));
    assert!(used * 4 < file, "used {used} of {file}");
    let before = file;
    let marker = db.join("index").join(COMPACT_WANTED);

    // Maintenance marks it; an open while this process still has it open
    // compacts nothing.
    env.note_compaction().unwrap();
    assert!(marker.is_file());
    let (again, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    drop(again);
    assert_eq!(data_len(&db), before);
    drop(env);

    // Another process holding the environment: the lock is busy, the file
    // and the marker stay.
    let lock = std::fs::File::open(db.join("index").join("open.lock")).unwrap();
    lock.lock_shared().unwrap();
    let (env, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    drop(env);
    assert_eq!(data_len(&db), before);
    assert!(marker.is_file());
    drop(lock);

    // Nobody else: the open compacts, the rows are all there. Retried: under
    // `cargo test` on Linux (not nextest), a child another test spawns holds
    // a copy of this process's `open.lock` descriptors between its fork and
    // its exec.
    let mut env = None;
    for _ in 0..50 {
        let (opened, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
        if !marker.exists() {
            env = Some(opened);
            break;
        }
        drop(opened);
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let env = env.expect("compacted");
    let after = data_len(&db);
    assert!(after * 4 < before, "{before} -> {after}");
    assert!(!marker.exists());
    assert!(!db.join("index").join("data.mdb.compact").exists());
    assert_eq!(count(&env, "memories"), 3);
    assert_eq!(
        get(&env, "memories", &2u32.to_be_bytes()),
        Some(vec![7u8; 4096])
    );
    assert_eq!(env.layout().unwrap(), Some(INDEX.layout));
    // It writes on after the swap.
    put(&env, "memories", b"next", b"v");
    assert_eq!(get(&env, "memories", b"next"), Some(b"v".to_vec()));
    // Nothing left worth compacting: maintenance takes the marker away.
    env.note_compaction().unwrap();
    assert!(!marker.exists());
}

#[test]
fn a_marker_on_a_full_environment_is_dropped_without_a_copy() {
    use super::env::COMPACT_WANTED;
    super::env::allow_compaction();
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (env, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    fill_and_empty(&env, 2000);
    let marker = db.join("index").join(COMPACT_WANTED);
    env.note_compaction().unwrap();
    assert!(!marker.exists(), "a full file is not marked");
    drop(env);
    std::fs::write(&marker, b"").unwrap();
    let before = data_len(&db);
    let (env, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    assert!(!marker.exists());
    assert_eq!(data_len(&db), before);
    assert_eq!(count(&env, "memories"), 2000);
}

#[tokio::test]
async fn index_space_names_each_environment_that_exists() {
    use super::memories::LmdbIndex;
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("store").join("db");
    let index = LmdbIndex::new(&db, 4).await.unwrap();
    let spaces = index.index_space().await.unwrap();
    let names: Vec<_> = spaces.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["index"]);
    let index_space = &spaces[0];
    assert!(index_space.free_bytes <= index_space.file_bytes);
    assert!(!index_space.compaction_due);
}

/// LM-3: an interrupted copy leaves a file that lacks pages it uses. Read
/// through the map it ends the process with `SIGBUS`; the open refuses it.
#[test]
fn a_file_cut_short_is_refused_before_its_map_is_read() {
    for (spec, reindex) in [(&INDEX, true), (&TELEMETRY, false)] {
        let tmp = tempfile::TempDir::new().unwrap();
        let db = tmp.path().join("db");
        let table = spec.tables[0];
        let (env, _) = LmdbEnv::open_writable_with(&db, spec, &small()).unwrap();
        for i in 0..200u32 {
            put(&env, table, &i.to_be_bytes(), &[1; 1000]);
        }
        drop(env);
        let data = db.join(spec.dir).join("data.mdb");
        let whole = std::fs::read(&data).unwrap();
        for keep in [whole.len() / 2, 20_000] {
            std::fs::write(&data, &whole[..keep]).unwrap();
            for err in [
                LmdbEnv::open_read_only_with(&db, spec, &small())
                    .map(|_| ())
                    .unwrap_err(),
                LmdbEnv::open_writable_with(&db, spec, &small())
                    .map(|_| ())
                    .unwrap_err(),
            ] {
                let text = format!("{err:#}");
                assert!(text.contains("cut short"), "{text}");
                // The resolved path: Windows temp folders have a short name.
                let named = data.canonicalize().unwrap();
                assert!(text.contains(&named.display().to_string()), "{text}");
                // Only a derived file's error offers the rebuild.
                assert_eq!(err.is_index_damaged(), reindex, "{text}");
                assert_eq!(text.contains("Run `engramdb reindex`"), reindex, "{text}");
            }
        }
        // The refused opens changed nothing: the whole file still reads.
        std::fs::write(&data, &whole).unwrap();
        let (env, _) = LmdbEnv::open_writable_with(&db, spec, &small()).unwrap();
        assert_eq!(count(&env, table), 200);
    }
}

/// A page a transaction takes at the end of the file and gives back before
/// its commit is counted but never written, so a healthy file can be shorter
/// than its last page. It is not refused.
#[test]
fn a_short_file_whose_missing_pages_are_free_opens() {
    let tmp = tempfile::TempDir::new().unwrap();
    let db = tmp.path().join("db");
    let (env, _) = LmdbEnv::open_writable_with(&db, &TELEMETRY, &small()).unwrap();
    // Free pages for the commit's own needs, so it takes none past the big
    // value's.
    for _ in 0..3 {
        put(&env, "stats_events", b"small", &[1; 20_000]);
    }
    env.write("take and give back", |w, t| {
        let table = t.get("stats_events").unwrap();
        table.put(w, b"kept", b"v")?;
        table.put(w, b"big", &[1; 200_000])?;
        table.delete(w, b"big").map(|_| ())
    })
    .unwrap();
    drop(env);
    let data = db.join(TELEMETRY.dir).join("data.mdb");
    let len = std::fs::metadata(&data).unwrap().len();
    let (env, _) = LmdbEnv::open_writable_with(&db, &TELEMETRY, &small()).unwrap();
    assert_eq!(get(&env, "stats_events", b"kept").unwrap(), b"v");
    // Windows extends the file in steps, so there it need not be short.
    let last = env.last_page() as u64;
    assert!(
        cfg!(windows) || len < (last + 1) * env.page_size(),
        "not a short file: {len}, {last}"
    );
}
