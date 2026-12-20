//! In-process tests of the LMDB foundation. The multi-process cases (two
//! writers, killed writers and readers, growth under a reader in another
//! process) are in `process_tests.rs`.

use std::path::Path;

use super::codec;
use super::env::{layout_error, LayoutError, Tables};
use super::env::{EnvOptions, LmdbEnv, Opened, LAYOUT_KEY, START_MAP_SIZE};
use super::spec::{EnvClass, EnvSpec, INDEX, TELEMETRY};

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
    migrations: &[double_rows],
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
