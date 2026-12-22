use super::*;
use crate::storage::telemetry::memory_events::Surface;
use crate::storage::FileRegistry;
use crate::types::{Memory, MemoryType, Provenance};
use tempfile::TempDir;

fn memory(id: &str, summary: &str) -> Memory {
    let mut m = Memory::new(
        MemoryType::Decision,
        summary,
        format!("{summary}: the content"),
        Provenance::human(),
    );
    m.id = id.into();
    m
}

/// Every file under `dir`, relative, with its bytes.
fn files(dir: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut std::collections::BTreeMap<PathBuf, Vec<u8>>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(root, &p, out);
            } else {
                out.insert(
                    p.strip_prefix(root).unwrap().to_path_buf(),
                    std::fs::read(&p).unwrap(),
                );
            }
        }
    }
    let mut out = Default::default();
    walk(dir, dir, &mut out);
    out
}

fn empty_dir(dir: &Path) {
    // Windows refuses to delete a mapped file: the process's kept LMDB
    // handles go first.
    crate::storage::release_index_handles();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            std::fs::remove_dir_all(&p).unwrap();
        } else {
            std::fs::remove_file(&p).unwrap();
        }
    }
}

#[tokio::test]
async fn a_backup_restores_into_an_empty_machine() {
    let registry = FileRegistry::new(paths::registry_path().unwrap());
    let tmp = TempDir::new().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let store = MemoryStore::init(&project, &registry).await.unwrap();
    store.create(&memory("m1", "first decision")).await.unwrap();
    store
        .create(&memory("m2", "second decision"))
        .await
        .unwrap();
    let global = MemoryStore::open_global().await.unwrap();
    global.create(&memory("g1", "a global rule")).await.unwrap();

    // Usage: some events drained into the table, one still in the log.
    crate::ops::usage::record_fetched(&store, "m1", Surface::Cli, Some("s1")).await;
    crate::ops::usage::record_fetched(&store, "m1", Surface::Cli, Some("s2")).await;
    crate::ops::usage::maintain_memory_events(&store).await;
    crate::ops::usage::record_fetched(&store, "m2", Surface::Cli, Some("s3")).await;
    let usage =
        crate::storage::telemetry::usage::load_current_usage(&store.project_dir, &store.project_id)
            .await
            .unwrap();
    assert!(!usage.by_memory.is_empty());

    // A transcript copy.
    let transcripts = paths::transcript_archive_dir(&store.project_id).unwrap();
    std::fs::create_dir_all(&transcripts).unwrap();
    std::fs::write(
        transcripts.join("s1.jsonl.zst"),
        b"\x28\xb5\x2f\xfd copy bytes",
    )
    .unwrap();

    let data = paths::global_data_dir().unwrap();
    let config = paths::global_config_dir().unwrap();
    let checkout_before = files(&paths::project_dir(&project));
    let personal_before = files(&data.join("projects").join(&store.project_id));
    let global_before = files(&data.join("global").join(".engramdb"));
    let registry_before = std::fs::read(paths::registry_path().unwrap()).unwrap();

    let out = tmp.path().join("backup");
    let report = backup(&registry, &out).await.unwrap();
    assert_eq!(report.checkouts, 1);
    assert!(report.stores >= 2, "{report:?}");
    assert!(out.join("manifest.json").is_file());
    // The derived tables stay out.
    for derived in backup_tables::DERIVED_TABLES {
        assert!(!out
            .join("tables")
            .join(&store.project_id)
            .join(format!("{derived}.{}", backup_tables::DUMP_EXTENSION))
            .exists());
    }
    assert!(out
        .join("tables")
        .join(&store.project_id)
        .join(format!("memory_events.{}", backup_tables::DUMP_EXTENSION))
        .is_file());
    // A second backup into the same directory is refused.
    assert!(backup(&registry, &out).await.is_err());

    // Lose the machine.
    drop(store);
    drop(global);
    empty_dir(&data);
    empty_dir(&config);
    std::fs::remove_dir_all(paths::project_dir(&project)).unwrap();

    let restored = restore(&registry, &out, None, None, false).await.unwrap();
    // The registry keeps the canonical path (`/private/var/…` on macOS,
    // `\\?\C:\…` on Windows), not the spelling `TempDir` gave.
    assert_eq!(
        restored.checkouts_restored,
        vec![std::fs::canonicalize(&project).unwrap()]
    );
    assert!(restored.checkouts_skipped.is_empty(), "{restored:?}");
    let mut reindexed = restored.reindexed.clone();
    reindexed.sort();
    let mut want = vec![
        (paths::GLOBAL_PROJECT_ID.to_string(), 1),
        (
            registry.load().await.unwrap().projects[0]
                .project_id
                .clone(),
            2,
        ),
    ];
    want.sort();
    assert_eq!(reindexed, want, "{restored:?}");

    // Every file is back, byte for byte.
    assert_eq!(files(&paths::project_dir(&project)), checkout_before);
    let store = MemoryStore::open(&project).await.unwrap();
    let personal_after = files(&data.join("projects").join(&store.project_id));
    for (path, bytes) in &personal_before {
        if path.starts_with("lancedb")
            || path.starts_with("db")
            || path.starts_with("oplog/feed")
            || path.extension().is_some_and(|e| e == "lock")
        {
            continue;
        }
        assert_eq!(personal_after.get(path), Some(bytes), "{}", path.display());
    }
    assert_eq!(files(&data.join("global").join(".engramdb")).len(), {
        global_before.len()
    });
    assert_eq!(
        std::fs::read(paths::registry_path().unwrap()).unwrap(),
        registry_before
    );

    // The index is rebuilt and the usage counts are the same.
    let mut ids = store.list_ids().await.unwrap();
    ids.sort();
    assert_eq!(ids, vec!["m1", "m2"]);
    assert_eq!(store.get("m1").await.unwrap().summary, "first decision");
    let global = MemoryStore::open_global().await.unwrap();
    assert_eq!(global.list_ids().await.unwrap(), vec!["g1"]);
    let usage_after =
        crate::storage::telemetry::usage::load_current_usage(&store.project_dir, &store.project_id)
            .await
            .unwrap();
    assert_eq!(usage_after.by_memory, usage.by_memory);

    // A second restore is refused: the machine holds stores now.
    assert!(restore(&registry, &out, None, None, false).await.is_err());
}

#[test]
fn the_store_walk_leaves_out_the_index_and_the_feed() {
    // On LMDB `lancedb/` is copied: until the phase-3 import it holds an
    // upgraded store's only copy of its conversations and telemetry.
    assert_eq!(
        skip_in_store(Path::new("lancedb")),
        crate::storage::INDEX_BACKEND == "lance"
    );
    assert!(skip_in_store(Path::new("db")));
    assert!(!skip_in_store(Path::new("transcripts/db")));
    assert!(skip_in_store(Path::new("index_state.toml")));
    assert!(!skip_in_store(Path::new("personal/index_state.toml")));
    assert!(skip_in_store(Path::new("oplog/feed")));
    assert!(!skip_in_store(Path::new("oplog")));
    assert!(!skip_in_store(Path::new("oplog/memory.jsonl")));
    assert!(!skip_in_store(Path::new("transcripts/lancedb")));
    assert!(!skip_in_store(Path::new("personal")));
    assert!(skip_in_store(Path::new("write.lock")));
    assert!(skip_in_store(Path::new("lancedb_x/memory_usage.lock")));
}

/// A project with two memories in a checkout under `tmp`, registered in
/// `registry`.
async fn a_project(tmp: &Path, registry: &dyn RegistryBackend) -> (PathBuf, MemoryStore) {
    let project = tmp.join("project");
    std::fs::create_dir_all(&project).unwrap();
    let store = MemoryStore::init(&project, registry).await.unwrap();
    store.create(&memory("m1", "first decision")).await.unwrap();
    store
        .create(&memory("m2", "second decision"))
        .await
        .unwrap();
    (project, store)
}

/// macOS and Windows put the config and the data in one folder: the backup
/// copies the data once and the config files once, and restores.
#[tokio::test]
async fn a_shared_config_and_data_directory_is_copied_once() {
    let data = paths::global_data_dir().unwrap();
    std::fs::create_dir_all(&data).unwrap();
    let dirs = Dirs {
        data: data.clone(),
        config: data.clone(),
        registry_file: data.join("registry.json"),
    };
    let registry = FileRegistry::new(dirs.registry_file.clone());
    let tmp = TempDir::new().unwrap();
    let (project, store) = a_project(tmp.path(), &registry).await;
    std::fs::write(data.join("config.toml"), "[daemon]\nenabled = false\n").unwrap();

    let out = tmp.path().join("backup");
    backup_with(&registry, &out, &dirs).await.unwrap();
    assert!(out.join("config/config.toml").is_file());
    assert!(out.join("config/registry.json").is_file());
    assert!(!out.join("config/projects").exists());
    assert!(!out.join("data/config.toml").exists());
    assert!(!out.join("data/registry.json").exists());
    assert!(!out.join("data/registry.json.lock").exists());

    drop(store);
    empty_dir(&data);
    let restored = restore_with(&registry, &out, None, None, true, &dirs)
        .await
        .unwrap();
    assert_eq!(restored.checkouts_skipped.len(), 1, "{restored:?}");
    let store = MemoryStore::open(&project).await.unwrap();
    let mut ids = store.list_ids().await.unwrap();
    ids.sort();
    assert_eq!(ids, vec!["m1", "m2"]);
    assert_eq!(
        std::fs::read_to_string(data.join("config.toml")).unwrap(),
        "[daemon]\nenabled = false\n"
    );
}

/// A file of the backup that is already on the machine refuses the restore
/// before anything is written, and a checkout that is not on the machine
/// gets no directory made for it.
#[tokio::test]
async fn a_restore_checks_every_destination_first() {
    let dirs = Dirs::current().unwrap();
    let registry = FileRegistry::new(dirs.registry_file.clone());
    let tmp = TempDir::new().unwrap();
    let (project, store) = a_project(tmp.path(), &registry).await;
    std::fs::create_dir_all(dirs.data.join("sync")).unwrap();
    std::fs::write(dirs.data.join("sync/device_id"), "device-a").unwrap();
    let out = tmp.path().join("backup");
    backup_with(&registry, &out, &dirs).await.unwrap();

    drop(store);
    empty_dir(&dirs.data);
    empty_dir(&dirs.config);
    std::fs::remove_dir_all(&project).unwrap();
    // Another device id is already here.
    std::fs::create_dir_all(dirs.data.join("sync")).unwrap();
    std::fs::write(dirs.data.join("sync/device_id"), "device-b").unwrap();
    let err = restore_with(&registry, &out, None, None, false, &dirs)
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("device_id"), "{err}");
    assert!(!dirs.data.join("projects").exists(), "nothing written");
    assert!(!dirs.registry_file.exists(), "nothing written");

    std::fs::remove_file(dirs.data.join("sync/device_id")).unwrap();
    let restored = restore_with(&registry, &out, None, None, false, &dirs)
        .await
        .unwrap();
    assert!(restored.checkouts_restored.is_empty());
    assert_eq!(restored.checkouts_skipped.len(), 1, "{restored:?}");
    assert!(
        !project.exists(),
        "no directory made for a missing checkout"
    );
}

/// A symbolic link or a FIFO in a checkout's `.engramdb/state/` is not
/// followed or read.
#[cfg(unix)]
#[tokio::test]
async fn a_checkout_link_or_fifo_is_not_followed() {
    let dirs = Dirs::current().unwrap();
    let registry = FileRegistry::new(dirs.registry_file.clone());
    let tmp = TempDir::new().unwrap();
    let (project, _store) = a_project(tmp.path(), &registry).await;
    let secret = tmp.path().join("secret.txt");
    std::fs::write(&secret, "not for the backup").unwrap();
    let state = paths::project_dir(&project).join("state");
    std::fs::create_dir_all(&state).unwrap();
    std::os::unix::fs::symlink(&secret, state.join("harvest_ledger.jsonl")).unwrap();
    let fifo = state.join("hook_stats.jsonl");
    let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);

    let out = tmp.path().join("backup");
    let report = backup_with(&registry, &out, &dirs).await.unwrap();
    let copied = out.join("checkouts/0/state");
    assert!(!copied.join("harvest_ledger.jsonl").exists());
    assert!(!copied.join("hook_stats.jsonl").exists());
    assert!(report.skipped.len() >= 2, "{report:?}");
}

#[cfg(unix)]
#[tokio::test]
async fn the_backup_is_owner_only() {
    use std::os::unix::fs::PermissionsExt;
    let dirs = Dirs::current().unwrap();
    let registry = FileRegistry::new(dirs.registry_file.clone());
    let tmp = TempDir::new().unwrap();
    let (_project, store) = a_project(tmp.path(), &registry).await;
    crate::ops::usage::record_fetched(&store, "m1", Surface::Cli, Some("s1")).await;
    crate::ops::usage::maintain_memory_events(&store).await;
    let out = tmp.path().join("backup");
    backup_with(&registry, &out, &dirs).await.unwrap();
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&out.join("manifest.json")), 0o600);
    let tables = out.join("tables").join(&store.project_id);
    assert_eq!(mode(&out.join("tables")), 0o700);
    assert_eq!(mode(&tables), 0o700);
    assert_eq!(
        mode(&tables.join(format!("memory_events.{}", backup_tables::DUMP_EXTENSION))),
        0o600
    );
}

#[test]
fn a_manifest_of_another_format_is_refused() {
    let tmp = TempDir::new().unwrap();
    let m = Manifest {
        format: FORMAT + 1,
        created_at: chrono::Utc::now(),
        version: "9.9.9".into(),
        index_backend: None,
        stores: vec![],
        checkouts: vec![],
    };
    std::fs::write(
        tmp.path().join("manifest.json"),
        serde_json::to_vec(&m).unwrap(),
    )
    .unwrap();
    let err = read_manifest(tmp.path()).unwrap_err().to_string();
    assert!(err.contains("format"), "{err}");
}

/// Format 1 is what 0.10 and earlier wrote (LanceDB, no `index_backend`):
/// still read. The LMDB build writes format 2, which 0.10 refuses, so a 0.10
/// restore never drops an LMDB backup's tables without a word; the LanceDB
/// build still writes format 1.
#[test]
fn a_format_1_backup_is_read_and_format_2_is_written() {
    let tmp = TempDir::new().unwrap();
    let write = |format: u32, backend: Option<&str>| {
        let m = Manifest {
            format,
            created_at: chrono::Utc::now(),
            version: "0.10.0".into(),
            index_backend: backend.map(str::to_owned),
            stores: vec![],
            checkouts: vec![],
        };
        std::fs::write(
            tmp.path().join("manifest.json"),
            serde_json::to_vec(&m).unwrap(),
        )
        .unwrap();
    };
    assert_eq!(FORMAT, 2);
    let lmdb = crate::storage::INDEX_BACKEND == "lmdb";
    assert_eq!(writes_format(), if lmdb { 2 } else { 1 });
    write(1, None);
    // Both builds read a LanceDB backup.
    read_manifest(tmp.path()).unwrap();
    // A pre-release LMDB build wrote format 1 with its backend named.
    write(1, Some("lmdb"));
    assert_eq!(read_manifest(tmp.path()).is_ok(), lmdb);
    write(0, None);
    assert!(read_manifest(tmp.path()).is_err());
}

#[tokio::test]
async fn a_restore_until_a_time_rewinds_the_logs_and_asks_devices_to_follow() {
    let registry = FileRegistry::new(paths::registry_path().unwrap());
    let tmp = TempDir::new().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut store = MemoryStore::init(&project, &registry).await.unwrap();
    let project_id = store.project_id.clone();
    let key = StoreKey::project(&store.project_id).unwrap();
    let dir = oplog::oplog_dir(&key).unwrap();
    let device = oplog::load_or_create_device_id(&oplog::device_id_path().unwrap()).unwrap();
    let log = OpLog::open(&dir, key, device, oplog::OplogOptions::default()).unwrap();
    store.attach_sync(crate::storage::store::sync::StoreSync::shared(log));

    store.create(&memory("m1", "kept as it was")).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let until = Utc::now();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    store.create(&memory("m2", "made later")).await.unwrap();
    store
        .update_with("m1", |m| {
            m.summary = "edited later".into();
            Ok(())
        })
        .await
        .unwrap();

    let data = paths::global_data_dir().unwrap();
    let config = paths::global_config_dir().unwrap();
    let out = tmp.path().join("backup");
    backup(&registry, &out).await.unwrap();
    drop(store);
    empty_dir(&data);
    empty_dir(&config);
    std::fs::remove_dir_all(paths::project_dir(&project)).unwrap();

    // A time after the backup was taken is refused before anything is
    // written: devices sent changes after it that no log here holds.
    let late = Utc::now() + chrono::Duration::hours(1);
    let err = restore(&registry, &out, None, Some(late), false)
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("after the backup was taken"), "{err}");
    assert!(
        !non_empty_dir(&data.join("projects")),
        "a refused restore wrote"
    );

    let restored = restore(&registry, &out, None, Some(until), false)
        .await
        .unwrap();
    assert!(
        restored
            .rewound
            .iter()
            .any(|(id, n)| *id == project_id && *n == 2),
        "{restored:?}"
    );
    let store = MemoryStore::open(&project).await.unwrap();
    assert_eq!(store.get("m1").await.unwrap().summary, "kept as it was");
    assert!(store.get("m2").await.is_err());

    // The log holds the state at that time and nothing later.
    let log = OpLog::open(
        &dir,
        StoreKey::project(&store.project_id).unwrap(),
        device,
        Default::default(),
    )
    .unwrap();
    let state = log.fold().unwrap();
    assert!(!state.memories.contains_key("m2"));
    // The next numbering a server starts is followed; a later one is not.
    let feed = oplog::feed::Feed::open(&dir, 1 << 20, 30).unwrap();
    assert!(feed.follows());
    drop(feed);
    let feed = oplog::feed::Feed::open(&dir, 1 << 20, 30).unwrap();
    assert!(feed.follows(), "the same numbering stays followed");
    drop(feed);
    // A lost feed starts a new numbering, which is not followed.
    std::fs::remove_dir_all(dir.join("feed")).unwrap();
    let feed = oplog::feed::Feed::open(&dir, 1 << 20, 30).unwrap();
    assert!(!feed.follows(), "a later numbering is not");
}

/// A backed-up op log whose snapshot already folded ops past `--until`
/// cannot be rewound to it: the restore is refused before anything is
/// written, naming the store, instead of restoring a later state than the
/// one asked for.
#[tokio::test]
async fn a_restore_until_a_time_a_snapshot_folded_past_is_refused() {
    let registry = FileRegistry::new(paths::registry_path().unwrap());
    let tmp = TempDir::new().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut store = MemoryStore::init(&project, &registry).await.unwrap();
    let project_id = store.project_id.clone();
    let key = StoreKey::project(&store.project_id).unwrap();
    let dir = oplog::oplog_dir(&key).unwrap();
    let device = oplog::load_or_create_device_id(&oplog::device_id_path().unwrap()).unwrap();
    let log = OpLog::open(&dir, key.clone(), device, oplog::OplogOptions::default()).unwrap();
    store.attach_sync(crate::storage::store::sync::StoreSync::shared(log));

    store.create(&memory("m1", "before the cut")).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let until = Utc::now();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    store.create(&memory("m2", "after the cut")).await.unwrap();
    drop(store);

    // Compact as if every segment were older than `keep_ops_days`: every
    // op, the one after `until` included, is folded into the snapshot.
    let log = OpLog::open(&dir, key, device, oplog::OplogOptions::default()).unwrap();
    let days = u64::from(oplog::OplogOptions::default().keep_ops_days) + 1;
    let now_ms = u64::try_from(Utc::now().timestamp_millis()).unwrap();
    log.compact_at(now_ms + days * 24 * 60 * 60 * 1000).unwrap();
    drop(log);
    let cut = oplog::snapshot_cut_in(&dir).unwrap().expect("a snapshot");
    assert!(
        cut.physical_ms > u64::try_from(until.timestamp_millis()).unwrap(),
        "the snapshot folded the op after the cut"
    );

    let data = paths::global_data_dir().unwrap();
    let config = paths::global_config_dir().unwrap();
    let out = tmp.path().join("backup");
    backup(&registry, &out).await.unwrap();
    empty_dir(&data);
    empty_dir(&config);
    std::fs::remove_dir_all(paths::project_dir(&project)).unwrap();

    let err = restore(&registry, &out, None, Some(until), false)
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("cannot go back"), "{err}");
    assert!(err.contains(&project_id), "names the store: {err}");
    assert!(
        !non_empty_dir(&data.join("projects")),
        "a refused restore wrote"
    );
    assert!(
        !paths::registry_path().unwrap().exists(),
        "a refused restore wrote the registry"
    );
    assert!(
        !paths::project_dir(&project).exists(),
        "a refused restore wrote the checkout"
    );
}

/// On LMDB a backup carries the memory vectors (plan D14), and the restore's
/// reindex keeps them instead of dropping or re-embedding them.
#[cfg(feature = "store-lmdb")]
#[tokio::test]
async fn the_memory_vectors_come_back_from_a_restore() {
    const { assert!(backup_tables::RESTORES_VECTORS) };
    let registry = FileRegistry::new(paths::registry_path().unwrap());
    let tmp = TempDir::new().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let store = MemoryStore::init(&project, &registry).await.unwrap();
    store.create(&memory("v1", "a decision")).await.unwrap();
    let dims = 384;
    let chunk: Vec<f32> = (0..dims).map(|i| ((i % 7) as f32 - 3.0) / 10.0).collect();
    store
        .upsert_chunks("v1", vec![chunk.clone()])
        .await
        .unwrap();
    let before = store.export_chunks("v1").await.unwrap();
    assert_eq!(before.len(), 1);

    let out = tmp.path().join("backup");
    backup(&registry, &out).await.unwrap();
    assert!(out
        .join("tables")
        .join(&store.project_id)
        .join(format!("vectors.{}", backup_tables::DUMP_EXTENSION))
        .is_file());

    let data = paths::global_data_dir().unwrap();
    let config = paths::global_config_dir().unwrap();
    drop(store);
    empty_dir(&data);
    empty_dir(&config);
    std::fs::remove_dir_all(paths::project_dir(&project)).unwrap();

    let restored = restore(&registry, &out, None, None, false).await.unwrap();
    assert!(restored.tables >= 1, "{restored:?}");
    let store = MemoryStore::open(&project).await.unwrap();
    assert_eq!(store.get("v1").await.unwrap().id, "v1");
    assert_eq!(
        store.export_chunks("v1").await.unwrap(),
        before,
        "the restore's reindex kept the restored vectors"
    );
}

/// A backup records the index backend that wrote it. A restore reads its
/// own backend's backups, and the LMDB build a LanceDB one too (an older
/// release's); anything else is refused before anything is written.
#[tokio::test]
async fn a_backup_of_another_index_backend_is_refused() {
    let tmp = TempDir::new().unwrap();
    let write = |backend: Option<&str>| {
        let m = Manifest {
            format: FORMAT,
            created_at: chrono::Utc::now(),
            version: "0.10.0".into(),
            index_backend: backend.map(str::to_owned),
            stores: vec![],
            checkouts: vec![],
        };
        std::fs::write(
            tmp.path().join("manifest.json"),
            serde_json::to_vec(&m).unwrap(),
        )
        .unwrap();
    };
    let lmdb = crate::storage::INDEX_BACKEND == "lmdb";
    for (backend, readable) in [
        (Some(crate::storage::INDEX_BACKEND), true),
        (Some("lance"), true),
        // Before the field, only LanceDB wrote backups.
        (None, true),
        (Some("lmdb"), lmdb),
        (Some("sqlite"), false),
    ] {
        write(backend);
        match read_manifest(tmp.path()) {
            Ok(_) => assert!(readable, "{backend:?} was read"),
            Err(e) => {
                assert!(!readable, "{backend:?}: {e:#}");
                assert!(e.to_string().contains("index backend"), "{e:#}");
            }
        }
    }
}

/// An older release's (LanceDB) backup restores on LMDB: its Arrow tables
/// go into the stores' `lancedb/` folders and the restore's reindex, which
/// opens each store, imports them; the memories are indexed from the files.
#[cfg(feature = "store-lmdb")]
#[tokio::test]
async fn a_lancedb_backup_restores_on_lmdb() {
    let registry = FileRegistry::new(paths::registry_path().unwrap());
    let tmp = TempDir::new().unwrap();
    let (project, store) = a_project(tmp.path(), &registry).await;
    let id = store.project_id.clone();
    crate::storage::test_support::write_lance_tables(&id, "sess-old", "m1", 384).await;

    // A backup as the LanceDB release wrote it: Arrow tables, no
    // `index_backend`, and no `lancedb/` or `db/` folder under `data/`.
    let out = tmp.path().join("backup");
    backup(&registry, &out).await.unwrap();
    let mut m = read_manifest(&out).unwrap();
    m.index_backend = None;
    for s in &mut m.stores {
        let dump = out.join("tables").join(&s.id);
        std::fs::remove_dir_all(&dump).ok();
        std::fs::create_dir_all(&dump).unwrap();
        s.tables = backup_tables::lance::dump_tables(&s.id, &dump)
            .await
            .unwrap();
    }
    let ours = m.stores.iter().find(|s| s.id == id).unwrap();
    assert!(
        ours.tables.contains(&"conversations".to_owned())
            && ours.tables.contains(&"memory_events".to_owned()),
        "{:?}",
        ours.tables
    );
    std::fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&m).unwrap(),
    )
    .unwrap();
    std::fs::remove_dir_all(out.join("data/projects").join(&id).join("lancedb")).ok();

    let data = paths::global_data_dir().unwrap();
    let config = paths::global_config_dir().unwrap();
    drop(store);
    empty_dir(&data);
    empty_dir(&config);
    std::fs::remove_dir_all(paths::project_dir(&project)).unwrap();

    let restored = restore(&registry, &out, None, None, false).await.unwrap();
    assert!(restored.tables >= 2, "{restored:?}");
    assert!(restored.reindexed.iter().any(|(s, n)| *s == id && *n == 2));
    assert!(
        !restored
            .warnings
            .iter()
            .any(|w| w.contains("LanceDB table")),
        "every restored table was imported: {:?}",
        restored.warnings
    );
    let store = MemoryStore::open(&project).await.unwrap();
    let mut ids = store.list_ids().await.unwrap();
    ids.sort();
    assert_eq!(ids, vec!["m1", "m2"]);
    // The conversation and the usage events came through the import.
    let conv = crate::storage::ConversationIndex::open_existing(&id)
        .await
        .unwrap()
        .expect("the conversations were imported");
    assert_eq!(
        conv.fetch("sess-old")
            .await
            .unwrap()
            .unwrap()
            .summary
            .as_deref(),
        Some("a curated summary")
    );
    let usage = crate::storage::telemetry::usage::load_current_usage(&store.project_dir, &id)
        .await
        .unwrap();
    assert_eq!(
        usage.by_memory["m1"].counts.fetched, 2,
        "{:?}",
        usage.by_memory
    );
    let migration = store.storage_migration().await.unwrap().unwrap();
    assert!(migration.tables.iter().all(|t| !t.failed), "{migration:?}");
}

/// A device's op log on `store`, as sync attaches it.
fn with_log(store: &mut MemoryStore) {
    let key = StoreKey::project(&store.project_id).unwrap();
    let dir = oplog::oplog_dir(&key).unwrap();
    let device = oplog::load_or_create_device_id(&oplog::device_id_path().unwrap()).unwrap();
    let log = OpLog::open(&dir, key, device, oplog::OplogOptions::default()).unwrap();
    store.attach_sync(crate::storage::store::sync::StoreSync::shared(log));
}

/// `m1`, then a time, then `m2`.
async fn two_memories_around_a_time(store: &MemoryStore) -> DateTime<Utc> {
    store.create(&memory("m1", "before")).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let until = Utc::now();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    store.create(&memory("m2", "after")).await.unwrap();
    until
}

/// Restoring on the machine that made the backup, into another data
/// directory: the registry of the backup names the live checkout, which the
/// restore neither rewinds nor reindexes. `--rewrite-checkouts` asks for it.
#[tokio::test]
async fn a_restore_leaves_a_live_checkout_alone_unless_asked() {
    let registry = FileRegistry::new(paths::registry_path().unwrap());
    let tmp = TempDir::new().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut store = MemoryStore::init(&project, &registry).await.unwrap();
    with_log(&mut store);
    let id = store.project_id.clone();
    let until = two_memories_around_a_time(&store).await;
    let out = tmp.path().join("backup");
    backup(&registry, &out).await.unwrap();
    drop(store);
    let live = files(&paths::project_dir(&project));

    // The live data directory plays no part from here on: emptying it is
    // the same as naming another one.
    let data = paths::global_data_dir().unwrap();
    let config = paths::global_config_dir().unwrap();
    for until in [None, Some(until)] {
        empty_dir(&data);
        empty_dir(&config);
        let r = restore(&registry, &out, None, until, false).await.unwrap();
        assert_eq!(files(&paths::project_dir(&project)), live, "{r:?}");
        assert!(r.rewound.is_empty(), "{r:?}");
        assert!(r.reindexed.iter().all(|(s, _)| *s != id), "{r:?}");
        assert!(
            r.warnings
                .iter()
                .any(|w| w.contains(&id) && w.contains("did not write")),
            "{r:?}"
        );
    }

    empty_dir(&data);
    empty_dir(&config);
    let r = restore(&registry, &out, None, Some(until), true)
        .await
        .unwrap();
    assert_eq!(r.rewound, vec![(id, 1)], "{r:?}");
    let store = MemoryStore::open(&project).await.unwrap();
    assert_eq!(store.list_ids().await.unwrap(), vec!["m1"]);
}

/// A server's hosted store: the backup's registry names it in the live
/// server's data directory. The restore works on its own copy and points
/// the restored registry at it.
#[tokio::test]
async fn a_restore_rewinds_its_own_hosted_copy_not_the_live_one() {
    let registry = FileRegistry::new(paths::registry_path().unwrap());
    let tmp = TempDir::new().unwrap();
    let id = "0123456789abcdef";
    let data = paths::global_data_dir().unwrap();
    let config = paths::global_config_dir().unwrap();
    let hosted = paths::hosted_project_dir(id).unwrap();
    paths::ensure_private_dir(hosted.parent().unwrap()).unwrap();
    let mut store = MemoryStore::init(&hosted, &registry).await.unwrap();
    assert_eq!(store.project_id, id);
    with_log(&mut store);
    let until = two_memories_around_a_time(&store).await;
    drop(store);
    // The backup of a server whose data directory is elsewhere: copy the
    // hosted project there and register it at that place.
    let live = tmp.path().join("live-data").join("hosted").join(id);
    crate::storage::release_index_handles();
    let out = tmp.path().join("backup");
    let mut reg = registry.load().await.unwrap();
    copy_tree(&hosted, &live, &|_| false, &mut CopyStats::default()).unwrap();
    reg.projects[0].project_path = live.to_string_lossy().into_owned();
    registry.save(&reg).await.unwrap();
    backup(&registry, &out).await.unwrap();
    let before = files(&live);
    empty_dir(&data);
    empty_dir(&config);

    let r = restore(&registry, &out, None, Some(until), false)
        .await
        .unwrap();
    assert_eq!(files(&live), before, "the live store changed: {r:?}");
    assert_eq!(r.rewound, vec![(id.to_string(), 1)], "{r:?}");
    assert!(r.reindexed.contains(&(id.to_string(), 1)), "{r:?}");
    assert!(r.checkouts_skipped.is_empty(), "{r:?}");
    let entry = registry.load().await.unwrap().projects[0]
        .project_path
        .clone();
    assert_eq!(
        std::fs::canonicalize(entry).unwrap(),
        std::fs::canonicalize(&hosted).unwrap()
    );
    let store = MemoryStore::open(&hosted).await.unwrap();
    assert_eq!(store.list_ids().await.unwrap(), vec!["m1"]);
}
