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
            .join(format!("{derived}.arrow"))
            .exists());
    }
    assert!(out
        .join("tables")
        .join(&store.project_id)
        .join("memory_events.arrow")
        .is_file());
    // A second backup into the same directory is refused.
    assert!(backup(&registry, &out).await.is_err());

    // Lose the machine.
    drop(store);
    drop(global);
    empty_dir(&data);
    empty_dir(&config);
    std::fs::remove_dir_all(paths::project_dir(&project)).unwrap();

    let restored = restore(&registry, &out, None).await.unwrap();
    assert_eq!(restored.checkouts_restored, vec![project.clone()]);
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
        if path.starts_with("lancedb") || path.starts_with("oplog/feed") {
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
    assert!(restore(&registry, &out, None).await.is_err());
}

#[test]
fn the_store_walk_leaves_out_the_index_and_the_feed() {
    assert!(skip_in_store(Path::new("lancedb")));
    assert!(skip_in_store(Path::new("oplog/feed")));
    assert!(!skip_in_store(Path::new("oplog")));
    assert!(!skip_in_store(Path::new("oplog/memory.jsonl")));
    assert!(!skip_in_store(Path::new("transcripts/lancedb")));
    assert!(!skip_in_store(Path::new("personal")));
}

#[test]
fn a_manifest_of_another_format_is_refused() {
    let tmp = TempDir::new().unwrap();
    let m = Manifest {
        format: FORMAT + 1,
        created_at: chrono::Utc::now(),
        version: "9.9.9".into(),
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
