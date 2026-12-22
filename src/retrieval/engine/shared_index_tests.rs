//! A query in one of two clones that share an index: the other one's rows
//! have no file here and must not take the places of the ones that do.

use super::*;
use crate::storage::FileRegistry;
use crate::types::{MemoryType, Provenance};
use std::path::{Path, PathBuf};

fn clone_dir(parent: &Path, name: &str) -> PathBuf {
    let dir = parent.join(name);
    std::fs::create_dir_all(dir.join(".git")).unwrap();
    std::fs::write(
        dir.join(".git/config"),
        "[remote \"origin\"]\n\turl = https://github.com/example/shared-index.git\n",
    )
    .unwrap();
    dir
}

fn zebra(content: &str, criticality: f64) -> Memory {
    let mut m = Memory::new(MemoryType::Decision, content, content, Provenance::human());
    m.criticality = criticality;
    m
}

fn text(max: usize) -> RetrievalQuery {
    RetrievalQuery {
        mode: RetrievalMode::Filter,
        query: Some("zebra".into()),
        max_results: Some(max),
        ..Default::default()
    }
}

fn scope_only(max: usize) -> RetrievalQuery {
    RetrievalQuery {
        mode: RetrievalMode::Rank,
        max_results: Some(max),
        ..Default::default()
    }
}

async fn assert_answers(engine: &RetrievalEngine, id: &str, label: &str) {
    for query in [text(5), scope_only(5)] {
        let r = engine.query(&query).await.unwrap();
        let got: Vec<&str> = r.memories.iter().map(|m| m.memory.id.as_str()).collect();
        assert_eq!(got, [id], "{label}: {:?}", query.mode);
        assert_eq!(r.total, 1, "{label}: {:?}", query.mode);
    }
}

#[tokio::test]
async fn the_other_clones_rows_do_not_crowd_out_a_match_here() {
    let tmp = tempfile::TempDir::new().unwrap();
    let registry = FileRegistry::global().unwrap();
    let a = clone_dir(tmp.path(), "a");
    let b = clone_dir(tmp.path(), "b");
    let engine_at = |store| RetrievalEngine::new(store, EngramConfig::default());

    let store_a = MemoryStore::init(&a, &registry).await.unwrap();
    let mine = zebra("a zebra was once seen near some other thing entirely", 0.1);
    store_a.create(&mine).await.unwrap();
    // A handle from before B exists, as the daemon keeps one.
    let early = engine_at(store_a);

    let store_b = MemoryStore::init(&b, &registry).await.unwrap();
    let theirs: Vec<Memory> = (0..22).map(|_| zebra("zebra", 1.0)).collect();
    store_b.create_batch(&theirs).await.unwrap();

    assert_answers(&early, &mine.id, "opened before the clone").await;
    let engine = engine_at(MemoryStore::open(&a).await.unwrap());
    assert_answers(&engine, &mine.id, "opened after it").await;
    let engine = engine_at(MemoryStore::open_read_only(&a).await.unwrap());
    assert_answers(&engine, &mine.id, "read-only").await;

    // A memory of both clones whose file is gone here is B's row now.
    let copy = &theirs[0];
    let from = crate::storage::paths::memory_path(&b, &copy.id)
        .await
        .unwrap();
    let to = crate::storage::paths::memories_dir(&a).join(from.file_name().unwrap());
    std::fs::copy(&from, &to).unwrap();
    let store = MemoryStore::open(&a).await.unwrap();
    store.reindex().await.unwrap();
    let engine = engine_at(store);
    let r = engine.query(&text(5)).await.unwrap();
    assert_eq!((r.memories.len(), r.total), (2, 2));
    std::fs::remove_file(&to).unwrap();
    assert_answers(&engine, &mine.id, "a file deleted here").await;

    // In B nothing of A's is counted either.
    let engine = engine_at(MemoryStore::open(&b).await.unwrap());
    let r = engine.query(&text(5)).await.unwrap();
    assert_eq!((r.memories.len(), r.total), (5, 22));
}
