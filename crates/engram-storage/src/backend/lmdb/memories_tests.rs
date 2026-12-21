//! The LMDB memories index: its answers against an exact model of its writes
//! (int8 search recall against `f32`), tag keys, snapshots, stems, vector
//! widths, the caches, and ids or tags too long for a key. (Until 0.12 the
//! LanceDB index was the reference.)

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use chrono::{DateTime, Duration, Utc};
use engram_types::{
    Decay, DecayStrategy, Epistemic, Generality, Memory, MemoryType, Provenance, ProvenanceSource,
    Status, Visibility,
};

use super::fixtures::{at, vectors, Rng, DIMS};
use super::memories::LmdbIndex;
use crate::index::{ChunkWrite, FilterProjection, IndexEntry, IndexForFiltering};
use engram_types::IndexFilter;

async fn fresh() -> (tempfile::TempDir, LmdbIndex) {
    let tmp = tempfile::TempDir::new().unwrap();
    let lmdb = LmdbIndex::new(&tmp.path().join("db"), DIMS).await.unwrap();
    (tmp, lmdb)
}

/// One generated row. Ids include `_` and `%`, which must not act as
/// patterns in a key prefix.
fn entry(rng: &mut Rng, i: usize) -> IndexEntry {
    let types = [
        MemoryType::Decision,
        MemoryType::Hazard,
        MemoryType::Context,
        MemoryType::Convention,
        MemoryType::Handoff,
    ];
    let mut m = Memory::new(
        *rng.pick(&types),
        format!(
            "summary {i} about {}",
            rng.pick(&["lmdb", "lance", "vectors", "tags"])
        ),
        format!(
            "content {i}: the {} stores {} values",
            rng.pick(&["index", "engine", "daemon"]),
            rng.pick(&["filter", "chunk", "row"])
        ),
        Provenance::human(),
    );
    m.id = match i % 7 {
        0 => format!("0190aaaa-{i:04}-7ccc-8ddd-a_b{i}"),
        1 => format!("0190aaaa-{i:04}-7ccc-8ddd-a%b{i}"),
        _ => format!("0190{:04}-bbbb-7ccc-8ddd-{i:012}", i % 13),
    };
    m.visibility = *rng.pick(&[Visibility::Shared, Visibility::Personal]);
    m.epistemic = *rng.pick(&[Epistemic::Fact, Epistemic::Observation, Epistemic::Decision]);
    m.criticality = *rng.pick(&[0.1, 0.5, 0.9, 0.95, -0.0, f64::NAN]);
    m.confidence = rng.unit();
    m.tags = (0..rng.below(4))
        .map(|_| (*rng.pick(&["db", "perf", "a b", "ünï", "x\"y", ""])).to_owned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    m.physical = (0..rng.below(3))
        .map(|j| format!("src/dir{j}/**"))
        .collect();
    m.logical = (0..rng.below(3))
        .map(|j| format!("storage.part{}", (i + j as usize) % 4))
        .collect();
    m.created_at = at(rng.below(400) as i64, (rng.below(1_000_000) * 1000) as u32);
    m.updated_at = m.created_at + Duration::nanoseconds(rng.below(1 << 40) as i64);
    m.expires_at = match rng.below(3) {
        0 => Some(at(380 + rng.below(40) as i64, 0)),
        _ => None,
    };
    m.invalidated_at = match rng.below(4) {
        0 => Some(at(380 + rng.below(40) as i64, 1)),
        _ => None,
    };
    m.valid_from = (rng.below(3) == 0).then(|| at(rng.below(300) as i64, 7));
    m.verified_at = (rng.below(3) == 0).then(|| at(rng.below(300) as i64, 9));
    m.decay = match rng.below(3) {
        0 => Some(Decay {
            strategy: DecayStrategy::Exponential,
            half_life: Some(Duration::days(30)),
            ttl: None,
            floor: 0.1,
        }),
        1 => Some(Decay {
            strategy: DecayStrategy::Step,
            half_life: None,
            ttl: Some(Duration::days(7)),
            floor: 0.0,
        }),
        _ => None,
    };
    m.audience = (rng.below(4) == 0).then(|| vec!["p1".to_owned(), "group:g".to_owned()]);
    m.source_sessions = (0..rng.below(3)).map(|j| format!("session-{j}")).collect();
    let mut e = IndexEntry::without_digest(&m);
    e.provenance_source = *rng.pick(&[
        ProvenanceSource::Human,
        ProvenanceSource::Agent,
        ProvenanceSource::Inferred,
    ]);
    e.status = *rng.pick(&[Status::Active, Status::Challenged, Status::NeedsReview]);
    e.generality = *rng.pick(&[Generality::Project, Generality::Task]);
    e.origin_task = (rng.below(3) == 0).then(|| format!("task {i}"));
    e.watch_paths = (0..rng.below(2))
        .map(|j| format!("Cargo{j}.lock"))
        .collect();
    if rng.below(2) == 0 {
        e.content_sha256 = Some(format!("{i:064x}"));
        e.content_len = Some(rng.below(10_000));
    }
    e
}

/// A filtering row as text, its stems apart (their map order is random).
fn row_text(r: &IndexForFiltering) -> (String, Option<engram_types::KeywordStems>) {
    let mut r = r.clone();
    let stems = r.keyword_stems.take().map(|s| (*s).clone());
    // `CompactDecay` and `f64` print the same for equal values, NaN included.
    (format!("{r:?}"), stems)
}

#[tokio::test]
async fn tags_snapshots_and_stems_round_trip() {
    let (_tmp, lmdb) = fresh().await;
    let mut rng = Rng(11);
    let entries: Vec<IndexEntry> = (0..40).map(|i| entry(&mut rng, i)).collect();
    lmdb.upsert_batch(&entries).await.unwrap();
    for tag in ["db", "a b", "ünï", "x\"y", "", "absent"] {
        let mut want: Vec<String> = entries
            .iter()
            .filter(|e| e.tags.iter().any(|t| t == tag))
            .map(|e| e.id.clone())
            .collect();
        want.sort();
        assert_eq!(lmdb.ids_with_tag(tag).await.unwrap(), want, "{tag:?}");
    }
    // A re-written row drops the tags it no longer has.
    let mut e = entries[0].clone();
    e.tags = vec!["only".to_owned()];
    lmdb.upsert(&e).await.unwrap();
    assert_eq!(lmdb.ids_with_tag("only").await.unwrap(), vec![e.id.clone()]);
    for tag in &entries[0].tags {
        assert!(!lmdb.ids_with_tag(tag).await.unwrap().contains(&e.id));
    }
    lmdb.delete(&e.id).await.unwrap();
    assert!(lmdb.ids_with_tag("only").await.unwrap().is_empty());

    // A snapshot restores every field, stems included.
    let ids: Vec<String> = entries[1..10].iter().map(|e| e.id.clone()).collect();
    let snap = lmdb.snapshot_entries(&ids).await.unwrap();
    assert_eq!(snap.len(), 9);
    for (s, e) in snap.iter().zip(&entries[1..10]) {
        assert_eq!(s.keyword_stems, e.keyword_stems);
        let text = |e: &IndexEntry| {
            format!(
                "{:?}",
                IndexEntry {
                    keyword_stems: Default::default(),
                    ..e.clone()
                }
            )
        };
        assert_eq!(text(s), text(e));
    }
    lmdb.clear_memories().await.unwrap();
    assert_eq!(lmdb.restore_entries(snap).await.unwrap(), (9, 0));
    assert_eq!(lmdb.count().await.unwrap(), 9);

    // Stems: present in the full projection only, and gone once nulled.
    let full = lmdb
        .list_for_filtering_projected(FilterProjection::Full)
        .await
        .unwrap();
    assert!(full.iter().all(|r| r.keyword_stems.is_some()));
    let bare = lmdb
        .list_for_filtering_projected(FilterProjection::NoStems)
        .await
        .unwrap();
    assert!(bare.iter().all(|r| r.keyword_stems.is_none()));
    lmdb.null_keyword_stems_for_test(&ids[..2]).await.unwrap();
    let full = lmdb
        .list_for_filtering_projected(FilterProjection::Full)
        .await
        .unwrap();
    assert_eq!(full.iter().filter(|r| r.keyword_stems.is_none()).count(), 2);
}

#[tokio::test]
async fn a_write_of_another_width_is_refused_and_a_read_only_index_creates_nothing() {
    let tmp = tempfile::TempDir::new().unwrap();
    let db = tmp.path().join("db");
    assert!(LmdbIndex::open_existing(&db, DIMS).await.unwrap().is_none());
    assert!(!db.exists());

    let index = LmdbIndex::new(&db, DIMS).await.unwrap();
    assert_eq!(index.chunks_table_dimensions().await.unwrap(), Some(DIMS));
    assert!(index
        .upsert_chunks("m", vec![vec![0.1; DIMS + 1]], None)
        .await
        .is_err());
    drop(index);

    // The same store opened for a new width: writes are refused until the
    // vectors are cleared for it.
    let wider = LmdbIndex::new(&db, DIMS * 2).await.unwrap();
    let err = wider
        .upsert_chunks("m", vec![vec![0.1; DIMS * 2]], None)
        .await
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("reindex --embeddings-only"),
        "{err:#}"
    );
    wider.clear_chunks().await.unwrap();
    assert_eq!(
        wider.chunks_table_dimensions().await.unwrap(),
        Some(DIMS * 2)
    );
    wider
        .upsert_chunks("m", vec![vec![0.1; DIMS * 2]], Some("d"))
        .await
        .unwrap();

    // A read-only handle reads and refuses writes.
    let ro = LmdbIndex::open_existing(&db, DIMS * 2)
        .await
        .unwrap()
        .unwrap();
    assert!(ro.has_chunks("m").await.unwrap());
    assert!(ro.delete_chunks("m").await.is_err());
}

#[tokio::test]
async fn the_caches_answer_like_a_cold_read_and_see_every_write() {
    let (_tmp, lmdb) = fresh().await;
    let mut rng = Rng(3);
    let entries: Vec<IndexEntry> = (0..30).map(|i| entry(&mut rng, i)).collect();
    lmdb.upsert_batch(&entries).await.unwrap();
    let centers: Vec<Vec<f32>> = (0..4)
        .map(|_| (0..DIMS).map(|_| rng.unit() as f32 - 0.5).collect())
        .collect();
    let writes: Vec<_> = entries
        .iter()
        .map(|e| (e.id.clone(), vectors(&mut rng, &centers, 2), None))
        .collect();
    lmdb.upsert_chunks_batch(&writes).await.unwrap();
    let queries = vectors(&mut rng, &centers, 10);

    let cold_rows = lmdb
        .list_for_filtering_projected(FilterProjection::Full)
        .await
        .unwrap();
    let mut cold_hits = Vec::new();
    for q in &queries {
        cold_hits.push(lmdb.vector_search(q.clone(), 5, None).await.unwrap());
    }

    crate::row_cache::set_enabled(true);
    crate::vector_cache::set_enabled(true);
    let text = |v: &[IndexForFiltering]| v.iter().map(row_text).collect::<Vec<_>>();
    for _ in 0..2 {
        let rows = lmdb.list_for_filtering_cached().await.unwrap().unwrap();
        assert_eq!(text(&rows), text(&cold_rows));
        for (q, want) in queries.iter().zip(&cold_hits) {
            let got = lmdb.vector_search(q.clone(), 5, None).await.unwrap();
            let pairs = |v: &[crate::index::VectorMatch]| {
                v.iter()
                    .map(|m| (m.id.clone(), m.score))
                    .collect::<Vec<_>>()
            };
            assert_eq!(pairs(&got), pairs(want));
        }
    }
    // A write moves the generation: the row cache sees it at once.
    lmdb.delete(&entries[0].id).await.unwrap();
    let rows = lmdb.list_for_filtering_cached().await.unwrap().unwrap();
    assert_eq!(rows.len(), entries.len() - 1);
    // The vector cache rebuilds at most every 30 s; until then the search
    // reads the map, so a deleted vector is never returned.
    lmdb.delete_chunks(&entries[1].id).await.unwrap();
    for q in &queries {
        let got = lmdb.vector_search(q.clone(), 30, None).await.unwrap();
        assert!(got.iter().all(|m| m.id != entries[1].id));
    }
    // A handle opened for another width (before `clear_chunks`) never
    // searches the cached set of the old width: it gets the cold path's
    // refusal, not a panic in the kernel.
    let wider = LmdbIndex::new(lmdb.path().parent().unwrap(), DIMS * 2)
        .await
        .unwrap();
    let err = wider
        .vector_search(vec![0.1; DIMS * 2], 5, None)
        .await
        .unwrap_err();
    assert!(!format!("{err:#}").contains("task failed"), "{err:#}");
    crate::row_cache::set_enabled(false);
    crate::vector_cache::set_enabled(false);
}

#[tokio::test]
async fn the_handle_reports_its_state_and_clear_empties_both_halves() {
    let tmp = tempfile::TempDir::new().unwrap();
    let db = tmp.path().join("db");
    let index = LmdbIndex::new(&db, DIMS).await.unwrap();
    assert!(!index.memories_schema_was_behind());
    assert_eq!(
        index.path().canonicalize().unwrap(),
        db.join("index").canonicalize().unwrap()
    );

    let mut rng = Rng(7);
    index.upsert(&entry(&mut rng, 0)).await.unwrap();
    let before = index.generation().await.unwrap();
    let vector: Vec<f32> = (0..DIMS).map(|i| (i as f32 - 16.0) / 40.0).collect();
    index
        .write_chunks("m", vec![vector.clone()], Some("d"))
        .await
        .unwrap();
    assert!(index.generation().await.unwrap() > before);
    // `write_chunks` stores the vectors but leaves the row's flag alone.
    let back = index.chunks_for_memory("m").await.unwrap();
    assert_eq!(back.len(), 1);
    let scale = vector.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
    for (a, b) in vector.iter().zip(&back[0]) {
        assert!((a - b).abs() <= scale / 2.0 + 1e-6, "{a} vs {b}");
    }

    index.clear().await.unwrap();
    assert_eq!(index.count().await.unwrap(), 0);
    assert!(index.chunks_for_memory("m").await.unwrap().is_empty());
    assert!(!index.has_any_chunks().await.unwrap());
}

#[tokio::test]
async fn long_tags_and_unkeyable_ids_are_handled() {
    let (_tmp, lmdb) = fresh().await;
    let mut rng = Rng(23);
    let long = "t".repeat(600);
    let edge = "e".repeat(super::rows::MAX_KEYED_TAG_BYTES);
    let longer = "e".repeat(super::rows::MAX_KEYED_TAG_BYTES + 1);
    let mut entries: Vec<IndexEntry> = (0..4).map(|i| entry(&mut rng, i)).collect();
    entries[0].tags = vec![long.clone(), "short".into()];
    entries[1].tags = vec![edge.clone(), longer.clone()];
    entries[2].tags = vec![long.clone()];
    lmdb.upsert_batch(&entries).await.unwrap();
    for tag in [&long, &edge, &longer, &"short".to_owned()] {
        let mut want: Vec<String> = entries
            .iter()
            .filter(|e| e.tags.contains(tag))
            .map(|e| e.id.clone())
            .collect();
        want.sort();
        assert_eq!(lmdb.ids_with_tag(tag).await.unwrap(), want, "{}", tag.len());
    }
    // Dropping a long tag on rewrite removes its digest key.
    let mut e = entries[0].clone();
    e.tags = vec!["short".into()];
    lmdb.upsert(&e).await.unwrap();
    assert_eq!(
        lmdb.ids_with_tag(&long).await.unwrap(),
        vec![entries[2].id.clone()]
    );
    // Round trip keeps the long tag itself.
    let snap = lmdb
        .snapshot_entries(std::slice::from_ref(&entries[2].id))
        .await
        .unwrap();
    assert_eq!(snap[0].tags, vec![long.clone()]);

    // Ids LMDB cannot hold as keys read as absent.
    let huge = "x".repeat(600);
    for id in ["", huge.as_str()] {
        assert!(!lmdb.id_exists(id).await.unwrap());
        assert!(lmdb
            .list_for_filtering_by_ids(&[id.to_owned()], FilterProjection::Full)
            .await
            .unwrap()
            .is_empty());
        assert!(lmdb
            .snapshot_entries(&[id.to_owned()])
            .await
            .unwrap()
            .is_empty());
        assert!(lmdb.memory_ids_with_chunks(&[id]).await.unwrap().is_empty());
        assert!(lmdb.chunks_for_memory(id).await.unwrap().is_empty());
        lmdb.delete(id).await.unwrap();
        lmdb.delete_chunks(id).await.unwrap();
        let restrict = vec![id.to_owned()];
        assert!(lmdb
            .vector_search(vec![0.1; DIMS], 5, Some(&restrict))
            .await
            .unwrap()
            .is_empty());
    }
    // A row with such an id is left out (warned), not a failed write.
    let mut bad = entries[3].clone();
    bad.id = String::new();
    let before = lmdb.count().await.unwrap();
    lmdb.upsert(&bad).await.unwrap();
    assert_eq!(lmdb.count().await.unwrap(), before);
}

/// A row whose id is too long for a `tags` key is left out of a batch with
/// a warning: the rest of the batch is written (a reindex upserts every
/// file in one batch after it cleared the rows, so failing would leave the
/// index empty).
#[tokio::test]
async fn an_unkeyable_id_is_left_out_of_its_batch() {
    let (_tmp, lmdb) = fresh().await;
    let mut rng = Rng(29);
    let mut entries: Vec<IndexEntry> = (0..3).map(|i| entry(&mut rng, i)).collect();
    let long_id = "l".repeat(super::memories::MAX_ROW_ID_BYTES + 21);
    entries[1].id = long_id.clone();
    entries[1].tags = vec!["t".repeat(super::rows::MAX_KEYED_TAG_BYTES)];
    let fits = "f".repeat(super::memories::MAX_ROW_ID_BYTES);
    entries[2].id = fits.clone();
    entries[2].tags = vec!["t".repeat(super::rows::MAX_KEYED_TAG_BYTES)];
    lmdb.upsert_batch(&entries).await.unwrap();
    assert_eq!(lmdb.count().await.unwrap(), 2);
    assert!(lmdb.id_exists(&entries[0].id).await.unwrap());
    assert!(!lmdb.id_exists(&long_id).await.unwrap());
    assert!(lmdb.id_exists(&fits).await.unwrap());
    assert_eq!(
        lmdb.ids_with_tag(&entries[2].tags[0]).await.unwrap(),
        vec![fits.clone()]
    );
    // Its vectors are left out too, without failing the others' write.
    lmdb.upsert_chunks_batch(&[
        (long_id.clone(), vec![vec![0.5; DIMS]], None),
        (fits.clone(), vec![vec![0.5; DIMS]], None),
    ])
    .await
    .unwrap();
    assert!(lmdb.chunks_for_memory(&long_id).await.unwrap().is_empty());
    assert_eq!(lmdb.chunks_for_memory(&fits).await.unwrap().len(), 1);
    // A restore of a snapshot counts it as lost.
    let (kept, lost) = lmdb.restore_entries(entries.clone()).await.unwrap();
    assert_eq!((kept, lost), (2, 1));
}

/// A row that does not decode blocks no write of its id: an upsert
/// replaces it (its tag keys found by their id), a delete removes it, and
/// setting the vectors' flag leaves it for the next upsert.
#[tokio::test]
async fn a_row_that_does_not_decode_is_overwritten() {
    let (_tmp, lmdb) = fresh().await;
    let mut rng = Rng(31);
    let mut entries: Vec<IndexEntry> = (0..2).map(|i| entry(&mut rng, i)).collect();
    entries[0].tags = vec!["old-tag".into(), "x".repeat(200)];
    entries[1].tags = vec!["old-tag".into()];
    lmdb.upsert_batch(&entries).await.unwrap();
    lmdb.damage_row_for_test(&entries[0].id).await.unwrap();
    lmdb.upsert_chunks(&entries[0].id, vec![vec![0.5; DIMS]], None)
        .await
        .unwrap();
    let mut fixed = entries[0].clone();
    fixed.tags = vec!["new-tag".into()];
    lmdb.upsert(&fixed).await.unwrap();
    assert_eq!(
        lmdb.ids_with_tag("old-tag").await.unwrap(),
        vec![entries[1].id.clone()],
        "the damaged row's tag keys are gone, the other row's stay"
    );
    assert!(lmdb
        .ids_with_tag(&"x".repeat(200))
        .await
        .unwrap()
        .is_empty());
    assert_eq!(
        lmdb.ids_with_tag("new-tag").await.unwrap(),
        vec![fixed.id.clone()]
    );
    lmdb.damage_row_for_test(&entries[1].id).await.unwrap();
    lmdb.delete(&entries[1].id).await.unwrap();
    assert!(!lmdb.id_exists(&entries[1].id).await.unwrap());
    assert!(lmdb.ids_with_tag("old-tag").await.unwrap().is_empty());
}

/// The index's answers held against a plain in-memory model of the same
/// writes: rows by id, vectors in `f32`, and each row's `has_embedding` flag.
/// Until 0.12 the LanceDB index was this reference; the model keeps the same
/// calls and the int8 search's quality bounds without it.
#[derive(Default)]
struct Model {
    rows: BTreeMap<String, IndexEntry>,
    vectors: BTreeMap<String, (Vec<Vec<f32>>, Option<String>)>,
}

impl Model {
    fn upsert(&mut self, e: &IndexEntry) {
        self.rows.insert(e.id.clone(), e.clone());
    }

    fn flag(&mut self, id: &str, value: bool) {
        if let Some(row) = self.rows.get_mut(id) {
            row.has_embedding = value;
        }
    }

    fn upsert_chunks(&mut self, (id, chunks, digest): &ChunkWrite) {
        if chunks.is_empty() {
            self.vectors.remove(id);
        } else {
            self.vectors
                .insert(id.clone(), (chunks.clone(), digest.clone()));
        }
        self.flag(id, !chunks.is_empty());
    }

    fn delete_chunks(&mut self, id: &str) {
        self.vectors.remove(id);
        self.flag(id, false);
    }

    fn clear_chunks_keeping(&mut self, keep: &[String]) {
        self.vectors.retain(|id, _| keep.contains(id));
        let ids: Vec<String> = self.rows.keys().cloned().collect();
        for id in ids.iter().filter(|id| !keep.contains(id)) {
            self.flag(id, false);
        }
    }

    /// The exact search: each memory's best chunk by squared L2 distance in
    /// `f32`, scored `1 / (1 + d)`, best first.
    fn search(&self, q: &[f32], limit: usize, restrict: Option<&[String]>) -> Vec<(String, f64)> {
        let mut out: Vec<(String, f64)> = self
            .vectors
            .iter()
            .filter(|(id, _)| restrict.is_none_or(|r| r.contains(id)))
            .map(|(id, (chunks, _))| {
                let best = chunks
                    .iter()
                    .map(|v| {
                        let d: f32 = v.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
                        1.0 / (1.0 + f64::from(d))
                    })
                    .fold(0f64, f64::max);
                (id.clone(), best)
            })
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(limit);
        out
    }
}

/// Every read that does not depend on a distance agrees with the model.
async fn assert_agrees(model: &Model, lmdb: &LmdbIndex, now: DateTime<Utc>) {
    let sorted = |mut v: Vec<String>| {
        v.sort();
        v
    };
    let ids: Vec<String> = model.rows.keys().cloned().collect();
    assert_eq!(lmdb.count().await.unwrap(), ids.len());
    assert_eq!(sorted(lmdb.list_ids().await.unwrap()), ids);

    let mut by_type: HashMap<MemoryType, usize> = HashMap::new();
    for row in model.rows.values() {
        *by_type.entry(row.type_).or_default() += 1;
    }
    assert_eq!(lmdb.count_by_type().await.unwrap(), by_type);
    let scopes: HashSet<String> = model
        .rows
        .values()
        .flat_map(|r| r.logical.iter().cloned())
        .collect();
    assert_eq!(
        lmdb.count_and_logical_scopes().await.unwrap(),
        (ids.len(), scopes)
    );

    // `_` and `%` are plain characters in a prefix, never patterns.
    for prefix in [
        "0190aaaa",
        "0190aaaa-0007-7ccc-8ddd-a_",
        "0190aaaa-0001-7ccc-8ddd-a%",
        "0190aaaa-0001-7ccc-8ddd-a_",
        "0190000",
        "",
        "zz",
    ] {
        let want: Vec<String> = ids
            .iter()
            .filter(|id| id.starts_with(prefix))
            .cloned()
            .collect();
        assert_eq!(
            sorted(lmdb.find_ids_by_prefix(prefix).await.unwrap()),
            want,
            "prefix {prefix:?}"
        );
    }
    for id in ids.iter().take(5).map(String::as_str).chain(["missing"]) {
        assert_eq!(
            lmdb.id_exists(id).await.unwrap(),
            model.rows.contains_key(id),
            "{id}"
        );
    }

    // Each filter keeps exactly the rows `IndexFilter::matches` keeps, and
    // every row carries the flag the model holds.
    let filters = [
        IndexFilter::default(),
        IndexFilter {
            types: vec![MemoryType::Decision, MemoryType::Hazard],
            ..Default::default()
        },
        IndexFilter {
            epistemic: vec![Epistemic::Fact],
            min_criticality: Some(0.9),
            ..Default::default()
        },
        IndexFilter {
            min_criticality: Some(0.0),
            live_expiry_at: Some(now),
            live_validity_at: Some(now),
            ..Default::default()
        },
    ];
    for filter in &filters {
        let want: Vec<(String, bool)> = model
            .rows
            .values()
            .filter(|r| {
                filter.matches(
                    r.type_,
                    r.epistemic,
                    r.criticality,
                    r.expires_at,
                    r.invalidated_at,
                )
            })
            .map(|r| (r.id.clone(), r.has_embedding))
            .collect();
        for proj in [FilterProjection::Full, FilterProjection::NoStems] {
            let mut got: Vec<(String, bool)> = lmdb
                .list_for_filtering_matching(filter, proj)
                .await
                .unwrap()
                .into_iter()
                .map(|r| (r.id, r.has_embedding))
                .collect();
            got.sort();
            assert_eq!(got, want, "{filter:?} {proj:?}");
        }
    }
    let some: Vec<String> = ids
        .iter()
        .step_by(3)
        .cloned()
        .chain(["missing".to_owned()])
        .collect();
    let got: Vec<String> = lmdb
        .list_for_filtering_by_ids(&some, FilterProjection::NoStems)
        .await
        .unwrap()
        .into_iter()
        .map(|r| r.id)
        .collect();
    assert_eq!(got, ids.iter().step_by(3).cloned().collect::<Vec<_>>());

    // The vectors: which memories have them, their digests, their values.
    let with: Vec<String> = model.vectors.keys().cloned().collect();
    assert_eq!(sorted(lmdb.list_chunk_memory_ids().await.unwrap()), with);
    let digests: HashMap<String, Option<String>> = model
        .vectors
        .iter()
        .map(|(id, (_, d))| (id.clone(), d.clone()))
        .collect();
    assert_eq!(lmdb.list_embed_digests().await.unwrap(), digests);
    assert_eq!(lmdb.has_any_chunks().await.unwrap(), !with.is_empty());
    let probe: Vec<&str> = ids
        .iter()
        .chain(&with)
        .map(String::as_str)
        .chain(["missing"])
        .collect();
    assert_eq!(
        lmdb.memory_ids_with_chunks(&probe).await.unwrap(),
        with.iter().cloned().collect::<HashSet<_>>()
    );
    // The vectors read back are the int8 values the f32 ones became.
    let back = lmdb.chunks_for_memories(&probe).await.unwrap();
    assert_eq!(
        back.keys().cloned().collect::<BTreeSet<_>>(),
        with.iter().cloned().collect::<BTreeSet<_>>()
    );
    for (id, (chunks, _)) in &model.vectors {
        assert_eq!(chunks.len(), back[id].len(), "{id}");
        for (x, y) in chunks.iter().zip(&back[id]) {
            let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (p, q) in x.iter().zip(y) {
                assert!((p - q).abs() <= max / 254.0 + 1e-6, "{id}: {p} vs {q}");
            }
        }
    }
}

/// recall@10 of the int8 search against the model's exact `f32` search, and
/// the worst score error of a memory both found.
async fn search_quality(
    model: &Model,
    lmdb: &LmdbIndex,
    queries: &[Vec<f32>],
    restrict: Option<&[String]>,
) -> (f64, f64) {
    let (mut hits, mut total, mut worst) = (0usize, 0usize, 0f64);
    for q in queries {
        let want = model.search(q, 10, restrict);
        let got = lmdb.vector_search(q.clone(), 10, restrict).await.unwrap();
        assert_eq!(want.len(), got.len());
        for m in &got {
            if let Some((_, score)) = want.iter().find(|(id, _)| *id == m.id) {
                hits += 1;
                worst = worst.max((score - m.score).abs());
            }
        }
        total += want.len();
        assert!(
            got.windows(2).all(|w| w[0].score >= w[1].score),
            "results are best first"
        );
    }
    (hits as f64 / total.max(1) as f64, worst)
}

#[tokio::test]
async fn the_index_answers_like_an_exact_model_of_its_writes() {
    let (_tmp, lmdb) = fresh().await;
    let mut model = Model::default();
    let mut rng = Rng(7);
    let now = at(400, 0);

    // Rows: one batch, single upserts, then updates of some.
    let mut entries: Vec<IndexEntry> = (0..120).map(|i| entry(&mut rng, i)).collect();
    lmdb.upsert_batch(&entries[..100]).await.unwrap();
    entries[..100].iter().for_each(|e| model.upsert(e));
    for e in &entries[100..] {
        lmdb.upsert(e).await.unwrap();
        model.upsert(e);
    }
    assert_agrees(&model, &lmdb, now).await;
    for i in (0..120).step_by(5) {
        let mut e = entry(&mut rng, 1000 + i);
        e.id = entries[i].id.clone();
        entries[i] = e;
    }
    let updated: Vec<IndexEntry> = entries.iter().step_by(5).cloned().collect();
    lmdb.upsert_batch(&updated).await.unwrap();
    updated.iter().for_each(|e| model.upsert(e));
    assert_agrees(&model, &lmdb, now).await;

    // Vectors, with and without digests; the flags follow.
    let centers: Vec<Vec<f32>> = (0..6)
        .map(|_| (0..DIMS).map(|_| rng.unit() as f32 - 0.5).collect())
        .collect();
    let mut writes: Vec<ChunkWrite> = Vec::new();
    for (i, e) in entries.iter().enumerate().filter(|(i, _)| i % 4 != 3) {
        let n = 1 + rng.below(3) as usize;
        let digest = (i % 2 == 0).then(|| format!("embed-{i}"));
        writes.push((e.id.clone(), vectors(&mut rng, &centers, n), digest));
    }
    lmdb.upsert_chunks_batch(&writes[..40]).await.unwrap();
    writes[..40].iter().for_each(|w| model.upsert_chunks(w));
    for w @ (id, chunks, digest) in &writes[40..] {
        lmdb.upsert_chunks(id, chunks.clone(), digest.as_deref())
            .await
            .unwrap();
        model.upsert_chunks(w);
    }
    assert_agrees(&model, &lmdb, now).await;

    let queries = vectors(&mut rng, &centers, 40);
    let (recall, worst) = search_quality(&model, &lmdb, &queries, None).await;
    assert!(recall >= 0.99, "recall@10 {recall}");
    assert!(worst < 0.01, "score differs by {worst}");
    let some: Vec<String> = writes.iter().step_by(2).map(|w| w.0.clone()).collect();
    let (recall, worst) = search_quality(&model, &lmdb, &queries, Some(&some)).await;
    assert!(recall >= 0.99, "restricted recall@10 {recall}");
    assert!(worst < 0.01, "restricted score differs by {worst}");
    for (limit, restrict) in [(0, None), (5, Some(&[][..]))] {
        assert!(lmdb
            .vector_search(queries[0].clone(), limit, restrict)
            .await
            .unwrap()
            .is_empty());
    }
    assert!(lmdb
        .vector_search(vec![0.0; DIMS + 1], 5, None)
        .await
        .is_err());

    // Deletes: rows (their vectors stay), vectors one at a time and in a
    // batch, an empty write, a flag cleared alone.
    let gone: Vec<String> = entries.iter().step_by(7).map(|e| e.id.clone()).collect();
    lmdb.delete_batch(&gone).await.unwrap();
    gone.iter().for_each(|id| {
        model.rows.remove(id);
    });
    lmdb.delete(&entries[1].id).await.unwrap();
    model.rows.remove(&entries[1].id);
    lmdb.delete_chunks(&writes[2].0).await.unwrap();
    model.delete_chunks(&writes[2].0);
    let batch: Vec<String> = writes[3..9].iter().map(|w| w.0.clone()).collect();
    lmdb.delete_chunks_batch(&batch).await.unwrap();
    batch.iter().for_each(|id| model.delete_chunks(id));
    lmdb.upsert_chunks(&writes[10].0, Vec::new(), None)
        .await
        .unwrap();
    model.upsert_chunks(&(writes[10].0.clone(), Vec::new(), None));
    lmdb.set_has_embedding(&writes[11].0, false).await.unwrap();
    model.flag(&writes[11].0, false);
    assert_agrees(&model, &lmdb, now).await;
    let (recall, _) = search_quality(&model, &lmdb, &queries, None).await;
    assert!(recall >= 0.99, "recall@10 after deletes {recall}");

    // A clear that keeps some vectors, then a full one.
    let keep: Vec<String> = writes[20..30].iter().map(|w| w.0.clone()).collect();
    lmdb.clear_chunks_keeping(&keep).await.unwrap();
    model.clear_chunks_keeping(&keep);
    assert_agrees(&model, &lmdb, now).await;
    lmdb.clear_chunks().await.unwrap();
    model.clear_chunks_keeping(&[]);
    assert_agrees(&model, &lmdb, now).await;
    assert_eq!(lmdb.chunks_table_dimensions().await.unwrap(), Some(DIMS));

    // A rows-only clear leaves the vectors.
    lmdb.upsert_chunks_batch(&writes[..5]).await.unwrap();
    writes[..5].iter().for_each(|w| model.upsert_chunks(w));
    lmdb.clear_memories().await.unwrap();
    model.rows.clear();
    assert_agrees(&model, &lmdb, now).await;
}
