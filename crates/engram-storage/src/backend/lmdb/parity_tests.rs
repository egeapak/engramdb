//! The LMDB memories index against the LanceDB one (plan, "Parity test"):
//! one generated workload of row writes, updates, deletes and vector writes
//! runs against both, and every read must agree. Everything that does not
//! depend on a vector distance must match exactly; vector searches must keep
//! recall@10 of at least 0.99 against LanceDB's `f32` results, with each
//! distance within a stated bound (int8, plan D12).

use std::collections::{BTreeMap, BTreeSet};

use chrono::{DateTime, Duration, TimeZone, Utc};
use engram_types::{
    Decay, DecayStrategy, Epistemic, Generality, IndexFilter, Memory, MemoryType, Provenance,
    ProvenanceSource, Status, Visibility,
};

use super::memories::LmdbIndex;
use crate::backend::lance::memories::LanceIndex;
use crate::index::{FilterProjection, IndexEntry, IndexForFiltering};

pub(super) const DIMS: usize = 32;

/// A fixed pseudo-random sequence.
pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub(super) fn unit(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 31) as f64
    }

    pub(super) fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

pub(super) fn at(day: i64, nanos: u32) -> DateTime<Utc> {
    Utc.timestamp_opt(1_780_000_000 + day * 86_400, nanos)
        .single()
        .unwrap()
}

/// One generated row. Ids include `_` and `%` so the LanceDB `LIKE` escaping
/// is exercised against the LMDB key prefix.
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

/// Vectors in a few clusters, so nearest neighbours are well defined.
pub(super) fn vectors(rng: &mut Rng, centers: &[Vec<f32>], n: usize) -> Vec<Vec<f32>> {
    (0..n)
        .map(|_| {
            let c = rng.pick(centers);
            let mut v: Vec<f32> = c
                .iter()
                .map(|x| x + (rng.unit() as f32 - 0.5) * 0.6)
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            v
        })
        .collect()
}

/// A filtering row as text, its stems apart (their map order is random).
fn row_text(r: &IndexForFiltering) -> (String, Option<engram_types::KeywordStems>) {
    let mut r = r.clone();
    let stems = r.keyword_stems.take().map(|s| (*s).clone());
    // `CompactDecay` and `f64` print the same for equal values, NaN included.
    (format!("{r:?}"), stems)
}

fn by_id<T, K: Ord>(mut rows: Vec<T>, key: impl Fn(&T) -> K) -> Vec<T> {
    rows.sort_by_key(|r| key(r));
    rows
}

async fn both() -> (tempfile::TempDir, LanceIndex, LmdbIndex) {
    let tmp = tempfile::TempDir::new().unwrap();
    let lance = LanceIndex::new(&tmp.path().join("lancedb"), DIMS)
        .await
        .unwrap();
    let lmdb = LmdbIndex::new(&tmp.path().join("db"), DIMS).await.unwrap();
    (tmp, lance, lmdb)
}

/// Every non-vector read agrees.
async fn assert_rows_agree(lance: &LanceIndex, lmdb: &LmdbIndex, now: DateTime<Utc>) {
    assert_eq!(lance.count().await.unwrap(), lmdb.count().await.unwrap());
    let ids = |mut v: Vec<String>| {
        v.sort();
        v
    };
    assert_eq!(
        ids(lance.list_ids().await.unwrap()),
        ids(lmdb.list_ids().await.unwrap())
    );
    assert_eq!(
        lance.count_by_type().await.unwrap(),
        lmdb.count_by_type().await.unwrap()
    );
    assert_eq!(
        lance.count_and_logical_scopes().await.unwrap(),
        lmdb.count_and_logical_scopes().await.unwrap()
    );
    for prefix in [
        "0190aaaa",
        "0190aaaa-0007-7ccc-8ddd-a_",
        "0190aaaa-0001-7ccc-8ddd-a%",
        "0190000",
        "",
        "zz",
    ] {
        assert_eq!(
            ids(lance.find_ids_by_prefix(prefix).await.unwrap()),
            ids(lmdb.find_ids_by_prefix(prefix).await.unwrap()),
            "prefix {prefix:?}"
        );
    }
    let probe = lmdb.list_ids().await.unwrap();
    for id in probe.iter().take(5).map(String::as_str).chain(["missing"]) {
        assert_eq!(
            lance.id_exists(id).await.unwrap(),
            lmdb.id_exists(id).await.unwrap()
        );
    }

    let text = |v: Vec<IndexForFiltering>| -> Vec<_> {
        by_id(v, |r| r.id.clone()).iter().map(row_text).collect()
    };
    assert_eq!(
        text(lance.list_for_filtering().await.unwrap()),
        text(
            lmdb.list_for_filtering_projected(FilterProjection::Full)
                .await
                .unwrap()
        )
    );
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
        for proj in [FilterProjection::Full, FilterProjection::NoStems] {
            let sql = crate::index_filter::to_sql(filter);
            assert_eq!(
                text(
                    lance
                        .list_for_filtering_where_projected(sql, proj)
                        .await
                        .unwrap()
                ),
                text(
                    lmdb.list_for_filtering_matching(filter, proj)
                        .await
                        .unwrap()
                ),
                "{filter:?} {proj:?}"
            );
        }
    }
    let some: Vec<String> = probe
        .iter()
        .step_by(3)
        .cloned()
        .chain(["missing".to_owned()])
        .collect();
    assert_eq!(
        text(
            lance
                .list_for_filtering_where_expr_projected(
                    lancedb::expr::is_in(
                        lancedb::expr::col("id"),
                        some.iter().map(lancedb::expr::lit).collect()
                    ),
                    FilterProjection::NoStems
                )
                .await
                .unwrap()
        ),
        text(
            lmdb.list_for_filtering_by_ids(&some, FilterProjection::NoStems)
                .await
                .unwrap()
        )
    );

    let dbg = |v: Vec<String>| {
        let mut v = v;
        v.sort();
        v
    };
    let summaries =
        |v: Vec<crate::index::IndexSummary>| dbg(v.iter().map(|r| format!("{r:?}")).collect());
    assert_eq!(
        summaries(lance.list_summary().await.unwrap()),
        summaries(lmdb.list_summary().await.unwrap())
    );
    let filterable =
        |v: Vec<crate::index::IndexFilterable>| dbg(v.iter().map(|r| format!("{r:?}")).collect());
    assert_eq!(
        filterable(lance.list_filterable().await.unwrap()),
        filterable(lmdb.list_filterable().await.unwrap())
    );
    for t in [MemoryType::Handoff, MemoryType::Decision] {
        assert_eq!(
            filterable(lance.list_filterable_of_type(t).await.unwrap()),
            filterable(lmdb.list_filterable_of_type(t).await.unwrap())
        );
    }
    let digests =
        |v: Vec<crate::index::IndexDigest>| dbg(v.iter().map(|r| format!("{r:?}")).collect());
    assert_eq!(
        digests(lance.list_digests().await.unwrap()),
        digests(lmdb.list_digests().await.unwrap())
    );
    let links =
        |v: Vec<crate::index::SourceSessionLink>| dbg(v.iter().map(|r| format!("{r:?}")).collect());
    assert_eq!(
        links(lance.list_source_session_links().await.unwrap()),
        links(lmdb.list_source_session_links().await.unwrap())
    );
    let watched =
        |v: Vec<crate::index::WatchedEntry>| dbg(v.iter().map(|r| format!("{r:?}")).collect());
    assert_eq!(
        watched(lance.list_watched().await.unwrap()),
        watched(lmdb.list_watched().await.unwrap())
    );
}

/// The vector reads that do not depend on a distance agree.
async fn assert_vector_sets_agree(lance: &LanceIndex, lmdb: &LmdbIndex) {
    let sorted = |mut v: Vec<String>| {
        v.sort();
        v
    };
    assert_eq!(
        sorted(lance.list_chunk_memory_ids().await.unwrap()),
        sorted(lmdb.list_chunk_memory_ids().await.unwrap())
    );
    let lance_digests: BTreeMap<_, _> = lance
        .list_embed_digests()
        .await
        .unwrap()
        .into_iter()
        .collect();
    let lmdb_digests: BTreeMap<_, _> = lmdb
        .list_embed_digests()
        .await
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(lance_digests, lmdb_digests);
    assert_eq!(
        lance.has_any_chunks().await.unwrap(),
        lmdb.has_any_chunks().await.unwrap()
    );
    let ids = lmdb.list_ids().await.unwrap();
    let refs: Vec<&str> = ids.iter().map(String::as_str).chain(["missing"]).collect();
    assert_eq!(
        lance.memory_ids_with_chunks(&refs).await.unwrap(),
        lmdb.memory_ids_with_chunks(&refs).await.unwrap()
    );
    // The vectors read back are the int8 values the f32 ones became.
    let a = lance.chunks_for_memories(&refs).await.unwrap();
    let b = lmdb.chunks_for_memories(&refs).await.unwrap();
    assert_eq!(
        a.keys().collect::<BTreeSet<_>>(),
        b.keys().collect::<BTreeSet<_>>()
    );
    for (id, chunks) in &a {
        assert_eq!(chunks.len(), b[id].len(), "{id}");
        for (x, y) in chunks.iter().zip(&b[id]) {
            let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (p, q) in x.iter().zip(y) {
                assert!((p - q).abs() <= max / 254.0 + 1e-6, "{id}: {p} vs {q}");
            }
        }
    }
}

/// recall@10 against LanceDB's `f32` search, and the distances' error.
async fn search_quality(
    lance: &LanceIndex,
    lmdb: &LmdbIndex,
    queries: &[Vec<f32>],
    restrict: Option<&[String]>,
) -> (f64, f64) {
    let (mut hits, mut total, mut worst) = (0usize, 0usize, 0f64);
    for q in queries {
        let want = lance.vector_search(q.clone(), 10, restrict).await.unwrap();
        let got = lmdb.vector_search(q.clone(), 10, restrict).await.unwrap();
        let want_ids: BTreeSet<&str> = want.iter().map(|m| m.id.as_str()).collect();
        hits += got
            .iter()
            .filter(|m| want_ids.contains(m.id.as_str()))
            .count();
        total += want.len();
        assert_eq!(want.len(), got.len());
        for m in &got {
            if let Some(w) = want.iter().find(|w| w.id == m.id) {
                worst = worst.max((w.score - m.score).abs());
            }
        }
    }
    (hits as f64 / total.max(1) as f64, worst)
}

#[tokio::test]
async fn the_lmdb_index_matches_the_lance_index() {
    let (_tmp, lance, lmdb) = both().await;
    let mut rng = Rng(7);
    let now = at(400, 0);

    // Rows: one batch, single upserts, then updates of some.
    let mut entries: Vec<IndexEntry> = (0..120).map(|i| entry(&mut rng, i)).collect();
    lance.upsert_batch(&entries[..100]).await.unwrap();
    lmdb.upsert_batch(&entries[..100]).await.unwrap();
    for e in &entries[100..] {
        lance.upsert(e).await.unwrap();
        lmdb.upsert(e).await.unwrap();
    }
    assert_rows_agree(&lance, &lmdb, now).await;
    for i in (0..120).step_by(5) {
        let mut e = entry(&mut rng, 1000 + i);
        e.id = entries[i].id.clone();
        entries[i] = e;
    }
    let updated: Vec<IndexEntry> = entries.iter().step_by(5).cloned().collect();
    lance.upsert_batch(&updated).await.unwrap();
    lmdb.upsert_batch(&updated).await.unwrap();
    assert_rows_agree(&lance, &lmdb, now).await;

    // Vectors, with and without digests; the flags follow.
    let centers: Vec<Vec<f32>> = (0..6)
        .map(|_| (0..DIMS).map(|_| rng.unit() as f32 - 0.5).collect())
        .collect();
    let mut writes = Vec::new();
    for (i, e) in entries.iter().enumerate().filter(|(i, _)| i % 4 != 3) {
        let n = 1 + rng.below(3) as usize;
        let digest = (i % 2 == 0).then(|| format!("embed-{i}"));
        writes.push((e.id.clone(), vectors(&mut rng, &centers, n), digest));
    }
    lance.upsert_chunks_batch(&writes[..40]).await.unwrap();
    lmdb.upsert_chunks_batch(&writes[..40]).await.unwrap();
    for (id, chunks, digest) in &writes[40..] {
        lance
            .upsert_chunks(id, chunks.clone(), digest.as_deref())
            .await
            .unwrap();
        lmdb.upsert_chunks(id, chunks.clone(), digest.as_deref())
            .await
            .unwrap();
    }
    assert_rows_agree(&lance, &lmdb, now).await;
    assert_vector_sets_agree(&lance, &lmdb).await;

    let queries = vectors(&mut rng, &centers, 40);
    let (recall, worst) = search_quality(&lance, &lmdb, &queries, None).await;
    assert!(recall >= 0.99, "recall@10 {recall}");
    assert!(worst < 0.01, "score differs by {worst}");
    let some: Vec<String> = writes.iter().step_by(2).map(|w| w.0.clone()).collect();
    let (recall, worst) = search_quality(&lance, &lmdb, &queries, Some(&some)).await;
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

    // Deletes: rows, vectors one at a time and in a batch, an empty write.
    let gone: Vec<String> = entries.iter().step_by(7).map(|e| e.id.clone()).collect();
    lance.delete_batch(&gone).await.unwrap();
    lmdb.delete_batch(&gone).await.unwrap();
    lance.delete(&entries[1].id).await.unwrap();
    lmdb.delete(&entries[1].id).await.unwrap();
    lance.delete_chunks(&writes[2].0).await.unwrap();
    lmdb.delete_chunks(&writes[2].0).await.unwrap();
    let batch: Vec<String> = writes[3..9].iter().map(|w| w.0.clone()).collect();
    lance.delete_chunks_batch(&batch).await.unwrap();
    lmdb.delete_chunks_batch(&batch).await.unwrap();
    lance
        .upsert_chunks(&writes[10].0, Vec::new(), None)
        .await
        .unwrap();
    lmdb.upsert_chunks(&writes[10].0, Vec::new(), None)
        .await
        .unwrap();
    lance.set_has_embedding(&writes[11].0, false).await.unwrap();
    lmdb.set_has_embedding(&writes[11].0, false).await.unwrap();
    assert_rows_agree(&lance, &lmdb, now).await;
    assert_vector_sets_agree(&lance, &lmdb).await;

    // A clear that keeps some vectors, then a full one.
    let keep: Vec<String> = writes[20..30].iter().map(|w| w.0.clone()).collect();
    lance.clear_chunks_keeping(&keep).await.unwrap();
    lmdb.clear_chunks_keeping(&keep).await.unwrap();
    assert_rows_agree(&lance, &lmdb, now).await;
    assert_vector_sets_agree(&lance, &lmdb).await;
    lance.clear_chunks().await.unwrap();
    lmdb.clear_chunks().await.unwrap();
    assert_rows_agree(&lance, &lmdb, now).await;
    assert_vector_sets_agree(&lance, &lmdb).await;
    assert_eq!(
        lance.chunks_table_dimensions().await.unwrap(),
        lmdb.chunks_table_dimensions().await.unwrap()
    );

    // A rows-only clear leaves the vectors.
    lance.upsert_chunks_batch(&writes[..5]).await.unwrap();
    lmdb.upsert_chunks_batch(&writes[..5]).await.unwrap();
    lance.clear_memories().await.unwrap();
    lmdb.clear_memories().await.unwrap();
    assert_rows_agree(&lance, &lmdb, now).await;
    assert_vector_sets_agree(&lance, &lmdb).await;
}

#[tokio::test]
async fn tags_snapshots_and_stems_round_trip() {
    let (_tmp, _lance, lmdb) = both().await;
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
    let (_tmp, _lance, lmdb) = both().await;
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
async fn long_tags_and_unkeyable_ids_behave_like_lance() {
    let (_tmp, lance, lmdb) = both().await;
    let mut rng = Rng(23);
    let long = "t".repeat(600);
    let edge = "e".repeat(super::rows::MAX_KEYED_TAG_BYTES);
    let longer = "e".repeat(super::rows::MAX_KEYED_TAG_BYTES + 1);
    let mut entries: Vec<IndexEntry> = (0..4).map(|i| entry(&mut rng, i)).collect();
    entries[0].tags = vec![long.clone(), "short".into()];
    entries[1].tags = vec![edge.clone(), longer.clone()];
    entries[2].tags = vec![long.clone()];
    lance.upsert_batch(&entries).await.unwrap();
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

    // Ids LMDB cannot hold as keys read as absent, like Lance.
    let huge = "x".repeat(600);
    for id in ["", huge.as_str()] {
        assert_eq!(
            lance.id_exists(id).await.unwrap(),
            lmdb.id_exists(id).await.unwrap()
        );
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
    let (_tmp, _lance, lmdb) = both().await;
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
    let (_tmp, _lance, lmdb) = both().await;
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
