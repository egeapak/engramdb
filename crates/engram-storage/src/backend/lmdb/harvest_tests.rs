//! The LMDB edges and harvest index: their answers against the rows written
//! (and an exact `f32` search over them), edge writes that change nothing,
//! owners too long for a key, the `since` window as a prefilter, and a width
//! change. (Until 0.12 the LanceDB tables were the reference.)

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use engram_types::{LinkKind, LinkOrigin, LinkStatus};

use super::conversations::LmdbConversationIndex;
use super::fixtures::{at, conversation, vectors, Rng, DIMS};
use super::memories::LmdbIndex;
use crate::index::conversations::{ConversationHit, ConversationRow};
use crate::index::edges::{EdgeField, EdgeRow};

// ---- edges ------------------------------------------------------------------

fn edge(rng: &mut Rng, owner: usize, n: usize) -> EdgeRow {
    let kinds = [
        LinkKind::Supports,
        LinkKind::RelatedTo,
        LinkKind::Contradicts,
        LinkKind::Supersedes,
        LinkKind::Other(Box::new("refutes_v2".into())),
    ];
    let other = rng.below(n as u64) as usize;
    // Now and then an end no memory has: a long one, a unicode one.
    let dst = match rng.below(12) {
        0 => "x".repeat(300),
        1 => "ünï-gone".to_owned(),
        _ => format!("m{other:03}"),
    };
    EdgeRow {
        owner_id: format!("m{owner:03}"),
        src_id: format!("m{owner:03}"),
        dst_id: dst,
        dst_store: (rng.below(8) == 0).then(|| "group:shared".to_owned()),
        kind: rng.pick(&kinds).clone(),
        confidence: rng.unit(),
        origin: rng
            .pick(&[
                LinkOrigin::Human,
                LinkOrigin::Agent,
                LinkOrigin::Other(Box::new("future".into())),
            ])
            .clone(),
        status: rng
            .pick(&[
                LinkStatus::Proposed,
                LinkStatus::Confirmed,
                LinkStatus::Rejected,
            ])
            .clone(),
        created_at: at(rng.below(400) as i64, rng.below(1_000_000_000) as u32),
        src_invalidated: rng.below(5) == 0,
        note: (rng.below(3) == 0).then(|| format!("note \"{}\"", rng.below(100))),
        field: *rng.pick(&[EdgeField::Links, EdgeField::Supersedes]),
    }
}

#[tokio::test]
async fn edge_writes_with_nothing_to_change_commit_nothing() {
    let tmp = tempfile::TempDir::new().unwrap();
    let lmdb = LmdbIndex::new(&tmp.path().join("db"), DIMS).await.unwrap();
    let start = lmdb.generation().await.unwrap();
    lmdb.edges_replace_owned(&["a".into()], &[]).await.unwrap();
    lmdb.edges_delete_owned(&["a".into()]).await.unwrap();
    lmdb.edges_rebuild(&[]).await.unwrap();
    assert_eq!(lmdb.generation().await.unwrap(), start);

    let mut rng = Rng(5);
    let row = edge(&mut rng, 0, 4);
    lmdb.edges_replace_owned(
        std::slice::from_ref(&row.owner_id),
        std::slice::from_ref(&row),
    )
    .await
    .unwrap();
    let after = lmdb.generation().await.unwrap();
    assert!(after > start);
    lmdb.edges_replace_owned(&["a".into()], &[]).await.unwrap();
    assert_eq!(lmdb.generation().await.unwrap(), after);
    // The owner that had a row loses it, and its ends with it.
    lmdb.edges_replace_owned(std::slice::from_ref(&row.owner_id), &[])
        .await
        .unwrap();
    assert!(lmdb.edges_load_all().await.unwrap().is_empty());
    assert!(lmdb
        .edges_load_touching(&row.dst_id)
        .await
        .unwrap()
        .is_empty());
}

fn edge_rows(rng: &mut Rng, n: usize) -> Vec<EdgeRow> {
    let mut rows = Vec::new();
    for owner in 0..n {
        for _ in 0..rng.below(4) {
            rows.push(edge(rng, owner, n));
        }
    }
    // A mirror row: owned by one memory, its source another.
    let mut mirror = edge(rng, 1, n);
    mirror.src_id = "m002".into();
    mirror.dst_id = "m001".into();
    rows.push(mirror);
    rows
}

fn sorted(rows: impl IntoIterator<Item = EdgeRow>) -> Vec<String> {
    let mut out: Vec<String> = rows.into_iter().map(|r| format!("{r:?}")).collect();
    out.sort();
    out
}

/// Every edge read agrees with the rows the model holds: all of them, and
/// those touching one id or a set of ids from either end.
async fn assert_edges_agree(model: &[EdgeRow], lmdb: &LmdbIndex, n: usize) {
    assert_eq!(
        sorted(model.iter().cloned()),
        sorted(lmdb.edges_load_all().await.unwrap())
    );
    let probes: Vec<String> = (0..n)
        .map(|i| format!("m{i:03}"))
        .chain(["x".repeat(300), "ünï-gone".into(), "absent".into()])
        .collect();
    let touching = |ids: &[String]| {
        sorted(
            model
                .iter()
                .filter(|r| ids.contains(&r.src_id) || ids.contains(&r.dst_id))
                .cloned(),
        )
    };
    for id in &probes {
        assert_eq!(
            touching(std::slice::from_ref(id)),
            sorted(lmdb.edges_load_touching(id).await.unwrap()),
            "touching {id}"
        );
    }
    for set in [&probes[..3], &probes[5..9], &probes[..]] {
        assert_eq!(
            touching(set),
            sorted(lmdb.edges_load_touching_any(set).await.unwrap())
        );
    }
    assert!(lmdb.edges_load_touching_any(&[]).await.unwrap().is_empty());
}

/// The edge reads held against a plain list of the rows written. (Until
/// 0.12 the LanceDB `edges` table was the reference.)
#[tokio::test]
async fn the_edges_answer_like_the_rows_written() {
    let tmp = tempfile::TempDir::new().unwrap();
    let lmdb = LmdbIndex::new(&tmp.path().join("db"), DIMS).await.unwrap();
    let n = 40;
    let mut rng = Rng(31);
    let mut model = edge_rows(&mut rng, n);
    lmdb.edges_rebuild(&model).await.unwrap();
    assert_edges_agree(&model, &lmdb, n).await;

    // Rewrite some owners: new rows, no rows, and a row for an owner the
    // call does not name (dropped).
    let owners: Vec<String> = (0..n).step_by(3).map(|i| format!("m{i:03}")).collect();
    let mut new_rows: Vec<EdgeRow> = owners
        .iter()
        .enumerate()
        .filter(|(k, _)| k.is_multiple_of(2))
        .map(|(_, o)| {
            let i: usize = o[1..].parse().unwrap();
            edge(&mut rng, i, n)
        })
        .collect();
    new_rows.push(edge(&mut rng, 1, n));
    lmdb.edges_replace_owned(&owners, &new_rows).await.unwrap();
    model.retain(|r| !owners.contains(&r.owner_id));
    model.extend(
        new_rows
            .iter()
            .filter(|r| owners.contains(&r.owner_id))
            .cloned(),
    );
    assert_edges_agree(&model, &lmdb, n).await;

    let gone: Vec<String> = (0..n).step_by(5).map(|i| format!("m{i:03}")).collect();
    lmdb.edges_delete_owned(&gone).await.unwrap();
    model.retain(|r| !gone.contains(&r.owner_id));
    assert_edges_agree(&model, &lmdb, n).await;

    // A rebuild with nothing empties the table.
    lmdb.edges_rebuild(&[]).await.unwrap();
    assert!(lmdb.edges_load_all().await.unwrap().is_empty());
    assert_edges_agree(&[], &lmdb, n).await;
}

// ---- conversations ----------------------------------------------------------

fn hit_ids(hits: &[ConversationHit]) -> Vec<String> {
    hits.iter().map(|h| h.session_id.clone()).collect()
}

fn text(r: &ConversationRow) -> String {
    let mut r = r.clone();
    r.digest_vec.clear();
    r.summary_vec = r.summary_vec.map(|_| Vec::new());
    format!("{r:?}")
}

fn close(a: &[f32], b: &[f32]) {
    let max = a.iter().fold(0f32, |m, x| m.max(x.abs()));
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= max / 254.0 + 1e-6, "{x} vs {y}");
    }
}

/// The exact search over the rows written: each session's better column by
/// squared L2 distance in `f32`, scored `1 / (1 + d)`, the `since` window
/// first, best first.
fn exact_search(
    rows: &BTreeMap<String, ConversationRow>,
    q: &[f32],
    limit: usize,
    since: Option<DateTime<Utc>>,
) -> Vec<(String, f64)> {
    let score = |v: &[f32]| {
        let d: f32 = v.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
        1.0 / (1.0 + f64::from(d))
    };
    let mut out: Vec<(String, f64)> = rows
        .values()
        .filter(|r| since.is_none_or(|c| r.ended_at.is_some_and(|e| e >= c)))
        .map(|r| {
            let best = r
                .summary_vec
                .as_deref()
                .map_or(0.0, score)
                .max(score(&r.digest_vec));
            (r.session_id.clone(), best)
        })
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(limit);
    out
}

/// The harvest index held against the rows written and an exact `f32`
/// search over them. (Until 0.12 the LanceDB `conversations` table was the
/// reference.)
#[tokio::test]
async fn the_harvest_index_answers_like_the_rows_written() {
    let tmp = tempfile::TempDir::new().unwrap();
    let db = tmp.path().join("db");
    assert!(LmdbConversationIndex::open_existing_at(&db)
        .await
        .unwrap()
        .is_none());
    assert!(!db.exists(), "a missing index is not created by a probe");
    let lmdb = LmdbConversationIndex::open_at(&db, DIMS).await.unwrap();
    assert!(LmdbConversationIndex::exists_at(&db).unwrap());
    assert_eq!(lmdb.dimensions(), DIMS);

    let mut rng = Rng(41);
    let centers: Vec<Vec<f32>> = (0..5)
        .map(|_| (0..DIMS).map(|_| rng.unit() as f32 - 0.5).collect())
        .collect();
    let n = 120;
    let digests = vectors(&mut rng, &centers, n);
    let summaries = vectors(&mut rng, &centers, n);
    let rows: Vec<ConversationRow> = (0..n)
        .map(|i| {
            let summary = (!i.is_multiple_of(2)).then(|| summaries[i].clone());
            conversation(&mut rng, i, digests[i].clone(), summary)
        })
        .collect();
    let mut model: BTreeMap<String, ConversationRow> = BTreeMap::new();
    for row in &rows {
        lmdb.upsert(row).await.unwrap();
        model.insert(row.session_id.clone(), row.clone());
    }
    // A re-index replaces, never duplicates.
    lmdb.upsert(&rows[3]).await.unwrap();
    assert_eq!(lmdb.count().await.unwrap(), model.len());

    for row in rows.iter().step_by(7).chain(std::iter::once(&rows[3])) {
        let m = lmdb.fetch(&row.session_id).await.unwrap().unwrap();
        assert_eq!(text(row), text(&m));
        close(&row.digest_vec, &m.digest_vec);
        match (&row.summary_vec, &m.summary_vec) {
            (Some(a), Some(b)) => close(a, b),
            (None, None) => {}
            other => panic!("summary vectors differ: {other:?}"),
        }
        assert_eq!(
            lmdb.digest_sha(&row.session_id).await.unwrap(),
            Some(row.digest_sha256.clone())
        );
    }
    assert!(lmdb.fetch("missing").await.unwrap().is_none());
    assert!(lmdb.fetch("").await.unwrap().is_none());
    assert!(lmdb.digest_sha("missing").await.unwrap().is_none());

    // Writing a fetched row back changes no vector (quantizing twice is a
    // no-op), so a summary edit leaves the digest vector alone.
    let fetched = lmdb.fetch("s-010").await.unwrap().unwrap();
    lmdb.upsert(&fetched).await.unwrap();
    assert_eq!(
        lmdb.fetch("s-010").await.unwrap().unwrap().digest_vec,
        fetched.digest_vec
    );

    let mut want: Vec<(String, String)> = model
        .values()
        .filter_map(|r| Some((r.session_id.clone(), r.summary.clone()?)))
        .collect();
    want.sort();
    let mut got = lmdb.curated_summaries().await.unwrap();
    got.sort();
    assert_eq!(got, want);

    assert_eq!(lmdb.stored_model().await.unwrap(), None);
    lmdb.record_model("onnx/all-MiniLM-L12-v2-u8")
        .await
        .unwrap();
    assert_eq!(
        lmdb.stored_model().await.unwrap().as_deref(),
        Some("onnx/all-MiniLM-L12-v2-u8")
    );

    // Searches, unrestricted and with `since` windows.
    let queries = vectors(&mut rng, &centers, 30);
    let (mut found, mut total, mut worst) = (0usize, 0usize, 0f64);
    for since in [None, Some(at(60, 0)), Some(at(115, 0)), Some(at(900, 0))] {
        for q in &queries {
            let want = exact_search(&model, q, 10, since);
            let got = lmdb.search(q, 10, since).await.unwrap();
            assert_eq!(want.len(), got.len());
            assert!(got.windows(2).all(|w| w[0].score >= w[1].score));
            for h in &got {
                let row = &model[&h.session_id];
                if let Some(cutoff) = since {
                    assert!(h.ended_at.is_some_and(|e| e >= cutoff));
                }
                assert_eq!(
                    (
                        &h.project_id,
                        &h.cwd,
                        &h.git_branch,
                        h.started_at,
                        h.ended_at,
                        &h.first_prompt,
                        &h.summary,
                        h.indexed_complete,
                    ),
                    (
                        &row.project_id,
                        &row.cwd,
                        &row.git_branch,
                        row.started_at,
                        row.ended_at,
                        &row.first_prompt,
                        &row.summary,
                        row.indexed_complete,
                    )
                );
                if let Some((_, score)) = want.iter().find(|(id, _)| *id == h.session_id) {
                    found += 1;
                    worst = worst.max((score - h.score).abs());
                }
            }
            total += want.len();
        }
    }
    let recall = found as f64 / total as f64;
    assert!(recall >= 0.99, "recall@10 {recall}");
    assert!(worst < 0.01, "score differs by {worst}");
    assert!(lmdb.search(&queries[0], 0, None).await.unwrap().is_empty());
    assert!(lmdb.search(&[0.0; DIMS + 1], 5, None).await.is_err());

    // Deletes.
    assert!(lmdb.delete("s-001").await.unwrap());
    assert!(!lmdb.delete("s-001").await.unwrap());
    assert!(!lmdb.delete("").await.unwrap());
    assert_eq!(lmdb.count().await.unwrap(), model.len() - 1);
}

/// The window is applied before the limit: a match inside it is found even
/// when `limit` nearer sessions all ended before it.
#[tokio::test]
async fn the_since_window_is_a_prefilter() {
    let tmp = tempfile::TempDir::new().unwrap();
    let lmdb = LmdbConversationIndex::open_at(&tmp.path().join("db"), DIMS)
        .await
        .unwrap();
    let mut rng = Rng(3);
    let mut query = vec![0.0f32; DIMS];
    query[0] = 1.0;
    for i in 0..20 {
        let mut v = query.clone();
        v[1] = 0.01 * i as f32;
        let mut row = conversation(&mut rng, i + 1, v, None);
        row.ended_at = Some(at(1, 0));
        lmdb.upsert(&row).await.unwrap();
    }
    let mut far = vec![0.0f32; DIMS];
    far[1] = 1.0;
    let mut recent = conversation(&mut rng, 99, far, None);
    recent.ended_at = Some(at(50, 0));
    lmdb.upsert(&recent).await.unwrap();

    let all = lmdb.search(&query, 3, None).await.unwrap();
    assert!(!hit_ids(&all).contains(&recent.session_id));
    let window = lmdb.search(&query, 3, Some(at(40, 0))).await.unwrap();
    assert_eq!(hit_ids(&window), vec![recent.session_id.clone()]);
}

#[tokio::test]
async fn a_width_change_is_refused_until_the_index_is_dropped() {
    let tmp = tempfile::TempDir::new().unwrap();
    let db = tmp.path().join("db");
    let index = LmdbConversationIndex::open_at(&db, DIMS).await.unwrap();
    let mut rng = Rng(9);
    let row = conversation(&mut rng, 1, vec![0.5; DIMS], Some(vec![0.25; DIMS]));
    index.upsert(&row).await.unwrap();
    index.record_model("m").await.unwrap();

    let err = match LmdbConversationIndex::open_at(&db, DIMS * 2).await {
        Ok(_) => panic!("a second width was accepted"),
        Err(e) => format!("{e:#}"),
    };
    assert!(err.contains("reindex --archive-only"), "{err}");

    // The width-agnostic handle: what the rebuild uses.
    let existing = LmdbConversationIndex::open_existing_at(&db)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(existing.dimensions(), DIMS);
    assert_eq!(
        existing.curated_summaries().await.unwrap(),
        vec![(row.session_id.clone(), "summary 1".to_owned())]
    );
    existing.drop_table().await.unwrap();
    assert_eq!(existing.count().await.unwrap(), 0);
    assert_eq!(existing.stored_model().await.unwrap(), None);
    // Dropped: absent to a probe, and a stale handle cannot write a row or
    // a model with no width behind it.
    assert!(!LmdbConversationIndex::exists_at(&db).unwrap());
    assert!(LmdbConversationIndex::open_existing_at(&db)
        .await
        .unwrap()
        .is_none());
    assert!(existing.upsert(&row).await.is_err());
    assert!(existing.record_model("m").await.is_err());
    assert_eq!(existing.count().await.unwrap(), 0);

    let wider = LmdbConversationIndex::open_at(&db, DIMS * 2).await.unwrap();
    let mut row = row.clone();
    row.digest_vec = vec![0.5; DIMS * 2];
    row.summary_vec = None;
    wider.upsert(&row).await.unwrap();
    // The old handle's width no longer holds: its write is refused.
    let mut old = row.clone();
    old.digest_vec = vec![0.5; DIMS];
    assert!(index.upsert(&old).await.is_err());
}

#[tokio::test]
async fn an_owner_too_long_for_a_key_is_left_out_not_fatal() {
    let tmp = tempfile::TempDir::new().unwrap();
    let lmdb = LmdbIndex::new(&tmp.path().join("db"), DIMS).await.unwrap();
    let mut rng = Rng(11);
    let good = edge(&mut rng, 0, 4);
    let mut long = edge(&mut rng, 1, 4);
    long.owner_id = "x".repeat(400);
    long.src_id = long.owner_id.clone();
    let owner = long.owner_id.clone();
    lmdb.edges_rebuild(&[good.clone(), long.clone()])
        .await
        .unwrap();
    let all = lmdb.edges_load_all().await.unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].owner_id, good.owner_id);
    lmdb.edges_replace_owned(&[owner], &[long]).await.unwrap();
    assert_eq!(lmdb.edges_load_all().await.unwrap().len(), 1);
}
