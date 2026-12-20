//! The LMDB edges and harvest index against the LanceDB ones (plan, "Parity
//! test"), on the same generated rows. Edge reads must match exactly;
//! conversation searches are held to the same int8 bounds as the memories'
//! (recall@10 of at least 0.99, scores within 0.01), and the `since` window
//! must be a prefilter.

use std::collections::BTreeSet;

use chrono::Duration;
use engram_types::{LinkKind, LinkOrigin, LinkStatus};

use super::conversations::LmdbConversationIndex;
use super::memories::LmdbIndex;
use super::parity_tests::{at, vectors, Rng, DIMS};
use crate::backend::lance::{conversations::ConversationIndex, edges};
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

fn sorted(mut rows: Vec<EdgeRow>) -> Vec<String> {
    let mut out: Vec<String> = rows.drain(..).map(|r| format!("{r:?}")).collect();
    out.sort();
    out
}

async fn edge_pair() -> (tempfile::TempDir, lancedb::Connection, LmdbIndex) {
    let tmp = tempfile::TempDir::new().unwrap();
    let conn = lancedb::connect(tmp.path().join("lancedb").to_str().unwrap())
        .execute()
        .await
        .unwrap();
    let lmdb = LmdbIndex::new(&tmp.path().join("db"), DIMS).await.unwrap();
    (tmp, conn, lmdb)
}

async fn assert_edges_agree(conn: &lancedb::Connection, lmdb: &LmdbIndex, n: usize) {
    assert_eq!(
        sorted(edges::load_all(conn).await.unwrap()),
        sorted(lmdb.edges_load_all().await.unwrap())
    );
    let probes: Vec<String> = (0..n)
        .map(|i| format!("m{i:03}"))
        .chain(["x".repeat(300), "ünï-gone".into(), "absent".into()])
        .collect();
    for id in &probes {
        assert_eq!(
            sorted(edges::load_touching(conn, id).await.unwrap()),
            sorted(lmdb.edges_load_touching(id).await.unwrap()),
            "touching {id}"
        );
    }
    for set in [&probes[..3], &probes[5..9], &probes[..]] {
        let set = set.to_vec();
        assert_eq!(
            sorted(edges::load_touching_any(conn, &set).await.unwrap()),
            sorted(lmdb.edges_load_touching_any(&set).await.unwrap())
        );
    }
}

#[tokio::test]
async fn the_lmdb_edges_match_the_lance_edges() {
    let (_tmp, conn, lmdb) = edge_pair().await;
    let n = 40;
    let mut rng = Rng(31);
    let rows = edge_rows(&mut rng, n);
    edges::rebuild(&conn, &rows).await.unwrap();
    lmdb.edges_rebuild(&rows).await.unwrap();
    assert_edges_agree(&conn, &lmdb, n).await;

    // Rewrite some owners: new rows, no rows, and a row for an owner the
    // call does not name (dropped by both).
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
    edges::replace_owned(&conn, &owners, &new_rows)
        .await
        .unwrap();
    lmdb.edges_replace_owned(&owners, &new_rows).await.unwrap();
    assert_edges_agree(&conn, &lmdb, n).await;

    let gone: Vec<String> = (0..n).step_by(5).map(|i| format!("m{i:03}")).collect();
    edges::delete_owned(&conn, &gone).await.unwrap();
    lmdb.edges_delete_owned(&gone).await.unwrap();
    assert_edges_agree(&conn, &lmdb, n).await;

    // A rebuild with nothing empties both.
    edges::rebuild(&conn, &[]).await.unwrap();
    lmdb.edges_rebuild(&[]).await.unwrap();
    assert!(lmdb.edges_load_all().await.unwrap().is_empty());
    assert_edges_agree(&conn, &lmdb, n).await;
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

// ---- conversations ----------------------------------------------------------

pub(super) fn conversation(
    rng: &mut Rng,
    i: usize,
    digest: Vec<f32>,
    summary: Option<Vec<f32>>,
) -> ConversationRow {
    let ended = (!i.is_multiple_of(7)).then(|| at(i as i64, (i * 1_000) as u32));
    ConversationRow {
        session_id: format!("s-{i:03}"),
        project_id: "p".into(),
        cwd: i.is_multiple_of(2).then(|| format!("/work/ünï {i}")),
        git_branch: i.is_multiple_of(3).then(|| "main".into()),
        started_at: ended.map(|e| e - Duration::minutes(30)),
        ended_at: ended,
        indexed_at: at(500, 7),
        user_turns: rng.below(50) as u32,
        assistant_turns: rng.below(50) as u32,
        first_prompt: (!i.is_multiple_of(4)).then(|| format!("prompt \"{i}\"")),
        indexed_chars: rng.below(60_000) as u32,
        indexed_complete: !i.is_multiple_of(5),
        digest_sha256: format!("{:064x}", rng.next()),
        summary: summary.as_ref().map(|_| format!("summary {i}")),
        summary_updated_at: summary.as_ref().map(|_| at(501, 9)),
        digest_vec: digest,
        summary_vec: summary,
    }
}

/// A row as text without its vectors (compared with a bound instead).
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

fn hit_ids(hits: &[ConversationHit]) -> Vec<String> {
    hits.iter().map(|h| h.session_id.clone()).collect()
}

/// Each LMDB hit is a Lance hit with the same row fields and a score within
/// 0.01; recall over all queries is returned.
fn compare_hits(lance: &[ConversationHit], lmdb: &[ConversationHit]) -> (usize, usize) {
    for h in lmdb {
        if let Some(l) = lance.iter().find(|l| l.session_id == h.session_id) {
            assert!(
                (l.score - h.score).abs() < 0.01,
                "{} vs {}",
                l.score,
                h.score
            );
            let fields = |h: &ConversationHit| {
                (
                    h.project_id.clone(),
                    h.cwd.clone(),
                    h.git_branch.clone(),
                    h.started_at,
                    h.ended_at,
                    h.first_prompt.clone(),
                    h.summary.clone(),
                    h.indexed_complete,
                )
            };
            assert_eq!(fields(l), fields(h));
        }
    }
    let want: BTreeSet<_> = hit_ids(lance).into_iter().collect();
    let got: BTreeSet<_> = hit_ids(lmdb).into_iter().collect();
    (want.intersection(&got).count(), want.len())
}

#[tokio::test]
async fn the_lmdb_harvest_index_matches_the_lance_one() {
    let tmp = tempfile::TempDir::new().unwrap();
    let lance = ConversationIndex::open_at(&tmp.path().join("lancedb"), DIMS)
        .await
        .unwrap();
    let db = tmp.path().join("db");
    assert!(LmdbConversationIndex::open_existing_at(&db)
        .await
        .unwrap()
        .is_none());
    assert!(!db.exists(), "a missing index is not created by a probe");
    let lmdb = LmdbConversationIndex::open_at(&db, DIMS).await.unwrap();
    assert!(LmdbConversationIndex::exists_at(&db));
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
    for row in &rows {
        lance.upsert(row).await.unwrap();
        lmdb.upsert(row).await.unwrap();
    }
    // A re-index replaces, never duplicates.
    lance.upsert(&rows[3]).await.unwrap();
    lmdb.upsert(&rows[3]).await.unwrap();
    assert_eq!(lance.count().await.unwrap(), lmdb.count().await.unwrap());

    for row in rows.iter().step_by(7).chain(std::iter::once(&rows[3])) {
        let l = lance.fetch(&row.session_id).await.unwrap().unwrap();
        let m = lmdb.fetch(&row.session_id).await.unwrap().unwrap();
        assert_eq!(text(&l), text(&m));
        close(&l.digest_vec, &m.digest_vec);
        match (&l.summary_vec, &m.summary_vec) {
            (Some(a), Some(b)) => close(a, b),
            (None, None) => {}
            other => panic!("summary vectors differ: {other:?}"),
        }
        assert_eq!(
            lance.digest_sha(&row.session_id).await.unwrap(),
            lmdb.digest_sha(&row.session_id).await.unwrap()
        );
    }
    assert!(lmdb.fetch("missing").await.unwrap().is_none());
    assert!(lmdb.fetch("").await.unwrap().is_none());

    // Writing a fetched row back changes no vector (quantizing twice is a
    // no-op), so a summary edit leaves the digest vector alone.
    let fetched = lmdb.fetch("s-010").await.unwrap().unwrap();
    lmdb.upsert(&fetched).await.unwrap();
    assert_eq!(
        lmdb.fetch("s-010").await.unwrap().unwrap().digest_vec,
        fetched.digest_vec
    );

    let mut want = lance.curated_summaries().await.unwrap();
    want.sort();
    assert_eq!(want, lmdb.curated_summaries().await.unwrap());

    assert_eq!(lmdb.stored_model().await.unwrap(), None);
    lmdb.record_model("onnx/all-MiniLM-L12-v2-u8")
        .await
        .unwrap();
    lance
        .record_model("onnx/all-MiniLM-L12-v2-u8")
        .await
        .unwrap();
    assert_eq!(
        lance.stored_model().await.unwrap(),
        lmdb.stored_model().await.unwrap()
    );

    // Searches, unrestricted and with `since` windows.
    let queries = vectors(&mut rng, &centers, 30);
    let (mut found, mut total) = (0, 0);
    for since in [None, Some(at(60, 0)), Some(at(115, 0)), Some(at(900, 0))] {
        for q in &queries {
            let l = lance.search(q, 10, since).await.unwrap();
            let m = lmdb.search(q, 10, since).await.unwrap();
            if let Some(cutoff) = since {
                assert!(m.iter().all(|h| h.ended_at.is_some_and(|e| e >= cutoff)));
            }
            let (f, t) = compare_hits(&l, &m);
            found += f;
            total += t;
        }
    }
    let recall = found as f64 / total as f64;
    assert!(recall >= 0.99, "recall@10 {recall}");
    assert!(lmdb.search(&queries[0], 0, None).await.unwrap().is_empty());
    assert!(lmdb.search(&[0.0; DIMS + 1], 5, None).await.is_err());

    // Deletes.
    assert!(lmdb.delete("s-001").await.unwrap());
    assert!(lance.delete("s-001").await.unwrap());
    assert!(!lmdb.delete("s-001").await.unwrap());
    assert!(!lmdb.delete("").await.unwrap());
    assert_eq!(lance.count().await.unwrap(), lmdb.count().await.unwrap());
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
    assert!(!LmdbConversationIndex::exists_at(&db));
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
