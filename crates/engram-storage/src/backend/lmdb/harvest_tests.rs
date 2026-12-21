//! The LMDB edges and harvest index on their own: edge writes that change
//! nothing, owners too long for a key, the `since` window as a prefilter,
//! and a width change. (Until 0.12 the same rows were also held to the
//! LanceDB tables' answers.)

use engram_types::{LinkKind, LinkOrigin, LinkStatus};

use super::conversations::LmdbConversationIndex;
use super::fixtures::{at, conversation, Rng, DIMS};
use super::memories::LmdbIndex;
use crate::index::conversations::ConversationHit;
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

// ---- conversations ----------------------------------------------------------

fn hit_ids(hits: &[ConversationHit]) -> Vec<String> {
    hits.iter().map(|h| h.session_id.clone()).collect()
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
