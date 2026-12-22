//! The derived edges on LMDB: the `edges` table, over the `edges` and `edge_ends` databases of `db/index/`.
//! The rows, and what they mean, are in [`crate::index::edges`].
//!
//! Every row belongs to the memory whose file declares it (`owner_id`), and
//! every write replaces an owner's rows as a whole, so `edges` keeps one value
//! per owner: the owner's rows, in the order given. A rewrite is one `put` in
//! one transaction.
//! `edge_ends` finds the rows touching a memory from either end: one empty
//! value per (end, owner), keyed `u32 BE len(end) ‖ end ‖ owner` with the same
//! digest rule as tags for a long end ([`rows::tag_prefix`]).
//!
//! A write that has nothing to change commits nothing, so the
//! generation the caches are keyed on does not move.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use anyhow::{Context, Result};
use heed::{RoTxn, RwTxn};
use serde::{Deserialize, Serialize};

use engram_types::{LinkKind, LinkOrigin, LinkStatus};

use super::codec;
use super::memories::{delete_id, get_id, key_str, put_key, Dbs, LmdbIndex};
use super::rows::{tag_prefix, Ts, MAX_KEYED_TAG_BYTES};
use crate::index::edges::{EdgeField, EdgeRow};

/// One stored row: an [`EdgeRow`] without its owner (the key), with every
/// enum by name so a newer binary's kind, origin or status round-trips.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct StoredEdge {
    src_id: String,
    dst_id: String,
    dst_store: Option<String>,
    kind: String,
    confidence: f64,
    origin: String,
    status: String,
    created_at: Ts,
    src_invalidated: bool,
    note: Option<String>,
    field: String,
}

impl StoredEdge {
    fn of(row: &EdgeRow) -> Self {
        StoredEdge {
            src_id: row.src_id.clone(),
            dst_id: row.dst_id.clone(),
            dst_store: row.dst_store.clone(),
            kind: row.kind.as_str().to_string(),
            confidence: row.confidence,
            origin: row.origin.as_str().to_string(),
            status: row.status.as_str().to_string(),
            created_at: Ts::from(row.created_at),
            src_invalidated: row.src_invalidated,
            note: row.note.clone(),
            field: row.field.as_str().to_string(),
        }
    }

    fn row(self, owner: &str) -> Result<EdgeRow> {
        Ok(EdgeRow {
            owner_id: owner.to_owned(),
            src_id: self.src_id,
            dst_id: self.dst_id,
            dst_store: self.dst_store,
            kind: LinkKind::parse_lenient(&self.kind),
            confidence: self.confidence,
            origin: LinkOrigin::parse_lenient(&self.origin),
            status: LinkStatus::parse_lenient(&self.status),
            created_at: self.created_at.at()?,
            src_invalidated: self.src_invalidated,
            note: self.note,
            field: EdgeField::parse(&self.field),
        })
    }
}

/// The `edge_ends` key of (`end`, `owner`).
fn end_key(end: &str, owner: &str) -> Vec<u8> {
    let mut key = tag_prefix(end);
    key.extend_from_slice(owner.as_bytes());
    key
}

/// The stored rows of `owner`, if any.
fn owned(txn: &RoTxn<'_>, dbs: Dbs, owner: &str) -> heed::Result<Option<Vec<StoredEdge>>> {
    match get_id(dbs.edges, txn, owner)? {
        Some(value) => Ok(Some(codec::decode(value)?)),
        None => Ok(None),
    }
}

/// The stored rows of every owner `keep` accepts.
pub(super) fn stored_by_owner(
    txn: &RoTxn<'_>,
    dbs: Dbs,
    keep: impl Fn(&str) -> bool,
) -> heed::Result<Vec<(String, Vec<StoredEdge>)>> {
    let mut out = Vec::new();
    for item in dbs.edges.iter(txn)? {
        let (key, value) = item?;
        let owner = key_str(key)?;
        if keep(owner) {
            out.push((owner.to_owned(), codec::decode(value)?));
        }
    }
    Ok(out)
}

/// Replaces `owner`'s rows with `rows` (all of them `owner`'s), keeping
/// `edge_ends` in step.
pub(super) fn put_owned(
    txn: &mut RwTxn<'_>,
    dbs: Dbs,
    owner: &str,
    rows: &[StoredEdge],
) -> heed::Result<()> {
    if let Some(old) = owned(txn, dbs, owner)? {
        for edge in &old {
            for end in [&edge.src_id, &edge.dst_id] {
                dbs.edge_ends.delete(txn, &end_key(end, owner))?;
            }
        }
    }
    if rows.is_empty() {
        delete_id(dbs.edges, txn, owner)?;
        return Ok(());
    }
    let key = put_key(owner)?;
    dbs.edges.put(txn, key, &codec::encode(rows)?)?;
    for edge in rows {
        for end in [&edge.src_id, &edge.dst_id] {
            dbs.edge_ends.put(txn, &end_key(end, owner), &[])?;
        }
    }
    Ok(())
}

/// The longest owner id whose keys fit LMDB's 511-byte key limit: an
/// `edge_ends` key is the end's prefix (4 + at most 128 bytes) and the owner.
const MAX_OWNER_BYTES: usize = 511 - 4 - MAX_KEYED_TAG_BYTES;

/// `rows` grouped by owner, in the order given within each owner. An owner
/// id that is empty or too long for a key is left out with a warning (a
/// declared loss: the table is derived, and no memory id is that long), so
/// one bad id cannot fail the write for every other owner.
pub(super) fn by_owner(rows: &[EdgeRow]) -> BTreeMap<&str, Vec<StoredEdge>> {
    let mut out: BTreeMap<&str, Vec<StoredEdge>> = BTreeMap::new();
    for row in rows {
        let owner = row.owner_id.as_str();
        if owner.is_empty() || owner.len() > MAX_OWNER_BYTES {
            tracing::warn!(
                "edge owner id of {} bytes cannot be keyed in LMDB; its edge is not indexed",
                owner.len()
            );
            continue;
        }
        out.entry(row.owner_id.as_str())
            .or_default()
            .push(StoredEdge::of(row));
    }
    out
}

/// The owners with a row that has `end` at either end.
fn owners_touching(txn: &RoTxn<'_>, dbs: Dbs, end: &str) -> heed::Result<Vec<String>> {
    let prefix = tag_prefix(end);
    let mut out = Vec::new();
    for item in dbs
        .edge_ends
        .lazily_decode_data()
        .prefix_iter(txn, &prefix)?
    {
        let (key, _) = item?;
        out.push(key_str(&key[prefix.len()..])?.to_owned());
    }
    Ok(out)
}

/// Index environments whose edge writes fail (test fixtures: an edge write
/// that fails after the memory file is on disk).
#[cfg(any(test, feature = "test-support"))]
static FAILING_EDGE_WRITES: std::sync::Mutex<Vec<std::path::PathBuf>> =
    std::sync::Mutex::new(Vec::new());

/// Makes every later [`LmdbIndex::edges_replace_owned`] (so every edge
/// write of a create, an update or a delete) on the index environment at
/// `dir` fail, in this process. A full rebuild still writes.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn fail_edge_writes_for_test(dir: &std::path::Path) {
    let key = dir
        .canonicalize()
        .unwrap_or_else(|e| panic!("fail_edge_writes_for_test: {}: {e}", dir.display()));
    FAILING_EDGE_WRITES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(key);
}

impl LmdbIndex {
    #[cfg(any(test, feature = "test-support"))]
    fn check_edge_writes(&self) -> Result<()> {
        let failing = FAILING_EDGE_WRITES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let here = self.env_path().canonicalize().ok();
        if here.is_some_and(|here| failing.contains(&here)) {
            anyhow::bail!("edge writes fail here (test fixture)");
        }
        Ok(())
    }

    #[cfg(not(any(test, feature = "test-support")))]
    fn check_edge_writes(&self) -> Result<()> {
        Ok(())
    }

    /// Stores a value that does not decode as `owner`'s rows (a test
    /// fixture: a damaged edges table, whose reads fail until a rebuild).
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) async fn edges_put_undecodable_for_test(&self, owner: &str) -> Result<()> {
        let owner = owner.to_owned();
        self.blocking(move |this| {
            this.write("lmdb damage edges", |txn, dbs| {
                dbs.edges.put(txn, put_key(&owner)?, b"\xff not edges")?;
                Ok(())
            })
        })
        .await
    }

    /// Replaces every row owned by `owner_ids` with `rows` (whose owners must
    /// all be in `owner_ids`), in one transaction. Commits nothing when none
    /// of the owners has a row and `rows` is empty.
    pub(crate) async fn edges_replace_owned(
        &self,
        owner_ids: &[String],
        rows: &[EdgeRow],
    ) -> Result<()> {
        if owner_ids.is_empty() {
            return Ok(());
        }
        self.check_edge_writes()?;
        let owners: BTreeSet<String> = owner_ids.iter().cloned().collect();
        let mut grouped: BTreeMap<String, Vec<StoredEdge>> = owners
            .iter()
            .map(|owner| (owner.clone(), Vec::new()))
            .collect();
        for (owner, stored) in by_owner(rows) {
            // A row whose owner is not named is not this call's to write,
            // as Lance's per-owner filter dropped it.
            if let Some(slot) = grouped.get_mut(owner) {
                *slot = stored;
            }
        }
        self.blocking(move |this| {
            if grouped.values().all(Vec::is_empty) {
                let any = this.read(
                    "lmdb edge owners",
                    || false,
                    |txn, dbs| {
                        for owner in grouped.keys() {
                            if get_id(dbs.edges, txn, owner)?.is_some() {
                                return Ok(true);
                            }
                        }
                        Ok(false)
                    },
                )?;
                if !any {
                    return Ok(());
                }
            }
            this.write("lmdb replace edges", |txn, dbs| {
                for (owner, rows) in &grouped {
                    put_owned(txn, dbs, owner, rows)?;
                }
                Ok(())
            })
        })
        .await
    }

    #[cfg(any(test, feature = "test-support"))]
    /// Replaces every row with `rows` in one transaction. Commits nothing when there were no rows and there are none.
    pub(crate) async fn edges_rebuild(&self, rows: &[EdgeRow]) -> Result<()> {
        let grouped: Vec<(String, Vec<StoredEdge>)> = by_owner(rows)
            .into_iter()
            .map(|(owner, rows)| (owner.to_owned(), rows))
            .collect();
        self.blocking(move |this| {
            if grouped.is_empty() {
                let any = this.read(
                    "lmdb edge count",
                    || false,
                    |txn, dbs| Ok(!dbs.edges.is_empty(txn)?),
                )?;
                if !any {
                    return Ok(());
                }
            }
            this.write("lmdb rebuild edges", |txn, dbs| {
                dbs.edges.clear(txn)?;
                dbs.edge_ends.clear(txn)?;
                for (owner, rows) in &grouped {
                    put_owned(txn, dbs, owner, rows)?;
                }
                Ok(())
            })
        })
        .await
    }

    /// Drops the rows owned by `owner_ids` (their memories were deleted).
    pub(crate) async fn edges_delete_owned(&self, owner_ids: &[String]) -> Result<()> {
        self.edges_replace_owned(owner_ids, &[]).await
    }

    /// Every row (not deduped), by owner.
    pub(crate) async fn edges_load_all(&self) -> Result<Vec<EdgeRow>> {
        let stored = self
            .blocking(|this| {
                this.read("lmdb edges", Vec::new, |txn, dbs| {
                    stored_by_owner(txn, dbs, |_| true)
                })
            })
            .await?;
        rows_of(stored, |_| true)
    }

    /// The rows touching `id` from either end (not deduped).
    pub(crate) async fn edges_load_touching(&self, id: &str) -> Result<Vec<EdgeRow>> {
        self.edges_load_touching_any(&[id.to_owned()]).await
    }

    /// The rows touching any of `ids` from either end (not deduped), each
    /// once, by owner.
    pub(crate) async fn edges_load_touching_any(&self, ids: &[String]) -> Result<Vec<EdgeRow>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let wanted: BTreeSet<String> = ids.iter().cloned().collect();
        let lookup = wanted.clone();
        let stored = self
            .blocking(move |this| {
                this.read("lmdb edges touching", Vec::new, |txn, dbs| {
                    let mut owners = BTreeSet::new();
                    for id in &lookup {
                        owners.extend(owners_touching(txn, dbs, id)?);
                    }
                    let mut out = Vec::new();
                    for owner in owners {
                        if let Some(rows) = owned(txn, dbs, &owner)? {
                            out.push((owner, rows));
                        }
                    }
                    Ok(out)
                })
            })
            .await?;
        let wanted: HashSet<&str> = wanted.iter().map(String::as_str).collect();
        rows_of(stored, |e| {
            wanted.contains(e.src_id.as_str()) || wanted.contains(e.dst_id.as_str())
        })
    }
}

/// The [`EdgeRow`]s of `stored` that `keep` accepts.
fn rows_of(
    stored: Vec<(String, Vec<StoredEdge>)>,
    keep: impl Fn(&StoredEdge) -> bool,
) -> Result<Vec<EdgeRow>> {
    let mut out = Vec::new();
    for (owner, rows) in stored {
        for edge in rows {
            if keep(&edge) {
                out.push(
                    edge.row(&owner)
                        .with_context(|| format!("edge row of {owner}"))?,
                );
            }
        }
    }
    Ok(out)
}
