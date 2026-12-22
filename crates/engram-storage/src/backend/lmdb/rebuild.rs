//! The write of a reindex: rows, tags, vectors and edges in **one**
//! transaction.
//!
//! A reindex used to clear the rows in one commit and write them back in
//! others. A kill between them left an empty index no later open repaired,
//! lost the rows of files that do not parse (they were only in the dead
//! process's memory), and a reader in between saw no memories, so also no
//! harvest pins (LM-5, ST-3). In one transaction a reader sees the old index
//! or the new one, and a kill leaves the old one.

use std::collections::HashSet;

use anyhow::Result;

use super::codec;
use super::edges::{by_owner, put_owned, StoredEdge};
use super::memories::{
    delete_id, delete_row, indexable, key_str, put_key, put_row, tags_of, LmdbIndex,
};
use super::rows::{encode_entry, tag_key};
use crate::index::edges::EdgeRow;
use crate::index::IndexEntry;

/// What a reindex writes.
pub(crate) struct Rebuild {
    /// The rows derived from this checkout's files.
    pub rows: Vec<IndexEntry>,
    /// Every memory that has a parsed file here. The row of one that is not
    /// in `rows` stays.
    pub local: HashSet<String>,
    /// Every edge a memory of `local` owns.
    pub edges: Vec<EdgeRow>,
    /// The other memories whose rows, vectors and edges stay as they are.
    pub keep: Keep,
    /// The kept memories whose files are here and do not parse.
    pub unparseable: HashSet<String>,
    /// Write rows and tags from nothing (a full pass), not over what is
    /// there (an incremental one).
    pub fresh: bool,
}

/// Which memories without a parsed file here stay in the index.
pub(crate) enum Keep {
    /// Every one: another checkout may have its file.
    All,
    /// These; the rest are deleted memories.
    Ids(HashSet<String>),
}

impl Keep {
    pub(crate) fn has(&self, id: &str) -> bool {
        match self {
            Keep::All => true,
            Keep::Ids(ids) => ids.contains(id),
        }
    }
}

/// A row carried over as its stored bytes.
struct KeptRow {
    id: String,
    filter: Vec<u8>,
    rest: Option<Vec<u8>>,
    tags: Vec<String>,
}

impl LmdbIndex {
    /// Writes `plan` in one transaction. Returns the kept owners whose edges
    /// did not decode and are gone: their files are in another checkout, so
    /// an error would block every rebuild here with nothing to repair. For a
    /// file here that does not parse it is an error: fixing the file repairs
    /// both.
    pub(crate) async fn rebuild(&self, plan: Rebuild) -> Result<Vec<String>> {
        let Rebuild {
            rows,
            local,
            edges,
            keep,
            unparseable,
            fresh,
        } = plan;
        // A row whose id LMDB cannot key is left out with a warning.
        let rows = rows
            .iter()
            .filter(|e| indexable(&e.id, "row"))
            .map(|e| Ok((e.id.clone(), encode_entry(e)?, e.tags.clone())))
            .collect::<Result<Vec<_>>>()?;
        let edges: Vec<(String, Vec<StoredEdge>)> = by_owner(&edges)
            .into_iter()
            .map(|(owner, rows)| (owner.to_owned(), rows))
            .collect();
        self.blocking(move |this| {
            let derived: HashSet<&str> = rows.iter().map(|(id, _, _)| id.as_str()).collect();
            this.write("lmdb rebuild index", |txn, dbs| {
                let gone = |id: &str| !local.contains(id) && !keep.has(id);

                if fresh {
                    let mut kept = Vec::new();
                    for item in dbs.filter.iter(txn)? {
                        let (key, value) = item?;
                        let id = key_str(key)?;
                        if derived.contains(id) || gone(id) {
                            continue;
                        }
                        kept.push(KeptRow {
                            id: id.to_owned(),
                            filter: value.to_vec(),
                            rest: dbs.memories.get(txn, key)?.map(<[u8]>::to_vec),
                            tags: tags_of(value),
                        });
                    }
                    dbs.filter.clear(txn)?;
                    dbs.memories.clear(txn)?;
                    dbs.tags.clear(txn)?;
                    for row in &kept {
                        let key = put_key(&row.id)?;
                        dbs.filter.put(txn, key, &row.filter)?;
                        if let Some(rest) = &row.rest {
                            dbs.memories.put(txn, key, rest)?;
                        }
                        for tag in &row.tags {
                            dbs.tags.put(txn, &tag_key(tag, &row.id), &[])?;
                        }
                    }
                } else {
                    let mut stale = Vec::new();
                    for item in dbs.filter.lazily_decode_data().iter(txn)? {
                        let id = key_str(item?.0)?;
                        if gone(id) {
                            stale.push(id.to_owned());
                        }
                    }
                    for id in &stale {
                        delete_row(txn, dbs, id)?;
                    }
                }
                for (id, value, tags) in &rows {
                    put_row(txn, dbs, id, value, tags)?;
                }

                let mut orphans = Vec::new();
                for item in dbs.vectors.lazily_decode_data().iter(txn)? {
                    let id = key_str(item?.0)?;
                    if gone(id) {
                        orphans.push(id.to_owned());
                    }
                }
                for id in &orphans {
                    delete_id(dbs.vectors, txn, id)?;
                }

                let mut undecodable = Vec::new();
                let mut kept = Vec::new();
                for item in dbs.edges.iter(txn)? {
                    let (key, value) = item?;
                    let owner = key_str(key)?;
                    if local.contains(owner) || gone(owner) {
                        continue;
                    }
                    match codec::decode::<Vec<StoredEdge>>(value) {
                        Ok(rows) => kept.push((owner.to_owned(), rows)),
                        Err(err) if unparseable.contains(owner) => {
                            return Err(heed::Error::Decoding(
                                format!(
                                    "the relations of memory {owner}, whose file is \
                                     unparseable, do not read ({err}); nothing was changed: \
                                     fix the file and reindex"
                                )
                                .into(),
                            ));
                        }
                        Err(_) => undecodable.push(owner.to_owned()),
                    }
                }
                if !dbs.edges.is_empty(txn)? {
                    dbs.edges.clear(txn)?;
                    dbs.edge_ends.clear(txn)?;
                }
                for (owner, rows) in kept.iter().chain(&edges) {
                    put_owned(txn, dbs, owner, rows)?;
                }
                Ok(undecodable)
            })
        })
        .await
    }
}
