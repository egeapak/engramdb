//! The harvest index on LMDB: what `backend::lance::conversations` does for
//! the `conversations` table, over the `conversations` database of
//! `db/conversations/`. The rows, and what the table holds, are in
//! [`crate::index::conversations`].
//!
//! One value per session, keyed by the session id. Both vectors are int8 with
//! a scale and an f32 norm² ([`super::vectors`], one chunk each), like the
//! memories' vectors (plan D12); [`LmdbConversationIndex::fetch`] gives them
//! back dequantized, and quantizing those again gives the same int8 values
//! and scale, so a summary update that writes the whole row back keeps the
//! vector's direction. Its norm² is computed again from the dequantized
//! values, so the first such write moves its distances by about 1e-3.
//!
//! `meta` holds the vector width (`vector_dims`, set when the environment is
//! created, as Lance fixed it at table creation) and the embedding model id
//! (`embedding_model`, Lance's schema metadata). The environment is kept, not
//! derived: a curated summary cannot be recreated.
//!
//! A search reads every row (a few thousand at most), so `since` is a
//! prefilter by construction: a session outside the window is never a
//! candidate.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use heed::{RoTxn, RwTxn};
use serde::{Deserialize, Serialize};

use super::codec;
use super::env::{Db, LmdbEnv, Tables};
use super::export::{checked_line, parse_lines, TableExport, VectorJson};
use super::memories::{delete_id, get_id, key_str, put_key, to_heed};
use super::rows::{RawBytes, Ts};
use super::spec::CONVERSATIONS;
use super::vectors::{self, Candidate, Query, TopK};
use crate::index::conversations::{ConversationHit, ConversationRow, MatchedOn};

const TABLE: &str = "conversations";
const DIMS_KEY: &[u8] = b"vector_dims";
const MODEL_KEY: &[u8] = b"embedding_model";

#[derive(Clone, Copy)]
struct Dbs {
    rows: Db,
    meta: Db,
}

impl Dbs {
    fn of(t: &Tables) -> Option<Dbs> {
        Some(Dbs {
            rows: t.get(TABLE)?,
            meta: t.meta()?,
        })
    }

    fn need(t: &Tables) -> heed::Result<Dbs> {
        Dbs::of(t).ok_or_else(|| {
            heed::Error::Decoding("the conversations environment is not set up".into())
        })
    }
}

/// One stored row: a [`ConversationRow`] without its session id (the key),
/// with its vectors as [`vectors::encode`] values.
#[derive(Serialize, Deserialize)]
struct Stored<'a> {
    project_id: String,
    cwd: Option<String>,
    git_branch: Option<String>,
    started_at: Option<Ts>,
    ended_at: Option<Ts>,
    indexed_at: Ts,
    user_turns: u32,
    assistant_turns: u32,
    first_prompt: Option<String>,
    indexed_chars: u32,
    indexed_complete: bool,
    digest_sha256: String,
    summary: Option<String>,
    summary_updated_at: Option<Ts>,
    #[serde(borrow)]
    digest_vec: RawBytes<'a>,
    #[serde(borrow)]
    summary_vec: Option<RawBytes<'a>>,
}

fn opt_at(ts: Option<Ts>) -> Result<Option<DateTime<Utc>>> {
    ts.map(Ts::at).transpose()
}

/// The one chunk of an encoded vector, dequantized.
fn vector_of(bytes: &[u8]) -> Result<Vec<f32>> {
    let view = vectors::view(bytes)?;
    let chunk = view
        .chunks()
        .next()
        .context("a stored conversation vector has no values")?;
    Ok(chunk.dequantize())
}

impl Stored<'_> {
    fn row(&self, session_id: &str) -> Result<ConversationRow> {
        Ok(ConversationRow {
            session_id: session_id.to_owned(),
            project_id: self.project_id.clone(),
            cwd: self.cwd.clone(),
            git_branch: self.git_branch.clone(),
            started_at: opt_at(self.started_at)?,
            ended_at: opt_at(self.ended_at)?,
            indexed_at: self.indexed_at.at()?,
            user_turns: self.user_turns,
            assistant_turns: self.assistant_turns,
            first_prompt: self.first_prompt.clone(),
            indexed_chars: self.indexed_chars,
            indexed_complete: self.indexed_complete,
            digest_sha256: self.digest_sha256.clone(),
            summary: self.summary.clone(),
            summary_updated_at: opt_at(self.summary_updated_at)?,
            digest_vec: vector_of(self.digest_vec.0)?,
            summary_vec: self.summary_vec.map(|v| vector_of(v.0)).transpose()?,
        })
    }

    fn hit(&self, session_id: &str, score: f64, matched_on: MatchedOn) -> Result<ConversationHit> {
        Ok(ConversationHit {
            session_id: session_id.to_owned(),
            project_id: self.project_id.clone(),
            cwd: self.cwd.clone(),
            git_branch: self.git_branch.clone(),
            started_at: opt_at(self.started_at)?,
            ended_at: opt_at(self.ended_at)?,
            first_prompt: self.first_prompt.clone(),
            summary: self.summary.clone(),
            indexed_complete: self.indexed_complete,
            score,
            matched_on,
        })
    }
}

fn stored_width(txn: &RoTxn<'_>, meta: Db) -> heed::Result<Option<usize>> {
    Ok(meta
        .get(txn, DIMS_KEY)?
        .and_then(|b| <[u8; 4]>::try_from(b).ok())
        .map(|b| u32::from_be_bytes(b) as usize))
}

fn width_mismatch(stored: usize, configured: usize) -> anyhow::Error {
    anyhow::anyhow!(
        "the conversations table stores {stored}-dimension vectors but this project is \
         configured for {configured} — every conversation-index write and search would fail \
         against it. Run `engramdb reindex --archive-only` to rebuild the rows at the new \
         width from the stored transcript copies."
    )
}

/// The error for a write through a handle whose index was dropped.
fn dropped() -> anyhow::Error {
    anyhow::anyhow!(
        "the conversation index was dropped after this handle was opened; open it again"
    )
}

/// What [`LmdbConversationIndex::fill_missing`] did.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Filled {
    /// Rows written, a row that only took a summary included.
    pub(crate) rows: usize,
    /// Why the rows themselves were not taken (another embedding model).
    pub(crate) refused: Option<String>,
}

/// Handle on one project's harvest index in LMDB.
#[derive(Clone)]
pub(crate) struct LmdbConversationIndex {
    env: LmdbEnv,
    dimensions: usize,
}

impl LmdbConversationIndex {
    /// Whether the store under `db_dir` (its `db/` folder) has a harvest
    /// index: an environment with a recorded width, so a dropped index is
    /// absent. Creates nothing; a failed read is "no index", as on Lance.
    /// Blocking: it opens the environment read-only.
    pub(crate) fn exists_at(db_dir: &Path) -> bool {
        match LmdbEnv::open_read_only(db_dir, &CONVERSATIONS) {
            Ok(Some(env)) => env
                .read("lmdb conversation width", |txn, t| match t.meta() {
                    Some(meta) => stored_width(txn, meta),
                    None => Ok(None),
                })
                .is_ok_and(|width| width.is_some()),
            _ => false,
        }
    }

    /// Opens (creating if absent) the index under `db_dir`, refusing one set
    /// up for another vector width.
    pub(crate) async fn open_at(db_dir: &Path, dimensions: usize) -> Result<Self> {
        if dimensions == 0 {
            bail!("conversation index needs a non-zero embedding width");
        }
        let db_dir = db_dir.to_path_buf();
        tokio::task::spawn_blocking(move || {
            let (env, _) = LmdbEnv::open_writable(&db_dir, &CONVERSATIONS)?;
            let width = u32::try_from(dimensions).context("vector width too large")?;
            let stored = env.read("lmdb conversation width", |txn, t| match t.meta() {
                Some(meta) => stored_width(txn, meta),
                None => Ok(None),
            })?;
            let stored = match stored {
                Some(stored) => Some(stored),
                // Set inside the write, so two openers of other widths cannot
                // both see none and both set theirs.
                None => env.write("lmdb conversation width", |txn, t| {
                    let meta = Dbs::need(t)?.meta;
                    let stored = stored_width(txn, meta)?;
                    if stored.is_none() {
                        meta.put(txn, DIMS_KEY, &width.to_be_bytes())?;
                    }
                    Ok(stored)
                })?,
            };
            if let Some(stored) = stored.filter(|s| *s != dimensions) {
                return Err(width_mismatch(stored, dimensions));
            }
            Ok(LmdbConversationIndex { env, dimensions })
        })
        .await
        .context("LMDB open task failed")?
    }

    /// The width the index under `db_dir` was set up with, or `None` when
    /// there is none. Creates nothing. Blocking: it opens the environment
    /// read-only.
    pub(crate) fn stored_width_at(db_dir: &Path) -> Option<usize> {
        match LmdbEnv::open_read_only(db_dir, &CONVERSATIONS) {
            Ok(Some(env)) => env
                .read("lmdb conversation width", |txn, t| match t.meta() {
                    Some(meta) => stored_width(txn, meta),
                    None => Ok(None),
                })
                .ok()
                .flatten(),
            _ => None,
        }
    }

    /// Opens an **existing** index at whatever width it was set up with, or
    /// `None` when there is none. Never creates one.
    pub(crate) async fn open_existing_at(db_dir: &Path) -> Result<Option<Self>> {
        let db_dir = db_dir.to_path_buf();
        tokio::task::spawn_blocking(move || {
            if !Self::exists_at(&db_dir) {
                return Ok(None);
            }
            let (env, _) = LmdbEnv::open_writable(&db_dir, &CONVERSATIONS)?;
            let stored = env.read("lmdb conversation width", |txn, t| match t.meta() {
                Some(meta) => stored_width(txn, meta),
                None => Ok(None),
            })?;
            Ok(stored.map(|dimensions| LmdbConversationIndex { env, dimensions }))
        })
        .await
        .context("LMDB open task failed")?
    }

    async fn blocking<R: Send + 'static>(
        &self,
        f: impl FnOnce(&Self) -> Result<R> + Send + 'static,
    ) -> Result<R> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || f(&this))
            .await
            .context("LMDB task failed")?
    }

    fn read<R>(
        &self,
        op: &'static str,
        empty: impl FnOnce() -> R,
        f: impl FnOnce(&RoTxn<'_>, Dbs) -> heed::Result<R>,
    ) -> Result<R> {
        Ok(self.env.read(op, |txn, t| match Dbs::of(t) {
            Some(dbs) => f(txn, dbs),
            None => Ok(empty()),
        })?)
    }

    fn write<R>(
        &self,
        op: &'static str,
        mut f: impl FnMut(&mut RwTxn<'_>, Dbs) -> heed::Result<R>,
    ) -> Result<R> {
        Ok(self.env.write(op, |txn, t| f(txn, Dbs::need(t)?))?)
    }

    /// Removes every row, the recorded model and the width, so the next
    /// [`Self::open_at`] sets the index up again (Lance's `drop_table`).
    pub(crate) async fn drop_table(&self) -> Result<()> {
        self.blocking(|this| {
            this.write("lmdb drop conversations", |txn, dbs| {
                dbs.rows.clear(txn)?;
                dbs.meta.delete(txn, DIMS_KEY)?;
                dbs.meta.delete(txn, MODEL_KEY)?;
                Ok(())
            })
        })
        .await
    }

    /// Every curated summary, as `(session_id, summary)`, by session id.
    pub(crate) async fn curated_summaries(&self) -> Result<Vec<(String, String)>> {
        self.blocking(|this| {
            this.read("lmdb curated summaries", Vec::new, |txn, dbs| {
                let mut out = Vec::new();
                for item in dbs.rows.iter(txn)? {
                    let (key, value) = item?;
                    let stored: Stored<'_> = codec::decode_borrowed(value)?;
                    if let Some(summary) = stored.summary {
                        out.push((key_str(key)?.to_owned(), summary));
                    }
                }
                Ok(out)
            })
        })
        .await
    }

    /// The vector width the index was set up with.
    pub(crate) fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// The embedding model id recorded for every row, if any.
    pub(crate) async fn stored_model(&self) -> Result<Option<String>> {
        self.blocking(|this| {
            this.read(
                "lmdb conversation model",
                || None,
                |txn, dbs| match dbs.meta.get(txn, MODEL_KEY)? {
                    Some(bytes) => Ok(Some(
                        std::str::from_utf8(bytes)
                            .map_err(|e| heed::Error::Decoding(Box::new(e)))?
                            .to_owned(),
                    )),
                    None => Ok(None),
                },
            )
        })
        .await
    }

    /// Records `model` as the embedding model of every row. Commits nothing
    /// when it is already recorded.
    pub(crate) async fn record_model(&self, model: &str) -> Result<()> {
        if self.stored_model().await?.as_deref() == Some(model) {
            return Ok(());
        }
        let model = model.to_owned();
        self.blocking(move |this| {
            this.write("lmdb record conversation model", |txn, dbs| {
                if stored_width(txn, dbs.meta)?.is_none() {
                    return Err(to_heed(dropped()));
                }
                dbs.meta.put(txn, MODEL_KEY, model.as_bytes())
            })
        })
        .await
    }

    fn check_width(&self, v: &[f32], column: &str) -> Result<()> {
        if v.len() != self.dimensions {
            bail!(
                "conversation {column} has {} dimensions but the index expects {} — the \
                 embedding provider and [embeddings].dimensions disagree",
                v.len(),
                self.dimensions
            );
        }
        Ok(())
    }

    /// One row's stored value, its vectors checked against the width.
    fn encode_row(&self, row: &ConversationRow) -> Result<Vec<u8>> {
        self.check_width(&row.digest_vec, "digest_vec")?;
        if let Some(v) = &row.summary_vec {
            self.check_width(v, "summary_vec")?;
        }
        let digest = vectors::encode(std::slice::from_ref(&row.digest_vec), self.dimensions, None)?;
        let summary = row
            .summary_vec
            .as_ref()
            .map(|v| vectors::encode(std::slice::from_ref(v), self.dimensions, None))
            .transpose()?;
        let value = codec::encode(&Stored {
            project_id: row.project_id.clone(),
            cwd: row.cwd.clone(),
            git_branch: row.git_branch.clone(),
            started_at: row.started_at.map(Ts::from),
            ended_at: row.ended_at.map(Ts::from),
            indexed_at: Ts::from(row.indexed_at),
            user_turns: row.user_turns,
            assistant_turns: row.assistant_turns,
            first_prompt: row.first_prompt.clone(),
            indexed_chars: row.indexed_chars,
            indexed_complete: row.indexed_complete,
            digest_sha256: row.digest_sha256.clone(),
            summary: row.summary.clone(),
            summary_updated_at: row.summary_updated_at.map(Ts::from),
            digest_vec: RawBytes(&digest),
            summary_vec: summary.as_deref().map(RawBytes),
        })?;
        Ok(value)
    }

    /// Inserts or replaces one session's row.
    pub(crate) async fn upsert(&self, row: &ConversationRow) -> Result<()> {
        let value = self.encode_row(row)?;
        let id = row.session_id.clone();
        let width = self.dimensions;
        self.blocking(move |this| {
            this.write("lmdb upsert conversation", |txn, dbs| {
                // The width can change under a long-lived handle (a
                // `drop_table` and a new open at another width).
                match stored_width(txn, dbs.meta)? {
                    Some(stored) if stored != width => {
                        return Err(to_heed(width_mismatch(stored, width)));
                    }
                    Some(_) => {}
                    // Dropped under this handle: a row now would have no
                    // width, and a later open could record another one.
                    None => return Err(to_heed(dropped())),
                }
                dbs.rows.put(txn, put_key(&id)?, &value)
            })
        })
        .await
    }

    /// Writes each row whose session has none here (when its `bool` allows
    /// a new row), in one transaction, and records `model` when no model is
    /// recorded; returns how many rows were written. With another model than
    /// the recorded one no row is written and no vector is taken, only the
    /// text of a curated summary for a session that has a row here, and the
    /// reason is returned ([`Filled::refused`]). The import of an
    /// upgraded store's LanceDB rows (plan phase 3), which never replaces a
    /// row this index already holds, except its curated summary: a row here
    /// whose summary is older than the imported row's (or which has none)
    /// takes the imported summary, its vector and its time, and keeps
    /// everything else (an older process may add a summary after the first
    /// copy, and a summary cannot be recreated).
    pub(crate) async fn fill_missing(
        &self,
        rows: &[(ConversationRow, bool)],
        model: Option<String>,
    ) -> Result<Filled> {
        let mut values = Vec::with_capacity(rows.len());
        for (row, may_insert) in rows {
            if super::memories::id_key(&row.session_id).is_none() {
                tracing::warn!(
                    "conversations: a session id of {} bytes cannot be an LMDB key; its row \
                     is not imported",
                    row.session_id.len()
                );
                continue;
            }
            values.push((row.session_id.clone(), *may_insert, self.encode_row(row)?));
        }
        let width = self.dimensions;
        self.blocking(move |this| {
            this.write("lmdb fill missing conversations", |txn, dbs| {
                match stored_width(txn, dbs.meta)? {
                    Some(stored) if stored != width => {
                        return Err(to_heed(width_mismatch(stored, width)));
                    }
                    Some(_) => {}
                    None => return Err(to_heed(dropped())),
                }
                let mut refused = None;
                if let Some(model) = &model {
                    match dbs.meta.get(txn, MODEL_KEY)? {
                        None => dbs.meta.put(txn, MODEL_KEY, model.as_bytes())?,
                        // Rows of another model would be searched as if
                        // they were this one's: they are left out.
                        Some(stored) if stored != model.as_bytes() => {
                            refused = Some(format!(
                                "its conversations were embedded by {model} and the \
                                 conversation index here by {}",
                                String::from_utf8_lossy(stored)
                            ));
                        }
                        Some(_) => {}
                    }
                }
                let mut n = 0;
                for (id, may_insert, value) in &values {
                    let Some(here) = get_id(dbs.rows, txn, id)? else {
                        if *may_insert && refused.is_none() {
                            dbs.rows.put(txn, put_key(id)?, value)?;
                            n += 1;
                        }
                        continue;
                    };
                    let here: Stored<'_> = codec::decode_borrowed(here)?;
                    let imported: Stored<'_> = codec::decode_borrowed(value)?;
                    let at = |s: &Stored<'_>| s.summary_updated_at.and_then(|t| t.at().ok());
                    let newer = match (at(&imported), at(&here)) {
                        (Some(theirs), Some(ours)) => theirs > ours,
                        (Some(_), None) => true,
                        (None, _) => false,
                    };
                    if !newer || imported.summary.is_none() {
                        continue;
                    }
                    let merged = codec::encode(&Stored {
                        summary: imported.summary,
                        summary_updated_at: imported.summary_updated_at,
                        // Another model's vector would be searched as if it
                        // were this one's; `reindex --archive-only` embeds
                        // the text.
                        summary_vec: imported.summary_vec.filter(|_| refused.is_none()),
                        ..here
                    })?;
                    dbs.rows.put(txn, put_key(id)?, &merged)?;
                    n += 1;
                }
                Ok(Filled { rows: n, refused })
            })
        })
        .await
    }

    /// The digest checksum recorded for one session, if it is indexed.
    pub(crate) async fn digest_sha(&self, session_id: &str) -> Result<Option<String>> {
        let id = session_id.to_owned();
        self.blocking(move |this| {
            this.read(
                "lmdb conversation digest",
                || None,
                |txn, dbs| match get_id(dbs.rows, txn, &id)? {
                    Some(value) => {
                        let stored: Stored<'_> = codec::decode_borrowed(value)?;
                        Ok(Some(stored.digest_sha256))
                    }
                    None => Ok(None),
                },
            )
        })
        .await
    }

    /// One row, vectors dequantized.
    pub(crate) async fn fetch(&self, session_id: &str) -> Result<Option<ConversationRow>> {
        let id = session_id.to_owned();
        self.blocking(move |this| {
            this.read(
                "lmdb fetch conversation",
                || None,
                |txn, dbs| match get_id(dbs.rows, txn, &id)? {
                    Some(value) => {
                        let stored: Stored<'_> = codec::decode_borrowed(value)?;
                        Ok(Some(stored.row(&id).map_err(to_heed)?))
                    }
                    None => Ok(None),
                },
            )
        })
        .await
    }

    /// Drops one session's row; whether it was there. Commits nothing when
    /// it was not.
    pub(crate) async fn delete(&self, session_id: &str) -> Result<bool> {
        if self.digest_sha(session_id).await?.is_none() {
            return Ok(false);
        }
        let id = session_id.to_owned();
        self.blocking(move |this| {
            this.write("lmdb delete conversation", |txn, dbs| {
                delete_id(dbs.rows, txn, &id)
            })
        })
        .await
    }

    /// Number of indexed conversations.
    pub(crate) async fn count(&self) -> Result<usize> {
        self.blocking(|this| {
            this.read(
                "lmdb count conversations",
                || 0,
                |txn, dbs| Ok(dbs.rows.len(txn)? as usize),
            )
        })
        .await
    }

    /// Searches both vectors and merges them per session: the better score
    /// wins, and an exact tie goes to the summary. `since` keeps only the
    /// sessions whose end is at or after it (a session with no end is left
    /// out), before the `limit` is applied.
    pub(crate) async fn search(
        &self,
        query: &[f32],
        limit: usize,
        since: Option<DateTime<Utc>>,
    ) -> Result<Vec<ConversationHit>> {
        self.check_width(query, "query vector")?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let query = Query::new(query);
        let hits = self
            .blocking(move |this| {
                this.read("lmdb search conversations", Vec::new, |txn, dbs| {
                    search(txn, dbs, &query, limit, since).map_err(to_heed)
                })
            })
            .await?;
        let mut best: HashMap<String, ConversationHit> = HashMap::new();
        for hit in hits {
            match best.entry(hit.session_id.clone()) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(hit);
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    let keep = hit.score > o.get().score
                        || (hit.score == o.get().score && hit.matched_on == MatchedOn::Summary);
                    if keep {
                        o.insert(hit);
                    }
                }
            }
        }
        let mut out: Vec<ConversationHit> = best.into_values().collect();
        out.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.session_id.cmp(&b.session_id))
        });
        out.truncate(limit);
        Ok(out)
    }
}

/// The `limit` nearest sessions of each column, as hits (both columns'
/// lists, not yet merged).
fn search(
    txn: &RoTxn<'_>,
    dbs: Dbs,
    query: &Query,
    limit: usize,
    since: Option<DateTime<Utc>>,
) -> Result<Vec<ConversationHit>> {
    let mut ids: Vec<String> = Vec::new();
    let mut digest = TopK::new(limit);
    let mut summary = TopK::new(limit);
    let mut values = Vec::new();
    let mut distance = |bytes: &[u8]| -> Result<Option<f32>> {
        let view = vectors::view(bytes)?;
        if view.header.dims as usize != query.values.len() {
            bail!(
                "a stored conversation vector has {} dimensions, the query {}",
                view.header.dims,
                query.values.len()
            );
        }
        Ok(view.chunks().next().map(|c| {
            c.int8_into(&mut values);
            query.distance(&values, c.scale, c.norm2)
        }))
    };
    for item in dbs.rows.iter(txn)? {
        let (key, value) = item?;
        let stored: Stored<'_> = codec::decode_borrowed(value)?;
        if let Some(cutoff) = since {
            // An unreadable end time is outside the window, as on Lance.
            let end = opt_at(stored.ended_at).ok().flatten();
            if !end.is_some_and(|end| end >= cutoff) {
                continue;
            }
        }
        let n = u32::try_from(ids.len()).context("too many conversations")?;
        ids.push(key_str(key)?.to_owned());
        if let Some(d) = distance(stored.digest_vec.0)? {
            let c = Candidate {
                distance: d,
                memory: n,
                chunk: 0,
            };
            digest.push(c, &ids);
        }
        if let Some(v) = stored.summary_vec {
            if let Some(d) = distance(v.0)? {
                let c = Candidate {
                    distance: d,
                    memory: n,
                    chunk: 0,
                };
                summary.push(c, &ids);
            }
        }
    }
    let mut out = Vec::new();
    for (top, matched_on) in [
        (digest.finish(&ids), MatchedOn::Digest),
        (summary.finish(&ids), MatchedOn::Summary),
    ] {
        for c in top {
            let id = &ids[c.memory as usize];
            let value = get_id(dbs.rows, txn, id)?
                .with_context(|| format!("conversation {id} vanished inside one read"))?;
            let stored: Stored<'_> = codec::decode_borrowed(value)?;
            out.push(stored.hit(id, 1.0 / (1.0 + f64::from(c.distance)), matched_on)?);
        }
    }
    Ok(out)
}

/// One exported row: the session id (the key), then the row's fields, its
/// vectors spelled out ([`VectorJson`]).
#[derive(Serialize, Deserialize)]
struct Record {
    session_id: String,
    project_id: String,
    cwd: Option<String>,
    git_branch: Option<String>,
    started_at: Option<Ts>,
    ended_at: Option<Ts>,
    indexed_at: Ts,
    user_turns: u32,
    assistant_turns: u32,
    first_prompt: Option<String>,
    indexed_chars: u32,
    indexed_complete: bool,
    digest_sha256: String,
    summary: Option<String>,
    summary_updated_at: Option<Ts>,
    digest_vec: VectorJson,
    summary_vec: Option<VectorJson>,
}

const META_WIDTH: &str = "vector_dims";
const META_MODEL: &str = "embedding_model";

impl LmdbConversationIndex {
    /// The rows, with the width and the model id in the header's meta.
    pub(crate) async fn export(&self) -> Result<TableExport> {
        self.blocking(|this| {
            let (lines, width, model) = this.env.read("lmdb conversations export", |txn, t| {
                let Some(dbs) = Dbs::of(t) else {
                    return Ok((Vec::new(), None, None));
                };
                let run = || -> Result<(Vec<String>, Option<usize>, Option<String>)> {
                    let mut lines = Vec::new();
                    for item in dbs.rows.iter(txn)? {
                        let (k, v) = item?;
                        let r: Stored<'_> = codec::decode_borrowed(v)?;
                        let record = Record {
                            session_id: key_str(k)?.to_owned(),
                            project_id: r.project_id,
                            cwd: r.cwd,
                            git_branch: r.git_branch,
                            started_at: r.started_at,
                            ended_at: r.ended_at,
                            indexed_at: r.indexed_at,
                            user_turns: r.user_turns,
                            assistant_turns: r.assistant_turns,
                            first_prompt: r.first_prompt,
                            indexed_chars: r.indexed_chars,
                            indexed_complete: r.indexed_complete,
                            digest_sha256: r.digest_sha256,
                            summary: r.summary,
                            summary_updated_at: r.summary_updated_at,
                            digest_vec: VectorJson::of(r.digest_vec.0)?,
                            summary_vec: r.summary_vec.map(|v| VectorJson::of(v.0)).transpose()?,
                        };
                        lines.push(checked_line(TABLE, &record)?);
                    }
                    let model = dbs
                        .meta
                        .get(txn, MODEL_KEY)?
                        .map(|b| String::from_utf8_lossy(b).into_owned());
                    Ok((lines, stored_width(txn, dbs.meta)?, model))
                };
                run().map_err(|e| heed::Error::Decoding(format!("{e:#}").into()))
            })?;
            let mut export = TableExport::new(TABLE, CONVERSATIONS.layout, lines);
            if let Some(w) = width {
                export.header.meta.insert(META_WIDTH.into(), w.into());
            }
            if let Some(m) = model {
                export.header.meta.insert(META_MODEL.into(), m.into());
            }
            Ok(export)
        })
        .await
    }

    /// The vector width an export was written at, when it recorded one.
    pub(crate) fn export_width(export: &TableExport) -> Option<usize> {
        export
            .header
            .meta
            .get(META_WIDTH)
            .and_then(serde_json::Value::as_u64)
            .map(|w| w as usize)
    }

    #[cfg(test)]
    /// Writes an exported table back into this (empty) index: every line is
    /// parsed first, then one transaction writes the rows and the model id.
    pub(crate) async fn import(&self, export: TableExport) -> Result<usize> {
        let prepared = Self::prepare_import(export, self.dimensions)?;
        self.import_prepared(prepared).await
    }

    /// The parse and every check of [`Self::import`], writing nothing, for
    /// an index of `dims`-value vectors.
    pub(crate) fn prepare_import(export: TableExport, dims: usize) -> Result<ConversationsImport> {
        if export.header.layout != CONVERSATIONS.layout {
            bail!(
                "{TABLE}: written at layout {}, this binary reads {}",
                export.header.layout,
                CONVERSATIONS.layout
            );
        }
        let model = export
            .header
            .meta
            .get(META_MODEL)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let rows = parse_lines::<Record>(TABLE, &export.lines)?
            .into_iter()
            .map(|r| {
                let digest = r.digest_vec.bytes()?;
                let summary = r.summary_vec.as_ref().map(VectorJson::bytes).transpose()?;
                for v in std::iter::once(&r.digest_vec).chain(r.summary_vec.as_ref()) {
                    if v.dims as usize != dims {
                        bail!("{TABLE}: a {}-value vector in a {dims}-value index", v.dims);
                    }
                }
                let stored = Stored {
                    project_id: r.project_id,
                    cwd: r.cwd,
                    git_branch: r.git_branch,
                    started_at: r.started_at,
                    ended_at: r.ended_at,
                    indexed_at: r.indexed_at,
                    user_turns: r.user_turns,
                    assistant_turns: r.assistant_turns,
                    first_prompt: r.first_prompt,
                    indexed_chars: r.indexed_chars,
                    indexed_complete: r.indexed_complete,
                    digest_sha256: r.digest_sha256,
                    summary: r.summary,
                    summary_updated_at: r.summary_updated_at,
                    digest_vec: RawBytes(&digest),
                    summary_vec: summary.as_deref().map(RawBytes),
                };
                Ok((r.session_id, codec::encode(&stored)?))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ConversationsImport { rows, model })
    }

    /// Writes a prepared import in one transaction, refused when the table
    /// already holds a row.
    pub(crate) async fn import_prepared(&self, prepared: ConversationsImport) -> Result<usize> {
        let ConversationsImport { rows, model } = prepared;
        let n = rows.len();
        self.blocking(move |this| {
            this.write("lmdb conversations import", |txn, dbs| {
                if !dbs.rows.is_empty(txn)? {
                    return Err(heed::Error::Decoding(
                        "the conversations table already holds rows; restore into an empty data \
                         directory"
                            .into(),
                    ));
                }
                for (id, value) in &rows {
                    dbs.rows.put(txn, put_key(id)?, value)?;
                }
                if let Some(m) = &model {
                    dbs.meta.put(txn, MODEL_KEY, m.as_bytes())?;
                }
                Ok(())
            })
        })
        .await?;
        Ok(n)
    }
}

/// A parsed and checked conversations dump, not written yet.
pub(crate) struct ConversationsImport {
    rows: Vec<(String, Vec<u8>)>,
    model: Option<String>,
}

/// The public handle, under the name and calls LanceDB's has
/// ([`crate::index::conversations::ConversationIndex`]), when this backend
/// is the active one.
#[derive(Clone)]
pub struct ConversationIndex(LmdbConversationIndex);

/// The `db/` folder of a **root** project's store.
fn root_db_dir(root_project_id: &str) -> Result<std::path::PathBuf> {
    Ok(super::db_dir_beside(&crate::paths::lancedb_dir(
        root_project_id,
    )?))
}

impl ConversationIndex {
    /// Opens (creating if absent) the index of a **root** project id.
    pub async fn open(root_project_id: &str, dimensions: usize) -> Result<Self> {
        Self::open_at(&root_db_dir(root_project_id)?, dimensions).await
    }

    /// Whether this project already has a harvest index. Creates nothing.
    pub fn exists(root_project_id: &str) -> bool {
        root_db_dir(root_project_id).is_ok_and(|d| LmdbConversationIndex::exists_at(&d))
    }

    /// Where the index sits for a store whose `lancedb/` folder is
    /// `lancedb_dir`: the environment folder beside it, which
    /// `paths::holds_irreplaceable_data` must recognise without opening it.
    pub fn table_path_in(lancedb_dir: &Path) -> std::path::PathBuf {
        super::db_dir_beside(lancedb_dir).join(CONVERSATIONS.dir)
    }

    /// [`Self::open`] against an explicit `db/` folder.
    pub async fn open_at(db_dir: &Path, dimensions: usize) -> Result<Self> {
        LmdbConversationIndex::open_at(db_dir, dimensions)
            .await
            .map(Self)
    }

    /// Opens an existing index at its own width; `None` when there is none.
    pub async fn open_existing_at(db_dir: &Path) -> Result<Option<Self>> {
        Ok(LmdbConversationIndex::open_existing_at(db_dir)
            .await?
            .map(Self))
    }

    /// [`Self::open_existing_at`] for a **root** project id.
    pub async fn open_existing(root_project_id: &str) -> Result<Option<Self>> {
        Self::open_existing_at(&root_db_dir(root_project_id)?).await
    }

    /// Drops every row and the recorded width and model.
    pub async fn drop_table(&self) -> Result<()> {
        self.0.drop_table().await
    }

    /// `(session_id, summary)` of every row with a curated summary.
    pub async fn curated_summaries(&self) -> Result<Vec<(String, String)>> {
        self.0.curated_summaries().await
    }

    /// The vector width.
    pub fn dimensions(&self) -> usize {
        self.0.dimensions()
    }

    /// The embedding model id the vectors were made with, when recorded.
    pub async fn stored_model(&self) -> Result<Option<String>> {
        self.0.stored_model().await
    }

    /// Records the embedding model id.
    pub async fn record_model(&self, model: &str) -> Result<()> {
        self.0.record_model(model).await
    }

    /// Writes one session's row.
    pub async fn upsert(&self, row: &ConversationRow) -> Result<()> {
        self.0.upsert(row).await
    }

    /// The digest hash of a session's row.
    pub async fn digest_sha(&self, session_id: &str) -> Result<Option<String>> {
        self.0.digest_sha(session_id).await
    }

    /// One session's row.
    pub async fn fetch(&self, session_id: &str) -> Result<Option<ConversationRow>> {
        self.0.fetch(session_id).await
    }

    /// Deletes one session's row; whether there was one.
    pub async fn delete(&self, session_id: &str) -> Result<bool> {
        self.0.delete(session_id).await
    }

    /// How many rows.
    pub async fn count(&self) -> Result<usize> {
        self.0.count().await
    }

    /// The nearest sessions to `query`; see the Lance handle's `search`.
    pub async fn search(
        &self,
        query: &[f32],
        limit: usize,
        since: Option<DateTime<Utc>>,
    ) -> Result<Vec<ConversationHit>> {
        self.0.search(query, limit, since).await
    }
}
