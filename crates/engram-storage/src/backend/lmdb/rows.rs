//! How a memories-index row is stored in `db/index/`.
//!
//! One row is split over two databases, both keyed by the memory id:
//!
//! * `filter` holds the columns a query scan reads ([`FilterRow`]: the
//!   filtering projection, `has_embedding` and the keyword stems);
//! * `memories` holds the rest ([`RestRow`]: summary, confidence,
//!   visibility, `updated_at`, `valid_from`, the source sessions and the
//!   content digest).
//!
//! A query reads `filter` only; a listing that shows summaries reads both.
//! `tags` holds one empty value per (tag, memory) pair, keyed
//! `len(tag) (u32, big-endian) ‖ tag ‖ id`, so the memories carrying a tag
//! are one key range.
//!
//! **Forward compatibility.** Enum columns are stored by name (a newer
//! binary's memory type reads as `MemoryType::Other`, as with LanceDB), and
//! the two values a newer binary may shape differently are isolated: `decay`
//! is its JSON (a value that does not parse warns and scores undecayed, as
//! before), and the keyword stems are their own encoded bytes inside the row
//! (a value that does not decode is "no stems", which the scorer recomputes).
//! Anything else that changes needs a new layout version, which clears and
//! rebuilds this derived environment.
//!
//! Timestamps are seconds and nanoseconds since the epoch: exact, and read
//! with no parsing.

use std::sync::Arc;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use engram_types::{Decay, KeywordStems, MemoryType};
use serde::{Deserialize, Serialize};

use super::codec;
use crate::index::decode::{
    parse_epistemic, parse_generality, parse_memory_type, parse_provenance_source, parse_status,
    parse_visibility, warn_bad_decay_json,
};
use crate::index::{
    FilterProjection, IndexEntry, IndexFilterable, IndexForFiltering, IndexSummary, WatchedEntry,
};

/// A timestamp: seconds and nanoseconds since the Unix epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Ts(i64, u32);

impl From<DateTime<Utc>> for Ts {
    fn from(at: DateTime<Utc>) -> Self {
        Ts(at.timestamp(), at.timestamp_subsec_nanos())
    }
}

impl Ts {
    pub(crate) fn at(self) -> Result<DateTime<Utc>> {
        DateTime::from_timestamp(self.0, self.1)
            .with_context(|| format!("stored timestamp {}.{:09} is out of range", self.0, self.1))
    }
}

fn opt_at(ts: Option<Ts>) -> Result<Option<DateTime<Utc>>> {
    ts.map(Ts::at).transpose()
}

/// Bytes stored as one length-prefixed run (serde's `bytes`), borrowed from
/// the value on read.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RawBytes<'a>(pub &'a [u8]);

impl Serialize for RawBytes<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_bytes(self.0)
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for RawBytes<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        <&'a [u8]>::deserialize(d).map(RawBytes)
    }
}

/// The `filter` value: every column of the filtering projection but the id
/// (the key).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FilterRow<'a> {
    pub type_: String,
    pub physical: Vec<String>,
    pub logical: Vec<String>,
    pub tags: Vec<String>,
    pub criticality: f64,
    pub expires_at: Option<Ts>,
    /// The JSON of the memory's `Decay`, as the LanceDB column held it.
    pub decay: Option<String>,
    pub created_at: Ts,
    pub provenance_source: String,
    pub status: String,
    pub has_embedding: bool,
    pub epistemic: String,
    pub verified_at: Option<Ts>,
    pub generality: String,
    pub origin_task: Option<String>,
    pub invalidated_at: Option<Ts>,
    pub watch_paths: Vec<String>,
    pub audience: Option<Vec<String>>,
    /// The encoded [`KeywordStems`] ([`codec::encode`]); empty for none.
    #[serde(borrow)]
    pub stems: RawBytes<'a>,
}

/// The `memories` value: the columns no query scan reads.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct RestRow {
    pub summary: String,
    pub confidence: f64,
    pub visibility: String,
    pub updated_at: Ts,
    pub valid_from: Option<Ts>,
    pub source_sessions: Vec<String>,
    pub content_sha256: Option<String>,
    pub content_len: Option<u64>,
}

/// The encoded `filter` and `memories` values of `entry`.
pub(crate) fn encode_entry(entry: &IndexEntry) -> Result<(Vec<u8>, Vec<u8>)> {
    let stems = codec::encode(&entry.keyword_stems).context("Failed to encode keyword stems")?;
    let decay = entry
        .decay
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .context("Failed to serialize decay")?;
    let filter = FilterRow {
        type_: entry.type_.as_str().to_owned(),
        physical: entry.physical.clone(),
        logical: entry.logical.clone(),
        tags: entry.tags.clone(),
        criticality: entry.criticality,
        expires_at: entry.expires_at.map(Ts::from),
        decay,
        created_at: entry.created_at.into(),
        provenance_source: entry.provenance_source.as_str().to_owned(),
        status: entry.status.as_str().to_owned(),
        has_embedding: entry.has_embedding,
        epistemic: entry.epistemic.as_str().to_owned(),
        verified_at: entry.verified_at.map(Ts::from),
        generality: entry.generality.as_str().to_owned(),
        origin_task: entry.origin_task.clone(),
        invalidated_at: entry.invalidated_at.map(Ts::from),
        watch_paths: entry.watch_paths.clone(),
        audience: entry.audience.clone(),
        stems: RawBytes(&stems),
    };
    let rest = RestRow {
        summary: entry.summary.clone(),
        confidence: entry.confidence,
        visibility: entry.visibility.as_str().to_owned(),
        updated_at: entry.updated_at.into(),
        valid_from: entry.valid_from.map(Ts::from),
        source_sessions: entry.source_sessions.clone(),
        content_sha256: entry.content_sha256.clone(),
        content_len: entry.content_len,
    };
    Ok((
        codec::encode(&filter).context("Failed to encode a filter row")?,
        codec::encode(&rest).context("Failed to encode a memories row")?,
    ))
}

/// Decodes a `filter` value.
pub(crate) fn decode_filter(bytes: &[u8]) -> Result<FilterRow<'_>> {
    codec::decode_borrowed(bytes).context("Failed to decode a filter row")
}

/// Decodes a `memories` value.
pub(crate) fn decode_rest(bytes: &[u8]) -> Result<RestRow> {
    codec::decode(bytes).context("Failed to decode a memories row")
}

/// The stems of a row, `None` when it has none or they do not decode (the
/// scorer then recomputes them from the memory).
fn stems_of(row: &FilterRow<'_>) -> Option<Arc<KeywordStems>> {
    if row.stems.0.is_empty() {
        return None;
    }
    codec::decode::<KeywordStems>(row.stems.0)
        .ok()
        .map(Arc::new)
}

impl FilterRow<'_> {
    pub(crate) fn memory_type(&self) -> Result<MemoryType> {
        parse_memory_type(&self.type_)
    }

    /// The row as the filtering projection.
    pub(crate) fn for_filtering(
        &self,
        id: &str,
        proj: FilterProjection,
    ) -> Result<IndexForFiltering> {
        let decay = match &self.decay {
            None => engram_types::CompactDecay::None,
            Some(json) => match serde_json::from_str::<Decay>(json) {
                Ok(d) => engram_types::CompactDecay::from_decay(Some(&d)),
                Err(e) => {
                    warn_bad_decay_json(id, &e);
                    engram_types::CompactDecay::None
                }
            },
        };
        Ok(IndexForFiltering {
            id: id.to_owned(),
            type_: self.memory_type()?,
            physical: self.physical.clone(),
            logical: self.logical.clone(),
            tags: self.tags.clone(),
            criticality: self.criticality,
            expires_at: opt_at(self.expires_at)?,
            decay,
            created_at: self.created_at.at()?,
            provenance_source: parse_provenance_source(&self.provenance_source)?,
            status: parse_status(&self.status)?,
            has_embedding: self.has_embedding,
            epistemic: parse_epistemic(&self.epistemic)?,
            verified_at: opt_at(self.verified_at)?,
            generality: parse_generality(&self.generality)?,
            origin_task: self.origin_task.clone(),
            invalidated_at: opt_at(self.invalidated_at)?,
            watch_paths: self.watch_paths.clone(),
            audience: self.audience.clone(),
            keyword_stems: match proj {
                FilterProjection::Full => stems_of(self),
                FilterProjection::NoStems => None,
            },
        })
    }

    pub(crate) fn summary(&self, id: &str) -> Result<IndexSummary> {
        Ok(IndexSummary {
            id: id.to_owned(),
            type_: self.memory_type()?,
            status: parse_status(&self.status)?,
            logical: self.logical.clone(),
            criticality: self.criticality,
            created_at: self.created_at.at()?,
            expires_at: opt_at(self.expires_at)?,
        })
    }

    pub(crate) fn filterable(&self, id: &str, rest: &RestRow) -> Result<IndexFilterable> {
        Ok(IndexFilterable {
            id: id.to_owned(),
            type_: self.memory_type()?,
            epistemic: parse_epistemic(&self.epistemic)?,
            summary: rest.summary.clone(),
            physical: self.physical.clone(),
            logical: self.logical.clone(),
            tags: self.tags.clone(),
            criticality: self.criticality,
            status: parse_status(&self.status)?,
            visibility: parse_visibility(&rest.visibility)?,
            created_at: self.created_at.at()?,
            updated_at: rest.updated_at.at()?,
            expires_at: opt_at(self.expires_at)?,
            valid_from: opt_at(rest.valid_from)?,
            invalidated_at: opt_at(self.invalidated_at)?,
        })
    }

    pub(crate) fn watched(&self, id: &str) -> Result<WatchedEntry> {
        Ok(WatchedEntry {
            id: id.to_owned(),
            watch_paths: self.watch_paths.clone(),
            invalidated_at: opt_at(self.invalidated_at)?,
        })
    }

    /// The whole row back as an [`IndexEntry`] (a snapshot to restore).
    /// Stems that do not decode come back empty.
    #[cfg(test)]
    pub(crate) fn entry(&self, id: &str, rest: &RestRow) -> Result<IndexEntry> {
        let decay = match &self.decay {
            None => None,
            Some(json) => match serde_json::from_str::<Decay>(json) {
                Ok(d) => Some(d),
                Err(e) => {
                    warn_bad_decay_json(id, &e);
                    None
                }
            },
        };
        Ok(IndexEntry {
            id: id.to_owned(),
            type_: self.memory_type()?,
            summary: rest.summary.clone(),
            physical: self.physical.clone(),
            logical: self.logical.clone(),
            tags: self.tags.clone(),
            criticality: self.criticality,
            confidence: rest.confidence,
            provenance_source: parse_provenance_source(&self.provenance_source)?,
            status: parse_status(&self.status)?,
            visibility: parse_visibility(&rest.visibility)?,
            created_at: self.created_at.at()?,
            updated_at: rest.updated_at.at()?,
            expires_at: opt_at(self.expires_at)?,
            decay,
            has_embedding: self.has_embedding,
            epistemic: parse_epistemic(&self.epistemic)?,
            verified_at: opt_at(self.verified_at)?,
            generality: parse_generality(&self.generality)?,
            origin_task: self.origin_task.clone(),
            valid_from: opt_at(rest.valid_from)?,
            invalidated_at: opt_at(self.invalidated_at)?,
            keyword_stems: stems_of(self).map(Arc::unwrap_or_clone).unwrap_or_default(),
            watch_paths: self.watch_paths.clone(),
            audience: self.audience.clone(),
            source_sessions: rest.source_sessions.clone(),
            content_sha256: rest.content_sha256.clone(),
            content_len: rest.content_len,
        })
    }
}

/// The `tags` key of (`tag`, `id`).
pub(crate) fn tag_key(tag: &str, id: &str) -> Vec<u8> {
    let mut key = tag_prefix(tag);
    key.extend_from_slice(id.as_bytes());
    key
}

/// The longest tag kept in its key as written; a longer one is keyed by its
/// SHA-256, so a key (4 + tag + id bytes) stays inside LMDB's 511-byte
/// limit. Nothing bounds a tag's length, and LanceDB took any.
pub(crate) const MAX_KEYED_TAG_BYTES: usize = 128;

/// The key prefix of every memory carrying `tag`: `u32 BE len(tag)`, then
/// the tag, or its SHA-256 when it is longer than [`MAX_KEYED_TAG_BYTES`].
/// The length says which, so a digest never equals a written tag.
pub(crate) fn tag_prefix(tag: &str) -> Vec<u8> {
    use sha2::{Digest, Sha256};
    let len = u32::try_from(tag.len()).unwrap_or(u32::MAX);
    let mut key = Vec::with_capacity(4 + MAX_KEYED_TAG_BYTES + 36);
    key.extend_from_slice(&len.to_be_bytes());
    if tag.len() > MAX_KEYED_TAG_BYTES {
        key.extend_from_slice(&Sha256::digest(tag.as_bytes()));
    } else {
        key.extend_from_slice(tag.as_bytes());
    }
    key
}
