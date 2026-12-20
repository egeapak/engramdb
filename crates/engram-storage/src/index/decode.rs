//! Decoding helpers both backends use for the memories index: the stored
//! names of the enum columns, the warnings for a stored JSON value that does
//! not parse, and the ranking of vector-search chunks into memories.

use std::collections::HashMap;

use anyhow::Result;
use engram_types::{Epistemic, Generality, MemoryType, ProvenanceSource, Status, Visibility};

use super::VectorMatch;

#[cold]
#[inline(never)]
pub(crate) fn warn_bad_decay_json(id: &str, err: &serde_json::Error) {
    tracing::warn!(
        "ignoring unparseable decay JSON for memory {} (scoring it undecayed; \
         fix the memory file and reindex): {}",
        id,
        err
    );
}

#[cold]
#[inline(never)]
pub(crate) fn warn_bad_audience_json(id: &str, err: &serde_json::Error) {
    tracing::warn!(
        "ignoring unparseable audience JSON for memory {} (treating it as \
         unrestricted; fix the memory file and reindex): {}",
        id,
        err
    );
}

pub(crate) fn parse_memory_type(s: &str) -> Result<MemoryType> {
    // Tolerant: a newer binary's type reads as `MemoryType::Other`, or every
    // list and filter on a store holding one would fail.
    // A name that cannot be interned degrades to a placeholder rather than
    // failing every list and query of the store (the row is derived and
    // never written back).
    Ok(MemoryType::from_stored(s)
        .unwrap_or(MemoryType::Other(engram_types::UnknownType::UNREADABLE)))
}

pub(crate) fn parse_status(s: &str) -> Result<Status> {
    match s {
        "active" => Ok(Status::Active),
        "challenged" => Ok(Status::Challenged),
        "needsreview" | "needs_review" => Ok(Status::NeedsReview),
        _ => anyhow::bail!("Unknown status: {}", s),
    }
}

pub(crate) fn parse_epistemic(s: &str) -> Result<Epistemic> {
    match s {
        "fact" => Ok(Epistemic::Fact),
        "observation" => Ok(Epistemic::Observation),
        "decision" => Ok(Epistemic::Decision),
        _ => anyhow::bail!("Unknown epistemic class: {}", s),
    }
}

pub(crate) fn parse_generality(s: &str) -> Result<Generality> {
    match s {
        "project" => Ok(Generality::Project),
        "task" => Ok(Generality::Task),
        _ => anyhow::bail!("Unknown generality: {}", s),
    }
}

pub(crate) fn parse_visibility(s: &str) -> Result<Visibility> {
    match s {
        "shared" => Ok(Visibility::Shared),
        "personal" => Ok(Visibility::Personal),
        _ => anyhow::bail!("Unknown visibility: {}", s),
    }
}

pub(crate) fn parse_provenance_source(s: &str) -> Result<ProvenanceSource> {
    match s {
        "human" => Ok(ProvenanceSource::Human),
        "agent" => Ok(ProvenanceSource::Agent),
        "inferred" => Ok(ProvenanceSource::Inferred),
        "imported" => Ok(ProvenanceSource::Imported),
        _ => anyhow::bail!("Unknown provenance source: {}", s),
    }
}

/// Fold one chunk's distance into its memory's best score (the max over its
/// chunks), as the vector searches rank memories.
pub(crate) fn fold_chunk_score(
    score_map: &mut HashMap<String, f64>,
    memory_id: String,
    distance: f32,
) {
    let score = 1.0 / (1.0 + distance as f64);
    let entry = score_map.entry(memory_id).or_insert(0.0);
    if score > *entry {
        *entry = score;
    }
}

/// The memories by score, best first, cut at `limit`.
pub(crate) fn rank_vector_matches(
    score_map: HashMap<String, f64>,
    limit: usize,
) -> Vec<VectorMatch> {
    let mut matches: Vec<VectorMatch> = score_map
        .into_iter()
        .map(|(id, score)| VectorMatch { id, score })
        .collect();
    matches.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    matches.truncate(limit);
    matches
}
