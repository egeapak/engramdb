//! Storage error types.
//!
//! This module defines [`StorageError`], the error type for all storage
//! operations. It wraps IO, YAML, JSON, and TOML parsing errors, and
//! provides custom error variants for:
//! - NotFound - memory ID not found
//! - InvalidFormat - malformed memory file
//! - Validation - invalid input (the caller's fault)
//! - AmbiguousId - an id prefix that matches more than one memory
//! - Index - an index operation failed (never the caller's fault)
//! - NotInitialized - EngramDB not initialized in directory
//!
//! The Result type alias simplifies error handling throughout the storage layer.

use std::io;

#[derive(Debug, thiserror::Error)]
pub enum StorageError {
    #[error("Memory not found: {0}")]
    NotFound(String),

    #[error("IO error: {0}")]
    Io(#[from] io::Error),

    #[error("YAML parse error: {0}")]
    Yaml(#[from] serde_saphyr::DeserializeError),

    #[error("YAML write error: {0}")]
    YamlWrite(#[from] serde_saphyr::SerializeError),

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("TOML parse error: {0}")]
    Toml(#[from] toml::de::Error),

    #[error("Invalid memory file format: {0}")]
    InvalidFormat(String),

    /// The caller's input was invalid. Never an index failure: those are
    /// [`StorageError::Index`], so a front end can map this variant to a
    /// "bad request" without reading the message.
    #[error("Validation error: {0}")]
    Validation(String),

    /// A write refused because of what the caller asked for (a memory of a
    /// type this binary does not know, an edit's own check). Apart from
    /// [`StorageError::Validation`], which storage's own files can cause too.
    #[error("Validation error: {0}")]
    Refused(String),

    /// The id to look up was empty or blank ([`StorageError::refuse_blank_id`]).
    #[error("the {what} id is empty; give an id or the start of one")]
    BlankId { what: &'static str },

    /// An id prefix matched more than one memory.
    #[error("Ambiguous ID prefix '{prefix}': matches {matches} memories")]
    AmbiguousId { prefix: String, matches: usize },

    /// An index operation failed. `op` names it; the cause is kept as the
    /// source (and printed, with its chain, in the message).
    #[error("index error: {op} failed: {source:#}")]
    Index {
        op: &'static str,
        #[source]
        source: anyhow::Error,
    },

    #[error("Atomic write failed: {0}")]
    Persist(#[from] tempfile::PersistError),

    #[error("Project not initialized")]
    NotInitialized,
}

impl StorageError {
    /// Whether this error is an index that is behind this binary: its
    /// on-disk layout is older, or it owes a rebuild from the memory files.
    /// A read-only open cannot use it and any writable open upgrades it.
    pub fn is_index_behind(&self) -> bool {
        let mut next: Option<&(dyn std::error::Error + 'static)> = Some(self);
        while let Some(err) = next {
            if let Some(crate::backend::lmdb::env::LayoutError::Behind { .. }) =
                err.downcast_ref::<crate::backend::lmdb::env::LayoutError>()
            {
                return true;
            }
            if err.is::<crate::backend::lmdb::memories::RebuildOwed>() {
                return true;
            }
            next = err.source();
        }
        false
    }

    /// Whether this error is a damaged index file that holds only derived
    /// data: [`crate::MemoryStore::rebuild_damaged_index`] moves it aside and
    /// makes a new one. A damaged file of data kept nowhere else (the
    /// conversation index, telemetry) is not one of these.
    pub fn is_index_damaged(&self) -> bool {
        damaged_index_in(self)
    }

    /// The error of a caller's check or edit that failed: a storage failure
    /// in it stays what it is, anything else is a refusal.
    pub(crate) fn from_caller(e: anyhow::Error) -> Self {
        e.downcast::<StorageError>()
            .unwrap_or_else(|e| StorageError::Refused(format!("{e:#}")))
    }

    /// Refuse an empty or blank id before it is looked up by prefix.
    ///
    /// Every id lookup accepts a prefix, and the empty string is a prefix of
    /// every id: in a store with one memory, an unset shell variable would
    /// name that memory, and `delete ""` would remove it. Every lookup that
    /// takes an id from a caller goes through this (memories, sessions).
    /// `what` names the kind of id in the message.
    pub fn refuse_blank_id(what: &'static str, id: &str) -> Result<()> {
        if id.trim().is_empty() {
            return Err(StorageError::BlankId { what });
        }
        Ok(())
    }

    /// `map_err` adapter for an index operation:
    /// `.map_err(StorageError::index("upsert"))`.
    ///
    /// Deliberately not a `From<anyhow::Error>`: a blanket conversion would
    /// label every unrelated `anyhow` error an index failure.
    pub fn index<E>(op: &'static str) -> impl FnOnce(E) -> StorageError
    where
        E: Into<anyhow::Error>,
    {
        move |e| StorageError::Index {
            op,
            source: e.into(),
        }
    }
}

/// [`StorageError::is_index_damaged`] for any error that may carry one.
pub fn damaged_index_in(err: &(dyn std::error::Error + 'static)) -> bool {
    find_damaged_index(err).is_some()
}

pub(crate) fn find_damaged_index(
    err: &(dyn std::error::Error + 'static),
) -> Option<crate::backend::lmdb::env::FoundDamaged> {
    let mut next = Some(err);
    while let Some(err) = next {
        if let Some(damaged) = err.downcast_ref::<crate::backend::lmdb::env::DamagedEnv>() {
            return damaged.repairable();
        }
        next = err.source();
    }
    None
}

pub type Result<T> = std::result::Result<T, StorageError>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    #[test]
    fn test_error_display_not_found() {
        let error = StorageError::NotFound("x".to_string());
        assert_eq!(error.to_string(), "Memory not found: x");
    }

    #[test]
    fn test_error_display_not_initialized() {
        let error = StorageError::NotInitialized;
        assert_eq!(error.to_string(), "Project not initialized");
    }

    #[test]
    fn test_error_from_io() {
        let io_error = io::Error::new(io::ErrorKind::NotFound, "file not found");
        let storage_error: StorageError = io_error.into();
        assert!(matches!(storage_error, StorageError::Io(_)));
    }

    #[test]
    fn test_error_from_json() {
        let bad_json = "{ invalid json }";
        let result: Result<serde_json::Value> =
            serde_json::from_str(bad_json).map_err(|e| e.into());

        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), StorageError::Json(_)));
    }

    #[test]
    fn index_error_keeps_its_source() {
        use std::error::Error as _;
        let cause = anyhow::anyhow!("disk full").context("commit failed");
        let error = StorageError::index("upsert")(cause);
        assert!(matches!(error, StorageError::Index { op: "upsert", .. }));
        assert_eq!(
            error.to_string(),
            "index error: upsert failed: commit failed: disk full"
        );
        assert_eq!(error.source().unwrap().to_string(), "commit failed");
    }

    #[test]
    fn ambiguous_id_message_is_unchanged() {
        let error = StorageError::AmbiguousId {
            prefix: "0192".to_string(),
            matches: 3,
        };
        assert_eq!(
            error.to_string(),
            "Ambiguous ID prefix '0192': matches 3 memories"
        );
    }
}
