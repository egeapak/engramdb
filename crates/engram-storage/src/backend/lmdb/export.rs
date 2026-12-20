//! The logical export of the LMDB tables that cannot be rebuilt from a
//! store's files (plan D13, D14), for `sync backup` / `sync restore`
//! (`crate::backup_tables`).
//!
//! A table is written as JSON Lines: one header line ([`Header`]), then one
//! record per line with the table's field names, so a backup outlives the
//! engine and can be read by hand (`zstd -dc t.jsonl.zst | jq`). A key is
//! spelled out as its parts (a time in microseconds and an id, a memory id,
//! a session id), never as LMDB bytes. Vectors are [`VectorJson`]: per chunk
//! the int8 values in base64 with their scale and norm².
//!
//! Every record is read back before the backup counts it written
//! ([`checked_line`]): a value JSON cannot carry (a NaN) fails the backup,
//! not the restore. (An optional float that is not a number is written as
//! `null` and reads back as none: declared.) A restore parses and checks
//! every table before it writes any; each table is one write transaction.

use std::collections::BTreeMap;

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::vectors;

/// The first line of a table's file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct Header {
    pub table: String,
    /// The environment's layout version the records follow.
    pub layout: u32,
    /// The engramdb version that wrote the file.
    pub engramdb_version: String,
    pub rows: u64,
    /// Table-wide values (a vector width, an embedding model id).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub meta: BTreeMap<String, serde_json::Value>,
}

/// One table, exported: its header and record lines.
pub(crate) struct TableExport {
    pub header: Header,
    pub lines: Vec<String>,
}

impl TableExport {
    pub(crate) fn new(table: &str, layout: u32, lines: Vec<String>) -> Self {
        TableExport {
            header: Header {
                table: table.to_owned(),
                layout,
                engramdb_version: env!("CARGO_PKG_VERSION").to_owned(),
                rows: lines.len() as u64,
                meta: BTreeMap::new(),
            },
            lines,
        }
    }
}

/// `record` as one JSON line, refused when it does not read back as itself
/// (JSON has no NaN or infinity: such a value would come back as `null`).
pub(crate) fn checked_line<T: Serialize + DeserializeOwned>(
    table: &str,
    record: &T,
) -> Result<String> {
    let line = serde_json::to_string(record)
        .with_context(|| format!("{table}: a record cannot be written as JSON"))?;
    let back: T = serde_json::from_str(&line).with_context(|| {
        format!("{table}: a record does not read back from JSON (a value JSON cannot hold): {line}")
    })?;
    let again = serde_json::to_string(&back)?;
    if again != line {
        bail!("{table}: a record changes when read back from JSON: {line}");
    }
    Ok(line)
}

/// Parses every line of `table` as `T`, naming the first damaged one.
pub(crate) fn parse_lines<T: DeserializeOwned>(table: &str, lines: &[String]) -> Result<Vec<T>> {
    lines
        .iter()
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l).with_context(|| format!("{table}: record {} is damaged", i + 1))
        })
        .collect()
}

pub(crate) fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub(crate) fn unb64(text: &str) -> Result<Vec<u8>> {
    base64::engine::general_purpose::STANDARD
        .decode(text)
        .context("not base64")
}

/// An id that is a key part: text when it is UTF-8 (every id the program
/// writes), else base64 (the random ids of rows that have none).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum IdJson {
    Text(String),
    Base64(String),
}

impl IdJson {
    pub(crate) fn of(bytes: &[u8]) -> Self {
        match std::str::from_utf8(bytes) {
            Ok(s) => IdJson::Text(s.to_owned()),
            Err(_) => IdJson::Base64(b64(bytes)),
        }
    }

    pub(crate) fn bytes(&self) -> Result<Vec<u8>> {
        match self {
            IdJson::Text(s) => Ok(s.as_bytes().to_vec()),
            IdJson::Base64(s) => unb64(s),
        }
    }
}

/// One chunk of a stored vector.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct ChunkJson {
    pub scale: f32,
    pub norm2: f32,
    /// The int8 values, base64.
    pub int8: String,
}

/// A stored vector value ([`vectors::encode`]), field by field.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct VectorJson {
    pub embed_sha256: Option<String>,
    pub dims: u32,
    pub chunks: Vec<ChunkJson>,
}

impl VectorJson {
    pub(crate) fn of(bytes: &[u8]) -> Result<Self> {
        let view = vectors::view(bytes)?;
        Ok(VectorJson {
            embed_sha256: view.header.embed_sha256.clone(),
            dims: view.header.dims,
            chunks: view
                .chunks()
                .map(|c| ChunkJson {
                    scale: c.scale,
                    norm2: c.norm2,
                    int8: b64(c.values),
                })
                .collect(),
        })
    }

    /// The stored value again, byte for byte.
    pub(crate) fn bytes(&self) -> Result<Vec<u8>> {
        let blocks = self
            .chunks
            .iter()
            .map(|c| {
                let values = unb64(&c.int8)?;
                if values.len() != self.dims as usize {
                    bail!(
                        "a vector chunk holds {} values, its width is {}",
                        values.len(),
                        self.dims
                    );
                }
                Ok((c.scale, c.norm2, values))
            })
            .collect::<Result<Vec<_>>>()?;
        vectors::encode_parts(self.embed_sha256.as_deref(), self.dims, &blocks)
    }
}
