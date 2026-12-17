//! The `/sync/v1` wire format (server plan §6.9): the bodies a device and
//! the server exchange. Both sides use these types, so they cannot drift.
//!
//! Every body is JSON. Every struct keeps the keys it does not know in
//! `extra`, so a newer peer's fields survive a round trip through an older
//! one and a newer response still parses.
//!
//! | Route | Request | Response |
//! |---|---|---|
//! | `POST /sync/v1/hello` | [`Hello`] | [`HelloReply`] |
//! | `GET /sync/v1/heads` | — | [`Heads`] |
//! | `POST /sync/v1/stores/{store}/ops` | [`PushBatch`] | [`PushReply`] |
//! | `GET /sync/v1/stores/{store}/ops?after=<seq>&limit=<n>` | — | [`PullReply`], or 410 with [`SyncError`] `snapshot_required` |
//! | `GET /sync/v1/stores/{store}/snapshot` | — | [`SnapshotReply`] |
//!
//! `{store}` is a [`StoreKey`] (`global`, `p:<id>`, `g:<id>`).

use crate::sync::{DeviceId, Op, OpId, StoreKey};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// The path prefix of every sync route.
pub const SYNC_PREFIX: &str = "/sync/v1";

/// The most ops one push batch may hold.
pub const MAX_PUSH_OPS: usize = 1000;

/// The default and largest `limit` of a pull.
pub const DEFAULT_PULL_LIMIT: usize = 1000;
pub const MAX_PULL_LIMIT: usize = 5000;

/// The error code of a pull whose `after` is older than the oldest op the
/// server keeps, or past its head (HTTP 410). The device re-bootstraps from
/// the snapshot.
pub const SNAPSHOT_REQUIRED: &str = "snapshot_required";

/// A feature every peer must have: it reads a memory type it does not know
/// as `MemoryType::Other` instead of failing, so its external-change scan
/// never turns a newer binary's memory into a delete. A device and a server
/// sync only when both name it in [`Hello::features`] /
/// [`HelloReply::features`]; a peer built before it names nothing.
pub const FEATURE_UNKNOWN_TYPES: &str = "unknown-memory-types";

/// The features this binary has, announced in every hello.
pub const FEATURES: &[&str] = &[FEATURE_UNKNOWN_TYPES];

/// The features this binary requires of its peer. Kept apart from
/// [`FEATURES`], so a later feature can be announced without making every
/// peer built before it refuse to sync.
pub const REQUIRED_FEATURES: &[&str] = &[FEATURE_UNKNOWN_TYPES];

/// The error code of a hello refused because one side lacks a required
/// feature (HTTP 409): the older side must be upgraded.
pub const UPGRADE_REQUIRED: &str = "upgrade_required";

/// The [`REQUIRED_FEATURES`] a peer that announced `features` lacks.
pub fn missing_features(features: &[String]) -> Vec<&'static str> {
    REQUIRED_FEATURES
        .iter()
        .copied()
        .filter(|f| !features.iter().any(|g| g == f))
        .collect()
}

/// This binary's [`FEATURES`], as a peer announces them.
pub fn own_features() -> Vec<String> {
    FEATURES.iter().map(|f| f.to_string()).collect()
}

/// `POST /sync/v1/hello`: a device introduces itself.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Hello {
    pub device: Option<DeviceId>,
    /// A name for people (`[sync] device_label`, else the host name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// The device's `engramdb` version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// The stores the device replicates.
    #[serde(default)]
    pub stores: Vec<StoreKey>,
    /// The device's features ([`FEATURES`]).
    #[serde(default)]
    pub features: Vec<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The server's answer to [`Hello`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HelloReply {
    /// The server's `engramdb` version.
    pub server_version: String,
    /// The op format version the server writes
    /// ([`crate::sync::OP_FORMAT_VERSION`]).
    pub op_format: u32,
    /// The server's device id (the `dev` of ops it made itself).
    pub server_device: Option<DeviceId>,
    /// Every store the server has a feed for, with its head.
    #[serde(default)]
    pub heads: BTreeMap<StoreKey, u64>,
    /// Each store's feed epoch (see [`Heads::epochs`]).
    #[serde(default)]
    pub epochs: BTreeMap<StoreKey, String>,
    /// The server's features ([`FEATURES`]).
    #[serde(default)]
    pub features: Vec<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// `GET /sync/v1/heads`: each store's newest server sequence. A device pulls
/// only the stores whose head moved past its cursor.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Heads {
    #[serde(default)]
    pub heads: BTreeMap<StoreKey, u64>,
    /// Each store's feed epoch: the id of its numbering. A device whose
    /// cursor came from another epoch re-bootstraps.
    #[serde(default)]
    pub epochs: BTreeMap<StoreKey, String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// `POST /sync/v1/stores/{store}/ops`: ops a device made (or holds) that the
/// server has not acknowledged. At most [`MAX_PUSH_OPS`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PushBatch {
    pub ops: Vec<Op>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The server's answer to [`PushBatch`]. Every op of the batch is
/// acknowledged, new or already held: a retried push is safe.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PushReply {
    /// The ids of every op in the batch.
    pub acked: Vec<OpId>,
    /// How many of them were new to the server.
    pub new: usize,
    /// The store's head after the push.
    pub head: u64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One op of a pull, with the sequence the server gave it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeqOp {
    pub seq: u64,
    pub op: Op,
}

/// The answer to a pull: the ops after `after`, in sequence order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PullReply {
    pub ops: Vec<SeqOp>,
    /// The sequence to pull after next time: the last op's, or `after` when
    /// there was nothing.
    pub next: u64,
    /// The store's head when the pull was served.
    pub head: u64,
    /// Whether more ops follow `next` (the `limit` was reached).
    pub more: bool,
    /// The feed's epoch (see [`Heads::epochs`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epoch: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The answer to `GET …/snapshot`: the store's folded state and the
/// sequence it stands for. `S` is `engram_storage::oplog::Snapshot` (this
/// crate does not depend on the fold); every op up to `seq` is in it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnapshotReply<S = Value> {
    pub seq: u64,
    /// The feed's epoch `seq` belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epoch: Option<String>,
    pub snapshot: S,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The body of every error answer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SyncError {
    /// A stable code (`snapshot_required`, `bad_request`, `store_mismatch`,
    /// `too_many_ops`, `invalid_op`, `upgrade_required`, `internal`).
    pub error: String,
    /// Words for people.
    #[serde(default)]
    pub message: String,
    /// For `snapshot_required`: the oldest sequence the server can still
    /// serve after.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor: Option<u64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The path of a store's routes: `/sync/v1/stores/{store}`.
pub fn store_path(store: &StoreKey) -> String {
    format!("{SYNC_PREFIX}/stores/{}", store.as_str())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_peer_without_features_lacks_every_required_one() {
        assert_eq!(
            super::missing_features(&[]),
            super::REQUIRED_FEATURES.to_vec()
        );
        assert!(super::missing_features(&super::own_features()).is_empty());
        // A hello from before features existed parses, with none.
        let old: super::Hello = serde_json::from_str(r#"{"device":null}"#).unwrap();
        assert!(old.features.is_empty());
    }

    use super::*;
    use serde_json::json;

    #[test]
    fn unknown_keys_survive_a_round_trip() {
        let reply: PushReply = serde_json::from_value(json!({
            "acked": [], "new": 0, "head": 7, "later": {"x": 1}
        }))
        .unwrap();
        assert_eq!(reply.head, 7);
        let back = serde_json::to_value(&reply).unwrap();
        assert_eq!(back["later"], json!({"x": 1}));
    }

    #[test]
    fn store_paths_use_the_key_text() {
        assert_eq!(
            store_path(&StoreKey::project("0123456789abcdef").unwrap()),
            "/sync/v1/stores/p:0123456789abcdef"
        );
        assert_eq!(store_path(&StoreKey::global()), "/sync/v1/stores/global");
    }
}
