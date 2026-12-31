//! Transcript copies between replicas (server plan §7.4).
//!
//! A copy travels in two parts: a `transcript` record op in the root
//! project's op log (key: the session id; fields: [`TranscriptRef`]) and
//! the compressed file itself, a content-addressed blob the device uploads
//! to `/sync/v1/blobs/{sha256}` before it pushes the op. The record folds
//! into `StoreState::records`, so it survives compaction.
//!
//! - **Production** ([`record`]): after the SessionEnd hook archived a
//!   session, when sync is on for the root project and `[sync]
//!   transcripts` is set. Best-effort, like the archive itself.
//!   A copy taken at the end of a turn waits until its session is quiet
//!   ([`announce_quiet`]).
//! - **Removal** ([`record_removed`]): only an explicit `harvest ledger rm`
//!   of the copy writes a removal. Retention eviction is local cache policy
//!   and replicates nothing. Declared: a removal stops later fetches; a copy
//!   another device already holds stays there until its own eviction or
//!   `ledger rm`.
//! - **Lookup** ([`lookup`]): what the fold says about a session's copy,
//!   for a fetch.

use std::path::Path;

use chrono::{DateTime, Utc};
use engram_harness::HarnessId;
use engram_types::sync::OpBody;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{Result, StorageError};
use crate::transcript_archive::ArchiveRef;

/// The record kind of a transcript copy.
pub const TRANSCRIPT_RECORD: &str = "transcript";

/// A replicated copy, as the record's fields carry it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptRef {
    /// SHA-256 of the compressed file: the blob's name.
    pub blob: String,
    /// Size of the compressed file.
    pub bytes: u64,
    /// Size of the transcript.
    pub original_bytes: u64,
    /// SHA-256 of the transcript.
    pub sha256: String,
    pub archived_at: DateTime<Utc>,
    /// The harness that wrote the log ([`ArchiveRef::harness`]).
    #[serde(default, skip_serializing_if = "HarnessId::is_default")]
    pub harness: HarnessId,
}

impl TranscriptRef {
    /// The reference of a local copy; `None` for one recorded before copies
    /// had a blob digest.
    pub fn of(archive: &ArchiveRef) -> Option<Self> {
        Some(Self {
            blob: archive.blob_sha256.clone()?,
            bytes: archive.bytes,
            original_bytes: archive.original_bytes,
            sha256: archive.sha256.clone(),
            archived_at: archive.archived_at,
            harness: archive.harness.clone(),
        })
    }

    fn fields(&self) -> Map<String, Value> {
        match serde_json::to_value(self) {
            Ok(Value::Object(m)) => m,
            _ => Map::new(),
        }
    }

    /// The reference in a record's fields, when they are well formed.
    pub fn from_fields(fields: &Map<String, Value>) -> Option<Self> {
        let r: Self = serde_json::from_value(Value::Object(fields.clone())).ok()?;
        is_sha256(&r.blob).then_some(r)
    }
}

/// Whether `s` is a lowercase hex SHA-256: the only names a blob has.
pub fn is_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Record the copy of `session_id` just archived for the root project
/// `project_id` (whose directory is `project_dir`), when sync is on for it
/// and `[sync] transcripts` is set. Best-effort: failures are warned.
pub fn record(project_id: &str, session_id: &str, archive: &ArchiveRef) {
    let Some(r) = TranscriptRef::of(archive) else {
        return;
    };
    append(
        project_id,
        session_id,
        OpBody::Record {
            ns: TRANSCRIPT_RECORD.into(),
            key: session_id.into(),
            at: tick(),
            fields: r.fields(),
            remove: false,
        },
    );
}

/// How long after its last turn a session counts as over, for a harness that
/// only says when a turn ends.
pub fn quiet_after() -> chrono::Duration {
    chrono::Duration::hours(1)
}

/// Record the copies [`ArchiveRef::announce_when_quiet`] held back whose
/// session has been quiet for [`quiet_after`]. A device's sync cycle calls
/// this before it pushes, under the store's sync lock.
///
/// Announcing each turn's copy would upload the whole conversation again
/// after every turn. Which copies are done is read from the op log, not
/// marked in the ledger, where a mark could overwrite a newer copy's
/// reference: a copy is done once the fold holds anything for its session
/// (this copy, another device's newer one, a removal) stamped after it was
/// taken.
pub fn announce_quiet(project_id: &str, project_dir: &Path, now: DateTime<Utc>) -> Result<usize> {
    let global = crate::config::load_global_config_or_default_sync();
    if !global.sync.transcripts {
        return Ok(0);
    }
    let held: Vec<(String, ArchiveRef)> = crate::harvest_state::read_harvested(project_dir)
        .into_iter()
        .filter_map(|(session, entry)| Some((session, entry.archive?)))
        .filter(|(_, a)| a.announce_when_quiet && now - a.archived_at >= quiet_after())
        .collect();
    if held.is_empty() {
        return Ok(0);
    }
    let Some(sync) = crate::store::sync::open_for(project_id, &global)? else {
        return Ok(0);
    };
    let due = sync.with_fold(|c| {
        let records = c.state().records.get(TRANSCRIPT_RECORD);
        let handled = |session: &str, a: &ArchiveRef| {
            records.and_then(|m| m.get(session)).is_some_and(|r| {
                let stamps = r.removed.iter().chain(r.fields.values().map(|f| &f.at));
                let taken = a.archived_at.timestamp_millis();
                stamps.map(|at| at.physical_ms as i64).max() >= Some(taken)
            })
        };
        let mut held = held;
        held.retain(|(session, a)| !handled(session, a));
        Ok(held)
    })?;
    for (session, archive) in &due {
        record(project_id, session, archive);
    }
    Ok(due.len())
}

/// Whether this device holds back a copy of `session_id` that is newer than
/// `r`, so installing `r` would lose the turns since.
pub fn holds_newer(project_dir: &Path, session_id: &str, r: &TranscriptRef) -> bool {
    crate::harvest_state::read_harvested(project_dir)
        .remove(session_id)
        .and_then(|entry| entry.archive)
        .is_some_and(|a| a.announce_when_quiet && a.archived_at > r.archived_at)
}

/// Record that the copy of `session_id` was removed on purpose.
pub fn record_removed(project_id: &str, session_id: &str) {
    append(
        project_id,
        session_id,
        OpBody::Record {
            ns: TRANSCRIPT_RECORD.into(),
            key: session_id.into(),
            at: tick(),
            fields: Map::new(),
            remove: true,
        },
    );
}

/// A record's own clock reading: this device's HLC now.
fn tick() -> engram_types::sync::Hlc {
    crate::harvest_state::next_hlc()
}

fn append(project_id: &str, session_id: &str, body: OpBody) {
    if !crate::transcripts::is_valid_session_id(session_id) {
        return;
    }
    append_record(project_id, vec![body], "transcript copy", |g| {
        g.sync.transcripts
    });
}

/// Append record ops to `project_id`'s op log when sync is on for it
/// (always on a server) and `kind_on` says their kind replicates. Each
/// record is stamped here, after every stamp the fold holds for its key.
/// Best-effort: failures are warned, naming `what`.
pub(crate) fn append_record(
    project_id: &str,
    bodies: Vec<OpBody>,
    what: &str,
    kind_on: impl Fn(&engram_types::GlobalConfig) -> bool,
) {
    if bodies.is_empty() {
        return;
    }
    let global = crate::config::load_global_config_or_default_sync();
    let server = crate::config::security_profile() == engram_types::SecurityProfile::Server;
    if !kind_on(&global) || (!server && !global.sync.is_enabled(&global.remote)) {
        return;
    }
    match crate::store::sync::open_for(project_id, &global) {
        Ok(Some(sync)) => {
            // A record must sort after every stamp the fold already holds
            // for its key (received from a device whose clock runs ahead),
            // or the newer write loses everywhere: observe them, then stamp.
            let mut bodies = bodies;
            let seen = sync.with_fold(|c| {
                let records = &c.state().records;
                Ok(bodies
                    .iter()
                    .filter_map(|b| match b {
                        OpBody::Record { ns, key, .. } => records.get(ns)?.get(key),
                        _ => None,
                    })
                    .flat_map(|r| r.removed.into_iter().chain(r.fields.values().map(|f| f.at)))
                    .max())
            });
            match seen {
                Ok(Some(max)) => crate::harvest_state::observe_hlc(&max),
                Ok(None) => {}
                Err(e) => tracing::warn!("{what}: the op log's fold did not answer ({e})"),
            }
            for b in &mut bodies {
                if let OpBody::Record { at, .. } = b {
                    *at = crate::harvest_state::next_hlc();
                }
            }
            if let Err(e) = sync.log().append_local(bodies) {
                tracing::warn!(
                    "{what}: the op log refused the record ({e}); it stays on this device"
                );
            }
        }
        Ok(None) => {}
        Err(e) => tracing::warn!("{what}: the op log did not open ({e}); it stays on this device"),
    }
}

/// What the fold of `project_id`'s op log says about `session_id`'s copy:
/// `None` when sync is off, nothing was recorded, or it was removed.
pub fn lookup(project_id: &str, session_id: &str) -> Result<Option<TranscriptRef>> {
    let global = crate::config::load_global_config_or_default_sync();
    let Some(sync) = crate::store::sync::open_for(project_id, &global)? else {
        return Ok(None);
    };
    sync.with_fold(|c| {
        Ok(c.state()
            .records
            .get(TRANSCRIPT_RECORD)
            .and_then(|m| m.get(session_id))
            .filter(|r| r.removed.is_none() || !r.fields.is_empty())
            .and_then(|r| {
                let fields: Map<String, Value> = r
                    .fields
                    .iter()
                    .map(|(k, f)| (k.clone(), f.val.clone()))
                    .collect();
                TranscriptRef::from_fields(&fields)
            }))
    })
}

/// The transcript records among received ops: session and reference, or
/// `None` for a removal.
pub fn received(ops: &[engram_types::sync::Op]) -> Vec<(String, Option<TranscriptRef>)> {
    ops.iter()
        .filter_map(|op| match &op.body {
            OpBody::Record {
                ns,
                key,
                fields,
                remove,
                ..
            } if ns == TRANSCRIPT_RECORD => Some((
                key.clone(),
                if *remove && fields.is_empty() {
                    None
                } else {
                    TranscriptRef::from_fields(fields)
                },
            )),
            _ => None,
        })
        .collect()
}

/// Install a received copy as the project's copy of the session and record
/// it in the root project's ledger (at `project_dir`) without replicating
/// it again.
pub fn install(
    project_id: &str,
    project_dir: &Path,
    session_id: &str,
    r: &TranscriptRef,
    compressed: &[u8],
) -> Result<ArchiveRef> {
    let mut archive = crate::transcript_archive::install_blob(
        project_id,
        session_id,
        compressed,
        &crate::transcript_archive::BlobExpect {
            blob_sha256: &r.blob,
            sha256: &r.sha256,
            original_bytes: r.original_bytes,
        },
    )?;
    archive.harness = r.harness.clone();
    crate::harvest_state::set_archive(project_dir, session_id, archive.clone())
        .map_err(|e| StorageError::Validation(format!("ledger: {e}")))?;
    Ok(archive)
}

/// Fetches a session's copy from another replica: `(project id, project
/// directory, session id) -> fetched`.
pub type Fetcher = Box<dyn Fn(&str, &Path, &str) -> bool + Send + Sync>;

static FETCHER: std::sync::OnceLock<Fetcher> = std::sync::OnceLock::new();

/// Register this process's fetcher (once; a second call is ignored).
pub fn set_fetcher(f: Fetcher) {
    let _ = FETCHER.set(f);
}

/// Fetch the copy of `session_id` when this replica lacks it and a fetcher
/// is registered: whether a copy was installed.
pub fn fetch_missing(project_id: &str, project_dir: &Path, session_id: &str) -> bool {
    if !crate::transcripts::is_valid_session_id(session_id) {
        return false;
    }
    match FETCHER.get() {
        Some(f) => f(project_id, project_dir, session_id),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript_archive::{install_blob, sha256_hex, BlobExpect};

    fn compressed(plain: &[u8]) -> Vec<u8> {
        zstd::stream::encode_all(plain, 3).unwrap()
    }

    #[test]
    fn a_reference_round_trips_and_a_bad_blob_name_is_refused() {
        let r = TranscriptRef {
            blob: "a".repeat(64),
            bytes: 10,
            original_bytes: 100,
            sha256: "b".repeat(64),
            archived_at: Utc::now(),
            harness: HarnessId::default(),
        };
        assert_eq!(TranscriptRef::from_fields(&r.fields()), Some(r.clone()));
        assert!(!r.fields().contains_key("harness"), "as 0.12 wrote it");
        let mut bad = r.fields();
        bad.insert("blob".into(), Value::String("../x".into()));
        assert_eq!(TranscriptRef::from_fields(&bad), None);
        assert!(!is_sha256(&"A".repeat(64)));
    }

    #[test]
    fn a_received_copy_is_installed_only_when_both_digests_match() {
        let project = "00000000000000c1";
        let plain = b"{\"type\":\"user\"}\n".repeat(50);
        let blob = compressed(&plain);
        fn expect<'a>(blob_sha: &'a str, sha: &'a str, n: u64) -> BlobExpect<'a> {
            BlobExpect {
                blob_sha256: blob_sha,
                sha256: sha,
                original_bytes: n,
            }
        }
        let (bsha, psha) = (sha256_hex(&blob), sha256_hex(&plain));
        let n = plain.len() as u64;
        // Wrong blob digest, wrong plaintext digest: refused, nothing written.
        assert!(install_blob(project, "s1", &blob, &expect(&psha, &psha, n)).is_err());
        assert!(install_blob(project, "s1", &blob, &expect(&bsha, &bsha, n)).is_err());
        let path = crate::transcript_archive::archive_path(project, "s1").unwrap();
        assert!(!path.exists());
        // A copy that expands past its recorded size is refused, even with
        // both digests right.
        let big_plain = vec![b'x'; 1 << 20];
        let big = compressed(&big_plain);
        let (big_sha, big_psha) = (sha256_hex(&big), sha256_hex(&big_plain));
        assert!(install_blob(project, "s2", &big, &expect(&big_sha, &big_psha, 10)).is_err());
        assert!(install_blob(project, "s2", &big, &expect(&big_sha, &big_psha, 1 << 20)).is_ok());
        let r = install_blob(project, "s1", &blob, &expect(&bsha, &psha, n)).unwrap();
        assert_eq!(r.blob_sha256.as_deref(), Some(bsha.as_str()));
        assert_eq!(std::fs::read(&path).unwrap(), blob);
    }
    /// A harness only a newer version knows keeps its id through the synced
    /// record, the ledger line and the ledger's own compaction.
    #[test]
    fn an_unknown_harness_id_is_kept() {
        let project = "00000000000000c2";
        let dir = tempfile::TempDir::new().unwrap();
        let plain = b"{\"unknown\":1}\n";
        let blob = compressed(plain);
        let sent = serde_json::json!({
            "blob": sha256_hex(&blob),
            "bytes": blob.len(),
            "original_bytes": plain.len(),
            "sha256": sha256_hex(plain),
            "archived_at": Utc::now(),
            "harness": "from-the-future",
        });
        let r = TranscriptRef::from_fields(sent.as_object().unwrap()).unwrap();
        assert_eq!(r.fields()["harness"], "from-the-future");

        install(project, dir.path(), "s1", &r, &blob).unwrap();
        // Past the size below which a ledger is never compacted.
        for _ in 0..1000 {
            crate::harvest_state::set_index_failed(dir.path(), &["s1".into()], Utc::now()).unwrap();
        }
        let (lines, _) = crate::harvest_state::compaction_pressure(dir.path());
        assert!(lines < 1000, "the ledger was compacted: {lines} lines");
        let entry = &crate::harvest_state::read_harvested(dir.path())["s1"];
        let archive = entry.archive.as_ref().unwrap();
        assert_eq!(archive.harness.as_str(), "from-the-future");
        assert_eq!(TranscriptRef::of(archive).unwrap().harness, r.harness);
    }
}
