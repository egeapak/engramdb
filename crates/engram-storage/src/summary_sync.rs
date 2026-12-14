//! Curated conversation summaries between replicas (server plan §7.3).
//!
//! A curated summary is the one part of a `conversations` row that no code
//! can derive again, so it travels as a `summary` record op in the root
//! project's op log (key: the session id; fields: `summary` and
//! `summary_updated_at`, `null` when cleared). The record folds into
//! `StoreState::records`, so it survives compaction, and per-field last
//! writer wins by the record's HLC decides between two devices.
//!
//! The rest of the row (first prompt, `cwd`, branch, timestamps, the digest
//! vector) is derived from the transcript copy, which replicates on its own
//! (`transcript_sync`); each replica derives it from its copy. Declared
//! difference from the plan: those fields do not ride the summary record,
//! because a replica without the copy has no digest vector and so no row
//! to put them in.
//!
//! - **Production** ([`record`]): every `set_summary` (a clear included),
//!   when sync is on for the root project and `[sync] summaries` is set.
//! - **Removal** ([`record_removed`]): `forget_session` (a full `harvest
//!   ledger rm`).
//! - **Apply** lives in `ops::harvest_index` (it needs the embedding
//!   model): a replica with a row re-embeds `summary_vec`, and a row
//!   indexed later takes the fold's summary.

use chrono::{DateTime, Utc};
use engram_types::sync::OpBody;
use serde_json::{Map, Value};

use crate::error::Result;

/// The record kind of a curated summary.
pub const SUMMARY_RECORD: &str = "summary";

/// What the fold says about a session's summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Replicated {
    /// The summary (`None` when it was cleared) and when it was written.
    Set {
        summary: Option<String>,
        updated_at: Option<DateTime<Utc>>,
    },
    /// The conversation was forgotten.
    Removed,
}

fn fields(summary: Option<&str>, updated_at: Option<DateTime<Utc>>) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert(
        "summary".into(),
        summary.map_or(Value::Null, |s| Value::String(s.into())),
    );
    m.insert(
        "summary_updated_at".into(),
        updated_at.map_or(Value::Null, |t| Value::String(t.to_rfc3339())),
    );
    m
}

fn from_fields(fields: &Map<String, Value>) -> Replicated {
    Replicated::Set {
        // An empty text is a clear, as `set_summary` treats it.
        summary: fields
            .get("summary")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string),
        updated_at: fields
            .get("summary_updated_at")
            .and_then(Value::as_str)
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|t| t.with_timezone(&Utc)),
    }
}

/// Record the curated summary of `session_id` just written (`None`: just
/// cleared) for the root project `project_id`. Best-effort.
pub fn record(
    project_id: &str,
    session_id: &str,
    summary: Option<&str>,
    updated_at: Option<DateTime<Utc>>,
) {
    append(
        project_id,
        session_id,
        OpBody::Record {
            ns: SUMMARY_RECORD.into(),
            key: session_id.into(),
            at: crate::harvest_state::next_hlc(),
            fields: fields(summary, updated_at),
            remove: false,
        },
    );
}

/// Record that the conversation `session_id` was forgotten.
pub fn record_removed(project_id: &str, session_id: &str) {
    append(
        project_id,
        session_id,
        OpBody::Record {
            ns: SUMMARY_RECORD.into(),
            key: session_id.into(),
            at: crate::harvest_state::next_hlc(),
            fields: Map::new(),
            remove: true,
        },
    );
}

fn append(project_id: &str, session_id: &str, body: OpBody) {
    if !crate::transcripts::is_valid_session_id(session_id) {
        return;
    }
    crate::transcript_sync::append_record(project_id, vec![body], "curated summary", |g| {
        g.sync.summaries
    });
}

/// What the fold of `project_id`'s op log says about `session_id`'s
/// summary: `None` when sync is off or nothing was recorded.
pub fn lookup(project_id: &str, session_id: &str) -> Result<Option<Replicated>> {
    let global = crate::config::load_global_config_or_default_sync();
    if !global.sync.summaries {
        return Ok(None);
    }
    let Some(sync) = crate::store::sync::open_for(project_id, &global)? else {
        return Ok(None);
    };
    sync.with_fold(|c| {
        Ok(c.state()
            .records
            .get(SUMMARY_RECORD)
            .and_then(|m| m.get(session_id))
            .map(interpret))
    })
}

/// What one folded record says.
fn interpret(r: &crate::oplog::RecordState) -> Replicated {
    if r.fields.is_empty() {
        // Only a removal leaves a record with no field.
        return Replicated::Removed;
    }
    let fields: Map<String, Value> = r
        .fields
        .iter()
        .map(|(k, f)| (k.clone(), f.val.clone()))
        .collect();
    from_fields(&fields)
}

/// Every session's summary in the fold of `project_id`'s op log, read
/// once (an indexing pass, a re-bootstrap): `None` when sync or `[sync]
/// summaries` is off.
pub fn snapshot(project_id: &str) -> Result<Option<std::collections::HashMap<String, Replicated>>> {
    let global = crate::config::load_global_config_or_default_sync();
    if !global.sync.summaries {
        return Ok(None);
    }
    let Some(sync) = crate::store::sync::open_for(project_id, &global)? else {
        return Ok(None);
    };
    sync.with_fold(|c| {
        Ok(Some(
            c.state()
                .records
                .get(SUMMARY_RECORD)
                .map(|m| m.iter().map(|(k, r)| (k.clone(), interpret(r))).collect())
                .unwrap_or_default(),
        ))
    })
}

/// The sessions whose summary record is among `ops`, once each.
pub fn received(ops: &[engram_types::sync::Op]) -> Vec<String> {
    let mut out: Vec<String> = ops
        .iter()
        .filter_map(|op| match &op.body {
            OpBody::Record { ns, key, .. } if ns == SUMMARY_RECORD => Some(key.clone()),
            _ => None,
        })
        .filter(|k| crate::transcripts::is_valid_session_id(k))
        .collect();
    out.sort();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_writer_wins_and_a_removal_is_undone_only_by_a_later_set() {
        use engram_types::sync::Hlc;
        let at = |n: u64| Hlc::new(n, 0, engram_types::sync::DeviceId([1; 8]));
        let mut r = crate::oplog::RecordState::default();
        r.apply(at(2), &fields(Some("newer"), None), false);
        // An older set arriving later loses.
        r.apply(at(1), &fields(Some("older"), None), false);
        assert_eq!(
            interpret(&r),
            Replicated::Set {
                summary: Some("newer".into()),
                updated_at: None
            }
        );
        r.apply(at(3), &fields(None, None), false);
        assert!(matches!(
            interpret(&r),
            Replicated::Set { summary: None, .. }
        ));
        r.apply(at(4), &Map::new(), true);
        assert_eq!(interpret(&r), Replicated::Removed);
        r.apply(at(3), &fields(Some("before the removal"), None), false);
        assert_eq!(interpret(&r), Replicated::Removed);
        r.apply(at(5), &fields(Some("after"), None), false);
        assert!(matches!(
            interpret(&r),
            Replicated::Set {
                summary: Some(_),
                ..
            }
        ));
    }

    #[test]
    fn fields_round_trip_including_a_cleared_summary() {
        let at = Utc::now();
        assert_eq!(
            from_fields(&fields(Some("two sentences"), Some(at))),
            Replicated::Set {
                summary: Some("two sentences".into()),
                updated_at: Some(
                    DateTime::parse_from_rfc3339(&at.to_rfc3339())
                        .unwrap()
                        .with_timezone(&Utc)
                ),
            }
        );
        assert_eq!(
            from_fields(&fields(None, None)),
            Replicated::Set {
                summary: None,
                updated_at: None
            }
        );
    }
}
