//! Append-only log of what has happened to each Claude Code session.
//!
//! `/engram:harvest` mines past session transcripts for durable knowledge.
//! Without a record of what it already looked at, every run would re-read
//! (and re-pay for) the entire history — and, worse, would keep re-proposing
//! candidates the user already declined.
//!
//! The **zero-yield** case is the one that makes this file load-bearing.
//! Sessions that produced no memory leave no other trace: memories created
//! from a session can be attributed after the fact, but a session that
//! legitimately held nothing worth saving is indistinguishable from one never
//! examined. Recording the examination itself — with its outcome — is what
//! makes a second run cheap.
//!
//! # Why a log and not a map
//!
//! This was a whole-map JSON file rewritten under an advisory `flock(2)`. Every
//! writer read the map, changed one key and wrote the map back, so two writers
//! had to be serialized or one of them silently lost an entry — and the
//! SessionEnd hook, which fires unattended on every session that ever ends, was
//! one of those writers. Four defects on this branch came out of that machinery
//! rather than out of the feature.
//!
//! A write here is an **append of one line**, never a read-modify-write. That
//! makes the hook cheap (one `open`+`write`), makes concurrent writers safe
//! without a lock (`O_APPEND` places each record at the end atomically), and
//! makes a partial write cost exactly the torn line instead of the file — so
//! the lock, the four-state merge precedence and the corrupt-file quarantine
//! are all gone with the map they existed for. (The one lock that exists is
//! compaction's own non-blocking try-lock, which no append and no read ever
//! looks at; see [`maybe_compact`].)
//!
//! # Line format
//!
//! One JSON object per line, at `.engramdb/state/harvest_ledger.jsonl`:
//!
//! ```text
//! {"session_id":"aaaa1111","at":"2026-08-07T10:11:12.131415Z","stage":"collected","archive":{"file_name":"aaaa1111.jsonl.zst","bytes":143,"original_bytes":901,"sha256":"deadbeef","archived_at":"2026-08-07T10:11:12.131400Z"}}
//! {"session_id":"aaaa1111","at":"2026-08-07T11:02:00.500Z","decision":"harvested","memory_ids":["m1","m2"],"note":null}
//! ```
//!
//! **A line is a patch, not a snapshot**: a field that is absent means "this
//! transition did not touch it". That is what lets the two writers that share a
//! session — the SessionEnd hook writing where the bytes are, and the harvest
//! flow writing what a human concluded — each append blindly without reading,
//! and without either clobbering the other. `null` is distinct from absent and
//! means "clear this field", which is how an archive reference is dropped.
//!
//! Lines are folded **in hybrid-logical-clock (HLC) order** (server plan
//! §7.2), ties broken by `at`, then by file order. A line written by this
//! version carries `hlc` (`ms:counter:device`); a line from an older binary
//! has none and sorts as `(at in ms, 0, device 0)`, so old and new lines fold
//! together and an older binary, which ignores `hlc`, still folds by `at`
//! (each new line's `at` is its HLC's physical time). Position is
//! deliberately *not* the ordering: [`adopt_ledger`] concatenates a whole
//! foreign log onto the end of this one, compaction rewrites the file
//! underneath concurrent appenders, and Phase 3 replicates lines between
//! devices. All three are correct only if a record carries its own place in
//! the sequence.
//!
//! The process clock **observes** every line it reads (an old line as its
//! `(at, 0, device 0)` reading), so a line written after a read sorts after
//! everything that read saw, even when this machine's wall clock is behind (a
//! skewed clock, or another device's lines). It does not adopt a stamp more
//! than a day ahead of the wall clock (`MAX_OBSERVED_SKEW_MS`): such a line
//! still folds where its stamp puts it, with a warning, but a crafted or
//! corrupt far-future line cannot drag every later line into the future or
//! exhaust the clock. A decision line also records `decided_hlc`, which
//! compaction keeps, so the decision instant survives a snapshot. A line can
//! still lose to a *concurrent* writer it never saw, or to a line stamped more
//! than a day ahead; that is **reported** rather than absorbed:
//! [`mark_harvested`] folds the file back and says so when the line it just
//! wrote lost, so a discarded review is visible at the moment it happens.
//!
//! Declared: a new line's `at` is its HLC's physical time, cut to the
//! millisecond, while an old line keeps sub-millisecond precision. When an old
//! line and a new line fall in the same millisecond, this version orders them
//! by HLC (the new line last) and an older binary by `at`, so the two can
//! disagree on that one pair's last-write-wins.
//!
//! # Two axes, not one
//!
//! [`HarvestStage`] (mechanical — where the bytes are) and [`HarvestDecision`]
//! (human — what was concluded) are independent and must not be collapsed. A
//! session can be `compressed` while `deferred`, or `indexed` while `skipped`.
//!
//! Entries are keyed by session id and live under the **root** project, so a
//! worktree's sessions and the main checkout's sessions share one log —
//! matching the fact that they share one memory store. Every function here
//! takes the directory to use verbatim; resolving the root is the caller's
//! job, and [`adopt_ledger`] is what folds a log an older version left at a
//! non-root path into the root's.

use crate::error::{Result, StorageError};
use crate::state_file::MAX_LOG_BYTES;
use chrono::{DateTime, Duration, Utc};
use engram_types::sync::{DeviceId, Hlc, HlcClock};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Entries older than this are dropped, bounding the log's growth on a
/// long-lived project. Well past any window in which re-harvesting an old
/// session would be useful.
///
/// Applies only to entries that hold no archive — see [`drain_and_prune`].
const PRUNE_AFTER_DAYS: i64 = 365;

/// Compact once the file holds more than this many lines per live entry.
///
/// Compaction leaves exactly one line per entry, so this is the factor by
/// which the log may exceed the information it carries. Four is the steady
/// state of one session's whole life — collect, decide, index, drop the
/// archive reference — so a file at 4x is one whose excess is *dead* entries
/// (drained, aged out, tombstoned) rather than live history. It also amortizes:
/// each rewrite is paid for by at least three appends per entry since the last
/// one.
const COMPACT_FACTOR: usize = 4;

/// Don't even look at compacting below this size.
///
/// Counting lines means reading the file, which an append otherwise never does
/// — the whole point of the format. This gate keeps the common case at one
/// `stat` plus one `write`. At the ~200 bytes a line runs to, it is around 300
/// lines, i.e. roughly 80 live entries at [`COMPACT_FACTOR`].
const COMPACT_MIN_BYTES: u64 = 64 * 1024;

/// How many times compaction re-reads the tail before giving up.
///
/// Compaction is advisory: when it cannot prove it captured every byte, it
/// leaves the file alone rather than risk dropping a record.
const COMPACT_TAIL_ATTEMPTS: usize = 4;

/// What the user decided about a reviewed session.
///
/// Distinct from `memories_created == 0`, which conflates two different
/// things: a session genuinely holding nothing, and a session whose
/// candidates the user actively declined. Only the latter should be treated
/// as settled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarvestDecision {
    /// Memories were saved from this session.
    Harvested,
    /// Reviewed and deliberately passed over.
    Skipped,
    /// Looked at, decision postponed — still offered by `list`.
    Deferred,
    /// Nobody has looked at it yet — the state of every entry no `decision`
    /// line has ever been written for, which is every session the SessionEnd
    /// hook collected and nobody reviewed.
    ///
    /// Separate from [`Self::Deferred`] because the two carry opposite
    /// information and only one of them is a statement about the content: a
    /// deferral means a human read the session and postponed the call, while
    /// this means the machine noticed the session stop. Sharing a variant made
    /// `harvest ledger list` report `Deferred` for the entire history of the
    /// machine, drowning the handful of real deferrals in it.
    Unreviewed,
}

/// Where the session's bytes are.
///
/// The mechanical axis, independent of [`HarvestDecision`]: `collected` is the
/// verbatim transcript copy the SessionEnd hook takes, `indexed` adds a
/// searchable row, `compressed` is the encoded end state. An entry that reaches
/// `compressed` leaves this log — the index row becomes the record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarvestStage {
    /// The conversation is reachable as raw bytes — a live transcript, or the
    /// copy the SessionEnd hook took. The baseline for any entry that has
    /// never been staged further.
    Collected,
    /// A search row exists for it.
    Indexed,
    /// Encoded end state. Entries do not stay here; see
    /// [`drain_and_prune`].
    Compressed,
}

/// "a, b, or c" from the spellings, for the "expected …" half of a
/// refusal.
fn spelled_list(names: &[&str]) -> String {
    match names {
        [] => String::new(),
        [one] => (*one).to_string(),
        [rest @ .., last] => format!("{}, or {last}", rest.join(", ")),
    }
}

impl HarvestDecision {
    /// Every variant, in the order refusals list them.
    pub const ALL: [Self; 4] = [
        Self::Harvested,
        Self::Skipped,
        Self::Deferred,
        Self::Unreviewed,
    ];

    /// The on-disk (serde) spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Harvested => "harvested",
            Self::Skipped => "skipped",
            Self::Deferred => "deferred",
            Self::Unreviewed => "unreviewed",
        }
    }

    /// Parse user input: a known spelling, ASCII case-insensitive, nothing
    /// trimmed. `None` for anything else, so a typo is an error rather than
    /// a filter that silently matches nothing. One parser for the CLI and
    /// MCP, which used to accept different spellings of the same set.
    pub fn parse_known(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|d| d.as_str().eq_ignore_ascii_case(s))
    }

    /// The known spellings as a refusal lists them:
    /// `harvested, skipped, deferred, or unreviewed`.
    pub fn known_list() -> String {
        spelled_list(&Self::ALL.map(Self::as_str))
    }
}

impl HarvestStage {
    /// Every variant, in the order refusals list them.
    pub const ALL: [Self; 3] = [Self::Collected, Self::Indexed, Self::Compressed];

    /// The on-disk (serde) spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Collected => "collected",
            Self::Indexed => "indexed",
            Self::Compressed => "compressed",
        }
    }

    /// [`HarvestDecision::parse_known`] for a stage.
    pub fn parse_known(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|d| d.as_str().eq_ignore_ascii_case(s))
    }

    /// `collected, indexed, or compressed`.
    pub fn known_list() -> String {
        spelled_list(&Self::ALL.map(Self::as_str))
    }
}

/// The state of one session, folded from every line written about it.
#[derive(Debug, Clone)]
pub struct HarvestEntry {
    /// When the session's *decision* was last recorded. Lines that carry no
    /// decision — a collect, an archive reference being dropped — deliberately
    /// leave it alone, so archiving a session does not make its review look
    /// fresh.
    pub harvested_at: DateTime<Utc>,
    /// How many memories the user accepted from it. `0` is a meaningful,
    /// deliberately-recorded value — see the module docs.
    pub memories_created: usize,
    /// Ids of the memories created from this session, for later attribution.
    pub memory_ids: Vec<String>,
    /// The recorded decision, or `None` when no line has ever set one.
    ///
    /// [`Self::decision`] reads that as [`HarvestDecision::Unreviewed`]. The
    /// old "infer it from `memories_created`" rule now runs once, at migration
    /// time, so every entry carried over from the JSON map arrives with an
    /// explicit decision and `None` has exactly one meaning.
    pub decision: Option<HarvestDecision>,
    /// Where the bytes are.
    pub stage: HarvestStage,
    /// Free-text note, e.g. why a session was skipped.
    pub note: Option<String>,
    /// The archived transcript, when one is held.
    pub archive: Option<crate::transcript_archive::ArchiveRef>,
    /// When the automatic index pass last failed to index this session, or
    /// `None` when it never failed or has been indexed since.
    ///
    /// The maintenance pass reads it to retry a failing session at most once
    /// per day and after every session that never failed, so a handful of
    /// unindexable sessions (a transcript that will not parse, a copy that
    /// will not decompress) cannot take the whole per-pass budget forever.
    /// [`set_stage`] with [`HarvestStage::Indexed`] clears it.
    pub index_failed_at: Option<DateTime<Utc>>,
}

impl HarvestEntry {
    /// A session nothing has been said about yet, as of `at`.
    fn seed(at: DateTime<Utc>) -> Self {
        Self {
            harvested_at: at,
            memories_created: 0,
            memory_ids: Vec::new(),
            decision: None,
            stage: HarvestStage::Collected,
            note: None,
            archive: None,
            index_failed_at: None,
        }
    }

    /// The decision, reading "never recorded" as `Unreviewed`.
    pub fn decision(&self) -> HarvestDecision {
        self.decision.unwrap_or(HarvestDecision::Unreviewed)
    }

    /// Whether this entry settles the session, i.e. `list` should stop
    /// offering it. Neither `Deferred` nor `Unreviewed` does.
    pub fn is_settled(&self) -> bool {
        !matches!(
            self.decision(),
            HarvestDecision::Deferred | HarvestDecision::Unreviewed
        )
    }
}

/// One appended record: the fields this transition changed.
///
/// Every optional field distinguishes three states — absent (unchanged), a
/// value, and (where the field is itself optional) `null` (cleared). That is
/// the whole reason a blind append is safe.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct LedgerLine {
    session_id: String,
    at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stage: Option<HarvestStage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decision: Option<HarvestDecision>,
    /// When the decision this line carries was actually taken, when that is
    /// not `at`.
    ///
    /// Only [`maybe_compact`] writes it, and it is the whole reason compaction
    /// is fold-preserving. A snapshot line has to sort at the entry's
    /// high-water mark (see [`Folded::last_at`]) yet still carry the decision,
    /// and the fold stamps `harvested_at` from `at` — so without this the
    /// rewrite silently moved every entry's "Recorded" time forward to its
    /// most recent *mechanical* event, changing `ledger list`'s ordering and
    /// the instant the 365-day window is measured from.
    ///
    /// Absent on every line written before this existed, which reads exactly
    /// as it did then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decided_at: Option<DateTime<Utc>>,
    /// The line's hybrid logical clock reading (server plan §7.2): the
    /// order of the fold. `at` is its physical part, kept for older
    /// binaries, which ignore this key. A line without it (written before
    /// it existed, or rewritten by an older binary's compaction) reads as
    /// `(at in ms, 0, device 0)`, see [`LedgerLine::order`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hlc: Option<Hlc>,
    /// The HLC of the line that set the decision, on a compaction snapshot:
    /// [`Self::decided_at`] with the clock's order. `decided_at` stays its
    /// physical part, for older binaries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decided_hlc: Option<Hlc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    memory_ids: Option<Vec<String>>,
    /// Only written by the migration, which carries over counts from ledgers
    /// that recorded a total without the ids behind it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    memories_created: Option<usize>,
    #[serde(
        default,
        deserialize_with = "explicit_option",
        skip_serializing_if = "Option::is_none"
    )]
    note: Option<Option<String>>,
    #[serde(
        default,
        deserialize_with = "explicit_option",
        skip_serializing_if = "Option::is_none"
    )]
    archive: Option<Option<crate::transcript_archive::ArchiveRef>>,
    /// When the automatic index pass last failed on this session; `null`
    /// clears it (written with the `indexed` stage).
    ///
    /// A binary from before this field ignores it on read, and its compaction
    /// drops it: the cost is one early retry of that session, nothing more.
    #[serde(
        default,
        deserialize_with = "explicit_option",
        skip_serializing_if = "Option::is_none"
    )]
    index_failed_at: Option<Option<DateTime<Utc>>>,
    /// Tombstone: the entry is gone as of `at`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    removed: bool,
}

impl LedgerLine {
    /// A patch that changes nothing, to be filled in by the caller.
    fn touching(session_id: &str) -> Self {
        let hlc = tick();
        Self {
            session_id: session_id.to_string(),
            at: physical(&hlc),
            hlc: Some(hlc),
            decided_hlc: None,
            stage: None,
            decision: None,
            decided_at: None,
            memory_ids: None,
            memories_created: None,
            note: None,
            archive: None,
            index_failed_at: None,
            removed: false,
        }
    }
}

/// The ledger fields that replicate (server plan §7.2): the review record.
/// `stage`, `archive` and `index_failed_at` describe this machine's copy and
/// index, and stay local.
const REPLICATED_FIELDS: [&str; 4] = ["decision", "memory_ids", "memories_created", "note"];

/// The record kind of ledger ops.
pub const LEDGER_RECORD: &str = "ledger";

impl LedgerLine {
    /// The `ledger` record op for this line, when it carries anything that
    /// replicates.
    fn record_body(&self) -> Option<engram_types::sync::OpBody> {
        let mut all = match serde_json::to_value(self) {
            Ok(serde_json::Value::Object(m)) => m,
            _ => return None,
        };
        let fields: serde_json::Map<String, serde_json::Value> = REPLICATED_FIELDS
            .iter()
            .filter_map(|k| all.remove(*k).map(|v| (k.to_string(), v)))
            .collect();
        if fields.is_empty() && !self.removed {
            return None;
        }
        Some(engram_types::sync::OpBody::Record {
            ns: LEDGER_RECORD.to_string(),
            key: self.session_id.clone(),
            at: self.order(),
            fields,
            remove: self.removed,
        })
    }

    /// A line from a received record patch, `None` when it does not make a
    /// valid line (a bad session id, a field of the wrong type).
    fn from_record(
        session_id: &str,
        at: Hlc,
        fields: &serde_json::Map<String, serde_json::Value>,
        removed: bool,
    ) -> Option<Self> {
        if !crate::transcripts::is_valid_session_id(session_id) {
            return None;
        }
        let mut obj = serde_json::Map::new();
        for k in REPLICATED_FIELDS {
            if let Some(v) = fields.get(k) {
                obj.insert(k.to_string(), v.clone());
            }
        }
        obj.insert("session_id".into(), session_id.into());
        obj.insert("at".into(), serde_json::to_value(physical(&at)).ok()?);
        obj.insert("hlc".into(), serde_json::to_value(at).ok()?);
        if removed {
            obj.insert("removed".into(), true.into());
        }
        serde_json::from_value(serde_json::Value::Object(obj)).ok()
    }
}

/// One received ledger patch: session id, clock reading, fields, removal.
pub type LedgerPatch = (
    String,
    Hlc,
    serde_json::Map<String, serde_json::Value>,
    bool,
);

/// Append ledger patches received from another replica to `project_dir`'s
/// ledger, as lines the fold orders by their HLC. Produces no ops (the op
/// log already holds them). A patch that does not make a valid line is
/// skipped with a warning. Duplicates are harmless: the fold is per field
/// and idempotent, and compaction folds them away.
pub fn append_replicated(project_dir: &Path, patches: &[LedgerPatch]) -> Result<usize> {
    let mut body = String::new();
    let mut n = 0;
    // A removal made on another device must not cost this device its
    // transcript copy's entry: there it becomes the reset `clear_harvested`
    // writes for an entry with a copy (the review is cleared, the copy stays
    // reachable). Declared: the ledgers then differ on that session (removed
    // there, unreviewed here), as two local resets would.
    let has_copy: std::collections::HashSet<String> = if patches.iter().any(|p| p.3) {
        read_folded(project_dir)
            .into_iter()
            .filter(|(_, f)| f.entry.archive.is_some())
            .map(|(k, _)| k)
            .collect()
    } else {
        Default::default()
    };
    for (session, at, fields, removed) in patches {
        let reset;
        let (fields, removed) = if *removed && has_copy.contains(session) {
            reset = serde_json::json!({
                "decision": HarvestDecision::Unreviewed,
                "memory_ids": [],
                "memories_created": 0,
                "note": null,
            })
            .as_object()
            .cloned()
            .unwrap_or_default();
            (&reset, false)
        } else {
            (fields, *removed)
        };
        let Some(line) = LedgerLine::from_record(session, *at, fields, removed) else {
            tracing::warn!(
                "harvest ledger: a received entry for {session:?} is not a valid line; skipped"
            );
            continue;
        };
        let encoded =
            serde_json::to_string(&line).map_err(|e| StorageError::Validation(e.to_string()))?;
        body.push_str(&encoded);
        body.push('\n');
        n += 1;
    }
    if n == 0 {
        return Ok(0);
    }
    append_ledger(project_dir, &body)?;
    maybe_compact(project_dir);
    Ok(n)
}

/// Record the replicable part of `lines`, appended locally to
/// `project_dir`'s ledger, as `ledger` ops in the project's op log, when
/// sync is on for it and `[sync] ledger` is set. Best-effort, like the
/// ledger's own appends on the hook path: a failure is warned and the line
/// stays local. Declared: such a line replicates only if it is written
/// again.
fn replicate(project_dir: &Path, lines: &[LedgerLine]) {
    let bodies: Vec<_> = lines.iter().filter_map(LedgerLine::record_body).collect();
    if bodies.is_empty() {
        return;
    }
    let global = crate::config::load_global_config_or_default_sync();
    let server = crate::config::security_profile() == engram_types::SecurityProfile::Server;
    // Checked before the project id, which may ask git.
    if !global.sync.ledger || (!server && !global.sync.is_enabled(&global.remote)) {
        return;
    }
    let id = crate::project_id::compute_project_id(project_dir);
    match crate::store::sync::open_for(&id, &global) {
        Ok(Some(sync)) => {
            if let Err(e) = sync.log().append_local(bodies) {
                tracing::warn!(
                    "harvest ledger: the op log refused the entry ({e}); it stays on this device"
                );
            }
        }
        Ok(None) => {}
        Err(e) => {
            tracing::warn!(
                "harvest ledger: the op log did not open ({e}); the entry stays on this device"
            )
        }
    }
}

impl LedgerLine {
    /// Where the line sorts: its HLC, or for a line without one,
    /// `(at in ms, 0, device 0)`.
    fn order(&self) -> Hlc {
        self.hlc.unwrap_or_else(|| legacy_hlc(self.at))
    }
}

/// The HLC an old line (no `hlc`) reads as.
fn legacy_hlc(at: DateTime<Utc>) -> Hlc {
    Hlc::new(at.timestamp_millis().max(0) as u64, 0, DeviceId::ZERO)
}

/// An HLC's physical part as a time.
fn physical(hlc: &Hlc) -> DateTime<Utc> {
    DateTime::from_timestamp_millis(hlc.physical_ms.min(i64::MAX as u64) as i64)
        .unwrap_or_else(Utc::now)
}

/// This process's ledger clock, on this device's id (the op log's device
/// file). Every line it issues sorts after every line this process has
/// issued or read ([`parse_lines`] observes them), so a decision recorded
/// after a read never loses to a line it saw, whatever the wall clock did.
/// Without a device id (the data dir cannot be written), lines are stamped
/// on device 0, the device old lines read as.
fn clock() -> &'static Mutex<HlcClock> {
    static CLOCK: OnceLock<Mutex<HlcClock>> = OnceLock::new();
    CLOCK.get_or_init(|| {
        let device = crate::oplog::device_id_path()
            .and_then(|p| crate::oplog::load_or_create_device_id(&p))
            .unwrap_or_else(|e| {
                tracing::warn!("harvest ledger: no device id ({e}); lines use device 0");
                DeviceId::ZERO
            });
        Mutex::new(HlcClock::new(device))
    })
}

/// How far ahead of this machine's wall clock a line's HLC may be and still
/// be observed. A line further ahead (a corrupt or crafted line, or a device
/// with a badly wrong clock) still folds where its HLC puts it, but this
/// clock does not adopt it: adopting a year-9000 stamp would stamp every
/// later line in year 9000, keep those entries out of the 365-day window
/// forever, and a stamp at the end of the range would leave no next tick.
const MAX_OBSERVED_SKEW_MS: u64 = 24 * 60 * 60 * 1000;

fn wall_ms() -> u64 {
    Utc::now().timestamp_millis().max(0) as u64
}

/// The next reading of this process's ledger clock, for a record that
/// travels with the ledger (a transcript copy).
pub fn next_hlc() -> Hlc {
    tick()
}

/// Let this process's ledger clock see a record's stamp read from the op
/// log's fold, so the next [`next_hlc`] sorts after it.
pub fn observe_hlc(hlc: &Hlc) {
    observe(hlc);
}

/// The next HLC. Never panics: if the clock has no next value (it cannot
/// get there through [`observe`], which refuses far-future stamps), the
/// line is stamped with the wall clock instead and a warning is logged.
fn tick() -> Hlc {
    let wall = wall_ms();
    let mut clock = clock().lock().unwrap_or_else(|e| e.into_inner());
    match clock.try_tick(wall) {
        Some(hlc) => hlc,
        None => {
            tracing::warn!(
                "harvest ledger: the clock is at the end of its range; using the wall clock"
            );
            Hlc::new(wall, 0, clock.device())
        }
    }
}

/// Let the clock see `hlc`, unless it is more than [`MAX_OBSERVED_SKEW_MS`]
/// ahead of the wall clock (then warn, and ignore it).
fn observe(hlc: &Hlc) {
    let wall = wall_ms();
    if hlc.physical_ms > wall.saturating_add(MAX_OBSERVED_SKEW_MS) {
        tracing::warn!(
            "harvest ledger: a line is stamped {} ms ahead of this clock; it is folded \
             where its stamp puts it, but this clock does not adopt it",
            hlc.physical_ms - wall
        );
        return;
    }
    clock()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .observe(hlc);
}

/// Deserialize `Option<Option<T>>` so a present `null` is `Some(None)`.
///
/// Serde's derived impl collapses a present `null` to `None`, which is exactly
/// the distinction this format depends on: absent means "unchanged", `null`
/// means "cleared". Without this, dropping an archive reference would be a
/// no-op line.
fn explicit_option<'de, D, T>(de: D) -> std::result::Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(de).map(Some)
}

/// A folded entry plus the newest timestamp any of its lines carried.
///
/// Compaction needs the latter: a snapshot stamped with `harvested_at` (the
/// last *decision*) would sort ahead of a later collect it already subsumes,
/// and a concurrent append in between would then win against data newer than
/// itself.
#[derive(Debug, Clone)]
struct Folded {
    entry: HarvestEntry,
    last_at: DateTime<Utc>,
    /// The newest HLC any of its lines carried (the snapshot's order).
    last_hlc: Hlc,
    /// The HLC of the line that set the decision, `None` while undecided.
    decided_hlc: Option<Hlc>,
}

/// Where the log lives under a project root.
fn ledger_path(project_dir: &Path) -> PathBuf {
    project_dir
        .join(".engramdb")
        .join("state")
        .join("harvest_ledger.jsonl")
}

/// The whole-map JSON file this format replaced. Read once, then retired.
fn legacy_path(project_dir: &Path) -> PathBuf {
    project_dir
        .join(".engramdb")
        .join("state")
        .join("harvested_sessions.json")
}

/// Read the log. A missing file reads as empty.
pub fn read_harvested(project_dir: &Path) -> HashMap<String, HarvestEntry> {
    read_folded(project_dir)
        .into_iter()
        .map(|(id, f)| (id, f.entry))
        .collect()
}

/// The fold, with the per-entry high-water timestamp compaction needs.
fn read_folded(project_dir: &Path) -> HashMap<String, Folded> {
    migrate_legacy_map(project_dir);
    let raw = read_ledger_text(&ledger_path(project_dir));
    let mut folded = fold(parse_lines(&raw));
    drain_and_prune(&mut folded);
    folded
}

/// Read a ledger file, refusing anything that is not a plain regular file.
///
/// **The read side needs `O_NOFOLLOW` at least as badly as the write side**,
/// which is why every read here goes through [`crate::state_file`] rather than
/// `std::fs::read_to_string`. Delivery is the one that module's own docs
/// describe: `.engramdb/` is meant to be committed, `git` checks a symlink out
/// verbatim, and the SessionEnd hook runs unattended in a fresh clone. A
/// followed symlink here is not a corrupted ledger, it is an arbitrary-file
/// *read* — and [`adopt_ledger`] then copies the bytes into the root project's
/// log, from where the harvest tools hand them to a model. A FIFO planted at
/// the path was worse still: the read blocked forever, wedging the hook.
///
/// A refusal reads as an **empty** ledger and says so loudly, which is safe in
/// the one direction that matters: every *write* to the same path already
/// fails the same way, so nothing is recorded against a ledger that folded as
/// empty. The cost is that reviewed sessions are offered again until the
/// planted path is removed — visible, recoverable, and preferable to reading it.
fn read_ledger_text(path: &Path) -> String {
    match crate::state_file::read_state_file_max(path, MAX_LOG_BYTES) {
        Ok(raw) => raw.unwrap_or_default(),
        Err(e) => {
            tracing::warn!(
                "harvest ledger: refusing to read {} ({e}); it folds as empty, so every session \
                 in it will be offered again until the path is a plain file",
                path.display()
            );
            String::new()
        }
    }
}

/// Parse every line, in HLC order, skipping the ones that cannot be read.
///
/// A line is skipped rather than fatal, and the rest of the log stands. This is
/// what replaces the quarantine the whole-map format needed: a torn final line
/// (the shape a crash mid-append leaves) or a record from a future version
/// costs one entry, not every review decision in the file. It is still
/// **reported** — a silently dropped record is indistinguishable from a session
/// nobody ever marked.
fn parse_lines(raw: &str) -> Vec<LedgerLine> {
    let mut out: Vec<LedgerLine> = Vec::new();
    for (n, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<LedgerLine>(line) {
            // A session id is later joined into an archive path by
            // `harvest ledger rm` / `export`. The writers validate, but a line
            // can also arrive by concatenation from another project's log.
            Ok(parsed) if crate::transcripts::is_valid_session_id(&parsed.session_id) => {
                out.push(parsed)
            }
            Ok(parsed) => tracing::warn!(
                "harvest ledger: skipping line {} — {:?} is not a plain session id",
                n + 1,
                parsed.session_id
            ),
            Err(e) => tracing::warn!(
                "harvest ledger: skipping unreadable line {} ({e}); every other line still counts",
                n + 1
            ),
        }
    }
    // By HLC, then by `at` (two old lines in one millisecond keep their
    // time order). Stable, so equal lines keep the order they were written
    // in.
    out.sort_by_key(|l| (l.order(), l.at));
    // Old lines are observed too, as their `(at, 0, device 0)` reading: a
    // decision recorded after reading one must sort after it.
    // A line too far ahead is skipped here (and warned about by `observe`),
    // so the newest sane line is still observed.
    let limit = wall_ms().saturating_add(MAX_OBSERVED_SKEW_MS);
    let (sane, ahead): (Vec<Hlc>, Vec<Hlc>) = out
        .iter()
        .map(LedgerLine::order)
        .partition(|h| h.physical_ms <= limit);
    if let Some(max) = ahead.iter().max() {
        observe(max);
    }
    if let Some(max) = sane.iter().max() {
        observe(max);
    }
    out
}

/// Apply the patches in order. Later lines win, field by field.
fn fold(lines: Vec<LedgerLine>) -> HashMap<String, Folded> {
    fold_with_tombstones(lines).0
}

/// [`fold`], plus the sessions whose last line is a tombstone, with its `at`.
///
/// Compaction needs them: a snapshot that simply left a removed session out
/// also dropped the fact that it *was* removed, so older lines arriving later
/// (a sub-project's ledger adopted after the compaction) brought it back.
fn fold_with_tombstones(lines: Vec<LedgerLine>) -> (HashMap<String, Folded>, Tombstones) {
    let mut map: HashMap<String, Folded> = HashMap::new();
    let mut tombstones: Tombstones = HashMap::new();
    for line in lines {
        let order = line.order();
        if line.removed {
            map.remove(&line.session_id);
            tombstones.insert(line.session_id, (line.at, line.hlc));
            continue;
        }
        tombstones.remove(&line.session_id);
        let folded = map.entry(line.session_id).or_insert_with(|| Folded {
            entry: HarvestEntry::seed(line.at),
            last_at: line.at,
            last_hlc: order,
            decided_hlc: None,
        });
        folded.last_at = folded.last_at.max(line.at);
        folded.last_hlc = folded.last_hlc.max(order);
        if let Some(stage) = line.stage {
            folded.entry.stage = stage;
        }
        if let Some(decision) = line.decision {
            folded.entry.decision = Some(decision);
            folded.entry.harvested_at = line.at;
            folded.decided_hlc = Some(order);
        }
        // After the decision, so a compaction snapshot restores the instant the
        // decision was really taken instead of the instant it was rewritten:
        // `decided_hlc` when the snapshot has it, else `decided_at` (an
        // older binary's snapshot).
        if let Some(decided_hlc) = line.decided_hlc {
            folded.entry.harvested_at = line.decided_at.unwrap_or_else(|| physical(&decided_hlc));
            folded.decided_hlc = Some(decided_hlc);
        } else if let Some(decided_at) = line.decided_at {
            folded.entry.harvested_at = decided_at;
            folded.decided_hlc = Some(legacy_hlc(decided_at));
        }
        if let Some(ids) = line.memory_ids {
            folded.entry.memories_created = ids.len();
            folded.entry.memory_ids = ids;
        }
        // After `memory_ids`, so a migrated count with no ids behind it stands.
        if let Some(count) = line.memories_created {
            folded.entry.memories_created = count;
        }
        if let Some(note) = line.note {
            folded.entry.note = note;
        }
        if let Some(archive) = line.archive {
            folded.entry.archive = archive;
        }
        if let Some(failed) = line.index_failed_at {
            folded.entry.index_failed_at = failed;
        }
    }
    (map, tombstones)
}

/// When a session was removed: the removal line's `at` and HLC (none on an
/// old line).
type Removal = (DateTime<Utc>, Option<Hlc>);
/// Removed sessions, by id.
type Tombstones = HashMap<String, Removal>;

/// The tombstones a compacted log still has to carry: those younger than the
/// age window. An older one guards against lines the window drops anyway.
fn kept_tombstones(mut tombstones: Tombstones) -> Vec<(String, Removal)> {
    let cutoff = Utc::now() - Duration::days(PRUNE_AFTER_DAYS);
    tombstones.retain(|_, (at, _)| *at > cutoff);
    let mut kept: Vec<(String, Removal)> = tombstones.into_iter().collect();
    kept.sort_by(|a, b| a.0.cmp(&b.0));
    kept
}

/// Drop entries that have left the log, loudly, and ones past the age window.
///
/// **The drain.** An entry that reaches [`HarvestStage::Compressed`] is meant to
/// be carried by something else from then on. The conversation index now
/// exists, but its row is not that something: `ConversationRow` holds the
/// session's first prompt, curated summary and vectors — not the decision, the
/// memory ids or the note — so draining one really does destroy its review
/// record. That is why it is a `warn` naming the sessions rather than a quiet
/// `retain`. Nothing in this version *writes* `compressed`; the path exists so
/// the format does not have to change when something finally does carry it.
///
/// **The age window** drops entries past [`PRUNE_AFTER_DAYS`], **except** ones
/// that still point at an archive. An archive is only reachable *through* its
/// entry: `harvest show`, `ledger export` and `ledger rm` all resolve a session
/// id against this map first, so dropping an entry whose file is still on disk
/// makes that file unreachable by every route while it keeps consuming the
/// archive budget. The two windows are independent and users are explicitly
/// told to set `archive_retention_days = 3650`, so "the archive pass will
/// reclaim it" holds only when that window is the shorter of the two — which is
/// exactly the configuration the docs steer people away from.
///
/// The exemption is written against the entry's *claim*, which is all this
/// function can see: it takes the ledger directory, and locating the file needs
/// the root project id. What keeps the claim honest — and the file bounded — is
/// [`reconcile_archive_refs`], which every harvest entry point runs against the
/// archive directory before touching the log.
///
/// Both are applied at *read*, not at write: an append cannot afford to know
/// what else is in the file, and compaction is what actually reclaims the
/// bytes.
fn drain_and_prune(folded: &mut HashMap<String, Folded>) {
    let mut drained: Vec<String> = folded
        .iter()
        .filter(|(_, f)| f.entry.stage == HarvestStage::Compressed)
        .map(|(id, _)| id.clone())
        .collect();
    if !drained.is_empty() {
        drained.sort();
        tracing::warn!(
            "harvest ledger: dropping {} entr{} that reached the `compressed` stage ({}); \
             nothing carries a review record past this stage in this version — the \
             conversation index row holds search text, not the decision — so theirs are gone",
            drained.len(),
            if drained.len() == 1 { "y" } else { "ies" },
            drained.join(", ")
        );
        for id in &drained {
            folded.remove(id);
        }
    }
    let cutoff = Utc::now() - Duration::days(PRUNE_AFTER_DAYS);
    folded.retain(|_, f| f.entry.archive.is_some() || f.entry.harvested_at > cutoff);
}

/// How far the log has outgrown the state it carries: `(lines, entries)`.
///
/// The same two numbers [`maybe_compact`] compares, exposed so `doctor` can
/// report pending compaction without duplicating the fold. A missing file is
/// `(0, 0)`. `entries` is what a compacted log would hold: the live entries
/// **plus** one line per removed session whose tombstone is younger than the
/// age window (compaction keeps those, so counting them is what lets it
/// converge after a `harvest reset`).
///
/// Reported rather than acted on: compaction is opportunistic (it happens on
/// the next append that crosses the size gate) and a log that is merely long
/// costs disk, not correctness. What a user needs to know is that the append
/// path has not run recently enough to reclaim it — a project nobody has
/// harvested in months never appends, so the file sits at whatever size it
/// reached.
pub fn compaction_pressure(project_dir: &Path) -> (usize, usize) {
    let raw = read_ledger_text(&ledger_path(project_dir));
    let lines = raw.lines().filter(|l| !l.trim().is_empty()).count();
    let (mut folded, tombstones) = fold_with_tombstones(parse_lines(&raw));
    drain_and_prune(&mut folded);
    (lines, folded.len() + kept_tombstones(tombstones).len())
}

/// Whether the log has outgrown its live entries by the factor compaction acts
/// on. Shares [`COMPACT_FACTOR`] with [`maybe_compact`] so the two can never
/// disagree about what "pending" means.
pub fn compaction_is_pending(lines: usize, live: usize) -> bool {
    lines > live.max(1) * COMPACT_FACTOR
}

/// What a [`mark_harvested`] call left behind.
#[derive(Debug, Clone)]
pub struct MarkOutcome {
    /// The session's state as the log now folds — which is not necessarily
    /// what this call asked for; see [`Self::superseded`].
    pub entry: HarvestEntry,
    /// The appended line lost the fold to a decision line already in the log,
    /// so the review was recorded and immediately discarded.
    ///
    /// Only reachable through a concurrent writer or a line stamped more than a
    /// day ahead (lines are folded in HLC order, not file order — see the
    /// module docs), which is the
    /// price paid for making adoption and compaction reorderable. The price is
    /// small; paying it *silently* is not, because the visible symptom is a
    /// session that keeps being offered with no indication that anything was
    /// rejected. [`Self::entry`] is the truth, this flag is the warning.
    pub superseded: bool,
}

/// Record a review decision for `session_id`.
///
/// The line carries only the decision axis, so an archive reference or a stage
/// written by the SessionEnd hook — before or after this call — is untouched.
/// That is what the old read-modify-write needed a lock and a merge function
/// to achieve.
///
/// Returns the session's state *after* the append, folded from the file rather
/// than synthesized from the patch, so the caller sees the archive it did not
/// write — and, from the same fold, whether the append actually won.
pub fn mark_harvested(
    project_dir: &Path,
    session_id: &str,
    memory_ids: &[String],
    decision: HarvestDecision,
    note: Option<String>,
) -> Result<MarkOutcome> {
    // Reject anything that is not a plain identifier, not just the empty
    // string. A ledger key is later joined into an archive path by
    // `harvest ledger rm` / `export`, so a key like `../../x` planted here
    // (this is reachable from the MCP `harvest_mark` tool) would aim a later,
    // entirely innocent command at a file outside the store.
    if !crate::transcripts::is_valid_session_id(session_id) {
        return Err(StorageError::Validation(format!(
            "cannot record a harvest for session id {session_id:?}: expected a \
             plain identifier (letters, digits, '-', '_', '.') that is not a path"
        )));
    }
    // A blank memory id is never a memory, and `memories_created` is derived
    // from this slice's length — so accepting one made the entry claim a
    // memory that does not exist, which `ledger show` then rendered as an
    // empty line under `Memories: 1`. Refused here rather than at one front
    // end, so the CLI's `--memory ""` and the MCP tool's `memory_ids: [""]`
    // are both covered. Omitting the ids entirely is the supported way to
    // record a session that yielded nothing.
    if let Some(pos) = memory_ids.iter().position(|id| id.trim().is_empty()) {
        return Err(StorageError::Validation(format!(
            "cannot record a harvest for session {session_id}: the memory id at \
             position {pos} is empty — omit it entirely (a zero-yield review is \
             recorded by passing no memory ids at all)"
        )));
    }
    // Read first, so this process's clock has observed every line in the
    // log and the decision sorts after all of them, even on another
    // device's skewed clock.
    let _ = parse_lines(&read_ledger_text(&ledger_path(project_dir)));
    let mut line = LedgerLine::touching(session_id);
    line.decision = Some(decision);
    line.memory_ids = Some(memory_ids.to_vec());
    line.note = Some(note.clone());
    let at = line.at;
    let ours = line.order();
    append(project_dir, &[line])?;

    let folded = read_folded(project_dir).remove(session_id);
    let won = folded.as_ref().and_then(|f| f.decided_hlc) == Some(ours);
    let entry = folded.map(|f| f.entry).unwrap_or(HarvestEntry {
        harvested_at: at,
        memories_created: memory_ids.len(),
        memory_ids: memory_ids.to_vec(),
        decision: Some(decision),
        stage: HarvestStage::Collected,
        note,
        archive: None,
        index_failed_at: None,
    });
    // The fold stamps `harvested_at` from the winning decision line's own
    // timestamp, so "the entry does not carry ours" is exactly "a later
    // decision line outranked ours".
    let superseded = !won || entry.decision != Some(decision);
    if superseded {
        tracing::warn!(
            "harvest ledger: the decision just recorded for session {session_id} was discarded \
             by the fold — a line already in the log is timestamped later ({}) than this write \
             ({at}), which means the clock stepped backwards. The session still reads as {:?}.",
            entry.harvested_at,
            entry.decision()
        );
    }
    Ok(MarkOutcome { entry, superseded })
}

/// Attach an archive to a session, creating an unreviewed entry when nobody has
/// reviewed it yet.
///
/// The SessionEnd hook's write, and the one the whole format is shaped around:
/// one `open` and one `write`, no read, no lock. It records the mechanical axis
/// only — an existing decision is not mentioned by the line, so it cannot be
/// reopened however late this lands.
pub fn set_archive(
    project_dir: &Path,
    session_id: &str,
    archive: crate::transcript_archive::ArchiveRef,
) -> Result<()> {
    if !crate::transcripts::is_valid_session_id(session_id) {
        return Ok(());
    }
    let mut line = LedgerLine::touching(session_id);
    line.stage = Some(HarvestStage::Collected);
    line.archive = Some(Some(archive));
    append(project_dir, &[line])
}

/// Move a session to a new stage, leaving its decision alone.
///
/// The other half of the two axes. Writing [`HarvestStage::Compressed`] drains
/// the entry on the next read — see [`drain_and_prune`] for what that costs
/// while nothing else carries a review record.
pub fn set_stage(project_dir: &Path, session_id: &str, stage: HarvestStage) -> Result<()> {
    if !crate::transcripts::is_valid_session_id(session_id) {
        return Ok(());
    }
    let mut line = LedgerLine::touching(session_id);
    line.stage = Some(stage);
    if stage == HarvestStage::Indexed {
        // Indexed settles any earlier failure, so the retry clock stops.
        line.index_failed_at = Some(None);
    }
    append(project_dir, &[line])
}

/// Record that the automatic index pass failed on these sessions at `at`.
///
/// One append for the whole batch. The stage and decision are untouched, so a
/// failure never reopens or settles anything; it only defers the next
/// automatic attempt (see `ops::harvest_index`).
pub fn set_index_failed(
    project_dir: &Path,
    session_ids: &[String],
    at: DateTime<Utc>,
) -> Result<()> {
    let lines: Vec<LedgerLine> = session_ids
        .iter()
        .filter(|id| crate::transcripts::is_valid_session_id(id))
        .map(|id| {
            let mut line = LedgerLine::touching(id);
            line.index_failed_at = Some(Some(at));
            line
        })
        .collect();
    if lines.is_empty() {
        return Ok(());
    }
    append(project_dir, &lines)
}

/// Forget the archive reference for one or more sessions, keeping the review
/// record itself.
///
/// The inverse of [`set_archive`], and mandatory whenever an archive file is
/// deleted: an entry pointing at a file that eviction has already removed
/// makes `harvest ledger show` advertise a transcript that cannot be exported,
/// and turns `export` into a bare "no such file" instead of a clear
/// explanation. Takes a slice because the size-based prune pass evicts many
/// archives at once and should cost one append, not one per file.
///
/// Reads first, and writes only for sessions that actually hold an archive: a
/// blind `archive: null` line would *create* an entry for a session id the log
/// has never heard of, and the prune pass routinely names archives whose entry
/// already aged out.
pub fn clear_archive_refs(project_dir: &Path, session_ids: &[String]) -> Result<()> {
    if session_ids.is_empty() {
        return Ok(());
    }
    let folded = read_folded(project_dir);
    let lines: Vec<LedgerLine> = session_ids
        .iter()
        .filter(|id| folded.get(*id).is_some_and(|f| f.entry.archive.is_some()))
        .map(|id| {
            let mut line = LedgerLine::touching(id);
            line.archive = Some(None);
            line
        })
        .collect();
    if lines.is_empty() {
        return Ok(());
    }
    append(project_dir, &lines)
}

/// Drop archive references whose file is no longer on disk, returning the
/// session ids that lost one.
///
/// [`drain_and_prune`] exempts an entry that names an archive, and
/// `prune_archives` — the only other thing that calls [`clear_archive_refs`] —
/// reports what a *directory scan* found, so it can never report a file that is
/// already gone. A reference the file never caught up with therefore made its
/// entry immortal: exempt from the age window forever, advertising an export
/// that cannot succeed. `projects delete --cascade` removes the archive
/// directory without touching the log, archives written before a
/// `projects link` sit under the child's old id where the root's prune never
/// looks, and eviction on another machine, a restored backup or a manual
/// cleanup do the same.
///
/// Reconciling against the directory rather than stat-ing each file keeps this
/// one `read_dir`, and makes an unreadable-but-present directory an error
/// (nothing is cleared) instead of a mass deletion of references. A file that
/// exists under some *other* project's id is still cleared: every route from a
/// session id to a transcript resolves through the root project id, so such a
/// file is already unreachable, and pretending otherwise is what the entry's
/// immortality was built on.
pub fn reconcile_archive_refs(project_dir: &Path, project_id: &str) -> Result<Vec<String>> {
    let claimed: Vec<String> = read_folded(project_dir)
        .into_iter()
        .filter(|(_, f)| f.entry.archive.is_some())
        .map(|(id, _)| id)
        .collect();
    if claimed.is_empty() {
        return Ok(Vec::new());
    }
    let present: std::collections::HashSet<String> =
        crate::transcript_archive::list_archives(project_id)?
            .into_iter()
            .map(|a| a.session_id)
            .collect();
    let dangling: Vec<String> = claimed
        .into_iter()
        .filter(|id| !present.contains(id))
        .collect();
    clear_archive_refs(project_dir, &dangling)?;
    Ok(dangling)
}

/// What [`clear_harvested`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClearOutcome {
    /// No entry for this session; nothing changed.
    NotFound,
    /// The entry held no archive and was tombstoned.
    Removed,
    /// The review was erased but the entry kept, as `Unreviewed`, because it
    /// is the only route to an archived transcript.
    ResetToUnreviewed,
}

impl ClearOutcome {
    /// Did the ledger change?
    pub fn changed(self) -> bool {
        !matches!(self, ClearOutcome::NotFound)
    }

    /// Is an archived transcript still reachable through this session?
    pub fn kept_archive(self) -> bool {
        matches!(self, ClearOutcome::ResetToUnreviewed)
    }
}

/// Forget a session's review so it is offered again.
///
/// **Keeps the entry when it names an archive**, resetting it to `Unreviewed`
/// instead of tombstoning it. An archive is reachable only *through* its ledger
/// entry — `harvest show`, `ledger export` and `ledger rm` all resolve a
/// session id against this map first — so dropping the entry left the `.zst`
/// on disk with no route to it from any command, still counting against the
/// archive budget, while the caller was told the session "will be offered
/// again". For a session whose live transcript Claude Code has already pruned
/// that was false twice over: nothing offered it, and the one surviving copy
/// had just been orphaned. This is the same reasoning [`drain_and_prune`]
/// applies to the age window.
///
/// `Unreviewed` (not removed, not `Deferred`) because it is exactly the state
/// the SessionEnd hook would have left behind: collected, unsettled, and
/// carrying no claim that a human looked at it.
pub fn clear_harvested(project_dir: &Path, session_id: &str) -> Result<ClearOutcome> {
    if session_id.is_empty() {
        return Ok(ClearOutcome::NotFound);
    }
    let folded = read_folded(project_dir);
    let Some(existing) = folded.get(session_id) else {
        return Ok(ClearOutcome::NotFound);
    };
    let mut line = LedgerLine::touching(session_id);
    let outcome = if existing.entry.archive.is_some() {
        line.decision = Some(HarvestDecision::Unreviewed);
        line.memory_ids = Some(Vec::new());
        line.memories_created = Some(0);
        line.note = Some(None);
        ClearOutcome::ResetToUnreviewed
    } else {
        line.removed = true;
        ClearOutcome::Removed
    };
    append(project_dir, &[line])?;
    Ok(outcome)
}

/// Fold a log left at `sub_dir` into the root project's at `root_dir`, then
/// move the old file aside.
///
/// Callers resolve the root themselves, and older versions did not: a project
/// linked with `engramdb projects link` wrote its ledger under its own path
/// while its archives already went to the root. Silently reading the root's
/// ledger from then on would lose every review decision recorded before the
/// fix — sessions re-offered, notes and memory attributions gone — so the old
/// file is adopted rather than abandoned.
///
/// **Adoption is a concatenation, not a merge.** The whole-map format had to
/// reconcile two records of the same session with a four-state precedence
/// function; here each side is already a sequence of timestamped patches, and
/// appending one sequence to the other is the merge — the fold orders by `at`,
/// so it does not matter that the adopted lines land last. That also removes
/// the case the precedence function existed for: a hook's collect line never
/// mentions the decision axis, so it cannot undo a review no matter which side
/// wrote it or when.
///
/// The old file is renamed rather than deleted — this runs unattended from the
/// SessionEnd hook, and nothing here is worth destroying evidence over.
///
/// **Adoption is all-or-nothing, and the move aside is the step that commits
/// it.** Appending first and moving after meant a failed rename was swallowed
/// with the root already written: every later resolve re-appended the same
/// lines, so a `harvest reset` was undone the moment the next harvest command
/// ran and no amount of clearing could settle the session. Renaming first
/// inverts that — a rename that fails adopts nothing, which the caller already
/// treats as advisory ("the old decisions, not the harvest") — and it is also
/// what makes the source safe to read without a lock: once the live path is
/// free, a concurrent writer recreates it with just its own line, which the
/// next adoption picks up.
///
/// **An adoption cut short is finished, not forgotten** (ST-6). The ledger is
/// first moved to `.jsonl.adopting`, and becomes `.jsonl.adopted` only once
/// its lines are in the root's. A failed append (a full disk, a refused path)
/// or a crash leaves the `.adopting` file, which the next adoption appends
/// first; it used to be named `.adopted` already, which nothing reads and the
/// next adoption renamed over. Appending the same lines twice is harmless:
/// the fold is per stamp. Declared: two processes adopting one ledger while a
/// third writes a new one can still, within microseconds, rename the new one
/// over the first before it was read.
pub fn adopt_ledger(sub_dir: &Path, root_dir: &Path) -> Result<()> {
    // Compare the resolved *directories*, not the spellings. A textual `==`
    // looks sufficient but is not: the shipped MCP entry is `serve --dir .`, so
    // the invoking dir is literally `"."` while the registry holds the
    // canonical absolute path — the same directory under two names. Under the
    // old locking design that made this function take the same `flock` twice on
    // one inode and hang the SessionEnd hook with the ledger already moved
    // aside; with no lock left it would instead concatenate a log onto itself,
    // doubling every line. Any non-canonical spelling does it: `.`, a relative
    // `--dir`, a symlinked checkout, or `/tmp` -> `/private/tmp` on macOS.
    //
    // `compute_project_id` is deliberately *not* used: it keys off the git
    // remote first, so two different checkouts of one repository share an id
    // and a genuine sub-project would be mistaken for the root.
    let same_dir = match (
        std::fs::canonicalize(sub_dir),
        std::fs::canonicalize(root_dir),
    ) {
        (Ok(a), Ok(b)) => a == b,
        _ => sub_dir == root_dir,
    };
    if same_dir {
        return Ok(());
    }
    // A sub-project may still be carrying the pre-log JSON map; convert it in
    // place first so adoption has a single thing to move.
    migrate_legacy_map(sub_dir);

    let legacy = ledger_path(sub_dir);
    let adopting = legacy.with_extension("jsonl.adopting");
    let adopted = legacy.with_extension("jsonl.adopted");
    let unfinished = std::fs::symlink_metadata(&adopting).is_ok();
    if !unfinished && !legacy.exists() {
        return Ok(());
    }
    // The last move must be able to succeed before anything is appended (see
    // above: a source that cannot be retired is appended again every time).
    if adopted.is_dir() {
        return Err(StorageError::Io(std::io::Error::other(format!(
            "{} is a directory (move it away)",
            adopted.display()
        ))));
    }
    // An earlier adoption that did not reach the root's ledger.
    if unfinished {
        finish_adoption(&adopting, &adopted, root_dir)?;
    }
    if !legacy.exists() {
        return Ok(());
    }
    // Neither side moves when the root's log cannot take the lines: a linked
    // `state/`, a link or a FIFO at the log itself, or a log that would grow
    // past what any reader accepts.
    let root_len = match crate::state_file::open_state_file_for_read(&ledger_path(root_dir))? {
        Some(file) => file.metadata()?.len(),
        None => 0,
    };
    let sub_len = std::fs::symlink_metadata(&legacy)?.len();
    if root_len.saturating_add(sub_len) >= MAX_LOG_BYTES {
        let larger = if sub_len > root_len {
            legacy
        } else {
            ledger_path(root_dir)
        };
        return Err(crate::state_file::too_large(&larger, MAX_LOG_BYTES));
    }
    crate::state_file::rename_state_file(&legacy, &adopting)?;
    finish_adoption(&adopting, &adopted, root_dir)
}

/// The second half of [`adopt_ledger`]: append the moved ledger at `adopting`
/// to the root's, then retire it to `adopted`.
fn finish_adoption(adopting: &Path, adopted: &Path, root_dir: &Path) -> Result<()> {
    // The read, not the rename, is where a planted path bites: `rename(2)`
    // moves a symlink rather than its target, so the moved file is still
    // the symlink and reading *it* would follow. That is the arbitrary-file
    // read, and this function's own contract — "adoption is a concatenation" —
    // would then copy whatever it pointed at, verbatim, into the root
    // project's ledger. Refused rather than absorbed: adoption is
    // all-or-nothing and the caller already treats a failure as advisory.
    let raw = match crate::state_file::read_state_file_max(adopting, MAX_LOG_BYTES) {
        Ok(raw) => raw.unwrap_or_default(),
        Err(e) => {
            // Something that is not a file never becomes readable: out of the
            // way, or it blocks every later adoption. A file that failed to
            // read stays for the next try.
            if std::fs::symlink_metadata(adopting).is_ok_and(|m| !m.is_file()) {
                crate::state_file::rename_state_file(adopting, adopted)?;
            }
            return Err(e);
        }
    };
    if !raw.trim().is_empty() {
        // Verbatim, so tombstones and clears travel too. The newline matters:
        // if the adopted file's last line was torn, concatenating without one
        // would splice it onto the next record appended to the root and take
        // that record down with it. Terminated, the torn fragment is one
        // skipped line.
        let mut body = raw;
        if !body.ends_with('\n') {
            body.push('\n');
        }
        if let Err(e) = append_ledger(root_dir, &body) {
            if !crate::state_file::is_too_large(&e) {
                return Err(e);
            }
            // The append only names the root's ledger. The larger of the two
            // is the one in the way, and until it is moved no later adoption
            // gets past this one.
            let root = ledger_path(root_dir);
            let root_len = std::fs::symlink_metadata(&root).map_or(0, |m| m.len());
            let larger = if body.len() as u64 > root_len {
                adopting
            } else {
                &root
            };
            return Err(StorageError::Io(std::io::Error::new(
                std::io::ErrorKind::FileTooLarge,
                format!(
                    "{} does not fit into {}: together they are over the {MAX_LOG_BYTES}-byte \
                     limit; move {} away",
                    adopting.display(),
                    root.display(),
                    larger.display()
                ),
            )));
        }
        replicate(root_dir, &parse_lines(&body));
        maybe_compact(root_dir);
    }
    match crate::state_file::rename_state_file(adopting, adopted) {
        Ok(()) => Ok(()),
        // Another process finished the same adoption.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Read the pre-log JSON map once, append it as lines, and retire the file.
///
/// Existing users must not lose their review decisions to a format change. The
/// rename comes **first** and is what commits the migration: it is atomic, so
/// exactly one process converts the map even if several start at once, and a
/// crash afterwards leaves the data under `.migrated` rather than nowhere.
///
/// Best-effort by design — this runs from the unattended SessionEnd hook, and a
/// migration that cannot proceed must not fail a harvest. Every way of losing
/// an entry here is reported.
fn migrate_legacy_map(project_dir: &Path) {
    let legacy = legacy_path(project_dir);
    if !legacy.exists() {
        return;
    }
    if std::fs::symlink_metadata(&legacy).is_ok_and(|m| m.len() > MAX_LOG_BYTES) {
        tracing::warn!(
            "harvest ledger: {}; its review decisions are not in the log",
            crate::state_file::too_large(&legacy, MAX_LOG_BYTES)
        );
        return;
    }
    let retired = legacy.with_extension("json.migrated");
    if let Err(e) = crate::state_file::rename_state_file(&legacy, &retired) {
        tracing::warn!(
            "harvest ledger: could not retire the old map at {} ({e}); \
             its review decisions are not in the log yet",
            legacy.display()
        );
        return;
    }
    // Same reasoning as [`adopt_ledger`]: the rename above moved a symlink
    // rather than its target, so this read is the one that would follow it —
    // and the entries it parses are appended straight into the log.
    let raw = match crate::state_file::read_state_file_max(&retired, MAX_LOG_BYTES) {
        Ok(Some(raw)) => raw,
        Ok(None) => return,
        Err(e) => {
            tracing::warn!(
                "harvest ledger: the old map at {} could not be read ({e}); \
                 its review decisions are lost, but the file is still there",
                retired.display()
            );
            return;
        }
    };
    // Per-entry, not whole-map: one unreadable record from a future version
    // would otherwise discard every decision in the file, which is the exact
    // data loss the quarantine path existed to soften.
    let map: HashMap<String, serde_json::Value> = match serde_json::from_str(&raw) {
        Ok(map) => map,
        Err(e) => {
            tracing::warn!(
                "harvest ledger: the old map at {} is not a JSON object ({e}); \
                 nothing was migrated. The file is kept as-is.",
                retired.display()
            );
            return;
        }
    };
    let mut lines: Vec<LedgerLine> = Vec::new();
    for (session_id, value) in map {
        if !crate::transcripts::is_valid_session_id(&session_id) {
            tracing::warn!(
                "harvest ledger: dropping migrated entry {session_id:?} — not a session id"
            );
            continue;
        }
        let entry: LegacyEntry = match serde_json::from_value(value) {
            Ok(entry) => entry,
            Err(e) => {
                tracing::warn!(
                    "harvest ledger: dropping migrated entry {session_id} ({e}); \
                     the original is kept at {}",
                    retired.display()
                );
                continue;
            }
        };
        // The old format inferred a missing decision from the memory count on
        // every read. Resolving it once, here, is what lets `decision: None`
        // mean exactly `Unreviewed` from now on.
        let decision = entry.decision.unwrap_or(if entry.memories_created > 0 {
            HarvestDecision::Harvested
        } else {
            HarvestDecision::Skipped
        });
        lines.push(LedgerLine {
            session_id,
            // The recorded time, not now: the age window is measured against
            // it, and re-stamping would make every ancient entry look fresh.
            at: entry.harvested_at,
            stage: Some(HarvestStage::Collected),
            decision: Some(decision),
            // `at` already *is* the recorded decision time here, so nothing to
            // restate.
            decided_at: None,
            // An old line: it sorts as one (see `LedgerLine::order`).
            hlc: None,
            decided_hlc: None,
            memory_ids: Some(entry.memory_ids),
            memories_created: Some(entry.memories_created),
            note: Some(entry.note),
            archive: Some(entry.archive),
            index_failed_at: None,
            removed: false,
        });
    }
    if lines.is_empty() {
        return;
    }
    if let Err(e) = append(project_dir, &lines) {
        tracing::warn!(
            "harvest ledger: could not write {} migrated entr{} ({e}); \
             the original map is kept at {}",
            lines.len(),
            if lines.len() == 1 { "y" } else { "ies" },
            retired.display()
        );
    }
}

/// One record of the whole-map JSON format, as it was last written.
#[derive(Deserialize)]
struct LegacyEntry {
    #[serde(default = "Utc::now")]
    harvested_at: DateTime<Utc>,
    #[serde(default)]
    memories_created: usize,
    #[serde(default)]
    memory_ids: Vec<String>,
    #[serde(default)]
    decision: Option<HarvestDecision>,
    #[serde(default)]
    note: Option<String>,
    #[serde(default)]
    archive: Option<crate::transcript_archive::ArchiveRef>,
}

/// Append `lines` as one write, then consider compacting.
fn append(project_dir: &Path, lines: &[LedgerLine]) -> Result<()> {
    let mut body = String::new();
    for line in lines {
        let encoded =
            serde_json::to_string(line).map_err(|e| StorageError::Validation(e.to_string()))?;
        body.push_str(&encoded);
        body.push('\n');
    }
    append_ledger(project_dir, &body)?;
    replicate(project_dir, lines);
    maybe_compact(project_dir);
    Ok(())
}

/// Append to the ledger, refusing one that reads refuse for its size, so
/// that nothing is recorded against a ledger that folded as empty
/// ([`read_ledger_text`]).
fn append_ledger(project_dir: &Path, body: &str) -> Result<()> {
    crate::state_file::append_state_file_max(&ledger_path(project_dir), body, MAX_LOG_BYTES)
}

/// The compaction lock, beside the ledger.
fn compact_lock_path(project_dir: &Path) -> PathBuf {
    ledger_path(project_dir).with_file_name("harvest_ledger.compact.lock")
}

/// Rewrite the log as one line per live entry once it has outgrown them.
///
/// Purely a space reclaim — the fold is identical either way, which costs the
/// snapshot line a second timestamp (see [`LedgerLine::decided_at`]: `at`
/// places it in the sequence, `decided_at` preserves what the fold reports as
/// `harvested_at`) — so it is best-effort throughout and gives up rather than
/// risk a record.
///
/// **One compactor at a time.** Two compactors each snapshot the file, and the
/// second `rename` discards whatever the first one's new file gained in
/// between (and, with a shared temp name, they wrote into each other's temp).
/// So compaction — and only compaction — takes a *non-blocking* `flock` on
/// `harvest_ledger.compact.lock`; when it is held, or cannot be opened, this
/// call simply does not compact. Appends and reads never look at the lock:
/// the append path stays one `open` + `write`.
///
/// **One inode throughout.** The body is read through the handle the tail
/// reads use, so "consumed" always describes the same file, in **bytes** (a
/// lossy decode changes lengths). Immediately before the `rename` the handle
/// is compared with whatever is at the path now; if a different file is
/// there, this call gives up and removes its temp.
///
/// Appends are handled by reading the tail rather than by locking them out:
///
/// 1. Appends landing *while* the snapshot is being built are carried over
///    verbatim, re-read until the file stops growing.
/// 2. An append landing between the last check and the `rename` would go to the
///    inode the rename unlinks. The open handle taken beforehand still sees
///    those bytes, so they are recovered onto the new file afterwards.
///
/// What is left is the writer that opened before the rename and had not
/// finished when the recovery read ran: microseconds, once per compaction. It
/// is a real (if small) loss path and this is where it is declared.
///
/// **Tombstones survive.** A removed session younger than the age window is
/// written as one `removed` line at its original instant, so lines older than
/// the removal that arrive later (an adopted sub-project ledger) still lose to
/// it. Without that the compacted log forgot the removal and the session came
/// back.
///
/// The new file is synced before the rename and the directory after it, so a
/// power cut leaves either the old log or the whole new one.
fn maybe_compact(project_dir: &Path) {
    let path = ledger_path(project_dir);
    let Ok(meta) = std::fs::metadata(&path) else {
        return;
    };
    // Above the limit it would be read whole, and it folds as empty anyway.
    if meta.len() < COMPACT_MIN_BYTES || meta.len() > MAX_LOG_BYTES {
        return;
    }
    // Held until this function returns; released by the close.
    let Ok(lock) = crate::state_file::open_lock_file(&compact_lock_path(project_dir)) else {
        return;
    };
    if lock.try_lock().is_err() {
        return;
    }

    let Ok(Some(mut handle)) = crate::state_file::open_state_file_for_read(&path) else {
        return;
    };
    let Ok(raw_bytes) = read_from(&mut handle, 0) else {
        return;
    };
    let mut consumed = raw_bytes.len() as u64;
    let raw = crate::state_file::lossy_text(raw_bytes, &path);
    let lines = raw.lines().filter(|l| !l.trim().is_empty()).count();
    let (mut folded, tombstones) = fold_with_tombstones(parse_lines(&raw));
    drain_and_prune(&mut folded);
    let tombstones = kept_tombstones(tombstones);
    if !compaction_is_pending(lines, folded.len() + tombstones.len()) {
        return;
    }

    // Sorted, so the rewritten file is reproducible and diffable.
    let mut ids: Vec<&String> = folded.keys().collect();
    ids.sort();
    let mut body: Vec<u8> = Vec::new();
    for id in ids {
        let f = &folded[id];
        let entry = &f.entry;
        let line = LedgerLine {
            session_id: id.clone(),
            // The high-water mark, not `harvested_at`: the snapshot subsumes
            // every line folded into it, so it has to sort after all of them or
            // a concurrent append could beat data that is newer than itself.
            at: f.last_at,
            // The high-water HLC too: an old line's reads as itself.
            hlc: Some(f.last_hlc).filter(|h| h.device != DeviceId::ZERO || h.counter != 0),
            decided_hlc: f.decided_hlc,
            stage: Some(entry.stage),
            // The raw decision, not `decision()`: an entry no line ever
            // decided stays undecided, as the fold of the original log says.
            decision: entry.decision,
            // The two timestamps have to be carried separately, because they
            // answer different questions and the snapshot needs both: `at`
            // places the line in the sequence, `decided_at` is what the fold
            // reports as `harvested_at`. Stamping only `at` moved every
            // entry's "Recorded" time to its newest mechanical event.
            decided_at: Some(entry.harvested_at),
            memory_ids: Some(entry.memory_ids.clone()),
            memories_created: Some(entry.memories_created),
            note: Some(entry.note.clone()),
            archive: Some(entry.archive.clone()),
            // Fold-preserving like every other field: a compaction that
            // dropped it would let a failing session back to the front of
            // the queue.
            index_failed_at: Some(entry.index_failed_at),
            removed: false,
        };
        let Ok(encoded) = serde_json::to_string(&line) else {
            return;
        };
        body.extend_from_slice(encoded.as_bytes());
        body.push(b'\n');
    }
    for (id, (at, hlc)) in tombstones {
        let mut line = LedgerLine::touching(&id);
        // The removal's own instant: it must keep losing to anything newer
        // and keep beating anything older.
        line.at = at;
        line.hlc = hlc;
        line.removed = true;
        let Ok(encoded) = serde_json::to_string(&line) else {
            return;
        };
        body.extend_from_slice(encoded.as_bytes());
        body.push(b'\n');
    }

    // Carry over anything appended while the snapshot was being built, and keep
    // going until the file stops moving. Still growing after a few passes means
    // a busy writer, and leaving the file long is the harmless outcome.
    let mut settled = false;
    for _ in 0..COMPACT_TAIL_ATTEMPTS {
        let Ok(meta) = handle.metadata() else {
            return;
        };
        if meta.len() == consumed {
            settled = true;
            break;
        }
        if meta.len() < consumed {
            // Somebody else rewrote it underneath us; theirs is as good as ours.
            return;
        }
        let Ok(tail) = read_from(&mut handle, consumed) else {
            return;
        };
        consumed += tail.len() as u64;
        body.extend_from_slice(&tail);
    }
    if !settled {
        return;
    }
    #[cfg(test)]
    compaction_pause();
    let replaced =
        crate::state_file::replace_state_file_if(&path, &body, || same_file(&handle, &path));
    if !matches!(replaced, Ok(true)) {
        return;
    }
    // The unlinked inode is still open here, so a write that raced the rename
    // is visible and can be moved onto the new file.
    if let Ok(tail) = read_from(&mut handle, consumed) {
        if !tail.is_empty() {
            let _ = crate::state_file::append_state_bytes(&path, &tail);
        }
    }
    drop(lock);
}

/// Is the file at `path` still the one `handle` has open?
///
/// A renamed-over ledger (another binary's compaction, an adoption, a user's
/// editor) is a different inode: what this call read is no longer what it
/// would replace.
#[cfg(unix)]
fn same_file(handle: &std::fs::File, path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (handle.metadata(), std::fs::symlink_metadata(path)) {
        (Ok(open), Ok(now)) => open.dev() == now.dev() && open.ino() == now.ino(),
        _ => false,
    }
}

/// No inode to compare off unix; the compaction lock is the protection there.
#[cfg(not(unix))]
fn same_file(_handle: &std::fs::File, path: &Path) -> bool {
    path.exists()
}

/// Read `handle` from `offset` to EOF as **bytes**, leaving the cursor at the
/// end. Bytes, because the offsets are file offsets and the tail is carried
/// over verbatim: a lossy decode would change both.
fn read_from(handle: &mut std::fs::File, offset: u64) -> std::io::Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    handle.seek(SeekFrom::Start(offset))?;
    let mut out = Vec::new();
    handle.read_to_end(&mut out)?;
    Ok(out)
}

/// Test hook: runs between "the tail settled" and the rename.
#[cfg(test)]
static COMPACTION_PAUSE: std::sync::Mutex<Option<Box<dyn Fn() + Send>>> =
    std::sync::Mutex::new(None);

#[cfg(test)]
fn compaction_pause() {
    if let Ok(hook) = COMPACTION_PAUSE.lock() {
        if let Some(hook) = hook.as_ref() {
            hook();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decision_and_stage_parse_known_round_trip() {
        for d in HarvestDecision::ALL {
            // `as_str` is the serde spelling, and every case parses back.
            assert_eq!(serde_json::to_value(d).unwrap(), d.as_str());
            assert_eq!(HarvestDecision::parse_known(d.as_str()), Some(d));
            assert_eq!(
                HarvestDecision::parse_known(&d.as_str().to_ascii_uppercase()),
                Some(d)
            );
            assert!(HarvestDecision::known_list().contains(d.as_str()));
        }
        for st in HarvestStage::ALL {
            assert_eq!(serde_json::to_value(st).unwrap(), st.as_str());
            assert_eq!(HarvestStage::parse_known(st.as_str()), Some(st));
            assert_eq!(
                HarvestStage::parse_known("Indexed"),
                Some(HarvestStage::Indexed)
            );
            assert!(HarvestStage::known_list().contains(st.as_str()));
        }
        // `ALL` names every variant: a new one fails to compile in these
        // matches, and once given an index, fails here until `ALL` lists it.
        let decision_index = |d: HarvestDecision| match d {
            HarvestDecision::Harvested => 0,
            HarvestDecision::Skipped => 1,
            HarvestDecision::Deferred => 2,
            HarvestDecision::Unreviewed => 3,
        };
        let stage_index = |s: HarvestStage| match s {
            HarvestStage::Collected => 0,
            HarvestStage::Indexed => 1,
            HarvestStage::Compressed => 2,
        };
        for (i, d) in HarvestDecision::ALL.into_iter().enumerate() {
            assert_eq!(decision_index(d), i);
        }
        for (i, s) in HarvestStage::ALL.into_iter().enumerate() {
            assert_eq!(stage_index(s), i);
        }
        // The refusal text the front ends have always printed.
        assert_eq!(
            HarvestDecision::known_list(),
            "harvested, skipped, deferred, or unreviewed"
        );
        assert_eq!(
            HarvestStage::known_list(),
            "collected, indexed, or compressed"
        );
        // Not trimmed, no look-alikes, no prefixes.
        assert_eq!(HarvestDecision::parse_known(" skipped"), None);
        assert_eq!(HarvestDecision::parse_known("skip"), None);
        assert_eq!(HarvestDecision::parse_known(""), None);
        assert_eq!(HarvestStage::parse_known("indexd"), None);
    }
    use tempfile::TempDir;

    /// Is this session settled — i.e. would `list` stop offering it?
    ///
    /// A test helper rather than library API: nothing in the binary ever asked
    /// this question (callers all want the whole entry), but it states the
    /// property most of these tests are actually about. An entry that only
    /// records a collected transcript is `Unreviewed` and deliberately does
    /// **not** count — archiving a transcript must never make it invisible to
    /// the very command that exists to review it.
    fn is_harvested(project_dir: &Path, session_id: &str) -> bool {
        if session_id.is_empty() {
            return false;
        }
        read_folded(project_dir)
            .get(session_id)
            .is_some_and(|f| f.entry.is_settled())
    }

    fn lines_in(dir: &Path) -> Vec<String> {
        std::fs::read_to_string(ledger_path(dir))
            .unwrap_or_default()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.to_string())
            .collect()
    }

    pub(super) fn sample_archive() -> crate::transcript_archive::ArchiveRef {
        crate::transcript_archive::ArchiveRef {
            file_name: "s1.jsonl.zst".into(),
            bytes: 10,
            original_bytes: 100,
            sha256: "deadbeef".into(),
            archived_at: Utc::now(),
            blob_sha256: None,
            harness: Default::default(),
            announce_when_quiet: false,
        }
    }

    #[test]
    fn roundtrip_and_clear() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        assert!(!is_harvested(dir, "s1"));
        let entry = mark_harvested(
            dir,
            "s1",
            &["m1".into(), "m2".into()],
            HarvestDecision::Harvested,
            None,
        )
        .unwrap()
        .entry;
        assert_eq!(entry.memories_created, 2);
        assert!(is_harvested(dir, "s1"));
        assert_eq!(read_harvested(dir)["s1"].memory_ids, vec!["m1", "m2"]);

        assert_eq!(clear_harvested(dir, "s1").unwrap(), ClearOutcome::Removed);
        assert!(!is_harvested(dir, "s1"));
        assert_eq!(clear_harvested(dir, "s1").unwrap(), ClearOutcome::NotFound);
    }

    #[test]
    fn a_write_appends_and_never_rewrites() {
        // The property the whole format exists for: the SessionEnd hook's write
        // must not depend on, or disturb, what is already in the file. If any
        // writer rewrites, two of them racing lose an entry — which is what the
        // deleted `flock` was there to prevent.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        mark_harvested(dir, "s1", &["m1".into()], HarvestDecision::Harvested, None).unwrap();
        let before = std::fs::read_to_string(ledger_path(dir)).unwrap();
        // Comparing content afterwards is not enough on its own: a
        // read-modify-write that rewrites the same bytes plus one line looks
        // identical from the outside, and is exactly the shape that drops a
        // concurrent writer's record. Holding a handle open across the write
        // reproduces the loss directly — every whole-file writer here goes
        // temp-then-rename, so a rewrite leaves this handle on an unlinked
        // inode that will never see the new line, just as a racing appender's
        // handle would not.
        let mut open_before = std::fs::File::open(ledger_path(dir)).unwrap();

        set_archive(dir, "s2", sample_archive()).unwrap();
        set_stage(dir, "s1", HarvestStage::Indexed).unwrap();

        let after = std::fs::read_to_string(ledger_path(dir)).unwrap();
        assert!(
            after.starts_with(&before),
            "an existing byte of the log changed; writes must be pure appends"
        );
        assert_eq!(
            lines_in(dir).len(),
            3,
            "each transition must cost exactly one line"
        );
        assert_eq!(
            String::from_utf8(read_from(&mut open_before, 0).unwrap()).unwrap(),
            after,
            "the writes went to a different file than the one already open; \
             a concurrent writer's record would go down with it"
        );
    }

    #[test]
    fn later_lines_win_field_by_field() {
        // "Last-write-wins per session id" is per *field*: the hook's collect
        // line and the human's decision line are two axes on one session, and
        // whichever lands second must not erase the other. The old format
        // needed a lock and a merge function for this.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        mark_harvested(dir, "s1", &["m1".into()], HarvestDecision::Harvested, None).unwrap();
        set_archive(dir, "s1", sample_archive()).unwrap();
        mark_harvested(
            dir,
            "s1",
            &[],
            HarvestDecision::Deferred,
            Some("later".into()),
        )
        .unwrap();

        let entry = &read_harvested(dir)["s1"];
        assert_eq!(entry.decision(), HarvestDecision::Deferred);
        assert!(entry.memory_ids.is_empty());
        assert_eq!(entry.note.as_deref(), Some("later"));
        assert!(
            entry.archive.is_some(),
            "a decision line erased an archive it never mentioned"
        );
    }

    /// A blank memory id is never a memory, but `memories_created` counted it:
    /// `harvest mark --memory ""` reported "1 memory saved" and `ledger show`
    /// printed an empty line under `Memories: 1`. Refused in the writer so the
    /// MCP `harvest_mark` tool is covered as well as the CLI flag.
    #[test]
    fn an_empty_memory_id_is_refused_rather_than_counted() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        for blank in ["", "   "] {
            let err = mark_harvested(
                dir,
                "s1",
                &[blank.to_string()],
                HarvestDecision::Harvested,
                None,
            )
            .expect_err("a blank memory id must not be recorded");
            let rendered = err.to_string();
            assert!(
                rendered.contains("is empty"),
                "the error must name the problem, got: {rendered}"
            );
            assert!(
                read_harvested(dir).is_empty(),
                "a refused mark must write nothing"
            );
        }

        // A blank among real ids is refused too — the count would be wrong
        // either way.
        assert!(mark_harvested(
            dir,
            "s1",
            &["m1".into(), "".into()],
            HarvestDecision::Harvested,
            None,
        )
        .is_err());

        // The supported zero-yield form still works and stays at zero.
        let outcome = mark_harvested(dir, "s1", &[], HarvestDecision::Skipped, None).unwrap();
        assert_eq!(outcome.entry.memories_created, 0);
        assert!(outcome.entry.memory_ids.is_empty());
    }

    #[test]
    fn stage_and_decision_are_independent_axes() {
        // Normative in the spec: a session can be `indexed` while `skipped`,
        // or `compressed` while `deferred`. Collapsing them into one word is
        // what makes "reviewed and found nothing" indistinguishable from
        // "never looked at".
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        set_archive(dir, "s1", sample_archive()).unwrap();
        assert_eq!(read_harvested(dir)["s1"].stage, HarvestStage::Collected);
        assert_eq!(
            read_harvested(dir)["s1"].decision(),
            HarvestDecision::Unreviewed
        );

        mark_harvested(dir, "s1", &[], HarvestDecision::Skipped, None).unwrap();
        assert_eq!(
            read_harvested(dir)["s1"].stage,
            HarvestStage::Collected,
            "a decision moved the mechanical axis"
        );

        set_stage(dir, "s1", HarvestStage::Indexed).unwrap();
        let entry = &read_harvested(dir)["s1"];
        assert_eq!(entry.stage, HarvestStage::Indexed);
        assert_eq!(
            entry.decision(),
            HarvestDecision::Skipped,
            "a stage move rewrote the human's decision"
        );
    }

    #[test]
    fn an_entry_that_reaches_compressed_leaves_the_ledger() {
        // The drain. For step 1 the target is simply "gone" — the index row
        // that is supposed to carry it arrives later — so this is a real loss
        // and `drain_and_prune` says so rather than dropping it quietly.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        mark_harvested(dir, "s1", &["m1".into()], HarvestDecision::Harvested, None).unwrap();
        set_archive(dir, "s1", sample_archive()).unwrap();
        assert!(read_harvested(dir).contains_key("s1"));

        set_stage(dir, "s1", HarvestStage::Compressed).unwrap();
        assert!(
            !read_harvested(dir).contains_key("s1"),
            "a compressed entry stayed in the ledger"
        );
        assert!(
            !is_harvested(dir, "s1"),
            "a drained session must not still read as settled"
        );
        // Drained on read, not on write: the bytes are still there for the
        // index step to pick up, and compaction is what reclaims them.
        assert!(
            lines_in(dir).iter().any(|l| l.contains("compressed")),
            "the transition itself must still be on disk"
        );
    }

    /// Append to `session_id` until the file gets shorter, i.e. until a
    /// compaction lands, and report the line count just before it did.
    ///
    /// Watching for the rewrite beats asserting a line count after a fixed
    /// number of writes: the file is bounded by `max(COMPACT_MIN_BYTES,
    /// factor × entries)`, so where it happens to sit at the end of a loop is
    /// an artifact of how the last write divided into the byte gate.
    fn append_until_compacted(dir: &Path, session_id: &str, note: &str) -> usize {
        for _ in 0..512 {
            let before = lines_in(dir).len();
            mark_harvested(
                dir,
                session_id,
                &[],
                HarvestDecision::Deferred,
                Some(note.to_string()),
            )
            .unwrap();
            if lines_in(dir).len() < before {
                return before;
            }
        }
        panic!("the log grew without ever being compacted");
    }

    #[test]
    fn the_log_is_compacted_once_it_outgrows_its_live_entries() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        // Long notes so the byte gate is reached in a sane number of writes.
        let filler = "x".repeat(2048);
        let before = append_until_compacted(dir, "s1", &filler);

        assert!(
            before > COMPACT_FACTOR,
            "the log was rewritten before it had outgrown its one entry ({before} lines)"
        );
        assert_eq!(
            lines_in(dir).len(),
            1,
            "compaction must leave exactly one line per live entry"
        );
        // ...and the fold survived it.
        let entry = &read_harvested(dir)["s1"];
        assert_eq!(entry.decision(), HarvestDecision::Deferred);
        assert_eq!(entry.note.as_deref(), Some(filler.as_str()));
    }

    #[test]
    fn index_failure_survives_compaction_and_is_cleared_by_indexed() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let failed_at = "2026-08-01T00:00:00Z".parse::<DateTime<Utc>>().unwrap();
        set_index_failed(dir, &["s1".to_string()], failed_at).unwrap();
        assert_eq!(read_harvested(dir)["s1"].index_failed_at, Some(failed_at));

        let filler = "x".repeat(2048);
        append_until_compacted(dir, "s1", &filler);
        assert_eq!(lines_in(dir).len(), 1, "compaction did not run");
        assert_eq!(
            read_harvested(dir)["s1"].index_failed_at,
            Some(failed_at),
            "compaction dropped the index failure marker"
        );

        set_stage(dir, "s1", HarvestStage::Indexed).unwrap();
        let entry = &read_harvested(dir)["s1"];
        assert_eq!(entry.stage, HarvestStage::Indexed);
        assert_eq!(
            entry.index_failed_at, None,
            "indexing must clear the marker"
        );
        // A marker never touches the decision.
        assert_eq!(entry.decision(), HarvestDecision::Deferred);
    }

    #[test]
    fn compaction_drops_dead_entries_but_keeps_live_ones() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        let filler = "x".repeat(2048);
        for n in 0..8 {
            let id = format!("dead{n}");
            mark_harvested(
                dir,
                &id,
                &[],
                HarvestDecision::Skipped,
                Some(filler.clone()),
            )
            .unwrap();
            clear_harvested(dir, &id).unwrap();
        }
        append_until_compacted(dir, "alive", &filler);

        let map = read_harvested(dir);
        assert_eq!(map.len(), 1, "tombstoned entries came back");
        assert!(map.contains_key("alive"));
        // The removal itself is kept — one bare tombstone line per session,
        // none of its content — so older lines arriving later still lose.
        let dead0: Vec<String> = lines_in(dir)
            .into_iter()
            .filter(|l| l.contains("\"dead0\""))
            .collect();
        assert_eq!(dead0.len(), 1, "{dead0:?}");
        assert!(dead0[0].contains("\"removed\":true"), "{}", dead0[0]);
        assert!(
            !dead0[0].contains("xxxx"),
            "compaction kept the content of a removed session"
        );
        assert_eq!(lines_in(dir).len(), 9, "8 tombstones and one live entry");
    }

    /// Mark `session_id` `n` times while the compaction lock is held, so the
    /// log grows past the gate without being rewritten.
    fn grow_without_compacting(dir: &Path, session_id: &str, n: usize, note: &str) {
        let lock = crate::state_file::open_lock_file(&compact_lock_path(dir)).unwrap();
        lock.lock().unwrap();
        for _ in 0..n {
            mark_harvested(
                dir,
                session_id,
                &[],
                HarvestDecision::Deferred,
                Some(note.to_string()),
            )
            .unwrap();
        }
    }

    fn temps_beside_the_ledger(dir: &Path) -> Vec<String> {
        std::fs::read_dir(ledger_path(dir).parent().unwrap())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".tmp"))
            .collect()
    }

    #[test]
    fn a_held_compaction_lock_skips_compaction() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let filler = "x".repeat(2048);
        // 100 lines of 2 KiB for one entry: far past both gates.
        grow_without_compacting(dir, "s1", 100, &filler);
        assert_eq!(lines_in(dir).len(), 100, "compacted under a held lock");
        assert_eq!(read_harvested(dir).len(), 1, "appends and reads never wait");

        // Lock released: the next append compacts.
        mark_harvested(dir, "s1", &[], HarvestDecision::Deferred, Some(filler)).unwrap();
        assert_eq!(lines_in(dir).len(), 1);
    }

    /// Two compactors each snapshot the file; with one shared temp name they
    /// also wrote into each other's temp, and the result was a log with
    /// spliced lines.
    #[test]
    fn two_compactors_never_interleave() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let filler = "x".repeat(1024);
        grow_without_compacting(dir, "s0", 150, &filler);
        grow_without_compacting(dir, "s1", 150, &filler);

        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..40 {
                        maybe_compact(dir);
                    }
                });
            }
            for i in 0..4 {
                let filler = &filler;
                scope.spawn(move || {
                    // The same patch every time, so the final fold does not
                    // depend on which of the appends was the last to land.
                    for _ in 0..150 {
                        mark_harvested(
                            dir,
                            &format!("a{i}"),
                            &[format!("m{i}")],
                            HarvestDecision::Harvested,
                            Some(filler.clone()),
                        )
                        .unwrap();
                    }
                });
            }
        });

        for line in lines_in(dir) {
            assert!(
                serde_json::from_str::<LedgerLine>(&line).is_ok(),
                "a spliced line: {}",
                &line[..line.len().min(200)]
            );
        }
        let map = read_harvested(dir);
        assert_eq!(map.len(), 6, "{:?}", map.keys().collect::<Vec<_>>());
        for id in ["s0", "s1"] {
            assert_eq!(map[id].decision(), HarvestDecision::Deferred);
            assert_eq!(map[id].note.as_deref(), Some(filler.as_str()));
        }
        for i in 0..4 {
            let entry = &map[&format!("a{i}")];
            assert_eq!(entry.decision(), HarvestDecision::Harvested);
            assert_eq!(entry.memory_ids, vec![format!("m{i}")]);
            assert_eq!(entry.note.as_deref(), Some(filler.as_str()));
        }
        assert!(
            lines_in(dir).len() < 300,
            "nothing was ever compacted ({} lines)",
            lines_in(dir).len()
        );
        assert!(
            temps_beside_the_ledger(dir).is_empty(),
            "{:?}",
            temps_beside_the_ledger(dir)
        );
    }

    /// A compacted log used to forget that a session had been removed, so a
    /// sub-project ledger adopted afterwards — whose lines are older than the
    /// removal — brought the session back.
    #[test]
    fn compaction_keeps_a_tombstone_against_a_late_adoption() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("root");
        let sub = root.join("child");
        std::fs::create_dir_all(&sub).unwrap();
        let filler = "x".repeat(2048);

        // The sub-project reviewed the session first, in its own ledger.
        mark_harvested(&sub, "s1", &["m1".into()], HarvestDecision::Harvested, None).unwrap();
        // Later the root reviewed and then reset it...
        mark_harvested(&root, "s1", &[], HarvestDecision::Skipped, None).unwrap();
        clear_harvested(&root, "s1").unwrap();
        assert!(!is_harvested(&root, "s1"));
        // ...and the root's log was compacted.
        append_until_compacted(&root, "filler", &filler);
        assert!(!is_harvested(&root, "s1"));

        adopt_ledger(&sub, &root).unwrap();
        assert!(
            !read_harvested(&root).contains_key("s1"),
            "an older adopted line undid a reset the compaction had forgotten"
        );
        assert!(read_harvested(&root).contains_key("filler"));
    }

    /// The body is read through one handle; if another file is at the path
    /// by the time of the rename, what was read is not what would be replaced.
    #[cfg(unix)]
    #[test]
    fn compaction_gives_up_when_the_ledger_was_replaced_under_it() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().to_path_buf();
        let filler = "x".repeat(2048);
        grow_without_compacting(&dir, "s1", 100, &filler);

        let path = ledger_path(&dir);
        let replacement =
            "{\"session_id\":\"other\",\"at\":\"2026-01-01T00:00:00Z\",\"decision\":\"skipped\"}\n";
        let swap_path = path.clone();
        *COMPACTION_PAUSE.lock().unwrap() = Some(Box::new(move || {
            let staged = swap_path.with_file_name("staged");
            std::fs::write(&staged, replacement).unwrap();
            std::fs::rename(&staged, &swap_path).unwrap();
        }));
        maybe_compact(&dir);
        *COMPACTION_PAUSE.lock().unwrap() = None;

        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            replacement,
            "the compaction replaced a file it had not read"
        );
        assert!(temps_beside_the_ledger(&dir).is_empty());
    }

    #[test]
    fn compaction_preserves_the_instant_a_decision_was_recorded() {
        // The snapshot line has to sort at the entry's high-water mark, but it
        // also carries the decision — and the fold stamps `harvested_at` from
        // the line's own timestamp. Without a separate `decided_at` the
        // rewrite silently moved every entry's "Recorded" time forward to its
        // newest *mechanical* event: `ledger list`'s column and sort order
        // change under the user, and the 365-day window is measured from the
        // wrong instant.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let filler = "x".repeat(2048);

        mark_harvested(
            dir,
            "s1",
            &["m1".into()],
            HarvestDecision::Harvested,
            Some(filler.clone()),
        )
        .unwrap();
        let decided = read_harvested(dir)["s1"].harvested_at;
        // A later mechanical event on the same session: the SessionEnd hook's
        // archive line, which deliberately says nothing about the decision.
        set_archive(dir, "s1", sample_archive()).unwrap();
        assert_eq!(
            read_harvested(dir)["s1"].harvested_at,
            decided,
            "archiving already must not make the review look fresh"
        );

        // Push the file past the compaction gate on a *different* session, so
        // nothing new is written about `s1` at all.
        append_until_compacted(dir, "filler", &filler);

        let after = read_harvested(dir);
        assert_eq!(
            after["s1"].harvested_at, decided,
            "compaction moved the recorded decision time to the archive's"
        );
        assert_eq!(after["s1"].decision(), HarvestDecision::Harvested);
        assert_eq!(after["s1"].memory_ids, vec!["m1"]);
        assert!(after["s1"].archive.is_some(), "the archive survived too");
    }

    #[test]
    fn a_mark_the_fold_discards_reports_itself() {
        // A line stamped more than a day ahead is not adopted by the clock
        // (`MAX_OBSERVED_SKEW_MS`), so this write sorts *before* it and the
        // fold keeps the old decision. The visible symptom is a session that
        // keeps being offered, with nothing saying a review was rejected — so
        // the rejection is reported at the moment it happens.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        let mut planted = LedgerLine::touching("s1");
        planted.decision = Some(HarvestDecision::Deferred);
        planted.at = Utc::now() + Duration::days(3);
        // A line with no HLC: it sorts by `at`, like an old binary's.
        planted.hlc = None;
        append(dir, &[planted]).unwrap();

        let outcome = mark_harvested(dir, "s1", &[], HarvestDecision::Skipped, None).unwrap();
        assert!(
            outcome.superseded,
            "a review the fold threw away was reported as recorded"
        );
        assert_eq!(
            outcome.entry.decision(),
            HarvestDecision::Deferred,
            "the returned entry must be the fold's truth, not the request"
        );

        // The ordinary write is not flagged — otherwise the flag says nothing.
        let ordinary = mark_harvested(dir, "s2", &[], HarvestDecision::Skipped, None).unwrap();
        assert!(!ordinary.superseded);
        assert_eq!(ordinary.entry.decision(), HarvestDecision::Skipped);
    }

    #[test]
    fn a_torn_final_line_does_not_destroy_the_log() {
        // A crash mid-append leaves a partial record. Under the whole-map
        // format that was the entire file's worth of review decisions; here it
        // must cost exactly the torn line.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        mark_harvested(
            dir,
            "keep-me",
            &["m1".into()],
            HarvestDecision::Harvested,
            None,
        )
        .unwrap();
        mark_harvested(dir, "also-me", &[], HarvestDecision::Skipped, None).unwrap();

        let path = ledger_path(dir);
        let raw = std::fs::read_to_string(&path).unwrap();
        let torn = format!("{raw}{{\"session_id\":\"tor");
        std::fs::write(&path, torn).unwrap();

        let map = read_harvested(dir);
        assert!(
            map.contains_key("keep-me"),
            "a torn line took the log with it"
        );
        assert!(map.contains_key("also-me"));
        assert_eq!(map.len(), 2);
        assert_eq!(map["keep-me"].memory_ids, vec!["m1"]);

        // And a later write still lands cleanly on top of the wreckage.
        mark_harvested(dir, "after", &[], HarvestDecision::Skipped, None).unwrap();
        assert!(is_harvested(dir, "after"));
        assert!(is_harvested(dir, "keep-me"));
    }

    #[test]
    fn a_forward_incompatible_line_costs_only_itself() {
        // Deserialization is all-or-nothing *per line* now. Under the map it
        // was all-or-nothing per file, which is why that path needed a
        // quarantine copy to be survivable at all.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        mark_harvested(dir, "s1", &[], HarvestDecision::Skipped, None).unwrap();

        let path = ledger_path(dir);
        let mut raw = std::fs::read_to_string(&path).unwrap();
        raw.push_str(
            "{\"session_id\":\"s2\",\"at\":\"2026-07-01T00:00:00Z\",\
             \"decision\":\"from_the_future_v9\"}\n",
        );
        std::fs::write(&path, raw).unwrap();

        let map = read_harvested(dir);
        assert!(map.contains_key("s1"), "one bad line discarded the log");
        assert!(!map.contains_key("s2"));
    }

    #[test]
    fn concurrent_appends_do_not_lose_an_entry() {
        // Two SessionEnd hooks ending at once is the ordinary case, and the
        // read-modify-write this format replaced dropped one of them whenever
        // the advisory lock could not be taken. Nothing is locked here: the
        // guarantee is that each record is one `O_APPEND` write.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().to_path_buf();
        std::fs::create_dir_all(ledger_path(&dir).parent().unwrap()).unwrap();

        let threads: Vec<_> = (0..8)
            .map(|t| {
                let dir = dir.clone();
                std::thread::spawn(move || {
                    for n in 0..16 {
                        let id = format!("s{t}-{n}");
                        if n % 2 == 0 {
                            set_archive(&dir, &id, sample_archive()).unwrap();
                        } else {
                            mark_harvested(&dir, &id, &[], HarvestDecision::Skipped, None).unwrap();
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }

        let map = read_harvested(&dir);
        assert_eq!(map.len(), 8 * 16, "a concurrent append was lost");
        for t in 0..8 {
            for n in 0..16 {
                let id = format!("s{t}-{n}");
                let entry = map.get(&id).unwrap_or_else(|| panic!("{id} is missing"));
                if n % 2 == 0 {
                    assert!(entry.archive.is_some(), "{id} lost its archive");
                } else {
                    assert_eq!(entry.decision(), HarvestDecision::Skipped, "{id}");
                }
            }
        }
    }

    #[test]
    fn a_legacy_json_map_is_migrated_into_the_log() {
        // Existing users must not lose review decisions to the format change.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let legacy = legacy_path(dir);
        std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        std::fs::write(
            &legacy,
            r#"{
              "old_harvested": {"harvested_at":"2026-07-01T00:00:00Z","memories_created":2},
              "old_empty":     {"harvested_at":"2026-07-01T00:00:00Z","memories_created":0},
              "old_deferred":  {"harvested_at":"2026-07-01T00:00:00Z","decision":"deferred",
                                "note":"come back to this"}
            }"#,
        )
        .unwrap();

        let map = read_harvested(dir);
        // The decision the old format inferred on every read is resolved once,
        // here, so `None` can mean exactly `Unreviewed` from now on.
        assert_eq!(map["old_harvested"].decision(), HarvestDecision::Harvested);
        assert_eq!(map["old_harvested"].memories_created, 2);
        assert_eq!(map["old_empty"].decision(), HarvestDecision::Skipped);
        assert_eq!(map["old_deferred"].decision(), HarvestDecision::Deferred);
        assert_eq!(
            map["old_deferred"].note.as_deref(),
            Some("come back to this")
        );

        assert!(!legacy.exists(), "the old map is still being read");
        assert!(
            legacy.with_extension("json.migrated").exists(),
            "the old map was destroyed rather than kept"
        );
        // Idempotent, and a later write does not resurrect it.
        mark_harvested(dir, "new", &[], HarvestDecision::Skipped, None).unwrap();
        assert_eq!(read_harvested(dir).len(), 4);
    }

    #[test]
    fn migration_keeps_the_entries_around_an_unreadable_one() {
        // Per-entry, not whole-map: one record from a future version must not
        // cost every decision in the file.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let legacy = legacy_path(dir);
        std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        std::fs::write(
            &legacy,
            r#"{
              "good": {"harvested_at":"2026-07-01T00:00:00Z","memories_created":1},
              "bad":  {"harvested_at":"2026-07-01T00:00:00Z","decision":"from_the_future_v9"}
            }"#,
        )
        .unwrap();

        let map = read_harvested(dir);
        assert!(map.contains_key("good"), "one bad record discarded the map");
        assert!(!map.contains_key("bad"));
        // The evidence survives, so the loss is recoverable by hand.
        assert!(
            std::fs::read_to_string(legacy.with_extension("json.migrated"))
                .unwrap()
                .contains("from_the_future_v9")
        );
    }

    #[test]
    fn zero_yield_session_is_still_recorded() {
        // The reason this module exists: a session that yielded nothing must
        // not be offered again on the next run.
        let tmp = TempDir::new().unwrap();
        let entry = mark_harvested(tmp.path(), "empty", &[], HarvestDecision::Skipped, None)
            .unwrap()
            .entry;
        assert_eq!(entry.memories_created, 0);
        assert!(is_harvested(tmp.path(), "empty"));
    }

    #[test]
    fn re_harvest_overwrites_rather_than_duplicates() {
        let tmp = TempDir::new().unwrap();
        mark_harvested(tmp.path(), "s1", &[], HarvestDecision::Skipped, None).unwrap();
        mark_harvested(
            tmp.path(),
            "s1",
            &["m1".into()],
            HarvestDecision::Harvested,
            None,
        )
        .unwrap();
        let map = read_harvested(tmp.path());
        assert_eq!(map.len(), 1);
        assert_eq!(map["s1"].memories_created, 1);
    }

    #[test]
    fn clearing_an_archive_ref_keeps_the_review_record() {
        // Eviction deletes files, not reviews. If the decision were dropped
        // along with the archive, pruning old transcripts would silently
        // re-offer every session that had already been reviewed.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();

        mark_harvested(dir, "s1", &["m1".into()], HarvestDecision::Harvested, None).unwrap();
        set_archive(dir, "s1", sample_archive()).unwrap();
        assert!(read_harvested(dir)["s1"].archive.is_some());

        clear_archive_refs(dir, &["s1".to_string()]).unwrap();
        let entry = &read_harvested(dir)["s1"];
        assert!(entry.archive.is_none(), "file pointer must be dropped");
        assert_eq!(entry.decision, Some(HarvestDecision::Harvested));
        assert_eq!(entry.memory_ids, vec!["m1"]);
        assert!(is_harvested(dir, "s1"));
    }

    #[test]
    fn clearing_archive_refs_tolerates_unknown_and_empty_input() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        // A prune pass can evict an archive whose ledger entry already aged
        // out; that must not be an error, and — the part a blind append would
        // get wrong — must not create an entry.
        clear_archive_refs(dir, &["ghost".to_string()]).unwrap();
        clear_archive_refs(dir, &[]).unwrap();
        assert!(read_harvested(dir).is_empty());
    }

    #[test]
    fn archiving_alone_does_not_settle_a_session() {
        // The SessionEnd hook archives every session. If that counted as a
        // review, archiving would hide sessions from the very command meant
        // to review them.
        let tmp = TempDir::new().unwrap();
        set_archive(tmp.path(), "s1", sample_archive()).unwrap();

        let map = read_harvested(tmp.path());
        assert_eq!(map["s1"].decision(), HarvestDecision::Unreviewed);
        assert!(!map["s1"].is_settled());
        assert!(
            !is_harvested(tmp.path(), "s1"),
            "an archived-but-unreviewed session must still be offered"
        );
    }

    #[test]
    fn decision_and_archive_do_not_clobber_each_other() {
        let tmp = TempDir::new().unwrap();
        // Archive first (SessionEnd), then review (harvest flow).
        set_archive(tmp.path(), "s1", sample_archive()).unwrap();
        mark_harvested(
            tmp.path(),
            "s1",
            &["m1".into()],
            HarvestDecision::Harvested,
            None,
        )
        .unwrap();
        let map = read_harvested(tmp.path());
        assert!(map["s1"].archive.is_some(), "mark dropped the archive");
        assert_eq!(map["s1"].decision(), HarvestDecision::Harvested);

        // ...and the reverse order: a late archive must not reopen a decision.
        set_archive(tmp.path(), "s1", sample_archive()).unwrap();
        let map = read_harvested(tmp.path());
        assert_eq!(map["s1"].decision(), HarvestDecision::Harvested);
        assert_eq!(map["s1"].memories_created, 1);
    }

    #[test]
    fn skipped_and_deferred_differ_in_settlement() {
        let tmp = TempDir::new().unwrap();
        mark_harvested(tmp.path(), "skip", &[], HarvestDecision::Skipped, None).unwrap();
        mark_harvested(tmp.path(), "later", &[], HarvestDecision::Deferred, None).unwrap();
        assert!(is_harvested(tmp.path(), "skip"));
        assert!(
            !is_harvested(tmp.path(), "later"),
            "a deferred session must keep being offered"
        );
    }

    #[test]
    fn an_entry_still_holding_an_archive_outlives_the_age_window() {
        // The entry is the only index into the archive file — `show`,
        // `ledger export` and `ledger rm` all resolve through it — so aging it
        // out makes the file unreachable by every route while it keeps
        // consuming the archive budget. That is not hypothetical: the docs
        // tell users to set `archive_retention_days = 3650`, ten times this
        // window.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let long_ago = Utc::now() - Duration::days(PRUNE_AFTER_DAYS + 35);

        let mut archived = LedgerLine::touching("archived");
        archived.at = long_ago;
        // A line with no HLC: it sorts by `at`, like an old binary's.
        archived.hlc = None;
        archived.decision = Some(HarvestDecision::Harvested);
        archived.memory_ids = Some(vec!["m1".into()]);
        archived.archive = Some(Some(sample_archive()));
        let mut bare = LedgerLine::touching("no-archive");
        bare.at = long_ago;
        // A line with no HLC: it sorts by `at`, like an old binary's.
        bare.hlc = None;
        bare.decision = Some(HarvestDecision::Skipped);
        append(dir, &[archived, bare]).unwrap();

        set_archive(dir, "fresh", sample_archive()).unwrap();

        let after = read_harvested(dir);
        let entry = after
            .get("archived")
            .expect("an entry pointing at a live archive was aged out, orphaning the file");
        assert_eq!(
            entry.memory_ids,
            vec!["m1"],
            "the review record must survive"
        );
        assert!(
            !after.contains_key("no-archive"),
            "the age bound must still apply to entries with no file behind them"
        );
    }

    #[test]
    fn adopting_a_sub_project_ledger_concatenates_it_and_moves_the_file_aside() {
        // A project linked with `projects link` used to keep its own ledger
        // while its archives went to the root. Reading the root's ledger from
        // then on must not lose those decisions.
        let tmp = TempDir::new().unwrap();
        let sub = tmp.path().join("child");
        let root = tmp.path().join("root");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&root).unwrap();

        mark_harvested(&sub, "only-sub", &[], HarvestDecision::Skipped, None).unwrap();
        mark_harvested(&root, "only-root", &[], HarvestDecision::Skipped, None).unwrap();

        adopt_ledger(&sub, &root).unwrap();

        let merged = read_harvested(&root);
        assert!(merged.contains_key("only-sub"), "sub-project record lost");
        assert!(merged.contains_key("only-root"), "root record clobbered");
        assert!(
            !ledger_path(&sub).exists(),
            "the adopted ledger must stop being written to"
        );
        assert!(
            ledger_path(&sub).with_extension("jsonl.adopted").exists(),
            "the old file must be kept, not deleted"
        );

        // Idempotent: nothing left to adopt, and the root is untouched.
        adopt_ledger(&sub, &root).unwrap();
        assert_eq!(read_harvested(&root).len(), 2);
    }

    #[test]
    fn adoption_does_not_let_a_hook_archive_undo_a_review() {
        // The SessionEnd hook writes to the root for every session it archives,
        // so the root's line is routinely *newer* than the review recorded on
        // the sub-project side. The whole-map format needed a four-state
        // precedence function for this; here the hook's line simply does not
        // mention the decision axis, so there is nothing to reconcile.
        let tmp = TempDir::new().unwrap();
        let sub = tmp.path().join("child");
        let root = tmp.path().join("root");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&root).unwrap();

        mark_harvested(&sub, "s1", &["m1".into()], HarvestDecision::Harvested, None).unwrap();
        set_archive(&root, "s1", sample_archive()).unwrap();

        adopt_ledger(&sub, &root).unwrap();

        let entry = &read_harvested(&root)["s1"];
        assert_eq!(entry.decision(), HarvestDecision::Harvested);
        assert_eq!(entry.memory_ids, vec!["m1"]);
        assert!(
            entry.archive.is_some(),
            "the archive reference must survive adoption"
        );
    }

    #[test]
    fn adoption_keeps_a_later_deferral_over_an_older_settled_decision() {
        // The user reviewed the session on the sub-project, then asked for
        // another look from the root. The adopted lines land *last* in the
        // file, so this only holds because the fold orders by the record's own
        // timestamp rather than by its position.
        let tmp = TempDir::new().unwrap();
        let sub = tmp.path().join("child");
        let root = tmp.path().join("root");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&root).unwrap();

        mark_harvested(&sub, "s1", &["m1".into()], HarvestDecision::Harvested, None).unwrap();
        mark_harvested(
            &root,
            "s1",
            &[],
            HarvestDecision::Deferred,
            Some("revisit after the refactor".into()),
        )
        .unwrap();

        adopt_ledger(&sub, &root).unwrap();

        let entry = &read_harvested(&root)["s1"];
        assert_eq!(
            entry.decision(),
            HarvestDecision::Deferred,
            "a deliberate deferral was overwritten by an older settled decision"
        );
        assert!(!is_harvested(&root, "s1"), "the session must be re-offered");
    }

    #[test]
    #[cfg(unix)]
    fn adopting_into_the_same_directory_under_another_name_is_a_no_op() {
        // The shipped MCP entry is `serve --dir .`, so the sub and the root are
        // routinely the same directory spelled two ways. Under the old locking
        // design a textual `==` here deadlocked the hook; with no lock left it
        // instead retires the live log and rebuilds it from the copy on every
        // command — a window in which the ledger does not exist, and a growing
        // pile of `.adopted` files. Any non-canonical spelling does it: `.`, a
        // relative `--dir`, a symlinked checkout, `/tmp` -> `/private/tmp`.
        let tmp = TempDir::new().unwrap();
        let dir = &tmp.path().join("checkout");
        std::fs::create_dir_all(dir).unwrap();
        mark_harvested(dir, "s1", &[], HarvestDecision::Skipped, None).unwrap();
        let before = lines_in(dir);

        // A symlinked spelling, not `foo/.`: Rust's `Path` equality compares
        // *components* and already folds a bare `.` away, so a dotted path
        // would pass a textual `==` too and prove nothing.
        let aliased = tmp.path().join("alias");
        std::os::unix::fs::symlink(dir, &aliased).unwrap();
        adopt_ledger(&aliased, dir).unwrap();

        assert_eq!(
            lines_in(dir),
            before,
            "the log was concatenated onto itself"
        );
        assert!(ledger_path(dir).exists(), "the live log was moved aside");
        assert!(
            !ledger_path(dir).with_extension("jsonl.adopted").exists(),
            "the log adopted itself: the two spellings were compared textually"
        );
    }

    #[test]
    fn adoption_carries_over_a_sub_projects_legacy_map() {
        // A project linked before the format change has a JSON map, not a log.
        // Leaving it behind loses exactly the decisions adoption exists for.
        let tmp = TempDir::new().unwrap();
        let sub = tmp.path().join("child");
        let root = tmp.path().join("root");
        let legacy = legacy_path(&sub);
        std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            &legacy,
            r#"{"old": {"harvested_at":"2026-07-01T00:00:00Z","memories_created":1}}"#,
        )
        .unwrap();

        adopt_ledger(&sub, &root).unwrap();

        let merged = read_harvested(&root);
        assert!(
            merged.contains_key("old"),
            "a sub-project's pre-log map was left behind"
        );
        assert_eq!(merged["old"].decision(), HarvestDecision::Harvested);
    }

    #[test]
    fn a_failed_move_aside_adopts_nothing() {
        // The rename used to run after the merge had been committed, and its
        // failure was swallowed — so the sub-ledger stayed put and every later
        // resolve re-merged it, resurrecting whatever `harvest reset` had just
        // cleared. Adoption has to be all-or-nothing.
        let tmp = TempDir::new().unwrap();
        let sub = tmp.path().join("child");
        let root = tmp.path().join("root");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&root).unwrap();

        mark_harvested(&sub, "s1", &[], HarvestDecision::Skipped, None).unwrap();
        // Block the rename by occupying its target with a directory — the
        // stand-in for the real case, a sub-project the user cannot write to.
        std::fs::create_dir_all(ledger_path(&sub).with_extension("jsonl.adopted")).unwrap();

        assert!(
            adopt_ledger(&sub, &root).is_err(),
            "a failed move aside must be reported, not swallowed"
        );
        assert!(
            !read_harvested(&root).contains_key("s1"),
            "the lines were appended even though the sub-ledger could not be retired"
        );

        // The consequence that made it permanent: clearing the entry must stick.
        mark_harvested(&root, "s1", &[], HarvestDecision::Skipped, None).unwrap();
        assert!(clear_harvested(&root, "s1").unwrap().changed());
        let _ = adopt_ledger(&sub, &root);
        assert!(
            !is_harvested(&root, "s1"),
            "a reset session came back from the un-retired sub-ledger"
        );
    }

    /// The same for a ledger an earlier adoption already moved aside.
    #[test]
    fn an_unfinished_adoption_that_cannot_be_retired_appends_nothing() {
        let tmp = TempDir::new().unwrap();
        let (sub, root) = (tmp.path().join("child"), tmp.path().join("root"));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&sub).unwrap();
        mark_harvested(&sub, "s1", &[], HarvestDecision::Skipped, None).unwrap();
        let path = ledger_path(&sub);
        std::fs::rename(&path, path.with_extension("jsonl.adopting")).unwrap();
        let adopted = path.with_extension("jsonl.adopted");
        std::fs::create_dir(&adopted).unwrap();
        for _ in 0..2 {
            let e = adopt_ledger(&sub, &root).unwrap_err().to_string();
            assert!(e.contains(&adopted.display().to_string()), "{e}");
            assert!(!ledger_path(&root).exists(), "lines were appended");
        }
        std::fs::remove_dir(&adopted).unwrap();
        adopt_ledger(&sub, &root).unwrap();
        assert!(is_harvested(&root, "s1"));
    }

    /// The append can fail after the move aside (a full disk). Here the
    /// ledger's invalid bytes, each three long once replaced, take it over
    /// the size limit.
    #[test]
    fn a_ledger_that_grows_past_the_limit_when_read_is_kept() {
        let tmp = TempDir::new().unwrap();
        let (sub, root) = (tmp.path().join("child"), tmp.path().join("root"));
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        mark_harvested(&sub, "s1", &[], HarvestDecision::Skipped, None).unwrap();
        let path = ledger_path(&sub);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.resize(MAX_LOG_BYTES as usize / 3 + 1024, 0xff);
        std::fs::write(&path, &bytes).unwrap();

        let adopting = path.with_extension("jsonl.adopting");
        // The second time it is the `.adopting` file that does not fit.
        for _ in 0..2 {
            let e = adopt_ledger(&sub, &root).unwrap_err();
            assert!(crate::state_file::is_too_large(&e), "{e}");
            let hint = format!("move {} away", adopting.display());
            assert!(e.to_string().contains(&hint), "{e}");
        }
        assert!(!ledger_path(&root).exists() || !is_harvested(&root, "s1"));
        assert!(!path.with_extension("jsonl.adopted").exists());
        let kept = std::fs::read(path.with_extension("jsonl.adopting")).unwrap();
        assert!(kept == bytes, "the ledger changed");
    }

    /// ST-6: the ledger was moved aside before its lines were in the root's,
    /// so a failed append left them where nothing reads, and the next
    /// adoption renamed over them.
    #[test]
    fn an_adoption_whose_append_failed_is_finished_by_the_next_one() {
        let tmp = TempDir::new().unwrap();
        let sub = tmp.path().join("child");
        let root = tmp.path().join("root");
        std::fs::create_dir_all(&sub).unwrap();
        mark_harvested(&sub, "s1", &[], HarvestDecision::Skipped, None).unwrap();

        // The root's ledger cannot be appended to: a directory is there.
        std::fs::create_dir_all(ledger_path(&root)).unwrap();
        assert!(adopt_ledger(&sub, &root).is_err());

        // The sub-project writes a new ledger meanwhile, and the root's
        // becomes writable again.
        mark_harvested(&sub, "s2", &[], HarvestDecision::Deferred, None).unwrap();
        std::fs::remove_dir(ledger_path(&root)).unwrap();
        adopt_ledger(&sub, &root).unwrap();

        let merged = read_harvested(&root);
        assert_eq!(
            merged.get("s1").map(|e| e.decision()),
            Some(HarvestDecision::Skipped),
            "the lines of the failed adoption were lost"
        );
        assert_eq!(merged["s2"].decision(), HarvestDecision::Deferred);
        assert!(!ledger_path(&sub).with_extension("jsonl.adopting").exists());

        // Finished once: nothing is left to undo a later reset.
        assert!(clear_harvested(&root, "s1").unwrap().changed());
        adopt_ledger(&sub, &root).unwrap();
        assert!(!is_harvested(&root, "s1"));
    }

    #[test]
    fn a_dangling_archive_reference_stops_exempting_its_entry() {
        // The age exemption is written against the entry's *claim*, and nothing
        // used to reconcile the claim with the disk: `prune_archives` reports
        // only files a directory scan found, so a reference whose file went
        // another way — `projects delete --cascade`, an archive written under
        // the pre-`projects link` id, eviction on another machine — never
        // reached `clear_archive_refs` and made its entry immortal.
        // The armed data dir, and a project id no other test uses (the id of
        // a fresh temp dir), so no test needs to move ENGRAMDB_DATA_DIR.
        let tmp = TempDir::new().unwrap();
        let proj = crate::project_id::compute_project_id(tmp.path());

        let dir = tmp.path();
        let mut ghost = LedgerLine::touching("ghost");
        ghost.at = Utc::now() - Duration::days(PRUNE_AFTER_DAYS + 35);
        // A line with no HLC: it sorts by `at`, like an old binary's.
        ghost.hlc = None;
        ghost.decision = Some(HarvestDecision::Skipped);
        ghost.archive = Some(Some(sample_archive()));
        append(dir, &[ghost]).unwrap();

        // No archive directory at all: every claim is dangling.
        let cleared = reconcile_archive_refs(dir, &proj).unwrap();
        assert_eq!(cleared, vec!["ghost"], "the dangling ref was not noticed");
        assert!(
            !read_harvested(dir).contains_key("ghost"),
            "an entry naming a file that does not exist outlived the age window"
        );
    }

    #[test]
    fn reconciling_keeps_references_whose_file_is_really_there() {
        // Negative control: the whole point of the exemption is that a live
        // archive keeps its only index into itself.
        let tmp = TempDir::new().unwrap();
        let proj = crate::project_id::compute_project_id(tmp.path());

        let src = TempDir::new().unwrap();
        let transcript = src.path().join("live.jsonl");
        std::fs::write(&transcript, "{\"type\":\"user\"}\n").unwrap();
        let archive = crate::transcript_archive::archive_transcript(&proj, "live", &transcript)
            .expect("archive written");
        set_archive(tmp.path(), "live", archive).unwrap();

        assert!(reconcile_archive_refs(tmp.path(), &proj)
            .unwrap()
            .is_empty());
        assert!(read_harvested(tmp.path())["live"].archive.is_some());
    }

    #[test]
    fn an_unreviewed_archive_entry_is_not_a_deliberate_deferral() {
        // The hook archives every session that ever ends, so sharing the
        // `Deferred` variant made `harvest ledger list` report a deliberate
        // postponement for the machine's entire history.
        let tmp = TempDir::new().unwrap();
        set_archive(tmp.path(), "auto", sample_archive()).unwrap();
        mark_harvested(tmp.path(), "chosen", &[], HarvestDecision::Deferred, None).unwrap();

        let map = read_harvested(tmp.path());
        assert_eq!(map["auto"].decision(), HarvestDecision::Unreviewed);
        assert_eq!(map["chosen"].decision(), HarvestDecision::Deferred);
        // Both still keep being offered — that part must not change.
        assert!(!map["auto"].is_settled() && !map["chosen"].is_settled());
    }

    #[test]
    fn clearing_a_review_does_not_strand_its_archive() {
        // Removing the entry left the `.zst` on disk with no route to it:
        // `harvest show`, `ledger export` and `ledger list` all resolve a
        // session id against this map, so the last surviving copy of a
        // transcript Claude Code had already pruned became unreachable — while
        // the caller was told the session would be offered again.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        set_archive(dir, "s1", sample_archive()).unwrap();
        mark_harvested(dir, "s1", &["m1".into()], HarvestDecision::Harvested, None).unwrap();

        let outcome = clear_harvested(dir, "s1").unwrap();
        assert_eq!(outcome, ClearOutcome::ResetToUnreviewed);
        assert!(outcome.kept_archive() && outcome.changed());

        let entry = read_harvested(dir)
            .get("s1")
            .cloned()
            .expect("the only index into the archive was deleted");
        assert!(entry.archive.is_some(), "the archive reference was dropped");
        assert_eq!(entry.decision(), HarvestDecision::Unreviewed);
        assert!(entry.memory_ids.is_empty(), "the review must be erased");
        assert_eq!(entry.memories_created, 0);
        assert!(
            !is_harvested(dir, "s1"),
            "the session must still be offered"
        );
    }

    #[test]
    fn clearing_a_review_with_no_archive_still_removes_the_entry() {
        // The other half of the contract the success message rests on: with no
        // file behind it there is nothing to strand, so the entry goes.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        mark_harvested(dir, "s1", &[], HarvestDecision::Skipped, None).unwrap();

        let outcome = clear_harvested(dir, "s1").unwrap();
        assert_eq!(outcome, ClearOutcome::Removed);
        assert!(!outcome.kept_archive());
        assert!(!read_harvested(dir).contains_key("s1"));
    }

    #[test]
    fn empty_session_id_is_rejected() {
        let tmp = TempDir::new().unwrap();
        assert!(mark_harvested(tmp.path(), "", &[], HarvestDecision::Skipped, None).is_err());
        assert!(!is_harvested(tmp.path(), ""));
        assert!(!clear_harvested(tmp.path(), "").unwrap().changed());
    }

    /// A symlink committed at the ledger's path arrives in every clone
    /// (`.engramdb/` is tracked and `init` never overwrites an existing
    /// `.gitignore`), and the SessionEnd hook writes here unattended — so
    /// following one is an arbitrary-file *append* that needs no local access
    /// at all. The whole-map format was covered by its temp-then-rename; an
    /// append opens the live path directly, so it needs `O_NOFOLLOW` of its
    /// own.
    #[test]
    #[cfg(unix)]
    fn a_planted_symlink_cannot_redirect_an_append() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let victim = dir.join("victim.txt");
        std::fs::write(&victim, "do not touch").unwrap();

        let path = ledger_path(dir);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&victim, &path).unwrap();

        let result = mark_harvested(dir, "s1", &[], HarvestDecision::Skipped, None);
        assert_eq!(
            std::fs::read_to_string(&victim).unwrap(),
            "do not touch",
            "the ledger write landed on the symlink's target"
        );
        assert!(result.is_err(), "a redirected write reported success");
    }

    /// The read side of the same planted symlink, which is the worse half: a
    /// redirected write damages a file the user can see, a redirected read
    /// copies a private file into a store the harvest tools hand to a model.
    #[test]
    #[cfg(unix)]
    fn a_planted_symlink_cannot_redirect_a_ledger_read() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let secret = dir.join("id_ed25519");
        std::fs::write(&secret, "-----BEGIN OPENSSH PRIVATE KEY-----\n").unwrap();

        let path = ledger_path(dir);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&secret, &path).unwrap();

        assert!(
            read_harvested(dir).is_empty(),
            "the ledger read followed the symlink to {}",
            secret.display()
        );
        // The same path every other reader takes.
        assert_eq!(compaction_pressure(dir), (0, 0));
        assert!(
            std::fs::read_to_string(&secret)
                .unwrap()
                .starts_with("-----BEGIN"),
            "a refused read must not delete what it refused"
        );
    }

    /// `adopt_ledger` is the arbitrary-read *amplifier*: it concatenates the
    /// file it reads, verbatim, into the root project's ledger. `rename(2)`
    /// moves the symlink rather than its target, so the `.adopted` file is
    /// still a symlink and the read after it is what follows.
    #[test]
    #[cfg(unix)]
    fn adoption_does_not_copy_a_symlinked_ledgers_target_into_the_root() {
        let tmp = TempDir::new().unwrap();
        let sub = tmp.path().join("child");
        let root = tmp.path().join("root");
        std::fs::create_dir_all(ledger_path(&sub).parent().unwrap()).unwrap();
        std::fs::create_dir_all(&root).unwrap();

        let secret = tmp.path().join("id_ed25519");
        std::fs::write(&secret, "-----BEGIN OPENSSH PRIVATE KEY-----\n").unwrap();
        std::os::unix::fs::symlink(&secret, ledger_path(&sub)).unwrap();

        // Advisory to the caller either way; what must never happen is the
        // copy.
        let _ = adopt_ledger(&sub, &root);
        let adopted_into_root = crate::state_file::read_state_file(&ledger_path(&root))
            .ok()
            .flatten()
            .unwrap_or_default();
        assert!(
            !adopted_into_root.contains("BEGIN OPENSSH PRIVATE KEY"),
            "the symlink's target was adopted into the root project's ledger"
        );
        assert!(
            std::fs::read_to_string(&secret)
                .unwrap()
                .starts_with("-----BEGIN"),
            "a refused adoption must not delete what it refused"
        );
    }

    /// A linked `state/` directory is the same delivery one level up: neither
    /// side of an adoption may reach through one, and a root that cannot take
    /// the entries must leave them where they are (they used to be moved
    /// aside first, and nothing reads an `.adopted` file again).
    #[test]
    fn adoption_never_goes_through_a_linked_state_directory() {
        use crate::state_file::link_tests::{link_dir, tree};
        for (linked_side, level) in [
            ("child", ".engramdb"),
            ("child", ".engramdb/state"),
            ("root", ".engramdb"),
            ("root", ".engramdb/state"),
        ] {
            let tmp = TempDir::new().unwrap();
            let sub = tmp.path().join("child");
            let root = tmp.path().join("root");
            let victim = tmp.path().join("victim");
            for p in [&sub, &root] {
                std::fs::create_dir_all(p).unwrap();
            }
            // The victim holds what the adoption looks for.
            let donor = tmp.path().join("donor");
            mark_harvested(&donor, "theirs", &[], HarvestDecision::Skipped, None).unwrap();
            std::fs::write(legacy_path(&donor), "{}").unwrap();
            std::fs::rename(donor.join(level), &victim).unwrap();
            let link = tmp.path().join(linked_side).join(level);
            std::fs::create_dir_all(link.parent().unwrap()).unwrap();
            link_dir(&victim, &link);
            if linked_side == "root" {
                mark_harvested(&sub, "ours", &[], HarvestDecision::Skipped, None).unwrap();
            }

            let before = tree(&victim);
            assert!(adopt_ledger(&sub, &root).is_err(), "{linked_side} {level}");
            assert_eq!(tree(&victim), before, "{linked_side} {level}");
            if linked_side == "root" {
                assert!(is_harvested(&sub, "ours"), "the entry was moved aside");
            } else {
                assert!(!is_harvested(&root, "theirs"));
            }
        }
    }

    /// A symlink at the pre-log map is the same delivery one format older, and
    /// the migration reads it after its own rename for the same reason.
    #[test]
    #[cfg(unix)]
    fn the_legacy_map_migration_does_not_follow_a_symlink() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let secret = dir.join("secrets.json");
        std::fs::write(&secret, r#"{"leak-me": {"memories_created": 1}}"#).unwrap();

        let legacy = legacy_path(dir);
        std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&secret, &legacy).unwrap();

        assert!(
            !read_harvested(dir).contains_key("leak-me"),
            "the migration read through a symlink into the ledger"
        );
    }

    /// `O_NOFOLLOW` refuses a symlink, not a FIFO planted directly at the
    /// path — and a `read` on a FIFO with no writer never returns, which in
    /// the unattended SessionEnd hook is a wedge rather than an error. The
    /// timing here is the assertion: without the guard this test hangs instead
    /// of failing.
    #[test]
    #[cfg(unix)]
    fn a_fifo_at_the_ledger_path_does_not_wedge_a_read() {
        use std::os::unix::ffi::OsStrExt;
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let path = ledger_path(dir);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();

        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) },
            0,
            "could not plant the FIFO: {}",
            std::io::Error::last_os_error()
        );

        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = done.clone();
        let probe = dir.to_path_buf();
        std::thread::spawn(move || {
            let _ = read_harvested(&probe);
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        for _ in 0..100 {
            if done.load(std::sync::atomic::Ordering::SeqCst) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("reading a ledger path occupied by a FIFO never returned");
    }

    /// One torn multibyte character made the strict read fail, and a failed
    /// read folds as an empty ledger: every review record looked gone.
    #[test]
    fn a_ledger_with_one_invalid_byte_keeps_every_other_entry() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        mark_harvested(dir, "s1", &[], HarvestDecision::Skipped, None).unwrap();
        mark_harvested(dir, "s2", &[], HarvestDecision::Skipped, None).unwrap();
        // A torn line between two good ones.
        let path = ledger_path(dir);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.extend_from_slice(b"{\"session_id\":\"s3\",\"note\":\"caf");
        bytes.push(0xC3);
        bytes.push(b'\n');
        std::fs::write(&path, &bytes).unwrap();
        mark_harvested(dir, "s4", &[], HarvestDecision::Skipped, None).unwrap();

        assert!(is_harvested(dir, "s1"));
        assert!(is_harvested(dir, "s2"));
        assert!(is_harvested(dir, "s4"));
    }

    /// A tiny deterministic generator (xorshift64*), so a failing case is
    /// reproducible from its index alone.
    struct Gen(u64);

    impl Gen {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn chance(&mut self, one_in: u64) -> bool {
            self.below(one_in) == 0
        }
    }

    /// One generated ledger line, as JSON. Timestamps are within the last
    /// ten days (so the age window keeps them), on a coarse grid so equal
    /// instants are common, and written in random order relative to their
    /// time (a backwards clock).
    fn generated_line(g: &mut Gen, base: DateTime<Utc>) -> serde_json::Value {
        const SESSIONS: [&str; 6] = ["s-a", "s-b", "s-c", "s-d", "s-e", "s-f"];
        let at = |g: &mut Gen| base + Duration::minutes(g.below(40) as i64 * 15);
        let mut line = serde_json::Map::new();
        line.insert("session_id".into(), SESSIONS[g.below(6) as usize].into());
        line.insert("at".into(), serde_json::to_value(at(g)).unwrap());
        // Half the lines carry an HLC, from one of two devices whose wall
        // clocks are five minutes apart; `at` is then its physical part.
        if g.chance(2) {
            let ms = at(g).timestamp_millis() as u64;
            let (ms, device) = if g.chance(2) {
                (ms, DeviceId([1; 8]))
            } else {
                (ms - 300_000, DeviceId([2; 8]))
            };
            let hlc = Hlc::new(ms, g.below(3) as u16, device);
            line.insert("hlc".into(), serde_json::to_value(hlc).unwrap());
            line.insert("at".into(), serde_json::to_value(physical(&hlc)).unwrap());
        }
        if g.chance(12) {
            line.insert("removed".into(), true.into());
            return line.into();
        }
        if g.chance(2) {
            let stage = ["collected", "indexed"][g.below(2) as usize];
            line.insert("stage".into(), stage.into());
        }
        if g.chance(2) {
            let decision = ["harvested", "skipped", "deferred", "unreviewed"][g.below(4) as usize];
            line.insert("decision".into(), decision.into());
        }
        if g.chance(3) {
            let ids: Vec<String> = (0..g.below(4)).map(|i| format!("m{i}")).collect();
            line.insert("memory_ids".into(), ids.into());
        }
        if g.chance(8) {
            line.insert("memories_created".into(), g.below(5).into());
        }
        match g.below(4) {
            0 => {
                line.insert("note".into(), serde_json::Value::Null);
            }
            1 => {
                line.insert("note".into(), format!("note {}", g.below(100)).into());
            }
            _ => {}
        }
        match g.below(4) {
            0 => {
                line.insert("archive".into(), serde_json::Value::Null);
            }
            1 => {
                let archive = crate::transcript_archive::ArchiveRef {
                    file_name: format!("f{}.jsonl.zst", g.below(10)),
                    bytes: g.below(1000),
                    original_bytes: g.below(10_000),
                    sha256: format!("{:064x}", g.next()),
                    archived_at: at(g),
                    blob_sha256: None,
                    harness: Default::default(),
                    announce_when_quiet: false,
                };
                line.insert("archive".into(), serde_json::to_value(archive).unwrap());
            }
            _ => {}
        }
        match g.below(5) {
            0 => {
                line.insert("index_failed_at".into(), serde_json::Value::Null);
            }
            1 => {
                line.insert(
                    "index_failed_at".into(),
                    serde_json::to_value(at(g)).unwrap(),
                );
            }
            _ => {}
        }
        line.into()
    }

    /// Every field of every entry, in a comparable form. The raw `decision`
    /// is compared as it is: an entry no line ever decided must stay `None`.
    fn folded_view(dir: &Path) -> std::collections::BTreeMap<String, String> {
        read_harvested(dir)
            .into_iter()
            .map(|(id, e)| (id, format!("{e:?}")))
            .collect()
    }

    /// Compaction rewrites the log as one snapshot line per entry (plus
    /// young tombstones). Folding the rewrite must give exactly what folding
    /// the original gave — every field, `harvested_at` included — for any
    /// sequence of patches: random fields, `null` clears, equal and
    /// backwards timestamps, tombstones and re-creations. `compressed` is
    /// left out: it drains on read by design.
    #[test]
    fn compaction_preserves_the_fold_for_generated_ledgers() {
        let base = Utc::now() - Duration::days(10);
        // Lines whose session id is refused: counted as lines (so the log
        // qualifies for compaction), never folded.
        let padding = format!(
            "{}\n",
            serde_json::json!({"session_id": "..", "at": base, "note": "x".repeat(40)})
        )
        .repeat(1 + COMPACT_MIN_BYTES as usize / 80);
        let mut compacted = 0;
        for case in 0..500u64 {
            let mut g = Gen(0x9e37_79b9_7f4a_7c15 ^ (case + 1).wrapping_mul(0x1000_0000_01b3));
            let tmp = TempDir::new().unwrap();
            let dir = tmp.path();
            std::fs::create_dir_all(dir.join(".engramdb").join("state")).unwrap();
            let mut text = padding.clone();
            for _ in 0..(1 + g.below(30)) {
                text.push_str(&generated_line(&mut g, base).to_string());
                text.push('\n');
            }
            std::fs::write(ledger_path(dir), &text).unwrap();

            let before = folded_view(dir);
            maybe_compact(dir);
            let rewritten = std::fs::read_to_string(ledger_path(dir)).unwrap();
            if rewritten.len() < text.len() {
                compacted += 1;
            }
            let after = folded_view(dir);
            assert_eq!(
                before, after,
                "case {case}: compaction changed the fold\n--- original ---\n{}\n--- compacted ---\n{rewritten}",
                text.lines()
                    .filter(|l| !l.contains(r#""session_id":"..""#))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
        }
        assert_eq!(
            compacted, 500,
            "every generated log must actually be compacted"
        );
    }
}

#[cfg(test)]
mod hlc_tests {
    //! The ledger on HLC (server plan §7.2).
    use super::*;
    use tempfile::TempDir;

    fn dev(n: u8) -> DeviceId {
        DeviceId([n; 8])
    }

    #[test]
    fn a_ledger_record_carries_the_review_and_not_the_local_copy() {
        let hlc = Hlc::new(1_765_370_000_000, 1, DeviceId([7; 8]));
        let mut l = line("sess-1", Some(hlc), Utc::now());
        l.decision = Some(HarvestDecision::Skipped);
        l.note = Some(None);
        l.stage = Some(HarvestStage::Indexed);
        l.index_failed_at = Some(None);
        let Some(engram_types::sync::OpBody::Record {
            ns,
            key,
            at,
            fields,
            remove,
        }) = l.record_body()
        else {
            panic!("no record");
        };
        assert_eq!(
            (ns.as_str(), key.as_str(), at, remove),
            ("ledger", "sess-1", hlc, false)
        );
        assert_eq!(
            fields.keys().collect::<Vec<_>>(),
            vec!["decision", "note"],
            "stage and index state stay local"
        );
        // Back to a line: same review, same clock, nothing local.
        let back = LedgerLine::from_record(&key, at, &fields, false).unwrap();
        assert_eq!(back.decision, Some(HarvestDecision::Skipped));
        assert_eq!(back.note, Some(None));
        assert_eq!(back.hlc, Some(hlc));
        assert!(back.stage.is_none() && back.archive.is_none());
        // A line with only local fields replicates nothing; a removal does.
        let mut local = line("sess-1", Some(hlc), Utc::now());
        local.stage = Some(HarvestStage::Indexed);
        assert!(local.record_body().is_none());
        local.removed = true;
        assert!(local.record_body().is_some());
        // A received entry with a bad session id makes no line.
        assert!(LedgerLine::from_record("../x", at, &fields, false).is_none());
    }

    #[test]
    fn a_received_removal_keeps_an_entry_that_has_a_copy() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        set_archive(dir, "with-copy", super::tests::sample_archive()).unwrap();
        let mut reviewed = LedgerLine::touching("with-copy");
        reviewed.decision = Some(HarvestDecision::Harvested);
        reviewed.memory_ids = Some(vec!["m1".into()]);
        reviewed.memories_created = Some(1);
        let mut plain = LedgerLine::touching("plain");
        plain.decision = Some(HarvestDecision::Skipped);
        append(dir, &[reviewed, plain]).unwrap();

        let at = Hlc::new(
            Utc::now().timestamp_millis() as u64 + 1_000,
            0,
            DeviceId([9; 8]),
        );
        let n = append_replicated(
            dir,
            &[
                ("with-copy".into(), at, Default::default(), true),
                ("plain".into(), at, Default::default(), true),
            ],
        )
        .unwrap();
        assert_eq!(n, 2);
        let folded = read_folded(dir);
        assert!(!folded.contains_key("plain"), "a removal removes");
        let kept = &folded
            .get("with-copy")
            .expect("a remote removal erased the entry of a local transcript copy")
            .entry;
        assert!(kept.archive.is_some(), "the copy stays reachable");
        assert_eq!(kept.decision, Some(HarvestDecision::Unreviewed));
        assert!(kept.memory_ids.is_empty());
        assert_eq!(kept.memories_created, 0);
    }

    fn line(session: &str, hlc: Option<Hlc>, at: DateTime<Utc>) -> LedgerLine {
        let mut l = LedgerLine::touching(session);
        l.hlc = hlc;
        l.at = hlc.map(|h| physical(&h)).unwrap_or(at);
        l
    }

    fn write(dir: &Path, lines: &[LedgerLine]) {
        std::fs::create_dir_all(dir.join(".engramdb").join("state")).unwrap();
        let mut text = String::new();
        for l in lines {
            text.push_str(&serde_json::to_string(l).unwrap());
            text.push('\n');
        }
        std::fs::write(ledger_path(dir), text).unwrap();
    }

    #[test]
    fn a_new_line_carries_an_hlc_and_its_physical_time() {
        let l = LedgerLine::touching("s1");
        let hlc = l.hlc.expect("new lines carry an HLC");
        assert_eq!(l.at, physical(&hlc));
        let text = serde_json::to_string(&l).unwrap();
        assert!(text.contains(r#""hlc":""#), "{text}");
        let back: LedgerLine = serde_json::from_str(&text).unwrap();
        assert_eq!(back.hlc, Some(hlc));
    }

    /// An older binary's `LedgerLine` (no `hlc`, no `decided_hlc`) still
    /// parses a new line, and reads the same `at`.
    #[test]
    fn an_older_binary_parses_new_lines() {
        #[derive(Deserialize)]
        #[allow(dead_code)]
        struct OldLine {
            session_id: String,
            at: DateTime<Utc>,
            #[serde(default)]
            decided_at: Option<DateTime<Utc>>,
            #[serde(default)]
            decision: Option<HarvestDecision>,
        }
        let mut l = LedgerLine::touching("s1");
        l.decision = Some(HarvestDecision::Harvested);
        l.decided_hlc = l.hlc;
        l.decided_at = Some(l.at);
        let old: OldLine = serde_json::from_str(&serde_json::to_string(&l).unwrap()).unwrap();
        assert_eq!(old.at, l.at);
        assert_eq!(old.decision, Some(HarvestDecision::Harvested));
    }

    /// A line stamped at the end of the clock's range (crafted or corrupt)
    /// neither panics the next write nor drags later lines into the future.
    #[test]
    fn a_far_future_line_is_not_adopted() {
        let tmp = TempDir::new().unwrap();
        let end = Hlc::new(engram_types::sync::MAX_PHYSICAL_MS, u16::MAX, dev(1));
        let mut bad = line("s1", Some(end), Utc::now());
        bad.decision = Some(HarvestDecision::Deferred);
        write(tmp.path(), &[bad]);
        let out = mark_harvested(tmp.path(), "s2", &[], HarvestDecision::Skipped, None).unwrap();
        assert!(!out.superseded);
        let next = LedgerLine::touching("s3");
        let ahead = next.at - Utc::now();
        assert!(
            ahead < Duration::days(2),
            "a new line was stamped {ahead} ahead"
        );
    }

    /// An old line (no `hlc`) from a clock an hour ahead is observed too, so
    /// a decision recorded after reading it wins.
    #[test]
    fn a_decision_after_reading_an_old_line_ahead_wins() {
        let tmp = TempDir::new().unwrap();
        let mut old = line("s1", None, Utc::now() + Duration::hours(1));
        old.decision = Some(HarvestDecision::Deferred);
        write(tmp.path(), &[old]);
        let out = mark_harvested(tmp.path(), "s1", &[], HarvestDecision::Skipped, None).unwrap();
        assert!(!out.superseded);
        assert_eq!(
            read_harvested(tmp.path())["s1"].decision(),
            HarvestDecision::Skipped
        );
    }

    /// Lines fold in HLC order: a line from a device whose wall clock is
    /// behind still wins when its HLC is later, and an old line reads as
    /// `(at in ms, 0, device 0)`.
    #[test]
    fn mixed_old_and_new_lines_fold_in_hlc_order() {
        let tmp = TempDir::new().unwrap();
        let t = 1_800_000_000_000u64;
        let at = |ms: u64| physical(&Hlc::new(ms, 0, DeviceId::ZERO));
        let mut old = line("s1", None, at(t + 5));
        old.decision = Some(HarvestDecision::Skipped);
        // Device 1, same millisecond as `old` but a later counter.
        let mut a = line("s1", Some(Hlc::new(t + 5, 1, dev(1))), at(0));
        a.decision = Some(HarvestDecision::Deferred);
        // Device 2 at an earlier millisecond: loses to both.
        let mut b = line("s1", Some(Hlc::new(t + 4, 9, dev(2))), at(0));
        b.decision = Some(HarvestDecision::Harvested);
        write(tmp.path(), &[a.clone(), old, b]);
        let e = &read_harvested(tmp.path())["s1"];
        assert_eq!(e.decision(), HarvestDecision::Deferred);
        assert_eq!(e.harvested_at, physical(&a.hlc.unwrap()));
    }

    /// A decision recorded after reading a line stamped later by another
    /// device's clock sorts after it: the read made this clock observe it.
    #[test]
    fn a_decision_after_a_read_beats_a_skewed_clock() {
        let tmp = TempDir::new().unwrap();
        let ahead = Utc::now().timestamp_millis() as u64 + 3_600_000;
        let mut l = line("s1", Some(Hlc::new(ahead, 0, dev(7))), Utc::now());
        l.decision = Some(HarvestDecision::Deferred);
        write(tmp.path(), &[l]);
        let out = mark_harvested(tmp.path(), "s1", &[], HarvestDecision::Skipped, None).unwrap();
        assert!(!out.superseded);
        assert_eq!(out.entry.decision(), HarvestDecision::Skipped);
    }

    /// The 365-day window is measured from the HLC's physical time.
    #[test]
    fn the_age_window_uses_the_hlc_physical_time() {
        let tmp = TempDir::new().unwrap();
        let old_ms = (Utc::now() - Duration::days(PRUNE_AFTER_DAYS + 1)).timestamp_millis() as u64;
        let mut stale = line("s-old", Some(Hlc::new(old_ms, 0, dev(1))), Utc::now());
        stale.decision = Some(HarvestDecision::Skipped);
        let mut fresh = LedgerLine::touching("s-new");
        fresh.decision = Some(HarvestDecision::Skipped);
        write(tmp.path(), &[stale, fresh]);
        let map = read_harvested(tmp.path());
        assert!(!map.contains_key("s-old"));
        assert!(map.contains_key("s-new"));
    }

    /// An older binary's compaction drops `hlc` and `decided_hlc`. The fold
    /// of what it leaves equals the fold before, but for lines that tie on
    /// the millisecond across devices (declared).
    #[test]
    fn an_older_binary_dropping_the_hlc_keeps_the_fold() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        let t = (Utc::now() - Duration::days(3)).timestamp_millis() as u64;
        let mut lines = Vec::new();
        for (i, (session, decision)) in [
            ("s1", HarvestDecision::Skipped),
            ("s1", HarvestDecision::Harvested),
            ("s2", HarvestDecision::Deferred),
        ]
        .into_iter()
        .enumerate()
        {
            let mut l = line(
                session,
                Some(Hlc::new(t + i as u64 * 10, 0, dev(1))),
                Utc::now(),
            );
            l.decision = Some(decision);
            lines.push(l);
        }
        write(dir, &lines);
        let before: Vec<_> = {
            let mut v: Vec<_> = read_harvested(dir)
                .into_iter()
                .map(|(k, e)| (k, format!("{e:?}")))
                .collect();
            v.sort();
            v
        };
        let stripped: Vec<LedgerLine> = lines
            .into_iter()
            .map(|mut l| {
                l.hlc = None;
                l.decided_hlc = None;
                l
            })
            .collect();
        write(dir, &stripped);
        let mut after: Vec<_> = read_harvested(dir)
            .into_iter()
            .map(|(k, e)| (k, format!("{e:?}")))
            .collect();
        after.sort();
        assert_eq!(before, after);
    }

    /// A ledger over the size limit folds as empty, so nothing may be
    /// recorded in it, compacted out of it or moved because of it.
    #[test]
    fn a_ledger_over_the_size_limit_is_never_changed() {
        use crate::state_file::{is_too_large, link_tests::sparse};
        let tmp = TempDir::new().unwrap();
        let (root, sub) = (tmp.path().join("root"), tmp.path().join("sub"));
        let huge = |path: &Path| sparse(path, MAX_LOG_BYTES + 1);
        let untouched = |path: &Path| {
            assert_eq!(std::fs::metadata(path).unwrap().len(), MAX_LOG_BYTES + 1);
        };

        huge(&ledger_path(&root));
        assert!(read_harvested(&root).is_empty());
        let e = mark_harvested(&root, "s-1", &[], HarvestDecision::Skipped, None).unwrap_err();
        assert!(is_too_large(&e), "{e}");
        maybe_compact(&root);
        untouched(&ledger_path(&root));

        // Adoption into it: the sub-project's own ledger stays in place.
        mark_harvested(&sub, "s-2", &[], HarvestDecision::Skipped, None).unwrap();
        let before = std::fs::read(ledger_path(&sub)).unwrap();
        assert!(is_too_large(&adopt_ledger(&sub, &root).unwrap_err()));
        assert_eq!(std::fs::read(ledger_path(&sub)).unwrap(), before);
        untouched(&ledger_path(&root));

        // Adoption out of one: neither ledger changes.
        assert!(is_too_large(&adopt_ledger(&root, &sub).unwrap_err()));
        assert_eq!(std::fs::read(ledger_path(&sub)).unwrap(), before);
        untouched(&ledger_path(&root));

        // The map from before the ledger is not retired unread.
        let old = tmp.path().join("old");
        huge(&legacy_path(&old));
        assert!(read_harvested(&old).is_empty());
        untouched(&legacy_path(&old));
    }
}
