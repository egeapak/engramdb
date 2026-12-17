//! Replication types: the hybrid logical clock, device and store ids, and the
//! operation format of the per-store op log.
//!
//! These are plain data. The log itself (segments, compression, fold,
//! snapshot, compaction) is `engram_storage::oplog`; what produces ops and
//! what ships them is policy and lives above storage.
//!
//! # Wire and file format
//!
//! One op is one JSON object, one per line in a segment:
//!
//! ```json
//! {"v":1,"id":"0193b2…","hlc":"1765370000123:0004:5f2a9c1e0b7d4a33","dev":"5f2a9c1e0b7d4a33",
//!  "store":"p:0123456789abcdef","mem":"0193a1…","op":"set","field":"summary","val":"…"}
//! ```
//!
//! **Nothing a newer binary writes is dropped.** A kind this binary does not
//! know parses into [`OpBody::Unknown`] and serializes back to the same keys
//! and values; a key it does not know on a known kind is kept in
//! [`Op::extra`]. A known kind whose payload does not have the expected shape
//! is also kept as [`OpBody::Unknown`] rather than refused, because a newer
//! binary may have changed it. Only a broken header (`id`, `hlc`, `store`) is
//! an error: without those an op cannot be ordered, deduplicated or routed.

use serde::de::Error as _;
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

/// The op format version this binary writes. An op with any other `v` is
/// kept verbatim as [`OpBody::Unknown`].
pub const OP_FORMAT_VERSION: u32 = 1;

/// Op ids are UUIDv7: time-ordered, so a dedupe set over recent ops stays
/// windowed.
pub type OpId = uuid::Uuid;

/// The longest id (memory id, link target, set element, challenge id) an op
/// may carry. Generous: memory ids are 36 characters.
pub const MAX_ID_BYTES: usize = 256;

/// The deepest JSON nesting an op's values may have. A snapshot wraps each
/// value in a few more levels, and serde_json refuses input deeper than 128,
/// so an op nested near that limit would fold into a snapshot that can never
/// be read back. An op deeper than this is refused when it is parsed.
pub const MAX_VALUE_DEPTH: usize = 64;

/// The largest `physical_ms` an HLC may have: the last millisecond of the
/// year 9999. Far from overflow, so a clock that observed it can still tick.
pub const MAX_PHYSICAL_MS: u64 = 253_402_300_799_999;

// ---------------------------------------------------------------------------
// Device id
// ---------------------------------------------------------------------------

/// 8 random bytes naming one replica. Never replicated as a setting; it only
/// appears inside HLCs and ops. Printed as 16 lowercase hex digits.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct DeviceId(pub [u8; 8]);

impl DeviceId {
    /// The device of an old ledger line that has no HLC (§7.2 of the plan),
    /// and the lowest device in the tie-break.
    pub const ZERO: DeviceId = DeviceId([0; 8]);

    /// A fresh random id from a v7 UUID's low half (random bits, plus part of
    /// a counter that uuid reseeds at random).
    pub fn random() -> Self {
        let low = uuid::Uuid::now_v7().as_u128() as u64;
        DeviceId(low.to_be_bytes())
    }
}

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&crate::hex::lower_hex(&self.0))
    }
}

impl fmt::Debug for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DeviceId({self})")
    }
}

impl FromStr for DeviceId {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let bytes = s.as_bytes();
        if bytes.len() != 16 {
            return Err(format!("device id must be 16 hex digits, got {s:?}"));
        }
        let mut out = [0u8; 8];
        let (pairs, _) = bytes.as_chunks::<2>();
        for (i, &[h, l]) in pairs.iter().enumerate() {
            let hi = hex_digit(h);
            let lo = hex_digit(l);
            match (hi, lo) {
                (Some(h), Some(l)) => out[i] = (h << 4) | l,
                _ => return Err(format!("device id must be lowercase hex, got {s:?}")),
            }
        }
        Ok(DeviceId(out))
    }
}

fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

impl Serialize for DeviceId {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for DeviceId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = <std::borrow::Cow<'de, str>>::deserialize(d)?;
        s.parse().map_err(D::Error::custom)
    }
}

// ---------------------------------------------------------------------------
// Hybrid logical clock
// ---------------------------------------------------------------------------

/// A hybrid logical clock reading: wall milliseconds, a counter for events
/// inside one millisecond, and the device as the final tie-break.
///
/// Ordered as the tuple `(physical_ms, counter, device)`, so the order is
/// total across devices.
///
/// Text form: `<physical_ms>:<counter as 4 hex digits>:<device>`, for example
/// `1765370000123:0004:5f2a9c1e0b7d4a33`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Hlc {
    pub physical_ms: u64,
    pub counter: u16,
    pub device: DeviceId,
}

impl Hlc {
    pub const fn new(physical_ms: u64, counter: u16, device: DeviceId) -> Self {
        Self {
            physical_ms,
            counter,
            device,
        }
    }

    /// The smallest reading strictly after `(physical_ms, counter)` on the
    /// clock's own axis, carrying a full counter into the next millisecond.
    fn successor(physical_ms: u64, counter: u16) -> (u64, u16) {
        match counter.checked_add(1) {
            Some(c) => (physical_ms, c),
            None => (physical_ms.saturating_add(1), 0),
        }
    }

    /// A form that sorts by HLC as plain bytes and is safe in a file name on
    /// every platform (no `:`): `<physical_ms as 20 digits>-<counter>-<device>`.
    pub fn file_key(&self) -> String {
        format!(
            "{:020}-{:04x}-{}",
            self.physical_ms, self.counter, self.device
        )
    }

    /// Parse [`Hlc::file_key`].
    pub fn from_file_key(s: &str) -> Option<Self> {
        let mut parts = s.splitn(3, '-');
        let physical = parts.next()?;
        let counter = parts.next()?;
        let device = parts.next()?;
        if physical.len() != 20 || !physical.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some(Hlc {
            physical_ms: physical.parse().ok().filter(|p| *p <= MAX_PHYSICAL_MS)?,
            counter: parse_counter(counter)?,
            device: device.parse().ok()?,
        })
    }
}

fn parse_counter(s: &str) -> Option<u16> {
    if s.len() != 4 || !s.bytes().all(|b| hex_digit(b).is_some()) {
        return None;
    }
    u16::from_str_radix(s, 16).ok()
}

impl fmt::Display for Hlc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{:04x}:{}",
            self.physical_ms, self.counter, self.device
        )
    }
}

impl fmt::Debug for Hlc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Hlc({self})")
    }
}

impl FromStr for Hlc {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("HLC must be <ms>:<4 hex>:<16 hex>, got {s:?}");
        let mut parts = s.splitn(3, ':');
        let (Some(physical), Some(counter), Some(device)) =
            (parts.next(), parts.next(), parts.next())
        else {
            return Err(bad());
        };
        if physical.is_empty()
            || physical.len() > 20
            || !physical.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(bad());
        }
        let physical_ms: u64 = physical.parse().map_err(|_| bad())?;
        if physical_ms > MAX_PHYSICAL_MS {
            return Err(format!("HLC time is past the year 9999: {s:?}"));
        }
        Ok(Hlc {
            physical_ms,
            counter: parse_counter(counter).ok_or_else(bad)?,
            device: device.parse().map_err(|_| bad())?,
        })
    }
}

impl Serialize for Hlc {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Hlc {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = <std::borrow::Cow<'de, str>>::deserialize(d)?;
        s.parse().map_err(D::Error::custom)
    }
}

/// One device's clock.
///
/// - [`HlcClock::tick`] issues a reading strictly after every reading this
///   clock has issued or observed, and never behind the wall clock.
/// - [`HlcClock::observe`] takes in a reading from another device, so the
///   next local reading is after it (causality across devices).
///
/// A wall clock that goes backwards cannot make a reading go backwards: the
/// clock keeps its own maximum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HlcClock {
    device: DeviceId,
    /// `(physical_ms, counter)` of the latest reading issued or observed.
    last: (u64, u16),
}

impl HlcClock {
    pub fn new(device: DeviceId) -> Self {
        Self {
            device,
            last: (0, 0),
        }
    }

    /// A clock that resumes after `last` (read back from disk).
    pub fn resume(device: DeviceId, last: Option<Hlc>) -> Self {
        let mut clock = Self::new(device);
        if let Some(h) = last {
            clock.observe(&h);
        }
        clock
    }

    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// The latest reading issued or observed, on this device's axis.
    pub fn last(&self) -> Hlc {
        Hlc::new(self.last.0, self.last.1, self.device)
    }

    /// Issue a reading for a local event at wall time `wall_ms`.
    ///
    /// # Panics
    ///
    /// When the clock is at the end of its range ([`MAX_PHYSICAL_MS`]); use
    /// [`HlcClock::try_tick`] where a peer's reading may have put it there.
    pub fn tick(&mut self, wall_ms: u64) -> Hlc {
        self.try_tick(wall_ms)
            .expect("HLC clock is at the end of its range")
    }

    /// [`HlcClock::tick`] that answers `None` instead of issuing a reading
    /// no parser would accept (`physical_ms` past [`MAX_PHYSICAL_MS`]).
    pub fn try_tick(&mut self, wall_ms: u64) -> Option<Hlc> {
        let next = if wall_ms > self.last.0 {
            (wall_ms, 0)
        } else {
            Hlc::successor(self.last.0, self.last.1)
        };
        if next.0 > MAX_PHYSICAL_MS {
            return None;
        }
        self.last = next;
        Some(Hlc::new(next.0, next.1, self.device))
    }

    /// Take in a reading made elsewhere (or read back from the log).
    pub fn observe(&mut self, seen: &Hlc) {
        let seen = (seen.physical_ms, seen.counter);
        if seen > self.last {
            self.last = seen;
        }
    }
}

// ---------------------------------------------------------------------------
// Store key
// ---------------------------------------------------------------------------

/// Which store an op belongs to: `p:<project id>`, `g:<group id>` or
/// `global`. Validated to a short, path-safe charset, because it names
/// directories and URLs further up.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct StoreKey(String);

/// The longest store key accepted.
pub const MAX_STORE_KEY_BYTES: usize = 128;

impl StoreKey {
    pub const GLOBAL: &'static str = "global";

    pub fn project(id: &str) -> Result<Self, String> {
        format!("p:{id}").parse()
    }

    pub fn group(id: &str) -> Result<Self, String> {
        format!("g:{id}").parse()
    }

    pub fn global() -> Self {
        StoreKey(Self::GLOBAL.to_string())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for StoreKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for StoreKey {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let ok_id = |id: &str| {
            !id.is_empty()
                && id.len() <= MAX_STORE_KEY_BYTES - 2
                && id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        };
        let valid = s == Self::GLOBAL
            || s.strip_prefix("p:").is_some_and(ok_id)
            || s.strip_prefix("g:").is_some_and(ok_id);
        if valid {
            Ok(StoreKey(s.to_string()))
        } else {
            Err(format!(
                "store key must be `global`, `p:<id>` or `g:<id>` (letters, digits, `_`, `-`), got {s:?}"
            ))
        }
    }
}

impl Serialize for StoreKey {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for StoreKey {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = <std::borrow::Cow<'de, str>>::deserialize(d)?;
        s.parse().map_err(D::Error::custom)
    }
}

// ---------------------------------------------------------------------------
// Ops
// ---------------------------------------------------------------------------

/// The key of one link: target, kind and target store (`None` = same store).
/// A link's attributes (`status`, `confidence`, `note`, …) are not part of it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct LinkKey {
    pub to: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<String>,
}

/// The observed-remove sets a memory has. `successors` and
/// `loaded_by_sessions` belong to handoffs. An older binary folds an op on a
/// set it does not know by name and never removes it.
pub const OR_SETS: [&str; 4] = [
    "supersedes",
    "source_sessions",
    "successors",
    "loaded_by_sessions",
];

/// Fields that are carried by their own ops and so never by `create`/`set`.
pub const STRUCTURED_FIELDS: [&str; 7] = [
    "id",
    "links",
    "supersedes",
    "source_sessions",
    "successors",
    "loaded_by_sessions",
    "challenges",
];

/// What an op does. See §6.2 and §6.8 of the server plan for the merge rule
/// of each kind; the fold is `engram_storage::oplog::StoreState`.
#[derive(Clone, PartialEq, Debug)]
pub enum OpBody {
    /// A memory comes into existence with these field values.
    Create {
        mem: String,
        fields: Map<String, Value>,
    },
    /// One field, last writer wins. A list is one field.
    Set {
        mem: String,
        field: String,
        val: Value,
    },
    /// A link is present, with these attributes (each last writer wins).
    LinkPut {
        mem: String,
        key: LinkKey,
        attrs: Map<String, Value>,
    },
    /// A link is proposed. Counts only while the key has no put or delete.
    LinkPropose {
        mem: String,
        key: LinkKey,
        attrs: Map<String, Value>,
    },
    /// A link is absent.
    LinkDel { mem: String, key: LinkKey },
    /// An element is added to an observed-remove set. The op id is its tag.
    ElemAdd {
        mem: String,
        set: String,
        elem: String,
    },
    /// An element is removed: only the add tags this writer had seen.
    ElemDel {
        mem: String,
        set: String,
        elem: String,
        tags: Vec<OpId>,
    },
    /// A challenge is added under its content id.
    ChallengeAdd {
        mem: String,
        cid: String,
        challenge: Value,
    },
    /// The challenges this writer had seen are cleared.
    ChallengeClear { mem: String, cids: Vec<String> },
    /// A permanent tombstone.
    Delete { mem: String },
    /// One patch of a non-memory record (§7): a harvest ledger entry, a
    /// conversation summary, a transcript copy, a registry fact. `ns` is
    /// the op name (one of [`RECORD_KINDS`]), `key` the record (a session
    /// id, a registry key). Each field is last writer wins by `at`, the
    /// record's own clock reading (a ledger line's `hlc`), not the op's;
    /// `remove` clears every field at or before `at`.
    Record {
        ns: String,
        key: String,
        at: Hlc,
        fields: Map<String, Value>,
        remove: bool,
    },
    /// A batch of telemetry rows (§7.2): `usage` events or `hook_stats`
    /// calls, each row a JSON object with a unique `id`. Stored in the
    /// telemetry family, never folded; a receiver inserts the rows into
    /// its own tables by `id`, so a duplicate adds nothing.
    Events {
        ns: String,
        events: Vec<Map<String, Value>>,
    },
    /// A kind (or format version) this binary does not know: every key but
    /// the header, kept verbatim, including `op` itself when present.
    Unknown { fields: Map<String, Value> },
}

/// Which segment family an op is stored in (§6.3).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
pub enum Family {
    /// Memory ops, and every other kind that folds into the store state.
    Memory,
    /// Usage events and hook stats: never folded, deleted after the window.
    Telemetry,
}

impl Family {
    pub const ALL: [Family; 2] = [Family::Memory, Family::Telemetry];

    pub fn as_str(self) -> &'static str {
        match self {
            Family::Memory => "memory",
            Family::Telemetry => "telemetry",
        }
    }
}

/// Op kinds of [`OpBody::Record`]: replicated records that are not
/// memories, folded per key and field (§7).
pub const RECORD_KINDS: [&str; 4] = ["ledger", "summary", "transcript", "registry"];

/// Op kinds of [`OpBody::Events`]. They go to the telemetry family, by
/// name, so even a malformed one stays out of the memory fold.
pub const TELEMETRY_KINDS: [&str; 2] = ["usage", "hook_stats"];

impl OpBody {
    /// The `op` name written to the wire.
    pub fn kind(&self) -> &str {
        match self {
            OpBody::Create { .. } => "create",
            OpBody::Set { .. } => "set",
            OpBody::LinkPut { .. } => "link_put",
            OpBody::LinkPropose { .. } => "link_propose",
            OpBody::LinkDel { .. } => "link_del",
            OpBody::ElemAdd { .. } => "elem_add",
            OpBody::ElemDel { .. } => "elem_del",
            OpBody::ChallengeAdd { .. } => "challenge_add",
            OpBody::ChallengeClear { .. } => "challenge_clear",
            OpBody::Delete { .. } => "delete",
            OpBody::Record { ns, .. } | OpBody::Events { ns, .. } => ns,
            OpBody::Unknown { fields } => fields.get("op").and_then(Value::as_str).unwrap_or(""),
        }
    }

    /// The memory the op is about, for every known memory kind.
    pub fn mem(&self) -> Option<&str> {
        match self {
            OpBody::Create { mem, .. }
            | OpBody::Set { mem, .. }
            | OpBody::LinkPut { mem, .. }
            | OpBody::LinkPropose { mem, .. }
            | OpBody::LinkDel { mem, .. }
            | OpBody::ElemAdd { mem, .. }
            | OpBody::ElemDel { mem, .. }
            | OpBody::ChallengeAdd { mem, .. }
            | OpBody::ChallengeClear { mem, .. }
            | OpBody::Delete { mem } => Some(mem),
            OpBody::Record { .. } | OpBody::Events { .. } | OpBody::Unknown { .. } => None,
        }
    }

    pub fn family(&self) -> Family {
        if TELEMETRY_KINDS.contains(&self.kind()) {
            Family::Telemetry
        } else {
            Family::Memory
        }
    }

    /// Checks an op received from another replica before it is kept
    /// ([`Op::validate_received`]). Lenient where a newer binary may add
    /// something (an unknown kind, set, record or telemetry name, a
    /// structured field in a `create`), strict where the op reaches the file
    /// system or grows state without bound: the memory id must be
    /// [`is_portable_memory_id`], and every id, name and key must be
    /// 1..=[`MAX_ID_BYTES`] bytes with no control character.
    pub fn validate_received(&self) -> Result<(), String> {
        if let Some(mem) = self.mem() {
            memory_id_ok(mem)?;
        }
        let keys = |what: &str, m: &Map<String, Value>| m.keys().try_for_each(|k| bounded(what, k));
        match self {
            OpBody::Create { fields, .. } => keys("field name", fields),
            OpBody::Set { field, .. } => bounded("field name", field),
            OpBody::LinkPut { key, attrs, .. } | OpBody::LinkPropose { key, attrs, .. } => {
                link_key_ok(key)?;
                keys("link attribute", attrs)
            }
            OpBody::LinkDel { key, .. } => link_key_ok(key),
            OpBody::ElemAdd { set, elem, .. } | OpBody::ElemDel { set, elem, .. } => {
                bounded("set name", set)?;
                bounded("set element", elem)
            }
            OpBody::ChallengeAdd { cid, .. } => bounded("challenge id", cid),
            OpBody::ChallengeClear { cids, .. } => {
                cids.iter().try_for_each(|c| bounded("challenge id", c))
            }
            OpBody::Delete { .. } => Ok(()),
            OpBody::Record {
                ns, key, fields, ..
            } => {
                bounded("record kind", ns)?;
                bounded("record key", key)?;
                keys("record field", fields)
            }
            OpBody::Events { ns, events } => {
                bounded("telemetry kind", ns)?;
                events.iter().try_for_each(|e| {
                    keys("row key", e)?;
                    match e.get("id") {
                        Some(Value::String(s)) => bounded("row id", s),
                        _ => Ok(()),
                    }
                })
            }
            OpBody::Unknown { fields } => {
                keys("key", fields)?;
                if let Some(Value::String(op)) = fields.get("op") {
                    bounded("op kind", op)?;
                }
                // A newer kind about a memory is still about a file name.
                if let Some(Value::String(mem)) = fields.get("mem") {
                    memory_id_ok(mem)?;
                }
                Ok(())
            }
        }
    }

    /// Checks a locally produced op before it is written. Ops received from
    /// another replica are checked by [`Self::validate_received`] instead,
    /// which is more lenient about kinds, sets and structured fields (a
    /// newer binary may add them) but stricter about the memory id: it must
    /// be portable ([`is_portable_memory_id`]), where a local id need only
    /// name a file here ([`is_path_safe_id`]). A local op whose id is not
    /// portable (a memory named `con` on Linux) is refused by the server
    /// and dropped by the device with a warning: that memory stays local.
    pub fn validate(&self) -> Result<(), String> {
        let id = |what: &str, s: &str| {
            if s.is_empty() || s.len() > MAX_ID_BYTES || s.chars().any(char::is_control) {
                Err(format!(
                    "{what} must be 1..={MAX_ID_BYTES} bytes with no control characters"
                ))
            } else {
                Ok(())
            }
        };
        let field_ok = |f: &str| {
            id("field name", f)?;
            if STRUCTURED_FIELDS.contains(&f) {
                Err(format!(
                    "field {f:?} is carried by its own ops, not create/set"
                ))
            } else {
                Ok(())
            }
        };
        if let Some(mem) = self.mem() {
            local_memory_id_ok(mem)?;
        }
        match self {
            OpBody::Create { fields, .. } => fields.keys().try_for_each(|f| field_ok(f)),
            OpBody::Set { field, .. } => field_ok(field),
            OpBody::LinkPut { key, .. }
            | OpBody::LinkPropose { key, .. }
            | OpBody::LinkDel { key, .. } => {
                id("link target", &key.to)?;
                id("link kind", &key.kind)?;
                key.store.as_deref().map_or(Ok(()), |s| id("link store", s))
            }
            OpBody::ElemAdd { set, elem, .. } | OpBody::ElemDel { set, elem, .. } => {
                if !OR_SETS.contains(&set.as_str()) {
                    return Err(format!("unknown set {set:?}"));
                }
                id("set element", elem)
            }
            OpBody::ChallengeAdd { cid, .. } => id("challenge id", cid),
            OpBody::ChallengeClear { cids, .. } => {
                cids.iter().try_for_each(|c| id("challenge id", c))
            }
            OpBody::Delete { .. } => Ok(()),
            OpBody::Record {
                ns, key, fields, ..
            } => {
                if !RECORD_KINDS.contains(&ns.as_str()) {
                    return Err(format!("unknown record kind {ns:?}"));
                }
                id("record key", key)?;
                fields.keys().try_for_each(|f| id("record field", f))
            }
            OpBody::Events { ns, events } => {
                if !TELEMETRY_KINDS.contains(&ns.as_str()) {
                    return Err(format!("unknown telemetry kind {ns:?}"));
                }
                if events.is_empty() {
                    return Err("a telemetry op needs at least one row".to_string());
                }
                events.iter().try_for_each(|e| match e.get("id") {
                    Some(Value::String(s)) => id("row id", s),
                    _ => Err("every telemetry row needs a string id".to_string()),
                })
            }
            OpBody::Unknown { .. } => Err("a local op must have a known kind".to_string()),
        }
    }
}

/// Whether a memory id can name a file in a memories directory **on this
/// system**: not empty, no `/` or `\\`, no `..`, no control character, and
/// on Windows none of [`is_portable_memory_id`]'s Windows rules either. The
/// same rule the memory-file parsers apply (`validate_id_shape`), plus what
/// Windows cannot name. Local writes and the local op check use it, so a
/// memory a user already has on Linux (`con`) can still be edited there.
pub fn is_path_safe_id(id: &str) -> bool {
    let basic = !(id.is_empty()
        || id.contains('/')
        || id.contains('\\')
        || id.contains("..")
        || id.chars().any(char::is_control));
    basic && (!cfg!(windows) || windows_can_name(id))
}

/// Whether a memory id can name a file on **every** platform: what
/// [`is_path_safe_id`] asks on any system, plus no `:`, no Windows reserved
/// device name (`CON`, `PRN`, `AUX`, `NUL`, `COM1`-`COM9`, `LPT1`-`LPT9`,
/// any case, also before a first `.`), and no trailing `.` or space. A
/// received op's memory id becomes a file name on every replica that applies
/// it, so received ops are held to this ([`Op::validate_received`]).
pub fn is_portable_memory_id(id: &str) -> bool {
    !(id.is_empty()
        || id.contains('/')
        || id.contains('\\')
        || id.contains("..")
        || id.chars().any(char::is_control))
        && windows_can_name(id)
}

fn windows_can_name(id: &str) -> bool {
    if id.contains(':') || id.ends_with('.') || id.ends_with(' ') {
        return false;
    }
    let base = id.split('.').next().unwrap_or(id).trim_end();
    let upper = base.to_ascii_uppercase();
    let reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.len() == 4
            && matches!(upper.as_bytes()[3], b'1'..=b'9'));
    !reserved
}

/// 1..=[`MAX_ID_BYTES`] bytes with no control character.
fn bounded(what: &str, s: &str) -> Result<(), String> {
    if s.is_empty() || s.len() > MAX_ID_BYTES || s.chars().any(char::is_control) {
        Err(format!(
            "{what} must be 1..={MAX_ID_BYTES} bytes with no control characters"
        ))
    } else {
        Ok(())
    }
}

/// A received op's memory id: bounded and portable.
fn memory_id_ok(mem: &str) -> Result<(), String> {
    bounded("memory id", mem)?;
    if is_portable_memory_id(mem) {
        Ok(())
    } else {
        Err(format!(
            "memory id {mem:?} cannot name a file on every system (a path separator, `..`, \
             a drive prefix, a Windows device name or a trailing dot or space)"
        ))
    }
}

/// A local op's memory id: bounded, and a file name here.
fn local_memory_id_ok(mem: &str) -> Result<(), String> {
    bounded("memory id", mem)?;
    if is_path_safe_id(mem) {
        Ok(())
    } else {
        Err(format!(
            "memory id {mem:?} cannot name a file (a path separator or `..`)"
        ))
    }
}

fn link_key_ok(key: &LinkKey) -> Result<(), String> {
    bounded("link target", &key.to)?;
    bounded("link kind", &key.kind)?;
    key.store
        .as_deref()
        .map_or(Ok(()), |s| bounded("link store", s))
}

/// One operation in a store's log.
#[derive(Clone, PartialEq, Debug)]
pub struct Op {
    /// Format version of the op (`v`). Only [`OP_FORMAT_VERSION`] is parsed
    /// into a known body.
    pub v: u32,
    pub id: OpId,
    /// When, and on which device (`dev` on the wire is `hlc.device`).
    pub hlc: Hlc,
    pub store: StoreKey,
    pub body: OpBody,
    /// Keys a newer binary added to a known kind, kept verbatim.
    pub extra: Map<String, Value>,
}

impl Op {
    /// Checks an op received from another replica (a push, a pull) before
    /// it is appended or folded: [`OpBody::validate_received`], and every
    /// key a newer binary added is bounded too. A replica refuses (a server)
    /// or skips (a device) an op that fails.
    pub fn validate_received(&self) -> Result<(), String> {
        self.extra.keys().try_for_each(|k| bounded("key", k))?;
        self.body.validate_received()
    }

    /// A new op stamped with a fresh UUIDv7 id.
    pub fn new(hlc: Hlc, store: StoreKey, body: OpBody) -> Self {
        Op {
            v: OP_FORMAT_VERSION,
            id: uuid::Uuid::now_v7(),
            hlc,
            store,
            body,
            extra: Map::new(),
        }
    }

    pub fn device(&self) -> DeviceId {
        self.hlc.device
    }

    pub fn family(&self) -> Family {
        self.body.family()
    }
}

const HEADER_KEYS: [&str; 5] = ["v", "id", "hlc", "dev", "store"];

impl Serialize for Op {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(None)?;
        m.serialize_entry("v", &self.v)?;
        m.serialize_entry("id", &self.id)?;
        m.serialize_entry("hlc", &self.hlc)?;
        m.serialize_entry("dev", &self.hlc.device)?;
        m.serialize_entry("store", &self.store)?;
        if let OpBody::Unknown { fields } = &self.body {
            // `extra` is empty on a parsed unknown op (every key is in
            // `fields`); written too so an op built in code loses nothing.
            for (k, v) in fields.iter().chain(&self.extra) {
                m.serialize_entry(k, v)?;
            }
        } else {
            if let Some(mem) = self.body.mem() {
                m.serialize_entry("mem", mem)?;
            }
            m.serialize_entry("op", self.body.kind())?;
            match &self.body {
                OpBody::Create { fields, .. } => m.serialize_entry("fields", fields)?,
                OpBody::Set { field, val, .. } => {
                    m.serialize_entry("field", field)?;
                    m.serialize_entry("val", val)?;
                }
                OpBody::LinkPut { key, attrs, .. } | OpBody::LinkPropose { key, attrs, .. } => {
                    m.serialize_entry("key", key)?;
                    m.serialize_entry("attrs", attrs)?;
                }
                OpBody::LinkDel { key, .. } => m.serialize_entry("key", key)?,
                OpBody::ElemAdd { set, elem, .. } => {
                    m.serialize_entry("set", set)?;
                    m.serialize_entry("elem", elem)?;
                }
                OpBody::ElemDel {
                    set, elem, tags, ..
                } => {
                    m.serialize_entry("set", set)?;
                    m.serialize_entry("elem", elem)?;
                    m.serialize_entry("tags", tags)?;
                }
                OpBody::ChallengeAdd { cid, challenge, .. } => {
                    m.serialize_entry("cid", cid)?;
                    m.serialize_entry("challenge", challenge)?;
                }
                OpBody::ChallengeClear { cids, .. } => m.serialize_entry("cids", cids)?,
                OpBody::Record {
                    key,
                    at,
                    fields,
                    remove,
                    ..
                } => {
                    m.serialize_entry("key", key)?;
                    m.serialize_entry("at", at)?;
                    m.serialize_entry("fields", fields)?;
                    if *remove {
                        m.serialize_entry("remove", &true)?;
                    }
                }
                OpBody::Events { events, .. } => m.serialize_entry("events", events)?,
                OpBody::Delete { .. } | OpBody::Unknown { .. } => {}
            }
            for (k, v) in &self.extra {
                m.serialize_entry(k, v)?;
            }
        }
        m.end()
    }
}

impl<'de> Deserialize<'de> for Op {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let mut map = Map::<String, Value>::deserialize(d)?;
        if map.values().any(|v| depth(v) > MAX_VALUE_DEPTH) {
            return Err(D::Error::custom(format!(
                "op values are nested deeper than {MAX_VALUE_DEPTH} levels"
            )));
        }
        let mut take = |k: &str| map.remove(k);
        let v = match take("v") {
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| D::Error::custom("op `v` must be a small unsigned integer"))?,
            None => return Err(D::Error::custom("op has no `v`")),
        };
        let id: OpId =
            serde_json::from_value(take("id").ok_or_else(|| D::Error::custom("op has no `id`"))?)
                .map_err(D::Error::custom)?;
        let hlc: Hlc =
            serde_json::from_value(take("hlc").ok_or_else(|| D::Error::custom("op has no `hlc`"))?)
                .map_err(D::Error::custom)?;
        if let Some(dev) = take("dev") {
            let dev: DeviceId = serde_json::from_value(dev).map_err(D::Error::custom)?;
            if dev != hlc.device {
                return Err(D::Error::custom("op `dev` differs from its HLC's device"));
            }
        }
        let store: StoreKey = serde_json::from_value(
            take("store").ok_or_else(|| D::Error::custom("op has no `store`"))?,
        )
        .map_err(D::Error::custom)?;
        debug_assert!(HEADER_KEYS.iter().all(|k| !map.contains_key(*k)));
        let (body, extra) = if v == OP_FORMAT_VERSION {
            parse_body(map)
        } else {
            (OpBody::Unknown { fields: map }, Map::new())
        };
        Ok(Op {
            v,
            id,
            hlc,
            store,
            body,
            extra,
        })
    }
}

/// Nesting depth of a JSON value: a scalar is 0, `[]` is 1, `[[]]` is 2. Iterative, so a deep
/// value cannot overflow the stack here.
fn depth(v: &Value) -> usize {
    let mut max = 0;
    let mut stack = vec![(v, 0usize)];
    while let Some((v, d)) = stack.pop() {
        match v {
            Value::Array(a) => {
                max = max.max(d + 1);
                stack.extend(a.iter().map(|x| (x, d + 1)));
            }
            Value::Object(m) => {
                max = max.max(d + 1);
                stack.extend(m.values().map(|x| (x, d + 1)));
            }
            _ => {}
        }
    }
    max
}

/// Parse a known body out of `map`; anything off-shape becomes `Unknown`
/// holding the untouched map.
fn parse_body(map: Map<String, Value>) -> (OpBody, Map<String, Value>) {
    let original = map.clone();
    match try_parse_body(map) {
        Some((body, extra)) => (body, extra),
        None => (OpBody::Unknown { fields: original }, Map::new()),
    }
}

fn try_parse_body(mut map: Map<String, Value>) -> Option<(OpBody, Map<String, Value>)> {
    fn string(v: Value) -> Option<String> {
        match v {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
    fn object(v: Value) -> Option<Map<String, Value>> {
        match v {
            Value::Object(m) => Some(m),
            _ => None,
        }
    }
    let kind = string(map.remove("op")?)?;
    if RECORD_KINDS.contains(&kind.as_str()) {
        let key = string(map.remove("key")?)?;
        let at: Hlc = serde_json::from_value(map.remove("at")?).ok()?;
        let fields = object(map.remove("fields")?)?;
        let remove = match map.remove("remove") {
            None => false,
            Some(Value::Bool(b)) => b,
            Some(_) => return None,
        };
        return Some((
            OpBody::Record {
                ns: kind,
                key,
                at,
                fields,
                remove,
            },
            map,
        ));
    }
    if TELEMETRY_KINDS.contains(&kind.as_str()) {
        let Value::Array(rows) = map.remove("events")? else {
            return None;
        };
        let events = rows.into_iter().map(object).collect::<Option<Vec<_>>>()?;
        return Some((OpBody::Events { ns: kind, events }, map));
    }
    let mem = string(map.remove("mem")?)?;
    let mut take = |k: &str| map.remove(k);
    let body = match kind.as_str() {
        "create" => OpBody::Create {
            mem,
            fields: object(take("fields")?)?,
        },
        "set" => OpBody::Set {
            mem,
            field: string(take("field")?)?,
            val: take("val")?,
        },
        "link_put" | "link_propose" => {
            let key: LinkKey = serde_json::from_value(take("key")?).ok()?;
            let attrs = object(take("attrs")?)?;
            if kind == "link_put" {
                OpBody::LinkPut { mem, key, attrs }
            } else {
                OpBody::LinkPropose { mem, key, attrs }
            }
        }
        "link_del" => OpBody::LinkDel {
            mem,
            key: serde_json::from_value(take("key")?).ok()?,
        },
        "elem_add" => OpBody::ElemAdd {
            mem,
            set: string(take("set")?)?,
            elem: string(take("elem")?)?,
        },
        "elem_del" => OpBody::ElemDel {
            mem,
            set: string(take("set")?)?,
            elem: string(take("elem")?)?,
            tags: serde_json::from_value(take("tags")?).ok()?,
        },
        "challenge_add" => OpBody::ChallengeAdd {
            mem,
            cid: string(take("cid")?)?,
            challenge: take("challenge")?,
        },
        "challenge_clear" => OpBody::ChallengeClear {
            mem,
            cids: serde_json::from_value(take("cids")?).ok()?,
        },
        "delete" => OpBody::Delete { mem },
        _ => return None,
    };
    Some((body, map))
}

/// A total order on JSON values that does not depend on how a map stores
/// its keys (serde_json's `preserve_order` feature changes that). Used only
/// to break a tie between two different values written at the same HLC, so
/// the winner is the same on every replica and every build.
pub fn cmp_values(a: &Value, b: &Value) -> Ordering {
    fn rank(v: &Value) -> u8 {
        match v {
            Value::Null => 0,
            Value::Bool(_) => 1,
            Value::Number(_) => 2,
            Value::String(_) => 3,
            Value::Array(_) => 4,
            Value::Object(_) => 5,
        }
    }
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        (Value::Number(x), Value::Number(y)) => {
            // Compare the exact text: two numbers that are equal as f64 but
            // written differently still order the same way everywhere.
            let (fx, fy) = (x.as_f64(), y.as_f64());
            match (fx, fy) {
                (Some(fx), Some(fy)) if fx != fy => fx.total_cmp(&fy),
                _ => x.to_string().cmp(&y.to_string()),
            }
        }
        (Value::String(x), Value::String(y)) => x.cmp(y),
        (Value::Array(x), Value::Array(y)) => {
            for (p, q) in x.iter().zip(y) {
                let o = cmp_values(p, q);
                if o != Ordering::Equal {
                    return o;
                }
            }
            x.len().cmp(&y.len())
        }
        (Value::Object(x), Value::Object(y)) => {
            let mut xk: Vec<&String> = x.keys().collect();
            let mut yk: Vec<&String> = y.keys().collect();
            xk.sort_unstable();
            yk.sort_unstable();
            for (p, q) in xk.iter().zip(&yk) {
                let o = p.cmp(q).then_with(|| cmp_values(&x[*p], &y[*q]));
                if o != Ordering::Equal {
                    return o;
                }
            }
            xk.len().cmp(&yk.len())
        }
        _ => rank(a).cmp(&rank(b)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn dev(n: u8) -> DeviceId {
        DeviceId([n; 8])
    }

    #[test]
    fn hlc_text_round_trips_and_orders() {
        let a = Hlc::new(1_765_370_000_123, 4, dev(0x5f));
        assert_eq!(a.to_string(), "1765370000123:0004:5f5f5f5f5f5f5f5f");
        assert_eq!(a.to_string().parse::<Hlc>().unwrap(), a);
        assert_eq!(Hlc::from_file_key(&a.file_key()), Some(a));
        let b = Hlc::new(1_765_370_000_123, 5, dev(0));
        let c = Hlc::new(1_765_370_000_124, 0, dev(0));
        assert!(a < b && b < c);
        assert!(a.file_key() < b.file_key() && b.file_key() < c.file_key());
        assert!(Hlc::new(1, 0, dev(1)) > Hlc::new(1, 0, dev(0)));
        for bad in [
            "",
            "1:0:0",
            "x:0000:0000000000000000",
            "1:00000:0000000000000000",
            "1:0000:00",
        ] {
            assert!(bad.parse::<Hlc>().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn clock_is_monotonic_against_a_backwards_wall_clock() {
        let mut c = HlcClock::new(dev(1));
        let a = c.tick(1000);
        let b = c.tick(900);
        let d = c.tick(1000);
        assert!(a < b && b < d);
        assert_eq!(c.tick(2000), Hlc::new(2000, 0, dev(1)));
    }

    #[test]
    fn clock_follows_observed_readings() {
        let mut c = HlcClock::new(dev(1));
        c.tick(1000);
        let remote = Hlc::new(5000, 7, dev(2));
        c.observe(&remote);
        let next = c.tick(1001);
        assert!(next > remote);
        assert_eq!(next, Hlc::new(5000, 8, dev(1)));
    }

    #[test]
    fn counter_overflow_carries_into_the_next_millisecond() {
        let mut c = HlcClock::resume(dev(1), Some(Hlc::new(10, u16::MAX, dev(1))));
        assert_eq!(c.tick(5), Hlc::new(11, 0, dev(1)));
    }

    #[test]
    fn the_clock_refuses_to_pass_the_end_of_its_range() {
        let mut c = HlcClock::resume(dev(1), Some(Hlc::new(MAX_PHYSICAL_MS, u16::MAX, dev(2))));
        assert_eq!(c.try_tick(0), None);
        assert_eq!(c.last(), Hlc::new(MAX_PHYSICAL_MS, u16::MAX, dev(1)));
    }

    #[test]
    fn store_keys_are_validated() {
        assert!(StoreKey::project("0123456789abcdef").is_ok());
        assert!(StoreKey::group("__g_abc").is_ok());
        assert_eq!(StoreKey::global().as_str(), "global");
        for bad in ["", "p:", "p:../x", "x:abc", "p:a b", "globalx"] {
            assert!(bad.parse::<StoreKey>().is_err(), "{bad:?}");
        }
    }

    fn sample(body: OpBody) -> Op {
        Op::new(
            Hlc::new(1_765_370_000_123, 2, dev(0xab)),
            StoreKey::project("0123456789abcdef").unwrap(),
            body,
        )
    }

    #[test]
    fn every_known_kind_round_trips() {
        let key = LinkKey {
            to: "m2".into(),
            kind: "supports".into(),
            store: None,
        };
        let bodies = vec![
            OpBody::Create {
                mem: "m1".into(),
                fields: json!({"summary": "s", "tags": ["a"]})
                    .as_object()
                    .unwrap()
                    .clone(),
            },
            OpBody::Set {
                mem: "m1".into(),
                field: "summary".into(),
                val: json!("x"),
            },
            OpBody::LinkPut {
                mem: "m1".into(),
                key: key.clone(),
                attrs: json!({"status": "confirmed"}).as_object().unwrap().clone(),
            },
            OpBody::LinkPropose {
                mem: "m1".into(),
                key: key.clone(),
                attrs: Map::new(),
            },
            OpBody::LinkDel {
                mem: "m1".into(),
                key,
            },
            OpBody::ElemAdd {
                mem: "m1".into(),
                set: "supersedes".into(),
                elem: "m0".into(),
            },
            OpBody::ElemDel {
                mem: "m1".into(),
                set: "supersedes".into(),
                elem: "m0".into(),
                tags: vec![uuid::Uuid::now_v7()],
            },
            OpBody::ChallengeAdd {
                mem: "m1".into(),
                cid: "c1".into(),
                challenge: json!({"evidence": "e"}),
            },
            OpBody::ChallengeClear {
                mem: "m1".into(),
                cids: vec!["c1".into()],
            },
            OpBody::Delete { mem: "m1".into() },
            OpBody::Record {
                ns: "ledger".into(),
                key: "session-1".into(),
                at: Hlc::new(1_765_370_000_000, 2, dev(3)),
                fields: json!({"decision": "skipped", "note": null})
                    .as_object()
                    .unwrap()
                    .clone(),
                remove: false,
            },
            OpBody::Record {
                ns: "summary".into(),
                key: "session-1".into(),
                at: Hlc::new(1_765_370_000_000, 0, dev(3)),
                fields: Map::new(),
                remove: true,
            },
            OpBody::Events {
                ns: "usage".into(),
                events: vec![json!({"id": "e1", "kind": "fetched"})
                    .as_object()
                    .unwrap()
                    .clone()],
            },
            OpBody::Events {
                ns: "hook_stats".into(),
                events: vec![json!({"id": "h1", "hook": "pre-tool-use", "ms": 1.5})
                    .as_object()
                    .unwrap()
                    .clone()],
            },
        ];
        for body in bodies {
            body.validate().unwrap();
            let op = sample(body);
            let line = serde_json::to_string(&op).unwrap();
            let back: Op = serde_json::from_str(&line).unwrap();
            assert_eq!(back, op, "{line}");
            assert!(!matches!(back.body, OpBody::Unknown { .. }), "{line}");
            assert_eq!(serde_json::to_string(&back).unwrap(), line);
        }
    }

    #[test]
    fn unknown_kinds_and_keys_are_kept_verbatim() {
        let line = r#"{"v":1,"id":"0193b2a0-0000-7000-8000-000000000001","hlc":"5:0000:0000000000000001","dev":"0000000000000001","store":"global","mem":"m","op":"teleport","to":"mars"}"#;
        let op: Op = serde_json::from_str(line).unwrap();
        assert!(matches!(op.body, OpBody::Unknown { .. }));
        assert_eq!(op.body.kind(), "teleport");
        let again: Value = serde_json::from_str(&serde_json::to_string(&op).unwrap()).unwrap();
        assert_eq!(again, serde_json::from_str::<Value>(line).unwrap());

        // A known kind with an extra key keeps the key.
        let line = r#"{"v":1,"id":"0193b2a0-0000-7000-8000-000000000002","hlc":"5:0000:0000000000000001","dev":"0000000000000001","store":"global","mem":"m","op":"set","field":"f","val":1,"why":"newer"}"#;
        let op: Op = serde_json::from_str(line).unwrap();
        assert!(matches!(op.body, OpBody::Set { .. }));
        assert_eq!(op.extra.get("why"), Some(&json!("newer")));
        let again: Value = serde_json::from_str(&serde_json::to_string(&op).unwrap()).unwrap();
        assert_eq!(again, serde_json::from_str::<Value>(line).unwrap());

        // A newer format version is kept whole.
        let line = r#"{"v":2,"id":"0193b2a0-0000-7000-8000-000000000003","hlc":"5:0000:0000000000000001","store":"global","op":"set","whatever":[1]}"#;
        let op: Op = serde_json::from_str(line).unwrap();
        assert!(matches!(op.body, OpBody::Unknown { .. }));
        assert_eq!(op.body.family(), Family::Memory);

        // An off-shape known kind is kept, not refused.
        let line = r#"{"v":1,"id":"0193b2a0-0000-7000-8000-000000000004","hlc":"5:0000:0000000000000001","store":"global","mem":"m","op":"set","field":3}"#;
        let op: Op = serde_json::from_str(line).unwrap();
        assert!(matches!(op.body, OpBody::Unknown { .. }));
    }

    #[test]
    fn a_broken_header_is_an_error() {
        for line in [
            r#"{"id":"0193b2a0-0000-7000-8000-000000000001","hlc":"5:0000:0000000000000001","store":"global"}"#,
            r#"{"v":1,"hlc":"5:0000:0000000000000001","store":"global"}"#,
            r#"{"v":1,"id":"0193b2a0-0000-7000-8000-000000000001","hlc":"5","store":"global"}"#,
            r#"{"v":1,"id":"0193b2a0-0000-7000-8000-000000000001","hlc":"5:0000:0000000000000001","store":"../x"}"#,
            r#"{"v":1,"id":"0193b2a0-0000-7000-8000-000000000001","hlc":"5:0000:0000000000000001","dev":"0000000000000002","store":"global"}"#,
        ] {
            assert!(serde_json::from_str::<Op>(line).is_err(), "{line}");
        }
    }

    #[test]
    fn deep_values_and_far_future_clocks_are_refused() {
        let nested = |n: usize| "[".repeat(n) + &"]".repeat(n);
        let line = |val: &str| {
            format!(
                r#"{{"v":1,"id":"0193b2a0-0000-7000-8000-000000000001","hlc":"5:0000:0000000000000001","store":"global","mem":"m","op":"set","field":"f","val":{val}}}"#
            )
        };
        assert!(serde_json::from_str::<Op>(&line(&nested(MAX_VALUE_DEPTH))).is_ok());
        assert!(serde_json::from_str::<Op>(&line(&nested(MAX_VALUE_DEPTH + 1))).is_err());
        assert!(format!("{MAX_PHYSICAL_MS}:0000:0000000000000001")
            .parse::<Hlc>()
            .is_ok());
        assert!(format!("{}:0000:0000000000000001", MAX_PHYSICAL_MS + 1)
            .parse::<Hlc>()
            .is_err());
    }

    #[test]
    fn telemetry_kinds_route_to_their_family() {
        let line = r#"{"v":1,"id":"0193b2a0-0000-7000-8000-000000000001","hlc":"5:0000:0000000000000001","store":"global","op":"usage","events":[]}"#;
        let op: Op = serde_json::from_str(line).unwrap();
        assert_eq!(op.family(), Family::Telemetry);
    }

    #[test]
    fn validate_refuses_structured_fields_and_bad_ids() {
        let set = |field: &str| OpBody::Set {
            mem: "m".into(),
            field: field.into(),
            val: Value::Null,
        };
        assert!(set("summary").validate().is_ok());
        assert!(set("links").validate().is_err());
        assert!(set("").validate().is_err());
        assert!(OpBody::Delete { mem: "a\nb".into() }.validate().is_err());
        assert!(OpBody::ElemAdd {
            mem: "m".into(),
            set: "tags".into(),
            elem: "x".into()
        }
        .validate()
        .is_err());
    }

    #[test]
    fn received_ops_with_a_path_hostile_or_unbounded_id_are_refused() {
        let line = |mem: &str| {
            format!(
                r#"{{"v":1,"id":"0193b2a0-0000-7000-8000-000000000001","hlc":"5:0000:0000000000000001","store":"global","op":"create","mem":{},"fields":{{}}}}"#,
                Value::String(mem.into())
            )
        };
        let parse = |mem: &str| serde_json::from_str::<Op>(&line(mem)).unwrap();
        assert!(parse("0193b2a0-0000-7000-8000-00000000abcd")
            .validate_received()
            .is_ok());
        assert!(parse("auth-decision").validate_received().is_ok());
        for bad in [
            "../../../.claude/CLAUDE",
            "/home/u/.claude/CLAUDE",
            "a\\b",
            "..",
            "",
            "a\u{1b}b",
        ] {
            let op = parse(bad);
            assert!(op.validate_received().is_err(), "{bad:?}");
            assert!(op.body.validate().is_err(), "{bad:?} local");
        }
        // Not portable: refused on receipt on every platform.
        for bad in [
            "con", "NUL", "aux.x", "com1", "Lpt9", "a:b", "trail.", "trail ",
        ] {
            assert!(parse(bad).validate_received().is_err(), "{bad:?}");
            assert!(!is_portable_memory_id(bad), "{bad:?}");
        }
        for ok in ["console", "com0", "lpt10", "nullable", "auxiliary"] {
            assert!(parse(ok).validate_received().is_ok(), "{ok:?}");
        }
        assert!(parse(&"x".repeat(MAX_ID_BYTES + 1))
            .validate_received()
            .is_err());
        // A field name, a link target, a record key: bounded too.
        let long = "f".repeat(MAX_ID_BYTES + 1);
        let mut fields = Map::new();
        fields.insert(long.clone(), Value::Null);
        assert!(OpBody::Create {
            mem: "m".into(),
            fields
        }
        .validate_received()
        .is_err());
        assert!(OpBody::LinkDel {
            mem: "m".into(),
            key: LinkKey {
                to: long.clone(),
                kind: "supports".into(),
                store: None
            }
        }
        .validate_received()
        .is_err());
        // A newer binary's kind is still accepted, unless its memory id is
        // hostile.
        let mut unknown = Map::new();
        unknown.insert("op".into(), json!("future_kind"));
        unknown.insert("mem".into(), json!("ok-id"));
        assert!(OpBody::Unknown {
            fields: unknown.clone()
        }
        .validate_received()
        .is_ok());
        unknown.insert("mem".into(), json!("../x"));
        assert!(OpBody::Unknown { fields: unknown }
            .validate_received()
            .is_err());
        // Unknown sets and record kinds stay lenient on receipt.
        assert!(OpBody::ElemAdd {
            mem: "m".into(),
            set: "future_set".into(),
            elem: "x".into()
        }
        .validate_received()
        .is_ok());
    }

    #[test]
    fn value_order_ignores_key_order() {
        let a: Value = serde_json::from_str(r#"{"a":1,"b":2}"#).unwrap();
        let b: Value = serde_json::from_str(r#"{"b":2,"a":1}"#).unwrap();
        assert_eq!(cmp_values(&a, &b), Ordering::Equal);
        assert_eq!(cmp_values(&json!(1), &json!("1")), Ordering::Less);
        assert_eq!(cmp_values(&json!([1, 2]), &json!([1, 3])), Ordering::Less);
    }
}
