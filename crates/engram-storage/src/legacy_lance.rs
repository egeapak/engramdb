//! A store's `lancedb/` folder after 0.12 removed LanceDB (plan phase 4.2,
//! decision D6).
//!
//! Up to 0.10 a store's index, vectors, conversations and telemetry lived in
//! `lancedb/`. 0.11 copied them into the LMDB environments under `db/` and
//! recorded, per table, what it read (the `lance_import` stamp in the index
//! environment's meta). 0.12 reads neither the folder nor its tables. This
//! module answers one question about a store, without changing anything:
//! was its `lancedb/` copied, so the folder can go, or did the store skip
//! 0.11, so the data only that folder holds is lost here?
//!
//! What a store that skipped 0.11 loses (D6): its memory rows are rebuilt
//! from the `.md` files at the first writable open, and its vectors are
//! embedded again (the maintenance pass does it when it has a model, or
//! `engramdb reindex --embeddings-only`); its telemetry (usage counts, hook
//! and tool statistics), its conversation index (search over past sessions,
//! with the curated summaries) and the daemon's lifetime metrics are not
//! read. `engramdb reindex --archive-only` indexes the conversations again
//! from their transcript copies, without the curated summaries. Opening the
//! store once with 0.11 still imports everything, because `lancedb/` is
//! never written or deleted here unless `doctor --fix` deletes a folder
//! 0.11 copied completely.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;

/// The tables 0.11's import read. A table it did not read (`memories` and
/// `edges`, derived from the `.md` files; anything else) holds nothing the
/// files do not.
pub const IMPORTED_TABLES: &[&str] = &[
    "chunks",
    "conversations",
    "memory_events",
    "memory_usage",
    "hook_events",
    "stats_events",
    "daemon_metrics",
];

/// What a store's `lancedb/` folder is to this binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LegacyLance {
    /// There is no `lancedb/` folder.
    Absent,
    /// Nothing in the folder is lost: 0.11 copied every table that holds
    /// data and none moved since, or it holds no such table (a store that
    /// kept neither vectors nor statistics). It is no longer read and can be
    /// deleted ([`LegacyLance::can_delete`]).
    Imported { path: PathBuf, bytes: u64 },
    /// The store was never opened by 0.11: only the folder holds its
    /// vectors, telemetry and conversation index.
    NotImported {
        path: PathBuf,
        bytes: u64,
        /// The tables with data in the folder (of [`IMPORTED_TABLES`]).
        tables: Vec<String>,
    },
    /// 0.11 copied some tables, and some it did not read, could not read,
    /// left unread (another vector width), or that moved after its copy (an
    /// older process wrote to them).
    Partly {
        path: PathBuf,
        bytes: u64,
        /// The tables whose data is only in the folder.
        tables: Vec<String>,
    },
}

impl LegacyLance {
    /// The folder, when there is one.
    pub fn path(&self) -> Option<&Path> {
        match self {
            LegacyLance::Absent => None,
            LegacyLance::Imported { path, .. }
            | LegacyLance::NotImported { path, .. }
            | LegacyLance::Partly { path, .. } => Some(path),
        }
    }

    /// Whether data only the folder holds is lost to this binary.
    pub fn has_unread_data(&self) -> bool {
        matches!(
            self,
            LegacyLance::NotImported { .. } | LegacyLance::Partly { .. }
        )
    }

    /// Whether [`delete_imported`] may delete the folder: it lost nothing,
    /// and it is a real directory (a symlink is never deleted through, so
    /// it is not offered either). Blocking: one `lstat`.
    pub fn can_delete(&self) -> bool {
        match self {
            LegacyLance::Imported { path, .. } => path.symlink_metadata().is_ok_and(|m| m.is_dir()),
            _ => false,
        }
    }
}

/// What 0.11's import recorded of one table (the parts read here; the
/// record has more).
#[derive(Debug, Deserialize)]
struct TableStamp {
    fp: String,
    #[serde(default)]
    failed: bool,
    #[serde(default)]
    skipped: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct Stamp {
    #[serde(default)]
    tables: BTreeMap<String, TableStamp>,
}

/// Works out what `lance_dir` is to this binary from the import `stamp` the
/// index holds (`None`: there is none). Blocking: a directory read per
/// table, and a walk for the size.
///
/// A stamp that does not parse counts as no stamp: the folder is then never
/// called copied, so `doctor --fix` never deletes it on a guess.
pub fn classify(lance_dir: &Path, stamp: Option<&str>) -> LegacyLance {
    classify_with(lance_dir, stamp, true)
}

/// [`classify`] without the walk that measures the folder (`bytes` is 0):
/// for callers that only need to know what is lost.
pub fn classify_unsized(lance_dir: &Path, stamp: Option<&str>) -> LegacyLance {
    classify_with(lance_dir, stamp, false)
}

fn classify_with(lance_dir: &Path, stamp: Option<&str>, measure: bool) -> LegacyLance {
    let Some(tables) = fingerprints(lance_dir) else {
        return LegacyLance::Absent;
    };
    let stamp: Option<Stamp> = stamp.and_then(|s| serde_json::from_str(s).ok());
    let bytes = if measure { dir_size(lance_dir) } else { 0 };
    let path = lance_dir.to_path_buf();
    let with_data: Vec<(&String, &String)> = tables
        .iter()
        .filter(|(name, _)| IMPORTED_TABLES.contains(&name.as_str()))
        .collect();
    // No table of what 0.11 imports: the rows come back from the files, so
    // nothing is lost, with a stamp or without.
    if with_data.is_empty() {
        return LegacyLance::Imported { path, bytes };
    }
    let Some(stamp) = stamp else {
        return LegacyLance::NotImported {
            path,
            bytes,
            tables: with_data.iter().map(|(n, _)| (*n).clone()).collect(),
        };
    };
    let unread: Vec<String> = with_data
        .iter()
        .filter(|(name, fp)| match stamp.tables.get(*name) {
            Some(t) => t.failed || t.skipped.is_some() || !same_fingerprint(&t.fp, fp),
            None => true,
        })
        .map(|(n, _)| (*n).clone())
        .collect();
    if unread.is_empty() {
        LegacyLance::Imported { path, bytes }
    } else {
        LegacyLance::Partly {
            path,
            bytes,
            tables: unread,
        }
    }
}

/// Whether a recorded fingerprint names the same table versions as the one
/// read now. 0.11 recorded `chunks` with the width it imported at
/// (`<count>:<newest>@<dims>`); the versions are what says the table moved.
fn same_fingerprint(recorded: &str, now: &str) -> bool {
    let versions = |fp: &str| fp.split('@').next().unwrap_or(fp).to_owned();
    versions(recorded) == versions(now)
}

/// Each table of the LanceDB folder by name, with what its version folder
/// holds ([`versions_fingerprint`]), or `None` when there is no folder.
/// The same reading 0.11's import made, so a folder it copied reads as
/// unchanged here.
fn fingerprints(lance_dir: &Path) -> Option<BTreeMap<String, String>> {
    let entries = std::fs::read_dir(lance_dir).ok()?;
    let mut out = BTreeMap::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(table) = name.to_str().and_then(|n| n.strip_suffix(".lance")) else {
            continue;
        };
        out.insert(
            table.to_owned(),
            versions_fingerprint(&entry.path().join("_versions")),
        );
    }
    Some(out)
}

/// `<count>:<newest>` of the manifests in a table's version folder, as 0.11
/// computed it (Lance names a version `<version>.manifest`, or
/// `u64::MAX - version` in 20 digits so the newest sorts first), or
/// `unreadable` when it cannot be listed.
fn versions_fingerprint(versions: &Path) -> String {
    let Ok(entries) = std::fs::read_dir(versions) else {
        return "unreadable".to_owned();
    };
    let mut count = 0usize;
    let mut newest: Option<u64> = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(stem) = name.to_str().and_then(|n| n.strip_suffix(".manifest")) else {
            continue;
        };
        if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(n) = stem.parse::<u64>() else {
            continue;
        };
        let version = if stem.len() == 20 { u64::MAX - n } else { n };
        count += 1;
        newest = Some(newest.map_or(version, |v| v.max(version)));
    }
    format!("{count}:{}", newest.unwrap_or(0))
}

/// The bytes of the regular files under `dir`, symlinks not followed.
fn dir_size(dir: &Path) -> u64 {
    let mut total = 0;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(meta) = entry.path().symlink_metadata() else {
                continue;
            };
            if meta.is_dir() {
                stack.push(entry.path());
            } else if meta.is_file() {
                total += meta.len();
            }
        }
    }
    total
}

/// Deletes a store's `lancedb/` folder that [`classify`] found
/// [`LegacyLance::Imported`] (and [`LegacyLance::can_delete`]), checked again
/// against the same import `stamp` after it is moved aside, so a table an
/// older process wrote to between the check and the delete is never deleted:
/// the folder is first renamed to `lancedb.deleting-<pid>` (an older process
/// that writes after that creates a new `lancedb/`, which is kept), then
/// classified again; it is deleted only when it still lost nothing, else it
/// is renamed back. A symlink at the folder's path is refused, never
/// followed. `lance_import.lock` beside it is left alone: a running 0.11 may
/// hold it. Returns the bytes deleted.
pub fn delete_imported(state: &LegacyLance, stamp: Option<&str>) -> std::io::Result<u64> {
    if !matches!(state, LegacyLance::Imported { .. }) {
        return Err(std::io::Error::other(
            "the LanceDB folder holds data engramdb 0.11 did not copy; it is kept",
        ));
    }
    let Some(path) = state.path() else {
        return Ok(0);
    };
    let meta = path.symlink_metadata()?;
    if !meta.is_dir() {
        return Err(std::io::Error::other(format!(
            "{} is not a directory; it is kept",
            path.display()
        )));
    }
    let mut aside = path.as_os_str().to_owned();
    aside.push(format!(".deleting-{}", std::process::id()));
    let aside = PathBuf::from(aside);
    std::fs::rename(path, &aside)?;
    match classify(&aside, stamp) {
        LegacyLance::Imported { bytes, .. } => {
            std::fs::remove_dir_all(&aside)?;
            Ok(bytes)
        }
        _ => {
            let back = std::fs::rename(&aside, path);
            Err(std::io::Error::other(match back {
                Ok(()) => format!(
                    "{} changed while it was being deleted (an older engramdb wrote to it); \
                     it is kept",
                    path.display()
                ),
                Err(e) => format!(
                    "{} changed while it was being deleted (an older engramdb wrote to it) and \
                     could not be moved back ({e}); it is kept at {}",
                    path.display(),
                    aside.display()
                ),
            }))
        }
    }
}

/// One line naming what a store that skipped 0.11 lost, for the warning at
/// its first open and for `doctor`. `reembed` names what embeds the
/// vectors again while some live memory still has none; `None` once none
/// is missing, which leaves the vectors out of the loss.
pub fn lost_data_message(state: &LegacyLance, reembed: Option<&str>) -> Option<String> {
    let (path, tables) = match state {
        LegacyLance::NotImported { path, tables, .. } => (path, tables),
        LegacyLance::Partly { path, tables, .. } => (path, tables),
        _ => return None,
    };
    let mut lost = Vec::new();
    let vectors;
    if let Some(reembed) = reembed.filter(|_| tables.iter().any(|t| t == "chunks")) {
        vectors = format!("its memory vectors (embedded again by {reembed})");
        lost.push(vectors.as_str());
    }
    if tables.iter().any(|t| t == "conversations") {
        lost.push(
            "its conversation index and curated summaries (`engramdb reindex --archive-only` \
             indexes the conversations again, without the summaries)",
        );
    }
    if tables.iter().any(|t| {
        matches!(
            t.as_str(),
            "memory_events" | "memory_usage" | "hook_events" | "stats_events" | "daemon_metrics"
        )
    }) {
        lost.push("its usage counts and hook and tool statistics");
    }
    if lost.is_empty() {
        return Some(format!(
            "{} holds data engramdb 0.11 did not copy. Everything this engramdb needs from it is \
             rebuilt, so nothing is left to do. The folder is kept",
            path.display()
        ));
    }
    let what = lost.join("; ");
    Some(format!(
        "{} holds data engramdb 0.11 did not copy (tables: {}); this engramdb no longer reads \
         LanceDB, so the store lost {what}. Its memories are rebuilt from their files. To keep \
         the rest, open the store once with engramdb 0.11, which still copies it, then come back. \
         The folder is kept",
        path.display(),
        if tables.is_empty() {
            "none".to_owned()
        } else {
            tables.join(", ")
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(dir: &Path, name: &str, versions: &[u64]) {
        let v = dir.join(format!("{name}.lance")).join("_versions");
        std::fs::create_dir_all(&v).unwrap();
        for n in versions {
            std::fs::write(v.join(format!("{n}.manifest")), b"m").unwrap();
        }
    }

    #[test]
    fn a_missing_folder_is_absent() {
        let tmp = tempfile::TempDir::new().unwrap();
        assert_eq!(
            classify(&tmp.path().join("lancedb"), None),
            LegacyLance::Absent
        );
    }

    #[test]
    fn a_folder_with_no_stamp_was_not_imported_and_names_what_is_lost() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("lancedb");
        table(&dir, "memories", &[1, 2]);
        table(&dir, "chunks", &[1]);
        table(&dir, "conversations", &[3]);
        table(&dir, "hook_events", &[1]);
        let state = classify(&dir, None);
        let LegacyLance::NotImported { tables, bytes, .. } = &state else {
            panic!("{state:?}");
        };
        assert_eq!(tables, &["chunks", "conversations", "hook_events"]);
        assert!(*bytes > 0);
        assert!(state.has_unread_data());
        let msg = lost_data_message(&state, Some("`engramdb reindex --embeddings-only`")).unwrap();
        assert!(msg.contains("memory vectors"), "{msg}");
        assert!(msg.contains("conversation index"), "{msg}");
        assert!(msg.contains("hook and tool statistics"), "{msg}");
        assert!(msg.contains("0.11"), "{msg}");
        // Once no live memory lacks vectors, they are no longer named lost.
        let msg = lost_data_message(&state, None).unwrap();
        assert!(!msg.contains("memory vectors"), "{msg}");
        assert!(msg.contains("conversation index"), "{msg}");
        assert!(delete_imported(&state, None).is_err());
        assert!(dir.exists());
    }

    #[test]
    fn a_folder_copied_completely_is_imported_and_can_be_deleted() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("lancedb");
        table(&dir, "memories", &[1, 2]);
        table(&dir, "chunks", &[1, 4]);
        table(&dir, "hook_events", &[18_446_744_073_709_551_610]);
        std::fs::write(tmp.path().join("lance_import.lock"), b"").unwrap();
        // 20 digits: u64::MAX - version.
        let stamp = r#"{"tables":{
            "chunks":{"fp":"2:4@384","at":"2026-12-20T00:00:00Z","rows":3},
            "hook_events":{"fp":"1:5","at":"2026-12-20T00:00:00Z"},
            "conversations":{"fp":"0:0","at":""}},
            "future":1}"#;
        let state = classify(&dir, Some(stamp));
        assert!(matches!(state, LegacyLance::Imported { .. }), "{state:?}");
        assert!(!state.has_unread_data());
        assert_eq!(lost_data_message(&state, None), None);
        assert!(state.can_delete());
        assert!(delete_imported(&state, Some(stamp)).unwrap() > 0);
        assert!(!dir.exists());
        assert!(
            tmp.path().join("lance_import.lock").exists(),
            "a running 0.11 may hold its lock"
        );
        assert_eq!(
            std::fs::read_dir(tmp.path()).unwrap().count(),
            1,
            "nothing left aside"
        );
    }

    #[test]
    fn a_table_that_moved_failed_or_was_skipped_is_unread() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("lancedb");
        table(&dir, "chunks", &[1, 4]);
        table(&dir, "hook_events", &[1, 2]);
        table(&dir, "stats_events", &[1]);
        table(&dir, "conversations", &[1]);
        let stamp = r#"{"tables":{
            "chunks":{"fp":"2:4@384","at":"x","skipped":"width 768"},
            "hook_events":{"fp":"1:1","at":"x"},
            "stats_events":{"fp":"1:1","at":"x","failed":true}}}"#;
        let state = classify(&dir, Some(stamp));
        let LegacyLance::Partly { tables, .. } = &state else {
            panic!("{state:?}");
        };
        assert_eq!(
            tables,
            &["chunks", "conversations", "hook_events", "stats_events"]
        );
        assert!(delete_imported(&state, Some(stamp)).is_err());
        // A stamp that does not parse is no stamp.
        assert!(matches!(
            classify(&dir, Some("{not json")),
            LegacyLance::NotImported { .. }
        ));
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_folder_is_never_deleted_through() {
        let tmp = tempfile::TempDir::new().unwrap();
        let real = tmp.path().join("real");
        table(&real, "chunks", &[1]);
        let link = tmp.path().join("lancedb");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let stamp = r#"{"tables":{"chunks":{"fp":"1:1","at":"x"}}}"#;
        let state = classify(&link, Some(stamp));
        assert!(matches!(state, LegacyLance::Imported { .. }), "{state:?}");
        assert!(!state.can_delete(), "a symlink is not offered");
        assert!(delete_imported(&state, Some(stamp)).is_err());
        assert!(real.join("chunks.lance").exists());
    }

    #[test]
    fn a_folder_with_no_imported_table_lost_nothing() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("lancedb");
        table(&dir, "memories", &[1, 2]);
        table(&dir, "edges", &[1]);
        let state = classify(&dir, None);
        assert!(matches!(state, LegacyLance::Imported { .. }), "{state:?}");
        assert_eq!(lost_data_message(&state, None), None);
        assert!(state.can_delete());
        assert!(delete_imported(&state, None).unwrap() > 0);
        assert!(!dir.exists());
    }

    #[test]
    fn a_table_written_after_the_check_keeps_the_folder() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("lancedb");
        table(&dir, "chunks", &[1]);
        let stamp = r#"{"tables":{"chunks":{"fp":"1:1","at":"x"}}}"#;
        let state = classify(&dir, Some(stamp));
        assert!(state.can_delete());
        // An older process commits a version between the check and the
        // delete.
        table(&dir, "chunks", &[2]);
        assert!(delete_imported(&state, Some(stamp)).is_err());
        assert!(dir.join("chunks.lance/_versions/2.manifest").exists());
        assert_eq!(
            std::fs::read_dir(tmp.path()).unwrap().count(),
            1,
            "moved back"
        );
    }
}
