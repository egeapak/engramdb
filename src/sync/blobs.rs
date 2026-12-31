//! Transcript copies as blobs (server plan §7.4). The record half is
//! [`crate::storage::transcript_sync`]; this module moves the bytes.
//!
//! - **Upload.** Before a device pushes a batch, it uploads the blob of
//!   every transcript record of its own in the batch ([`upload_for`]), from
//!   its copy. A copy already evicted here, or rewritten since, is not
//!   uploaded; the record still goes (declared: the other replicas then
//!   cannot fetch it).
//! - **The server** keeps every blob under `<data dir>/sync_blobs/` (0700,
//!   files 0600, content-addressed, never pruned: the server is the archive
//!   of record) and installs each announced copy into its own transcript
//!   directory as the push is applied ([`materialize_from_blobs`]), so its
//!   own conversation search can index it. Declared: the server holds each
//!   copy twice. A removal deletes every blob the session's records ever
//!   named, which `sync_blobs/sessions/<project>/<session>` lists
//!   ([`note_blobs`]).
//! - **A device** fetches a copy it lacks either when a record arrives
//!   (`[sync] transcripts_fetch = "eager"`) or when a harvest command needs
//!   it (lazy, the default: [`install_fetcher`]).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use engram_types::sync::{Family, Op, OpBody, StoreKey};

use super::client::RemoteClient;
use crate::storage::transcript_archive;
use crate::storage::transcript_sync::{self, TranscriptRef, TRANSCRIPT_RECORD};
use crate::storage::MemoryStore;

/// The largest blob a device downloads.
pub const MAX_BLOB_BYTES: u64 = transcript_archive::MAX_RESTORED_BYTES;

/// The server's blob directory, created 0700.
pub fn blob_dir() -> anyhow::Result<PathBuf> {
    let dir = crate::storage::paths::global_data_dir()?.join("sync_blobs");
    crate::storage::paths::ensure_private_dir(&dir)?;
    Ok(dir)
}

fn blob_path(sha256: &str) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(
        transcript_sync::is_sha256(sha256),
        "not a blob name: {sha256:?}"
    );
    Ok(blob_dir()?.join(sha256))
}

/// Store a blob on the server. Errors when the bytes do not hash to
/// `sha256`. `Ok(false)`: it was already held.
pub fn store_blob(sha256: &str, bytes: &[u8]) -> anyhow::Result<bool> {
    let path = blob_path(sha256)?;
    if transcript_archive::sha256_hex(bytes) != sha256 {
        anyhow::bail!("the bytes do not match their digest");
    }
    if path.exists() {
        return Ok(false);
    }
    write_private(&path, bytes)?;
    Ok(true)
}

/// Write `path` atomically, mode 0600, in its existing directory.
fn write_private(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let mut tmp = tempfile::Builder::new().prefix(".blob.").tempfile_in(dir)?;
    std::io::Write::write_all(tmp.as_file_mut(), bytes)?;
    tmp.as_file().sync_all()?;
    crate::storage::replace_file::persist_replacing(tmp, path).map_err(|e| e.error)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// The file that lists the blobs a session's records named, one per line.
fn note_path(project_id: &str, session_id: &str) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(
        crate::storage::transcripts::is_valid_session_id(session_id),
        "not a session id: {session_id:?}"
    );
    let dir = blob_dir()?.join("sessions").join(project_id);
    crate::storage::paths::ensure_private_dir(&dir)?;
    Ok(dir.join(session_id))
}

fn noted_blobs(path: &Path) -> anyhow::Result<BTreeSet<String>> {
    match std::fs::read_to_string(path) {
        Ok(t) => Ok(t.lines().map(str::to_string).collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeSet::new()),
        Err(e) => Err(e.into()),
    }
}

/// On the server, before `ops` are applied: list the blobs their transcript
/// records name, by session. A session that ended more than once has a blob
/// per copy; the fold keeps only the last one's name, a removal takes that
/// too, and compaction drops the ops. For a session `ops` remove, the names
/// the fold and the op log still hold are added (a server from before this
/// list). Best-effort: a failure is warned.
pub async fn note_blobs(store: &MemoryStore, ops: &[Op]) {
    let received = transcript_sync::received(ops);
    if received.is_empty() || !is_project(store) {
        return;
    }
    let store = store.clone();
    let run = move || -> anyhow::Result<()> {
        let mut named: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut removed = BTreeSet::new();
        for (session, r) in received {
            match r {
                Some(r) => {
                    named.entry(session).or_default().insert(r.blob);
                }
                None => {
                    removed.insert(session);
                }
            }
        }
        if !removed.is_empty() {
            for s in &removed {
                if let Some(r) = transcript_sync::lookup(&store.project_id, s)? {
                    named.entry(s.clone()).or_default().insert(r.blob);
                }
            }
            if let Some(sync) = store.sync() {
                let kept = sync.log().read_family(Family::Memory)?.ops;
                for (session, r) in transcript_sync::received(&kept) {
                    if let (true, Some(r)) = (removed.contains(&session), r) {
                        named.entry(session).or_default().insert(r.blob);
                    }
                }
            }
        }
        for (session, mut blobs) in named {
            // An op's key is whatever the device sent.
            let Ok(path) = note_path(&store.project_id, &session) else {
                continue;
            };
            let before = noted_blobs(&path)?;
            blobs.extend(before.iter().cloned());
            if blobs != before {
                let text: String = blobs.iter().map(|b| format!("{b}\n")).collect();
                write_private(&path, text.as_bytes())?;
            }
        }
        Ok(())
    };
    match tokio::task::spawn_blocking(run).await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => tracing::warn!("sync: the names of received copies were not listed ({e})"),
        Err(e) => tracing::warn!("sync: the names of received copies were not listed ({e})"),
    }
}

/// A blob the server holds.
pub fn read_blob(sha256: &str) -> anyhow::Result<Option<Vec<u8>>> {
    match std::fs::read(blob_path(sha256)?) {
        Ok(b) => Ok(Some(b)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// This replica's copy of `session_id`, when it is the one `r` names.
pub fn local_copy(project_id: &str, session_id: &str, r: &TranscriptRef) -> Option<Vec<u8>> {
    let path = transcript_archive::archive_path(project_id, session_id).ok()?;
    let bytes = std::fs::read(path).ok()?;
    (transcript_archive::sha256_hex(&bytes) == r.blob).then_some(bytes)
}

/// The project id of a project store key.
fn project_of(key: &StoreKey) -> Option<String> {
    key.as_str().strip_prefix("p:").map(str::to_string)
}

/// Upload the blobs of the transcript records in `batch` that this device
/// holds a copy of (its own, and another device's that it merges back).
pub async fn upload_for(
    client: &RemoteClient,
    key: &StoreKey,
    batch: &[Op],
    me: engram_types::sync::DeviceId,
) -> anyhow::Result<usize> {
    let Some(project_id) = project_of(key) else {
        return Ok(0);
    };
    let mut sent = 0;
    for (session, r) in transcript_sync::received(batch) {
        let Some(r) = r else { continue };
        let own = batch.iter().any(|op| {
            op.device() == me
                && matches!(&op.body, OpBody::Record { ns, key, .. }
                    if ns == TRANSCRIPT_RECORD && *key == session)
        });
        // A record another device wrote is in a push only when it is merged
        // back to a server restored from an older backup: its copy goes too
        // when this device has it, and its absence here is normal.
        let (pid, s, rr) = (project_id.clone(), session.clone(), r.clone());
        let bytes = tokio::task::spawn_blocking(move || local_copy(&pid, &s, &rr)).await?;
        let Some(bytes) = bytes else {
            if !own {
                continue;
            }
            tracing::warn!(
                "sync: the copy of session {session} is no longer here; its record goes without it"
            );
            continue;
        };
        // A failed upload (an older server without the route, a copy over
        // its body limit, a slow link) must not stop the store's other ops:
        // the record goes without its blob, like an evicted copy (declared).
        match client.put_blob(&r.blob, bytes).await {
            Ok(()) => sent += 1,
            Err(e) => tracing::warn!(
                "sync: the copy of session {session} was not uploaded ({e}); its record goes \
                 without it"
            ),
        }
    }
    Ok(sent)
}

/// Install `r` as `store`'s copy of `session_id` from `bytes`.
async fn install(store: &MemoryStore, session_id: &str, r: &TranscriptRef, bytes: Vec<u8>) {
    let (pid, dir, s, rr) = (
        store.project_id.clone(),
        store.project_dir.clone(),
        session_id.to_string(),
        r.clone(),
    );
    let res =
        tokio::task::spawn_blocking(move || transcript_sync::install(&pid, &dir, &s, &rr, &bytes))
            .await;
    match res {
        Ok(Ok(_)) => {}
        Ok(Err(e)) => tracing::warn!("sync: the copy of session {session_id} was refused ({e})"),
        Err(e) => tracing::warn!("sync: the copy of session {session_id} was not installed ({e})"),
    }
}

/// What the transcript records among `ops` ask of this replica, by the
/// fold (a record a later op removed or replaced asks nothing): copies to
/// install, and sessions whose copy was removed. Reads and hashes the
/// copies, so it runs on the blocking pool.
async fn wanted(store: &MemoryStore, ops: &[Op]) -> (Vec<(String, TranscriptRef)>, Vec<String>) {
    if !is_project(store) {
        return Default::default();
    }
    let sessions: BTreeSet<String> = transcript_sync::received(ops)
        .into_iter()
        .map(|(s, _)| s)
        .collect();
    if sessions.is_empty() {
        return Default::default();
    }
    let (pid, dir) = (store.project_id.clone(), store.project_dir.clone());
    tokio::task::spawn_blocking(move || {
        let (mut install, mut removed) = (Vec::new(), Vec::new());
        for s in sessions {
            match transcript_sync::lookup(&pid, &s) {
                Ok(Some(r)) => {
                    if local_copy(&pid, &s, &r).is_none()
                        && !transcript_sync::holds_newer(&dir, &s, &r)
                    {
                        install.push((s, r));
                    }
                }
                Ok(None) => removed.push(s),
                Err(e) => tracing::warn!("sync: the record of session {s} is unreadable ({e})"),
            }
        }
        (install, removed)
    })
    .await
    .unwrap_or_default()
}

/// The server's side of a removal: its copy, the ledger's reference to it,
/// and every blob the session's records named ([`note_blobs`]), also when
/// retention evicted the copy before. Best-effort; the list of names stays
/// while a blob it names could not be deleted.
fn retract(project_id: &str, project_dir: &Path, sessions: &[String]) {
    for s in sessions {
        let (Ok(copy), Ok(note)) = (
            transcript_archive::archive_path(project_id, s),
            note_path(project_id, s),
        ) else {
            continue;
        };
        let mut blobs = noted_blobs(&note).unwrap_or_else(|e| {
            tracing::warn!("sync: the uploaded copies of session {s} are not known ({e})");
            BTreeSet::new()
        });
        if let Ok(bytes) = std::fs::read(&copy) {
            blobs.insert(transcript_archive::sha256_hex(&bytes));
            match transcript_archive::remove_archive(project_id, s) {
                Ok(_) => {
                    let _ = crate::storage::harvest_state::clear_archive_refs(
                        project_dir,
                        std::slice::from_ref(s),
                    );
                }
                Err(e) => {
                    tracing::warn!("sync: the removed copy of session {s} was not deleted ({e})")
                }
            }
        }
        let mut all = true;
        for path in blobs.iter().filter_map(|b| blob_path(b).ok()) {
            match std::fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    all = false;
                    tracing::warn!(
                        "sync: an uploaded copy of the removed session {s} was not deleted: \
                         {} ({e})",
                        path.display()
                    );
                }
            }
        }
        if all {
            let _ = std::fs::remove_file(&note);
        }
    }
}

fn is_project(store: &MemoryStore) -> bool {
    store.project_id != crate::storage::paths::GLOBAL_PROJECT_ID
        && !crate::storage::paths::is_group_id(&store.project_id)
}

/// On the server: install every announced copy whose blob was uploaded,
/// and retract every removed one (its copy, ledger reference and blobs).
/// `[sync] transcripts = false` stops the installs only: a removal still
/// deletes what was kept while it was on.
pub async fn materialize_from_blobs(store: &MemoryStore, ops: &[Op]) {
    let global = crate::storage::config::load_global_config_or_default().await;
    let (mut install_these, removed) = wanted(store, ops).await;
    if !global.sync.transcripts {
        install_these.clear();
    }
    if !removed.is_empty() {
        let (pid, dir) = (store.project_id.clone(), store.project_dir.clone());
        if let Err(e) = tokio::task::spawn_blocking(move || retract(&pid, &dir, &removed)).await {
            tracing::warn!("sync: removed copies were not retracted ({e})");
        }
    }
    for (session, r) in install_these {
        let blob = r.blob.clone();
        match tokio::task::spawn_blocking(move || read_blob(&blob)).await {
            Ok(Ok(Some(bytes))) => install(store, &session, &r, bytes).await,
            Ok(Ok(None)) => tracing::debug!("sync: no blob uploaded for session {session}"),
            Ok(Err(e)) => tracing::warn!("sync: blob of session {session} unreadable ({e})"),
            Err(e) => tracing::warn!("sync: blob of session {session} unreadable ({e})"),
        }
    }
}

/// On a device with eager fetching: fetch every announced copy it lacks.
/// Failures are warned; a lazy fetch can still get the copy later.
pub async fn fetch_announced(client: &RemoteClient, store: &MemoryStore, ops: &[Op]) {
    for (session, r) in wanted(store, ops).await.0 {
        match client.get_blob(&r.blob, MAX_BLOB_BYTES).await {
            Ok(Some(bytes)) => install(store, &session, &r, bytes).await,
            Ok(None) => tracing::debug!("sync: the server holds no copy of session {session}"),
            Err(e) => tracing::warn!("sync: the copy of session {session} was not fetched ({e})"),
        }
    }
}

/// Whether this process fetches copies on demand: register the fetcher a
/// harvest command calls when a session's copy is missing here. Each fetch
/// runs on its own thread and runtime, so it works from any caller.
pub fn install_fetcher() {
    transcript_sync::set_fetcher(Box::new(
        |project_id: &str, project_dir: &Path, session_id: &str| {
            let (pid, dir, s) = (
                project_id.to_string(),
                project_dir.to_path_buf(),
                session_id.to_string(),
            );
            let run = move || {
                std::thread::spawn(move || -> anyhow::Result<bool> {
                    let global = crate::storage::config::load_global_config_or_default_sync();
                    if !global.sync.transcripts || global.remote.url.is_none() {
                        return Ok(false);
                    }
                    let Some(r) = transcript_sync::lookup(&pid, &s)? else {
                        return Ok(false);
                    };
                    let client = RemoteClient::from_config(&global.remote)?;
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()?;
                    let Some(bytes) = rt.block_on(client.get_blob(&r.blob, MAX_BLOB_BYTES))? else {
                        return Ok(false);
                    };
                    transcript_sync::install(&pid, &dir, &s, &r, &bytes)?;
                    Ok(true)
                })
                .join()
            };
            // The caller may be an async handler: on a multi-thread runtime
            // the other tasks move off this worker while the fetch waits.
            let joined = match tokio::runtime::Handle::try_current() {
                Ok(h) if h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                    tokio::task::block_in_place(run)
                }
                _ => run(),
            };
            joined
                .map_err(|_| anyhow::anyhow!("the fetch thread panicked"))
                .and_then(|r| r)
                .unwrap_or_else(|e| {
                    tracing::warn!("sync: the copy of session {session_id} was not fetched ({e})");
                    false
                })
        },
    ));
}
