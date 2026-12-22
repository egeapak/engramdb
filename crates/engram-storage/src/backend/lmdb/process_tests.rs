//! Multi-process tests of the LMDB foundation: the test binary runs itself
//! again as a child ([`child`], a no-op unless [`ROLE`] is set), so each case
//! has real other processes on the same files.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use super::env::{EnvOptions, LmdbEnv};
use super::spec::TELEMETRY;
use super::tests::{get, put, small, SMALL_MAP};

const ROLE: &str = "LMDB_TEST_CHILD_ROLE";
const DIR: &str = "LMDB_TEST_CHILD_DIR";
const MAP: &str = "LMDB_TEST_CHILD_MAP";
const TAG: &str = "LMDB_TEST_CHILD_TAG";
const READY: &str = "LMDB-CHILD-READY";
const DONE: &str = "LMDB-CHILD-DONE";
const TABLE: &str = "stats_events";
const WRITES: u32 = 150;

/// The child side. Without [`ROLE`] (a normal test run) it does nothing.
#[test]
fn child() {
    let Ok(role) = std::env::var(ROLE) else {
        return;
    };
    let db = PathBuf::from(std::env::var(DIR).unwrap());
    let options = EnvOptions {
        map_size: std::env::var(MAP).unwrap().parse().unwrap(),
        ..EnvOptions::default()
    };
    let say = |line: &str| {
        use std::io::Write;
        let mut out = std::io::stdout().lock();
        writeln!(out, "{line}").unwrap();
        out.flush().unwrap();
    };
    match role.as_str() {
        // Many small write transactions, racing the parent and other writers.
        "writer" => {
            let tag = std::env::var(TAG).unwrap();
            let (env, _) = LmdbEnv::open_writable_with(&db, &TELEMETRY, &options).unwrap();
            say(READY);
            for i in 0..WRITES {
                put(&env, TABLE, format!("{tag}-{i:04}").as_bytes(), b"v");
            }
            say(DONE);
        }
        // Writes a row inside a transaction and is killed before the commit.
        "hung-writer" => {
            let (env, _) = LmdbEnv::open_writable_with(&db, &TELEMETRY, &options).unwrap();
            env.write("child hang", |w, t| {
                t.get(TABLE).unwrap().put(w, b"uncommitted", b"v")?;
                say(READY);
                std::thread::sleep(Duration::from_secs(600));
                Ok(())
            })
            .unwrap();
        }
        // Holds a read transaction (a reader slot and a snapshot) until killed.
        "hung-reader" => {
            let env = LmdbEnv::open_read_only_with(&db, &TELEMETRY, &options)
                .unwrap()
                .unwrap();
            env.read("child hang", |_, _| {
                say(READY);
                std::thread::sleep(Duration::from_secs(600));
                Ok(())
            })
            .unwrap();
        }
        // Holds a read transaction on a store index until killed.
        "hung-index-reader" => {
            let env = LmdbEnv::open_read_only_with(&db, &super::spec::INDEX, &options)
                .unwrap()
                .unwrap();
            env.read("child hang", |_, _| {
                say(READY);
                std::thread::sleep(Duration::from_secs(600));
                Ok(())
            })
            .unwrap();
        }
        // Reads in short transactions while the parent grows the map past
        // this process's own, until the parent writes `stop`.
        "reader" => {
            let env = LmdbEnv::open_read_only_with(&db, &TELEMETRY, &options)
                .unwrap()
                .unwrap();
            say(READY);
            let deadline = std::time::Instant::now() + Duration::from_secs(60);
            loop {
                assert!(std::time::Instant::now() < deadline, "no stop row");
                let (rows, stop) = env
                    .read("child read", |r, t| {
                        let db = t.get(TABLE).unwrap();
                        // Touch every value, so pages past the old map are read.
                        let mut rows = 0u64;
                        for kv in db.iter(r)? {
                            let (_, v) = kv?;
                            assert!(v.iter().all(|&b| b == 7) || v == b"1");
                            rows += 1;
                        }
                        Ok((rows, db.get(r, b"stop")?.is_some()))
                    })
                    .unwrap();
                if stop {
                    say(&format!("{DONE} {rows} {}", env.map_size()));
                    return;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        // Has the index open read-only, with no `open.lock` (the parent
        // removed it, as before any open of a binary that takes it), until
        // killed.
        "index-holder" => {
            let env = LmdbEnv::open_read_only_with(&db, &super::spec::INDEX, &options)
                .unwrap()
                .unwrap();
            say(READY);
            std::thread::sleep(Duration::from_secs(600));
            drop(env);
        }
        // Writes batches of rows, then their vectors, to a store index
        // until killed: each batch is one transaction, its vectors another.
        "index-writer" => {
            // Each round writes ids of its own: a row upsert sets
            // `has_embedding` from the entry, as on LanceDB (the store sets
            // it after), so rewriting an earlier round's rows would clear it.
            let base: usize = std::env::var(TAG).unwrap().parse::<usize>().unwrap() * 1_000_000;
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            rt.block_on(async {
                let index = super::memories::LmdbIndex::new(&db, CRASH_DIMS)
                    .await
                    .unwrap();
                // Killed long before the end.
                for batch in 0..1_000_000 {
                    let entries: Vec<_> = (0..CRASH_BATCH)
                        .map(|i| crash_entry(base + batch * CRASH_BATCH + i))
                        .collect();
                    index.upsert_batch(&entries).await.unwrap();
                    let chunks: Vec<_> = entries
                        .iter()
                        .map(|e| (e.id.clone(), vec![vec![0.5f32; CRASH_DIMS]; 2], None))
                        .collect();
                    index.upsert_chunks_batch(&chunks).await.unwrap();
                    if batch == 2 {
                        say(READY);
                    }
                }
            });
        }
        // Holds the lock a reader of process id [`TAG`] takes, as a process
        // with that id in another PID namespace does.
        #[cfg(target_os = "linux")]
        "pid-holder" => {
            use std::os::fd::AsRawFd;
            let lock = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(db.join("telemetry/lock.mdb"))
                .unwrap();
            // SAFETY: an all-zero `flock` is valid; the fields are set below.
            let mut range: libc::flock = unsafe { std::mem::zeroed() };
            range.l_type = libc::F_WRLCK as _;
            range.l_whence = libc::SEEK_SET as _;
            range.l_start = std::env::var(TAG).unwrap().parse().unwrap();
            range.l_len = 1;
            // SAFETY: the descriptor is open and `range` outlives the call.
            assert_eq!(
                unsafe { libc::fcntl(lock.as_raw_fd(), libc::F_SETLK, &range) },
                0
            );
            say(READY);
            std::thread::sleep(Duration::from_secs(600));
        }
        other => panic!("unknown child role {other}"),
    }
}

fn spawn(
    role: &str,
    db: &Path,
    map: usize,
    tag: &str,
) -> (Child, BufReader<std::process::ChildStdout>) {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "backend::lmdb::process_tests::child",
            "--exact",
            "--nocapture",
        ])
        .env(ROLE, role)
        .env(DIR, db)
        .env(MAP, map.to_string())
        .env(TAG, tag)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let out = BufReader::new(child.stdout.take().unwrap());
    (child, out)
}

/// Reads the child's stdout until a line starting with `marker`; returns it.
fn wait_for(out: &mut BufReader<std::process::ChildStdout>, marker: &str) -> String {
    let mut line = String::new();
    loop {
        line.clear();
        let n = out.read_line(&mut line).unwrap();
        assert!(n > 0, "the child exited before printing {marker}");
        if line.starts_with(marker) {
            return line.trim_end().to_string();
        }
    }
}

fn finish(mut child: Child) {
    let status = child.wait().unwrap();
    assert!(status.success(), "child failed: {status}");
}

fn kill(mut child: Child) {
    child.kill().unwrap();
    child.wait().unwrap();
}

#[test]
fn two_processes_and_this_one_write_without_losing_a_row() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (env, _) = LmdbEnv::open_writable(&db, &TELEMETRY).unwrap();
    let start = env.generation().unwrap();
    let mut children: Vec<_> = ["a", "b"]
        .into_iter()
        .map(|tag| spawn("writer", &db, super::env::START_MAP_SIZE, tag))
        .collect();
    for (_, out) in &mut children {
        wait_for(out, super::process_tests::READY);
    }
    for i in 0..WRITES {
        put(&env, TABLE, format!("p-{i:04}").as_bytes(), b"v");
    }
    for (child, mut out) in children {
        wait_for(&mut out, DONE);
        finish(child);
    }
    for tag in ["a", "b", "p"] {
        for i in 0..WRITES {
            let key = format!("{tag}-{i:04}");
            assert!(
                get(&env, TABLE, key.as_bytes()).is_some(),
                "{key} is missing"
            );
        }
    }
    // Every transaction of every process moved the counter once.
    assert_eq!(env.generation().unwrap(), start + 3 * WRITES as u64);
}

#[test]
fn a_killed_writer_loses_its_transaction_and_blocks_no_one() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (env, _) = LmdbEnv::open_writable(&db, &TELEMETRY).unwrap();
    put(&env, TABLE, b"before", b"v");
    let (child, mut out) = spawn("hung-writer", &db, super::env::START_MAP_SIZE, "");
    wait_for(&mut out, READY);
    kill(child);
    // LMDB's writer lock was held by the dead process: the next write takes
    // it over (robust mutex on Linux and Windows, semaphore undo on macOS).
    put(&env, TABLE, b"after", b"v");
    assert_eq!(get(&env, TABLE, b"uncommitted"), None);
    assert!(get(&env, TABLE, b"before").is_some());
    assert!(get(&env, TABLE, b"after").is_some());
    // A new process opens and writes too.
    let (child, mut out) = spawn("writer", &db, super::env::START_MAP_SIZE, "n");
    wait_for(&mut out, DONE);
    finish(child);
    assert!(get(&env, TABLE, b"n-0000").is_some());
}

/// Rewrites one 32 KiB row `times` times; returns how many pages the file
/// grew by.
fn churn(env: &LmdbEnv, times: u32) -> usize {
    let before = env.last_page();
    let value = vec![1u8; 32 << 10];
    for i in 0..times {
        let mut v = value.clone();
        v[0] = i as u8;
        put(env, TABLE, b"churn", &v);
    }
    env.last_page() - before
}

#[test]
fn killed_readers_hold_pages_until_their_slots_are_cleared() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (env, _) = LmdbEnv::open_writable(&db, &TELEMETRY).unwrap();
    put(&env, TABLE, b"churn", b"1");
    // Warm up the free list, so the measurements below compare reuse only.
    churn(&env, 40);
    assert!(churn(&env, 40) < 32, "the file grows without any reader");
    let mut killed = 0;
    for _ in 0..3 {
        let (child, mut out) = spawn("hung-reader", &db, super::env::START_MAP_SIZE, "");
        wait_for(&mut out, READY);
        kill(child);
        killed += 1;
    }
    // A dead reader's snapshot pins every page freed after it: the file grows.
    let pinned = churn(&env, 40);
    assert!(pinned >= 80, "only {pinned} pages with stale readers");
    assert_eq!(env.clear_stale_readers().unwrap(), killed);
    // Cleared (every writable open does this too): pages are reused again.
    churn(&env, 40);
    let after = churn(&env, 40);
    assert!(after < 32, "{after} pages after the clear");
    // A writable open clears them by itself.
    let (child, mut out) = spawn("hung-reader", &db, super::env::START_MAP_SIZE, "");
    wait_for(&mut out, READY);
    kill(child);
    let (again, _) = LmdbEnv::open_writable(&db, &TELEMETRY).unwrap();
    assert_eq!(again.clear_stale_readers().unwrap(), 0);
}

#[test]
fn the_map_grows_while_another_process_reads() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (env, _) = LmdbEnv::open_writable_with(&db, &TELEMETRY, &small()).unwrap();
    put(&env, TABLE, b"first", b"1");
    let (child, mut out) = spawn("reader", &db, SMALL_MAP, "");
    wait_for(&mut out, READY);
    let value = vec![7u8; 256 << 10];
    for i in 0..48u32 {
        put(&env, TABLE, &i.to_be_bytes(), &value);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(env.map_size() >= 8 * SMALL_MAP, "{}", env.map_size());
    put(&env, TABLE, b"stop", b"1");
    let line = wait_for(&mut out, DONE);
    finish(child);
    let mut parts = line.split_whitespace().skip(1);
    let rows: u64 = parts.next().unwrap().parse().unwrap();
    let child_map: usize = parts.next().unwrap().parse().unwrap();
    assert_eq!(rows, 48 + 2, "{line}");
    assert!(
        child_map > SMALL_MAP,
        "the reader never adopted the bigger map: {line}"
    );
}

#[test]
fn no_compaction_while_another_process_has_the_environment_open_without_the_open_lock() {
    use super::env::COMPACT_WANTED;
    use super::spec::INDEX;
    use super::tests::{data_len, fill_and_empty};
    super::env::allow_compaction();
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let (env, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    fill_and_empty(&env, 3);
    env.note_compaction().unwrap();
    drop(env);
    let marker = db.join("index").join(COMPACT_WANTED);
    assert!(marker.is_file());
    let before = data_len(&db);

    std::fs::remove_file(db.join("index").join("open.lock")).unwrap();
    let (child, mut out) = spawn("index-holder", &db, super::env::START_MAP_SIZE, "");
    wait_for(&mut out, READY);
    // LMDB's own lock shows the other process: nothing is swapped under it.
    let (env, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    drop(env);
    assert_eq!(data_len(&db), before);
    assert!(marker.is_file());
    kill(child);

    // Retried: under `cargo test` on Linux (many tests in one process, not
    // nextest), a child another test spawns holds a copy of this process's
    // `open.lock` descriptors between its fork and its exec, which makes
    // the lock busy for that moment (the next open compacts then).
    for _ in 0..50 {
        drop(LmdbEnv::open_writable(&db, &INDEX).unwrap());
        if !marker.exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(data_len(&db) * 4 < before);
    assert!(!marker.exists());
}

/// LM-6: two containers on one volume, both process 1. The second one's
/// reads are refused; the error says why and what to do.
#[cfg(target_os = "linux")]
#[test]
fn a_reader_with_a_process_id_already_in_use_is_told_why() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    // Made by a child: this process must not have read the environment yet.
    let (child, mut out) = spawn("writer", &db, SMALL_MAP, "a");
    wait_for(&mut out, DONE);
    finish(child);
    let (child, mut out) = spawn(
        "pid-holder",
        &db,
        SMALL_MAP,
        &std::process::id().to_string(),
    );
    wait_for(&mut out, READY);
    let err = LmdbEnv::open_read_only_with(&db, &TELEMETRY, &small())
        .map(|_| ())
        .unwrap_err();
    let text = format!("{:#}", anyhow::Error::new(err));
    assert!(text.contains("docker exec"), "{text}");
    kill(child);
}

const CRASH_DIMS: usize = 8;
const CRASH_BATCH: usize = 20;

fn crash_entry(i: usize) -> crate::index::IndexEntry {
    let mut m = engram_types::Memory::new(
        engram_types::MemoryType::Decision,
        format!("summary {i}"),
        format!("content {i} with enough words to fill a page or two of rows"),
        engram_types::Provenance::human(),
    );
    m.id = format!("0190aaaa-bbbb-7ccc-8ddd-{i:012}");
    crate::index::IndexEntry::without_digest(&m)
}

/// A process killed at a random point of a stream of writes leaves the index
/// whole: every committed batch of rows is there in full (the filter and the
/// row tables agree), every row with `has_embedding` has its vectors, no
/// vectors without a row, and the next writer goes on.
#[tokio::test]
async fn a_writer_killed_mid_stream_leaves_a_whole_index() {
    use super::memories::LmdbIndex;
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    // Created here, so the child only writes.
    drop(LmdbIndex::new(&db, CRASH_DIMS).await.unwrap());
    let mut rng = super::fixtures::Rng(0x5eed);
    let mut last = 0;
    for round in 0..8u64 {
        // A reader killed with its transaction open, every other round: its
        // slot is freed by the next writable open, and pins nothing after.
        if round % 2 == 1 {
            let (reader, mut out) = spawn("hung-index-reader", &db, super::env::START_MAP_SIZE, "");
            wait_for(&mut out, READY);
            kill(reader);
        }
        let tag = round.to_string();
        let (mut child, mut out) = spawn("index-writer", &db, super::env::START_MAP_SIZE, &tag);
        wait_for(&mut out, READY);
        // Kill at a point that differs from round to round, while the
        // writer is still writing (a writer that stopped would leave a
        // quiet store and prove nothing).
        std::thread::sleep(Duration::from_millis(rng.below(25)));
        assert!(
            child.try_wait().unwrap().is_none(),
            "the writer stopped before the kill"
        );
        kill(child);

        let index = LmdbIndex::new(&db, CRASH_DIMS).await.unwrap();
        let ids = index.list_ids().await.unwrap();
        let filtering = index.list_for_filtering().await.unwrap();
        assert_eq!(index.count().await.unwrap(), ids.len());
        assert_eq!(
            filtering.len(),
            ids.len(),
            "the filter and row tables disagree"
        );
        assert_eq!(ids.len() % CRASH_BATCH, 0, "a batch was cut: {}", ids.len());
        // Each round wrote at least its three batches before `READY`.
        assert!(
            ids.len() >= last + 3 * CRASH_BATCH,
            "round {round} wrote nothing"
        );
        last = ids.len();
        let with_vectors: std::collections::HashSet<String> = index
            .list_chunk_memory_ids()
            .await
            .unwrap()
            .into_iter()
            .collect();
        let id_set: std::collections::HashSet<&String> = ids.iter().collect();
        for id in &with_vectors {
            assert!(id_set.contains(id), "vectors without a row: {id}");
        }
        for row in &filtering {
            assert_eq!(
                row.has_embedding,
                with_vectors.contains(&row.id),
                "has_embedding disagrees with the vectors of {}",
                row.id
            );
        }
        // At most each round's last batch is still without vectors.
        assert!(ids.len() - with_vectors.len() <= CRASH_BATCH * (round as usize + 1));
        assert_eq!(
            index.clear_stale_readers().unwrap(),
            0,
            "the open left a dead reader's slot"
        );
        // The next writer writes.
        index
            .upsert(&crash_entry(999_000_000 + round as usize))
            .await
            .unwrap();
        index
            .delete(&crash_entry(999_000_000 + round as usize).id)
            .await
            .unwrap();
    }
}
