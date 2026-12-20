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

    let (_env, _) = LmdbEnv::open_writable(&db, &INDEX).unwrap();
    assert!(data_len(&db) * 4 < before);
    assert!(!marker.exists());
}
