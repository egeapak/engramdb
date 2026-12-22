use super::*;
use engram_types::sync::LinkKey;
use serde_json::json;
use std::collections::HashSet;
use tempfile::TempDir;

const DAY: u64 = MS_PER_DAY;
/// 2026-01-01, so generated times look like real ones.
const T0: u64 = 1_767_225_600_000;

/// splitmix64: a small deterministic generator, as in the ledger's tests.
struct Gen(u64);

impl Gen {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

fn dev(n: u8) -> DeviceId {
    DeviceId([n; 8])
}

fn store() -> StoreKey {
    StoreKey::project("0123456789abcdef").unwrap()
}

const MEMS: [&str; 5] = ["m0", "m1", "m2", "m3", "m4"];
const FIELDS: [&str; 4] = ["summary", "tags", "criticality", "status"];
const TARGETS: [&str; 3] = ["m0", "m1", "m9"];
const ELEMS: [&str; 3] = ["a", "b", "c"];
const CIDS: [&str; 3] = ["c1", "c2", "c3"];

fn value(g: &mut Gen) -> Value {
    match g.below(4) {
        0 => json!(format!("text {}", g.below(5))),
        1 => json!((0..g.below(3)).map(|i| format!("t{i}")).collect::<Vec<_>>()),
        2 => json!(g.below(10) as f64 / 10.0),
        _ => json!({"k": g.below(3)}),
    }
}

fn attrs(g: &mut Gen) -> Map<String, Value> {
    let mut m = Map::new();
    if g.chance(70) {
        m.insert(
            "status".into(),
            json!(*g.pick(&["proposed", "confirmed", "rejected"])),
        );
    }
    if g.chance(40) {
        m.insert("note".into(), value(g));
    }
    m
}

fn link_key(g: &mut Gen) -> LinkKey {
    LinkKey {
        to: g.pick(&TARGETS).to_string(),
        kind: g.pick(&["supports", "related_to"]).to_string(),
        store: g.chance(20).then(|| "__global_store__".to_string()),
    }
}

/// A random body. `observed` gives the tags/cids a remove may name: the
/// writer's view for a device, or anything generated so far for pure tests.
fn body(
    g: &mut Gen,
    observed_tags: &dyn Fn(&str, &str, &str) -> Vec<OpId>,
    observed_cids: &dyn Fn(&str) -> Vec<String>,
) -> OpBody {
    let mem = g.pick(&MEMS).to_string();
    match g.below(100) {
        0..=17 => {
            let mut fields = Map::new();
            for f in FIELDS {
                if g.chance(60) {
                    fields.insert(f.to_string(), value(g));
                }
            }
            OpBody::Create { mem, fields }
        }
        18..=44 => OpBody::Set {
            mem,
            field: g.pick(&FIELDS).to_string(),
            val: value(g),
        },
        45..=52 => OpBody::LinkPut {
            mem,
            key: link_key(g),
            attrs: attrs(g),
        },
        53..=58 => OpBody::LinkPropose {
            mem,
            key: link_key(g),
            attrs: attrs(g),
        },
        59..=63 => OpBody::LinkDel {
            mem,
            key: link_key(g),
        },
        64..=73 => OpBody::ElemAdd {
            mem,
            set: g.pick(&engram_types::sync::OR_SETS).to_string(),
            elem: g.pick(&ELEMS).to_string(),
        },
        74..=80 => {
            let set = g.pick(&engram_types::sync::OR_SETS).to_string();
            let elem = g.pick(&ELEMS).to_string();
            let tags = observed_tags(&mem, &set, &elem);
            OpBody::ElemDel {
                mem,
                set,
                elem,
                tags,
            }
        }
        81..=88 => OpBody::ChallengeAdd {
            mem,
            cid: g.pick(&CIDS).to_string(),
            challenge: json!({"evidence": format!("e{}", g.below(3))}),
        },
        89..=94 => {
            let cids = observed_cids(&mem);
            OpBody::ChallengeClear { mem, cids }
        }
        _ => OpBody::Delete { mem },
    }
}

/// A random op set for the pure fold tests: HLCs drawn from a small range,
/// so equal HLCs (and the tie-break) are common.
fn op_set(g: &mut Gen, n: usize) -> Vec<Op> {
    let mut ops: Vec<Op> = Vec::new();
    for _ in 0..n {
        let adds: Vec<OpId> = ops
            .iter()
            .filter(|o| matches!(o.body, OpBody::ElemAdd { .. }))
            .map(|o| o.id)
            .collect();
        let pick_tags = |_: &str, _: &str, _: &str| -> Vec<OpId> {
            adds.iter()
                .copied()
                .filter(|t| t.as_u128() % 2 == 0)
                .collect()
        };
        let pick_cids = |_: &str| CIDS[..2].iter().map(|c| c.to_string()).collect();
        let b = if g.chance(10) {
            // A non-memory record patch (§7), clocked by its own `at`.
            let mut fields = Map::new();
            for f in ["decision", "note"] {
                if g.chance(60) {
                    fields.insert(f.to_string(), value(g));
                }
            }
            OpBody::Record {
                ns: g.pick(&["ledger", "summary"]).to_string(),
                key: g.pick(&["s1", "s2"]).to_string(),
                at: Hlc::new(T0 + g.below(6), g.below(2) as u16, dev(g.below(3) as u8)),
                fields,
                remove: g.chance(20),
            }
        } else if g.chance(4) {
            // Telemetry rows: never folded, so they change no state.
            let mut row = Map::new();
            row.insert("id".into(), json!(format!("e{}", g.below(4))));
            OpBody::Events {
                ns: g.pick(&["usage", "hook_stats"]).to_string(),
                events: vec![row],
            }
        } else if g.chance(4) {
            // A kind from a newer binary.
            let mut fields = Map::new();
            fields.insert("op".into(), json!("ledger"));
            fields.insert("line".into(), value(g));
            OpBody::Unknown { fields }
        } else {
            body(g, &pick_tags, &pick_cids)
        };
        let hlc = Hlc::new(T0 + g.below(6), g.below(2) as u16, dev(g.below(3) as u8));
        let mut op = Op::new(hlc, store(), b);
        if g.chance(5) && !matches!(op.body, OpBody::Unknown { .. }) {
            // A key a newer binary added to a known kind.
            op.extra.insert("future".into(), value(g));
        }
        ops.push(op);
    }
    ops
}

fn fold_of<'a>(ops: impl IntoIterator<Item = &'a Op>) -> StoreState {
    let mut s = StoreState::default();
    s.apply_all(ops);
    s
}

fn shuffled<T: Clone>(g: &mut Gen, items: &[T]) -> Vec<T> {
    let mut v = items.to_vec();
    for i in (1..v.len()).rev() {
        let j = g.below(i as u64 + 1) as usize;
        v.swap(i, j);
    }
    v
}

// ---------------------------------------------------------------------------
// The pure fold
// ---------------------------------------------------------------------------

/// Cases for a property test: `default`, or `ENGRAMDB_SYNC_PROP_CASES` for
/// a long run (server plan §14, Phase 5: 100,000 cases).
fn prop_cases(default: u64) -> u64 {
    std::env::var("ENGRAMDB_SYNC_PROP_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[test]
fn any_order_with_duplicates_folds_equal() {
    for case in 0..prop_cases(400) {
        let mut g = Gen(case);
        let n = 1 + g.below(60) as usize;
        let ops = op_set(&mut g, n);
        let expected = fold_of(&ops);
        for _ in 0..4 {
            let mut again = shuffled(&mut g, &ops);
            for _ in 0..g.below(10) {
                let dup = ops[g.below(ops.len() as u64) as usize].clone();
                again.insert(g.below(again.len() as u64 + 1) as usize, dup);
            }
            assert_eq!(fold_of(&again), expected, "case {case}");
        }
    }
}

#[test]
fn compaction_at_any_cut_preserves_the_fold() {
    for case in 0..prop_cases(400) {
        let mut g = Gen(1000 + case);
        let n = 1 + g.below(60) as usize;
        let ops = op_set(&mut g, n);
        let ops = shuffled(&mut g, &ops);
        let expected = fold_of(&ops);
        // Fold a prefix into a "snapshot" (through serde, as on disk), then
        // apply the rest — and also join two independently folded halves.
        let cut = g.below(ops.len() as u64 + 1) as usize;
        let snap = fold_of(&ops[..cut]);
        let snap: StoreState =
            serde_json::from_str(&serde_json::to_string(&snap).unwrap()).unwrap();
        let mut resumed = snap.clone();
        resumed.apply_all(&ops[cut..]);
        assert_eq!(resumed, expected, "case {case}: snapshot + tail");
        let mut joined = fold_of(&ops[cut..]);
        joined.merge(&snap);
        assert_eq!(joined, expected, "case {case}: join of halves");
        let mut twice = expected.clone();
        twice.merge(&expected);
        assert_eq!(twice, expected, "case {case}: join is idempotent");
    }
}

fn mk(hlc: (u64, u16, u8), body: OpBody) -> Op {
    Op::new(Hlc::new(hlc.0, hlc.1, dev(hlc.2)), store(), body)
}

#[test]
fn deletes_are_final() {
    let create = mk(
        (T0, 0, 1),
        OpBody::Create {
            mem: "m".into(),
            fields: json!({"summary": "a"}).as_object().unwrap().clone(),
        },
    );
    let delete = mk((T0 + 5, 0, 1), OpBody::Delete { mem: "m".into() });
    let later = mk(
        (T0 + 10, 0, 2),
        OpBody::Set {
            mem: "m".into(),
            field: "summary".into(),
            val: json!("revived?"),
        },
    );
    let recreate = mk(
        (T0 + 11, 0, 2),
        OpBody::Create {
            mem: "m".into(),
            fields: Map::new(),
        },
    );
    let all = [create, delete, later, recreate];
    for order in [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]] {
        let s = fold_of(order.iter().map(|i| &all[*i]));
        assert!(s.memories.is_empty(), "{order:?}");
        assert_eq!(s.deleted.get("m"), Some(&Hlc::new(T0 + 5, 0, dev(1))));
    }
}

#[test]
fn a_proposal_never_changes_a_decided_link() {
    let key = LinkKey {
        to: "t".into(),
        kind: "related_to".into(),
        store: None,
    };
    let reject = mk(
        (T0, 0, 1),
        OpBody::LinkPut {
            mem: "m".into(),
            key: key.clone(),
            attrs: json!({"status": "rejected"}).as_object().unwrap().clone(),
        },
    );
    let propose = mk(
        (T0 + 100, 0, 2),
        OpBody::LinkPropose {
            mem: "m".into(),
            key: key.clone(),
            attrs: json!({"status": "proposed", "origin": "nli"})
                .as_object()
                .unwrap()
                .clone(),
        },
    );
    for ops in [vec![&reject, &propose], vec![&propose, &reject]] {
        let s = fold_of(ops);
        let attrs = s.memories["m"].links[&key].visible_attrs().unwrap();
        assert_eq!(attrs.get("status"), Some(&json!("rejected")));
        assert!(!attrs.contains_key("origin"));
    }
    // With no decision, the newest proposal stands.
    let older = mk(
        (T0 + 1, 0, 3),
        OpBody::LinkPropose {
            mem: "m".into(),
            key: key.clone(),
            attrs: json!({"origin": "similarity"}).as_object().unwrap().clone(),
        },
    );
    let s = fold_of([&older, &propose]);
    assert_eq!(
        s.memories["m"].links[&key].visible_attrs().unwrap()["origin"],
        json!("nli")
    );
    // A delete, even an old one, also decides the key.
    let del = mk(
        (T0 - 50, 0, 1),
        OpBody::LinkDel {
            mem: "m".into(),
            key: key.clone(),
        },
    );
    let s = fold_of([&propose, &del]);
    assert!(!s.memories["m"].links[&key].present());
}

#[test]
fn observed_remove_sets_keep_concurrent_adds() {
    let add = |h: (u64, u16, u8)| {
        mk(
            h,
            OpBody::ElemAdd {
                mem: "m".into(),
                set: "source_sessions".into(),
                elem: "s1".into(),
            },
        )
    };
    let a1 = add((T0, 0, 1));
    let a2 = add((T0 + 1, 0, 2)); // concurrent: device 1 has not seen it
    let rm = mk(
        (T0 + 2, 0, 1),
        OpBody::ElemDel {
            mem: "m".into(),
            set: "source_sessions".into(),
            elem: "s1".into(),
            tags: vec![a1.id],
        },
    );
    for ops in [
        vec![&a1, &a2, &rm],
        vec![&rm, &a2, &a1],
        vec![&a2, &rm, &a1],
    ] {
        assert_eq!(
            fold_of(ops).memories["m"].set_elems("source_sessions"),
            ["s1"]
        );
    }
    let rm_all = mk(
        (T0 + 3, 0, 1),
        OpBody::ElemDel {
            mem: "m".into(),
            set: "source_sessions".into(),
            elem: "s1".into(),
            tags: vec![a1.id, a2.id],
        },
    );
    // A removed add stays removed even when it is delivered again later.
    let s = fold_of([&rm_all, &a1, &a2, &rm]);
    assert!(s.memories["m"].set_elems("source_sessions").is_empty());
}

#[test]
fn a_cleared_challenge_stays_cleared_and_a_new_one_survives() {
    let add = |cid: &str, h: (u64, u16, u8)| {
        mk(
            h,
            OpBody::ChallengeAdd {
                mem: "m".into(),
                cid: cid.into(),
                challenge: json!({"evidence": cid}),
            },
        )
    };
    let c1 = add("c1", (T0, 0, 1));
    let c2 = add("c2", (T0 + 2, 0, 2));
    let clear = mk(
        (T0 + 1, 0, 1),
        OpBody::ChallengeClear {
            mem: "m".into(),
            cids: vec!["c1".into()],
        },
    );
    let s = fold_of([&clear, &c2, &c1]);
    let present: Vec<&str> = s.memories["m"]
        .present_challenges()
        .into_iter()
        .map(|(c, _)| c)
        .collect();
    assert_eq!(present, ["c2"]);
}

#[test]
fn a_list_field_is_replaced_whole() {
    let set = |h: (u64, u16, u8), tags: Value| {
        mk(
            h,
            OpBody::Set {
                mem: "m".into(),
                field: "tags".into(),
                val: tags,
            },
        )
    };
    let a = set((T0, 0, 1), json!(["x", "y"]));
    let b = set((T0 + 1, 0, 2), json!(["z"]));
    for ops in [[&a, &b], [&b, &a]] {
        assert_eq!(fold_of(ops).memories["m"].values()["tags"], json!(["z"]));
    }
}

#[test]
fn an_equal_hlc_tie_is_broken_by_value_on_every_replica() {
    let h = (T0, 3, 1);
    let a = mk(
        h,
        OpBody::Set {
            mem: "m".into(),
            field: "summary".into(),
            val: json!("aaa"),
        },
    );
    let b = mk(
        h,
        OpBody::Set {
            mem: "m".into(),
            field: "summary".into(),
            val: json!("bbb"),
        },
    );
    assert_eq!(fold_of([&a, &b]), fold_of([&b, &a]));
    assert_eq!(
        fold_of([&a, &b]).memories["m"].values()["summary"],
        json!("bbb")
    );
}

#[test]
fn unknown_ops_are_carried_through_a_snapshot() {
    let line = r#"{"v":1,"id":"0193b2a0-0000-7000-8000-000000000001","hlc":"5:0000:0000000000000001","dev":"0000000000000001","store":"p:0123456789abcdef","op":"ledger","line":{"session_id":"s"}}"#;
    let op: Op = serde_json::from_str(line).unwrap();
    let s = fold_of([&op]);
    let back: StoreState = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
    assert_eq!(back, s);
    assert_eq!(
        serde_json::to_value(&back.carried[&op.id]).unwrap(),
        serde_json::from_str::<Value>(line).unwrap()
    );
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

fn open(dir: &Path, d: u8, opts: OplogOptions) -> OpLog {
    OpLog::open(dir, store(), dev(d), opts).unwrap()
}

fn small() -> OplogOptions {
    OplogOptions {
        segment_bytes: 1024,
        keep_ops_days: 30,
        keep_unacked_local: false,
    }
}

fn set_op(mem: &str, field: &str, val: Value) -> OpBody {
    OpBody::Set {
        mem: mem.into(),
        field: field.into(),
        val,
    }
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .map(|r| {
            r.map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

#[cfg(unix)]
#[test]
fn the_log_directory_is_private() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let mode = std::fs::metadata(log.dir()).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);
}

#[test]
fn appends_read_back_and_rotate_into_compressed_segments() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let mut written = Vec::new();
    for i in 0..60u64 {
        written.extend(
            log.append_local_at(T0 + i, vec![set_op("m", "summary", json!(format!("v{i}")))])
                .unwrap(),
        );
    }
    let mdir = log.dir().join("memory");
    let files = names(&mdir);
    let closed = files.iter().filter(|n| n.ends_with(".jsonl.zst")).count();
    let open_plain = files.iter().filter(|n| n.ends_with(".jsonl")).count();
    assert!(closed >= 2, "{files:?}");
    assert!(open_plain <= 1, "{files:?}");
    let read = log.read_family(Family::Memory).unwrap();
    assert_eq!(read.malformed, 0);
    assert_eq!(read.ops, written);
    assert_eq!(log.fold().unwrap(), fold_of(&written));
    // HLCs are strictly increasing, and the clock resumes after a reopen.
    assert!(written.windows(2).all(|w| w[0].hlc < w[1].hlc));
    let again = open(log.dir(), 1, small());
    let next = again
        .append_local_at(T0, vec![set_op("m", "summary", json!("x"))])
        .unwrap();
    assert!(next[0].hlc > written.last().unwrap().hlc);
}

#[test]
fn a_bad_body_writes_nothing() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let err = log.append_local_at(
        T0,
        vec![
            set_op("m", "summary", json!("ok")),
            set_op("m", "links", json!([])),
        ],
    );
    assert!(err.is_err());
    assert!(log.read_family(Family::Memory).unwrap().ops.is_empty());
}

#[test]
fn a_torn_last_line_is_skipped_and_the_next_append_starts_a_new_line() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, OplogOptions::default());
    let first = log
        .append_local_at(T0, vec![set_op("m", "summary", json!("a"))])
        .unwrap();
    let plain = names(&log.dir().join("memory")).pop().unwrap();
    let path = log.dir().join("memory").join(plain);
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap();
    f.write_all(br#"{"v":1,"id":"01"#).unwrap();
    drop(f);
    let second = log
        .append_local_at(T0 + 1, vec![set_op("m", "summary", json!("b"))])
        .unwrap();
    let read = log.read_family(Family::Memory).unwrap();
    assert_eq!(read.malformed, 1);
    assert_eq!(read.ops, [first, second].concat());
}

#[test]
fn ops_for_another_store_are_refused() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let foreign = Op::new(
        Hlc::new(T0, 0, dev(2)),
        StoreKey::global(),
        set_op("m", "summary", json!("x")),
    );
    assert!(log.append_received(&[foreign]).is_err());
    assert!(log.read_family(Family::Memory).unwrap().ops.is_empty());
}

#[test]
fn received_ops_move_the_clock_forward() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let far = Op::new(
        Hlc::new(T0 + 10 * DAY, 9, dev(2)),
        store(),
        set_op("m", "summary", json!("x")),
    );
    log.append_received(std::slice::from_ref(&far)).unwrap();
    let mine = log
        .append_local_at(T0, vec![set_op("m", "summary", json!("y"))])
        .unwrap();
    assert!(mine[0].hlc > far.hlc);
    assert_eq!(
        log.fold().unwrap().memories["m"].values()["summary"],
        json!("y")
    );
}

#[cfg(unix)]
#[test]
fn a_symlinked_segment_is_refused_not_read_as_empty() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let mdir = log.dir().join("memory");
    std::fs::create_dir_all(&mdir).unwrap();
    let target = tmp.path().join("elsewhere");
    std::fs::write(&target, "").unwrap();
    std::os::unix::fs::symlink(
        &target,
        mdir.join(format!("{}.jsonl", Hlc::new(T0, 0, dev(1)).file_key())),
    )
    .unwrap();
    assert!(log.fold().is_err());
    assert!(log
        .append_local_at(T0, vec![set_op("m", "summary", json!("x"))])
        .is_err());
}

#[test]
fn compaction_folds_old_segments_and_keeps_the_fold() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let mut all = Vec::new();
    for day in 0..80u64 {
        all.extend(
            log.append_local_at(
                T0 + day * DAY,
                vec![
                    set_op(
                        MEMS[(day % 5) as usize],
                        "summary",
                        json!(format!("d{day}")),
                    ),
                    OpBody::Create {
                        mem: format!("n{day}"),
                        fields: Map::new(),
                    },
                ],
            )
            .unwrap(),
        );
    }
    let before = log.fold().unwrap();
    assert_eq!(before, fold_of(&all));
    let report = log.compact_at(T0 + 80 * DAY).unwrap();
    assert!(report.folded_segments > 0, "{report:?}");
    assert_eq!(report.snapshot_generation, Some(1));
    assert_eq!(log.fold().unwrap(), before);
    // Every remaining segment holds ops newer than the window.
    let kept = log.read_family(Family::Memory).unwrap().ops;
    assert!(kept.len() < all.len());
    assert!(kept.iter().any(|op| op.hlc.physical_ms >= T0 + 50 * DAY));
    // A second compaction later folds the rest into generation 2 and
    // removes generation 1.
    let report = log.compact_at(T0 + 200 * DAY).unwrap();
    assert_eq!(report.snapshot_generation, Some(2));
    assert_eq!(names(&log.dir().join("snapshot")).len(), 1);
    assert!(log.read_family(Family::Memory).unwrap().ops.is_empty());
    assert_eq!(log.fold().unwrap(), before);
    // Nothing old left: compaction is a no-op.
    assert_eq!(
        log.compact_at(T0 + 200 * DAY).unwrap(),
        CompactReport::default()
    );
}

#[test]
fn telemetry_is_dropped_after_the_window_without_folding() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let usage = |day: u64| -> Op {
        serde_json::from_value(json!({
            "v": 1, "id": uuid::Uuid::now_v7(), "hlc": Hlc::new(T0 + day * DAY, 0, dev(2)),
            "store": store(), "op": "usage", "events": [{"kind": "fetched"}]
        }))
        .unwrap()
    };
    let ops: Vec<Op> = (0..40).map(usage).collect();
    log.append_received(&ops).unwrap();
    assert!(names(&log.dir().join("memory")).is_empty());
    assert_eq!(log.read_family(Family::Telemetry).unwrap().ops.len(), 40);
    assert!(log.fold().unwrap().carried.is_empty());
    let report = log.compact_at(T0 + 100 * DAY).unwrap();
    assert!(report.dropped_telemetry_segments > 0);
    assert!(log.read_family(Family::Telemetry).unwrap().ops.is_empty());
    assert_eq!(report.snapshot_generation, None);
}

#[test]
fn compaction_on_a_device_keeps_its_unacknowledged_ops() {
    let tmp = TempDir::new().unwrap();
    let opts = OplogOptions {
        keep_unacked_local: true,
        ..small()
    };
    let log = open(&tmp.path().join("oplog"), 1, opts);
    let mut mine = Vec::new();
    for day in 0..20u64 {
        mine.extend(
            log.append_local_at(T0 + day, vec![set_op("m", "summary", json!(day))])
                .unwrap(),
        );
    }
    log.mark_acked(mine[9].hlc).unwrap();
    let report = log.compact_at(T0 + 100 * DAY).unwrap();
    assert_eq!(report.carried_unacked, 10);
    assert_eq!(log.unacked_local().unwrap(), mine[10..]);
}

#[test]
fn device_ids_persist_and_a_bad_file_is_an_error() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("sync").join("device_id");
    let a = load_or_create_device_id(&path).unwrap();
    assert_eq!(load_or_create_device_id(&path).unwrap(), a);
    std::fs::write(&path, "not hex\n").unwrap();
    assert!(load_or_create_device_id(&path).is_err());
}

#[test]
fn concurrent_creators_of_the_device_id_all_get_the_first_one() {
    // Every thread that returns must return the id that is on disk at the
    // end: an id replaced after a caller read it would leave that caller's
    // ops under an id no later process pushes.
    for _ in 0..20 {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("sync").join("device_id");
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let ids: Vec<_> = (0..8)
            .map(|_| {
                let path = path.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    load_or_create_device_id(&path).unwrap()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect();
        let on_disk = load_or_create_device_id(&path).unwrap();
        assert!(ids.iter().all(|id| *id == on_disk), "{ids:?} vs {on_disk}");
    }
}

#[test]
fn rebootstrap_keeps_unsent_edits_and_never_drops_a_memory() {
    let tmp = TempDir::new().unwrap();
    let server = open(&tmp.path().join("server"), 9, small());
    let device = open(
        &tmp.path().join("device"),
        1,
        OplogOptions {
            keep_unacked_local: true,
            ..small()
        },
    );
    let create = |mem: &str| OpBody::Create {
        mem: mem.into(),
        fields: json!({"summary": mem}).as_object().unwrap().clone(),
    };
    // Acked work, then unsent work, on the device.
    let acked = device.append_local_at(T0, vec![create("shared")]).unwrap();
    server.append_received(&acked).unwrap();
    device.mark_acked(acked[0].hlc).unwrap();
    let unsent = device
        .append_local_at(
            T0 + 1,
            vec![
                create("local"),
                set_op("shared", "summary", json!("edited")),
            ],
        )
        .unwrap();
    // A memory the device has but the server lacks (a lost op): it must
    // survive, pushed back at its own HLC, not vanish.
    let orphan = Op::new(Hlc::new(T0 + 2, 0, dev(3)), store(), create("orphan"));
    device.append_received(&[orphan]).unwrap();
    // The server moved on and compacted.
    server
        .append_local_at(T0 + 5, vec![create("remote")])
        .unwrap();
    server.compact_at(T0 + 100 * DAY).unwrap();

    let outcome = device
        .rebootstrap_at(T0 + 100 * DAY, server.snapshot().unwrap(), 42)
        .unwrap();
    assert!(outcome.recreated.is_empty());
    let live: Vec<&String> = outcome.state.live().map(|(k, _)| k).collect();
    assert_eq!(live, ["local", "orphan", "remote", "shared"]);
    assert_eq!(
        outcome.state.memories["shared"].values()["summary"],
        json!("edited")
    );
    assert_eq!(device.fold().unwrap(), outcome.state);
    assert_eq!(device.cursors().unwrap().pulled_seq, Some(42));
    // Everything to push: the unsent ops plus the merged-back orphan.
    let pending = device.unacked_local().unwrap();
    assert!(unsent.iter().all(|op| pending.contains(op)));
    assert_eq!(pending.len(), unsent.len() + 1);
    // After pushing, the server agrees.
    server.append_received(&pending).unwrap();
    assert_eq!(server.fold().unwrap(), device.fold().unwrap());
}

/// A device that pulled a hostile op before received ops were checked
/// holds it in its fold. A re-bootstrap neither recreates nor merges it
/// back nor pushes it again: it is dropped from the log.
#[test]
fn rebootstrap_drops_a_hostile_op_the_log_already_holds() {
    let tmp = TempDir::new().unwrap();
    let server = open(&tmp.path().join("server"), 9, small());
    let device = open(
        &tmp.path().join("device"),
        1,
        OplogOptions {
            keep_unacked_local: true,
            ..small()
        },
    );
    let create = |mem: &str| OpBody::Create {
        mem: mem.into(),
        fields: json!({"summary": mem}).as_object().unwrap().clone(),
    };
    let fine = Op::new(Hlc::new(T0, 0, dev(3)), store(), create("fine"));
    let hostile = Op::new(Hlc::new(T0, 1, dev(3)), store(), create("../../escaped"));
    let own_hostile = Op::new(Hlc::new(T0, 2, dev(1)), store(), create("con"));
    // As an older binary wrote them: past every check.
    {
        let _g = device.lock().unwrap();
        device
            .write_ops_locked(&[fine.clone(), hostile.clone(), own_hostile.clone()])
            .unwrap();
    }
    assert!(device
        .fold()
        .unwrap()
        .memories
        .contains_key("../../escaped"));
    server.append_received(std::slice::from_ref(&fine)).unwrap();

    let outcome = device
        .rebootstrap_at(T0 + DAY, server.snapshot().unwrap(), 1)
        .unwrap();
    assert!(outcome.recreated.is_empty(), "{:?}", outcome.recreated);
    let live: Vec<&String> = outcome.state.live().map(|(k, _)| k).collect();
    // This device's own `con` names a file here (not on Windows): it stays,
    // local and unpushed.
    #[cfg(not(windows))]
    assert_eq!(live, ["con", "fine"]);
    #[cfg(windows)]
    assert_eq!(live, ["fine"]);
    assert!(outcome
        .unacked
        .iter()
        .all(|op| op.body.mem() != Some("con")));
    #[cfg(not(windows))]
    assert!(device.fold().unwrap().memories.contains_key("con"));
    assert!(outcome
        .unacked
        .iter()
        .all(|op| op.validate_received().is_ok()));
    assert!(device
        .unacked_local()
        .unwrap()
        .iter()
        .all(|op| op.validate_received().is_ok()));
    assert!(!device
        .fold()
        .unwrap()
        .memories
        .contains_key("../../escaped"));
}

/// The devices file keeps at most `MAX_DEVICES`, dropping the one seen
/// longest ago.
#[test]
fn the_devices_file_is_bounded() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("devices.json");
    for n in 0..=MAX_DEVICES as u64 {
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&n.to_be_bytes());
        record_device(
            &path,
            DeviceId(bytes),
            DeviceRecord {
                last_seen_ms: 1000 + n,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let all = load_devices(&path).unwrap();
    assert_eq!(all.len(), MAX_DEVICES);
    assert!(!all.contains_key(&DeviceId([0; 8]).to_string()));
}

// ---------------------------------------------------------------------------
// Convergence: devices, a server, rotation, compaction and re-bootstrap
// ---------------------------------------------------------------------------

struct SimServer {
    log: OpLog,
    /// Sequence n is `seq[n - 1]`.
    seq: Vec<Op>,
    ids: HashSet<OpId>,
}

impl SimServer {
    fn head(&self) -> u64 {
        self.seq.len() as u64
    }

    fn push(&mut self, ops: &[Op]) {
        let new: Vec<Op> = ops
            .iter()
            .filter(|op| self.ids.insert(op.id))
            .cloned()
            .collect();
        self.log.append_received(&new).unwrap();
        self.seq.extend(new);
    }

    /// Ops after `after`, or `None` (410 `snapshot_required`) when one of
    /// them is no longer kept.
    fn ops_after(&self, after: u64) -> Option<Vec<Op>> {
        let kept: HashSet<OpId> = self
            .log
            .read_family(Family::Memory)
            .unwrap()
            .ops
            .iter()
            .map(|op| op.id)
            .collect();
        let tail = &self.seq[after as usize..];
        tail.iter()
            .all(|op| kept.contains(&op.id))
            .then(|| tail.to_vec())
    }
}

struct SimDevice {
    log: OpLog,
    skew: i64,
    rebootstraps: usize,
}

fn push(d: &SimDevice, server: &mut SimServer) {
    let ops = d.log.unacked_local().unwrap();
    if let Some(last) = ops.iter().map(|op| op.hlc).max() {
        server.push(&ops);
        d.log.mark_acked(last).unwrap();
    }
}

fn pull(d: &mut SimDevice, server: &SimServer, now: u64) {
    let after = d.log.cursors().unwrap().pulled_seq.unwrap_or(0);
    match server.ops_after(after) {
        Some(ops) => {
            let theirs: Vec<Op> = ops
                .into_iter()
                .filter(|op| op.device() != d.log.device())
                .collect();
            d.log.append_received(&theirs).unwrap();
            d.log.set_pulled_seq(server.head()).unwrap();
        }
        None => {
            let outcome = d
                .log
                .rebootstrap_at(now, server.log.snapshot().unwrap(), server.head())
                .unwrap();
            assert!(
                outcome.recreated.is_empty(),
                "a correct history never needs a recreation: {:?}",
                outcome.recreated
            );
            d.rebootstraps += 1;
        }
    }
}

fn local_write(g: &mut Gen, d: &SimDevice, now: u64) {
    let view = d.log.fold().unwrap();
    let observed_tags = |mem: &str, set: &str, elem: &str| -> Vec<OpId> {
        view.memories
            .get(mem)
            .and_then(|m| m.sets.get(set))
            .and_then(|s| s.get(elem))
            .map(|e| e.adds.iter().copied().collect())
            .unwrap_or_default()
    };
    let observed_cids = |mem: &str| -> Vec<String> {
        view.memories
            .get(mem)
            .map(|m| {
                m.present_challenges()
                    .into_iter()
                    .map(|(c, _)| c.to_string())
                    .collect()
            })
            .unwrap_or_default()
    };
    let n = 1 + g.below(3);
    let bodies: Vec<OpBody> = (0..n)
        .map(|_| body(g, &observed_tags, &observed_cids))
        .collect();
    let wall = (now as i64 + d.skew) as u64;
    d.log.append_local_at(wall, bodies).unwrap();
}

#[test]
fn every_device_converges_to_the_server_state() {
    let mut total_rebootstraps = 0;
    let mut total_compactions = 0;
    // Each case runs whole logs on disk: a long run scales it down.
    for case in 0..prop_cases(24 * 400) / 400 {
        let mut g = Gen(7_000 + case);
        let tmp = TempDir::new().unwrap();
        let opts = OplogOptions {
            segment_bytes: 2048,
            keep_ops_days: 30,
            keep_unacked_local: false,
        };
        let mut server = SimServer {
            log: open(&tmp.path().join("server"), 0xee, opts.clone()),
            seq: Vec::new(),
            ids: HashSet::new(),
        };
        let mut devices: Vec<SimDevice> = (1..=3u8)
            .map(|i| SimDevice {
                log: open(
                    &tmp.path().join(format!("dev{i}")),
                    i,
                    OplogOptions {
                        keep_unacked_local: true,
                        ..opts.clone()
                    },
                ),
                // Up to an hour either way.
                skew: g.below(7_200_000) as i64 - 3_600_000,
                rebootstraps: 0,
            })
            .collect();
        let mut now = T0;
        for _ in 0..60 {
            now += match g.below(10) {
                0 => g.below(40) * DAY, // a long gap: segments age out
                1..=3 => g.below(DAY),
                _ => g.below(60_000),
            };
            let i = g.below(devices.len() as u64) as usize;
            match g.below(100) {
                0..=44 => local_write(&mut g, &devices[i], now),
                45..=64 => push(&devices[i], &mut server),
                65..=84 => pull(&mut devices[i], &server, now),
                85..=92 => {
                    if server
                        .log
                        .compact_at(now)
                        .unwrap()
                        .snapshot_generation
                        .is_some()
                    {
                        total_compactions += 1;
                    }
                }
                _ => {
                    devices[i].log.compact_at(now).unwrap();
                }
            }
        }
        // Settle: everyone pushes and pulls until nothing is unsent.
        for _ in 0..4 {
            for d in &devices {
                push(d, &mut server);
            }
            for d in devices.iter_mut() {
                pull(d, &server, now);
            }
        }
        for d in &devices {
            assert!(d.log.unacked_local().unwrap().is_empty(), "case {case}");
        }
        let expected = server.log.fold().unwrap();
        for (i, d) in devices.iter().enumerate() {
            assert_eq!(
                d.log.fold().unwrap(),
                expected,
                "case {case}: device {} differs from the server",
                i + 1
            );
            total_rebootstraps += d.rebootstraps;
        }
        // And the server's own state survives one more compaction.
        server.log.compact_at(now + 365 * DAY).unwrap();
        assert_eq!(server.log.fold().unwrap(), expected, "case {case}");
    }
    // The generated histories must actually exercise the hard paths.
    assert!(total_rebootstraps > 0, "no case needed a re-bootstrap");
    assert!(total_compactions > 0, "no case compacted the server");
}

// ---------------------------------------------------------------------------
// Review fixes
// ---------------------------------------------------------------------------

fn device_opts() -> OplogOptions {
    OplogOptions {
        keep_unacked_local: true,
        ..small()
    }
}

#[test]
fn unknown_keys_and_foreign_lines_survive_compaction() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let mut op = Op::new(
        Hlc::new(T0, 0, dev(2)),
        store(),
        set_op("m", "summary", json!("x")),
    );
    op.extra.insert("future".into(), json!({"keep": true}));
    log.append_received(std::slice::from_ref(&op)).unwrap();
    // A line in a header format this binary cannot read.
    let foreign = r#"{"v":3,"id":"x","hlc":"new-format","store":"p:0123456789abcdef"}"#;
    let plain = names(&log.dir().join("memory")).pop().unwrap();
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(log.dir().join("memory").join(plain))
        .unwrap();
    writeln!(f, "{foreign}").unwrap();
    drop(f);
    let before = log.fold().unwrap();
    assert!(before.raw.contains(foreign));
    assert_eq!(before.carried[&op.id], op);
    log.compact_at(T0 + 100 * DAY).unwrap();
    assert!(log.read_family(Family::Memory).unwrap().ops.is_empty());
    assert_eq!(log.fold().unwrap(), before);
}

#[test]
fn different_ops_sharing_an_id_fold_the_same_in_any_file_order() {
    let a = Op::new(Hlc::new(T0, 0, dev(2)), store(), set_op("m", "f", json!(1)));
    let mut b = a.clone();
    b.body = set_op("m", "f", json!(2));
    b.hlc = Hlc::new(T0 + 1, 0, dev(3));
    let fold = |first: &Op, second: &Op| {
        let tmp = TempDir::new().unwrap();
        let log = open(&tmp.path().join("oplog"), 1, small());
        log.append_received(std::slice::from_ref(first)).unwrap();
        log.append_received(std::slice::from_ref(second)).unwrap();
        assert_eq!(log.read_family(Family::Memory).unwrap().ops.len(), 2);
        log.fold().unwrap()
    };
    assert_eq!(fold(&a, &b), fold(&b, &a));
}

#[test]
fn echoes_of_own_ops_change_nothing_and_restored_ones_come_back() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, device_opts());
    let mine = log
        .append_local_at(T0, vec![set_op("m", "f", json!(1))])
        .unwrap();
    log.mark_acked(mine[0].hlc).unwrap();
    let before = log.fold().unwrap();
    log.append_received(&mine).unwrap();
    assert_eq!(log.read_family(Family::Memory).unwrap().ops, mine);
    assert_eq!(log.fold().unwrap(), before);
    assert!(log.unacked_local().unwrap().is_empty());
    // A log restored from before this op gets it back from the server.
    let restored = open(&tmp.path().join("restored"), 1, device_opts());
    restored.append_received(&mine).unwrap();
    assert_eq!(restored.fold().unwrap(), before);
}

#[test]
fn a_far_future_op_is_refused_and_local_writes_keep_working() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let far = Op::new(
        Hlc::new(engram_types::sync::MAX_PHYSICAL_MS, u16::MAX, dev(2)),
        store(),
        set_op("m", "f", json!(1)),
    );
    assert!(log.append_received(&[far]).is_err());
    let ok = Op::new(
        Hlc::new(MAX_RECEIVED_PHYSICAL_MS, u16::MAX, dev(2)),
        store(),
        set_op("m", "f", json!(2)),
    );
    log.append_received(&[ok]).unwrap();
    let mine = log
        .append_local_at(T0, vec![set_op("m", "f", json!(3))])
        .unwrap();
    assert_eq!(log.fold().unwrap().memories["m"].values()["f"], json!(3));
    assert_eq!(log.unacked_local().unwrap(), mine);
}

#[test]
fn carried_ops_are_split_and_not_refolded_while_unsent() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, device_opts());
    let mut mine = Vec::new();
    for i in 0..80u64 {
        mine.extend(
            log.append_local_at(T0 + i, vec![set_op("m", "summary", json!("x".repeat(40)))])
                .unwrap(),
        );
    }
    let first = log.compact_at(T0 + 100 * DAY).unwrap();
    assert_eq!(first.carried_unacked, 80);
    let carry_files = names(&log.dir().join("memory"))
        .into_iter()
        .filter(|n| is_carry(Path::new(n)))
        .count();
    assert!(carry_files > 1, "carry must be split by segment_bytes");
    assert_eq!(log.unacked_local().unwrap(), mine);
    // Nothing changed: the next pass leaves everything alone.
    assert_eq!(
        log.compact_at(T0 + 101 * DAY).unwrap(),
        CompactReport::default()
    );
    // Once some are acknowledged, the carry shrinks.
    log.mark_acked(mine[49].hlc).unwrap();
    let later = log.compact_at(T0 + 102 * DAY).unwrap();
    assert_eq!(later.carried_unacked, 30);
    assert_eq!(log.unacked_local().unwrap(), mine[50..]);
}

/// A server restored from an older backup, and a device that pushed more
/// before the backup was lost: the device's later, acknowledged work.
fn restored_server_and_device(tmp: &TempDir) -> (Snapshot, OpLog, Vec<Op>) {
    let server = open(&tmp.path().join("server"), 9, small());
    let device = open(&tmp.path().join("device"), 1, device_opts());
    let create = |mem: &str| OpBody::Create {
        mem: mem.into(),
        fields: json!({"summary": mem}).as_object().unwrap().clone(),
    };
    let push = |ops: Vec<Op>| {
        server.append_received(&ops).unwrap();
        let ids: HashSet<OpId> = ops.iter().map(|op| op.id).collect();
        device.ack_pushed(&ids).unwrap();
    };
    push(device.append_local_at(T0, vec![create("old")]).unwrap());
    // The backup is taken here.
    let backup = server.snapshot().unwrap();
    let later = device
        .append_local_at(
            T0 + 10,
            vec![
                create("later"),
                set_op("old", "summary", json!("edited after the backup")),
                set_op("old", "status", json!("device")),
                OpBody::ElemAdd {
                    mem: "old".into(),
                    set: engram_types::sync::OR_SETS[0].into(),
                    elem: "x".into(),
                },
                OpBody::Record {
                    ns: "ledger".into(),
                    key: "s1".into(),
                    at: Hlc::new(T0 + 10, 0, dev(1)),
                    fields: json!({"note": "kept"}).as_object().unwrap().clone(),
                    remove: false,
                },
                OpBody::Delete { mem: "gone".into() },
            ],
        )
        .unwrap();
    push(later.clone());
    assert!(device.unacked_local().unwrap().is_empty());
    // After the restore the server takes a newer write of one field.
    let mut restored = backup;
    let newer = Op::new(
        Hlc::new(T0 + 20, 0, dev(9)),
        store(),
        set_op("old", "status", json!("server")),
    );
    restored.state.apply(&newer);
    (restored, device, later)
}

#[test]
fn rebootstrap_pushes_back_what_an_older_server_snapshot_lacks() {
    let tmp = TempDir::new().unwrap();
    let (restored, device, _) = restored_server_and_device(&tmp);
    let outcome = device
        .rebootstrap_at(T0 + DAY, restored.clone(), 7)
        .unwrap();
    assert!(outcome.recreated.is_empty());
    let state = &outcome.state;
    let live: Vec<&String> = state.live().map(|(k, _)| k).collect();
    assert_eq!(live, ["later", "old"]);
    let old = state.memories["old"].values();
    assert_eq!(old["summary"], json!("edited after the backup"));
    // The server's newer write wins over the older one pushed back.
    assert_eq!(old["status"], json!("server"));
    assert!(state.deleted.contains_key("gone"));
    assert_eq!(
        state.records["ledger"]["s1"].fields["note"].val,
        json!("kept")
    );
    assert_eq!(device.fold().unwrap(), outcome.state);
    // Every merged-back op is pending, although its HLC is acknowledged.
    let pending = device.unacked_local().unwrap();
    assert!(!pending.is_empty());
    assert_eq!(pending.len(), device.cursors().unwrap().pending_push.len());
    // Pushing them brings the restored server to the device's state.
    let mut server = restored.state;
    server.apply_all(&pending);
    assert_eq!(server, device.fold().unwrap());
}

#[test]
fn a_server_that_asks_to_be_followed_gets_nothing_back() {
    let tmp = TempDir::new().unwrap();
    let (mut restored, device, _) = restored_server_and_device(&tmp);
    restored
        .extra
        .insert(SNAPSHOT_FOLLOW_KEY.into(), json!(true));
    assert!(follows(&restored));
    let outcome = device
        .rebootstrap_at(T0 + DAY, restored.clone(), 7)
        .unwrap();
    assert!(outcome.unacked.is_empty());
    assert_eq!(outcome.state, restored.state);
    assert!(device.unacked_local().unwrap().is_empty());
    assert!(device.cursors().unwrap().pending_push.is_empty());
}

#[test]
fn a_followed_server_drops_ops_merged_back_for_an_earlier_restore() {
    let tmp = TempDir::new().unwrap();
    let (restored, device, _) = restored_server_and_device(&tmp);
    // The first restore merges back; the push never happens.
    device
        .rebootstrap_at(T0 + DAY, restored.clone(), 7)
        .unwrap();
    assert!(!device.cursors().unwrap().pending_push.is_empty());
    // Then the server is restored to a point in time and asks to be
    // followed: nothing merged back for the first restore is sent.
    let mut followed = restored;
    followed
        .extra
        .insert(SNAPSHOT_FOLLOW_KEY.into(), json!(true));
    let outcome = device
        .rebootstrap_at(T0 + 2 * DAY, followed.clone(), 3)
        .unwrap();
    assert!(outcome.unacked.is_empty());
    assert_eq!(outcome.state, followed.state);
    assert!(device.unacked_local().unwrap().is_empty());
    assert!(device.cursors().unwrap().pending_push.is_empty());
}

#[test]
fn a_second_rebootstrap_keeps_pending_ops_and_restates_nothing_twice() {
    let tmp = TempDir::new().unwrap();
    let (restored, device, _) = restored_server_and_device(&tmp);
    device
        .rebootstrap_at(T0 + DAY, restored.clone(), 7)
        .unwrap();
    let first = device.unacked_local().unwrap();
    // The push never happened, and the device re-bootstraps again (a
    // crash, or the server's epoch moved once more).
    let outcome = device.rebootstrap_at(T0 + 2 * DAY, restored, 7).unwrap();
    assert_eq!(device.unacked_local().unwrap(), first);
    assert_eq!(outcome.unacked, first);
    assert_eq!(
        device.cursors().unwrap().pending_push,
        first.iter().map(|op| op.id).collect()
    );
}

#[test]
fn merged_back_ops_survive_compaction_until_acknowledged() {
    let tmp = TempDir::new().unwrap();
    let (restored, device, _) = restored_server_and_device(&tmp);
    device.rebootstrap_at(T0 + DAY, restored, 7).unwrap();
    let pending = device.unacked_local().unwrap();
    device.compact_at(T0 + 200 * DAY).unwrap();
    assert_eq!(device.unacked_local().unwrap(), pending);
    let ids: HashSet<OpId> = pending.iter().map(|op| op.id).collect();
    let half: HashSet<OpId> = ids.iter().take(ids.len() / 2).copied().collect();
    device.ack_pushed(&half).unwrap();
    let rest = device.unacked_local().unwrap();
    assert_eq!(rest.len(), pending.len() - half.len());
    device.ack_pushed(&ids).unwrap();
    assert!(device.unacked_local().unwrap().is_empty());
    assert!(device.cursors().unwrap().pending_push.is_empty());
    // The acknowledged mark did not move back.
    assert!(device.cursors().unwrap().acked_local >= Some(Hlc::new(T0 + 10, 0, dev(1))));
}

#[test]
fn a_current_server_snapshot_gets_nothing_back() {
    let tmp = TempDir::new().unwrap();
    let server = open(&tmp.path().join("server"), 9, small());
    let device = open(&tmp.path().join("device"), 1, device_opts());
    let ops = device
        .append_local_at(T0, vec![set_op("m", "summary", json!("x"))])
        .unwrap();
    server.append_received(&ops).unwrap();
    device
        .ack_pushed(&ops.iter().map(|op| op.id).collect())
        .unwrap();
    server.compact_at(T0 + 100 * DAY).unwrap();
    let outcome = device
        .rebootstrap_at(T0 + 100 * DAY, server.snapshot().unwrap(), 1)
        .unwrap();
    assert!(outcome.unacked.is_empty());
    assert!(device.cursors().unwrap().pending_push.is_empty());
}

#[test]
fn rebootstrap_refuses_a_newer_snapshot_and_a_log_that_drops_unsent_ops() {
    let tmp = TempDir::new().unwrap();
    let server = open(&tmp.path().join("server"), 9, small());
    let mut snap = server.snapshot().unwrap();
    let plain = open(&tmp.path().join("plain"), 1, small());
    assert!(plain.rebootstrap_at(T0, snap.clone(), 1).is_err());
    let device = open(&tmp.path().join("device"), 1, device_opts());
    snap.v = SNAPSHOT_FORMAT_VERSION + 1;
    assert!(device.rebootstrap_at(T0, snap.clone(), 1).is_err());
    snap.v = SNAPSHOT_FORMAT_VERSION;
    assert!(device.rebootstrap_at(T0, snap, 1).is_ok());
}

#[test]
fn readers_hold_a_shared_lock_against_rotation_and_compaction() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let mut written = Vec::new();
    for i in 0..20u64 {
        written.extend(
            log.append_local_at(T0 + i, vec![set_op("m", "summary", json!(i))])
                .unwrap(),
        );
    }
    let expected = log.fold().unwrap();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reader = {
        let log = log.clone();
        let stop = stop.clone();
        let expected_live = expected.memories.contains_key("m");
        std::thread::spawn(move || {
            let mut reads = 0;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let state = log.fold().unwrap();
                assert_eq!(state.memories.contains_key("m"), expected_live);
                reads += 1;
            }
            reads
        })
    };
    for i in 20..120u64 {
        log.append_local_at(T0 + i * DAY, vec![set_op("m", "summary", json!(i))])
            .unwrap();
        if i % 10 == 0 {
            log.compact_at(T0 + i * DAY).unwrap();
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(reader.join().unwrap() > 0);
}

#[test]
fn the_deepest_accepted_value_still_folds_into_a_readable_snapshot() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let depth = engram_types::sync::MAX_VALUE_DEPTH;
    let deep: Value = serde_json::from_str(&("[".repeat(depth) + &"]".repeat(depth))).unwrap();
    let mut link_attrs = Map::new();
    link_attrs.insert("note".into(), deep.clone());
    log.append_local_at(
        T0,
        vec![
            set_op("m", "summary", deep.clone()),
            OpBody::LinkPut {
                mem: "m".into(),
                key: LinkKey {
                    to: "t".into(),
                    kind: "supports".into(),
                    store: None,
                },
                attrs: link_attrs,
            },
        ],
    )
    .unwrap();
    let before = log.fold().unwrap();
    log.compact_at(T0 + 100 * DAY).unwrap();
    assert_eq!(log.fold().unwrap(), before);
}

#[test]
fn acknowledging_by_id_never_skips_an_op_appended_with_an_older_hlc() {
    let tmp = TempDir::new().unwrap();
    let opts = OplogOptions {
        keep_unacked_local: true,
        ..small()
    };
    let log = open(&tmp.path().join("oplog"), 1, opts);
    // Stamped in the past before the first acknowledgement.
    let old = log
        .append_local_stamped(vec![(Some(T0), set_op("a", "summary", json!(1)))])
        .unwrap();
    let pushed = log.unacked_local().unwrap();
    // Another write lands between the push's read and its answer, with
    // an HLC below the pushed batch's newest.
    let late = log
        .append_local_stamped(vec![(Some(T0 - 5), set_op("b", "summary", json!(2)))])
        .unwrap();
    assert!(late[0].hlc < old[0].hlc);
    let ids = pushed.iter().map(|op| op.id).collect();
    log.ack_pushed(&ids).unwrap();
    // The late op sorts first and was not pushed: nothing is acknowledged.
    assert_eq!(log.unacked_local().unwrap().len(), 2);
    let ids = log
        .unacked_local()
        .unwrap()
        .iter()
        .map(|op| op.id)
        .collect();
    assert_eq!(log.ack_pushed(&ids).unwrap(), Some(old[0].hlc));
    assert!(log.unacked_local().unwrap().is_empty());

    // Once anything is acknowledged, a stamp is ignored: an op dated in
    // the past would sort below the mark.
    let after = log
        .append_local_stamped(vec![(Some(T0 - 10), set_op("c", "summary", json!(3)))])
        .unwrap();
    assert!(after[0].hlc > old[0].hlc);
    assert_eq!(log.unacked_local().unwrap(), after);
}

/// SY-4: the clock of a new log reads 0, and no wall time is before that.
#[test]
fn the_first_memory_of_a_new_log_is_stamped_in_the_past_too() {
    let tmp = TempDir::new().unwrap();
    let log = open(&tmp.path().join("oplog"), 1, small());
    let ops = log
        .append_local_stamped(vec![
            (Some(T0 + 7), set_op("a", "summary", json!(1))),
            (Some(T0), set_op("b", "summary", json!(2))),
            (None, set_op("c", "summary", json!(3))),
        ])
        .unwrap();
    assert_eq!(ops[0].hlc.physical_ms, T0 + 7);
    assert_eq!(ops[1].hlc.physical_ms, T0);
    let now = log.append_local(vec![set_op("a", "summary", json!(4))]);
    assert!(ops[2].hlc > ops[0].hlc);
    assert!(now.unwrap()[0].hlc > ops[2].hlc);
}

#[test]
fn a_snapshot_that_carries_a_ledger_op_folds_it_on_read() {
    // An older binary carried `ledger` ops verbatim as an unknown kind.
    let mut fields = Map::new();
    fields.insert("note".into(), json!("kept"));
    let at = Hlc::new(T0, 0, dev(1));
    let op = Op::new(
        at,
        store(),
        OpBody::Record {
            ns: "ledger".into(),
            key: "s1".into(),
            at,
            fields,
            remove: false,
        },
    );
    let mut old = StoreState::default();
    old.carried.insert(op.id, op.clone());
    let text = serde_json::to_string(&old).unwrap();
    let read: StoreState = serde_json::from_str(&text).unwrap();
    assert!(
        read.carried.is_empty(),
        "a known record kind is not carried"
    );
    let mut seen = StoreState::default();
    seen.apply(&op);
    assert_eq!(read, seen, "the snapshot reads as the op folded");
}

/// What a memory reads as: values, links, elements and challenges, without
/// the HLCs.
fn visible(m: &MemoryState) -> String {
    let sets: Vec<(String, Vec<&str>)> = m
        .sets
        .keys()
        .map(|s| (s.clone(), m.set_elems(s)))
        .filter(|(_, e)| !e.is_empty())
        .collect();
    format!(
        "{:?} {:?} {:?} {:?}",
        m.values(),
        m.present_links(),
        sets,
        m.present_challenges()
    )
}

#[test]
fn recreated_ops_at_their_own_hlcs_rebuild_the_memory_and_lose_to_newer_writes() {
    for seed in 0..200 {
        let mut g = Gen(seed);
        let ops = op_set(&mut g, 60);
        let state = fold_of(&ops);
        for (id, m) in state.live() {
            let again = StoreState::recreate_ops_at(m, id, |hlc, body| Op::new(hlc, store(), body));
            // Into an empty store: the same memory.
            let rebuilt = fold_of(&again);
            assert_eq!(
                visible(&rebuilt.memories[id]),
                visible(m),
                "seed {seed} {id}"
            );
            // Into the store it came from: nothing changes.
            let mut replayed = state.clone();
            replayed.apply_all(&again);
            assert_eq!(
                visible(&replayed.memories[id]),
                visible(m),
                "seed {seed} {id}"
            );
        }
    }
    // A write newer than the recreated state keeps its value.
    let create = mk(
        (T0, 0, 1),
        OpBody::Create {
            mem: "m".into(),
            fields: json!({"summary": "old"}).as_object().unwrap().clone(),
        },
    );
    let edit = mk((T0 + 5, 0, 2), set_op("m", "summary", json!("newer")));
    let state = fold_of([&create]);
    let again = StoreState::recreate_ops_at(&state.memories["m"], "m", |hlc, body| {
        Op::new(hlc, store(), body)
    });
    let mut target = fold_of([&edit]);
    target.apply_all(&again);
    assert_eq!(target.memories["m"].values()["summary"], json!("newer"));
}

#[test]
fn a_rewind_keeps_the_state_at_the_cut_and_refuses_a_cut_the_snapshot_passed() {
    let tmp = TempDir::new().unwrap();
    let device = open(&tmp.path().join("device"), 1, device_opts());
    let create = |mem: &str| OpBody::Create {
        mem: mem.into(),
        fields: json!({"summary": mem}).as_object().unwrap().clone(),
    };
    device.append_local_at(T0, vec![create("a")]).unwrap();
    device
        .append_local_at(
            T0 + 10,
            vec![
                create("b"),
                set_op("a", "summary", json!("later")),
                OpBody::Record {
                    ns: "ledger".into(),
                    key: "s1".into(),
                    at: Hlc::new(T0 + 10, 0, dev(1)),
                    fields: json!({"note": "kept"}).as_object().unwrap().clone(),
                    remove: false,
                },
            ],
        )
        .unwrap();
    device.advance_pulled_seq(5).unwrap();
    let cut = Hlc::new(T0 + 5, u16::MAX, DeviceId([0xff; 8]));
    let state = device.rewind_to(cut).unwrap();
    assert_eq!(device.fold().unwrap(), state);
    let live: Vec<&String> = state.live().map(|(k, _)| k).collect();
    assert_eq!(live, ["a"]);
    assert_eq!(state.memories["a"].values()["summary"], json!("a"));
    assert!(device.cursors().unwrap().pulled_seq.is_none());
    assert!(device.unacked_local().unwrap().is_empty());
    // Records are kept whatever their time; the snapshot's cut covers them.
    assert_eq!(state.records.len(), 1, "{:?}", state.records);
    let snap_cut = device.snapshot_cut().unwrap().unwrap();
    assert!(snap_cut > cut, "{snap_cut:?}");
    assert_eq!(
        snapshot_cut_in(&tmp.path().join("device")).unwrap(),
        Some(snap_cut)
    );
    // The snapshot now folds a record after the cut: the same cut again, or
    // an earlier one, is refused and changes nothing.
    assert!(device.rewind_to(cut).is_err());
    let before = Hlc::new(T0 - 1, 0, dev(1));
    assert!(device.rewind_to(before).is_err());
    assert_eq!(device.fold().unwrap(), state);
}

/// The clock file holds two copies of one reading: a write torn between
/// the old and the new bytes, or a one-reading file, is no clock.
#[test]
fn a_torn_clock_line_reads_as_no_clock() {
    let old = Hlc::new(1_765_000_000_999, 3, dev(1));
    let new = Hlc::new(1_765_000_001_000, 0, dev(1));
    let line = |h: Hlc| format!("{:<127}\n", format!("{h} {h}"));
    let (old_line, new_line) = (line(old), line(new));
    assert_eq!(super::parse_clock_line(&new_line), Some(new));
    assert_eq!(super::parse_clock_line(&format!("{new}\n")), None);
    for cut in 1..new_line.len() {
        let torn = format!("{}{}", &new_line[..cut], &old_line[cut..]);
        if let Some(h) = super::parse_clock_line(&torn) {
            assert!(h == old || h == new, "cut {cut}: {h}");
        }
    }
}
