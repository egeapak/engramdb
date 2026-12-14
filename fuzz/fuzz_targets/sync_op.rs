#![no_main]

use engramdb::storage::oplog::StoreState;
use engramdb::types::sync::Op;
use libfuzzer_sys::fuzz_target;

// Op-log lines arrive from other devices and from the server (§6.2 of the
// server plan), so every byte is someone else's choice. Parsing must never
// panic; an op that parses must serialize and parse back to itself; and the
// fold must not depend on order or duplicates, through a snapshot round trip
// too.

fuzz_target!(|data: &[u8]| {
    let mut ops = Vec::new();
    for line in data.split(|b| *b == b'\n') {
        let Ok(op) = serde_json::from_slice::<Op>(line) else {
            continue;
        };
        let text = serde_json::to_string(&op).expect("an op serializes");
        let back: Op = serde_json::from_str(&text).expect("a written op parses");
        assert_eq!(back, op, "round trip changed the op: {text}");
        ops.push(op);
    }

    let mut forward = StoreState::default();
    forward.apply_all(&ops);
    let mut backward = StoreState::default();
    backward.apply_all(ops.iter().rev());
    backward.apply_all(&ops);
    assert_eq!(forward, backward, "order or duplicates changed the fold");

    let half = ops.len() / 2;
    let mut snap = StoreState::default();
    snap.apply_all(&ops[..half]);
    let snap: StoreState = serde_json::from_str(&serde_json::to_string(&snap).expect("serializes"))
        .expect("a written snapshot parses");
    let mut resumed = snap;
    resumed.apply_all(&ops[half..]);
    assert_eq!(resumed, forward, "a snapshot changed the fold");
});
