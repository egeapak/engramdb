#![no_main]

use libfuzzer_sys::fuzz_target;

use engramdb::storage::memory_file::{parse_memory_file, write_memory_file};
use engramdb::types::MemoryType;

// For any input that parses to a `Memory`, serializing and re-parsing must
// succeed, and re-serializing must be a fixed point. This catches data loss
// and write/parse asymmetry, not just panics.
fuzz_target!(|data: &[u8]| {
    let Ok(s) = std::str::from_utf8(data) else {
        return;
    };
    let Ok(memory) = parse_memory_file(s) else {
        return;
    };

    let written = write_memory_file(&memory).expect("writing a parsed memory must succeed");
    let reparsed =
        parse_memory_file(&written).expect("re-parsing a written memory must succeed");
    let rewritten =
        write_memory_file(&reparsed).expect("writing a re-parsed memory must succeed");

    assert_eq!(written, rewritten, "memory file write is not idempotent");

    // `epistemic` is written only where it says something: a memory of a type
    // from before handoffs whose class is the type's default has no such key
    // (or every older file would be rewritten for nothing). A handoff, and a
    // type this build does not know, always has it, so that no binary has to
    // guess that type's default. Only the region between the first two `---`
    // fences counts; body text may hold the word.
    let always = !reparsed.type_.is_known() || reparsed.type_ == MemoryType::Handoff;
    let expected = always || reparsed.epistemic != reparsed.type_.default_epistemic();
    let frontmatter = written.split("---").nth(1).unwrap_or("");
    let has_key = frontmatter.lines().any(|l| l.starts_with("epistemic:"));
    assert_eq!(has_key, expected, "epistemic key of a {:?}", reparsed.type_);
});
