#!/usr/bin/env python3
"""Fail when engram-storage's public API names a LanceDB, Arrow or DataFusion type.

Run from the repository root:

    python3 .github/scripts/check_storage_api.py              # the CI gate
    python3 .github/scripts/check_storage_api.py --self-test  # test the scanner

Why: the storage engine is being replaced (LanceDB -> LMDB). Every crate above
`engram-storage` must reach storage through our own types, so that the engine
can change inside one crate. This scan keeps the seam closed.

What counts as public: an item declared with a bare `pub` (not `pub(crate)`,
`pub(super)` or `pub(in ..)`) in `crates/engram-storage/src`, outside a
`#[cfg(test)]` module and outside `test_support.rs` (a test-only module behind
the `test-support` feature). For each such item the scanner reads its
signature, from `pub` to the first `{` or `;` at bracket depth zero, and fails
when that text names a banned type:

  - a path into `lancedb`, `lance`, `lance_*`, `arrow`, `arrow_*` or
    `datafusion*` (`lancedb::Table`, `arrow_array::RecordBatch`, ...);
  - one of the bare names those crates export and this crate imports
    (`Connection`, `Table`, `RecordBatch`, `DfExpr`, `SchemaRef`, ...).

Declared limits: it reads text, not types. A private `type` alias of a banned
type used in a public signature is caught only because aliases are scanned
too when they are `pub`; a private alias is not seen. A struct whose public
field is declared on its own line is scanned field by field.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path("crates/engram-storage/src")
SKIP_FILES = {"test_support.rs"}

# `lance_index` is excluded: it is this crate's own module (the `lance-index`
# crate is not a direct dependency).
BANNED_PATH = re.compile(
    r"(?<!crate::)(?<!super::)(?<!self::)"
    r"\b(?:lancedb|lance(?!_index\b)(?:_\w+)?|arrow(?:_\w+)?|datafusion(?:_\w+)?)::"
)
BANNED_NAMES = {
    "Connection",
    "Table",
    "RecordBatch",
    "RecordBatchReader",
    "RecordBatchIterator",
    "SendableRecordBatchStream",
    "DfExpr",
    "Expr",
    "SchemaRef",
    "Schema",
    "ArrayRef",
    "DataType",
    "Field",
}
# A bare name only: `toml::Table` is another crate's type of the same name.
BANNED_NAME = re.compile(r"(?<!::)\b(" + "|".join(sorted(BANNED_NAMES)) + r")\b")

PUB_ITEM = re.compile(
    r"^\s*pub\s+(?:(?:async|const|unsafe|extern\s+\"C\")\s+)*"
    r"(fn|struct|enum|type|use|trait|static|const|mod)\b"
)
PUB_FIELD = re.compile(r"^\s*pub\s+[A-Za-z_][A-Za-z0-9_]*\s*:")
TEST_MOD = re.compile(r"^\s*#\[cfg\((?:any\()?test")


def strip_comments(line: str) -> str:
    # Good enough for signatures: drop `//` comments, keep string text.
    out = []
    in_str = False
    i = 0
    while i < len(line):
        c = line[i]
        if c == '"' and (i == 0 or line[i - 1] != "\\"):
            in_str = not in_str
        if not in_str and line.startswith("//", i):
            break
        out.append(c)
        i += 1
    return "".join(out)


def signature(lines: list[str], start: int, is_field: bool) -> str:
    """The item's text from `start` to the first `{`/`;` at depth 0 (a field
    ends at a `,` at depth 0 instead)."""
    depth = 0
    buf = []
    for line in lines[start : start + 40]:
        line = strip_comments(line)
        for c in line:
            if c in "(<[":
                depth += 1
            elif c in ")>]":
                depth -= 1
            elif depth <= 0 and (c in "{;" or (is_field and c == ",")):
                return "".join(buf)
            buf.append(c)
        buf.append(" ")
    return "".join(buf)


def test_module_ranges(lines: list[str]) -> list[tuple[int, int]]:
    """Line ranges of `#[cfg(test)] mod x { .. }` bodies (brace matched)."""
    ranges = []
    i = 0
    while i < len(lines):
        if not TEST_MOD.match(lines[i]):
            i += 1
            continue
        # The `mod` line, after any further attributes.
        j = i + 1
        while j < len(lines) and lines[j].strip().startswith("#["):
            j += 1
        if j >= len(lines) or not re.match(r"^\s*(pub(\([^)]*\))?\s+)?mod\s+\w+\s*\{", lines[j]):
            i += 1
            continue
        depth = 0
        k = j
        while k < len(lines):
            code = strip_comments(lines[k])
            depth += code.count("{") - code.count("}")
            if depth <= 0:
                break
            k += 1
        ranges.append((i, k))
        i = k + 1
    return ranges


def scan_text(name: str, text: str) -> list[str]:
    lines = text.splitlines()
    skip = test_module_ranges(lines)
    found = []
    for n, line in enumerate(lines):
        if any(a <= n <= b for a, b in skip):
            continue
        item = PUB_ITEM.match(line)
        field = PUB_FIELD.match(line) if not item else None
        if not item and not field:
            continue
        if item and item.group(1) == "mod":
            continue
        sig = signature(lines, n, is_field=bool(field))
        if BANNED_PATH.search(sig) or BANNED_NAME.search(sig):
            found.append(f"{name}:{n + 1}: {sig.strip()[:160]}")
    return found


def scan() -> list[str]:
    found = []
    for path in sorted(ROOT.rglob("*.rs")):
        if path.name in SKIP_FILES:
            continue
        found += scan_text(str(path), path.read_text(encoding="utf-8"))
    return found


SELF_TEST = [
    # (source, should_fail)
    ("pub async fn open(conn: &Connection) -> Result<()> {", True),
    ("pub fn rows(&self) -> Vec<arrow_array::RecordBatch> {", True),
    ("pub fn f(\n    a: u32,\n    t: lancedb::Table,\n) -> u32 {", True),
    ("pub struct S {\n    pub conn: Arc<Connection>,\n}", True),
    ("pub use lancedb::Connection;", True),
    ("pub type Handle = lancedb::Table;", True),
    ("pub fn to_expr(f: &F) -> Option<DfExpr> {", True),
    ("pub(crate) async fn open(conn: &Connection) -> Result<()> {", False),
    ("pub fn ok(rows: &[EdgeRow]) -> usize {\n    let t: Table = x;\n}", False),
    ("pub struct S {\n    conn: Arc<Connection>,\n}", False),
    ("// pub fn open(conn: &Connection)", False),
    ("pub fn name() -> &'static str { \"Connection\" }", False),
    ("pub extra: toml::Table,", False),
    ("pub fn f(&self) -> Vec<crate::lance_index::IndexDigest> {", False),
    ("pub use lance_index::{FilterProjection, IndexForFiltering};", False),
    ("pub fn f(&self) -> lance_linalg::distance::DistanceType {", True),
    (
        "#[cfg(test)]\nmod tests {\n    pub fn helper(c: &Connection) {}\n}\npub fn after(c: &Connection) {}",
        True,
    ),
    ("#[cfg(test)]\nmod tests {\n    pub fn helper(c: &Connection) {}\n}", False),
]


def self_test() -> int:
    bad = 0
    for i, (src, should_fail) in enumerate(SELF_TEST):
        got = bool(scan_text(f"case{i}", src))
        if got != should_fail:
            bad += 1
            print(f"self-test case {i} wrong (expected fail={should_fail}):\n{src}\n")
    if bad:
        print(f"{bad} self-test case(s) failed")
        return 1
    print(f"all {len(SELF_TEST)} self-test cases pass")
    return 0


def main() -> int:
    if "--self-test" in sys.argv:
        return self_test()
    found = scan()
    if found:
        print("engram-storage's public API names a LanceDB/Arrow/DataFusion type:")
        for f in found:
            print("  " + f)
        print(
            "\nMake the item pub(crate), or take/return one of our own types. "
            "See .github/scripts/check_storage_api.py."
        )
        return 1
    print("engram-storage's public API names no LanceDB, Arrow or DataFusion type")
    return 0


if __name__ == "__main__":
    sys.exit(main())
