#!/usr/bin/env python3
"""Fail when engram-storage's public API names a storage-engine type (heed, LMDB, or the removed LanceDB, Arrow and DataFusion).

Run from the repository root:

    python3 .github/scripts/check_storage_api.py              # the CI gate
    python3 .github/scripts/check_storage_api.py --self-test  # test the scanner

Why: the storage engine (LMDB through heed, LanceDB before 0.11) stays inside one crate. Every crate above
`engram-storage` must reach storage through our own types, so that the engine
can change inside one crate. This scan keeps the seam closed.

How it reads a file. Comments are removed and string and char literals are
emptied first, so neither a brace nor a type name inside them counts. Then:

  - Skipped: `test_support.rs` (a test-only module behind the `test-support`
    feature), and the bodies of modules gated on `#[cfg(test)]` or
    `#[cfg(any(test, ...))]` (a module gated on `feature = "test-support"`
    that way is skipped too, for the same reason as `test_support.rs`).
  - Public: an item declared with a bare `pub` (not `pub(crate)`,
    `pub(super)` or `pub(in ..)`), with or without attributes in front on the
    same line. For such an item the scanner reads its signature, from `pub` to
    the first `{` or `;` at bracket depth zero. For a `pub struct` it also
    reads every bare `pub` field in its body; for a `pub enum` and a
    `pub trait` the whole body (every variant, every method signature and
    default body, every associated type).
  - Trait impls: the header of every `impl ... for ...` and the
    `type X = ...;` lines in its body, wherever the impl is. An impl of a
    foreign trait for a crate-private type would also fail here; none exists.

A signature fails when it names:

  - a path into `lancedb`, `lance`, `lance_*`, `arrow`, `arrow_*` or
    `datafusion*`, `heed*` or `lmdb*` (`lancedb::Table`, `arrow_array::RecordBatch`, ...), or one
    of those crates as a whole (`pub use lancedb;`, `pub extern crate ...`);
  - a bare name from `ALWAYS_BANNED`;
  - a capitalized name the same file imports from one of those crates
    (`use arrow_array::FixedSizeListArray;`), under its `as` rename if it has
    one, or a crate-private `type` alias of a banned type in the same file.

Declared limits: it reads text, not types. It does not see items a macro
generates, an alias or import declared in another file, or a glob import
(`use lancedb::*`). A `pub` method inside an `impl` of a crate-private type is
checked as if it were public (stricter than needed). The definitive check
would be rustdoc JSON, which needs a nightly flag and a full build of the
crate's dependencies; this scan runs in seconds with no toolchain.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path("crates/engram-storage/src")
SKIP_FILES = {"test_support.rs"}

# `lance_index` is excluded: it was this crate's own module name (the
# `lance-index` crate is not a direct dependency). `backend::lance::` paths are
# ours too; the `(?<!::)` lookbehind below keeps them out.
CRATE = r"(?:lancedb|lance(?!_index\b)(?:_\w+)?|arrow(?:_\w+)?|datafusion(?:_\w+)?|heed(?:_\w+)?|lmdb(?:_\w+)?)"
BANNED_PATH = re.compile(r"(?<!crate::)(?<!super::)(?<!self::)(?<!::)\b" + CRATE + r"::")
WHOLE_CRATE = re.compile(r"^\s*pub\s+(?:use|extern\s+crate)\s+(?:::)?" + CRATE + r"\b(?!::)")
ALWAYS_BANNED = {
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

ATTRS = r"(?:#\[[^\]]*\]\s*)*"
PUB_ITEM = re.compile(
    r"^\s*" + ATTRS + r"pub\s+(?:(?:async|const|unsafe|extern(?:\s+\"[^\"]*\")?)\s+)*"
    r"(fn|struct|enum|type|use|trait|static|const|mod|union|crate)\b"
)
IMPL_FOR = re.compile(r"^\s*(?:unsafe\s+)?impl\b.*\bfor\b")
TEST_MOD = re.compile(r"^\s*#\[cfg\((?:any\()?\s*test")
USE_STMT = re.compile(r"\buse\s+(?:::)?(" + CRATE + r")::([^;]*);", re.S)
ALIAS = re.compile(r"\btype\s+([A-Z]\w*)\s*(?:<[^=]*>)?\s*=\s*([^;]*);", re.S)


def clean(text: str) -> str:
    """Drop comments, empty string and char literals; keep line breaks."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
            continue
        if text.startswith("/*", i):
            depth = 0
            while i < n:
                if text.startswith("/*", i):
                    depth += 1
                    i += 2
                elif text.startswith("*/", i):
                    depth -= 1
                    i += 2
                    if depth == 0:
                        break
                else:
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
            continue
        raw = re.match(r'b?r(#*)"', text[i:]) if c in "br" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")) else None
        if raw:
            end = '"' + raw.group(1)
            j = text.find(end, i + raw.end())
            j = n if j < 0 else j + len(end)
            out.append('""' + "\n" * text.count("\n", i, j))
            i = j
            continue
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append('""' + "\n" * text.count("\n", i, j))
            i = j + 1
            continue
        if c == "'":
            m = re.match(r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]+\}|.)|[^\\'\n])'", text[i:])
            if m:
                out.append("' '")
                i += m.end()
                continue
        out.append(c)
        i += 1
    return "".join(out)


def block_end(lines: list[str], start: int) -> int:
    """The line where the brace block opened at or after `start` closes."""
    depth = 0
    opened = False
    for k in range(start, len(lines)):
        for c in lines[k]:
            if c == "{":
                depth += 1
                opened = True
            elif c == "}":
                depth -= 1
                if opened and depth == 0:
                    return k
        if not opened and ";" in lines[k]:
            return k
    return len(lines) - 1


def signature(lines: list[str], start: int) -> tuple[str, bool]:
    """The item's text from `start` to the first `{`/`;` at depth 0, and
    whether it ended at a `{`."""
    depth = 0
    buf = []
    for line in lines[start : start + 60]:
        for c in line:
            if c in "(<[":
                depth += 1
            elif c in ")>]":
                depth -= 1
            elif depth <= 0 and c in "{;":
                return "".join(buf), c == "{"
            buf.append(c)
        buf.append(" ")
    return "".join(buf), False


def body(lines: list[str], start: int) -> str:
    """The text inside the item's first brace block."""
    text = " ".join(lines[start : block_end(lines, start) + 1])
    a = text.find("{")
    b = text.rfind("}")
    return text[a + 1 : b] if a >= 0 and b > a else ""


def split_top(text: str) -> list[str]:
    """Split on commas at bracket depth zero."""
    parts, buf, depth = [], [], 0
    for c in text:
        if c in "(<[{":
            depth += 1
        elif c in ")>]}":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(c)
    parts.append("".join(buf))
    return parts


def test_module_ranges(lines: list[str]) -> list[tuple[int, int]]:
    """Line ranges of `#[cfg(test)] mod x { .. }` bodies (brace matched)."""
    ranges = []
    i = 0
    while i < len(lines):
        if not TEST_MOD.match(lines[i]):
            i += 1
            continue
        j = i + 1
        while j < len(lines) and lines[j].strip().startswith("#["):
            j += 1
        if j >= len(lines) or not re.match(r"^\s*(pub(\([^)]*\))?\s+)?mod\s+\w+\s*\{", lines[j]):
            i += 1
            continue
        k = block_end(lines, j)
        ranges.append((i, k))
        i = k + 1
    return ranges


def banned_names(text: str) -> set[str]:
    """`ALWAYS_BANNED`, plus the capitalized names this file imports from a
    banned crate (under their rename), plus crate-private aliases of them."""
    names = set(ALWAYS_BANNED)
    for m in USE_STMT.finditer(text):
        tree = re.sub(r"\s+", " ", m.group(2))
        for leaf in re.split(r"[{},]", tree):
            leaf = leaf.strip()
            if not leaf or leaf == "*":
                continue
            rename = re.search(r"\bas\s+(\w+)\s*$", leaf)
            name = rename.group(1) if rename else leaf.split("::")[-1].strip()
            if name[:1].isupper():
                names.add(name)
    # Aliases may chain: repeat until nothing new is found.
    while True:
        pattern = name_pattern(names)
        new = {
            m.group(1)
            for m in ALIAS.finditer(text)
            if m.group(1) not in names and (BANNED_PATH.search(m.group(2)) or pattern.search(m.group(2)))
        }
        if not new:
            return names
        names |= new


def name_pattern(names: set[str]) -> re.Pattern[str]:
    # A bare name only: `toml::Table` is another crate's type of the same name.
    return re.compile(r"(?<!::)\b(" + "|".join(sorted(names)) + r")\b")


def scan_text(name: str, text: str) -> list[str]:
    text = clean(text)
    lines = text.splitlines()
    skip = test_module_ranges(lines)
    pattern = name_pattern(banned_names(text))
    found = []

    def check(n: int, sig: str) -> None:
        if BANNED_PATH.search(sig) or pattern.search(sig):
            found.append(f"{name}:{n + 1}: {' '.join(sig.split())[:160]}")

    for n, line in enumerate(lines):
        if any(a <= n <= b for a, b in skip):
            continue
        if WHOLE_CRATE.match(line):
            found.append(f"{name}:{n + 1}: {line.strip()[:160]}")
            continue
        item = PUB_ITEM.match(line)
        if item:
            kind = item.group(1)
            if kind == "mod":
                continue
            sig, braced = signature(lines, n)
            check(n, sig)
            if not braced:
                continue
            inner = body(lines, n)
            if kind == "struct":
                for field in split_top(inner):
                    if re.match(r"^\s*" + ATTRS + r"pub\s", field):
                        check(n, field)
            elif kind in ("enum", "trait", "union"):
                check(n, inner)
            continue
        if IMPL_FOR.match(line):
            sig, braced = signature(lines, n)
            check(n, sig)
            if braced:
                for m in re.finditer(r"\btype\s+\w+\s*=\s*([^;]*);", body(lines, n)):
                    check(n, m.group(0))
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
    ("pub struct S {\n    pub extra: toml::Table,\n}", False),
    ("pub fn f(&self) -> Vec<crate::lance_index::IndexDigest> {", False),
    ("pub use lance_index::{FilterProjection, IndexForFiltering};", False),
    ("pub fn f(&self) -> lance_linalg::distance::DistanceType {", True),
    (
        "#[cfg(test)]\nmod tests {\n    pub fn helper(c: &Connection) {}\n}\npub fn after(c: &Connection) {}",
        True,
    ),
    ("#[cfg(test)]\nmod tests {\n    pub fn helper(c: &Connection) {}\n}", False),
    # Holes the first version had (PR 252 review).
    ("pub enum E {\n    Io(std::io::Error),\n    Lance(lancedb::Error),\n}", True),
    ("pub enum E {\n    Io(std::io::Error),\n}", False),
    ("impl From<lancedb::Error> for StorageError {\n    fn from(e: lancedb::Error) -> Self { todo!() }\n}", True),
    ("impl std::ops::Deref for X {\n    type Target = Table;\n    fn deref(&self) -> &Table { &self.0 }\n}", True),
    ("impl std::fmt::Display for X {\n    fn fmt(&self, f: &mut Formatter) -> Result { let t: Table = x; }\n}", False),
    ("pub trait T {\n    fn table(&self) -> Table;\n}", True),
    ("pub trait T {\n    type Row = arrow_array::RecordBatch;\n}", True),
    ("#[must_use] pub fn f(t: Table) {}", True),
    ("pub struct S { pub t: Table }", True),
    ("pub struct S { t: Table, pub n: u32 }", False),
    ("pub(crate) struct S {\n    pub vectors: FixedSizeListArray,\n}\nuse arrow_array::FixedSizeListArray;", False),
    ("use arrow_array::FixedSizeListArray;\npub fn v(&self) -> &FixedSizeListArray {", True),
    ("use lancedb::{connect, Connection};\npub fn f(connect: u32) {}", False),
    ("pub use lancedb;", True),
    ("pub fn env(&self) -> &heed::Env<heed::WithoutTls> {", True),
    ("pub fn sys() -> lmdb_master_sys::MDB_env {", True),
    ("pub use arrow_array as arrow;", True),
    ("pub extern crate lancedb;", True),
    ("use lancedb::Table as LTable;\npub fn f() -> LTable {}", True),
    ("type Inner = lancedb::Table;\npub fn f() -> Inner {}", True),
    ("type A = lancedb::Table;\ntype B = Vec<A>;\npub fn f() -> B {}", True),
    ("pub union U { a: u32 }", False),
    ("pub union U { a: lancedb::Table }", True),
    (
        '#[cfg(test)]\nmod tests {\n    fn x() { let s = "{"; }\n}\npub fn after(c: &Connection) {}',
        True,
    ),
    ("pub fn f() {\n    let c = '{';\n}\npub fn g(c: &Connection) {}", True),
    ("pub fn f<'a>(x: &'a str) -> &'a str { x }", False),
    ("/* pub fn f(c: &Connection) {} */\npub fn g() {}", False),
    ('pub fn f() -> &\'static str { r#"Table"# }', False),
    (
        "#[cfg(any(test, feature = \"test-support\"))]\npub mod helpers {\n    pub fn f(c: &Connection) {}\n}",
        False,
    ),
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
        print("engram-storage's public API names a storage-engine type (heed, LMDB, LanceDB, Arrow, DataFusion):")
        for f in found:
            print("  " + f)
        print(
            "\nMake the item pub(crate), or take/return one of our own types. "
            "See .github/scripts/check_storage_api.py."
        )
        return 1
    print("engram-storage's public API names no heed, LMDB, LanceDB, Arrow or DataFusion type")
    return 0


if __name__ == "__main__":
    sys.exit(main())
