#!/usr/bin/env python3
"""Fail when a contributor doc names a source file that does not exist.

Reads every `code span` and code-block line comment of `.claude/CLAUDE.md`
and `docs/contributors/*.md`. A span counts as a path when it ends in a
source extension (`.rs`, `.py`, `.mjs`) or starts with a source folder
(`crates/`, `src/`, ...). It must be a tracked file or folder, or the end of
one, because docs name files relative to their crate
(`src/layout/tests.rs`). Spans with `*`, `<`, `{` or `…` are patterns and are
skipped.

A report of a past measurement keeps the names of its time: those files are
in HISTORICAL and are not read. A single name that is meant to be gone goes
into GONE, with the reason.

Usage: check_doc_paths.py [--self-test]
"""

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

# Dated reports: what was measured, with the code of that day.
HISTORICAL = {
    "docs/contributors/allocation-audit.md",
    "docs/contributors/embedding-analysis.md",
    "docs/contributors/embedding-dimension-eval.md",
    "docs/contributors/embedding-model-alternatives.md",
    "docs/contributors/lmdb-backend-benchmarks.md",
    "docs/contributors/parallelization-simd.md",
    "docs/contributors/prompt-intent-eval.md",
    "docs/contributors/query-latency-profile.md",
    "docs/contributors/turbovec-evaluation.md",
}

# (doc, name): a name the doc says is gone, or that exists only at run time.
GONE = {
    (".claude/CLAUDE.md", "fuzz/target"),  # build output
    (".claude/CLAUDE.md", "fuzz/artifacts"),  # crash inputs, not committed
}

FOLDERS = (
    "src/", "crates/", "benches/", "examples/", "tools/", "xtask/", "fuzz/",
    "docs/", "packaging/", "plugins/", ".github/", ".config/",
)  # fmt: skip
EXTENSIONS = (".rs", ".py", ".mjs")


def names_in(text):
    """(line number, path) of every path a doc names."""
    for number, line in enumerate(text.splitlines(), 1):
        spans = re.findall(r"`([^`\s]+)`", line)
        # "// Do (crates/engram-storage/src/x.rs)" inside a code block
        if line.lstrip().startswith("//"):
            spans += re.findall(r"[\w./-]+/[\w./-]+\.rs\b", line)
        for span in spans:
            if re.search(r"[*<>{}…$]", span) or "://" in span:
                continue
            path = re.sub(r":\d+(-\d+)?$", "", span.split("::")[0]).rstrip("/,.)")
            if path.startswith(FOLDERS) or path.endswith(EXTENSIONS):
                yield number, path


def missing(text, tracked):
    """The named paths that are neither a tracked file or folder nor the end
    of one."""
    ends = set()
    for file in tracked:
        parts = file.split("/")
        for last in range(1, len(parts) + 1):
            for first in range(last):
                ends.add("/".join(parts[first:last]))
    return [(n, p) for n, p in names_in(text) if p.removeprefix("./") not in ends]


def self_test():
    tracked = ["crates/a/src/backend/lmdb/env.rs", "crates/a/src/layout/tests.rs", "README.md"]
    text = "\n".join(
        [
            "`crates/a/src/backend/lmdb/env.rs` and `crates/a/src/backend/lmdb/`",
            "`src/layout/tests.rs`, `env.rs`, `src/layout/tests.rs::a_test`, `env.rs:12`",
            "`crates/a/src/backend/lance/memories.rs`",
            "`parity_tests.rs`",
            "// Do (crates/a/src/backend/lance/edges.rs): push it",
            "`crates/*/gone.rs`, `src/<name>.rs`, `memories.md`, `no/such/folder`",
        ]
    )
    found = missing(text, tracked)
    want = [
        (3, "crates/a/src/backend/lance/memories.rs"),
        (4, "parity_tests.rs"),
        (5, "crates/a/src/backend/lance/edges.rs"),
    ]
    if found != want:
        sys.exit(f"self-test failed:\n got {found}\nwant {want}")
    print("self-test passed")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    docs = [".claude/CLAUDE.md"] + sorted(
        t for t in tracked if re.fullmatch(r"docs/contributors/[^/]+\.md", t)
    )
    gone_docs = HISTORICAL - set(docs)
    if gone_docs:
        sys.exit(f"HISTORICAL names docs that do not exist: {sorted(gone_docs)}")
    failed = False
    for doc in docs:
        if doc in HISTORICAL:
            continue
        for number, path in missing((ROOT / doc).read_text(encoding="utf-8"), tracked):
            if (doc, path) not in GONE:
                print(f"{doc}:{number}: no such file: {path}")
                failed = True
    if failed:
        sys.exit(1)
    print("every path in the contributor docs exists")


if __name__ == "__main__":
    main()
