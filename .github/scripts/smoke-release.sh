#!/usr/bin/env bash
# Run a built `engramdb` binary through every path that loads a local model
# and fail if any of them fails or kills the process.
#
#   smoke-release.sh <path-to-engramdb> [<expected-version>]
#
# Why this exists. The release profile is `panic = "abort"` and is built with
# fat LTO (thin LTO on macOS, see release.yml's build-arm), and the local
# inference engine (crates/engram-burn) picks its kernels at run time from
# the CPU it runs on. A dev-profile test on one CI
# runner sees neither. So release.yml runs this script against every release
# binary, on its own target's runner.
#
# What it checks:
#   - every command exits with a code from the short list it is allowed
#     (so a signal, a panic's 101, or Windows' fast-fail code all fail it,
#     whatever the platform reports them as);
#   - the embedding model really loads on the local engine (`stats`), no
#     command warns that NLI, the reranker or T5 failed to load, and the
#     memory `add` stores is found again by `query` in both modes;
#   - the config this script writes was accepted (a rejected config file is
#     ignored with a warning, which would silently test the defaults).
#
# The models are downloaded into the runner's real model cache on first use.
set -euo pipefail

bin=""
expected_version=""
for arg in "$@"; do
  case "$arg" in
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *)
      if [ -z "$bin" ]; then bin=$arg
      elif [ -z "$expected_version" ]; then expected_version=$arg
      else echo "unexpected argument: $arg" >&2; exit 2
      fi ;;
  esac
done
if [ -z "$bin" ]; then
  echo "usage: $0 <path-to-engramdb> [<expected-version>]" >&2
  exit 2
fi
if [ ! -f "$bin" ]; then
  echo "::error::no binary at $bin" >&2
  exit 2
fi
# Absolute, because every command below runs from a scratch project directory.
bin="$(cd "$(dirname "$bin")" && pwd)/$(basename "$bin")"

work=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/engramdb-smoke.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/data" "$work/config" "$work/runtime" "$work/project"
chmod 700 "$work/runtime"

# Nothing here may touch the runner's (or a developer's) real stores, registry
# or daemon. The model cache is left alone on purpose; see the header.
export ENGRAMDB_DATA_DIR="$work/data"
export ENGRAMDB_CONFIG_DIR="$work/config"
export ENGRAMDB_REGISTRY_PATH="$work/registry.json"
export ENGRAMDB_IN_PROCESS=1
export ENGRAMDB_DAEMON_SOCKET="$work/runtime/d.sock"
# `auto` falls back to Ollama when the local model fails to load; `burn` keeps
# every attempt on the engine under test.
export ENGRAMDB_EMBEDDING_BACKEND=burn
export RUST_BACKTRACE=0
export NO_COLOR=1
unset ENGRAMDB_OFFLINE ENGRAMDB_MODEL_CACHE_DIR CLAUDE_SESSION_ID MCP_SESSION_ID
failures=0
out="$work/stdout"
err="$work/stderr"
all_err="$work/all-stderr"
: > "$all_err"

fail() {
  echo "::error::$*" >&2
  failures=$((failures + 1))
}

# run "<allowed exit codes, space separated>" "<label>" <args to engramdb...>
# Reads stdin from $stdin_file when set. Leaves stdout in $out, stderr in $err.
stdin_file=""
run() {
  local allowed=$1 label=$2 code=0
  shift 2
  echo "--- engramdb $label"
  if [ -n "$stdin_file" ]; then
    "$bin" "$@" < "$stdin_file" > "$out" 2> "$err" || code=$?
  else
    "$bin" "$@" < /dev/null > "$out" 2> "$err" || code=$?
  fi
  cat "$err" >> "$all_err"
  local ok=0 a
  for a in $allowed; do
    [ "$code" = "$a" ] && ok=1
  done
  if [ "$ok" = 1 ]; then
    echo "    exit $code"
  else
    # 134 = SIGABRT (128 + 6): what `panic = "abort"` produces on Unix.
    fail "\`engramdb $label\` exited $code (allowed: $allowed). A code of 134 or another value above 128 means the process was killed by a signal."
    echo "    stdout:"; sed 's/^/      /' "$out"
    echo "    stderr:"; sed 's/^/      /' "$err"
  fi
  # A config file that fails to parse is ignored with a warning and every
  # setting falls back to its default, which would quietly turn NLI off.
  if grep -q 'ignoring config file' "$err"; then
    fail "the config this script writes was rejected; update the [nli] block below to match crates/engram-types/src/config.rs (NliConfig)."
    sed 's/^/      /' "$err"
  fi
}

cd "$work/project"

# 1. Starts at all, and reports the right version.
run "0" "--version" --version
# `tr`: a Windows binary ends its lines with CR LF.
version_line=$(head -n 1 "$out" | tr -d '\r')
echo "    $version_line"
if [ -n "$expected_version" ] && [ "$version_line" != "engramdb $expected_version" ]; then
  fail "--version printed '$version_line', expected 'engramdb $expected_version'"
fi

# 2. doctor runs with and without a store. Exit 1 is doctor's own "a check
#    failed" (here: no store yet).
run "0 1" "doctor (before init)" --format plain doctor
run "0" "init" --format plain init
run "0 1" "doctor" --format plain doctor

# 3. A store with every model-backed subsystem switched on. Embeddings (the
#    `burn` backend forced above), the reranker and the T5 title model are on
#    by default; NLI is the one that needs a config entry. All five fields are
#    required by `NliConfig`; `run` fails if the file is rejected.
cat >> .engramdb/config.toml <<'TOML'

[nli]
enabled = true
model = "Xenova/nli-deberta-v3-xsmall"
contradiction_threshold = 0.7
max_comparisons = 10
similarity_threshold = 0.3
TOML

# 4. The write path: embedding + T5 title + NLI on create.
run "0" "add" --format plain add -t convention \
  -s "Deploys use the zebrafish pipeline" \
  "Run the zebrafish pipeline before every deploy."
id=$(sed -n 's/^Created memory \([0-9a-f-]\{36\}\).*$/\1/p' "$out" | head -n 1)
if [ -z "$id" ]; then
  fail "add did not print 'Created memory <id>'"
  sed 's/^/      /' "$out"
fi
# 5. The read path: query embedding + reranker, in both modes. The memory
#    must come back either way.
for mode in filter rank; do
  run "0" "query --mode $mode" --format plain query --mode "$mode" zebrafish
  if ! grep -q 'zebrafish' "$out"; then
    fail "query --mode $mode did not return the memory just added"
    sed 's/^/      /' "$out"
  fi
done

if [ -n "$id" ]; then
  run "0" "get" --format plain get "$id"
  # 6. Re-embed on update.
  run "0" "update" --format plain update "$id" -c "Run the zebrafish pipeline twice before every deploy."
fi

# 7. Rebuild paths, and proof the embedding model loaded on the local engine
#    (without it every check above passes on keyword search alone).
run "0" "reindex" --format plain reindex
run "0" "reindex --embeddings-only" --format plain reindex --embeddings-only
run "0" "stats" --format plain stats
if ! grep -q 'on the local engine' "$out"; then
  fail "stats does not report the embedding model as available on the local engine"
  sed 's/^/      /' "$out"
fi
run "0 1" "doctor (after add)" --format plain doctor

# 8. The UserPromptSubmit hook loads the embedding model in the hook process
#    (no daemon here). A hook must exit 0 whatever happens: Claude Code treats
#    anything else as a failed hook.
printf '%s\n' '{"session_id":"smoke-session","hook_event_name":"UserPromptSubmit","prompt":"how does the zebrafish pipeline work?"}' > "$work/hook.json"
stdin_file="$work/hook.json"
run "0" "hook user-prompt-submit" hook user-prompt-submit
stdin_file=""

# 9. NLI, the reranker and T5 only warn when they fail to load, and the
#    commands carry on without them. Any such warning on any command fails
#    the run, so every model is proven to load on this target.
if grep -Eq 'unavailable|init failed|embeddings disabled' "$all_err"; then
  fail "a model failed to load:"
  grep -E 'unavailable|init failed|embeddings disabled' "$all_err" | sort -u | sed 's/^/      /'
fi

echo
if [ "$failures" -gt 0 ]; then
  echo "::error::$failures smoke check(s) failed for $bin"
  exit 1
fi
echo "OK: $bin runs every smoke command with its local models."
