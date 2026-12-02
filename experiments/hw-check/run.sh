#!/bin/bash
# Cross-hardware check: Burn and ONNX Runtime on the same inputs, same host.
# Needs the default models staged (experiments/inference-engines/stage_models.sh)
# and: pip install onnxruntime==1.24.2 tokenizers numpy
set -euo pipefail
cd "$(dirname "$0")/../.."
CACHE="${CACHE:-$HOME/.cache/engramdb/models}"
OUT="${OUT:-$PWD/hw-out}"
THREADS="${THREADS:-$(nproc)}"
mkdir -p "$OUT"
export RAYON_NUM_THREADS="$THREADS" ENGRAMDB_BURN_THREADS="$THREADS"
cargo build --release -p engram-burn --examples
B=target/release/examples
echo "== Burn"
ITERS=3 $B/burn_bench 2>&1 | grep -vE '^  '
ONLY=dump OUT="$OUT/burn_vectors.json" $B/burn_bench >/dev/null
$B/nli_parity > "$OUT/nli.json"
$B/rerank_parity > "$OUT/rerank.json"
$B/t5_parity > "$OUT/t5.json"
echo "== ONNX Runtime"
python3 experiments/hw-check/ort_side.py "$CACHE" "$OUT" "$THREADS"
