#!/usr/bin/env bash
# Puts the model files the inference benchmarks read into the EngramDB model
# cache (Hugging Face's layout: refs/main names the snapshot directory), for
# a repository the restored cache does not hold. A repository already in the
# cache is left alone. Used by .github/workflows/codspeed.yml.
#
# The files are checked against the digests in
# crates/engram-models/src/integrity.rs only when the models load through
# EngramDB; the benches load them directly, and only time them.
set -euo pipefail

cache="${ENGRAMDB_MODEL_CACHE_DIR:-$HOME/.cache/engramdb/models}"

stage() {
  local repo="$1"
  shift
  local root="$cache/models--${repo//\//--}"
  if [[ -f "$root/refs/main" ]]; then
    echo "cached: $repo"
    return
  fi
  echo "downloading: $repo"
  mkdir -p "$root/refs" "$root/snapshots/main"
  local f
  for f in "$@"; do
    mkdir -p "$(dirname "$root/snapshots/main/$f")"
    curl -sSfL --retry 4 -o "$root/snapshots/main/$f" \
      "https://huggingface.co/$repo/resolve/main/$f"
  done
  # Written last: a failed download leaves no ref, so a rerun retries.
  printf main >"$root/refs/main"
}

stage Xenova/all-MiniLM-L12-v2 onnx/model_uint8.onnx tokenizer.json config.json \
  special_tokens_map.json tokenizer_config.json
stage Xenova/nli-deberta-v3-xsmall onnx/model_quantized.onnx config.json tokenizer.json
stage jinaai/jina-reranker-v1-turbo-en onnx/model_uint8.onnx config.json tokenizer.json \
  tokenizer_config.json special_tokens_map.json
stage Xenova/t5-small onnx/encoder_model_quantized.onnx onnx/decoder_model_quantized.onnx \
  config.json tokenizer.json
