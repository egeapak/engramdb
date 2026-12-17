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
  # The snapshot `refs/main` names (a commit hash after a real download),
  # else `main`, the name a hand-staged cache uses.
  local rev=main
  if [[ -f "$root/refs/main" ]]; then
    rev="$(tr -d '[:space:]' <"$root/refs/main")"
  fi
  local snap="$root/snapshots/$rev"
  local f fetched=0
  for f in "$@"; do
    [[ -f "$snap/$f" ]] && continue
    echo "downloading: $repo $f"
    mkdir -p "$(dirname "$snap/$f")"
    curl -sSfL --retry 4 -o "$snap/$f.part" \
      "https://huggingface.co/$repo/resolve/main/$f"
    mv "$snap/$f.part" "$snap/$f"
    fetched=1
  done
  if [[ ! -f "$root/refs/main" ]]; then
    mkdir -p "$root/refs"
    printf %s "$rev" >"$root/refs/main"
  fi
  [[ $fetched == 0 ]] && echo "cached: $repo"
  return 0
}

stage Xenova/all-MiniLM-L12-v2 onnx/model_uint8.onnx tokenizer.json config.json \
  special_tokens_map.json tokenizer_config.json
stage Xenova/nli-deberta-v3-xsmall onnx/model_quantized.onnx config.json tokenizer.json
stage jinaai/jina-reranker-v1-turbo-en onnx/model_uint8.onnx config.json tokenizer.json \
  tokenizer_config.json special_tokens_map.json
stage Xenova/t5-small onnx/encoder_model_quantized.onnx onnx/decoder_model_quantized.onnx \
  config.json tokenizer.json
