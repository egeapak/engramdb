#!/bin/sh
# Downloads the model files with curl (hf-hub's rustls rejects the web
# sandbox's proxy CA, see CLAUDE.md) and the official ONNX Runtime 1.24.2
# shared library (the pyke prebuilt mis-executes quantized models on
# AVX-512/AMX hosts, so it must not be used for timing or agreement runs).
set -eu
cd "$(dirname "$0")"
HF=https://huggingface.co

mkdir -p models/xenova/onnx models/st
for f in onnx/model_uint8.onnx onnx/model.onnx tokenizer.json config.json; do
  [ -s "models/xenova/$f" ] || curl -sSfL -o "models/xenova/$f" "$HF/Xenova/all-MiniLM-L12-v2/resolve/main/$f"
done
for f in model.safetensors tokenizer.json config.json; do
  [ -s "models/st/$f" ] || curl -sSfL -o "models/st/$f" "$HF/sentence-transformers/all-MiniLM-L12-v2/resolve/main/$f"
done

case "$(uname -m)" in aarch64|arm64) ARCH=aarch64 ;; *) ARCH=x64 ;; esac
ORT=onnxruntime-linux-$ARCH-1.24.2
# Set ORT_DYLIB_PATH to skip the download (for example to the library the
# onnxruntime Python wheel ships, `onnxruntime/capi/libonnxruntime.so.<v>`).
if [ -z "${ORT_DYLIB_PATH:-}" ] && [ "$(uname -s)" = Linux ] && [ ! -e "models/$ORT/lib/libonnxruntime.so" ]; then
  curl -sSfL "https://github.com/microsoft/onnxruntime/releases/download/v1.24.2/$ORT.tgz" | tar -xz -C models
fi
ls -l models/xenova/onnx models/st
