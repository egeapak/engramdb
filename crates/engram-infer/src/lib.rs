#![forbid(unsafe_code)]
//! Zero-runtime pure-Rust transformer inference using `fearless_simd`,
//! `engram-kernels`, and an offline `.engw` binary weight format.
//!
//! No inference framework (`ort`, `fastembed`, `burn`, `ndarray`) is required:
//! this crate is `#![forbid(unsafe_code)]` and delegates uint8 GEMM + thread
//! team execution to the shared `engram-kernels` crate (AVX2, AVX-VNNI,
//! AVX-512 VNNI, AMX, NEON, `udot`, `i8mm`).

pub mod convert;
pub mod format;
pub mod heads;
pub mod kernels;
pub mod lora;
pub mod onnx_reader;
pub mod relative;
pub mod t5;
pub mod transformer;

pub use convert::{
    convert_bert_classifier_onnx_to_engw, convert_bert_onnx_to_engw, import_bert_classifier_onnx,
    import_bert_onnx, BertJsonConfig, ConvertError, ConvertOptions,
};
pub use format::{DType, EngwHeader, EngwReader, EngwWriter, FormatError, ModelKind, TensorInfo};
pub use heads::{
    causal_attention_bias, softmax3, t5_relative_position_bias, t5_relative_position_bucket,
    ClassifierHead, CrossEncoder, PoolerActivation, PAIR_TOKENS_PER_RUN,
};
pub use kernels::{Epilogue, QuantParams};
pub use lora::{apply_lora_to_linear, HeadKind, HeadOverride, LoraAdapter, LoraEntry, LoraProj};
pub use relative::{RelativePositions, RelativeWeights};
pub use t5::{
    convert_t5_onnx_to_engw, import_t5_onnx, T5Config, T5ConvertOptions, T5DecoderLayer,
    T5EncoderLayer, T5Model,
};
pub use transformer::{
    alibi_bias, alibi_slopes, Activation, EmbeddingTable, Encoder, EncoderConfig, EncoderLayer,
    Linear, LinearScratch, NormKind, NormWeights, Workspace,
};
