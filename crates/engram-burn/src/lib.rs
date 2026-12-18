//! Pure-Rust inference for EngramDB's models on [Burn](https://burn.dev),
//! replacing ONNX Runtime.
//!
//! The models read their weights from the same ONNX files ONNX Runtime runs
//! ([`onnx`]), so downloads, the model cache and the integrity digests do not
//! change. For the uint8 files, the integer arithmetic of ONNX Runtime's
//! `DynamicQuantizeLinear` + `MatMulInteger` is reproduced ([`kernels`]),
//! with one difference: quantization ranges are taken per text, not per
//! batch, so a text's vector does not depend on the batch it is in. The
//! vectors agree with ONNX Runtime's as closely as ONNX Runtime's own agree
//! across batch sizes (`docs/contributors/burn-inference.md`).
//!
//! The uint8 forward pass runs on this crate's own kernels and thread team
//! ([`bert`], [`team`]); Burn's tensor API (Flex backend) runs the fp32
//! reference path (`model.onnx`), which the examples and
//! `experiments/inference-engines` compare against. That path is behind the
//! `fp32-reference` feature, off by default: Burn's Flex backend pulls in
//! `gemm-f16`, which does not build for ARM Linux targets without the
//! `fp16` CPU feature, and EngramDB itself only runs the uint8 models.
//!
//! This crate is a leaf: it depends on no other EngramDB crate.

pub mod bert;
pub mod embed;
pub use engram_kernels::kernels;
pub(crate) mod layers;
pub mod nli;
pub mod onnx;
pub mod profile;
pub mod rerank;
pub(crate) mod steps;
pub mod t5;
pub use engram_kernels::team;
#[cfg(feature = "fp32-reference")]
pub mod tensor;

pub use bert::{Bert, BertConfig};
pub use embed::{Embedder, Pooling};
