//! Shared low-level CPU SIMD kernels and spin-barrier thread team for EngramDB.
//!
//! Encapsulates all hardware-specific `unsafe` intrinsics (AVX2, AVX-VNNI,
//! AVX-512 VNNI, Intel AMX, ARM NEON / `udot` / `i8mm`) and the low-overhead
//! [`team::Team`] thread pool so higher-level inference crates (`engram-infer`,
//! `engram-burn`) can share one audited implementation without depending on
//! Burn or duplicating kernel code.

pub mod encoder_pass;
pub mod kernels;
pub mod team;
