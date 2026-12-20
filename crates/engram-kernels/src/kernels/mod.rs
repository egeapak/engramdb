//! Hand-written CPU kernels for the operations Burn's Flex backend runs slowly
//! on these models. Each one replaced a measured hot spot; see
//! `docs/contributors/burn-inference.md` for the numbers.
//!
//! The loops index fixed-size arrays by a counter on purpose: it is the
//! shape the compiler vectorizes and keeps in registers here, and each
//! kernel's speed was measured in that shape. The generated code is
//! sensitive to how a loop is written (changing only how attention's
//! accumulators were declared moved it 1.6× in the release build), so the
//! lints that ask for iterator chains are off here.
#![allow(clippy::needless_range_loop, clippy::chunks_exact_to_as_chunks)]

pub mod attention;
pub mod dot_i8;
pub mod math;
pub mod qgemm;
pub mod quant;
