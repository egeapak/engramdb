//! Standalone local LoRA fine-tuning library and binary (`engram-train`) for
//! EngramDB `.engw` models. Kept outside `default-members` so `engramdb`
//! remains 100% Burn-free.

pub mod eval;
pub mod ingest;
pub mod lora;
pub mod manifest;
pub mod prepare;
pub mod replace_file;
