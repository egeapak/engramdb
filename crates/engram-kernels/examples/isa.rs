//! Prints the integer kernels this CPU can run and the float tier, so a CI
//! log shows which kernels its `qgemm` and `math` tests compared with the
//! scalar reference (`Isa::available()` is what those tests iterate).
//!
//! `cargo run -p engram-kernels --example isa`

use engram_kernels::kernels::{math, qgemm::Isa};

fn main() {
    println!("integer kernels available: {:?}", Isa::available());
    println!("integer kernel selected:   {:?}", Isa::detect());
    println!("float tier:                {}", math::tier_name());
    if let Ok(forced) = std::env::var("ENGRAMDB_BURN_ISA") {
        println!("ENGRAMDB_BURN_ISA:         {forced}");
    }
}
