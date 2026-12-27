//! An empty stand-in for `burn-tch`, Burn's LibTorch backend, which nothing in
//! this workspace turns on and which is never compiled.
//!
//! `burn-dispatch` names `burn-tch` as an optional dependency, and Cargo writes
//! it into `Cargo.lock` although no build uses it. It brought `tch`,
//! `torch-sys` and `zip` 0.6 with it, and `zip` has security advisories that no
//! compatible version fixes. `[patch.crates-io]` in the root `Cargo.toml` puts
//! this crate in its place, so those crates leave the lockfile.
//!
//! Remove it when a Burn release no longer depends on `burn-tch`.

compile_error!("the LibTorch backend is patched out of this workspace, see tools/burn-tch-stub");
