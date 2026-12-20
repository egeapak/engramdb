//! Storage-engine backends. Only code in this module names an engine's
//! types; everything else goes through the neutral rows in [`crate::index`].

pub(crate) mod lance;
#[cfg(feature = "store-lmdb")]
pub(crate) mod lmdb;
