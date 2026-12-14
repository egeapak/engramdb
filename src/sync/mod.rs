//! Replication (server plan §6): the parts both the server and a device
//! need. The op log and the fold are in `engram_storage::oplog`, the apply
//! path in `ops::sync_apply`, the wire format in
//! `engram_types::sync_wire`; the server's routes live in `engram-server`.

pub mod agent;
pub mod backup;
pub mod blobs;
pub mod client;
pub mod device;
pub mod stores;
