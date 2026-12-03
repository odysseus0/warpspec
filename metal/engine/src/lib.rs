//! `warpspec-metal` library crate: native Apple Silicon / Metal BFS engine, MSL translator,
//! S3/S4/S5/S6 verification machinery, and acceptance adapters.

pub mod bench;
pub mod bfs;
pub mod dedup;
pub mod filter_proto;
pub mod metal_rt;
pub mod model_abi;
pub mod msl_trans;
pub mod profiler;
pub mod trace;
pub mod verify;
