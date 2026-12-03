//! Single-source concurrency protocol for the S5 read-only GPU filter over an atomics trait.
//!
//! `RO_FILTER_MSL::ro_table_contains` in `metal_rt.rs` is a direct line-for-line transcription
//! of `ro_table_contains_halves` below. `tests/s5_loom.rs` exhaustively model-checks this exact
//! protocol under `loom` over every interleaving of concurrent 32-bit half-writes (modeling a
//! potentially torn 64-bit CPU write as seen by the GPU) and relaxed 32-bit atomic half-reads.

/// Atomics trait abstracting 32-bit relaxed atomic loads/stores over `std::sync::atomic` or `loom`.
pub trait AtomicHalf32 {
    fn load_relaxed(&self) -> u32;
    fn store_relaxed(&self, val: u32);
}

impl AtomicHalf32 for std::sync::atomic::AtomicU32 {
    #[inline(always)]
    fn load_relaxed(&self) -> u32 {
        self.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[inline(always)]
    fn store_relaxed(&self, val: u32) {
        self.store(val, std::sync::atomic::Ordering::Relaxed)
    }
}

/// Slot consisting of two independently observable 32-bit halves `(lo, hi)`.
pub struct HalfSlot<A: AtomicHalf32> {
    pub lo: A,
    pub hi: A,
}

#[inline(always)]
pub fn slot_of_u64(fp: u64, cap: u64) -> u64 {
    (((fp >> 32) as u128 * (cap as u128)) >> 32) as u64
}

/// Direct Rust reference of `RO_FILTER_MSL::ro_table_contains`:
/// - Rejects any key with a zero 32-bit half (always returns `false` = survivor).
/// - Reads each probed slot's `(cur_lo, cur_hi)` via two relaxed 32-bit atomic loads.
/// - Returns `true` ONLY if `cur_lo == fp_lo && cur_hi == fp_hi`.
/// - Treats any slot with `cur_lo == 0 || cur_hi == 0` (empty OR torn!) as not found (`false`).
pub fn ro_table_contains_halves<A: AtomicHalf32>(
    table: &[HalfSlot<A>],
    max_probe: u32,
    fp: u64,
    hash_slot: impl Fn(u64, u64) -> u64,
) -> bool {
    let fp_lo = fp as u32;
    let fp_hi = (fp >> 32) as u32;
    if fp_lo == 0 || fp_hi == 0 {
        return false;
    }
    let cap = table.len() as u64;
    let mut i = hash_slot(fp, cap);
    let probes = cap.min(max_probe as u64) as u32;
    for _ in 0..probes {
        let cur_lo = table[i as usize].lo.load_relaxed();
        let cur_hi = table[i as usize].hi.load_relaxed();
        if cur_lo == fp_lo && cur_hi == fp_hi {
            return true;
        }
        if cur_lo == 0 || cur_hi == 0 {
            return false;
        }
        i += 1;
        if i == cap {
            i = 0;
        }
    }
    false
}

/// Opposite read order (`hi` then `lo`) to verify read-order independence under relaxed atomics.
pub fn ro_table_contains_halves_rev<A: AtomicHalf32>(
    table: &[HalfSlot<A>],
    max_probe: u32,
    fp: u64,
    hash_slot: impl Fn(u64, u64) -> u64,
) -> bool {
    let fp_lo = fp as u32;
    let fp_hi = (fp >> 32) as u32;
    if fp_lo == 0 || fp_hi == 0 {
        return false;
    }
    let cap = table.len() as u64;
    let mut i = hash_slot(fp, cap);
    let probes = cap.min(max_probe as u64) as u32;
    for _ in 0..probes {
        let cur_hi = table[i as usize].hi.load_relaxed();
        let cur_lo = table[i as usize].lo.load_relaxed();
        if cur_lo == fp_lo && cur_hi == fp_hi {
            return true;
        }
        if cur_lo == 0 || cur_hi == 0 {
            return false;
        }
        i += 1;
        if i == cap {
            i = 0;
        }
    }
    false
}
