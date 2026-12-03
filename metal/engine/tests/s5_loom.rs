//! Exhaustive `loom` model checking of the S5 concurrent CPU-insert / GPU-read-only-filter
//! protocol (`filter_proto::ro_table_contains_halves` / `RO_FILTER_MSL::ro_table_contains`).
//!
//! Models EVERY interleaving (unbounded preemptions, full C11 relaxed atomic semantics) of:
//! - CPU threads claiming empty slots via single 64-bit CAS (`AtomicU64`, W7) and publishing the
//!   two 32-bit halves as **two independent relaxed 32-bit stores** (removing W4's assumption
//!   about hardware 64-bit single-copy atomicity for GPU reads; both `lo`-then-`hi` and
//!   `hi`-then-`lo` write orders are checked).
//! - GPU filter thread executing `ro_table_contains_halves` with **two relaxed 32-bit atomic
//!   loads** (both `lo`-then-`hi` and `hi`-then-`lo` read orders are checked).
//!
//! Verified properties across 100% of explored interleavings:
//! 1. **Zero false drops (soundness):** The GPU filter NEVER returns `true` for any key that was
//!    not already committed by a CPU thread — including half-colliding keys `(A, C)` / `(D, B)`,
//!    hybrid colliders sharing `lo` with `K1` and `hi` with `K2`, and zero-half keys `(A, 0)` /
//!    `(0, B)` while `(A, B)` is mid-tear.
//! 2. **Exact set semantics across colliding & wrap-around linear-probe chains (3 threads,
//!    2-slot table):** Every distinct key is reported "new" by CPU CAS exactly once, and all
//!    inserted keys are members afterwards.
//! 3. **Negative control:** Removing the zero-half guard (`fp_lo == 0 || fp_hi == 0`) causes `loom`
//!    to detect a genuine torn-read false-drop interleaving where `(0, B)` matches a half-written
//!    `(A, B)` slot.

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use loom::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use loom::thread;

use warpspec_metal::filter_proto::{
    AtomicHalf32, HalfSlot, ro_table_contains_halves, ro_table_contains_halves_rev,
};

struct LoomHalf(AtomicU32);

impl AtomicHalf32 for LoomHalf {
    fn load_relaxed(&self) -> u32 {
        self.0.load(Ordering::Relaxed)
    }
    fn store_relaxed(&self, val: u32) {
        self.0.store(val, Ordering::Relaxed);
    }
}

/// Shared table model combining CPU-side 64-bit CAS ownership (`cpu_slots`, W7) with GPU-visible
/// independently-tearable 32-bit halves (`gpu_halves`, removing W4).
/// `committed_*` are ghost execution-history flags recording whether a CPU thread has ALREADY
/// won the CAS for that key in the current loom schedule.
struct ModelTable {
    cpu_slots: Vec<AtomicU64>,
    gpu_halves: Vec<HalfSlot<LoomHalf>>,
    committed_k1: std::sync::atomic::AtomicBool,
    committed_k2: std::sync::atomic::AtomicBool,
}

impl ModelTable {
    fn new(cap: usize) -> Self {
        let mut cpu_slots = Vec::with_capacity(cap);
        let mut gpu_halves = Vec::with_capacity(cap);
        for _ in 0..cap {
            cpu_slots.push(AtomicU64::new(0));
            gpu_halves.push(HalfSlot {
                lo: LoomHalf(AtomicU32::new(0)),
                hi: LoomHalf(AtomicU32::new(0)),
            });
        }
        Self {
            cpu_slots,
            gpu_halves,
            committed_k1: std::sync::atomic::AtomicBool::new(false),
            committed_k2: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn mark_committed(&self, fp: u64, k1: u64, k2: u64) {
        if fp == k1 {
            self.committed_k1
                .store(true, std::sync::atomic::Ordering::SeqCst);
        } else if fp == k2 {
            self.committed_k2
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    fn is_committed(&self, fp: u64, k1: u64, k2: u64) -> bool {
        if fp == k1 {
            self.committed_k1.load(std::sync::atomic::Ordering::SeqCst)
        } else if fp == k2 {
            self.committed_k2.load(std::sync::atomic::Ordering::SeqCst)
        } else {
            false
        }
    }

    /// CPU insert using single 64-bit CAS (W7), then publishing the two 32-bit GPU-visible
    /// halves as two separate relaxed stores (in either `lo_first` or `hi_first` order).
    /// Returns 0 = present, 1 = added, 2 = full.
    fn cpu_insert(
        &self,
        fp: u64,
        lo_first: bool,
        hash_slot: impl Fn(u64, u64) -> u64,
        k1: u64,
        k2: u64,
    ) -> u32 {
        assert!((fp as u32) != 0 && ((fp >> 32) as u32) != 0);
        let cap = self.cpu_slots.len() as u64;
        let mut i = hash_slot(fp, cap);
        for _ in 0..cap {
            let slot = &self.cpu_slots[i as usize];
            let mut cur = slot.load(Ordering::Relaxed);
            if cur == 0 {
                match slot.compare_exchange(0, fp, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        self.mark_committed(fp, k1, k2);
                        let lo = fp as u32;
                        let hi = (fp >> 32) as u32;
                        if lo_first {
                            self.gpu_halves[i as usize].lo.store_relaxed(lo);
                            self.gpu_halves[i as usize].hi.store_relaxed(hi);
                        } else {
                            self.gpu_halves[i as usize].hi.store_relaxed(hi);
                            self.gpu_halves[i as usize].lo.store_relaxed(lo);
                        }
                        return 1;
                    }
                    Err(actual) => cur = actual,
                }
            }
            if cur == fp {
                return 0;
            }
            i += 1;
            if i == cap {
                i = 0;
            }
        }
        2
    }

    fn cpu_contains(&self, fp: u64, hash_slot: impl Fn(u64, u64) -> u64) -> bool {
        let cap = self.cpu_slots.len() as u64;
        let mut i = hash_slot(fp, cap);
        for _ in 0..cap {
            let cur = self.cpu_slots[i as usize].load(Ordering::Relaxed);
            if cur == fp {
                return true;
            }
            if cur == 0 {
                return false;
            }
            i += 1;
            if i == cap {
                i = 0;
            }
        }
        false
    }
}

fn always_zero(_fp: u64, _cap: u64) -> u64 {
    0
}

fn always_last(_fp: u64, cap: u64) -> u64 {
    cap - 1
}

#[test]
fn s5_loom_torn_writes_lo_then_hi_vs_gpu_half_reads() {
    let iters = Arc::new(AtomicUsize::new(0));
    let ic = iters.clone();
    loom::model(move || {
        ic.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        const K: u64 = 0xAAAA_0001_BBBB_0002;
        const Q_SAME_LO: u64 = 0xCCCC_0003_BBBB_0002;
        const Q_SAME_HI: u64 = 0xAAAA_0001_DDDD_0004;
        const Q_ZERO_HI: u64 = 0x0000_0000_BBBB_0002;
        const Q_ZERO_LO: u64 = 0xAAAA_0001_0000_0000;

        let tbl = Arc::new(ModelTable::new(2));
        let t_cpu = tbl.clone();
        let h_cpu = thread::spawn(move || {
            assert_eq!(t_cpu.cpu_insert(K, true, always_zero, K, 0), 1);
        });

        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 8, Q_SAME_LO, always_zero));
        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 8, Q_SAME_HI, always_zero));
        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 8, Q_ZERO_HI, always_zero));
        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 8, Q_ZERO_LO, always_zero));
        assert!(!ro_table_contains_halves_rev(&tbl.gpu_halves, 8, Q_SAME_LO, always_zero));
        assert!(!ro_table_contains_halves_rev(&tbl.gpu_halves, 8, Q_SAME_HI, always_zero));

        if ro_table_contains_halves(&tbl.gpu_halves, 8, K, always_zero) {
            assert!(tbl.is_committed(K, K, 0));
        }

        h_cpu.join().unwrap();
        assert!(tbl.cpu_contains(K, always_zero));
        assert!(ro_table_contains_halves(&tbl.gpu_halves, 8, K, always_zero));
    });
    eprintln!(
        "s5_loom_torn_writes_lo_then_hi_vs_gpu_half_reads: {} interleavings verified",
        iters.load(std::sync::atomic::Ordering::Relaxed)
    );
}

#[test]
fn s5_loom_torn_writes_hi_then_lo_vs_gpu_half_reads() {
    let iters = Arc::new(AtomicUsize::new(0));
    let ic = iters.clone();
    loom::model(move || {
        ic.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        const K: u64 = 0xAAAA_0001_BBBB_0002;
        const Q_SAME_LO: u64 = 0xCCCC_0003_BBBB_0002;
        const Q_SAME_HI: u64 = 0xAAAA_0001_DDDD_0004;
        const Q_ZERO_HI: u64 = 0x0000_0000_BBBB_0002;
        const Q_ZERO_LO: u64 = 0xAAAA_0001_0000_0000;

        let tbl = Arc::new(ModelTable::new(2));
        let t_cpu = tbl.clone();
        let h_cpu = thread::spawn(move || {
            assert_eq!(t_cpu.cpu_insert(K, false, always_zero, K, 0), 1);
        });

        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 8, Q_SAME_LO, always_zero));
        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 8, Q_SAME_HI, always_zero));
        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 8, Q_ZERO_HI, always_zero));
        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 8, Q_ZERO_LO, always_zero));
        assert!(!ro_table_contains_halves_rev(&tbl.gpu_halves, 8, Q_SAME_LO, always_zero));
        assert!(!ro_table_contains_halves_rev(&tbl.gpu_halves, 8, Q_SAME_HI, always_zero));

        if ro_table_contains_halves_rev(&tbl.gpu_halves, 8, K, always_zero) {
            assert!(tbl.is_committed(K, K, 0));
        }

        h_cpu.join().unwrap();
        assert!(tbl.cpu_contains(K, always_zero));
        assert!(ro_table_contains_halves(&tbl.gpu_halves, 8, K, always_zero));
    });
    eprintln!(
        "s5_loom_torn_writes_hi_then_lo_vs_gpu_half_reads: {} interleavings verified",
        iters.load(std::sync::atomic::Ordering::Relaxed)
    );
}

/// 3 threads (2 CPU inserters racing on duplicate key K1 with opposite tear orders + 1 GPU reader),
/// capacity 2: verifies exact single-"new" CAS semantics and zero false drops.
#[test]
fn s5_loom_three_threads_duplicate_cas_race() {
    let iters = Arc::new(AtomicUsize::new(0));
    let ic = iters.clone();
    loom::model(move || {
        ic.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        const K1: u64 = 0xAAAA_0001_1111_0001;
        const Q_SAME_LO: u64 = 0xCCCC_0003_1111_0001;

        let tbl = Arc::new(ModelTable::new(2));
        let t1 = tbl.clone();
        let h1 = thread::spawn(move || t1.cpu_insert(K1, true, always_zero, K1, 0));
        let t2 = tbl.clone();
        let h2 = thread::spawn(move || t2.cpu_insert(K1, false, always_zero, K1, 0));

        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 2, Q_SAME_LO, always_zero));
        if ro_table_contains_halves(&tbl.gpu_halves, 2, K1, always_zero) {
            assert!(tbl.is_committed(K1, K1, 0));
        }

        let r1 = h1.join().unwrap();
        let r2 = h2.join().unwrap();
        assert_eq!(r1 + r2, 1, "duplicate K1 must report new exactly once");
        assert!(tbl.cpu_contains(K1, always_zero));
        assert!(ro_table_contains_halves(&tbl.gpu_halves, 2, K1, always_zero));
        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 2, Q_SAME_LO, always_zero));
    });
    eprintln!(
        "s5_loom_three_threads_duplicate_cas_race: {} interleavings verified",
        iters.load(std::sync::atomic::Ordering::Relaxed)
    );
}

/// 3 threads (2 CPU inserters inserting distinct keys K1, K2 that collide on the LAST slot
/// and wrap around to slot 0 + 1 GPU reader probing both K2 and an absent hybrid collider sharing
/// K1's low half and K2's high half): 100% exhaustive over all interleavings.
#[test]
fn s5_loom_three_threads_colliding_wraparound_hybrid_collider() {
    let iters = Arc::new(AtomicUsize::new(0));
    let ic = iters.clone();
    loom::model(move || {
        ic.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        const K1: u64 = 0xAAAA_0001_1111_0001;
        const K2: u64 = 0xBBBB_0002_2222_0002;
        const Q_HYBRID: u64 = 0xBBBB_0002_1111_0001; // K1's lo + K2's hi!

        let tbl = Arc::new(ModelTable::new(2));
        let t1 = tbl.clone();
        let h1 = thread::spawn(move || t1.cpu_insert(K1, true, always_last, K1, K2));
        let t2 = tbl.clone();
        let h2 = thread::spawn(move || t2.cpu_insert(K2, false, always_last, K1, K2));

        // GPU probes absent hybrid collider AND colliding key K2 across the wrap-around chain
        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 2, Q_HYBRID, always_last));
        if ro_table_contains_halves(&tbl.gpu_halves, 2, K2, always_last) {
            assert!(tbl.is_committed(K2, K1, K2));
        }

        assert_eq!(h1.join().unwrap(), 1);
        assert_eq!(h2.join().unwrap(), 1);

        assert!(tbl.cpu_contains(K1, always_last));
        assert!(tbl.cpu_contains(K2, always_last));
        assert!(!tbl.cpu_contains(Q_HYBRID, always_last));
        assert!(ro_table_contains_halves(&tbl.gpu_halves, 2, K1, always_last));
        assert!(ro_table_contains_halves(&tbl.gpu_halves, 2, K2, always_last));
        assert!(!ro_table_contains_halves(&tbl.gpu_halves, 2, Q_HYBRID, always_last));
    });
    eprintln!(
        "s5_loom_three_threads_colliding_wraparound_hybrid_collider: {} interleavings verified",
        iters.load(std::sync::atomic::Ordering::Relaxed)
    );
}

/// Negative control proving our `loom` model actually explores torn half-write interleavings:
/// if the zero-half guard (`fp_lo == 0 || fp_hi == 0`) were omitted, querying an absent key
/// `Q_ZERO_HI = (0, B)` while CPU is writing `K = (A, B)` (lo first) observes torn `(0, B)`
/// and falsely returns `true` (dropping a new state!).
#[test]
fn s5_loom_negative_control_catches_torn_zero_half_bug() {
    let saw_false_drop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw_clone = saw_false_drop.clone();

    loom::model(move || {
        const K: u64 = 0xAAAA_0001_BBBB_0002;
        const Q_ZERO_HI: u64 = 0x0000_0000_BBBB_0002; // NEVER inserted!

        let tbl = Arc::new(ModelTable::new(2));
        let t_cpu = tbl.clone();
        let h_cpu = thread::spawn(move || {
            let _ = t_cpu.cpu_insert(K, true, always_zero, K, 0);
        });

        // Buggy filter: omits the `fp_lo == 0 || fp_hi == 0` guard!
        let fp_lo = Q_ZERO_HI as u32;
        let fp_hi = (Q_ZERO_HI >> 32) as u32;
        let cur_lo = tbl.gpu_halves[0].lo.load_relaxed();
        let cur_hi = tbl.gpu_halves[0].hi.load_relaxed();
        if cur_lo == fp_lo && cur_hi == fp_hi {
            saw_clone.store(true, std::sync::atomic::Ordering::Relaxed);
        }

        h_cpu.join().unwrap();
    });

    assert!(
        saw_false_drop.load(std::sync::atomic::Ordering::Relaxed),
        "loom negative control MUST observe the torn-read false-drop interleaving when zero-half guard is removed"
    );
}
