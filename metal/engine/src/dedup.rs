//! Unified-memory visited set (`SharedFpTable`) and `metal-set` adapter.
//!
//! Single visited-set representation shared by both deduplication paths (thin-level CPU and
//! wide-level Design A+ GPU read-only filter + CPU 64-bit CAS). Operates on 64-bit nonzero
//! fingerprints (`0` = empty sentinel) with 64-bit indexing everywhere (> 4 GB safe).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use color_eyre::eyre::{Context, Result, bail};

use crate::metal_rt::{
    MetalContext, SetFilterParams, SharedBuffer, bind_buffer, bind_bytes,
};

pub const MAX_PROBE: u32 = 1 << 16;

/// Returns true iff either 32-bit half of `fp` is zero.
///
/// S5 filter-soundness invariant: no key with a zero 32-bit half is ever written into the
/// GPU-visible shared table buffer (`SharedFpTable::buf`). Such keys (~2^-31 of uniform 64-bit
/// hashes, plus adversarial edge keys in `metal-set`) bypass the GPU read-only filter and are
/// deduplicated exactly in `SharedFpTable::zero_half_side`, adding strictly 0 collisions.
#[inline(always)]
pub fn has_zero_half(fp: u64) -> bool {
    (fp as u32) == 0 || ((fp >> 32) as u32) == 0
}

#[inline(always)]
pub fn slot_of_u128(fp: u64, cap: u64) -> u64 {
    (((fp >> 32) as u128 * (cap as u128)) >> 32) as u64
}

#[inline(always)]
pub fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = ptr;
}

#[inline(always)]
pub fn prefetch_write<T>(ptr: *const T) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!(
            "prfm pstl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = ptr;
}

/// Checked word-buffer byte length (64-bit safe, catches overflow cleanly).
pub fn checked_buf_bytes(entries: u64, words_per_entry: usize) -> Result<usize> {
    let total_words = usize::try_from(entries)
        .ok()
        .and_then(|n| n.checked_mul(words_per_entry))
        .ok_or_else(|| {
            color_eyre::eyre::eyre!(
                "buffer of {entries} entries of {words_per_entry} words doesn't fit in memory"
            )
        })?;
    total_words.checked_mul(size_of::<u64>()).ok_or_else(|| {
        color_eyre::eyre::eyre!(
            "buffer of {entries} entries of {words_per_entry} words doesn't fit in memory"
        )
    })
}

/// Shared unified-memory open-addressed 64-bit fingerprint hash table.
/// Backed by a `StorageModeShared` `MTLBuffer` so both CPU cores (via 64-bit CAS) and the GPU
/// (via explicit 32-bit atomic-half read-only loads) access the exact same bytes with zero copy.
///
/// S5 invariant: every non-empty slot in `buf` has BOTH 32-bit halves strictly nonzero, and
/// transitions `(0, 0) -> (lo, hi)` at most once during a level. Keys with a zero 32-bit half
/// live in `zero_half_side` (CPU-only, exact 64-bit bijection, 0 extra collisions).
pub struct SharedFpTable {
    pub buf: SharedBuffer,
    pub cap: u64,
    zero_half_side: Mutex<HashSet<u64>>,
}

impl SharedFpTable {
    pub fn new(ctx: &MetalContext, cap: u64) -> Result<Self> {
        if cap == 0 {
            bail!("--slots must be at least 1");
        }
        let bytes = checked_buf_bytes(cap, 1)?;
        let buf = ctx.alloc_shared(bytes)?;
        Ok(Self {
            buf,
            cap,
            zero_half_side: Mutex::new(HashSet::new()),
        })
    }

    #[inline(always)]
    pub fn slots(&self) -> &[AtomicU64] {
        self.buf.as_atomic_u64_slice(self.cap as usize)
    }

    /// Inserts nonzero `fp` atomically (single 64-bit CAS); returns 0 = present, 1 = added, 2 = full.
    #[inline(always)]
    pub fn insert(&self, fp: u64) -> u32 {
        if has_zero_half(fp) {
            return self.insert_zero_half(fp);
        }
        let slots = self.slots();
        let cap = self.cap;
        let probes = cap.min(MAX_PROBE as u64) as u32;
        let mut i = slot_of_u128(fp, cap);
        for _ in 0..probes {
            let slot = unsafe { slots.get_unchecked(i as usize) };
            let mut cur = slot.load(Ordering::Relaxed);
            if cur == 0 {
                match slot.compare_exchange(0, fp, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => return 1,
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

    #[cold]
    #[inline(never)]
    fn insert_zero_half(&self, fp: u64) -> u32 {
        if fp == 0 {
            return 0;
        }
        let mut side = self.zero_half_side.lock().unwrap();
        if side.contains(&fp) {
            return 0;
        }
        if (side.len() as u64) >= self.cap {
            return 2;
        }
        side.insert(fp);
        1
    }

    /// Batch insert with ARM64 software prefetching (`PF = 24` ahead) to saturate memory-level
    /// parallelism across Apple Silicon cores.
    /// Calls `on_new(idx, fp)` for each newly inserted fingerprint; returns `true` if table overflowed.
    #[inline]
    pub fn insert_batch_prefetched(&self, fps: &[u64], mut on_new: impl FnMut(usize, u64)) -> bool {
        const PF: usize = 24;
        let slots = self.slots();
        let base_ptr = slots.as_ptr();
        let cap = self.cap;
        let n = fps.len();

        let pre = n.min(PF);
        for &fp in &fps[..pre] {
            let idx = slot_of_u128(fp, cap) as usize;
            prefetch_read(unsafe { base_ptr.add(idx) });
        }

        let mut full = false;
        for j in 0..n {
            if j + PF < n {
                let pf_fp = unsafe { *fps.get_unchecked(j + PF) };
                let pf_idx = slot_of_u128(pf_fp, cap) as usize;
                prefetch_read(unsafe { base_ptr.add(pf_idx) });
            }
            let fp = unsafe { *fps.get_unchecked(j) };
            match self.insert(fp) {
                0 => {}
                1 => on_new(j, fp),
                _ => {
                    full = true;
                    break;
                }
            }
        }
        full
    }

    /// Parallel rehash into a larger `SharedFpTable` at a BFS level barrier.
    pub fn grow(&mut self, ctx: &MetalContext, new_cap: u64, workers: usize) -> Result<()> {
        if new_cap <= self.cap {
            return Ok(());
        }
        let next = Self::new(ctx, new_cap)?;
        let old_slots = self.buf.as_slice::<u64>(self.cap as usize);
        let n_old = old_slots.len();
        let n_workers = workers.clamp(1, 16);
        let chunk = n_old.div_ceil(n_workers).max(1);

        let failed = std::thread::scope(|sc| {
            let handles: Vec<_> = old_slots
                .chunks(chunk)
                .map(|slice| {
                    let next_ref = &next;
                    sc.spawn(move || {
                        let mut batch = Vec::with_capacity(4096);
                        for &fp in slice {
                            if fp != 0 {
                                batch.push(fp);
                                if batch.len() == 4096 {
                                    if next_ref.insert_batch_prefetched(&batch, |_, _| {}) {
                                        return true;
                                    }
                                    batch.clear();
                                }
                            }
                        }
                        !batch.is_empty() && next_ref.insert_batch_prefetched(&batch, |_, _| {})
                    })
                })
                .collect();
            handles
                .into_iter()
                .any(|h| h.join().expect("grow worker panicked"))
        });

        if failed {
            bail!("checker error: table full (rehash to {new_cap} slots failed)");
        }
        let side = std::mem::take(&mut *self.zero_half_side.lock().unwrap());
        *next.zero_half_side.lock().unwrap() = side;
        *self = next;
        Ok(())
    }

    /// Membership check after concurrent inserts have quiesced.
    #[inline(always)]
    pub fn contains(&self, fp: u64) -> bool {
        if fp == 0 {
            return false;
        }
        if has_zero_half(fp) {
            return self.zero_half_side.lock().unwrap().contains(&fp);
        }
        let slots = self.slots();
        let cap = self.cap;
        let probes = cap.min(MAX_PROBE as u64) as u32;
        let mut i = slot_of_u128(fp, cap);
        for _ in 0..probes {
            let cur = unsafe { slots.get_unchecked(i as usize) }.load(Ordering::Relaxed);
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

    /// Returns all keys currently stored in the visited set (main shared buffer + zero-half side set).
    pub fn all_keys(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for &k in self.buf.as_slice::<u64>(self.cap as usize) {
            if k != 0 {
                out.push(k);
            }
        }
        for &k in self.zero_half_side.lock().unwrap().iter() {
            out.push(k);
        }
        out
    }
}

pub fn parse_hex_u64(tok: &str) -> Result<u64> {
    let s = tok
        .strip_prefix("0x")
        .or_else(|| tok.strip_prefix("0X"))
        .unwrap_or(tok);
    u64::from_str_radix(s, 16).wrap_err_with(|| format!("invalid hex u64 {tok:?}"))
}

/// Runs `metal-set --capacity N --keys FILE --rounds R` through the backend's actual two-stage
/// deduplication pipeline:
/// 1. Metal GPU read-only filter (`util_set_ro_filter_kernel` / `RO_FILTER_MSL`) drops keys
///    already present in `SharedFpTable` from prior batches.
/// 2. Surviving keys are submitted `R` times concurrently across CPU worker threads into
///    `SharedFpTable::insert` (64-bit CAS).
pub fn run_metal_set(
    ctx: &MetalContext,
    capacity: u64,
    keys_path: &Path,
    rounds: u32,
    threads: usize,
) -> Result<()> {
    if capacity == 0 {
        bail!("--capacity must be at least 1");
    }
    if rounds == 0 {
        bail!("--rounds must be at least 1");
    }

    let file = File::open(keys_path)
        .wrap_err_with(|| format!("opening keys file {}", keys_path.display()))?;
    let reader = BufReader::new(file);
    let mut batches: Vec<Vec<u64>> = Vec::new();
    let mut queries: Vec<u64> = Vec::new();
    let mut in_query = false;

    for (lineno, line) in reader.lines().enumerate() {
        let line =
            line.wrap_err_with(|| format!("reading {}:{}", keys_path.display(), lineno + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "BATCH" {
            in_query = false;
            batches.push(Vec::new());
            continue;
        }
        if trimmed == "QUERY" {
            in_query = true;
            continue;
        }
        let k = parse_hex_u64(trimmed)
            .wrap_err_with(|| format!("{}:{}", keys_path.display(), lineno + 1))?;
        if in_query {
            queries.push(k);
        } else {
            if k == 0 {
                bail!(
                    "{}:{}: batch key 0 is invalid (0 is the empty sentinel)",
                    keys_path.display(),
                    lineno + 1
                );
            }
            if batches.is_empty() {
                batches.push(Vec::new());
            }
            batches.last_mut().unwrap().push(k);
        }
    }

    // Exact capacity up to 32768 (100% load fits within MAX_PROBE); 80% load above that so valid
    // runs filled to `capacity` never spuriously hit MAX_PROBE.
    let slots = if capacity <= 32_768 {
        capacity
    } else {
        capacity
            .checked_add(capacity / 4)
            .ok_or_else(|| color_eyre::eyre::eyre!("capacity {capacity} overflows"))?
    };

    let util = ctx.compile_utility_pipelines()?;
    let table = SharedFpTable::new(ctx, slots)?;
    let workers = threads.max(1);
    let r_usize = rounds as usize;

    let max_batch = batches.iter().map(Vec::len).max().unwrap_or(0).max(64);
    let mut batch_keys_buf = ctx.alloc_shared(max_batch * 8)?;
    let keep_flags_buf = ctx.alloc_shared(max_batch)?;

    let mut new_counts: HashMap<u64, u64> = HashMap::new();
    let mut all_keys: BTreeSet<u64> = BTreeSet::new();
    for &k in &queries {
        all_keys.insert(k);
    }

    for batch in &batches {
        for &k in batch {
            all_keys.insert(k);
        }
        if batch.is_empty() {
            continue;
        }

        // Stage 1: Metal GPU read-only visited-table filter (exact same `ro_table_contains` used in BFS)
        batch_keys_buf
            .as_mut_slice::<u64>(batch.len())
            .copy_from_slice(batch);
        let filter_params = SetFilterParams {
            count: batch.len() as u64,
            table_cap: table.cap,
        };
        let _ = ctx.dispatch_1d_sync(
            util.set_ro_filter_pipe.as_ref(),
            batch.len(),
            256,
            |enc| unsafe {
                bind_buffer(enc, &batch_keys_buf, 0, 0);
                bind_buffer(enc, &keep_flags_buf, 0, 1);
                bind_buffer(enc, &table.buf, 0, 2);
                bind_bytes(enc, &filter_params, 3);
            },
        )?;

        let keep = keep_flags_buf.as_slice::<u8>(batch.len());
        let survivors: Vec<u64> = batch
            .iter()
            .zip(keep.iter())
            .filter_map(|(&k, &f)| (f != 0).then_some(k))
            .collect();

        // Stage 2: Multi-threaded CPU 64-bit CAS on survivors (R rounds per surviving key)
        let total = survivors
            .len()
            .checked_mul(r_usize)
            .ok_or_else(|| color_eyre::eyre::eyre!("batch submissions overflow"))?;
        if total == 0 {
            continue;
        }

        let full = AtomicBool::new(false);
        let thread_new: Vec<Vec<u64>> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..workers.min(total))
                .map(|tid| {
                    let full_ref = &full;
                    let table_ref = &table;
                    let surv_ref = &survivors;
                    sc.spawn(move || {
                        let mut mine = Vec::new();
                        let mut i = tid;
                        while i < total {
                            if full_ref.load(Ordering::Relaxed) {
                                break;
                            }
                            let key = surv_ref[i / r_usize];
                            match table_ref.insert(key) {
                                0 => {}
                                1 => mine.push(key),
                                _ => {
                                    full_ref.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                            i += workers;
                        }
                        mine
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("set worker panicked"))
                .collect()
        });

        if full.load(Ordering::Relaxed) {
            bail!("checker error: table full");
        }
        for mine in thread_new {
            for k in mine {
                *new_counts.entry(k).or_insert(0) += 1;
            }
        }
    }

    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for k in all_keys {
        let nc = new_counts.get(&k).copied().unwrap_or(0);
        let member = u8::from(table.contains(k));
        writeln!(out, "{k:016x} {nc} {member}")?;
    }
    out.flush()?;
    Ok(())
}
