//! Deduplication data structures and `metal-set` adapter.
//!
//! All structures operate on 64-bit nonzero fingerprints (`0` = empty sentinel) and support
//! >4 GB capacities via 64-bit indexing everywhere.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use color_eyre::eyre::{Context, Result, bail};

use crate::metal_rt::{MetalContext, SharedBuffer};

pub const MAX_PROBE: u32 = 1 << 16;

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
/// (via read-only probe) access the exact same bytes with zero copy.
pub struct SharedFpTable {
    pub buf: SharedBuffer,
    pub cap: u64,
}

impl SharedFpTable {
    pub fn new(ctx: &MetalContext, cap: u64) -> Result<Self> {
        if cap == 0 {
            bail!("--slots must be at least 1");
        }
        let bytes = checked_buf_bytes(cap, 1)?;
        let buf = ctx.alloc_shared(bytes)?;
        Ok(Self { buf, cap })
    }

    #[inline(always)]
    pub fn slots(&self) -> &[AtomicU64] {
        self.buf.as_atomic_u64_slice(self.cap as usize)
    }

    /// Inserts nonzero `fp` atomically; returns 0 = present, 1 = added, 2 = full.
    #[inline(always)]
    pub fn insert(&self, fp: u64) -> u32 {
        let slots = self.slots();
        let cap = self.cap;
        let probes = cap.min(MAX_PROBE as u64) as u32;
        let mut i = slot_of_u128(fp, cap);
        for _ in 0..probes {
            let slot = unsafe { slots.get_unchecked(i as usize) };
            let cur = slot.load(Ordering::Relaxed);
            if cur == fp {
                return 0;
            }
            if cur == 0 {
                match slot.compare_exchange(0, fp, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => return 1,
                    Err(actual) if actual == fp => return 0,
                    Err(_) => {}
                }
            }
            i += 1;
            if i == cap {
                i = 0;
            }
        }
        2
    }

    /// Batch insert with software prefetching (`PREFETCH_DIST` ahead) to saturate memory-level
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

    /// Membership check after concurrent inserts have quiesced.
    #[inline(always)]
    pub fn contains(&self, fp: u64) -> bool {
        if fp == 0 {
            return false;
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
}

/// Design B: Radix-partitioned table (256 disjoint single-owner slices, ZERO atomics).
/// High 8 bits of `fp` select partition `p in 0..256`; each partition is a contiguous slice
/// of `cap_per_part` `u64` slots owned exclusively by whichever CPU thread processes partition `p`.
pub struct PartitionedTable {
    pub part_bits: u32,
    pub num_parts: usize,
    pub part_cap: u64,
    pub parts: Vec<Vec<u64>>,
}

impl PartitionedTable {
    pub fn new(total_slots: u64, part_bits: u32) -> Result<Self> {
        if total_slots == 0 {
            bail!("--slots must be at least 1");
        }
        let num_parts = 1usize << part_bits;
        let part_cap = total_slots.div_ceil(num_parts as u64).max(1);
        let _ = checked_buf_bytes(part_cap.saturating_mul(num_parts as u64), 1)?;
        let mut parts = Vec::with_capacity(num_parts);
        for _ in 0..num_parts {
            parts.push(vec![0u64; part_cap as usize]);
        }
        Ok(Self {
            part_bits,
            num_parts,
            part_cap,
            parts,
        })
    }

    /// Non-atomic insert into one exclusively-owned partition slice.
    /// Returns 0 = present, 1 = added, 2 = full.
    #[inline(always)]
    pub fn insert_part(slice: &mut [u64], fp: u64) -> u32 {
        let cap = slice.len() as u64;
        let probes = cap.min(MAX_PROBE as u64) as u32;
        // Use lower bits mixed with middle bits since top 8 bits are identical inside a partition!
        let h = fp.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut i = (((h >> 32) as u128 * (cap as u128)) >> 32) as u64;
        for _ in 0..probes {
            let cur = unsafe { *slice.get_unchecked(i as usize) };
            if cur == fp {
                return 0;
            }
            if cur == 0 {
                unsafe { *slice.get_unchecked_mut(i as usize) = fp };
                return 1;
            }
            i += 1;
            if i == cap {
                i = 0;
            }
        }
        2
    }

    #[inline]
    pub fn insert_part_batch_prefetched(
        slice: &mut [u64],
        fps: &[u64],
        mut on_new: impl FnMut(usize, u64),
    ) -> bool {
        const PF: usize = 24;
        let cap = slice.len() as u64;
        let base_ptr = slice.as_ptr();
        let n = fps.len();
        let pre = n.min(PF);
        for &fp in &fps[..pre] {
            let h = fp.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let idx = (((h >> 32) as u128 * (cap as u128)) >> 32) as usize;
            prefetch_read(unsafe { base_ptr.add(idx) });
        }
        let mut full = false;
        for j in 0..n {
            if j + PF < n {
                let pf_fp = unsafe { *fps.get_unchecked(j + PF) };
                let h = pf_fp.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let pf_idx = (((h >> 32) as u128 * (cap as u128)) >> 32) as usize;
                prefetch_read(unsafe { base_ptr.add(pf_idx) });
            }
            let fp = unsafe { *fps.get_unchecked(j) };
            match Self::insert_part(slice, fp) {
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

    pub fn contains(&self, fp: u64) -> bool {
        if fp == 0 {
            return false;
        }
        let p = (fp >> (64 - self.part_bits)) as usize;
        let slice = &self.parts[p];
        let cap = slice.len() as u64;
        let probes = cap.min(MAX_PROBE as u64) as u32;
        let h = fp.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut i = (((h >> 32) as u128 * (cap as u128)) >> 32) as u64;
        for _ in 0..probes {
            let cur = slice[i as usize];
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

/// Design C: Log-structured sorted runs (LSM-tree style) for delayed duplicate detection.
/// Zero atomics; streaming sequential merges.
pub struct SortedRunsSet {
    pub cap: u64,
    pub total: u64,
    /// Sorted, strictly increasing, disjoint-or-merged runs of 64-bit fingerprints.
    pub runs: Vec<Vec<u64>>,
}

impl SortedRunsSet {
    pub fn new(cap: u64) -> Result<Self> {
        if cap == 0 {
            bail!("--slots must be at least 1");
        }
        let _ = checked_buf_bytes(cap, 1)?;
        Ok(Self {
            cap,
            total: 0,
            runs: Vec::new(),
        })
    }

    /// Given a sorted (ascending) slice of unique candidate `(fp, orig_idx)` pairs,
    /// filters out any `fp` already present in `self.runs` via galloping / two-pointer scan,
    /// inserts the surviving new fingerprints as a sorted run, and compacts binary-counter runs.
    /// Returns `Err` if total distinct would exceed `self.cap`.
    pub fn filter_and_insert_sorted(
        &mut self,
        sorted_unique_fps: &[u64],
        sorted_orig_idx: &[u32],
        threads: usize,
    ) -> Result<Vec<(u64, u32)>> {
        if sorted_unique_fps.is_empty() {
            return Ok(Vec::new());
        }
        let n = sorted_unique_fps.len();
        // Mark surviving candidates (1 = not yet found in any run)
        let mut alive = vec![1u8; n];

        // Probe against each run (newest first, since duplicates concentrate in recent levels!)
        for run in self.runs.iter().rev() {
            if run.is_empty() {
                continue;
            }
            if threads <= 1 || n < 65_536 {
                mark_hits_in_run(sorted_unique_fps, &mut alive, run);
            } else {
                let chunk = n.div_ceil(threads).max(16_384);
                std::thread::scope(|sc| {
                    let mut fp_rest = sorted_unique_fps;
                    let mut al_rest = alive.as_mut_slice();
                    while !fp_rest.is_empty() {
                        let take = chunk.min(fp_rest.len());
                        let (fp_c, fp_tail) = fp_rest.split_at(take);
                        let (al_c, al_tail) = al_rest.split_at_mut(take);
                        fp_rest = fp_tail;
                        al_rest = al_tail;
                        sc.spawn(move || mark_hits_in_run(fp_c, al_c, run));
                    }
                });
            }
        }

        let mut survivors_fp = Vec::new();
        let mut survivors_pairs = Vec::new();
        for i in 0..n {
            if alive[i] != 0 {
                survivors_fp.push(sorted_unique_fps[i]);
                survivors_pairs.push((sorted_unique_fps[i], sorted_orig_idx[i]));
            }
        }

        if self.total.saturating_add(survivors_fp.len() as u64) > self.cap {
            bail!("checker error: table full");
        }
        self.total += survivors_fp.len() as u64;
        if !survivors_fp.is_empty() {
            self.runs.push(survivors_fp);
            self.compact();
        }
        Ok(survivors_pairs)
    }

    fn compact(&mut self) {
        // Binary-counter LSM compaction: merge top two runs whenever newer >= half older
        while self.runs.len() >= 2 {
            let len = self.runs.len();
            if self.runs[len - 1].len() * 2 < self.runs[len - 2].len() {
                break;
            }
            let b = self.runs.pop().unwrap();
            let a = self.runs.pop().unwrap();
            let merged = merge_sorted_unique(&a, &b);
            self.runs.push(merged);
        }
    }

    pub fn contains(&self, fp: u64) -> bool {
        if fp == 0 {
            return false;
        }
        for run in &self.runs {
            if run.binary_search(&fp).is_ok() {
                return true;
            }
        }
        false
    }
}

/// Two-pointer / galloping lookup of sorted queries against a sorted run.
fn mark_hits_in_run(queries: &[u64], alive: &mut [u8], run: &[u64]) {
    if queries.is_empty() || run.is_empty() {
        return;
    }
    let q_first = queries[0];
    let q_last = queries[queries.len() - 1];
    if q_last < run[0] || q_first > run[run.len() - 1] {
        return;
    }
    // Narrow initial run position by binary search
    let mut r_idx = run.partition_point(|&x| x < q_first);
    let r_len = run.len();
    for i in 0..queries.len() {
        if alive[i] == 0 {
            continue;
        }
        let q = queries[i];
        if r_idx >= r_len {
            break;
        }
        if run[r_idx] < q {
            // Gallop forward
            let mut step = 1usize;
            while r_idx + step < r_len && run[r_idx + step] < q {
                r_idx += step;
                step <<= 1;
            }
            let hi = (r_idx + step + 1).min(r_len);
            r_idx += run[r_idx..hi].partition_point(|&x| x < q);
        }
        if r_idx < r_len && run[r_idx] == q {
            alive[i] = 0;
            r_idx += 1;
        }
    }
}

fn merge_sorted_unique(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] < b[j] {
            out.push(a[i]);
            i += 1;
        } else if b[j] < a[i] {
            out.push(b[j]);
            j += 1;
        } else {
            out.push(a[i]);
            i += 1;
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

pub fn parse_hex_u64(tok: &str) -> Result<u64> {
    let s = tok
        .strip_prefix("0x")
        .or_else(|| tok.strip_prefix("0X"))
        .unwrap_or(tok);
    u64::from_str_radix(s, 16).wrap_err_with(|| format!("invalid hex u64 {tok:?}"))
}

/// Runs `metal-set --capacity N --keys FILE --rounds R` against the backend's unified-memory
/// `SharedFpTable` (with exact concurrent 64-bit CAS and batch prefetching).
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

    let table = SharedFpTable::new(ctx, slots)?;
    let workers = threads.max(1);
    let r_usize = rounds as usize;

    let mut new_counts: HashMap<u64, u64> = HashMap::new();
    let mut all_keys: BTreeSet<u64> = BTreeSet::new();
    for &k in &queries {
        all_keys.insert(k);
    }

    for batch in &batches {
        for &k in batch {
            all_keys.insert(k);
        }
        let total = batch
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
                    sc.spawn(move || {
                        let mut mine = Vec::new();
                        let mut i = tid;
                        while i < total {
                            if full_ref.load(Ordering::Relaxed) {
                                break;
                            }
                            let key = batch[i / r_usize];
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
