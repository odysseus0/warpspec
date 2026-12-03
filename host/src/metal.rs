//! Metal acceptance adapters (`gen-metal-bfs`, `metal-set`, `metal-fp`).
//!
//! Phase 0 wraps the existing CPU BFS and open-addressed `FpTable` behind the three
//! acceptance subcommands so the acceptance test can be proven green and red before any
//! Metal backend is written. Phases 1 and 2 replace these internals with the native Metal
//! engine while preserving the exact CLI contract and `metal/accept/digest.rs` calls.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use color_eyre::eyre::{Context, Result, bail};
use serde_json::{Value, json};

use crate::generated::{FpTable, GenSink, Spec, check, first_failure, summary};
use crate::{ERR_DEADLOCK, ERR_ENCODING, ERR_FRONTIER_FULL, ERR_INVARIANT, ERR_TABLE_FULL, MAX_PROBE, Totals, buf_len};

#[inline(always)]
fn slot_of_u128(fp: u64, cap: u64) -> u64 {
    (((fp >> 32) as u128 * (cap as u128)) >> 32) as u64
}

/// Inserts nonzero `fp` into `table`; returns 0 = present, 1 = added, 2 = full.
#[inline(always)]
fn table_insert(table: &FpTable, fp: u64) -> u32 {
    let cap = table.0.len() as u64;
    let probes = cap.min(MAX_PROBE as u64) as u32;
    let mut i = slot_of_u128(fp, cap);
    for _ in 0..probes {
        let slot = &table.0[i as usize];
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

/// Membership query on `table` after all concurrent inserts have completed.
#[inline(always)]
fn table_contains(table: &FpTable, fp: u64) -> bool {
    if fp == 0 {
        return false;
    }
    let cap = table.0.len() as u64;
    let probes = cap.min(MAX_PROBE as u64) as u32;
    let mut i = slot_of_u128(fp, cap);
    for _ in 0..probes {
        let cur = table.0[i as usize].load(Ordering::Relaxed);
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

struct MetalCpuSink<'a, P: Spec> {
    table: &'a FpTable,
    next_len: &'a AtomicU64,
    frontier_cap: u64,
    reserved_rem: u64,
    next: Vec<P::St>,
    gen_all: u64,
    gen_in: u64,
    added: u64,
    err: u64,
    inv: u32,
}

impl<'a, P: Spec> MetalCpuSink<'a, P> {
    fn new(table: &'a FpTable, next_len: &'a AtomicU64, frontier_cap: u64) -> Self {
        Self {
            table,
            next_len,
            frontier_cap,
            reserved_rem: 0,
            next: Vec::new(),
            gen_all: 0,
            gen_in: 0,
            added: 0,
            err: 0,
            inv: 0,
        }
    }

    #[inline(always)]
    fn reserve_frontier_slot(&mut self) -> bool {
        if self.reserved_rem > 0 {
            self.reserved_rem -= 1;
            return true;
        }
        // Small frontiers reserve 1 slot at a time for exact enforcement; large frontiers
        // reserve 1024-state chunks to avoid cross-core cache-line contention on next_len.
        let batch = if self.frontier_cap < 65_536 { 1 } else { 1024 };
        let base = self.next_len.fetch_add(batch, Ordering::Relaxed);
        if base >= self.frontier_cap {
            return false;
        }
        let avail = (self.frontier_cap - base).min(batch);
        self.reserved_rem = avail - 1;
        true
    }
}

impl<P: Spec> GenSink<P::St> for MetalCpuSink<'_, P> {
    fn generated(&mut self) {
        self.gen_all += 1;
    }

    fn emit(&mut self, s: &P::St) {
        self.gen_in += 1;
        if self.err & (ERR_TABLE_FULL | ERR_FRONTIER_FULL) != 0 {
            return;
        }
        match table_insert(self.table, P::fingerprint(s)) {
            0 => {}
            1 => {
                self.added += 1;
                let c = P::invariants_hold(s);
                if c != 0 {
                    self.err |= ERR_INVARIANT;
                    self.inv = first_failure(self.inv, c);
                }
                if self.reserve_frontier_slot() {
                    self.next.push(*s);
                } else {
                    self.err |= ERR_FRONTIER_FULL;
                }
            }
            _ => self.err |= ERR_TABLE_FULL,
        }
    }

    fn overflow(&mut self) {
        self.err |= ERR_ENCODING;
    }
}

/// Phase 0 `gen-metal-bfs`: CPU BFS wrapped behind the Metal adapter contract, enforcing
/// both `--slots` and `--frontier` bounds and computing `extra.levels` digests via
/// `metal/accept/digest.rs`.
pub fn bfs<P: Spec>(
    inline: bool,
    threads: usize,
    slots: u64,
    frontier: u64,
    digests: bool,
) -> Result<Value> {
    if slots == 0 {
        bail!("--slots must be at least 1");
    }
    if frontier == 0 {
        bail!("--frontier must be at least 1");
    }
    let _ = buf_len(slots, 1)?;
    let _ = buf_len(frontier, P::W)?;

    let init = P::init();
    if init.len() as u64 > frontier {
        bail!(
            "checker error: frontier full (Init has {} states, frontier capacity is {})",
            init.len(),
            frontier
        );
    }

    let t_alloc = Instant::now();
    let table = FpTable::new(slots);
    let alloc_s = t_alloc.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut tot = Totals::default();

    let seed_len = AtomicU64::new(0);
    let mut seed = MetalCpuSink::<P>::new(&table, &seed_len, frontier);
    for s in init {
        seed.emit(s);
    }
    check::<P>(seed.err, seed.inv)?;

    tot.gen_all += P::INIT_GENERATED;
    tot.gen_in += seed.gen_in;
    tot.distinct += seed.added;

    let mut cur: Vec<Vec<P::St>> = vec![seed.next];
    let mut per_level: Vec<[u64; 4]> = Vec::new();
    const CHUNK: usize = 1024;
    let workers = threads.max(1);

    loop {
        let width: usize = cur.iter().map(Vec::len).sum();
        if width == 0 {
            break;
        }

        if digests {
            let d = crate::accept_digest::digest_segments(tot.depth, &cur, workers, P::fingerprint);
            per_level.push(d.as_array());
        }

        tot.depth += 1;
        tot.widest = tot.widest.max(width as u64);

        let chunks: Vec<(usize, usize)> = cur
            .iter()
            .enumerate()
            .flat_map(|(g, v)| (0..v.len()).step_by(CHUNK).map(move |a| (g, a)))
            .collect();
        let idx = AtomicUsize::new(0);
        let next_len = AtomicU64::new(0);

        let sinks: Vec<MetalCpuSink<P>> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    sc.spawn(|| {
                        let mut sink = MetalCpuSink::<P>::new(&table, &next_len, frontier);
                        loop {
                            let k = idx.fetch_add(1, Ordering::Relaxed);
                            let Some(&(g, a)) = chunks.get(k) else {
                                break;
                            };
                            let seg = &cur[g];
                            for s in &seg[a..(a + CHUNK).min(seg.len())] {
                                if P::successors(s, inline, &mut sink) == 0 && P::CHECK_DEADLOCK {
                                    sink.err |= ERR_DEADLOCK;
                                }
                            }
                        }
                        sink
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("worker panicked"))
                .collect()
        });

        let mut next = Vec::with_capacity(sinks.len());
        let level_added: u64 = sinks.iter().map(|s| s.added).sum();
        let mut err = sinks.iter().fold(0u64, |a, s| a | s.err);
        if level_added > frontier {
            err |= ERR_FRONTIER_FULL;
        }
        let inv = sinks.iter().fold(0u32, |a, s| first_failure(a, s.inv));
        check::<P>(err, inv)?;

        for s in sinks {
            tot.gen_all += s.gen_all;
            tot.gen_in += s.gen_in;
            tot.distinct += s.added;
            next.push(s.next);
        }

        cur = next;
    }

    let secs = start.elapsed().as_secs_f64();
    Ok(summary::<P>(
        "metal",
        &tot,
        secs,
        json!({
            "threads": workers,
            "slots": slots,
            "frontier": frontier,
            "alloc_s": alloc_s,
            "build_s": 0.0,
            "inline": inline,
            "levels": per_level,
        }),
    ))
}

fn parse_hex_u64(tok: &str) -> Result<u64> {
    let s = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")).unwrap_or(tok);
    u64::from_str_radix(s, 16).wrap_err_with(|| format!("invalid hex u64 {tok:?}"))
}

/// Phase 0 `metal-set`: runs the CPU `FpTable` deduplication on batches of `u64` keys
/// submitted `rounds` times concurrently within each batch, then prints
/// `<key_hex> <new_count> <member_0_or_1>` for every submitted and queried key.
pub fn set(capacity: u64, keys_path: &Path, rounds: u32, threads: usize) -> Result<()> {
    if capacity == 0 {
        bail!("--capacity must be at least 1");
    }
    if rounds == 0 {
        bail!("--rounds must be at least 1");
    }

    // Parse BATCH and QUERY sections from keys_path.
    let file = File::open(keys_path)
        .wrap_err_with(|| format!("opening keys file {}", keys_path.display()))?;
    let reader = BufReader::new(file);
    let mut batches: Vec<Vec<u64>> = Vec::new();
    let mut queries: Vec<u64> = Vec::new();
    let mut in_query = false;

    for (lineno, line) in reader.lines().enumerate() {
        let line = line.wrap_err_with(|| format!("reading {}:{}", keys_path.display(), lineno + 1))?;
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
            batches.last_mut().expect("nonempty").push(k);
        }
    }

    // Exact capacity up to 32768 (100% load fits within MAX_PROBE); 80% load above that so
    // valid runs filled to `capacity` never spuriously hit MAX_PROBE.
    let slots = if capacity <= 32_768 {
        capacity
    } else {
        capacity
            .checked_add(capacity / 4)
            .ok_or_else(|| color_eyre::eyre::eyre!("capacity {capacity} overflows"))?
    };
    let _ = buf_len(slots, 1)?;
    let table = FpTable::new(slots);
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
                            match table_insert(table_ref, key) {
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
        let member = u8::from(table_contains(&table, k));
        writeln!(out, "{k:016x} {nc} {member}")?;
    }
    out.flush()?;
    Ok(())
}

/// Phase 0 `metal-build`: validates requested model names (already checked in `Cmd::validate`).
///
/// The Phase 0 CPU stand-in statically links generated models into `tla-gpu-host`, so per-check
/// compilation is a no-op here. Phase 1/2 split Metal backends use this hook to compile and cache
/// per-model libraries and Metal shaders ahead of each check so build time is clocked separately
/// from run time.
pub fn build(_check: &str, _models: &[String]) -> Result<()> {
    Ok(())
}

/// Phase 0 `metal-fp`: computes `P::fingerprint` for every packed state in `states_path`
/// and prints one 16-digit lowercase hex `u64` per line.
pub fn fp<P: Spec>(states_path: &Path) -> Result<()> {
    let file = File::open(states_path)
        .wrap_err_with(|| format!("opening states file {}", states_path.display()))?;
    let reader = BufReader::new(file);
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut words = vec![0u64; P::W];

    for (lineno, line) in reader.lines().enumerate() {
        let line =
            line.wrap_err_with(|| format!("reading {}:{}", states_path.display(), lineno + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut count = 0usize;
        for tok in trimmed.split_whitespace() {
            if count >= P::W {
                bail!(
                    "{}:{}: expected {} words for {}, got more",
                    states_path.display(),
                    lineno + 1,
                    P::W,
                    P::NAME
                );
            }
            words[count] = parse_hex_u64(tok)
                .wrap_err_with(|| format!("{}:{}", states_path.display(), lineno + 1))?;
            count += 1;
        }
        if count != P::W {
            bail!(
                "{}:{}: expected {} words for {}, got {}",
                states_path.display(),
                lineno + 1,
                P::W,
                P::NAME,
                count
            );
        }
        let st = P::load(&words);
        let h = P::fingerprint(&st);
        writeln!(out, "{h:016x}")?;
    }
    out.flush()?;
    Ok(())
}
