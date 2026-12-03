//! Breadth-first search engines for Phase 1 bake-off and final Metal backend.
//!
//! Strategies implemented over the shared language-neutral `LoadedModel` + `MetalContext`:
//! - `Cpu`: split-dylib CPU BFS (separates expand+fp vs dedup timing for machine measurements)
//! - `GpuCpu` (Design A): GPU expands chunks into double-buffered shared memory; CPU deduplicates
//!   into unified-memory `SharedFpTable` with ARM64 software prefetching (overlapped pipeline)
//! - `GpuFilterCpu` (Design A+): GPU expands + read-only probes `SharedFpTable` to drop duplicates
//!   before writing survivors; CPU commits survivors with 64-bit CAS
//! - `RadixPart` (Design B): GPU expands + radix-partitions candidates into 256 disjoint buckets;
//!   CPU threads own disjoint cache-sized partition tables with zero atomics
//! - `SortMerge` (Design C): GPU expands + GPU/CPU radix sort + deduplicate + merge against
//!   log-structured sorted runs (LSM-style) with zero atomics

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use clap::ValueEnum;
use color_eyre::eyre::{Report, Result, bail};
use objc2_metal::MTLCommandBuffer;
use serde_json::{Value, json};

use crate::dedup::{PartitionedTable, SharedFpTable, SortedRunsSet, checked_buf_bytes};
use crate::metal_rt::{
    ExpandParams, MetalContext, ModelPipelines, PartParams, RadixPassParams, SharedBuffer, TgStats,
    UtilityPipelines, bind_buffer, bind_bytes,
};
use crate::model_abi::{ExpandBatchStats, LoadedModel};
use crate::profiler::{LevelProfile, Phase, Profiler, SignpostGuard};
use crate::trace::{self, InvFailure};

pub const ERR_INVARIANT: u64 = 1;
pub const ERR_FRONTIER_FULL: u64 = 2;
pub const ERR_ENCODING: u64 = 4;
pub const ERR_TABLE_FULL: u64 = 8;
pub const ERR_DEADLOCK: u64 = 16;
pub const ERR_SET_FULL: u64 = 32;
pub const ERR_CAND_FULL: u64 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Strategy {
    /// Automatic per-level selection (thin levels on CPU, wide levels on chosen GPU design)
    Auto,
    /// Pure CPU using split-dylib batch interface (baseline & breakdown measurement)
    Cpu,
    /// Design A: GPU generates into shared buffer, CPU inserts with prefetching (pipelined)
    GpuCpu,
    /// Design A+: GPU generates + read-only visited table filter, CPU inserts survivors
    GpuFilterCpu,
    /// Design B: GPU expands + radix-partitions into 256 buckets, lock-free CPU partition tables
    RadixPart,
    /// Design C: GPU expands + radix sort + merge against sorted LSM-style runs (zero atomics)
    SortMerge,
}

impl Strategy {
    pub fn as_str(self) -> &'static str {
        match self {
            Strategy::Auto => "auto",
            Strategy::Cpu => "cpu",
            Strategy::GpuCpu => "gpu-cpu",
            Strategy::GpuFilterCpu => "gpu-filter-cpu",
            Strategy::RadixPart => "radix-part",
            Strategy::SortMerge => "sort-merge",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BfsConfig {
    pub strategy: Strategy,
    pub threads: usize,
    pub slots: u64,
    pub frontier: u64,
    pub inline: bool,
    pub digests: bool,
    pub profile: bool,
    pub no_trace: bool,
    pub trace_limit: u64,
    /// Minimum level width to dispatch to GPU (0 = always GPU when strategy uses GPU).
    pub gpu_min_width: usize,
    /// GPU expand chunk size in frontier states.
    pub chunk_states: usize,
    /// Candidate buffer capacity (entries per double-buffer slot).
    pub cand_cap: usize,
    /// In Design C, whether to run the GPU 4-bit LSD radix sort (true) or parallel CPU radix sort (false).
    pub gpu_sort: bool,
}

#[derive(Debug)]
pub struct Stopped {
    pub err: u64,
    pub code: u32,
    pub inv: Option<InvFailure>,
    pub trace: Option<trace::Rendered>,
}

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inv = self
            .inv
            .as_ref()
            .map_or_else(|| "invariant violated".to_string(), ToString::to_string);
        f.write_str(&err_message(self.err, &inv).unwrap_or_default())
    }
}

impl std::error::Error for Stopped {}

pub fn err_message(err: u64, inv: &str) -> Option<String> {
    let names = [
        (ERR_INVARIANT, inv),
        (ERR_FRONTIER_FULL, "frontier full"),
        (ERR_ENCODING, "encoding overflow"),
        (ERR_TABLE_FULL, "table full"),
        (ERR_DEADLOCK, "deadlock"),
        (ERR_SET_FULL, "compact set full"),
    ];
    let hit: Vec<_> = names
        .iter()
        .filter(|(b, _)| err & b != 0)
        .map(|(_, s)| *s)
        .collect();
    (!hit.is_empty()).then(|| format!("checker error: {}", hit.join(", ")))
}

#[inline(always)]
pub fn first_failure(a: u32, b: u32) -> u32 {
    match (a, b) {
        (0, x) | (x, 0) => x,
        (a, b) => a.min(b),
    }
}

fn check_level_err(
    model: &LoadedModel,
    err: u64,
    inv_code: u32,
    cfg: &BfsConfig,
) -> Result<()> {
    let masked = err & !ERR_CAND_FULL;
    if masked == 0 {
        return Ok(());
    }
    if masked & (ERR_INVARIANT | ERR_DEADLOCK) == 0 {
        if let Some(m) = err_message(masked, "invariant violated") {
            bail!("{m}");
        }
        return Ok(());
    }
    let (code, inv) = if masked & ERR_INVARIANT != 0 {
        (inv_code, Some(InvFailure::parse(model, inv_code)?))
    } else {
        (0, None)
    };
    let mut stop = Stopped {
        err: masked,
        code,
        inv,
        trace: None,
    };
    if !cfg.no_trace {
        let target = if stop.err & ERR_INVARIANT != 0 {
            trace::Target::Invariant(stop.code)
        } else {
            trace::Target::Deadlock
        };
        match trace::reconstruct(model, target, cfg.threads.max(1), cfg.trace_limit)
            .and_then(|p| trace::render(model, &p, stop.inv.as_ref()))
        {
            Ok(r) => stop.trace = Some(r),
            Err(e) => eprintln!("no counterexample trace: {e}"),
        }
    }
    Err(Report::new(stop))
}

#[derive(Default)]
struct Totals {
    gen_all: u64,
    gen_in: u64,
    distinct: u64,
    depth: u64,
    widest: u64,
}

fn format_summary(
    model: &LoadedModel,
    tot: &Totals,
    secs: f64,
    extra: Value,
) -> Value {
    json!({
        "mode": "metal",
        "model": model.name,
        "w": model.w(),
        "init": model.abi().init_len,
        "distinct": tot.distinct,
        "generated_all": tot.gen_all,
        "generated_in_model": tot.gen_in,
        "depth": tot.depth,
        "widest_level": tot.widest,
        "seconds": secs,
        "distinct_per_s": if secs > 0.0 { tot.distinct as f64 / secs } else { 0.0 },
        "generated_per_s": if secs > 0.0 { tot.gen_all as f64 / secs } else { 0.0 },
        "extra": extra,
    })
}

/// Ensures `buf` can hold at least `needed_states * w` u64s (capped at `max_frontier`), growing
/// cleanly in unified shared memory.
fn ensure_frontier_buf(
    ctx: &MetalContext,
    buf: &mut SharedBuffer,
    needed_states: usize,
    max_frontier: u64,
    w: usize,
) -> Result<()> {
    let needed_bytes = needed_states
        .checked_mul(w)
        .and_then(|x| x.checked_mul(8))
        .ok_or_else(|| color_eyre::eyre::eyre!("frontier buffer byte size overflow"))?;
    if needed_bytes <= buf.alloc_bytes {
        return Ok(());
    }
    let max_bytes = checked_buf_bytes(max_frontier, w)?;
    let target = needed_bytes.next_power_of_two().min(max_bytes);
    *buf = ctx.alloc_shared(target)?;
    Ok(())
}

/// Entry point dispatching to the requested BFS strategy.
pub fn run_bfs(
    ctx: &MetalContext,
    model: &LoadedModel,
    cfg: &BfsConfig,
) -> Result<Value> {
    if cfg.slots == 0 {
        bail!("--slots must be at least 1");
    }
    if cfg.frontier == 0 {
        bail!("--frontier must be at least 1");
    }
    let w = model.w();
    // Validate 64-bit buffer bounds up front so oversize tests fail immediately
    let slots_bytes = checked_buf_bytes(cfg.slots, 1)?;
    let frontier_bytes = checked_buf_bytes(cfg.frontier, w)?;
    if slots_bytes > ctx.max_buffer_len {
        bail!(
            "visited table of {} slots ({} bytes) doesn't fit in device memory (maxBufferLength={})",
            cfg.slots,
            slots_bytes,
            ctx.max_buffer_len
        );
    }
    if frontier_bytes > ctx.max_buffer_len {
        bail!(
            "frontier of {} states of {} words ({} bytes) doesn't fit in device memory (maxBufferLength={})",
            cfg.frontier,
            w,
            frontier_bytes,
            ctx.max_buffer_len
        );
    }

    let init_len = model.abi().init_len;
    if init_len as u64 > cfg.frontier {
        bail!(
            "checker error: frontier full (Init has {} states, frontier capacity is {})",
            init_len,
            cfg.frontier
        );
    }

    let effective = match cfg.strategy {
        Strategy::Auto => Strategy::GpuFilterCpu, // updated after bake-off if another design wins!
        other => other,
    };

    match effective {
        Strategy::Cpu => run_table_bfs(ctx, model, cfg, TableMode::CpuOnly),
        Strategy::GpuCpu => run_table_bfs(ctx, model, cfg, TableMode::GpuCpu { ro_filter: false }),
        Strategy::GpuFilterCpu => {
            run_table_bfs(ctx, model, cfg, TableMode::GpuCpu { ro_filter: true })
        }
        Strategy::RadixPart => run_radix_part_bfs(ctx, model, cfg),
        Strategy::SortMerge => run_sort_merge_bfs(ctx, model, cfg),
        Strategy::Auto => unreachable!(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TableMode {
    CpuOnly,
    GpuCpu { ro_filter: bool },
}

/// Shared-table BFS supporting:
/// - `CpuOnly` (baseline + exact CPU breakdown)
/// - Design A (`GpuCpu { ro_filter: false }`): double-buffered GPU expand + overlapped prefetched CPU insert
/// - Design A+ (`GpuCpu { ro_filter: true }`): GPU expand + read-only shared table filter + CPU insert
fn run_table_bfs(
    ctx: &MetalContext,
    model: &LoadedModel,
    cfg: &BfsConfig,
    mode: TableMode,
) -> Result<Value> {
    let w = model.w();
    let workers = cfg.threads.max(1);
    let mut profiler = Profiler::new(cfg.profile);

    let (pipes_opt, shader_build_s) = match mode {
        TableMode::CpuOnly => (None, 0.0),
        TableMode::GpuCpu { .. } => {
            let (p, bs) = ctx.compile_model_pipelines(&model.source_text, &model.source_hash)?;
            (Some(p), bs)
        }
    };
    let total_build_s = model.dylib_build_s + shader_build_s;

    let t_alloc = Instant::now();
    let table = SharedFpTable::new(ctx, cfg.slots)?;
    let init_front_cap = (cfg.frontier as usize).min(262_144).max(model.abi().init_len.max(64));
    let mut cur_buf = ctx.alloc_shared(init_front_cap * w * 8)?;
    let mut next_buf = ctx.alloc_shared(init_front_cap * w * 8)?;

    // Double-buffered candidate buffers for GPU/CPU overlap within a level
    let cand_cap = cfg.cand_cap.max(65_536);
    let tg_size = 256usize;
    let max_tgs = cfg.chunk_states.div_ceil(tg_size).max(1);
    let mut gpu_slots: Option<[(SharedBuffer, SharedBuffer, SharedBuffer, SharedBuffer); 2]> =
        if pipes_opt.is_some() {
            let alloc_slot = || -> Result<_> {
                Ok((
                    ctx.alloc_shared(cand_cap * 8)?,
                    ctx.alloc_shared(cand_cap * w * 8)?,
                    ctx.alloc_shared(64)?,
                    ctx.alloc_shared(max_tgs * size_of::<TgStats>())?,
                ))
            };
            Some([alloc_slot()?, alloc_slot()?])
        } else {
            None
        };
    let alloc_s = t_alloc.elapsed().as_secs_f64();

    let start = Instant::now();
    let mut tot = Totals::default();

    // Seed Init states on CPU
    let init_words = model.init_words();
    let init_len = model.abi().init_len;
    let mut cur_len = 0usize;
    let mut seed_err = 0u64;
    let mut seed_inv = 0u32;
    {
        let mut init_fps = vec![0u64; init_len];
        if init_len > 0 {
            model.fingerprint_batch(init_words, &mut init_fps);
        }
        let cur_slice = cur_buf.as_mut_slice::<u64>(init_front_cap * w);
        for (i, &fp) in init_fps.iter().enumerate() {
            match table.insert(fp) {
                0 => {}
                1 => {
                    let st = &init_words[i * w..(i + 1) * w];
                    let c = model.invariants_one(st);
                    if c != 0 {
                        seed_err |= ERR_INVARIANT;
                        seed_inv = first_failure(seed_inv, c);
                    }
                    if (cur_len as u64) < cfg.frontier {
                        cur_slice[cur_len * w..(cur_len + 1) * w].copy_from_slice(st);
                        cur_len += 1;
                    } else {
                        seed_err |= ERR_FRONTIER_FULL;
                    }
                }
                _ => {
                    seed_err |= ERR_TABLE_FULL;
                }
            }
        }
    }
    check_level_err(model, seed_err, seed_inv, cfg)?;
    tot.gen_all += model.abi().init_generated;
    tot.gen_in += init_len as u64;
    tot.distinct += cur_len as u64;

    let mut per_level: Vec<[u64; 4]> = Vec::new();

    while cur_len > 0 {
        let level_sg = SignpostGuard::begin(Phase::Level, tot.depth, cur_len as u64);
        let t_lvl = Instant::now();

        let mut digest_ms = 0.0;
        if cfg.digests {
            let d_sg = SignpostGuard::begin(Phase::Digest, tot.depth, cur_len as u64);
            let td = Instant::now();
            let cur_slice = cur_buf.as_slice::<u64>(cur_len * w);
            let d = model.digest_words(tot.depth, cur_slice, workers);
            per_level.push(d);
            digest_ms = td.elapsed().as_secs_f64() * 1e3;
            d_sg.finish(cur_len as u64);
        }

        let depth_idx = tot.depth;
        tot.depth += 1;
        tot.widest = tot.widest.max(cur_len as u64);

        let use_gpu = pipes_opt.is_some() && !cfg.inline && cur_len >= cfg.gpu_min_width;

        let (lvl_gen_all, lvl_gen_in, lvl_added, lvl_drop_filt, lvl_err, lvl_inv, lvl_next_segs, prof) =
            if use_gpu {
                let ro_filter = matches!(mode, TableMode::GpuCpu { ro_filter: true });
                let pipes = pipes_opt.as_ref().unwrap();
                let slots_pair = gpu_slots.as_mut().unwrap();
                expand_level_gpu_cpu(
                    ctx,
                    pipes,
                    model,
                    &table,
                    &cur_buf,
                    cur_len,
                    slots_pair,
                    cand_cap,
                    cfg.chunk_states,
                    ro_filter,
                    workers,
                    cfg.frontier,
                    depth_idx,
                )?
            } else {
                expand_level_cpu_table(
                    model,
                    &table,
                    cur_buf.as_slice::<u64>(cur_len * w),
                    cur_len,
                    cfg.inline,
                    workers,
                    cfg.frontier,
                    depth_idx,
                )
            };

        let mut final_err = lvl_err;
        if lvl_added > cfg.frontier {
            final_err |= ERR_FRONTIER_FULL;
        }
        check_level_err(model, final_err, lvl_inv, cfg)?;

        // Copy per-worker new state vectors into contiguous `next_buf` shared Metal buffer
        let t_ho = Instant::now();
        let next_len = lvl_added as usize;
        if next_len > 0 {
            ensure_frontier_buf(ctx, &mut next_buf, next_len, cfg.frontier, w)?;
            copy_segments_parallel(&lvl_next_segs, next_buf.as_mut_slice::<u64>(next_len * w), workers);
        }
        let ho_ms = t_ho.elapsed().as_secs_f64() * 1e3;

        tot.gen_all += lvl_gen_all;
        tot.gen_in += lvl_gen_in;
        tot.distinct += lvl_added;

        std::mem::swap(&mut cur_buf, &mut next_buf);
        cur_len = next_len;

        let total_ms = t_lvl.elapsed().as_secs_f64() * 1e3;
        level_sg.finish(cur_len as u64);

        if profiler.enabled {
            let mut row = prof;
            row.handover_ms += ho_ms;
            row.digest_ms = digest_ms;
            row.total_ms = total_ms;
            profiler.push(row);
        }
    }

    let secs = start.elapsed().as_secs_f64();
    profiler.print_stderr();

    let mut extra = json!({
        "strategy": cfg.strategy.as_str(),
        "device": ctx.device_name,
        "threads": workers,
        "slots": cfg.slots,
        "frontier": cfg.frontier,
        "alloc_s": alloc_s,
        "build_s": total_build_s,
        "inline": cfg.inline,
    });
    if cfg.digests {
        extra["levels"] = json!(per_level);
    }
    Ok(format_summary(model, &tot, secs, extra))
}

/// CPU level expansion over `SharedFpTable` using batched `expand_batch_flat` + ARM64 prefetched
/// `insert_batch_prefetched`, accurately measuring expand+fp time separately from dedup time.
#[allow(clippy::too_many_arguments)]
fn expand_level_cpu_table(
    model: &LoadedModel,
    table: &SharedFpTable,
    cur_words: &[u64],
    cur_len: usize,
    inline: bool,
    workers: usize,
    frontier_cap: u64,
    depth: u64,
) -> (u64, u64, u64, u64, u64, u32, Vec<Vec<u64>>, LevelProfile) {
    let sg = SignpostGuard::begin(Phase::Expand, depth, cur_len as u64);
    let w = model.w();
    const CHUNK: usize = 512;
    const LOCAL_CAP: usize = 4096;
    let n_chunks = cur_len.div_ceil(CHUNK);
    let idx = AtomicUsize::new(0);
    let next_len = AtomicU64::new(0);

    struct WorkerRes {
        next_words: Vec<u64>,
        gen_all: u64,
        gen_in: u64,
        added: u64,
        err: u64,
        inv: u32,
        expand_ns: u64,
        dedup_ns: u64,
    }

    let t_wall = Instant::now();
    let results: Vec<WorkerRes> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..workers.min(n_chunks.max(1)))
            .map(|_| {
                sc.spawn(|| {
                    let mut res = WorkerRes {
                        next_words: Vec::new(),
                        gen_all: 0,
                        gen_in: 0,
                        added: 0,
                        err: 0,
                        inv: 0,
                        expand_ns: 0,
                        dedup_ns: 0,
                    };
                    let mut out_fps = vec![0u64; LOCAL_CAP];
                    let mut out_states = vec![0u64; LOCAL_CAP * w];
                    let mut reserved_rem = 0u64;

                    let reserve_slot = |reserved_rem: &mut u64| -> bool {
                        if *reserved_rem > 0 {
                            *reserved_rem -= 1;
                            return true;
                        }
                        let batch = if frontier_cap < 65_536 { 1 } else { 1024 };
                        let base = next_len.fetch_add(batch, Ordering::Relaxed);
                        if base >= frontier_cap {
                            return false;
                        }
                        let avail = (frontier_cap - base).min(batch);
                        *reserved_rem = avail - 1;
                        true
                    };

                    loop {
                        let c = idx.fetch_add(1, Ordering::Relaxed);
                        if c >= n_chunks {
                            break;
                        }
                        let mut pos = c * CHUNK;
                        let end = (pos + CHUNK).min(cur_len);

                        while pos < end {
                            let t0 = Instant::now();
                            let st = model.expand_batch_flat(
                                &cur_words[pos * w..end * w],
                                end - pos,
                                inline,
                                &mut out_fps,
                                &mut out_states,
                            );
                            res.expand_ns += t0.elapsed().as_nanos() as u64;

                            if st.overflow == 2 {
                                // Single state produced > LOCAL_CAP successors (huge family loop): use callback
                                struct CbCtx<'a> {
                                    w: usize,
                                    table: &'a SharedFpTable,
                                    model: &'a LoadedModel,
                                    res: &'a mut WorkerRes,
                                    next_len: &'a AtomicU64,
                                    frontier_cap: u64,
                                    reserved_rem: &'a mut u64,
                                }
                                extern "C" fn on_emit(ctx: *mut c_void, fp: u64, sw: *const u64) {
                                    let c = unsafe { &mut *(ctx as *mut CbCtx) };
                                    if c.res.err & (ERR_TABLE_FULL | ERR_FRONTIER_FULL) != 0 {
                                        return;
                                    }
                                    match c.table.insert(fp) {
                                        0 => {}
                                        1 => {
                                            c.res.added += 1;
                                            let sl = unsafe { std::slice::from_raw_parts(sw, c.w) };
                                            let code = c.model.invariants_one(sl);
                                            if code != 0 {
                                                c.res.err |= ERR_INVARIANT;
                                                c.res.inv = first_failure(c.res.inv, code);
                                            }
                                            let ok = if *c.reserved_rem > 0 {
                                                *c.reserved_rem -= 1;
                                                true
                                            } else {
                                                let batch = if c.frontier_cap < 65_536 { 1 } else { 1024 };
                                                let base = c.next_len.fetch_add(batch, Ordering::Relaxed);
                                                if base >= c.frontier_cap {
                                                    false
                                                } else {
                                                    *c.reserved_rem = (c.frontier_cap - base).min(batch) - 1;
                                                    true
                                                }
                                            };
                                            if ok {
                                                c.res.next_words.extend_from_slice(sl);
                                            } else {
                                                c.res.err |= ERR_FRONTIER_FULL;
                                            }
                                        }
                                        _ => c.res.err |= ERR_TABLE_FULL,
                                    }
                                }
                                let mut cb_ctx = CbCtx {
                                    w,
                                    table,
                                    model,
                                    res: &mut res,
                                    next_len: &next_len,
                                    frontier_cap,
                                    reserved_rem: &mut reserved_rem,
                                };
                                let mut cb_stats = ExpandBatchStats::default();
                                (model.abi().expand_batch_cb)(
                                    cur_words[pos * w..].as_ptr(),
                                    1,
                                    inline,
                                    &mut cb_ctx as *mut CbCtx as *mut c_void,
                                    on_emit,
                                    &mut cb_stats,
                                );
                                res.gen_all += cb_stats.gen_all;
                                res.gen_in += cb_stats.gen_in;
                                if cb_stats.overflow != 0 {
                                    res.err |= ERR_ENCODING;
                                }
                                if cb_stats.deadlock != 0 {
                                    res.err |= ERR_DEADLOCK;
                                }
                                pos += 1;
                                continue;
                            }

                            res.gen_all += st.gen_all;
                            res.gen_in += st.gen_in;
                            if st.overflow != 0 {
                                res.err |= ERR_ENCODING;
                            }
                            if st.deadlock != 0 {
                                res.err |= ERR_DEADLOCK;
                            }
                            pos += st.states_consumed;

                            if st.emitted > 0 && res.err & (ERR_TABLE_FULL | ERR_FRONTIER_FULL) == 0 {
                                let t1 = Instant::now();
                                let full = table.insert_batch_prefetched(
                                    &out_fps[..st.emitted],
                                    |j, _fp| {
                                        res.added += 1;
                                        let sl = &out_states[j * w..(j + 1) * w];
                                        let c = model.invariants_one(sl);
                                        if c != 0 {
                                            res.err |= ERR_INVARIANT;
                                            res.inv = first_failure(res.inv, c);
                                        }
                                        if reserve_slot(&mut reserved_rem) {
                                            res.next_words.extend_from_slice(sl);
                                        } else {
                                            res.err |= ERR_FRONTIER_FULL;
                                        }
                                    },
                                );
                                if full {
                                    res.err |= ERR_TABLE_FULL;
                                }
                                res.dedup_ns += t1.elapsed().as_nanos() as u64;
                            }
                        }
                    }
                    res
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("cpu bfs worker panicked"))
            .collect()
    });
    let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;

    let mut gen_all = 0u64;
    let mut gen_in = 0u64;
    let mut added = 0u64;
    let mut err = 0u64;
    let mut inv = 0u32;
    let mut segs = Vec::with_capacity(results.len());
    let mut sum_exp_ns = 0u64;
    let mut sum_ded_ns = 0u64;
    for r in results {
        gen_all += r.gen_all;
        gen_in += r.gen_in;
        added += r.added;
        err |= r.err;
        inv = first_failure(inv, r.inv);
        sum_exp_ns += r.expand_ns;
        sum_ded_ns += r.dedup_ns;
        segs.push(r.next_words);
    }
    let tot_ns = (sum_exp_ns + sum_ded_ns).max(1) as f64;
    let expand_ms = wall_ms * (sum_exp_ns as f64 / tot_ns);
    let dedup_ms = wall_ms * (sum_ded_ns as f64 / tot_ns);

    sg.finish(added);
    let prof = LevelProfile {
        depth,
        path: "cpu",
        width: cur_len as u64,
        generated_all: gen_all,
        generated_in: gen_in,
        dropped_filter: 0,
        dropped_batch_dup: 0,
        dropped_table_dup: gen_in.saturating_sub(added),
        added,
        expand_ms,
        handover_ms: 0.0,
        dedup_ms,
        launch_wait_ms: 0.0,
        digest_ms: 0.0,
        total_ms: 0.0,
    };
    (gen_all, gen_in, added, 0, err, inv, segs, prof)
}

/// GPU expand (+ optional read-only shared table filter) into double-buffered shared candidate
/// buffers, overlapped with multi-threaded prefetched CPU 64-bit CAS insertion!
#[allow(clippy::too_many_arguments)]
fn expand_level_gpu_cpu(
    ctx: &MetalContext,
    pipes: &ModelPipelines,
    model: &LoadedModel,
    table: &SharedFpTable,
    cur_buf: &SharedBuffer,
    cur_len: usize,
    slots: &mut [(SharedBuffer, SharedBuffer, SharedBuffer, SharedBuffer); 2],
    cand_cap: usize,
    chunk_states: usize,
    ro_filter: bool,
    workers: usize,
    frontier_cap: u64,
    depth: u64,
) -> Result<(u64, u64, u64, u64, u64, u32, Vec<Vec<u64>>, LevelProfile)> {
    let w = model.w();
    let tg_size = 256usize;
    let mut gen_all = 0u64;
    let mut gen_in = 0u64;
    let mut drop_filt = 0u64;
    let mut added = 0u64;
    let mut err = 0u64;
    let mut inv = 0u32;
    let mut all_segs: Vec<Vec<u64>> = Vec::new();
    let next_len_atomic = AtomicU64::new(0);

    let mut gpu_expand_ms = 0.0;
    let mut launch_wait_ms = 0.0;
    let mut dedup_ms = 0.0;

    let mut pos = 0usize;
    let mut span = chunk_states.min(cur_len).max(1);
    let mut ok_streak = 0u32;

    // Launch helper for one chunk into slot `s_idx`
    let launch_chunk = |slot: &mut (SharedBuffer, SharedBuffer, SharedBuffer, SharedBuffer),
                        base: usize,
                        count: usize|
     -> Result<(objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn MTLCommandBuffer>>, usize)> {
        // Zero atomic counter `cand_len`
        slot.2.as_mut_slice::<u32>(1)[0] = 0;
        let n_tgs = count.div_ceil(tg_size).max(1);
        let params = ExpandParams {
            base: base as u64,
            count: count as u64,
            cand_cap: cand_cap as u64,
            table_cap: table.cap,
            filter_mode: u32::from(ro_filter),
            _pad: 0,
        };
        let cb = ctx.dispatch_threadgroups_async(
            pipes.expand_emit_pipe.as_ref(),
            n_tgs,
            tg_size,
            |enc| unsafe {
                bind_buffer(enc, cur_buf, 0, 0);
                bind_buffer(enc, &slot.0, 0, 1);
                bind_buffer(enc, &slot.1, 0, 2);
                bind_buffer(enc, &slot.2, 0, 3);
                bind_buffer(enc, &slot.3, 0, 4);
                bind_buffer(enc, &table.buf, 0, 5);
                bind_bytes(enc, &params, 6);
            },
        )?;
        Ok((cb, n_tgs))
    };

    // Simple, rock-solid double-buffered overlap:
    // While CPU deduplicates slot `cur_slot`, GPU expands the next chunk into slot `1 - cur_slot`.
    // Note: if `ro_filter` is true, GPU reads `table` while CPU writes `table` — safe because
    // ARM64 aligned 64-bit stores are single-copy atomic and slots only transition `0 -> final_fp`
    // once; a stale `0` merely survives to CPU CAS!
    let mut active_slot = 0usize;
    let mut pending: Option<(
        usize,
        usize,
        usize,
        objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn MTLCommandBuffer>>,
        usize,
    )> = None;

    // Kick off first chunk
    if pos < cur_len {
        let count = span.min(cur_len - pos);
        let (cb, n_tgs) = launch_chunk(&mut slots[active_slot], pos, count)?;
        pending = Some((active_slot, pos, count, cb, n_tgs));
        pos += count;
    }

    while let Some((s_idx, c_base, c_count, cb, n_tgs)) = pending.take() {
        let lw_sg = SignpostGuard::begin(Phase::LaunchWait, depth, c_count as u64);
        let tw = Instant::now();
        cb.waitUntilCompleted();
        MetalContext::check_cmd_buf(cb.as_ref())?;
        let wait_s = tw.elapsed().as_secs_f64();
        let gpu_s = (cb.GPUEndTime() - cb.GPUStartTime()).max(0.0);
        launch_wait_ms += wait_s * 1e3;
        gpu_expand_ms += gpu_s * 1e3;
        lw_sg.finish(c_count as u64);

        let raw_len = slots[s_idx].2.as_slice::<u32>(1)[0] as usize;
        let tg_stats = slots[s_idx].3.as_slice::<TgStats>(n_tgs);
        let mut c_ga = 0u64;
        let mut c_gi = 0u64;
        let mut c_df = 0u64;
        let mut c_err = 0u64;
        for ts in tg_stats {
            c_ga += ts.gen_all;
            c_gi += ts.gen_in;
            c_df += ts.extra_u64;
            c_err |= ts.err_and_extra;
        }

        if raw_len > cand_cap || (c_err & ERR_CAND_FULL != 0) {
            // Candidate buffer overflowed for this span: roll back `pos` to `c_base`, halve `span`, retry!
            ok_streak = 0;
            if c_count > 1 {
                span = (c_count / 2).max(1);
                pos = c_base;
                let retry_count = span.min(cur_len - pos);
                let (rcb, rn_tgs) = launch_chunk(&mut slots[s_idx], pos, retry_count)?;
                pending = Some((s_idx, pos, retry_count, rcb, rn_tgs));
                pos += retry_count;
                continue;
            } else {
                // Single state produced > cand_cap successors: handle that 1 state on CPU!
                let (ga1, gi1, ad1, _, e1, i1, segs1, _) = expand_level_cpu_table(
                    model,
                    table,
                    &cur_buf.as_slice::<u64>(cur_len * w)[c_base * w..(c_base + 1) * w],
                    1,
                    false,
                    1,
                    frontier_cap.saturating_sub(added),
                    depth,
                );
                gen_all += ga1;
                gen_in += gi1;
                added += ad1;
                err |= e1;
                inv = first_failure(inv, i1);
                all_segs.extend(segs1);
                if pos < cur_len {
                    let count = span.min(cur_len - pos);
                    let (ncb, nn_tgs) = launch_chunk(&mut slots[s_idx], pos, count)?;
                    pending = Some((s_idx, pos, count, ncb, nn_tgs));
                    pos += count;
                }
                continue;
            }
        }

        ok_streak += 1;
        if ok_streak >= 8 && span < chunk_states {
            span = (span * 2).min(chunk_states);
            ok_streak = 0;
        }

        gen_all += c_ga;
        gen_in += c_gi;
        drop_filt += c_df;
        err |= c_err & !ERR_CAND_FULL;

        // Immediately launch NEXT chunk on the OTHER buffer slot so GPU runs concurrently with CPU dedup!
        let other_slot = 1 - s_idx;
        if pos < cur_len {
            let next_count = span.min(cur_len - pos);
            let (ncb, nn_tgs) = launch_chunk(&mut slots[other_slot], pos, next_count)?;
            pending = Some((other_slot, pos, next_count, ncb, nn_tgs));
            pos += next_count;
            active_slot = other_slot;
        }

        // Now CPU threads deduplicate the `raw_len` candidates in `slots[s_idx]` with prefetching!
        if raw_len > 0 {
            let dd_sg = SignpostGuard::begin(Phase::Dedup, depth, raw_len as u64);
            let td = Instant::now();
            let fps_slice = slots[s_idx].0.as_slice::<u64>(raw_len);
            let states_slice = slots[s_idx].1.as_slice::<u64>(raw_len * w);

            let (c_added, c_err_dd, c_inv_dd, segs) = dedup_candidates_cpu_table(
                model,
                table,
                fps_slice,
                states_slice,
                workers,
                &next_len_atomic,
                frontier_cap,
            );
            dedup_ms += td.elapsed().as_secs_f64() * 1e3;
            dd_sg.finish(c_added);

            added += c_added;
            err |= c_err_dd;
            inv = first_failure(inv, c_inv_dd);
            all_segs.extend(segs);
        }
    }

    let prof = LevelProfile {
        depth,
        path: if ro_filter { "gpu-filter-cpu" } else { "gpu-cpu" },
        width: cur_len as u64,
        generated_all: gen_all,
        generated_in: gen_in,
        dropped_filter: drop_filt,
        dropped_batch_dup: 0,
        dropped_table_dup: gen_in.saturating_sub(drop_filt).saturating_sub(added),
        added,
        expand_ms: gpu_expand_ms,
        handover_ms: 0.0,
        dedup_ms,
        launch_wait_ms,
        digest_ms: 0.0,
        total_ms: 0.0,
    };
    Ok((gen_all, gen_in, added, drop_filt, err, inv, all_segs, prof))
}

fn dedup_candidates_cpu_table(
    model: &LoadedModel,
    table: &SharedFpTable,
    fps: &[u64],
    states: &[u64],
    workers: usize,
    next_len_atomic: &AtomicU64,
    frontier_cap: u64,
) -> (u64, u64, u32, Vec<Vec<u64>>) {
    let n = fps.len();
    let w = model.w();
    let use_workers = if n < 8192 { 1 } else { workers.min(n.div_ceil(4096)) };
    const SUB: usize = 4096;
    let n_chunks = n.div_ceil(SUB);
    let idx = AtomicUsize::new(0);

    let res: Vec<(u64, u64, u32, Vec<u64>)> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..use_workers)
            .map(|_| {
                sc.spawn(|| {
                    let mut local_added = 0u64;
                    let mut local_err = 0u64;
                    let mut local_inv = 0u32;
                    let mut local_next = Vec::new();
                    let mut reserved_rem = 0u64;

                    loop {
                        let c = idx.fetch_add(1, Ordering::Relaxed);
                        if c >= n_chunks {
                            break;
                        }
                        if local_err & (ERR_TABLE_FULL | ERR_FRONTIER_FULL) != 0 {
                            break;
                        }
                        let lo = c * SUB;
                        let hi = (lo + SUB).min(n);
                        let full = table.insert_batch_prefetched(&fps[lo..hi], |off, _fp| {
                            let j = lo + off;
                            local_added += 1;
                            let sl = &states[j * w..(j + 1) * w];
                            let code = model.invariants_one(sl);
                            if code != 0 {
                                local_err |= ERR_INVARIANT;
                                local_inv = first_failure(local_inv, code);
                            }
                            let ok = if reserved_rem > 0 {
                                reserved_rem -= 1;
                                true
                            } else {
                                let batch = if frontier_cap < 65_536 { 1 } else { 1024 };
                                let base = next_len_atomic.fetch_add(batch, Ordering::Relaxed);
                                if base >= frontier_cap {
                                    false
                                } else {
                                    reserved_rem = (frontier_cap - base).min(batch) - 1;
                                    true
                                }
                            };
                            if ok {
                                local_next.extend_from_slice(sl);
                            } else {
                                local_err |= ERR_FRONTIER_FULL;
                            }
                        });
                        if full {
                            local_err |= ERR_TABLE_FULL;
                        }
                    }
                    (local_added, local_err, local_inv, local_next)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("dedup worker panicked"))
            .collect()
    });

    let mut added = 0u64;
    let mut err = 0u64;
    let mut inv = 0u32;
    let mut segs = Vec::with_capacity(res.len());
    for (a, e, i, v) in res {
        added += a;
        err |= e;
        inv = first_failure(inv, i);
        if !v.is_empty() {
            segs.push(v);
        }
    }
    (added, err, inv, segs)
}

// ===========================================================================
// Design B: Radix-Partitioned Table (256 disjoint single-owner slices, 0 atomics)
// ===========================================================================

fn run_radix_part_bfs(
    ctx: &MetalContext,
    model: &LoadedModel,
    cfg: &BfsConfig,
) -> Result<Value> {
    const PART_BITS: u32 = 8;
    const NUM_PARTS: usize = 1 << PART_BITS;
    let w = model.w();
    let workers = cfg.threads.max(1);
    let mut profiler = Profiler::new(cfg.profile);

    let (pipes, shader_build_s) =
        ctx.compile_model_pipelines(&model.source_text, &model.source_hash)?;
    let total_build_s = model.dylib_build_s + shader_build_s;

    let t_alloc = Instant::now();
    let mut ptable = PartitionedTable::new(cfg.slots, PART_BITS)?;
    let init_front_cap = (cfg.frontier as usize).min(262_144).max(model.abi().init_len.max(64));
    let mut cur_buf = ctx.alloc_shared(init_front_cap * w * 8)?;
    let mut next_buf = ctx.alloc_shared(init_front_cap * w * 8)?;

    let cand_cap = cfg.cand_cap.max(65_536);
    let tg_size = 256usize;
    let max_tgs = cfg.chunk_states.div_ceil(tg_size).max(1);
    let mut cand_fps_buf = ctx.alloc_shared(cand_cap * 8)?;
    let mut cand_states_buf = ctx.alloc_shared(cand_cap * w * 8)?;
    let mut part_counts_buf = ctx.alloc_shared(NUM_PARTS * 4)?;
    let mut part_cursors_buf = ctx.alloc_shared(NUM_PARTS * 4)?;
    let mut tg_stats_buf = ctx.alloc_shared(max_tgs * size_of::<TgStats>())?;
    let alloc_s = t_alloc.elapsed().as_secs_f64();

    let start = Instant::now();
    let mut tot = Totals::default();

    // Seed Init
    let init_words = model.init_words();
    let init_len = model.abi().init_len;
    let mut cur_len = 0usize;
    let mut seed_err = 0u64;
    let mut seed_inv = 0u32;
    {
        let mut init_fps = vec![0u64; init_len];
        if init_len > 0 {
            model.fingerprint_batch(init_words, &mut init_fps);
        }
        let cur_slice = cur_buf.as_mut_slice::<u64>(init_front_cap * w);
        for (i, &fp) in init_fps.iter().enumerate() {
            let p = (fp >> (64 - PART_BITS)) as usize;
            match PartitionedTable::insert_part(&mut ptable.parts[p], fp) {
                0 => {}
                1 => {
                    let st = &init_words[i * w..(i + 1) * w];
                    let c = model.invariants_one(st);
                    if c != 0 {
                        seed_err |= ERR_INVARIANT;
                        seed_inv = first_failure(seed_inv, c);
                    }
                    if (cur_len as u64) < cfg.frontier {
                        cur_slice[cur_len * w..(cur_len + 1) * w].copy_from_slice(st);
                        cur_len += 1;
                    } else {
                        seed_err |= ERR_FRONTIER_FULL;
                    }
                }
                _ => seed_err |= ERR_TABLE_FULL,
            }
        }
    }
    check_level_err(model, seed_err, seed_inv, cfg)?;
    tot.gen_all += model.abi().init_generated;
    tot.gen_in += init_len as u64;
    tot.distinct += cur_len as u64;

    let mut per_level: Vec<[u64; 4]> = Vec::new();
    let mut part_offsets = [0usize; NUM_PARTS + 1];

    while cur_len > 0 {
        let level_sg = SignpostGuard::begin(Phase::Level, tot.depth, cur_len as u64);
        let t_lvl = Instant::now();
        let mut digest_ms = 0.0;
        if cfg.digests {
            let td = Instant::now();
            let d = model.digest_words(tot.depth, cur_buf.as_slice::<u64>(cur_len * w), workers);
            per_level.push(d);
            digest_ms = td.elapsed().as_secs_f64() * 1e3;
        }

        let depth_idx = tot.depth;
        tot.depth += 1;
        tot.widest = tot.widest.max(cur_len as u64);

        let mut lvl_ga = 0u64;
        let mut lvl_gi = 0u64;
        let mut lvl_added = 0u64;
        let mut lvl_err = 0u64;
        let mut lvl_inv = 0u32;
        let mut lvl_segs: Vec<Vec<u64>> = Vec::new();
        let mut gpu_ms = 0.0;
        let mut wait_ms = 0.0;
        let mut dedup_ms = 0.0;

        let mut pos = 0usize;
        let mut span = cfg.chunk_states.min(cur_len).max(1);
        let next_len_atomic = AtomicU64::new(0);

        while pos < cur_len {
            let count = span.min(cur_len - pos);
            let n_tgs = count.div_ceil(tg_size).max(1);
            part_counts_buf.as_mut_slice::<u32>(NUM_PARTS).fill(0);
            let params = PartParams {
                base: pos as u64,
                count: count as u64,
                cand_cap: cand_cap as u64,
                part_bits: PART_BITS,
                _pad: 0,
            };

            let p_sg = SignpostGuard::begin(Phase::Partition, depth_idx, count as u64);
            let tw1 = Instant::now();
            let g1 = ctx.dispatch_threadgroups_sync(
                pipes.part_count_pipe.as_ref(),
                n_tgs,
                tg_size,
                |enc| unsafe {
                    bind_buffer(enc, &cur_buf, 0, 0);
                    bind_buffer(enc, &part_counts_buf, 0, 1);
                    bind_buffer(enc, &tg_stats_buf, 0, 2);
                    bind_bytes(enc, &params, 3);
                },
            )?;
            wait_ms += tw1.elapsed().as_secs_f64() * 1e3;
            gpu_ms += g1 * 1e3;

            let counts = part_counts_buf.as_slice::<u32>(NUM_PARTS);
            let mut running = 0usize;
            for p in 0..NUM_PARTS {
                part_offsets[p] = running;
                running += counts[p] as usize;
            }
            part_offsets[NUM_PARTS] = running;

            if running > cand_cap {
                if count > 1 {
                    span = (count / 2).max(1);
                    p_sg.finish(0);
                    continue;
                } else {
                    // Single state overflowed cand_cap: expand via CPU callback directly into ptable
                    p_sg.finish(0);
                    bail!("single state exceeded candidate buffer capacity ({cand_cap}) in radix-part");
                }
            }

            let tgs = tg_stats_buf.as_slice::<TgStats>(n_tgs);
            for ts in tgs {
                lvl_ga += ts.gen_all;
                lvl_gi += ts.gen_in;
                lvl_err |= ts.err_and_extra;
            }

            if running > 0 {
                let cursors = part_cursors_buf.as_mut_slice::<u32>(NUM_PARTS);
                for p in 0..NUM_PARTS {
                    cursors[p] = part_offsets[p] as u32;
                }
                let tw2 = Instant::now();
                let g2 = ctx.dispatch_threadgroups_sync(
                    pipes.part_scatter_pipe.as_ref(),
                    n_tgs,
                    tg_size,
                    |enc| unsafe {
                        bind_buffer(enc, &cur_buf, 0, 0);
                        bind_buffer(enc, &cand_fps_buf, 0, 1);
                        bind_buffer(enc, &cand_states_buf, 0, 2);
                        bind_buffer(enc, &part_cursors_buf, 0, 3);
                        bind_bytes(enc, &params, 4);
                    },
                )?;
                wait_ms += tw2.elapsed().as_secs_f64() * 1e3;
                gpu_ms += g2 * 1e3;
            }
            p_sg.finish(running as u64);

            // Lock-free per-partition CPU dedup: each thread claims exclusive ownership of partitions!
            if running > 0 {
                let dd_sg = SignpostGuard::begin(Phase::Dedup, depth_idx, running as u64);
                let td = Instant::now();
                let fps_all = cand_fps_buf.as_slice::<u64>(running);
                let st_all = cand_states_buf.as_slice::<u64>(running * w);
                let next_p = AtomicUsize::new(0);
                // Split `ptable.parts` cleanly into mutable chunks per partition via raw pointers
                // SAFETY: each partition index `p in 0..NUM_PARTS` is claimed by at most one thread via atomic fetch_add.
                let parts_ptr = ptable.parts.as_mut_ptr() as usize;
                let res: Vec<(u64, u64, u32, Vec<u64>)> = std::thread::scope(|sc| {
                    let handles: Vec<_> = (0..workers.min(NUM_PARTS))
                        .map(|_| {
                            let next_p = &next_p;
                            let next_len_atomic = &next_len_atomic;
                            sc.spawn(move || {
                                let mut la = 0u64;
                                let mut le = 0u64;
                                let mut li = 0u32;
                                let mut ln = Vec::new();
                                let mut rem = 0u64;
                                loop {
                                    let p = next_p.fetch_add(1, Ordering::Relaxed);
                                    if p >= NUM_PARTS {
                                        break;
                                    }
                                    let lo = part_offsets[p];
                                    let hi = part_offsets[p + 1];
                                    if lo == hi {
                                        continue;
                                    }
                                    let part_vec = unsafe { &mut *(parts_ptr as *mut Vec<u64>).add(p) };
                                    let full = PartitionedTable::insert_part_batch_prefetched(
                                        part_vec.as_mut_slice(),
                                        &fps_all[lo..hi],
                                        |off, _fp| {
                                            let j = lo + off;
                                            la += 1;
                                            let sl = &st_all[j * w..(j + 1) * w];
                                            let code = model.invariants_one(sl);
                                            if code != 0 {
                                                le |= ERR_INVARIANT;
                                                li = first_failure(li, code);
                                            }
                                            let ok = if rem > 0 {
                                                rem -= 1;
                                                true
                                            } else {
                                                let batch = if cfg.frontier < 65_536 { 1 } else { 1024 };
                                                let base = next_len_atomic.fetch_add(batch, Ordering::Relaxed);
                                                if base >= cfg.frontier {
                                                    false
                                                } else {
                                                    rem = (cfg.frontier - base).min(batch) - 1;
                                                    true
                                                }
                                            };
                                            if ok {
                                                ln.extend_from_slice(sl);
                                            } else {
                                                le |= ERR_FRONTIER_FULL;
                                            }
                                        },
                                    );
                                    if full {
                                        le |= ERR_TABLE_FULL;
                                    }
                                }
                                (la, le, li, ln)
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("radix-part worker panicked"))
                        .collect()
                });
                dedup_ms += td.elapsed().as_secs_f64() * 1e3;
                for (a, e, i, v) in res {
                    lvl_added += a;
                    lvl_err |= e;
                    lvl_inv = first_failure(lvl_inv, i);
                    if !v.is_empty() {
                        lvl_segs.push(v);
                    }
                }
                dd_sg.finish(lvl_added);
            }

            pos += count;
        }

        if lvl_added > cfg.frontier {
            lvl_err |= ERR_FRONTIER_FULL;
        }
        check_level_err(model, lvl_err, lvl_inv, cfg)?;

        let t_ho = Instant::now();
        let next_len = lvl_added as usize;
        if next_len > 0 {
            ensure_frontier_buf(ctx, &mut next_buf, next_len, cfg.frontier, w)?;
            copy_segments_parallel(&lvl_segs, next_buf.as_mut_slice::<u64>(next_len * w), workers);
        }
        let ho_ms = t_ho.elapsed().as_secs_f64() * 1e3;

        let level_width = cur_len as u64;
        tot.gen_all += lvl_ga;
        tot.gen_in += lvl_gi;
        tot.distinct += lvl_added;
        std::mem::swap(&mut cur_buf, &mut next_buf);
        cur_len = next_len;

        let total_ms = t_lvl.elapsed().as_secs_f64() * 1e3;
        level_sg.finish(cur_len as u64);
        if profiler.enabled {
            profiler.push(LevelProfile {
                depth: depth_idx,
                path: "radix-part",
                width: level_width,
                generated_all: lvl_ga,
                generated_in: lvl_gi,
                dropped_filter: 0,
                dropped_batch_dup: 0,
                dropped_table_dup: lvl_gi.saturating_sub(lvl_added),
                added: lvl_added,
                expand_ms: gpu_ms,
                handover_ms: ho_ms,
                dedup_ms,
                launch_wait_ms: wait_ms,
                digest_ms,
                total_ms,
            });
        }
    }

    let secs = start.elapsed().as_secs_f64();
    profiler.print_stderr();
    let mut extra = json!({
        "strategy": "radix-part",
        "device": ctx.device_name,
        "threads": workers,
        "slots": cfg.slots,
        "frontier": cfg.frontier,
        "alloc_s": alloc_s,
        "build_s": total_build_s,
        "inline": cfg.inline,
    });
    if cfg.digests {
        extra["levels"] = json!(per_level);
    }
    Ok(format_summary(model, &tot, secs, extra))
}

// ===========================================================================
// Design C: Sort-and-Merge (Delayed Duplicate Detection + Sorted LSM Runs)
// ===========================================================================

/// 16-pass (4-bit) strictly stable GPU LSD radix sort of `(keys, vals)` in unified shared memory.
pub(crate) fn gpu_radix_sort_pairs(
    ctx: &MetalContext,
    util: &UtilityPipelines,
    keys_a: &mut SharedBuffer,
    vals_a: &mut SharedBuffer,
    keys_b: &mut SharedBuffer,
    vals_b: &mut SharedBuffer,
    hists_buf: &mut SharedBuffer,
    n: usize,
) -> Result<f64> {
    if n <= 1 {
        return Ok(0.0);
    }
    let tg_size = 256usize;
    let elems_per_block = 4096usize;
    let num_blocks = n.div_ceil(elems_per_block).max(1);
    let mut gpu_ms = 0.0;

    for pass in 0..16u32 {
        let shift = pass * 4;
        let params = RadixPassParams {
            n: n as u32,
            shift,
            num_blocks: num_blocks as u32,
            elems_per_block: elems_per_block as u32,
        };
        let (src_k, src_v, dst_k, dst_v) = if pass % 2 == 0 {
            (&*keys_a, &*vals_a, &*keys_b, &*vals_b)
        } else {
            (&*keys_b, &*vals_b, &*keys_a, &*vals_a)
        };

        let g1 = ctx.dispatch_threadgroups_sync(
            util.radix_hist_pipe.as_ref(),
            num_blocks,
            tg_size,
            |enc| unsafe {
                bind_buffer(enc, src_k, 0, 0);
                bind_buffer(enc, hists_buf, 0, 1);
                bind_bytes(enc, &params, 2);
            },
        )?;
        gpu_ms += g1 * 1e3;

        // Fast exclusive prefix sum over `16 * num_blocks` u32s on CPU (microseconds for <= 4096 blocks!)
        let h_slice = hists_buf.as_mut_slice::<u32>(16 * num_blocks);
        let mut sum = 0u32;
        for v in h_slice.iter_mut() {
            let cur = *v;
            *v = sum;
            sum += cur;
        }

        let g2 = ctx.dispatch_threadgroups_sync(
            util.radix_scatter_pipe.as_ref(),
            num_blocks,
            tg_size,
            |enc| unsafe {
                bind_buffer(enc, src_k, 0, 0);
                bind_buffer(enc, src_v, 0, 1);
                bind_buffer(enc, dst_k, 0, 2);
                bind_buffer(enc, dst_v, 0, 3);
                bind_buffer(enc, hists_buf, 0, 4);
                bind_bytes(enc, &params, 5);
            },
        )?;
        gpu_ms += g2 * 1e3;
    }
    // 16 passes (even) -> final sorted output is back in `keys_a`, `vals_a`!
    Ok(gpu_ms)
}

/// Parallel CPU 8-bit MSD partition + per-partition unstable sort of `(u64, u32)` pairs.
pub(crate) fn cpu_par_sort_pairs(keys: &[u64], out: &mut Vec<(u64, u32)>, workers: usize) {
    let n = keys.len();
    out.clear();
    if n == 0 {
        return;
    }
    if n < 65_536 || workers <= 1 {
        out.extend(keys.iter().enumerate().map(|(i, &k)| (k, i as u32)));
        out.sort_unstable_by_key(|&(k, _)| k);
        return;
    }

    // 256-bucket MSD scatter by top byte, then sort each bucket in parallel
    let mut counts = [0usize; 256];
    for &k in keys {
        counts[(k >> 56) as usize] += 1;
    }
    let mut offsets = [0usize; 257];
    let mut running = 0usize;
    for b in 0..256 {
        offsets[b] = running;
        running += counts[b];
    }
    offsets[256] = running;

    out.resize(n, (0, 0));
    let mut cursors = [0usize; 256];
    cursors.copy_from_slice(&offsets[..256]);
    for (i, &k) in keys.iter().enumerate() {
        let b = (k >> 56) as usize;
        let pos = cursors[b];
        cursors[b] = pos + 1;
        out[pos] = (k, i as u32);
    }

    let next_b = AtomicUsize::new(0);
    let base_ptr = out.as_mut_ptr() as usize;
    std::thread::scope(|sc| {
        for _ in 0..workers.min(256) {
            sc.spawn(|| loop {
                let b = next_b.fetch_add(1, Ordering::Relaxed);
                if b >= 256 {
                    break;
                }
                let lo = offsets[b];
                let hi = offsets[b + 1];
                if hi - lo > 1 {
                    let sl = unsafe {
                        std::slice::from_raw_parts_mut((base_ptr as *mut (u64, u32)).add(lo), hi - lo)
                    };
                    sl.sort_unstable_by_key(|&(k, _)| k);
                }
            });
        }
    });
}

fn run_sort_merge_bfs(
    ctx: &MetalContext,
    model: &LoadedModel,
    cfg: &BfsConfig,
) -> Result<Value> {
    let w = model.w();
    let workers = cfg.threads.max(1);
    let mut profiler = Profiler::new(cfg.profile);

    let (pipes, shader_build_s) =
        ctx.compile_model_pipelines(&model.source_text, &model.source_hash)?;
    let util = if cfg.gpu_sort {
        Some(ctx.compile_utility_pipelines()?)
    } else {
        None
    };
    let total_build_s = model.dylib_build_s + shader_build_s;

    let t_alloc = Instant::now();
    let mut runs = SortedRunsSet::new(cfg.slots)?;
    let init_front_cap = (cfg.frontier as usize).min(262_144).max(model.abi().init_len.max(64));
    let mut cur_buf = ctx.alloc_shared(init_front_cap * w * 8)?;
    let mut next_buf = ctx.alloc_shared(init_front_cap * w * 8)?;

    let cand_cap = cfg.cand_cap.max(65_536);
    let tg_size = 256usize;
    let max_tgs = cfg.chunk_states.div_ceil(tg_size).max(1);
    let mut cand_fps_buf = ctx.alloc_shared(cand_cap * 8)?;
    let mut cand_states_buf = ctx.alloc_shared(cand_cap * w * 8)?;
    let mut cand_len_buf = ctx.alloc_shared(64)?;
    let mut tg_stats_buf = ctx.alloc_shared(max_tgs * size_of::<TgStats>())?;
    let dummy_table = ctx.alloc_shared(64)?;

    // Optional GPU merge sort scratch buffers (adopted from Apple MLX sort.h)
    let max_mlx_blocks = cand_cap.div_ceil(1024).max(1);
    let sort_scratch = if cfg.gpu_sort {
        Some((
            ctx.alloc_shared(cand_cap * 8)?,          // keys_a
            ctx.alloc_shared(cand_cap * 4)?,          // vals_a
            ctx.alloc_shared(cand_cap * 8)?,          // keys_b
            ctx.alloc_shared(cand_cap * 4)?,          // vals_b
            ctx.alloc_shared((max_mlx_blocks + 2) * 4)?, // part_buf
        ))
    } else {
        None
    };
    let alloc_s = t_alloc.elapsed().as_secs_f64();

    let start = Instant::now();
    let mut tot = Totals::default();

    // Seed Init
    let init_words = model.init_words();
    let init_len = model.abi().init_len;
    let mut cur_len = 0usize;
    let mut seed_err = 0u64;
    let mut seed_inv = 0u32;
    {
        let mut init_fps = vec![0u64; init_len];
        if init_len > 0 {
            model.fingerprint_batch(init_words, &mut init_fps);
        }
        let mut pairs: Vec<(u64, u32)> = init_fps
            .iter()
            .enumerate()
            .map(|(i, &fp)| (fp, i as u32))
            .collect();
        pairs.sort_unstable_by_key(|&(fp, _)| fp);
        pairs.dedup_by_key(|p| p.0);
        let ufps: Vec<u64> = pairs.iter().map(|p| p.0).collect();
        let uidx: Vec<u32> = pairs.iter().map(|p| p.1).collect();
        let new_pairs = runs.filter_and_insert_sorted(&ufps, &uidx, 1)?;
        let cur_slice = cur_buf.as_mut_slice::<u64>(init_front_cap * w);
        for (_, idx) in new_pairs {
            let i = idx as usize;
            let st = &init_words[i * w..(i + 1) * w];
            let c = model.invariants_one(st);
            if c != 0 {
                seed_err |= ERR_INVARIANT;
                seed_inv = first_failure(seed_inv, c);
            }
            if (cur_len as u64) < cfg.frontier {
                cur_slice[cur_len * w..(cur_len + 1) * w].copy_from_slice(st);
                cur_len += 1;
            } else {
                seed_err |= ERR_FRONTIER_FULL;
            }
        }
    }
    check_level_err(model, seed_err, seed_inv, cfg)?;
    tot.gen_all += model.abi().init_generated;
    tot.gen_in += init_len as u64;
    tot.distinct += cur_len as u64;

    let mut per_level: Vec<[u64; 4]> = Vec::new();
    let mut cpu_pairs: Vec<(u64, u32)> = Vec::new();
    let mut uniq_fps: Vec<u64> = Vec::new();
    let mut uniq_idx: Vec<u32> = Vec::new();

    while cur_len > 0 {
        let level_sg = SignpostGuard::begin(Phase::Level, tot.depth, cur_len as u64);
        let t_lvl = Instant::now();
        let mut digest_ms = 0.0;
        if cfg.digests {
            let td = Instant::now();
            let d = model.digest_words(tot.depth, cur_buf.as_slice::<u64>(cur_len * w), workers);
            per_level.push(d);
            digest_ms = td.elapsed().as_secs_f64() * 1e3;
        }

        let depth_idx = tot.depth;
        tot.depth += 1;
        tot.widest = tot.widest.max(cur_len as u64);

        let mut lvl_ga = 0u64;
        let mut lvl_gi = 0u64;
        let mut lvl_added = 0u64;
        let mut lvl_bdup = 0u64;
        let mut lvl_err = 0u64;
        let mut lvl_inv = 0u32;
        let mut next_words_acc: Vec<u64> = Vec::new();
        let mut gpu_ms = 0.0;
        let mut wait_ms = 0.0;
        let mut dedup_ms = 0.0;

        let mut pos = 0usize;
        let mut span = cfg.chunk_states.min(cur_len).max(1);

        while pos < cur_len {
            let count = span.min(cur_len - pos);
            let n_tgs = count.div_ceil(tg_size).max(1);
            cand_len_buf.as_mut_slice::<u32>(1)[0] = 0;
            let params = ExpandParams {
                base: pos as u64,
                count: count as u64,
                cand_cap: cand_cap as u64,
                table_cap: 1,
                filter_mode: 0,
                _pad: 0,
            };

            let tw = Instant::now();
            let g = ctx.dispatch_threadgroups_sync(
                pipes.expand_emit_pipe.as_ref(),
                n_tgs,
                tg_size,
                |enc| unsafe {
                    bind_buffer(enc, &cur_buf, 0, 0);
                    bind_buffer(enc, &cand_fps_buf, 0, 1);
                    bind_buffer(enc, &cand_states_buf, 0, 2);
                    bind_buffer(enc, &cand_len_buf, 0, 3);
                    bind_buffer(enc, &tg_stats_buf, 0, 4);
                    bind_buffer(enc, &dummy_table, 0, 5);
                    bind_bytes(enc, &params, 6);
                },
            )?;
            wait_ms += tw.elapsed().as_secs_f64() * 1e3;
            gpu_ms += g * 1e3;

            let raw_len = cand_len_buf.as_slice::<u32>(1)[0] as usize;
            let tgs = tg_stats_buf.as_slice::<TgStats>(n_tgs);
            let mut c_ga = 0u64;
            let mut c_gi = 0u64;
            let mut c_err = 0u64;
            for ts in tgs {
                c_ga += ts.gen_all;
                c_gi += ts.gen_in;
                c_err |= ts.err_and_extra;
            }
            if raw_len > cand_cap || (c_err & ERR_CAND_FULL != 0) {
                if count > 1 {
                    span = (count / 2).max(1);
                    continue;
                }
                bail!("single state exceeded candidate buffer capacity ({cand_cap}) in sort-merge");
            }

            lvl_ga += c_ga;
            lvl_gi += c_gi;
            lvl_err |= c_err & !ERR_CAND_FULL;

            if raw_len > 0 {
                let sm_sg = SignpostGuard::begin(Phase::SortMerge, depth_idx, raw_len as u64);
                let td = Instant::now();
                uniq_fps.clear();
                uniq_idx.clear();

                if let (Some(u), Some((keys_a, vals_a, keys_b, vals_b, part_buf))) =
                    (util.as_ref(), sort_scratch.as_ref())
                {
                    let (in_b, _) = ctx.mlx_merge_sort_pairs(
                        u,
                        &cand_fps_buf,
                        keys_a,
                        vals_a,
                        keys_b,
                        vals_b,
                        part_buf,
                        raw_len,
                    )?;
                    let (sk, sv) = if in_b {
                        (keys_b.as_slice::<u64>(raw_len), vals_b.as_slice::<u32>(raw_len))
                    } else {
                        (keys_a.as_slice::<u64>(raw_len), vals_a.as_slice::<u32>(raw_len))
                    };
                    let mut prev = 0u64;
                    for i in 0..raw_len {
                        let k = sk[i];
                        if i == 0 || k != prev {
                            uniq_fps.push(k);
                            uniq_idx.push(sv[i]);
                            prev = k;
                        }
                    }
                } else {
                    cpu_par_sort_pairs(
                        cand_fps_buf.as_slice::<u64>(raw_len),
                        &mut cpu_pairs,
                        workers,
                    );
                    let mut prev = 0u64;
                    for (i, &(k, v)) in cpu_pairs.iter().enumerate() {
                        if i == 0 || k != prev {
                            uniq_fps.push(k);
                            uniq_idx.push(v);
                            prev = k;
                        }
                    }
                }

                lvl_bdup += (raw_len - uniq_fps.len()) as u64;
                match runs.filter_and_insert_sorted(&uniq_fps, &uniq_idx, workers) {
                    Ok(survivors) => {
                        let st_all = cand_states_buf.as_slice::<u64>(raw_len * w);
                        for (_, orig) in survivors {
                            let j = orig as usize;
                            let sl = &st_all[j * w..(j + 1) * w];
                            let code = model.invariants_one(sl);
                            if code != 0 {
                                lvl_err |= ERR_INVARIANT;
                                lvl_inv = first_failure(lvl_inv, code);
                            }
                            if lvl_added < cfg.frontier {
                                next_words_acc.extend_from_slice(sl);
                                lvl_added += 1;
                            } else {
                                lvl_err |= ERR_FRONTIER_FULL;
                            }
                        }
                    }
                    Err(_) => {
                        lvl_err |= ERR_TABLE_FULL;
                    }
                }
                dedup_ms += td.elapsed().as_secs_f64() * 1e3;
                sm_sg.finish(lvl_added);
            }

            pos += count;
        }

        check_level_err(model, lvl_err, lvl_inv, cfg)?;

        let t_ho = Instant::now();
        let next_len = lvl_added as usize;
        if next_len > 0 {
            ensure_frontier_buf(ctx, &mut next_buf, next_len, cfg.frontier, w)?;
            next_buf
                .as_mut_slice::<u64>(next_len * w)
                .copy_from_slice(&next_words_acc);
        }
        let ho_ms = t_ho.elapsed().as_secs_f64() * 1e3;

        let level_width = cur_len as u64;
        tot.gen_all += lvl_ga;
        tot.gen_in += lvl_gi;
        tot.distinct += lvl_added;
        std::mem::swap(&mut cur_buf, &mut next_buf);
        cur_len = next_len;

        let total_ms = t_lvl.elapsed().as_secs_f64() * 1e3;
        level_sg.finish(cur_len as u64);
        if profiler.enabled {
            profiler.push(LevelProfile {
                depth: depth_idx,
                path: if cfg.gpu_sort { "sort-merge-gpu" } else { "sort-merge-cpu" },
                width: level_width,
                generated_all: lvl_ga,
                generated_in: lvl_gi,
                dropped_filter: 0,
                dropped_batch_dup: lvl_bdup,
                dropped_table_dup: lvl_gi.saturating_sub(lvl_bdup).saturating_sub(lvl_added),
                added: lvl_added,
                expand_ms: gpu_ms,
                handover_ms: ho_ms,
                dedup_ms,
                launch_wait_ms: wait_ms,
                digest_ms,
                total_ms,
            });
        }
    }

    let secs = start.elapsed().as_secs_f64();
    profiler.print_stderr();
    let mut extra = json!({
        "strategy": "sort-merge",
        "gpu_sort": cfg.gpu_sort,
        "device": ctx.device_name,
        "threads": workers,
        "slots": cfg.slots,
        "frontier": cfg.frontier,
        "alloc_s": alloc_s,
        "build_s": total_build_s,
        "inline": cfg.inline,
    });
    if cfg.digests {
        extra["levels"] = json!(per_level);
    }
    Ok(format_summary(model, &tot, secs, extra))
}

fn copy_segments_parallel(segs: &[Vec<u64>], dst: &mut [u64], workers: usize) {
    let total: usize = segs.iter().map(Vec::len).sum();
    if total == 0 {
        return;
    }
    debug_assert_eq!(total, dst.len());
    if workers <= 1 || total < 131_072 {
        let mut off = 0;
        for s in segs {
            dst[off..off + s.len()].copy_from_slice(s);
            off += s.len();
        }
        return;
    }
    let mut offsets = Vec::with_capacity(segs.len());
    let mut off = 0;
    for s in segs {
        offsets.push(off);
        off += s.len();
    }
    let dst_ptr = dst.as_mut_ptr() as usize;
    let idx = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..workers.min(segs.len()) {
            sc.spawn(|| loop {
                let i = idx.fetch_add(1, Ordering::Relaxed);
                if i >= segs.len() {
                    break;
                }
                let s = &segs[i];
                if !s.is_empty() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            s.as_ptr(),
                            (dst_ptr as *mut u64).add(offsets[i]),
                            s.len(),
                        );
                    }
                }
            });
        }
    });
}
