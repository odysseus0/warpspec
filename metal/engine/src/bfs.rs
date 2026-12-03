//! Breadth-first search engine for `warpspec-metal` (Phase 1 chosen architecture).
//!
//! Single visited-set representation (`SharedFpTable` in unified `MTLStorageModeShared` memory)
//! with two adaptive per-level deduplication paths:
//! - **Thin levels (`width < gpu_min_width`):** 16-thread dynamic-stealing CPU expansion +
//!   ARM64-prefetched 64-bit CAS directly into `SharedFpTable` (zero GPU launch latency).
//! - **Wide levels (`width >= gpu_min_width`, Design A+):** Double-buffered GPU expansion +
//!   lock-free read-only `SharedFpTable` probe (`ro_table_contains`) dropping 48%–91% of
//!   duplicates on the GPU before materializing candidates, overlapped with 16-thread
//!   ARM64-prefetched CPU 64-bit CAS into the exact same `SharedFpTable`.
//!
//! When `--slots` / `--frontier` are omitted, both structures size automatically from unified
//! RAM (`recommendedMaxWorkingSetSize`) and grow at the BFS level barrier from observed growth.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::ValueEnum;
use color_eyre::eyre::{Report, Result, bail};
use objc2_metal::MTLCommandBuffer;
use serde_json::{Value, json};

use crate::dedup::{SharedFpTable, checked_buf_bytes};
use crate::metal_rt::{
    ExpandParams, MetalContext, ModelPipelines, SharedBuffer, TgStats, bind_buffer, bind_bytes,
};
use crate::model_abi::{ExpandBatchStats, LoadedModel};
use crate::profiler::{LevelProfile, Phase, Profiler, SignpostGuard};
use crate::trace::{self, InvFailure};
use crate::verify::{
    COV_SAMPLE_CAP, COV_TARGET_K_DEFAULT, RAND_REC_CAP, RuntimeChecker, S3Report, VerifyMode,
    ensure_s3_verified, load_level_snapshot, save_level_snapshot, verify_gpu_host_digest,
    verify_shadow_chunk,
};

pub const ERR_INVARIANT: u64 = 1;
pub const ERR_FRONTIER_FULL: u64 = 2;
pub const ERR_ENCODING: u64 = 4;
pub const ERR_TABLE_FULL: u64 = 8;
pub const ERR_DEADLOCK: u64 = 16;
pub const ERR_SET_FULL: u64 = 32;
pub const ERR_CAND_FULL: u64 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Strategy {
    /// Automatic per-level selection (thin levels on CPU, wide levels on Design A+ GPU-filter-CPU)
    Auto,
    /// Override: pure CPU over SharedFpTable (baseline & debugging)
    Cpu,
    /// Override: Design A+ (GPU expand + read-only visited table filter, overlapped with CPU CAS)
    GpuFilterCpu,
    /// Override: Design A (GPU expand without read-only filter, overlapped with CPU CAS)
    GpuCpu,
}

impl Strategy {
    pub fn as_str(self) -> &'static str {
        match self {
            Strategy::Auto => "auto",
            Strategy::Cpu => "cpu",
            Strategy::GpuFilterCpu => "gpu-filter-cpu",
            Strategy::GpuCpu => "gpu-cpu",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BfsConfig {
    pub strategy: Strategy,
    pub threads: usize,
    /// Fixed table capacity override (`None` = auto-size & grow at level barriers).
    pub slots: Option<u64>,
    /// Fixed frontier capacity override (`None` = auto-grow up to RAM budget).
    pub frontier: Option<u64>,
    pub inline: bool,
    pub digests: bool,
    pub profile: bool,
    pub no_trace: bool,
    pub trace_limit: u64,
    /// Minimum level width to dispatch to GPU (`16_384` measured crossover).
    pub gpu_min_width: usize,
    /// GPU expand chunk size in frontier states.
    pub chunk_states: usize,
    /// Candidate buffer capacity (entries per double-buffer slot).
    pub cand_cap: usize,
    /// Runtime verification mode (Default S4, Shadow S6, or Off for R3 overhead ablation).
    pub verify_mode: VerifyMode,
    /// Force re-running S3 build-time verification even if a cached stamp exists.
    pub force_build_check: bool,
    /// Print human-readable S3/S4 verification summary to stderr.
    pub verify_report: bool,
    /// Optional directory to save a failing level snapshot for deterministic replay.
    pub save_failing_level: Option<PathBuf>,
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
    mut err: u64,
    inv_code: u32,
    added: u64,
    frontier_cap: u64,
    cfg: &BfsConfig,
) -> Result<()> {
    if added > frontier_cap {
        err |= ERR_FRONTIER_FULL;
    }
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

fn format_summary(model: &LoadedModel, tot: &Totals, secs: f64, extra: Value) -> Value {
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
    w: usize,
) -> Result<()> {
    let needed_bytes = needed_states
        .checked_mul(w)
        .and_then(|x| x.checked_mul(8))
        .ok_or_else(|| color_eyre::eyre::eyre!("frontier buffer byte size overflow"))?;
    if needed_bytes <= buf.alloc_bytes {
        return Ok(());
    }
    let target = needed_bytes.next_power_of_two().min(ctx.max_buffer_len);
    *buf = ctx.alloc_shared(target)?;
    Ok(())
}

/// Entry point for BFS over `SharedFpTable`.
pub fn run_bfs(ctx: &MetalContext, model: &LoadedModel, cfg: &BfsConfig) -> Result<Value> {
    let w = model.w();
    let workers = cfg.threads.max(1);
    let mut profiler = Profiler::new(cfg.profile);

    // Derive memory budget from unified RAM (`recommendedMaxWorkingSetSize`)
    let ram_budget = (ctx.recommended_max_working_set as usize)
        .min(ctx.max_buffer_len)
        .max(1 << 30);
    let max_auto_slots = ((ram_budget / 2) / 8) as u64;
    let max_auto_frontier = ((ram_budget / 4) / (w * 8)) as u64;

    let slots_cap = match cfg.slots {
        Some(n) => {
            if n == 0 {
                bail!("--slots must be at least 1");
            }
            let bytes = checked_buf_bytes(n, 1)?;
            if bytes > ctx.max_buffer_len {
                bail!(
                    "visited table of {} slots ({} bytes) doesn't fit in device memory (maxBufferLength={})",
                    n,
                    bytes,
                    ctx.max_buffer_len
                );
            }
            n
        }
        None => max_auto_slots.max(65_536),
    };

    let frontier_cap = match cfg.frontier {
        Some(n) => {
            if n == 0 {
                bail!("--frontier must be at least 1");
            }
            let bytes = checked_buf_bytes(n, w)?;
            if bytes > ctx.max_buffer_len {
                bail!(
                    "frontier of {} states of {} words ({} bytes) doesn't fit in device memory (maxBufferLength={})",
                    n,
                    w,
                    bytes,
                    ctx.max_buffer_len
                );
            }
            n
        }
        None => max_auto_frontier.max(65_536),
    };

    let init_len = model.abi().init_len;
    let gpu_allowed = !matches!(cfg.strategy, Strategy::Cpu) && !cfg.inline;
    let ro_filter = !matches!(cfg.strategy, Strategy::GpuCpu);

    if cfg.profile && cfg.strategy != Strategy::Auto {
        eprintln!(
            "NOTE override: --strategy {} overrules automatic per-level selection (auto = cpu < {} states, gpu-filter-cpu >= {} states)",
            cfg.strategy.as_str(),
            cfg.gpu_min_width,
            cfg.gpu_min_width
        );
    }

    let init_slots = slots_cap
        .min(4_194_304)
        .max((init_len as u64).saturating_mul(2).min(slots_cap))
        .max(1);

    let t_alloc = Instant::now();
    let mut table = SharedFpTable::new(ctx, init_slots)?;
    let init_front_cap = (frontier_cap as usize).min(262_144).max(64);
    let mut cur_buf = ctx.alloc_shared(init_front_cap * w * 8)?;
    let mut next_buf = ctx.alloc_shared(init_front_cap * w * 8)?;
    let mut alloc_s = t_alloc.elapsed().as_secs_f64();

    // Lazily compiled Metal pipelines & double-buffered candidate slots (only materialized on first wide level)
    let mut pipes_opt: Option<ModelPipelines> = None;
    let mut gpu_slots: Option<[(SharedBuffer, SharedBuffer, SharedBuffer, SharedBuffer); 2]> = None;
    let mut checker_opt: Option<RuntimeChecker> = None;
    let mut s3_report: Option<S3Report> = None;
    let mut gpu_host_digests_checked = 0u64;
    let mut shader_build_s = 0.0f64;
    let cand_cap = cfg.cand_cap.max(65_536);
    let tg_size = 256usize;
    let max_tgs = cfg.chunk_states.div_ceil(tg_size).max(1);
    let digests_on = cfg.digests || cfg.verify_mode == VerifyMode::Shadow;
    let run_nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u64, |d| d.as_nanos() as u64);

    if cfg.force_build_check && !cfg.inline {
        let (p, bs) = ctx.compile_model_pipelines(&model.source_text, &model.source_hash)?;
        shader_build_s += bs;
        s3_report = Some(ensure_s3_verified(ctx, model, &p, true)?);
        pipes_opt = Some(p);
    }

    let start = Instant::now();
    let mut tot = Totals::default();

    // Seed Init states on CPU through the unified commit + check path
    let init_words = model.init_words();
    let mut cur_len = {
        let mut init_fps = vec![0u64; init_len];
        if init_len > 0 {
            model.fingerprint_batch(init_words, &mut init_fps);
        }
        let mut init_new = Vec::new();
        let (init_added, seed_err, seed_inv) = commit_batch_prefetched(
            model,
            &table,
            &init_fps,
            init_words,
            frontier_cap,
            &mut init_new,
        );
        check_level_err(model, seed_err, seed_inv, init_added, frontier_cap, cfg)?;
        let n = init_new.len() / w;
        if n > 0 {
            ensure_frontier_buf(ctx, &mut cur_buf, n, w)?;
            cur_buf
                .as_mut_slice::<u64>(n * w)
                .copy_from_slice(&init_new[..n * w]);
        }
        n
    };
    tot.gen_all += model.abi().init_generated;
    tot.gen_in += init_len as u64;
    tot.distinct += cur_len as u64;

    let mut per_level: Vec<[u64; 4]> = Vec::new();
    let mut sampled_level_fps: HashMap<u64, u64> = HashMap::new();
    let mut est_new_per_state: f64 = 32.0;
    let mut ram_warned = false;

    let maybe_save_fail =
        |depth: u64, table: &SharedFpTable, cur_buf: &SharedBuffer, cur_len: usize| {
            if let Some(dir) = &cfg.save_failing_level {
                let words = cur_buf.as_slice::<u64>(cur_len * w);
                match save_level_snapshot(dir, &model.name, depth, w, table, words) {
                    Ok(p) => eprintln!("saved failing level snapshot to {}", p.display()),
                    Err(se) => eprintln!("failed to save level snapshot: {se}"),
                }
            }
        };

    while cur_len > 0 {
        // Level-barrier table growth up to `slots_cap` (`--slots` cap or auto RAM budget)
        if table.cap < slots_cap {
            let proj_new = ((cur_len as f64) * est_new_per_state.max(2.0)).ceil() as u64;
            let needed = tot.distinct.saturating_add(proj_new.max(16_384));
            if needed.saturating_mul(10) > table.cap.saturating_mul(7) {
                let mut next_cap = table.cap;
                while needed.saturating_mul(10) > next_cap.saturating_mul(7)
                    && next_cap < slots_cap
                {
                    next_cap = next_cap.saturating_mul(4).min(slots_cap);
                }
                if next_cap > table.cap {
                    table.grow(ctx, next_cap, workers)?;
                }
            }
            if cfg.profile && cfg.slots.is_none() && !ram_warned && needed > slots_cap {
                eprintln!(
                    "WARNING growth: depth {} projected distinct ({}) exceeds auto table RAM budget ({} slots / {:.1} GB)",
                    tot.depth,
                    needed,
                    slots_cap,
                    (slots_cap as f64 * 8.0) / 1e9
                );
                ram_warned = true;
            }
        }

        let depth_idx = tot.depth;
        let level_sg = SignpostGuard::begin(Phase::Level, depth_idx, cur_len as u64);
        let t_lvl = Instant::now();

        // Always-on cheap bookkeeping assertion 1: frontier buffer bounds
        let cur_bytes = cur_len
            .checked_mul(w)
            .and_then(|x| x.checked_mul(8))
            .ok_or_else(|| color_eyre::eyre::eyre!("checker error: frontier byte count overflow"))?;
        if cur_bytes > cur_buf.alloc_bytes {
            bail!(
                "checker error: bookkeeping assertion failed at depth {depth_idx}: frontier bytes ({cur_bytes}) exceed buffer allocation ({})",
                cur_buf.alloc_bytes
            );
        }

        // Always-on cheap bookkeeping assertion 2: sampled fingerprints present in visited table
        // and appear in ONE BFS level only.
        {
            let cur_slice = cur_buf.as_slice::<u64>(cur_len * w);
            let sample_n = cur_len.min(64);
            let step = (cur_len / sample_n).max(1);
            for k in 0..sample_n {
                let idx = (k * step).min(cur_len - 1);
                let fp = model.fingerprint_one(&cur_slice[idx * w..(idx + 1) * w]);
                if !table.contains(fp) {
                    maybe_save_fail(depth_idx, &table, &cur_buf, cur_len);
                    bail!(
                        "checker error: bookkeeping assertion failed at depth {depth_idx}: frontier state #{idx} fp {:016x} missing from visited table",
                        fp
                    );
                }
                if let Some(&prev_depth) = sampled_level_fps.get(&fp)
                    && prev_depth != depth_idx
                {
                    maybe_save_fail(depth_idx, &table, &cur_buf, cur_len);
                    bail!(
                        "checker error: bookkeeping assertion failed: fingerprint {:016x} appeared in both depth {prev_depth} and depth {depth_idx}",
                        fp
                    );
                }
                sampled_level_fps.insert(fp, depth_idx);
            }
        }

        let mut digest_ms = 0.0;
        let mut host_digest = [depth_idx, 0, 0, 0];
        if digests_on {
            let d_sg = SignpostGuard::begin(Phase::Digest, depth_idx, cur_len as u64);
            let td = Instant::now();
            let cur_slice = cur_buf.as_slice::<u64>(cur_len * w);
            host_digest = model.digest_words(depth_idx, cur_slice, workers);
            per_level.push(host_digest);
            digest_ms = td.elapsed().as_secs_f64() * 1e3;
            d_sg.finish(cur_len as u64);
        }

        tot.depth += 1;
        tot.widest = tot.widest.max(cur_len as u64);

        let use_gpu = gpu_allowed && cur_len >= cfg.gpu_min_width;

        if use_gpu && pipes_opt.is_none() {
            let (p, bs) = ctx.compile_model_pipelines(&model.source_text, &model.source_hash)?;
            shader_build_s += bs;
            s3_report = Some(ensure_s3_verified(ctx, model, &p, cfg.force_build_check)?);
            pipes_opt = Some(p);
        }

        // Always-on when digests enabled and GPU pipeline is active: GPU-side and host-side digests agree.
        if digests_on
            && let Some(pipes) = pipes_opt.as_ref()
        {
            if let Err(e) =
                verify_gpu_host_digest(ctx, pipes, &cur_buf, cur_len, depth_idx, host_digest)
            {
                maybe_save_fail(depth_idx, &table, &cur_buf, cur_len);
                return Err(e);
            }
            gpu_host_digests_checked += 1;
        }

        let (lvl_gen_all, lvl_gen_in, lvl_added, lvl_err, lvl_inv, lvl_next_segs, prof) =
            if use_gpu {
                if gpu_slots.is_none() {
                    let ta = Instant::now();
                    let alloc_slot = || -> Result<_> {
                        Ok((
                            ctx.alloc_shared(cand_cap * 8)?,
                            ctx.alloc_shared(cand_cap * w * 8)?,
                            ctx.alloc_shared(64)?,
                            ctx.alloc_shared(max_tgs * size_of::<TgStats>())?,
                        ))
                    };
                    gpu_slots = Some([alloc_slot()?, alloc_slot()?]);
                    alloc_s += ta.elapsed().as_secs_f64();
                }
                let pipes = pipes_opt.as_ref().unwrap();
                if checker_opt.is_none() {
                    let ta = Instant::now();
                    checker_opt = Some(RuntimeChecker::new(
                        ctx,
                        w,
                        &pipes.translated,
                        cfg.verify_mode,
                        COV_TARGET_K_DEFAULT,
                    )?);
                    alloc_s += ta.elapsed().as_secs_f64();
                }
                let slots_pair = gpu_slots.as_mut().unwrap();
                let checker = checker_opt.as_mut().unwrap();
                let res = match expand_level_gpu_cpu(
                    ctx,
                    pipes,
                    model,
                    &table,
                    &cur_buf,
                    cur_len,
                    slots_pair,
                    checker,
                    cand_cap,
                    cfg.chunk_states,
                    ro_filter,
                    workers,
                    frontier_cap,
                    depth_idx,
                    start.elapsed().as_secs_f64(),
                    run_nonce,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        maybe_save_fail(depth_idx, &table, &cur_buf, cur_len);
                        return Err(e);
                    }
                };
                // Drain coverage-first samples captured on this level while `cur_buf` still holds this frontier
                if let Err(e) = checker.drain_cov_samples(
                    ctx,
                    pipes,
                    model,
                    cur_buf.as_slice::<u64>(cur_len * w),
                    depth_idx,
                ) {
                    maybe_save_fail(depth_idx, &table, &cur_buf, cur_len);
                    return Err(e);
                }
                res
            } else {
                expand_level_cpu_table(
                    model,
                    &table,
                    cur_buf.as_slice::<u64>(cur_len * w),
                    cur_len,
                    cfg.inline,
                    workers,
                    frontier_cap,
                    depth_idx,
                )
            };

        let next_len: usize = lvl_next_segs.iter().map(|v| v.len() / w).sum();

        // Always-on cheap per-level bookkeeping assertions (when no checker error truncated the level)
        if lvl_err == 0 && lvl_added <= frontier_cap {
            if (next_len as u64) != lvl_added {
                maybe_save_fail(depth_idx, &table, &cur_buf, cur_len);
                bail!(
                    "checker error: bookkeeping assertion failed at depth {depth_idx}: new inserts ({lvl_added}) != next level count ({next_len})"
                );
            }
            if lvl_gen_all < lvl_gen_in {
                maybe_save_fail(depth_idx, &table, &cur_buf, cur_len);
                bail!(
                    "checker error: bookkeeping assertion failed at depth {depth_idx}: gen_all ({lvl_gen_all}) < gen_in ({lvl_gen_in})"
                );
            }
            if lvl_gen_in < prof.dropped_filter.saturating_add(lvl_added) {
                maybe_save_fail(depth_idx, &table, &cur_buf, cur_len);
                bail!(
                    "checker error: bookkeeping assertion failed at depth {depth_idx}: gen_in ({lvl_gen_in}) < dropped_filter ({}) + added ({lvl_added})",
                    prof.dropped_filter
                );
            }
        }

        check_level_err(model, lvl_err, lvl_inv, lvl_added, frontier_cap, cfg)?;

        // Update exponential moving upper estimate of new-states-per-frontier-state for level-barrier growth
        if cur_len > 0 {
            let observed = (lvl_added as f64) / (cur_len as f64);
            est_new_per_state = (observed * 1.5).max(est_new_per_state * 0.75).clamp(1.0, 256.0);
        }

        // Copy per-worker new state vectors into contiguous `next_buf` shared Metal buffer
        let t_ho = Instant::now();
        if next_len > 0 {
            ensure_frontier_buf(ctx, &mut next_buf, next_len, w)?;
            copy_segments_parallel(
                &lvl_next_segs,
                next_buf.as_mut_slice::<u64>(next_len * w),
                workers,
            );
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

    let s4_json = checker_opt
        .as_ref()
        .zip(pipes_opt.as_ref())
        .map(|(ch, pipes)| ch.report_json(&pipes.translated, secs));

    if cfg.profile || cfg.verify_report {
        if let Some(ref rep) = s3_report {
            eprintln!(
                "verify[S3]: model={} checked_states={} checked_actions={} slots_both_ways={}/{} cached={} ms={:.1}",
                rep.model,
                rep.checked_states,
                rep.checked_actions,
                rep.slots_both_ways,
                rep.slots_total,
                rep.cached,
                rep.elapsed_ms
            );
        }
        if let Some(ref s4) = s4_json {
            eprintln!(
                "verify[S4]: mode={} actions={}/{} branches={}/{} cov_samples={} rand_samples={} dropped_checked={} sample_rate={:.5} cost={:.2}% ({:.3}s) never_fired_actions={} never_fired_branches={}",
                s4["mode"].as_str().unwrap_or("?"),
                s4["actions_checked"],
                s4["actions_total"],
                s4["branch_outcomes_checked"],
                s4["branch_outcomes_total"],
                s4["cov_samples_checked"],
                s4["rand_samples_checked"],
                s4["dropped_checked"],
                s4["sample_rate"].as_f64().unwrap_or(0.0),
                s4["check_cost_pct"].as_f64().unwrap_or(0.0),
                s4["check_cost_s"].as_f64().unwrap_or(0.0),
                s4["actions_never_fired_count"],
                s4["branch_outcomes_never_fired_count"],
            );
        }
    }

    let total_build_s = model.dylib_build_s + shader_build_s;
    let mut verify_json = json!({
        "mode": cfg.verify_mode.as_str(),
        "gpu_host_digests_checked": gpu_host_digests_checked,
    });
    if let Some(ref rep) = s3_report {
        verify_json["s3"] = json!(rep);
    }
    if let Some(s4) = s4_json {
        verify_json["s4"] = s4;
    }

    let mut extra = json!({
        "strategy": cfg.strategy.as_str(),
        "device": ctx.device_name,
        "threads": workers,
        "slots": table.cap,
        "frontier": frontier_cap,
        "alloc_s": alloc_s,
        "build_s": total_build_s,
        "inline": cfg.inline,
        "verify": verify_json,
    });
    if digests_on {
        extra["levels"] = json!(per_level);
    }
    Ok(format_summary(model, &tot, secs, extra))
}

/// Shared candidate commitment helper used by BOTH paths (thin-level CPU and wide-level GPU+CPU):
/// inserts `fps` into `SharedFpTable` with ARM64 prefetching, checks invariants on newly discovered
/// states (tracking lowest failure code via `first_failure`), and appends new states to `next_words`.
/// Returns `(added, err_flags, first_inv_code)`.
#[inline]
fn commit_batch_prefetched(
    model: &LoadedModel,
    table: &SharedFpTable,
    fps: &[u64],
    states: &[u64],
    frontier_cap: u64,
    next_words: &mut Vec<u64>,
) -> (u64, u64, u32) {
    let w = model.w();
    let mut added = 0u64;
    let mut err = 0u64;
    let mut inv = 0u32;
    let full = table.insert_batch_prefetched(fps, |off, _fp| {
        added += 1;
        let sl = &states[off * w..(off + 1) * w];
        let code = model.invariants_one(sl);
        if code != 0 {
            err |= ERR_INVARIANT;
            inv = first_failure(inv, code);
        }
        if (next_words.len() / w) as u64 <= frontier_cap {
            next_words.extend_from_slice(sl);
        }
    });
    if full {
        err |= ERR_TABLE_FULL;
    }
    (added, err, inv)
}

/// Path 1 (Thin levels): CPU level expansion over `SharedFpTable` using batched `expand_batch_flat`
/// + `commit_batch_prefetched` across worker threads over disjoint frontier slices.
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
) -> (u64, u64, u64, u64, u32, Vec<Vec<u64>>, LevelProfile) {
    let sg = SignpostGuard::begin(Phase::Expand, depth, cur_len as u64);
    let w = model.w();
    const LOCAL_CAP: usize = 4096;
    let use_workers = if cur_len < 1024 {
        1
    } else {
        workers.min(cur_len.div_ceil(512))
    };
    let per_worker = cur_len.div_ceil(use_workers);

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
        let handles: Vec<_> = (0..use_workers)
            .map(|tid| {
                let w_lo = (tid * per_worker).min(cur_len);
                let w_hi = ((tid + 1) * per_worker).min(cur_len);
                sc.spawn(move || {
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
                    let mut pos = w_lo;

                    while pos < w_hi {
                        if res.err & ERR_TABLE_FULL != 0 || res.added > frontier_cap {
                            break;
                        }
                        let t0 = Instant::now();
                        let st = model.expand_batch_flat(
                            &cur_words[pos * w..w_hi * w],
                            w_hi - pos,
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
                                frontier_cap: u64,
                            }
                            extern "C" fn on_emit(ctx: *mut c_void, fp: u64, sw: *const u64) {
                                let c = unsafe { &mut *(ctx as *mut CbCtx) };
                                if c.res.err & ERR_TABLE_FULL != 0 || c.res.added > c.frontier_cap {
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
                                        if (c.res.next_words.len() / c.w) as u64 <= c.frontier_cap {
                                            c.res.next_words.extend_from_slice(sl);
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
                                frontier_cap,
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

                        if st.emitted > 0 && res.err & ERR_TABLE_FULL == 0 {
                            let t1 = Instant::now();
                            let (ba, be, bi) = commit_batch_prefetched(
                                model,
                                table,
                                &out_fps[..st.emitted],
                                &out_states[..st.emitted * w],
                                frontier_cap,
                                &mut res.next_words,
                            );
                            res.added += ba;
                            res.err |= be;
                            res.inv = first_failure(res.inv, bi);
                            res.dedup_ns += t1.elapsed().as_nanos() as u64;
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
    (gen_all, gen_in, added, err, inv, segs, prof)
}

/// Path 2 (Wide levels, Design A+): GPU expand + lock-free read-only visited-table filter into
/// double-buffered shared candidate slots, overlapped with multi-threaded prefetched CPU 64-bit CAS.
#[allow(clippy::too_many_arguments)]
fn expand_level_gpu_cpu(
    ctx: &MetalContext,
    pipes: &ModelPipelines,
    model: &LoadedModel,
    table: &SharedFpTable,
    cur_buf: &SharedBuffer,
    cur_len: usize,
    slots: &mut [(SharedBuffer, SharedBuffer, SharedBuffer, SharedBuffer); 2],
    checker: &mut RuntimeChecker,
    cand_cap: usize,
    chunk_states: usize,
    ro_filter: bool,
    workers: usize,
    frontier_cap: u64,
    depth: u64,
    elapsed_bfs_s: f64,
    run_nonce: u64,
) -> Result<(u64, u64, u64, u64, u32, Vec<Vec<u64>>, LevelProfile)> {
    let w = model.w();
    let tg_size = 256usize;
    let mut gen_all = 0u64;
    let mut gen_in = 0u64;
    let mut drop_filt = 0u64;
    let mut added = 0u64;
    let mut err = 0u64;
    let mut inv = 0u32;
    let mut all_segs: Vec<Vec<u64>> = Vec::new();

    let mut gpu_expand_ms = 0.0;
    let mut launch_wait_ms = 0.0;
    let mut dedup_ms = 0.0;

    let mut pos = 0usize;
    let mut span = chunk_states.min(cur_len).max(1);
    let mut ok_streak = 0u32;

    let sample_mask = checker.sample_mask_for_level(cur_len, elapsed_bfs_s);
    let sample_seed = run_nonce ^ depth.wrapping_mul(0x9e37_79b9_7f4a_7c15);

    let launch_chunk = |slot_idx: usize,
                        slot: &mut (SharedBuffer, SharedBuffer, SharedBuffer, SharedBuffer),
                        checker: &mut RuntimeChecker,
                        base: usize,
                        count: usize|
     -> Result<(
        objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn MTLCommandBuffer>>,
        usize,
    )> {
        slot.2.as_mut_slice::<u32>(1)[0] = 0;
        checker.reset_slot_rand_len(slot_idx);
        let n_tgs = count.div_ceil(tg_size).max(1);
        let params = ExpandParams {
            base: base as u64,
            count: count as u64,
            cand_cap: cand_cap as u64,
            table_cap: table.cap,
            filter_mode: u32::from(ro_filter),
            cov_enabled: checker.cov_enabled_flag(),
            cov_words: checker.cov_words as u32,
            cov_target_k: checker.cov_target_k,
            cov_sample_cap: COV_SAMPLE_CAP as u32,
            rand_sample_cap: RAND_REC_CAP as u32,
            sample_mask,
            sample_seed,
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
                bind_buffer(enc, &checker.cov_need_buf, 0, 7);
                bind_buffer(enc, &checker.cov_claimed_buf, 0, 8);
                bind_buffer(enc, &checker.cov_sample_states_buf, 0, 9);
                bind_buffer(enc, &checker.cov_sample_len_buf, 0, 10);
                bind_buffer(enc, &checker.rand_recs_bufs[slot_idx], 0, 11);
                bind_buffer(enc, &checker.rand_states_bufs[slot_idx], 0, 12);
                bind_buffer(enc, &checker.rand_rec_len_bufs[slot_idx], 0, 13);
            },
        )?;
        Ok((cb, n_tgs))
    };

    // Double-buffered overlap: while CPU deduplicates slot `s_idx`, GPU expands into `1 - s_idx`.
    let mut pending: Option<(
        usize,
        usize,
        usize,
        objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn MTLCommandBuffer>>,
        usize,
    )> = None;

    if pos < cur_len {
        let count = span.min(cur_len - pos);
        let (cb, n_tgs) = launch_chunk(0, &mut slots[0], checker, pos, count)?;
        pending = Some((0, pos, count, cb, n_tgs));
        pos += count;
    }

    let cur_words = cur_buf.as_slice::<u64>(cur_len * w);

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
            // Candidate buffer overflowed for this span: roll back `pos` to `c_base`, halve `span`, retry
            ok_streak = 0;
            if c_count > 1 {
                span = (c_count / 2).max(1);
                pos = c_base;
                let retry_count = span.min(cur_len - pos);
                let (rcb, rn_tgs) = launch_chunk(s_idx, &mut slots[s_idx], checker, pos, retry_count)?;
                pending = Some((s_idx, pos, retry_count, rcb, rn_tgs));
                pos += retry_count;
                continue;
            } else {
                // Single state produced > cand_cap successors: handle that 1 state via unbounded CPU callback
                let (ga1, gi1, ad1, e1, i1, segs1, _) = expand_level_cpu_table(
                    model,
                    table,
                    &cur_words[c_base * w..(c_base + 1) * w],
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
                    let (ncb, nn_tgs) = launch_chunk(s_idx, &mut slots[s_idx], checker, pos, count)?;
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

        checker.total_gpu_states += c_count as u64;

        // S4 live random sample & dropped-candidate verification BEFORE this chunk's CPU dedup
        // (table is quiescent and holds everything visible to this chunk, without this chunk's new keys).
        checker.verify_chunk_rand_samples(model, table, cur_words, s_idx, depth)?;

        // S6 full shadow mode: CPU re-expands every state in this chunk and verifies complete equivalence.
        if checker.mode == VerifyMode::Shadow {
            let t_sh = Instant::now();
            let fps_slice = slots[s_idx].0.as_slice::<u64>(raw_len);
            let states_slice = slots[s_idx].1.as_slice::<u64>(raw_len * w);
            verify_shadow_chunk(
                model,
                table,
                cur_words,
                c_base,
                c_count,
                fps_slice,
                states_slice,
                c_ga,
                c_gi,
                c_err,
                workers,
                depth,
            )?;
            checker.check_time_s += t_sh.elapsed().as_secs_f64();
        }

        gen_all += c_ga;
        gen_in += c_gi;
        drop_filt += c_df;
        err |= c_err & !ERR_CAND_FULL;

        // Immediately launch NEXT chunk on the OTHER slot so GPU overlaps with CPU dedup
        let other_slot = 1 - s_idx;
        if pos < cur_len {
            let next_count = span.min(cur_len - pos);
            let (ncb, nn_tgs) =
                launch_chunk(other_slot, &mut slots[other_slot], checker, pos, next_count)?;
            pending = Some((other_slot, pos, next_count, ncb, nn_tgs));
            pos += next_count;
        }

        if raw_len > 0 && err & ERR_TABLE_FULL == 0 && added <= frontier_cap {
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
                frontier_cap.saturating_sub(added),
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
    Ok((gen_all, gen_in, added, err, inv, all_segs, prof))
}

/// Deterministically replay a saved failing level snapshot `iters` times on GPU and compare both
/// iteration-to-iteration stability and exact parity with CPU expansion.
pub fn replay_level_snapshot(
    ctx: &MetalContext,
    model: &LoadedModel,
    snap_path: &Path,
    iters: usize,
    threads: usize,
    ro_filter: bool,
) -> Result<Value> {
    let snap = load_level_snapshot(snap_path)?;
    let w = model.w();
    if snap.w != w {
        bail!(
            "snapshot word width ({}) does not match model {} (W={})",
            snap.w,
            model.name,
            w
        );
    }
    let cur_len = snap.cur_words.len() / w;
    let workers = threads.max(1);
    let (pipes, _) = ctx.compile_model_pipelines(&model.source_text, &model.source_hash)?;
    let _s3 = ensure_s3_verified(ctx, model, &pipes, false)?;

    // 1. Reference CPU expansion on this exact snapshot
    let cpu_table = SharedFpTable::new(ctx, snap.table_cap)?;
    for &k in &snap.table_keys {
        let _ = cpu_table.insert(k);
    }
    let (cpu_ga, cpu_gi, cpu_added, cpu_err, cpu_inv, cpu_segs, _) = expand_level_cpu_table(
        model,
        &cpu_table,
        &snap.cur_words,
        cur_len,
        false,
        workers,
        u64::MAX / 2,
        snap.depth,
    );
    let cpu_next_len: usize = cpu_segs.iter().map(|v| v.len() / w).sum();
    let mut cpu_next = vec![0u64; cpu_next_len * w];
    copy_segments_parallel(&cpu_segs, &mut cpu_next, workers);
    let cpu_digest = model.digest_words(snap.depth + 1, &cpu_next, workers);

    // 2. Replay `iters` times through the GPU+CPU Design A+ pipeline
    let mut cur_buf = ctx.alloc_shared((cur_len * w * 8).max(64))?;
    if !snap.cur_words.is_empty() {
        cur_buf
            .as_mut_slice::<u64>(cur_len * w)
            .copy_from_slice(&snap.cur_words);
    }
    let cand_cap = 2_097_152usize;
    let chunk_states = 524_288usize;
    let max_tgs = chunk_states.div_ceil(256).max(1);
    let alloc_slot = || -> Result<_> {
        Ok((
            ctx.alloc_shared(cand_cap * 8)?,
            ctx.alloc_shared(cand_cap * w * 8)?,
            ctx.alloc_shared(64)?,
            ctx.alloc_shared(max_tgs * size_of::<TgStats>())?,
        ))
    };
    let mut slots_pair = [alloc_slot()?, alloc_slot()?];

    let n_iters = iters.max(1);
    for it in 0..n_iters {
        let table = SharedFpTable::new(ctx, snap.table_cap)?;
        for &k in &snap.table_keys {
            let _ = table.insert(k);
        }
        let mut checker = RuntimeChecker::new(
            ctx,
            w,
            &pipes.translated,
            VerifyMode::Default,
            COV_TARGET_K_DEFAULT,
        )?;
        let (ga, gi, added, err, inv, segs, _) = expand_level_gpu_cpu(
            ctx,
            &pipes,
            model,
            &table,
            &cur_buf,
            cur_len,
            &mut slots_pair,
            &mut checker,
            cand_cap,
            chunk_states,
            ro_filter,
            workers,
            u64::MAX / 2,
            snap.depth,
            0.0,
            it as u64,
        )?;
        checker.drain_cov_samples(ctx, &pipes, model, &snap.cur_words, snap.depth)?;

        let next_len: usize = segs.iter().map(|v| v.len() / w).sum();
        let mut next_words = vec![0u64; next_len * w];
        copy_segments_parallel(&segs, &mut next_words, workers);
        let gpu_digest = model.digest_words(snap.depth + 1, &next_words, workers);

        if (ga, gi, added, err, inv, gpu_digest)
            != (cpu_ga, cpu_gi, cpu_added, cpu_err, cpu_inv, cpu_digest)
        {
            bail!(
                "checker error: replay mismatch on iter {it} at depth {}: GPU(ga={ga}, gi={gi}, added={added}, err={err:#x}, inv={inv}, digest={gpu_digest:?}) vs CPU(ga={cpu_ga}, gi={cpu_gi}, added={cpu_added}, err={cpu_err:#x}, inv={cpu_inv}, digest={cpu_digest:?})",
                snap.depth
            );
        }
    }

    Ok(json!({
        "model": model.name,
        "depth": snap.depth,
        "cur_states": cur_len,
        "table_keys": snap.table_keys.len(),
        "iters": n_iters,
        "next_states": cpu_next_len,
        "next_digest": cpu_digest,
        "cpu_parity": true,
        "all_iters_identical": true,
    }))
}

fn dedup_candidates_cpu_table(
    model: &LoadedModel,
    table: &SharedFpTable,
    fps: &[u64],
    states: &[u64],
    workers: usize,
    frontier_rem: u64,
) -> (u64, u64, u32, Vec<Vec<u64>>) {
    let n = fps.len();
    let w = model.w();
    let use_workers = if n < 8192 {
        1
    } else {
        workers.min(n.div_ceil(4096))
    };
    let per_worker = n.div_ceil(use_workers);
    const SUB: usize = 4096;

    let res: Vec<(u64, u64, u32, Vec<u64>)> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..use_workers)
            .map(|tid| {
                let w_lo = (tid * per_worker).min(n);
                let w_hi = ((tid + 1) * per_worker).min(n);
                sc.spawn(move || {
                    let mut local_added = 0u64;
                    let mut local_err = 0u64;
                    let mut local_inv = 0u32;
                    let mut local_next = Vec::new();

                    let mut lo = w_lo;
                    while lo < w_hi {
                        if local_err & ERR_TABLE_FULL != 0 || local_added > frontier_rem {
                            break;
                        }
                        let hi = (lo + SUB).min(w_hi);
                        let (ba, be, bi) = commit_batch_prefetched(
                            model,
                            table,
                            &fps[lo..hi],
                            &states[lo * w..hi * w],
                            frontier_rem,
                            &mut local_next,
                        );
                        local_added += ba;
                        local_err |= be;
                        local_inv = first_failure(local_inv, bi);
                        lo = hi;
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
    // Safe parallel copy into disjoint destination slices (zero atomics, zero unsafe)
    let mut pairs: Vec<(&[u64], &mut [u64])> = Vec::with_capacity(segs.len());
    let mut rest = dst;
    for s in segs {
        let (head, tail) = rest.split_at_mut(s.len());
        pairs.push((s.as_slice(), head));
        rest = tail;
    }
    let chunk = pairs.len().div_ceil(workers.max(1)).max(1);
    std::thread::scope(|sc| {
        for group in pairs.chunks_mut(chunk) {
            sc.spawn(move || {
                for (src, out) in group {
                    out.copy_from_slice(src);
                }
            });
        }
    });
}
