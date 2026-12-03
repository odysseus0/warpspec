//! Verification machinery backing S3, S4, S6, and failing-level replay:
//! - **S3 (`ensure_s3_verified`):** Build-time per-model differential check comparing GPU vs. CPU
//!   on `fingerprint`, `invariants_hold`, `enabled`, and action-by-action `build` (including family
//!   loops and multiplicities) across INIT, reachable, structured, random, and guard-coverage-guided
//!   states; refuses to run on any mismatch.
//! - **S4 (`RuntimeChecker`):** Coverage-first + random runtime program checking (Blum & Kannan),
//!   live dropped-candidate confirmation against `SharedFpTable` before chunk commit, GPU-vs-host
//!   per-level digest agreement, single-level sampled-fingerprint uniqueness, and uncovered-branch
//!   reporting within the < 5% R3 budget.
//! - **S6 (`verify_shadow_chunk`):** Optional full shadow mode where CPU re-expands every state
//!   in every GPU chunk and verifies complete equivalence.
//! - **Level replay (`save_level_snapshot`, `replay_level_snapshot`):** Saves a level's frontier
//!   and visited-table snapshot and replays that single level `N` times to reproduce rare races.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

use color_eyre::eyre::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::dedup::SharedFpTable;
use crate::metal_rt::{
    DigestParams, DigestTg, MetalContext, ModelPipelines, RandSampleRec, S3ActionParams,
    S3ActionRec, S3FuncParams, SharedBuffer, bind_buffer, bind_bytes,
};
use crate::model_abi::{ExpandBatchStats, LoadedModel, sha256_hex};
use crate::msl_trans::TranslatedModel;

const S3_VERIFIER_TAG: &str = "s3-verify-v1.0";
pub const COV_TARGET_K_DEFAULT: u32 = 4;
pub const COV_SAMPLE_CAP: usize = 4096;
pub const RAND_REC_CAP: usize = 32_768;

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    /// Default Phase 1B S4 runtime verification (coverage-first + adaptive random sample + assertions).
    Default,
    /// S6 full shadow mode (CPU re-expands every state on every GPU chunk + digests on).
    Shadow,
    /// Benchmark ablation override (`--no-runtime-check`) for measuring R3 overhead; keeps cheap
    /// per-level bookkeeping count assertions active.
    Off,
}

impl VerifyMode {
    pub fn as_str(self) -> &'static str {
        match self {
            VerifyMode::Default => "default",
            VerifyMode::Shadow => "shadow",
            VerifyMode::Off => "off",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct S3Report {
    pub model: String,
    pub model_hash: String,
    pub msl_hash: String,
    pub device: String,
    pub checked_states: usize,
    pub checked_actions: usize,
    pub slots_total: usize,
    pub slots_enabled_true: usize,
    pub slots_enabled_false: usize,
    pub slots_both_ways: usize,
    pub inv_zero_seen: bool,
    pub inv_nonzero_seen: bool,
    pub elapsed_ms: f64,
    pub cached: bool,
    pub passed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ActionEntry {
    state_idx: u32,
    slot_k: u32,
    iter_idx: u32,
    raw_r: u32,
    fp: u64,
    next_state: Vec<u64>,
}

fn collect_cpu_actions(model: &LoadedModel, states: &[u64], count: usize) -> Vec<ActionEntry> {
    let w = model.w();
    struct Ctx<'a> {
        w: usize,
        state_idx: u32,
        out: &'a mut Vec<ActionEntry>,
    }
    extern "C" fn cb(
        ctx: *mut c_void,
        slot_k: u32,
        iter_idx: u32,
        raw_r: u32,
        fp: u64,
        next_state: *const u64,
    ) {
        let c = unsafe { &mut *(ctx as *mut Ctx) };
        let c_code = raw_r & 3;
        let j = raw_r >> 2;
        let st = if c_code == 0 && j > 0 {
            unsafe { std::slice::from_raw_parts(next_state, c.w) }.to_vec()
        } else {
            Vec::new()
        };
        c.out.push(ActionEntry {
            state_idx: c.state_idx,
            slot_k,
            iter_idx,
            raw_r,
            fp,
            next_state: st,
        });
    }

    let mut out = Vec::new();
    for i in 0..count {
        let mut ctx = Ctx {
            w,
            state_idx: i as u32,
            out: &mut out,
        };
        (model.abi().build_enabled_actions_cb)(
            states[i * w..].as_ptr(),
            &mut ctx as *mut Ctx as *mut c_void,
            cb,
        );
    }
    out.sort();
    out
}

/// Generate a compact, high-coverage set of test states for S3 build-time verification:
/// INIT + quick reachable micro-BFS + structured bit patterns + guard-coverage-guided mutations
/// driving as many action guards as possible both true and false, plus seeded random states.
fn generate_s3_states(model: &LoadedModel) -> (Vec<u64>, usize, usize, usize, bool, bool) {
    let w = model.w();
    let slots = model.abi().slots;
    let mw = model.abi().mask_words;

    struct Gen<'a> {
        model: &'a LoadedModel,
        w: usize,
        slots: usize,
        chosen: Vec<u64>,
        chosen_set: HashSet<Vec<u64>>,
        seen_true: Vec<bool>,
        seen_false: Vec<bool>,
        inv_zero: bool,
        inv_nonzero: bool,
        mask_tmp: Vec<u64>,
    }

    impl<'a> Gen<'a> {
        fn n_chosen(&self) -> usize {
            self.chosen.len() / self.w
        }
        fn all_covered(&self) -> bool {
            self.inv_zero
                && self.inv_nonzero
                && self.seen_true.iter().all(|&x| x)
                && self.seen_false.iter().all(|&x| x)
        }
        fn consider(&mut self, st: &[u64], force_keep: bool) -> bool {
            if self.n_chosen() >= 512 {
                return false;
            }
            let key = st.to_vec();
            if self.chosen_set.contains(&key) {
                return false;
            }
            self.model.enabled_batch(st, &mut self.mask_tmp);
            let inv = self.model.invariants_one(st);
            let mut new_cov = false;
            for k in 0..self.slots {
                let bit = ((self.mask_tmp[k / 64] >> (k % 64)) & 1) != 0;
                if bit && !self.seen_true[k] {
                    new_cov = true;
                } else if !bit && !self.seen_false[k] {
                    new_cov = true;
                }
            }
            if inv == 0 && !self.inv_zero {
                new_cov = true;
            } else if inv != 0 && !self.inv_nonzero {
                new_cov = true;
            }
            if force_keep || new_cov {
                for k in 0..self.slots {
                    let bit = ((self.mask_tmp[k / 64] >> (k % 64)) & 1) != 0;
                    if bit {
                        self.seen_true[k] = true;
                    } else {
                        self.seen_false[k] = true;
                    }
                }
                if inv == 0 {
                    self.inv_zero = true;
                } else {
                    self.inv_nonzero = true;
                }
                self.chosen_set.insert(key);
                self.chosen.extend_from_slice(st);
                true
            } else {
                false
            }
        }
    }

    let mut g = Gen {
        model,
        w,
        slots,
        chosen: Vec::new(),
        chosen_set: HashSet::new(),
        seen_true: vec![false; slots],
        seen_false: vec![false; slots],
        inv_zero: false,
        inv_nonzero: false,
        mask_tmp: vec![0u64; mw],
    };

    // 1. INIT states (up to 64)
    let mut bfs_queue: Vec<Vec<u64>> = Vec::new();
    let mut bfs_seen: HashSet<u64> = HashSet::new();
    for ch in model.init_words().chunks_exact(w).take(64) {
        g.consider(ch, true);
        let fp = model.fingerprint_one(ch);
        if bfs_seen.insert(fp) {
            bfs_queue.push(ch.to_vec());
        }
    }

    // 2. Quick reachable micro-BFS (up to 192 reachable states)
    let mut q_head = 0usize;
    let mut out_fps = vec![0u64; 1024];
    let mut out_sts = vec![0u64; 1024 * w];
    while q_head < bfs_queue.len() && bfs_queue.len() < 192 {
        let cur = bfs_queue[q_head].clone();
        q_head += 1;
        let st = model.expand_batch_flat(&cur, 1, false, &mut out_fps, &mut out_sts);
        if st.overflow == 2 {
            continue;
        }
        for j in 0..st.emitted {
            if bfs_queue.len() >= 192 {
                break;
            }
            let fp = out_fps[j];
            if bfs_seen.insert(fp) {
                let sl = &out_sts[j * w..(j + 1) * w];
                let force = g.n_chosen() < 128;
                g.consider(sl, force);
                bfs_queue.push(sl.to_vec());
            }
        }
    }

    // 3. Structured bit-pattern states (zero, all-ones, alternating, single-bit walks)
    let patterns: [u64; 6] = [
        0u64,
        u64::MAX,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        0x0000_0000_FFFF_FFFF,
        0xFFFF_FFFF_0000_0000,
    ];
    for p in patterns {
        g.consider(&vec![p; w], true);
    }
    for wi in 0..w.min(4) {
        for bit in [0u32, 1, 7, 15, 31, 32, 48, 63] {
            let mut s = vec![0u64; w];
            s[wi] = 1u64 << bit;
            let force = g.n_chosen() < 192;
            g.consider(&s, force);
        }
    }

    // 4. Guard-coverage-guided mutations of reachable states + seeded random states
    let mut rng = 0x5333_CAFE_BABE_1234u64;
    let mut next_u64 = || {
        rng = splitmix64(rng);
        rng
    };

    // Always include at least 32 pure seeded random states
    for _ in 0..32 {
        let s: Vec<u64> = (0..w).map(|_| next_u64()).collect();
        g.consider(&s, true);
    }

    // Coverage-guided search: flip bits / perturb fields of reachable states to flip uncovered guards
    let mut cand = vec![0u64; w];
    for step in 0..1536usize {
        if g.n_chosen() >= 512 || g.all_covered() {
            break;
        }
        if !bfs_queue.is_empty() && step % 3 != 2 {
            let base = &bfs_queue[step % bfs_queue.len()];
            cand.copy_from_slice(base);
            let n_flips = 1 + (step % 4);
            for _ in 0..n_flips {
                let wi = (next_u64() as usize) % w;
                let mode = next_u64() & 3;
                match mode {
                    0 => cand[wi] ^= 1u64 << (next_u64() & 63),
                    1 => {
                        let sh = (next_u64() % 60) as u32;
                        let delta = (next_u64() & 0xF).wrapping_sub(7);
                        cand[wi] ^= delta << sh;
                    }
                    2 => {
                        let sh = ((next_u64() % 16) * 4) as u32;
                        cand[wi] = (cand[wi] & !(0xFu64 << sh)) | ((next_u64() & 0xF) << sh);
                    }
                    _ => cand[wi] = next_u64(),
                }
            }
        } else {
            for x in &mut cand {
                *x = next_u64();
            }
        }
        g.consider(&cand, false);
    }

    let n_true = g.seen_true.iter().filter(|&&b| b).count();
    let n_false = g.seen_false.iter().filter(|&&b| b).count();
    let n_both = g
        .seen_true
        .iter()
        .zip(g.seen_false.iter())
        .filter(|&(&t, &f)| t && f)
        .count();
    (g.chosen, n_true, n_false, n_both, g.inv_zero, g.inv_nonzero)
}

fn fmt_state_hex(s: &[u64]) -> String {
    s.iter()
        .map(|w| format!("{w:016x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Run GPU action-by-action kernel on `states` (`n_states * W` u64s), auto-growing record cap on
/// overflow, and optionally populating `cov_bits_out` (`cov_words` u32s).
fn run_gpu_actions_on_states(
    ctx: &MetalContext,
    pipes: &ModelPipelines,
    w: usize,
    states_flat: &[u64],
    n_states: usize,
    record_cov: bool,
) -> Result<(Vec<ActionEntry>, Vec<u32>)> {
    if n_states == 0 {
        return Ok((Vec::new(), vec![0u32; pipes.translated.cov_words]));
    }
    let mut in_buf = ctx.alloc_shared(n_states * w * 8)?;
    in_buf
        .as_mut_slice::<u64>(n_states * w)
        .copy_from_slice(states_flat);

    let cov_words = pipes.translated.cov_words.max(1);
    let mut rec_cap = (n_states * pipes.translated.slots.max(4) * 2).max(4096);

    loop {
        let recs_buf = ctx.alloc_shared(rec_cap * size_of::<S3ActionRec>())?;
        let states_buf = ctx.alloc_shared(rec_cap * w * 8)?;
        let mut len_buf = ctx.alloc_shared(64)?;
        len_buf.as_mut_slice::<u32>(1)[0] = 0;
        let mut cov_buf = ctx.alloc_shared(cov_words * 4)?;
        cov_buf.as_mut_slice::<u32>(cov_words).fill(0);

        let params = S3ActionParams {
            count: n_states as u64,
            rec_cap: rec_cap as u64,
            cov_words: cov_words as u32,
            record_cov: u32::from(record_cov),
        };
        let _ = ctx.dispatch_1d_sync(pipes.s3_actions_pipe.as_ref(), n_states, 256, |enc| unsafe {
            bind_buffer(enc, &in_buf, 0, 0);
            bind_buffer(enc, &recs_buf, 0, 1);
            bind_buffer(enc, &states_buf, 0, 2);
            bind_buffer(enc, &len_buf, 0, 3);
            bind_buffer(enc, &cov_buf, 0, 4);
            bind_bytes(enc, &params, 5);
        })?;

        let raw_len = len_buf.as_slice::<u32>(1)[0] as usize;
        if raw_len > rec_cap {
            rec_cap = raw_len.next_power_of_two();
            continue;
        }

        let recs = recs_buf.as_slice::<S3ActionRec>(raw_len);
        let sts = states_buf.as_slice::<u64>(raw_len * w);
        let mut out = Vec::with_capacity(raw_len);
        for (i, r) in recs.iter().enumerate() {
            let c_code = r.raw_r & 3;
            let j = r.raw_r >> 2;
            let st = if c_code == 0 && j > 0 {
                sts[i * w..(i + 1) * w].to_vec()
            } else {
                Vec::new()
            };
            out.push(ActionEntry {
                state_idx: r.state_idx,
                slot_k: r.slot_k,
                iter_idx: r.iter_idx,
                raw_r: r.raw_r,
                fp: r.fp,
                next_state: st,
            });
        }
        out.sort();
        let cov_bits = cov_buf.as_slice::<u32>(cov_words).to_vec();
        return Ok((out, cov_bits));
    }
}

/// S3 build-time per-model differential verification (GPU vs. CPU on `fingerprint`,
/// `invariants_hold`, `enabled`, and action-by-action `build`), cached per
/// `(S3_VERIFIER_TAG, model_source_hash, msl_hash, device_name)`.
/// Refuses to run on ANY mismatch!
pub fn ensure_s3_verified(
    ctx: &MetalContext,
    model: &LoadedModel,
    pipes: &ModelPipelines,
    force: bool,
) -> Result<S3Report> {
    let stamp_key = sha256_hex(&[
        S3_VERIFIER_TAG.as_bytes(),
        b"\0",
        model.source_hash.as_bytes(),
        b"\0",
        pipes.msl_hash.as_bytes(),
        b"\0",
        ctx.device_name.as_bytes(),
    ]);
    let stamp_dir = ctx.shader_cache_dir_for_msl(&pipes.msl_hash)?;
    let stamp_path = stamp_dir.join(format!("s3-{}.json", &stamp_key[..16]));

    if !force && !ctx.validation_active && stamp_path.is_file() {
        if let Ok(txt) = fs::read_to_string(&stamp_path)
            && let Ok(mut rep) = serde_json::from_str::<S3Report>(&txt)
            && rep.passed
            && rep.model_hash == model.source_hash
            && rep.msl_hash == pipes.msl_hash
            && rep.device == ctx.device_name
        {
            rep.cached = true;
            return Ok(rep);
        }
    }

    let t0 = Instant::now();
    let w = model.w();
    let mw = model.abi().mask_words;
    let slots = model.abi().slots;

    let (states_flat, slots_en_t, slots_en_f, slots_both, inv_zero, inv_nonzero) =
        generate_s3_states(model);
    let n_states = states_flat.len() / w;

    if n_states > 0 {
        // 1. CPU reference for fingerprint, invariants_hold, enabled
        let mut cpu_fps = vec![0u64; n_states];
        let mut cpu_invs = vec![0u32; n_states];
        let mut cpu_masks = vec![0u64; n_states * mw];
        model.fingerprint_batch(&states_flat, &mut cpu_fps);
        model.invariants_batch(&states_flat, &mut cpu_invs);
        model.enabled_batch(&states_flat, &mut cpu_masks);

        // 2. GPU evaluation of fingerprint, invariants_hold, enabled
        let mut in_buf = ctx.alloc_shared(n_states * w * 8)?;
        in_buf
            .as_mut_slice::<u64>(n_states * w)
            .copy_from_slice(&states_flat);
        let gpu_fps_buf = ctx.alloc_shared(n_states * 8)?;
        let gpu_invs_buf = ctx.alloc_shared(n_states * 4)?;
        let gpu_masks_buf = ctx.alloc_shared(n_states * mw * 8)?;
        let fparams = S3FuncParams {
            count: n_states as u64,
        };
        let _ = ctx.dispatch_1d_sync(pipes.s3_funcs_pipe.as_ref(), n_states, 256, |enc| unsafe {
            bind_buffer(enc, &in_buf, 0, 0);
            bind_buffer(enc, &gpu_fps_buf, 0, 1);
            bind_buffer(enc, &gpu_invs_buf, 0, 2);
            bind_buffer(enc, &gpu_masks_buf, 0, 3);
            bind_bytes(enc, &fparams, 4);
        })?;

        let gpu_fps = gpu_fps_buf.as_slice::<u64>(n_states);
        let gpu_invs = gpu_invs_buf.as_slice::<u32>(n_states);
        let gpu_masks = gpu_masks_buf.as_slice::<u64>(n_states * mw);

        for i in 0..n_states {
            let st = &states_flat[i * w..(i + 1) * w];
            if gpu_fps[i] != cpu_fps[i] {
                bail!(
                    "checker error: S3 build check failed on {} (fingerprint mismatch at state #{i} [{}]): GPU={:016x} CPU={:016x}",
                    model.name,
                    fmt_state_hex(st),
                    gpu_fps[i],
                    cpu_fps[i]
                );
            }
            if gpu_invs[i] != cpu_invs[i] {
                bail!(
                    "checker error: S3 build check failed on {} (invariants_hold mismatch at state #{i} [{}]): GPU={:#x} CPU={:#x}",
                    model.name,
                    fmt_state_hex(st),
                    gpu_invs[i],
                    cpu_invs[i]
                );
            }
            for wi in 0..mw {
                let gm = gpu_masks[i * mw + wi];
                let cm = cpu_masks[i * mw + wi];
                if gm != cm {
                    bail!(
                        "checker error: S3 build check failed on {} (enabled mask word {wi} mismatch at state #{i} [{}]): GPU={gm:016x} CPU={cm:016x}",
                        model.name,
                        fmt_state_hex(st),
                    );
                }
            }
        }

        // 3. Action-by-action differential check of `build(s, t, k[, it])` + successor `fingerprint`
        let cpu_actions = collect_cpu_actions(model, &states_flat, n_states);
        let (gpu_actions, _) =
            run_gpu_actions_on_states(ctx, pipes, w, &states_flat, n_states, false)?;

        if gpu_actions != cpu_actions {
            let first_diff = gpu_actions
                .iter()
                .zip(cpu_actions.iter())
                .find(|(g, c)| g != c);
            if let Some((g, c)) = first_diff {
                let st = &states_flat[c.state_idx as usize * w..(c.state_idx as usize + 1) * w];
                bail!(
                    "checker error: S3 build check failed on {} (action build mismatch on state #{} [{}] slot {} iter {}): GPU(r={:#x}, fp={:016x}, st=[{}]) vs CPU(r={:#x}, fp={:016x}, st=[{}])",
                    model.name,
                    c.state_idx,
                    fmt_state_hex(st),
                    c.slot_k,
                    c.iter_idx,
                    g.raw_r,
                    g.fp,
                    fmt_state_hex(&g.next_state),
                    c.raw_r,
                    c.fp,
                    fmt_state_hex(&c.next_state)
                );
            }
            bail!(
                "checker error: S3 build check failed on {} (action count mismatch: GPU={} vs CPU={})",
                model.name,
                gpu_actions.len(),
                cpu_actions.len()
            );
        }

        let report = S3Report {
            model: model.name.clone(),
            model_hash: model.source_hash.clone(),
            msl_hash: pipes.msl_hash.clone(),
            device: ctx.device_name.clone(),
            checked_states: n_states,
            checked_actions: cpu_actions.len(),
            slots_total: slots,
            slots_enabled_true: slots_en_t,
            slots_enabled_false: slots_en_f,
            slots_both_ways: slots_both,
            inv_zero_seen: inv_zero,
            inv_nonzero_seen: inv_nonzero,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            cached: false,
            passed: true,
        };

        if !ctx.validation_active {
            let _ = fs::create_dir_all(&stamp_dir);
            let tmp = stamp_path.with_extension(format!("tmp.{}", std::process::id()));
            if let Ok(json_str) = serde_json::to_string_pretty(&report)
                && fs::write(&tmp, json_str).is_ok()
            {
                let _ = fs::rename(&tmp, &stamp_path);
            }
        }
        return Ok(report);
    }

    Ok(S3Report {
        model: model.name.clone(),
        model_hash: model.source_hash.clone(),
        msl_hash: pipes.msl_hash.clone(),
        device: ctx.device_name.clone(),
        checked_states: 0,
        checked_actions: 0,
        slots_total: slots,
        slots_enabled_true: 0,
        slots_enabled_false: 0,
        slots_both_ways: 0,
        inv_zero_seen: false,
        inv_nonzero_seen: false,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        cached: false,
        passed: true,
    })
}

/// Computes the GPU-side per-level digest `[depth, count, sum, xor]` over `cur_buf` and asserts
/// exact bit-for-bit equality with `host_digest`.
pub fn verify_gpu_host_digest(
    ctx: &MetalContext,
    pipes: &ModelPipelines,
    cur_buf: &SharedBuffer,
    cur_len: usize,
    depth: u64,
    host_digest: [u64; 4],
) -> Result<()> {
    if cur_len == 0 {
        if host_digest != [depth, 0, 0, 0] {
            bail!(
                "checker error: GPU/host digest mismatch on empty level {depth}: host={host_digest:?}"
            );
        }
        return Ok(());
    }
    let tg_size = 256usize;
    let n_tgs = cur_len.div_ceil(tg_size).max(1);
    let tg_buf = ctx.alloc_shared(n_tgs * size_of::<DigestTg>())?;
    let params = DigestParams {
        count: cur_len as u64,
    };
    let _ = ctx.dispatch_threadgroups_sync(
        pipes.level_digest_pipe.as_ref(),
        n_tgs,
        tg_size,
        |enc| unsafe {
            bind_buffer(enc, cur_buf, 0, 0);
            bind_buffer(enc, &tg_buf, 0, 1);
            bind_bytes(enc, &params, 2);
        },
    )?;
    let mut g_cnt = 0u64;
    let mut g_sum = 0u64;
    let mut g_xor = 0u64;
    for t in tg_buf.as_slice::<DigestTg>(n_tgs) {
        g_cnt = g_cnt.wrapping_add(t.count);
        g_sum = g_sum.wrapping_add(t.sum);
        g_xor ^= t.xr;
    }
    let gpu_digest = [depth, g_cnt, g_sum, g_xor];
    if gpu_digest != host_digest {
        bail!(
            "checker error: GPU/host per-level digest mismatch at depth {depth}: GPU={gpu_digest:?} host={host_digest:?}"
        );
    }
    Ok(())
}

/// S4 runtime checker state attached to one BFS run.
pub struct RuntimeChecker {
    pub mode: VerifyMode,
    pub cov_target_k: u32,
    pub cov_points: usize,
    pub cov_words: usize,
    pub slots: usize,
    pub cov_need_buf: SharedBuffer,
    pub cov_claimed_buf: SharedBuffer,
    pub cov_sample_states_buf: SharedBuffer,
    pub cov_sample_len_buf: SharedBuffer,
    pub rand_recs_bufs: [SharedBuffer; 2],
    pub rand_states_bufs: [SharedBuffer; 2],
    pub rand_rec_len_bufs: [SharedBuffer; 2],
    cov_verified_counts: Vec<u32>,
    any_cov_needed: bool,
    base_rand_shift: u32,
    pub cov_samples_checked: u64,
    pub rand_samples_checked: u64,
    pub dropped_checked: u64,
    pub total_gpu_states: u64,
    pub check_time_s: f64,
    sampled_level_fps: HashMap<u64, u64>,
}

impl RuntimeChecker {
    pub fn new(
        ctx: &MetalContext,
        w: usize,
        translated: &TranslatedModel,
        mode: VerifyMode,
        cov_target_k: u32,
    ) -> Result<Self> {
        let cov_points = translated.cov_points;
        let cov_words = translated.cov_words.max(1);

        let mut cov_need_buf = ctx.alloc_shared(cov_words * 4)?;
        let need_slice = cov_need_buf.as_mut_slice::<u32>(cov_words);
        need_slice.fill(0);
        if mode != VerifyMode::Off && cov_target_k > 0 {
            for pt in 0..cov_points {
                need_slice[pt >> 5] |= 1u32 << (pt & 31);
            }
        }

        let mut cov_claimed_buf = ctx.alloc_shared(cov_points.max(1) * 4)?;
        cov_claimed_buf
            .as_mut_slice::<u32>(cov_points.max(1))
            .fill(0);

        let cov_sample_states_buf = ctx.alloc_shared(COV_SAMPLE_CAP * 8)?;
        let mut cov_sample_len_buf = ctx.alloc_shared(64)?;
        cov_sample_len_buf.as_mut_slice::<u32>(1)[0] = 0;

        let alloc_rand = || -> Result<(SharedBuffer, SharedBuffer, SharedBuffer)> {
            let recs = ctx.alloc_shared(RAND_REC_CAP * size_of::<RandSampleRec>())?;
            let sts = ctx.alloc_shared(RAND_REC_CAP * w * 8)?;
            let mut len = ctx.alloc_shared(64)?;
            len.as_mut_slice::<u32>(1)[0] = 0;
            Ok((recs, sts, len))
        };
        let (r0, s0, l0) = alloc_rand()?;
        let (r1, s1, l1) = alloc_rand()?;

        Ok(Self {
            mode,
            cov_target_k,
            cov_points,
            cov_words,
            slots: translated.slots,
            cov_need_buf,
            cov_claimed_buf,
            cov_sample_states_buf,
            cov_sample_len_buf,
            rand_recs_bufs: [r0, r1],
            rand_states_bufs: [s0, s1],
            rand_rec_len_bufs: [l0, l1],
            cov_verified_counts: vec![0u32; cov_points],
            any_cov_needed: mode != VerifyMode::Off && cov_target_k > 0 && cov_points > 0,
            base_rand_shift: 16, // 1 / 65,536 on wide levels
            cov_samples_checked: 0,
            rand_samples_checked: 0,
            dropped_checked: 0,
            total_gpu_states: 0,
            check_time_s: 0.0,
            sampled_level_fps: HashMap::new(),
        })
    }

    #[inline]
    pub fn cov_enabled_flag(&self) -> u32 {
        u32::from(self.mode != VerifyMode::Off && self.any_cov_needed)
    }

    /// Adaptive random sample mask for a GPU level of width `cur_len`.
    /// Lowers random rate first if `check_time_s` approaches half the 5% R3 budget, while leaving
    /// the fixed coverage-first part untouched.
    pub fn sample_mask_for_level(&mut self, cur_len: usize, elapsed_bfs_s: f64) -> u64 {
        if self.mode == VerifyMode::Off {
            return 0;
        }
        // Budget governor: if runtime checking exceeds 2.0% of elapsed BFS time (> 0.5 s), back off random rate
        if elapsed_bfs_s > 0.5 && self.check_time_s > 0.02 * elapsed_bfs_s && self.base_rand_shift < 22 {
            self.base_rand_shift += 1;
        }
        let shift = if cur_len < 65_536 {
            10u32.min(self.base_rand_shift)
        } else if cur_len < 1_048_576 {
            13u32.min(self.base_rand_shift)
        } else {
            self.base_rand_shift
        };
        (1u64 << shift) - 1
    }

    pub fn reset_slot_rand_len(&mut self, s_idx: usize) {
        self.rand_rec_len_bufs[s_idx].as_mut_slice::<u32>(1)[0] = 0;
    }

    /// Verify live random samples captured during GPU chunk `s_idx` RIGHT AFTER `cb.waitUntilCompleted()`
    /// and **BEFORE** chunk `s_idx`'s CPU dedup runs (so every dropped candidate MUST already exist
    /// in `SharedFpTable` from earlier levels or earlier chunks!).
    pub fn verify_chunk_rand_samples(
        &mut self,
        model: &LoadedModel,
        table: &SharedFpTable,
        cur_words: &[u64],
        s_idx: usize,
        depth: u64,
    ) -> Result<()> {
        if self.mode == VerifyMode::Off {
            return Ok(());
        }
        let raw_len = self.rand_rec_len_bufs[s_idx].as_slice::<u32>(1)[0] as usize;
        if raw_len == 0 {
            return Ok(());
        }
        let t0 = Instant::now();
        let w = model.w();
        let truncated = raw_len > RAND_REC_CAP;
        let usable = raw_len.min(RAND_REC_CAP);
        let recs = self.rand_recs_bufs[s_idx].as_slice::<RandSampleRec>(usable);
        let sts = self.rand_states_bufs[s_idx].as_slice::<u64>(usable * w);

        // 1. Confirm EVERY dropped candidate in the sample is genuinely present in `SharedFpTable`!
        let mut by_state: HashMap<u64, (Vec<(u64, Vec<u64>, u32)>, Option<(u64, u64, u32)>)> =
            HashMap::new();
        for (i, r) in recs.iter().enumerate() {
            if r.flags == 2 {
                // Summary sentinel for sampled state
                let ga = r.fp & 0xFFFF_FFFF;
                let gi = r.fp >> 32;
                let err = r.mult;
                by_state.entry(r.state_idx).or_default().1 = Some((ga, gi, err));
            } else {
                if (r.flags & 1) != 0 {
                    self.dropped_checked += 1;
                    if !table.contains(r.fp) {
                        let st = &cur_words
                            [r.state_idx as usize * w..(r.state_idx as usize + 1) * w];
                        bail!(
                            "checker error: S4 runtime check failed at depth {depth}: GPU filter dropped unseen fingerprint {:016x} (from state #{} [{}])",
                            r.fp,
                            r.state_idx,
                            fmt_state_hex(st)
                        );
                    }
                }
                let succ_st = sts[i * w..(i + 1) * w].to_vec();
                by_state
                    .entry(r.state_idx)
                    .or_default()
                    .0
                    .push((r.fp, succ_st, r.mult));
            }
        }

        // 2. If sample buffer did not truncate, re-expand every sampled state on CPU and compare bit-for-bit!
        if !truncated {
            struct CbCollect {
                w: usize,
                items: Vec<(u64, Vec<u64>)>,
            }
            extern "C" fn collect_cb(ctx: *mut c_void, fp: u64, sw: *const u64) {
                let c = unsafe { &mut *(ctx as *mut CbCollect) };
                let sl = unsafe { std::slice::from_raw_parts(sw, c.w) };
                c.items.push((fp, sl.to_vec()));
            }

            let mut col = CbCollect {
                w,
                items: Vec::new(),
            };
            for (state_idx, (gpu_items, summary_opt)) in by_state {
                let Some((gpu_ga, gpu_gi, gpu_err)) = summary_opt else {
                    continue;
                };
                let st_slice = &cur_words[state_idx as usize * w..(state_idx as usize + 1) * w];
                col.items.clear();
                let mut stats = ExpandBatchStats::default();
                (model.abi().expand_batch_cb)(
                    st_slice.as_ptr(),
                    1,
                    false,
                    &mut col as *mut CbCollect as *mut c_void,
                    collect_cb,
                    &mut stats,
                );
                let cpu_err = (if stats.overflow != 0 { 4u32 } else { 0 })
                    | (if stats.deadlock != 0 { 16u32 } else { 0 });
                let gpu_err_masked = gpu_err & (4u32 | 16u32);
                if stats.gen_all != gpu_ga || stats.gen_in != gpu_gi || cpu_err != gpu_err_masked {
                    bail!(
                        "checker error: S4 runtime check mismatch at depth {depth} on state #{state_idx} [{}]: GPU(gen_all={gpu_ga}, gen_in={gpu_gi}, err={gpu_err_masked:#x}) vs CPU(gen_all={}, gen_in={}, err={cpu_err:#x})",
                        fmt_state_hex(st_slice),
                        stats.gen_all,
                        stats.gen_in
                    );
                }

                // Expand GPU items by multiplicity `mult` and compare sorted multisets bit-for-bit
                let mut gpu_flat: Vec<(u64, Vec<u64>)> = Vec::with_capacity(col.items.len());
                for (fp, st, mult) in gpu_items {
                    for _ in 0..mult {
                        gpu_flat.push((fp, st.clone()));
                    }
                }
                gpu_flat.sort();
                col.items.sort();
                if gpu_flat != col.items {
                    bail!(
                        "checker error: S4 runtime check successor mismatch at depth {depth} on state #{state_idx} [{}]: GPU emitted {} vs CPU emitted {}",
                        fmt_state_hex(st_slice),
                        gpu_flat.len(),
                        col.items.len()
                    );
                }
                self.rand_samples_checked += 1;
            }
        }
        self.check_time_s += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// Re-verify any states captured for coverage-first action/branch checking at the end of a level,
    /// comparing GPU action-by-action output against CPU and updating `cov_need_buf`.
    pub fn drain_cov_samples(
        &mut self,
        ctx: &MetalContext,
        pipes: &ModelPipelines,
        model: &LoadedModel,
        cur_words: &[u64],
        depth: u64,
    ) -> Result<()> {
        if self.mode == VerifyMode::Off || !self.any_cov_needed {
            return Ok(());
        }
        let raw_len = self.cov_sample_len_buf.as_slice::<u32>(1)[0] as usize;
        self.cov_sample_len_buf.as_mut_slice::<u32>(1)[0] = 0;
        if raw_len == 0 {
            return Ok(());
        }
        let t0 = Instant::now();
        let w = model.w();
        let n = raw_len.min(COV_SAMPLE_CAP);
        let idxs: Vec<u64> = self.cov_sample_states_buf.as_slice::<u64>(n).to_vec();

        // Deduplicate state indices while keeping order
        let mut uniq_idxs: Vec<u64> = Vec::with_capacity(n);
        let mut seen = HashSet::new();
        for gi in idxs {
            if seen.insert(gi) && ((gi as usize + 1) * w <= cur_words.len()) {
                uniq_idxs.push(gi);
            }
        }
        if uniq_idxs.is_empty() {
            return Ok(());
        }

        let mut flat = Vec::with_capacity(uniq_idxs.len() * w);
        for &gi in &uniq_idxs {
            flat.extend_from_slice(&cur_words[gi as usize * w..(gi as usize + 1) * w]);
        }

        // Run GPU action-by-action kernel WITH exact per-point bitmask recording, compare against CPU
        let cpu_actions = collect_cpu_actions(model, &flat, uniq_idxs.len());
        let (gpu_actions, cov_bits) =
            run_gpu_actions_on_states(ctx, pipes, w, &flat, uniq_idxs.len(), true)?;

        if gpu_actions != cpu_actions {
            bail!(
                "checker error: S4 coverage-first check mismatch at depth {depth} (checked {} states: GPU actions {} vs CPU actions {})",
                uniq_idxs.len(),
                gpu_actions.len(),
                cpu_actions.len()
            );
        }
        self.cov_samples_checked += uniq_idxs.len() as u64;

        // Update verified counts using GPU claim counts for points that just verified cleanly,
        // clear satisfied bits in `cov_need_buf`, and sync `cov_claimed_buf` back to the verified
        // count for any point still below K (handles sample-buffer overflow cleanly on next level).
        let sample_overflow = raw_len > COV_SAMPLE_CAP;
        let claimed = self.cov_claimed_buf.as_mut_slice::<u32>(self.cov_points.max(1));
        let need = self.cov_need_buf.as_mut_slice::<u32>(self.cov_words);
        let mut still_needed = false;
        for pt in 0..self.cov_points {
            let fired_in_batch = (cov_bits[pt >> 5] & (1u32 << (pt & 31))) != 0;
            if fired_in_batch {
                if sample_overflow {
                    self.cov_verified_counts[pt] =
                        self.cov_verified_counts[pt].saturating_add(1).min(self.cov_target_k);
                } else {
                    let c = claimed[pt].min(self.cov_target_k).max(1);
                    self.cov_verified_counts[pt] = self.cov_verified_counts[pt].max(c);
                }
            }
            if self.cov_verified_counts[pt] >= self.cov_target_k {
                need[pt >> 5] &= !(1u32 << (pt & 31));
            } else {
                claimed[pt] = self.cov_verified_counts[pt];
                still_needed = true;
            }
        }
        self.any_cov_needed = still_needed;
        self.check_time_s += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// Always-on cheap per-level assertion: sampled fingerprints appear in ONE level only and
    /// are present in `SharedFpTable`.
    pub fn check_level_sampled_uniqueness(
        &mut self,
        model: &LoadedModel,
        table: &SharedFpTable,
        cur_words: &[u64],
        cur_len: usize,
        depth: u64,
    ) -> Result<()> {
        if cur_len == 0 {
            return Ok(());
        }
        let w = model.w();
        let sample_n = cur_len.min(64);
        let step = (cur_len / sample_n).max(1);
        for k in 0..sample_n {
            let idx = (k * step).min(cur_len - 1);
            let st = &cur_words[idx * w..(idx + 1) * w];
            let fp = model.fingerprint_one(st);
            if !table.contains(fp) {
                bail!(
                    "checker error: bookkeeping assertion failed at depth {depth}: frontier state #{idx} fp {:016x} missing from visited table",
                    fp
                );
            }
            if let Some(&prev_depth) = self.sampled_level_fps.get(&fp)
                && prev_depth != depth
            {
                bail!(
                    "checker error: bookkeeping assertion failed: fingerprint {:016x} appeared in both depth {prev_depth} and depth {depth}",
                    fp
                );
            }
            self.sampled_level_fps.insert(fp, depth);
        }
        Ok(())
    }

    pub fn report_json(&self, translated: &TranslatedModel, total_bfs_s: f64) -> Value {
        let claimed = self.cov_claimed_buf.as_slice::<u32>(self.cov_points.max(1));

        let mut actions_checked = 0usize;
        let mut actions_never_fired: Vec<usize> = Vec::new();
        for k in 0..self.slots {
            if self.cov_verified_counts[k] > 0 || claimed[k] > 0 {
                actions_checked += 1;
            } else {
                actions_never_fired.push(k);
            }
        }

        let branches_total = translated.branches.len() * 2;
        let mut branches_checked = 0usize;
        let mut branches_never_fired: Vec<Value> = Vec::new();
        let mut branches_never_fired_total = 0usize;
        for br in &translated.branches {
            for (side_idx, side_name) in [(0usize, "true"), (1usize, "false")] {
                let pt = self.slots + (br.id as usize) * 2 + side_idx;
                if pt < self.cov_points && (self.cov_verified_counts[pt] > 0 || claimed[pt] > 0) {
                    branches_checked += 1;
                } else {
                    branches_never_fired_total += 1;
                    if branches_never_fired.len() < 32 {
                        branches_never_fired.push(json!({
                            "id": br.id,
                            "func": br.func,
                            "kind": br.kind,
                            "side": side_name,
                        }));
                    }
                }
            }
        }

        let sample_rate = if self.total_gpu_states > 0 {
            (self.cov_samples_checked + self.rand_samples_checked) as f64
                / self.total_gpu_states as f64
        } else {
            0.0
        };
        let check_cost_pct = if total_bfs_s > 0.0 {
            100.0 * self.check_time_s / total_bfs_s
        } else {
            0.0
        };

        json!({
            "mode": self.mode.as_str(),
            "cov_target_k": self.cov_target_k,
            "actions_total": self.slots,
            "actions_checked": actions_checked,
            "actions_never_fired_count": actions_never_fired.len(),
            "actions_never_fired": actions_never_fired.into_iter().take(32).collect::<Vec<_>>(),
            "branch_outcomes_total": branches_total,
            "branch_outcomes_checked": branches_checked,
            "branch_outcomes_never_fired_count": branches_never_fired_total,
            "branch_outcomes_never_fired_sample": branches_never_fired,
            "cov_samples_checked": self.cov_samples_checked,
            "rand_samples_checked": self.rand_samples_checked,
            "dropped_checked": self.dropped_checked,
            "total_gpu_states": self.total_gpu_states,
            "sample_rate": sample_rate,
            "check_cost_s": self.check_time_s,
            "check_cost_pct": check_cost_pct,
        })
    }
}

/// S6 full shadow mode verification for one GPU chunk: CPU re-expands EVERY state in
/// `c_base..c_base+c_count` in parallel and verifies complete bit-for-bit equivalence:
/// 1. Exact `gen_all`, `gen_in`, and error flags (`ERR_ENCODING | ERR_DEADLOCK`).
/// 2. Every GPU-emitted candidate `(fp, state)` was genuinely produced by CPU.
/// 3. Every CPU-produced successor `(fp, state)` not emitted by GPU is ALREADY in `SharedFpTable`
///    (proving the GPU RO filter dropped zero unseen states).
#[allow(clippy::too_many_arguments)]
pub fn verify_shadow_chunk(
    model: &LoadedModel,
    table: &SharedFpTable,
    cur_words: &[u64],
    c_base: usize,
    c_count: usize,
    cand_fps: &[u64],
    cand_states: &[u64],
    gpu_gen_all: u64,
    gpu_gen_in: u64,
    gpu_err: u64,
    workers: usize,
    depth: u64,
) -> Result<()> {
    let w = model.w();
    let n_workers = workers.clamp(1, c_count.max(1));
    let per = c_count.div_ceil(n_workers);

    struct CbAcc {
        w: usize,
        items: Vec<(u64, Vec<u64>)>,
    }
    extern "C" fn cb(ctx: *mut c_void, fp: u64, sw: *const u64) {
        let a = unsafe { &mut *(ctx as *mut CbAcc) };
        let sl = unsafe { std::slice::from_raw_parts(sw, a.w) };
        a.items.push((fp, sl.to_vec()));
    }

    let parts: Vec<(u64, u64, u64, Vec<(u64, Vec<u64>)>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..n_workers)
            .map(|tid| {
                let lo = c_base + (tid * per).min(c_count);
                let hi = c_base + ((tid + 1) * per).min(c_count);
                sc.spawn(move || {
                    let mut acc = CbAcc {
                        w,
                        items: Vec::new(),
                    };
                    let mut stats = ExpandBatchStats::default();
                    if hi > lo {
                        (model.abi().expand_batch_cb)(
                            cur_words[lo * w..].as_ptr(),
                            hi - lo,
                            false,
                            &mut acc as *mut CbAcc as *mut c_void,
                            cb,
                            &mut stats,
                        );
                    }
                    let err = (if stats.overflow != 0 { 4u64 } else { 0 })
                        | (if stats.deadlock != 0 { 16u64 } else { 0 });
                    (stats.gen_all, stats.gen_in, err, acc.items)
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().expect("shadow worker panicked"))
            .collect()
    });

    let mut cpu_ga = 0u64;
    let mut cpu_gi = 0u64;
    let mut cpu_err = 0u64;
    let mut cpu_counts: HashMap<(u64, Vec<u64>), u64> = HashMap::new();
    for (ga, gi, e, items) in parts {
        cpu_ga += ga;
        cpu_gi += gi;
        cpu_err |= e;
        for item in items {
            *cpu_counts.entry(item).or_insert(0) += 1;
        }
    }

    let gpu_err_m = gpu_err & (4u64 | 16u64);
    if cpu_ga != gpu_gen_all || cpu_gi != gpu_gen_in || cpu_err != gpu_err_m {
        bail!(
            "checker error: S6 shadow mismatch at depth {depth} chunk [{c_base}..{}): GPU(gen_all={gpu_gen_all}, gen_in={gpu_gen_in}, err={gpu_err_m:#x}) vs CPU(gen_all={cpu_ga}, gen_in={cpu_gi}, err={cpu_err:#x})",
            c_base + c_count
        );
    }

    // Verify every GPU-emitted candidate was genuinely produced by CPU
    let mut gpu_emitted_counts: HashMap<(u64, Vec<u64>), u64> = HashMap::new();
    for (i, &fp) in cand_fps.iter().enumerate() {
        let st = cand_states[i * w..(i + 1) * w].to_vec();
        let key = (fp, st);
        if !cpu_counts.contains_key(&key) {
            bail!(
                "checker error: S6 shadow mismatch at depth {depth}: GPU emitted non-CPU successor fp={fp:016x} [{}]",
                fmt_state_hex(&key.1)
            );
        }
        *gpu_emitted_counts.entry(key).or_insert(0) += 1;
    }

    // Verify every CPU-produced successor was either emitted at least once by GPU (GPU emits 1
    // candidate per action regardless of multiplicity j, while accounting exact j in gen_all/gen_in)
    // OR already present in `SharedFpTable` (proving the GPU RO filter dropped zero unseen states).
    for ((fp, st), cpu_cnt) in cpu_counts {
        let gpu_cnt = gpu_emitted_counts.get(&(fp, st.clone())).copied().unwrap_or(0);
        if gpu_cnt > cpu_cnt {
            bail!(
                "checker error: S6 shadow mismatch at depth {depth}: GPU emitted extra copy of fp={fp:016x} (gpu={gpu_cnt} > cpu={cpu_cnt})"
            );
        }
        if gpu_cnt == 0 && !table.contains(fp) {
            bail!(
                "checker error: S6 shadow mismatch at depth {depth}: GPU dropped unseen CPU successor fp={fp:016x} [{}] (gpu=0 < cpu={cpu_cnt})",
                fmt_state_hex(&st)
            );
        }
    }
    Ok(())
}

/// Save a single failing level's inputs (frontier + visited table keys) for deterministic replay.
pub fn save_level_snapshot(
    dir: &Path,
    model_name: &str,
    depth: u64,
    w: usize,
    table: &SharedFpTable,
    cur_words: &[u64],
) -> Result<std::path::PathBuf> {
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("fail-{model_name}-d{depth}.wslevel"));
    let mut f = fs::File::create(&path)
        .wrap_err_with(|| format!("creating failing-level snapshot {}", path.display()))?;
    f.write_all(b"WSLV0001")?;
    f.write_all(&depth.to_le_bytes())?;
    f.write_all(&(w as u64).to_le_bytes())?;
    f.write_all(&table.cap.to_le_bytes())?;
    let cur_states = (cur_words.len() / w) as u64;
    f.write_all(&cur_states.to_le_bytes())?;
    let table_keys = table.all_keys();
    f.write_all(&(table_keys.len() as u64).to_le_bytes())?;
    for &word in cur_words {
        f.write_all(&word.to_le_bytes())?;
    }
    for &k in &table_keys {
        f.write_all(&k.to_le_bytes())?;
    }
    Ok(path)
}

pub struct LevelSnapshot {
    pub depth: u64,
    pub w: usize,
    pub table_cap: u64,
    pub cur_words: Vec<u64>,
    pub table_keys: Vec<u64>,
}

pub fn load_level_snapshot(path: &Path) -> Result<LevelSnapshot> {
    let mut f = fs::File::open(path)
        .wrap_err_with(|| format!("opening level snapshot {}", path.display()))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic != b"WSLV0001" {
        bail!("invalid level snapshot magic in {}", path.display());
    }
    let read_u64 = |f: &mut fs::File| -> Result<u64> {
        let mut b = [0u8; 8];
        f.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    };
    let depth = read_u64(&mut f)?;
    let w = read_u64(&mut f)? as usize;
    let table_cap = read_u64(&mut f)?;
    let cur_states = read_u64(&mut f)? as usize;
    let table_keys_len = read_u64(&mut f)? as usize;

    let mut cur_words = vec![0u64; cur_states * w];
    for word in &mut cur_words {
        *word = read_u64(&mut f)?;
    }
    let mut table_keys = vec![0u64; table_keys_len];
    for k in &mut table_keys {
        *k = read_u64(&mut f)?;
    }
    Ok(LevelSnapshot {
        depth,
        w,
        table_cap,
        cur_words,
        table_keys,
    })
}
