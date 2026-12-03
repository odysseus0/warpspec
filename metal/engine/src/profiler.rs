//! Per-level profiler and macOS `os_signpost` instrumentation.
//!
//! Prints one structured row per BFS level when `--profile` is enabled, and emits matching
//! `os_signpost` intervals (`com.warpspec.metal`, PointsOfInterest) so Instruments
//! (Metal System Trace, CPU Counters) lines up directly with each step.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

unsafe extern "C" {
    fn ws_signpost_id_gen() -> u64;
    fn ws_signpost_begin(phase: u32, sid: u64, depth: u64, count: u64);
    fn ws_signpost_end(phase: u32, sid: u64, depth: u64, count: u64);
}

#[repr(u32)]
#[derive(Clone, Copy, Debug)]
pub enum Phase {
    Level = 0,
    Expand = 1,
    Handover = 2,
    Dedup = 3,
    LaunchWait = 4,
    GpuFilter = 5,
    Partition = 6,
    SortMerge = 7,
    Digest = 8,
    ShaderBuild = 9,
}

static SIGNPOST_ENABLED: AtomicBool = AtomicBool::new(false);

pub fn enable_signposts(on: bool) {
    SIGNPOST_ENABLED.store(on, Ordering::Relaxed);
}

pub struct SignpostGuard {
    phase: Phase,
    sid: u64,
    depth: u64,
    end_count: u64,
    active: bool,
}

impl SignpostGuard {
    #[inline]
    pub fn begin(phase: Phase, depth: u64, count: u64) -> Self {
        if SIGNPOST_ENABLED.load(Ordering::Relaxed) {
            let sid = unsafe { ws_signpost_id_gen() };
            unsafe { ws_signpost_begin(phase as u32, sid, depth, count) };
            Self { phase, sid, depth, end_count: 0, active: true }
        } else {
            Self { phase, sid: 0, depth, end_count: 0, active: false }
        }
    }

    #[inline]
    pub fn finish(mut self, count: u64) {
        self.end_count = count;
        drop(self);
    }
}

impl Drop for SignpostGuard {
    #[inline]
    fn drop(&mut self) {
        if self.active {
            unsafe { ws_signpost_end(self.phase as u32, self.sid, self.depth, self.end_count) };
        }
    }
}

/// Measured statistics and step timings for a single BFS level.
#[derive(Clone, Debug, Default)]
pub struct LevelProfile {
    pub depth: u64,
    pub path: &'static str,
    pub width: u64,
    pub generated_all: u64,
    pub generated_in: u64,
    pub dropped_filter: u64,
    pub dropped_batch_dup: u64,
    pub dropped_table_dup: u64,
    pub added: u64,
    pub expand_ms: f64,
    pub handover_ms: f64,
    pub dedup_ms: f64,
    pub launch_wait_ms: f64,
    pub digest_ms: f64,
    pub total_ms: f64,
}

pub struct Profiler {
    pub enabled: bool,
    pub rows: Vec<LevelProfile>,
}

impl Profiler {
    pub fn new(enabled: bool) -> Self {
        enable_signposts(enabled);
        Self { enabled, rows: Vec::new() }
    }

    #[inline]
    pub fn start_timer(&self) -> Instant {
        Instant::now()
    }

    pub fn push(&mut self, row: LevelProfile) {
        if self.enabled {
            self.rows.push(row);
        }
    }

    pub fn print_stderr(&self) {
        if !self.enabled || self.rows.is_empty() {
            return;
        }
        let mut err = std::io::stderr().lock();
        let _ = writeln!(
            err,
            "depth\tpath\twidth\tgen_all\tgen_in\tdrop_filt\tdrop_bdup\tdrop_tdup\tadded\tdup_pct\texpand_ms\thandover_ms\tdedup_ms\tlaunch_wait_ms\tdigest_ms\ttotal_ms"
        );
        let mut tot_w = 0u64;
        let mut tot_ga = 0u64;
        let mut tot_gi = 0u64;
        let mut tot_df = 0u64;
        let mut tot_db = 0u64;
        let mut tot_dt = 0u64;
        let mut tot_ad = 0u64;
        let (mut sum_ex, mut sum_ho, mut sum_dd, mut sum_lw, mut sum_dg, mut sum_tt) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for r in &self.rows {
            let dup_pct = if r.generated_in > 0 {
                100.0 * (r.generated_in.saturating_sub(r.added)) as f64 / r.generated_in as f64
            } else {
                0.0
            };
            let _ = writeln!(
                err,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}",
                r.depth,
                r.path,
                r.width,
                r.generated_all,
                r.generated_in,
                r.dropped_filter,
                r.dropped_batch_dup,
                r.dropped_table_dup,
                r.added,
                dup_pct,
                r.expand_ms,
                r.handover_ms,
                r.dedup_ms,
                r.launch_wait_ms,
                r.digest_ms,
                r.total_ms,
            );
            tot_w += r.width;
            tot_ga += r.generated_all;
            tot_gi += r.generated_in;
            tot_df += r.dropped_filter;
            tot_db += r.dropped_batch_dup;
            tot_dt += r.dropped_table_dup;
            tot_ad += r.added;
            sum_ex += r.expand_ms;
            sum_ho += r.handover_ms;
            sum_dd += r.dedup_ms;
            sum_lw += r.launch_wait_ms;
            sum_dg += r.digest_ms;
            sum_tt += r.total_ms;
        }
        let tot_dup_pct = if tot_gi > 0 {
            100.0 * (tot_gi.saturating_sub(tot_ad)) as f64 / tot_gi as f64
        } else {
            0.0
        };
        let _ = writeln!(
            err,
            "TOTAL\t-\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}",
            tot_w,
            tot_ga,
            tot_gi,
            tot_df,
            tot_db,
            tot_dt,
            tot_ad,
            tot_dup_pct,
            sum_ex,
            sum_ho,
            sum_dd,
            sum_lw,
            sum_dg,
            sum_tt,
        );
    }
}
