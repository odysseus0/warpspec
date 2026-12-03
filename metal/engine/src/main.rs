//! `warpspec-metal`: native Apple Silicon / Metal BFS engine & acceptance adapters.
//!
//! Split-build architecture:
//! - Compiles each generated model ONCE into a content-addressed `.dylib` + cached MSL binary archive.
//! - Compiles this engine crate ONCE per candidate (~1-2 s incremental rebuild).
//! - Exposes the language-neutral acceptance subcommands (`gen-metal-bfs`, `metal-set`,
//!   `metal-fp`, `metal-build`) plus `metal-bench` for machine characterization.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use color_eyre::eyre::{Context, Result, bail};
use serde_json::Value;

use warpspec_metal::{bench, bfs, dedup, metal_rt, model_abi, verify};

use bfs::{BfsConfig, Stopped, Strategy};
use dedup::parse_hex_u64;
use metal_rt::{FpParams, MetalContext, bind_buffer, bind_bytes};
use model_abi::{load_model, prebuild_models_parallel};
use verify::{VerifyMode, ensure_s3_verified};

#[derive(Parser)]
#[command(name = "warpspec-metal", about = "Native Apple Silicon Metal model checker")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Breadth-first search of a generated model through the Metal backend
    GenMetalBfs {
        /// Generated model name (resolved from model/gen/ or metal/refs/models/)
        #[arg(long)]
        model: String,
        /// Optional explicit path to a generated Rust state machine file (for external front ends)
        #[arg(long)]
        model_file: Option<PathBuf>,
        /// CPU worker threads (default 16: 12P + 4E with dynamic chunk stealing)
        #[arg(long, default_value_t = 16)]
        threads: usize,
        /// Fixed visited-set slot capacity override (omit to auto-size & grow at level barriers)
        #[arg(long)]
        slots: Option<u64>,
        /// Fixed frontier capacity override, in states (omit to auto-grow up to RAM budget)
        #[arg(long)]
        frontier: Option<u64>,
        /// Ablation: inline emit code at every action
        #[arg(long)]
        inline: bool,
        /// Run safety search only (accepted for CLI compatibility)
        #[arg(long)]
        skip_liveness: bool,
        /// Print counterexample trace (default)
        #[arg(long, overrides_with = "no_trace")]
        trace: bool,
        /// Suppress counterexample trace
        #[arg(long, overrides_with = "trace")]
        no_trace: bool,
        /// Max states kept during trace reconstruction
        #[arg(long, default_value_t = 1 << 26)]
        trace_limit: u64,
        /// Omit per-level host digests from `extra.levels`
        #[arg(long)]
        no_digests: bool,
        /// Print per-level profiler rows to stderr and emit os_signpost intervals
        #[arg(long)]
        profile: bool,
        /// Execution strategy override (auto = CPU thin levels + Design A+ GPU-filter-CPU wide levels)
        #[arg(long, value_enum, default_value_t = Strategy::Auto)]
        strategy: Strategy,
        /// Minimum BFS level width before offloading expand+filter to GPU (measured crossover = 16384)
        #[arg(long, default_value_t = 16_384)]
        gpu_min_width: usize,
        /// Frontier states per GPU expand chunk
        #[arg(long, default_value_t = 524_288)]
        chunk_states: usize,
        /// Candidate buffer entries per double-buffer slot
        #[arg(long, default_value_t = 2_097_152)]
        cand_cap: usize,
        /// S6 full shadow mode: CPU re-expands every state in every GPU chunk and verifies equivalence
        #[arg(long)]
        shadow: bool,
        /// Ablation: disable S4 runtime sampling (keeps always-on bookkeeping assertions; for R3 overhead measurement)
        #[arg(long)]
        no_runtime_check: bool,
        /// Force re-running S3 build-time differential verification even when cached
        #[arg(long)]
        force_build_check: bool,
        /// Print human-readable S3/S4 verification report to stderr
        #[arg(long)]
        verify_report: bool,
        /// Save failing level snapshot (frontier + visited table) into DIR on verification mismatch
        #[arg(long)]
        save_failing_level: Option<PathBuf>,
    },

    /// Run the backend's deduplication set on batches of u64 keys
    MetalSet {
        /// Target capacity in distinct keys
        #[arg(long)]
        capacity: u64,
        /// File of BATCH / QUERY hex u64 keys
        #[arg(long)]
        keys: PathBuf,
        /// Submissions per key within each batch
        #[arg(long, default_value_t = 1)]
        rounds: u32,
        /// CPU worker threads
        #[arg(long, default_value_t = 16)]
        threads: usize,
    },

    /// Compute the Metal shader's 64-bit fingerprint for each packed state in FILE
    MetalFp {
        /// Generated model name
        #[arg(long)]
        model: String,
        /// Optional explicit path to generated model source
        #[arg(long)]
        model_file: Option<PathBuf>,
        /// File of packed states (W hex u64 words per line)
        #[arg(long)]
        states: PathBuf,
    },

    /// Pre-build and cache per-model dylibs and Metal shaders for an acceptance check
    MetalBuild {
        /// Acceptance check name
        #[arg(long)]
        check: String,
        /// Model name(s) required by the check
        #[arg(long = "model")]
        models: Vec<String>,
        /// Parallel compiler workers
        #[arg(long, default_value_t = 16)]
        workers: usize,
    },

    /// Run Phase 1 Step 1 machine characterization benchmarks
    MetalBench {
        /// Size of unified shared memory buffer in GiB for random read/write tests
        #[arg(long, default_value_t = 4)]
        buf_gb: usize,
        /// Optional model name to run raw GPU vs CPU expand+fp rate benchmark on
        #[arg(long)]
        model: Option<String>,
        /// Target frontier width for raw expand+fp benchmark
        #[arg(long, default_value_t = 1_048_576)]
        width: usize,
        /// CPU threads for raw expand comparison
        #[arg(long, default_value_t = 16)]
        threads: usize,
    },

    /// Run S3 build-time per-model differential verification (GPU vs CPU) unconditionally
    MetalVerify {
        /// Generated model name
        #[arg(long)]
        model: String,
        /// Optional explicit path to generated model source
        #[arg(long)]
        model_file: Option<PathBuf>,
    },

    /// Replay a saved failing BFS level snapshot N times and assert deterministic GPU/CPU parity
    MetalReplayLevel {
        /// Generated model name
        #[arg(long)]
        model: String,
        /// Optional explicit path to generated model source
        #[arg(long)]
        model_file: Option<PathBuf>,
        /// Path to saved `.wslevel` snapshot
        #[arg(long)]
        level_file: PathBuf,
        /// Number of replay iterations
        #[arg(long, default_value_t = 20)]
        iters: usize,
        /// CPU worker threads
        #[arg(long, default_value_t = 16)]
        threads: usize,
        /// Disable GPU read-only filter during replay
        #[arg(long)]
        no_ro_filter: bool,
    },
}

fn run_metal_fp(model_name: &str, model_file: Option<&Path>, states_path: &Path) -> Result<()> {
    let ctx = MetalContext::new()?;
    let model = load_model(model_name, model_file, false)?;
    let w = model.w();
    let (fp_pipe, _build_s) = ctx.compile_fp_pipeline(&model.source_text)?;

    let file = File::open(states_path)
        .wrap_err_with(|| format!("opening states file {}", states_path.display()))?;
    let reader = BufReader::new(file);
    let mut flat_words: Vec<u64> = Vec::new();
    let mut n_states = 0usize;

    for (lineno, line) in reader.lines().enumerate() {
        let line =
            line.wrap_err_with(|| format!("reading {}:{}", states_path.display(), lineno + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut count = 0usize;
        for tok in trimmed.split_whitespace() {
            if count >= w {
                bail!(
                    "{}:{}: expected {} words for {}, got more",
                    states_path.display(),
                    lineno + 1,
                    w,
                    model.name
                );
            }
            flat_words.push(
                parse_hex_u64(tok)
                    .wrap_err_with(|| format!("{}:{}", states_path.display(), lineno + 1))?,
            );
            count += 1;
        }
        if count != w {
            bail!(
                "{}:{}: expected {} words for {}, got {}",
                states_path.display(),
                lineno + 1,
                w,
                model.name,
                count
            );
        }
        n_states += 1;
    }

    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    if n_states == 0 {
        out.flush()?;
        return Ok(());
    }

    // Run REAL Metal GPU shader `metal_fp_kernel` over unified shared memory!
    let mut in_buf = ctx.alloc_shared(flat_words.len() * 8)?;
    in_buf
        .as_mut_slice::<u64>(flat_words.len())
        .copy_from_slice(&flat_words);
    let out_buf = ctx.alloc_shared(n_states * 8)?;
    let params = FpParams {
        count: n_states as u64,
    };

    let _gpu_s = ctx.dispatch_1d_sync(fp_pipe.as_ref(), n_states, 256, |enc| unsafe {
        bind_buffer(enc, &in_buf, 0, 0);
        bind_buffer(enc, &out_buf, 0, 1);
        bind_bytes(enc, &params, 2);
    })?;

    let fps = out_buf.as_slice::<u64>(n_states);
    for &h in fps {
        writeln!(out, "{h:016x}")?;
    }
    out.flush()?;
    Ok(())
}

fn run_metal_build(check: &str, models: &[String], workers: usize) -> Result<()> {
    if models.is_empty() {
        return Ok(());
    }
    let include_trace = check == "verdicts";
    let built = prebuild_models_parallel(models, workers, include_trace)?;
    // Pre-translate & cache Metal shaders for checks that exercise the GPU directly.
    // Skip `validation` (so MTL_SHADER_VALIDATION=1 compiles fresh instrumented shaders) and
    // `verdicts` / `corpus` / `holdout-corpus` (mostly tiny CPU-only models; any wide model
    // compiles lazily and caches its binary archive on first wide level).
    if matches!(check, "fingerprint" | "models" | "scale") {
        let ctx = MetalContext::new()?;
        for (name, _dylib_path, hash, src) in &built {
            let pipes = ctx.precompile_model_shader(src, hash)?;
            if matches!(check, "models" | "scale") {
                let loaded = load_model(name, None, false)?;
                let _ = ensure_s3_verified(&ctx, &loaded, &pipes, false)?;
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    color_eyre::install()?;
    let cmd = Cli::parse().cmd;

    match cmd {
        Cmd::MetalSet {
            capacity,
            keys,
            rounds,
            threads,
        } => {
            let ctx = MetalContext::new()?;
            dedup::run_metal_set(&ctx, capacity, &keys, rounds, threads)
        }
        Cmd::MetalFp {
            model,
            model_file,
            states,
        } => run_metal_fp(&model, model_file.as_deref(), &states),
        Cmd::MetalBuild {
            check,
            models,
            workers,
        } => run_metal_build(&check, &models, workers),
        Cmd::MetalBench {
            buf_gb,
            model,
            width,
            threads,
        } => {
            let ctx = MetalContext::new()?;
            let out = if let Some(m) = model {
                let loaded = load_model(&m, None, false)?;
                bench::run_gpu_raw_expand_bench(&ctx, &loaded, width, threads)?
            } else {
                bench::run_microbench(&ctx, buf_gb)?
            };
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Cmd::MetalVerify { model, model_file } => {
            let ctx = MetalContext::new()?;
            let loaded = load_model(&model, model_file.as_deref(), false)?;
            let (pipes, shader_build_s) =
                ctx.compile_model_pipelines(&loaded.source_text, &loaded.source_hash)?;
            let rep = ensure_s3_verified(&ctx, &loaded, &pipes, true)?;
            let mut v = serde_json::to_value(&rep)?;
            v["shader_build_s"] = serde_json::json!(shader_build_s);
            v["branches_total"] = serde_json::json!(pipes.translated.branches.len() * 2);
            println!("{}", serde_json::to_string_pretty(&v)?);
            Ok(())
        }
        Cmd::MetalReplayLevel {
            model,
            model_file,
            level_file,
            iters,
            threads,
            no_ro_filter,
        } => {
            let ctx = MetalContext::new()?;
            let loaded = load_model(&model, model_file.as_deref(), false)?;
            let out = bfs::replay_level_snapshot(
                &ctx,
                &loaded,
                &level_file,
                iters,
                threads,
                !no_ro_filter,
            )?;
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Cmd::GenMetalBfs {
            model,
            model_file,
            threads,
            slots,
            frontier,
            inline,
            skip_liveness: _,
            trace: _,
            no_trace,
            trace_limit,
            no_digests,
            profile,
            strategy,
            gpu_min_width,
            chunk_states,
            cand_cap,
            shadow,
            no_runtime_check,
            force_build_check,
            verify_report,
            save_failing_level,
        } => {
            let ctx = MetalContext::new()?;
            let loaded = load_model(&model, model_file.as_deref(), inline)?;
            let verify_mode = if shadow {
                VerifyMode::Shadow
            } else if no_runtime_check {
                VerifyMode::Off
            } else {
                VerifyMode::Default
            };
            let cfg = BfsConfig {
                strategy,
                threads,
                slots,
                frontier,
                inline,
                digests: !no_digests,
                profile,
                no_trace,
                trace_limit,
                gpu_min_width,
                chunk_states,
                cand_cap,
                verify_mode,
                force_build_check,
                verify_report,
                save_failing_level,
            };
            let out = match bfs::run_bfs(&ctx, &loaded, &cfg) {
                Ok(v) => v,
                Err(e) => {
                    if let Some(stop) = e.downcast_ref::<Stopped>()
                        && let Some(t) = &stop.trace
                    {
                        eprint!("{}", t.text);
                        println!("{}", t.json);
                    }
                    return Err(e);
                }
            };
            println!("{out}");
            if out
                .get("status")
                .and_then(Value::as_str)
                .is_some_and(|s| s != "ok")
            {
                std::process::exit(1);
            }
            Ok(())
        }
    }
}
