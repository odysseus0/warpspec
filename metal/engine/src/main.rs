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

mod bench;
mod bfs;
mod dedup;
mod metal_rt;
mod model_abi;
mod msl_trans;
mod profiler;
mod trace;

use bfs::{BfsConfig, Stopped, Strategy};
use dedup::parse_hex_u64;
use metal_rt::{FpParams, MetalContext, bind_buffer, bind_bytes};
use model_abi::{load_model, prebuild_models_parallel};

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
        /// CPU worker threads
        #[arg(long, default_value_t = 12)]
        threads: usize,
        /// Visited-set slot capacity
        #[arg(long, default_value_t = 1 << 27)]
        slots: u64,
        /// Frontier capacity, in states
        #[arg(long, default_value_t = 1 << 28)]
        frontier: u64,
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
        /// Execution strategy override (for prototypes, bake-off, and expert hints)
        #[arg(long, value_enum, default_value_t = Strategy::Auto)]
        strategy: Strategy,
        /// Minimum BFS level width before offloading expand to GPU
        #[arg(long, default_value_t = 2048)]
        gpu_min_width: usize,
        /// Frontier states per GPU expand chunk
        #[arg(long, default_value_t = 524_288)]
        chunk_states: usize,
        /// Candidate buffer entries per double-buffer slot
        #[arg(long, default_value_t = 16_777_216)]
        cand_cap: usize,
        /// In sort-merge strategy, use GPU 4-bit LSD radix sort instead of parallel CPU radix sort
        #[arg(long)]
        gpu_sort: bool,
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
        #[arg(long, default_value_t = 12)]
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
        #[arg(long, default_value_t = 12)]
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
        /// CPU threads for raw expand / sort comparison
        #[arg(long, default_value_t = 16)]
        threads: usize,
        /// Benchmark custom GPU 4-bit LSD radix sort, parallel CPU sort, and CPU scan vs MLX
        #[arg(long)]
        sort_bench: bool,
    },
}

fn run_metal_fp(model_name: &str, model_file: Option<&Path>, states_path: &Path) -> Result<()> {
    let ctx = MetalContext::new()?;
    let model = load_model(model_name, model_file)?;
    let w = model.w();
    let (pipes, _build_s) = ctx.compile_model_pipelines(&model.source_text, &model.source_hash)?;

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

    let _gpu_s = ctx.dispatch_1d_sync(pipes.fp_pipe.as_ref(), n_states, 256, |enc| unsafe {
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
    let built = prebuild_models_parallel(models, workers)?;
    // Pre-translate & cache Metal shaders (skip shader binary archive compilation under validation check
    // so validation check compiles fresh shaders cleanly under MTL_SHADER_VALIDATION=1)
    if check != "validation" {
        let ctx = MetalContext::new()?;
        for (_name, _path, hash, src) in &built {
            ctx.precompile_model_shader(src, hash)?;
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
            sort_bench,
        } => {
            let ctx = MetalContext::new()?;
            let out = if sort_bench {
                bench::run_sort_scan_bench(&ctx, threads)?
            } else if let Some(m) = model {
                let loaded = load_model(&m, None)?;
                bench::run_gpu_raw_expand_bench(&ctx, &loaded, width, threads)?
            } else {
                bench::run_microbench(&ctx, buf_gb)?
            };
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
            gpu_sort,
        } => {
            let ctx = MetalContext::new()?;
            let loaded = load_model(&model, model_file.as_deref())?;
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
                gpu_sort,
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
