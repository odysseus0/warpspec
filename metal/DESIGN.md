# Warpspec Metal Backend Design (`metal/DESIGN.md`)

**Target machine:** Apple M4 Max (`Mac16,5`), 16 CPU cores (12 Performance + 4 Efficiency), 40-core GPU (Apple7/8/9, Metal 3 & 4), 128 GiB unified memory (`hasUnifiedMemory = true`, `maxBufferLength = 86.59 GB`, `recommendedMaxWorkingSetSize = 115.4 GB`), `hw.cachelinesize = 128 B`, `hw.pagesize = 16 KiB`, macOS 27.2.1, AC power, zero thermal throttling (`pmset -g therm`).

**Reproducibility:** All Step 1 measurements and Step 2 bake-off prototypes (Designs A, A+, B, C-CPU, C-MLX, and CPU baseline) are preserved verbatim at commit `6880ac0`. The finished Phase 1 engine streamlines down to the single winning visited-set representation and at most two deduplication paths (per `metal/TASK.md`).

---

## 1. Language-Neutral Engine Interface

Nothing in `metal/engine/` (or `metal/accept/`, `metal/refs/`) depends on TLA+ or TLC. The engine consumes any generated `no_std` Rust state machine file (from `model/gen/<M>.rs`, `metal/refs/models/<M>.rs`, or an external `--model-file <PATH>` emitted by a future Veil / Lean frontend) behind a stable, split-build C-ABI (`WarpspecModelV1`, `metal/engine/src/model_abi.rs`) and a restricted Rust expression subset translated to Metal Shading Language 3.1 (`metal/engine/src/msl_trans.rs`).

### 1.1 Model Source Contract (Frontend -> Engine)

A frontend emits one standalone Rust source file defining:

- `pub const W: usize`: packed state width in `u64` words (`pub type State = [u64; W]`).
- `pub const SLOTS: usize`, `pub const MASK_WORDS: usize`: unrolled action count and enabled-bitmask width.
- `pub const CHECK_DEADLOCK: bool`, `pub const LIVE_ON: bool`, `pub const INIT_GENERATED: u64`.
- `pub const INIT: &[State]`: initial states.
- `pub const INVARIANT_NAMES: &[&str]`, `pub const INV_EVAL_ERROR: u32`, `pub const INV_OVERFLOW: u32`.
- `pub const VAR_NAMES: &[&str]`, `pub const SLOT_NAMES: &[&str]`.
- `pub struct Params;` and `pub trait Sink { fn generated(&mut self); fn emit(&mut self, s: &State); fn overflow(&mut self); }`.
- Pure functions over `State`:
  - `pub fn load(p: *const u64) -> State` / `pub fn store(p: *mut u64, s: &State)`
  - `pub fn fingerprint(s: &State) -> u64` (never returns `0`; `0` is reserved as the empty sentinel)
  - `pub fn invariants_hold(s: &State, p: &Params) -> u32` (`0` = holds; lowest nonzero failure code wins per level)
  - `pub fn enabled(s: &State, p: &Params) -> [u64; MASK_WORDS]`
  - `pub fn successors(s: &State, p: &Params, sink: &mut impl Sink) -> u32` (one emit site per enabled slot, including optional family-loop cursors and multiplicity counts)
- Optional `pub mod trace` (host-only, never seen by GPU): `Visit`, `var`, `fmt_var`, `fmt_state`, `successors` for counterexample replay.

### 1.2 Split-Build Binary Interface (`WarpspecModelV1`)

To keep engine rebuilds out of the inner loop (cutting Phase 0's 81.4% monolithic build overhead to < 30%), each model is compiled **once** via bare `rustc --edition=2024 --crate-type=cdylib -C opt-level=3` into a content-addressed cache (`_scratch/metal-cache/models/<sha256>/libmodel.dylib`), keyed solely on the model source, `metal/accept/digest.rs`, `rustc -vV`, and `ABI_VERSION`. Rebuilding `warpspec-metal` never recompiles any model.

The dylib exports `extern "C" fn warpspec_model_v1() -> *const WarpspecModelV1`, exposing batch operations:

| Field / Entry Point | Signature / Role |
|---|---|
| Metadata & Init | `abi_version`, `w`, `slots`, `mask_words`, `check_deadlock`, `init_generated`, `init_len`, `init_ptr`, `inv_names`, `var_names`, `slot_names` |
| `fingerprint_batch` | `(states: *const u64, count: usize, out_fps: *mut u64)` |
| `invariants_batch` | `(states: *const u64, count: usize, out_codes: *mut u32)` |
| `expand_batch_flat` | `(states, count, inline, out_fps, out_states, out_cap, stats)` — zero-callback flat batch expansion on CPU |
| `expand_batch_cb` | `(states, count, inline, cb_ctx, emit_cb, stats)` — unbounded fallback when one state emits `> out_cap` successors |
| `digest_words` | `(depth, words, len_words, threads, out: *mut [u64; 4])` — delegates directly to frozen `metal/accept/digest.rs` |
| Trace hooks | `traced_successors`, `visit_var`, `fmt_var`, `fmt_state` — host-only counterexample reconstruction |

On the GPU side, `msl_trans.rs` translates the generated Rust subset (`u64`/`u32`/`i64`/`i32`/`bool`, fixed arrays, wrapping arithmetic, shifts, `count_ones`, `trailing_zeros`, branches, bounded/family loops, helper functions including SYMMETRY canonicalizers) into MSL 3.1, cached by `sha256(MSL_TRANSLATOR_VERSION, model_src)` alongside a device-keyed `MTLBinaryArchive` (`_scratch/metal-cache/shaders/<sha256>/`).

### 1.3 User & Adapter CLI Contract

- Default command needs no sizing or device flags: `gen-metal-bfs --model M` (or `--model-file PATH`) automatically picks CPU vs. GPU per level and grows the visited table and frontier at the level barrier up to available RAM.
- Progressive disclosure layers:
  1. `--profile`: per-level TSV rows (`depth`, `path`, `width`, `gen_all`, `gen_in`, `drop_filt`, `drop_bdup`, `drop_tdup`, `added`, `dup_pct`, `expand_ms`, `handover_ms`, `dedup_ms`, `launch_wait_ms`, `digest_ms`, `total_ms`) plus matching `os_signpost` intervals (`com.warpspec.metal`) and memory-growth warnings.
  2. Expert / test overrides: `--slots N` (fixed table cap), `--frontier N` (fixed frontier cap), `--strategy auto|cpu|gpu-filter-cpu|gpu-cpu`, `--gpu-min-width N`, `--threads N`. Any override that overrules automatic selection is explicitly flagged in `--profile` stderr output.
  3. Frontend interface: `--model-file PATH` and `WarpspecModelV1`.

---

## 2. Adopt-Before-Building Verdicts

Every tooling lead listed in `metal/TASK.md` was evaluated before or during Phase 1:

| Component / Lead | What Was Found | Verdict | Reason & Evidence |
|---|---|---|---|
| **Metal Rust bindings** (`objc2-metal` vs `metal-rs` vs `wgpu`) | `objc2-metal` 0.3.2 + `objc2-foundation` 0.3.2 are the actively maintained successors to deprecated `metal-rs`; `wgpu` abstracts away `StorageModeShared` raw zero-copy host pointers and Metal binary archives. | **Adopted `objc2-metal` 0.3.2** | Direct zero-copy `MTLBuffer.contents()` access for shared 64-bit atomic tables (`AtomicU64`), `MTLBinaryArchive`, `GPUStartTime/GPUEndTime`, and clean `MTL_DEBUG_LAYER`/`MTL_SHADER_VALIDATION` support. |
| **Rust-to-MSL compilation** (`rust-gpu` + `naga` / `SPIRV-Cross` vs `syn` translator) | `rust-gpu` (`rustc_codegen_spirv`) pins a specific nightly toolchain, compiles each model through full Cargo/rustc/SPIR-V/naga pipelines, and has friction with 64-bit buffer indexing and `u128`/`i128` lowering in MSL. Offline `xcrun metal` is also missing on this Mac (`metal/MACHINE.md`). | **Built `syn` 2 AST -> MSL 3.1 translator (`msl_trans.rs`)** | Generated models stick to a narrow `no_std` subset; `syn` 2 parses and emits MSL 3.1 in < 5 ms with zero toolchain pinning, direct 64-bit `device` buffer indexing, and bit-for-bit parity verified on 20,480/20,480 `metal-fp` states and all 4 score-set models. |
| **GPU Pipeline Cache** (`MTLBinaryArchive`) | Metal runtime shader compilation (`newLibraryWithSource`) takes 140–300 ms cold; `MTLBinaryArchive` serializes compiled AGX machine code to disk. | **Adopted `MTLBinaryArchive`** | Measured warm shader load on score-set models: **1.3–3.5 ms** (50–100× faster than cold compile). Automatically bypassed when `MTL_SHADER_VALIDATION=1` or `MTL_DEBUG_LAYER=1` so shader validation always instruments cleanly. |
| **Profiling** (`os_signpost`, `xctrace`, `GPUStartTime/GPUEndTime`, `MTLCounterSampleBuffer`) | `<os/signpost.h>` works natively via a 55-line C shim (`signpost.c`); `xctrace` is installed at `/usr/bin/xctrace`; `MTLCommandBuffer.GPUStartTime/GPUEndTime` gives exact per-dispatch GPU hardware durations without counter-buffer attachment boilerplate. | **Adopted `os_signpost` + `GPUStartTime/GPUEndTime` (+ `xctrace` for Phase 2)** | Zero overhead when `--profile` is off; lines up directly with Metal System Trace and CPU Counters in Instruments. `MTLCounterSampleBuffer` deferred to Phase 2 only if sub-command-buffer pass attribution is needed. |
| **GPU Sort** (**MLX `sort.h`** vs **MPS** vs custom 4-bit LSD radix sort) | **MPS / MPSGraph** lacks a public 64-bit `(u64, u32)` key-value radix sort API. **Apple MLX 0.29.3** (MIT license, installed locally) provides a CUB-derived multi-block merge sort in `mlx/backend/metal/kernels/sort.h` (`sort_mbsort_uint64_uint32_bn256_tn4`, `BLOCK_THREADS=256, N_PER_THREAD=4`), natively sorting `(uint64_t, uint32_t)` pairs inside a single command buffer. | **Adopted MLX `sort.h` for Design C bake-off; retired Design C after bake-off** | Benchmarked head-to-head on this M4 Max (Table 2.1 below): MLX's merge sort beats our custom 4-bit LSD radix sort by **1.21× to 16.2×** across 64K–16M pairs (**771–884 Mkeys/s** vs 636 Mkeys/s), reproducing Python `mx.argsort` throughput natively with zero `libmlx.dylib` dependency. Even with MLX's tuned sort, Design C lost the BFS bake-off by 8.6×–20.4× to Design A+. |
| **GPU Scan** (**MLX `scan.h`** vs unified-memory CPU scan) | Inspected MLX 0.29.3 `mlx/backend/metal/kernels/scan.h`: `contiguous_scan` launches a **single threadgroup** sequentially over a 1D axis (`gid.y/gid.z` are batch dims). | **Rejected MLX `scan.h`; use 1-thread CPU scan on shared memory** | Benchmarked head-to-head (Table 2.2 below): MLX `mx.cumsum` peaks at 22.8 GB/s and pays ~126 µs launch latency. A 1-thread CPU scan over unified memory runs at 31–34 GB/s with zero launch latency — **126× faster** at 4K (`1.1 µs` vs `126 µs`), **9.3× faster** at 64K (`15.5 µs` vs `142 µs`), and **1.44× faster** even at 16M (`4.09 ms` vs `5.88 ms`). |
| **GPU Partition** (Design B) | Neither MPS nor MLX provides a fused state-expansion + radix-partition kernel (unfused partitioning would double candidate traffic for multi-word states). | **Built custom fused count/scatter for Design B bake-off; retired after bake-off** | Required to test Design B fairly in Step 2; Design B lost to Design A+ by 1.32×–2.70× across all models, so partition kernels are removed from the finished Phase 1 engine. |
| **GPUexplore 3.0 Hashing** (Wijs et al.: Cleary / Cuckoo / GPU tree DB) | Designed to compress states into discrete GPU VRAM using 32-bit atomic CAS (e.g., 32-bit Cleary-compressed tree roots and cuckoo displacement). | **Evaluated & rejected for Phase 1** | At 2.13B distinct states (`ewd998p5_n4`), a 32-bit slot table has only 1 remainder bit — incapable of holding exact 64-bit fingerprints. Apple Silicon gives 128 GiB unified RAM and native CPU 64-bit CAS, eliminating VRAM pressure and 32-bit-CAS constraints. Compact 40-bit quotienting (`model/cset.rs`) remains a Phase 2 bandwidth-reduction candidate. |
| **Mutation Testing** (`cargo-mutants` vs targeted harness) | `cargo-mutants` is not installed locally and blindly mutates Rust expressions without targeting MSL shaders, GPU/CPU synchronization handovers, or 32-vs-64-bit key comparisons. | **Targeted site-by-site mutation harness (`metal/MUTANTS.tsv`)** | Explicitly enumerates every atomic, handover/wait/reset, buffer index/capacity check, and key/fp comparison across both Rust and MSL, running `metal/accept/run inner` 3× per mutant. |
| **Model Checking & PBT** (`loom`, `proptest`) | `proptest` is superseded for set testing by the frozen `accept-v1` seeded colliding-limb MBT (`metal-set`). `loom` is required only when insert takes > 1 atomic step per key (`TASK.md`). | **Evaluated; `loom` skipped (single-step 64-bit CAS)** | `SharedFpTable::insert` commits each key with a single 64-bit `compare_exchange(0, fp, Relaxed, Relaxed)`; correctness of the concurrent read-only GPU filter is proved in Section 5.2. |
| **Engine PGO** | `llvm-profdata` + `-C profile-generate`/`-C profile-use` on `warpspec-metal`. | **Deferred to Phase 2** | Noted as a Phase 2 tuning candidate once structural optimization is underway. |

### 2.1 Empirical Evaluation: MLX Sort vs. Custom GPU Radix Sort vs. Parallel CPU Sort

Random `(uint64_t key, uint32_t idx)` pairs, median of 5 warm runs on M4 Max (16 CPU threads / 40 GPU cores):

| N (pairs) | MLX Python `mx.argsort` | Adopted MLX `sort.h` in Rust (wall / HW) | Custom GPU 4-bit LSD Radix (wall / HW) | Parallel CPU 16t (MSD+pdq) | Speedup: Adopted MLX vs Custom Radix |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 0.44 ms (150 M/s) | **0.41 ms** / 0.27 ms (**161 M/s**) | 6.60 ms / 2.82 ms (9.9 M/s) | **0.25 ms (262 M/s)** | **16.2×** |
| 1,048,576 | 1.07 ms (978 M/s) | **2.56 ms** / 2.35 ms (**410 M/s**) | 6.31 ms / 2.25 ms (166 M/s) | 2.23 ms (470 M/s) | **2.46×** |
| 4,194,304 | 4.28 ms (981 M/s) | **4.75 ms** / 4.53 ms (**884 M/s**) | 9.67 ms / 5.56 ms (434 M/s) | 8.95 ms (468 M/s) | **2.04×** |
| 16,777,216 | 21.92 ms (765 M/s) | **21.77 ms** / 21.55 ms (**771 M/s**) | 26.38 ms / 20.24 ms (636 M/s) | 38.33 ms (438 M/s) | **1.21×** |

Our custom 4-bit LSD radix sort paid 16 host-synchronized rounds (32 launches + 16 CPU scans = ~4–6 ms overhead) plus 16-bin scattered writes, whereas MLX's multi-block merge sort encodes all passes (`mb_block_sort` + `log2(n_blocks)` rounds of `mb_block_partition` + `mb_block_merge`) in a **single `MTLCommandBuffer`** with coalesced tile merges and zero CPU index initialization.

### 2.2 Empirical Evaluation: MLX Scan (`scan.h`) vs. CPU Unified-Memory Scan

Exclusive prefix sum over contiguous `uint32_t` array, median of 5–7 warm runs:

| N (`uint32`) | MLX `mx.cumsum` (GPU, 1 TG) | CPU 1-thread scan (shared mem) | Speedup (CPU vs MLX) |
|---:|---:|---:|---:|
| 4,096 | 0.126 ms (0.3 GB/s) | **0.0011 ms (29.1 GB/s)** | **112×** |
| 65,536 | 0.142 ms (3.7 GB/s) | **0.0155 ms (33.7 GB/s)** | **9.1×** |
| 1,048,576 | 0.425 ms (19.7 GB/s) | **0.2465 ms (34.0 GB/s)** | **1.72×** |
| 16,777,216 | 5.881 ms (22.8 GB/s) | **4.0944 ms (32.8 GB/s)** | **1.44×** |

---

## 3. Step 1 Machine Measurements (Apple M4 Max)

### 3.1 GPU Launch Cost & Memory Bus Ceiling

| Metric | Measured Value | Notes |
|---|---:|---|
| Sync GPU launch (`util_noop_kernel`, 200 reps) | **128–141 µs** median (367–394 µs p95) | Bounds minimum worthwhile GPU level width |
| Pipelined GPU launch (100 queued CBs) | **23.4–27.0 µs** avg | Relevant for chunked execution within a wide level |
| GPU sequential read bandwidth (4 GiB / 16 GiB) | **488.4 / 499.7 GB/s** | ~91.5% of M4 Max 546 GB/s LPDDR5X peak |
| CPU sequential read bandwidth (12t / 16t, 16 GiB) | **183.8 / 279.8 GB/s** | 4 E-cores contribute an extra fabric port (+96 GB/s) |
| **Table lookup bus ceiling (`500 GB/s / 128 B` cache line)** | **3,906 Mlookups/s** (3.91 B/s) | Hard ceiling for uncached DRAM random probes (`hw.cachelinesize = 128 B`) |

### 3.2 Random 8-Byte Reads & Writes on Multi-GB Shared Buffers (4 GiB & 16 GiB)

64M random 8-byte operations (67.1M on GPU) over the same `MTLStorageModeShared` buffer:

| Executor | Prefetch | 4 GiB Read (Mops/s) | 4 GiB Write (Mops/s) | 16 GiB Read (Mops/s) | 16 GiB Write (Mops/s) | % of 3.91 B/s Bus Ceiling (16 GiB Read) |
|---|:---:|---:|---:|---:|---:|---:|
| CPU 1 thread | No (dep) | 8.4 | 213.5 | 7.1 | 215.4 | 0.2% (141 ns DRAM latency) |
| CPU 1 thread | Yes (PF=24) | 250.2 | 215.5 | 211.7 | 277.1 | 5.4% |
| CPU 12 threads (12P) | No (dep) | 96.3 | 1,659.8 | 79.6 | 1,575.2 | 2.0% |
| CPU 12 threads (12P) | Yes (PF=24) | **1,998.5** | **1,688.5** | 1,585.2 | **1,630.6** | 40.6% |
| CPU 16 threads (12P+4E) | No (dep) | 116.5 | 1,676.9 | 101.2 | 1,454.7 | 2.6% |
| CPU 16 threads (12P+4E) | Yes (PF=24) | 1,921.1 | 1,654.8 | **1,846.2** | 1,558.1 | **47.3%** (84% of CPU seq BW!) |
| **Metal GPU (40 cores)** | Hardware multithreading | **2,507.0** | **2,500.4** | **2,353.2** | **2,355.7** | **60.2%** (27% faster than 16 CPU cores!) |

**Key findings:**
1. **ARM64 software prefetching (`prfm pldl1keep`, depth 24) multiplies CPU random-lookup throughput by 18–20×** (101 -> 1,846 Mops/s on 16 GiB), pushing the CPU cores to **84% of their 280 GB/s sequential bandwidth** (`1,846 M × 128 B = 236 GB/s`).
2. **P-cores vs. E-cores:** Under static equal work partitioning (`ops_per_t = total / threads`), 16 threads is slightly slower than 12 P-cores on 4 GiB reads (`1,921` vs `1,999 Mops/s`) and 16 GiB writes (`1,558` vs `1,631 Mops/s`) because the 4 E-cores lag on their equal slice. Under **dynamic chunk work-stealing** (verified on `lm_n4c5`: `12.78 s` on 16t vs `13.69 s` on 12t), 16 threads is **7.2% faster** because the 4 E-cores pull chunks asynchronously and add their fabric memory port without pacing the P-cores.
3. **The GPU beats the CPU on random 8-byte probes too** (`2,353` vs `1,846 Mops/s`, +27%), even with pointer-chasing latency dependencies, because 40 GPU cores hide DRAM latency with thousands of concurrent threads and access the full 500 GB/s bus.

### 3.3 Raw GPU vs. CPU Expand + Fingerprint Rate (No Deduplication)

Measured on real BFS frontiers (`>= 1M` states) across all four score-set models (`parity_exact = true` on `gen_all`, `gen_in`, and `fp_xor` for all 4):

| Score-Set Model | W | SYM | Frontier States | CPU 16t (Mgen/s) | GPU 40c Wall (Mgen/s) | GPU 40c HW (Mgen/s) | GPU Speedup | Implied Raw GPU Expand Time |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| `ewd998p5_n4` (23.8B gen) | 1 | No | 1,133,661 | 2,278 | **7,396** | 9,303 | **3.25×** | **3.22 s** |
| `lm_n4c5` (4.00B gen) | 6 | No | 1,519,775 | 477 | **4,520** | 4,909 | **9.48×** | **0.89 s** |
| `pc_r3` (25.8B gen) | 5 | No | 1,737,456 | 1,057 | **11,553** | 12,533 | **10.93×** | **2.23 s** |
| `kvs_large` (13.4B gen) | 1 | Yes | 1,852,099 | 80.5 | **498.0** | 499.5 | **6.18×** | **26.9 s** |

**What these bounds say immediately:**
- On `ewd998p5_n4`, `lm_n4c5`, and `pc_r3`, **raw GPU expand+fp (4.5–11.6 B/s) is 2×–5× faster than the 2.35 B/s DRAM random-probe ceiling**. Any design that sends every generated candidate to CPU DRAM will be completely dedup-bound.
- On `kvs_large`, SYMMETRY canonicalization makes expand+fp **arithmetic-bound** (`498 Mgen/s` on GPU -> `26.9 s` floor vs `150.3 s` on CPU). Any design that expands states twice (like a naive 2-pass count+scatter partition) immediately pays `2 × 26.9 s = 54 s`!

### 3.4 CPU Path Time Split & Level Width / Duplicate Distribution (Two Score-Set Models)

Measured with `--strategy cpu --threads 16 --no-digests --profile` (split-dylib + ARM64 prefetched `SharedFpTable`):

| Model | Upstream CPU 16t | Split Prefetched CPU 16t | Expand + FP | Dedup (CAS + Inv) | Frontier Handover | Overall Dup % | Width Range (min / median / max) |
|---|---:|---:|---:|---:|---:|---:|---|
| `lm_n4c5` (depth 65, 561.7M dist, 4.00B gen, 8 GiB table) | 20.88 s | **12.78 s** (12t: 13.69 s) | **6.04 s (48.3%)** | **5.79 s (46.3%)** | **0.67 s (5.4%)** | **82.7%** (of `gen_in`) | 1 / 4.3M / 34.1M (11 levels < 16K) |
| `pc_r3` (depth 41, 1.36B dist, 25.8B gen, 16 GiB table) | 77.11 s | **42.14 s** | **19.19 s (46.0%)** | **20.73 s (49.7%)** | **1.78 s (4.3%)** | **94.7%** | 1 / 10.2M / 148.3M (10 levels < 16K) |
| *(Ref)* `kvs_medium` (depth 22, 17.2M dist, 365.6M gen, SYM) | 0.67 s | 0.41 s | 0.15 s (38.0%) | 0.24 s (60.0%) | 0.008 s (2.0%) | **95.3%** | 1 / 143K / 3.86M (8 levels < 16K) |
| *(Ref)* `ewd998p5_n4` (depth 136, 2.13B dist, 23.8B gen, 24 GB table) | 74.78 s | — | — | — | — | **89.5%** (of `gen_in`) | 90 / 4.9M / 95.9M (6 levels < 16K) |

**Notable observation from per-level rows:**
- On both `lm_n4c5` (depths 7–11) and `pc_r3` (depths 6–11), ~300–450 ms of initial `dedup_ms` is demand-paging (first-touch page faults on the lazy 8–16 GiB `SharedFpTable`). Once faulted in, `pc_r3` achieves **1,245 Mlookups/s** on 16 CPU cores (67% of the 1,846 Mops/s microbenchmark ceiling, including 1.36B CAS writes and invariant checks).
- **82.7% to 95.3% of all generated states are duplicates**, peaking at > 98% in the second half of every search. Dropping duplicates before writing multi-word states (`W = 5–6` -> 48–56 bytes/candidate) and before CPU CAS is the single highest-leverage opportunity.

---

## 4. Step 2 Bake-Off: Four Structurally Different Designs

Every prototype was verified to pass exact totals **and** all 34 per-level digests on `pc_a4` (`21,180,165 / 299,056,063 / 34`), then timed across both inner models (`pc_a4`, `lm_c10`, `kvs_medium`) and full multi-GB score-set models (`lm_n4c5`, `pc_r3`, `kvs_large`, plus `ewd998p5_n4` on the winner) with 16 CPU threads (`--no-digests --profile`).

### 4.1 Inner Models (Warm 2nd Run, 16 Threads)

| Model | Prefetched CPU | Design A (`gpu-cpu`) | **Design A+ (`gpu-filter-cpu`)** | Design B (`radix-part`) | Design C-CPU (`sort-merge`) | Design C-MLX (`sort-merge --gpu-sort`) |
|---|---:|---:|---:|---:|---:|---:|
| **`pc_a4`** (21.2M dist, 299M gen, W=4) | 0.514 s (0.453 bfs) | 0.435 s (0.373 bfs) | **0.306 s (0.242 bfs)** | 0.384 s (0.320 bfs) | 2.806 s (2.733 bfs) | 2.160 s (2.083 bfs) |
| **`kvs_medium`** (17.2M dist, 366M gen, SYM) | 0.444 s (0.386 bfs) | 0.419 s (0.358 bfs) | **0.227 s (0.162 bfs)** | 0.355 s (0.297 bfs) | 3.053 s (2.991 bfs) | 2.592 s (2.527 bfs) |
| **`lm_c10`** (6.86M dist, 25.2M gen, depth 89) | **0.143 s (0.087 bfs)** | 0.163 s (0.105 bfs) | 0.164 s (0.106 bfs)* | 0.175 s (0.117 bfs) | 0.958 s (0.898 bfs) | 0.905 s (0.842 bfs) |

*\*With `gpu_min_width = 2048`, `lm_c10` dispatched ~70 narrow levels to the GPU (`wait = 49.1 ms`). Raising `gpu_min_width` to the measured crossover `16,384` cuts `lm_c10` GPU BFS time from `0.144 s` -> `0.100 s` while keeping `ewd998_n3` at `0.032 s`.*

### 4.2 Full Multi-GB Score-Set Models (8–24 GB Tables, 16 Threads)

| Model (Table Size) | Upstream CPU 16t | Prefetched CPU 16t | Design A (`gpu-cpu`) | **Design A+ (`gpu-filter-cpu`)** | Design B (`radix-part`) | Design C-MLX (`sort-merge`) | A+ GPU Filter Drop % | A+ vs Upstream CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`lm_n4c5`** (8 GiB, 4.00B gen, W=6) | 20.88 s | 12.39 s | 8.30 s | **6.98 s** (6.82 bfs) | 11.42 s | 142.13 s | 48.0% (`1.56B`) | **2.99×** |
| **`pc_r3`** (16 GiB, 25.8B gen, W=5) | 77.11 s | 42.14 s | 34.54 s | **12.63 s** (12.34 bfs) | 34.13 s | — (>20× slower) | **88.6%** (`22.87B`) | **6.11×** |
| **`kvs_large`** (8 GiB, 13.4B gen, SYM) | 150.29 s | ~150 s | 28.17 s | **27.85 s** (27.72 bfs) | 64.00 s | — | **90.9%** (`12.17B`) | **5.40×** |
| **`ewd998p5_n4`** (24 GB, 23.8B gen, W=1) | 74.78 s | — | — | **17.20 s** (16.97 bfs) | — | — | **71.4%** (`14.43B`) | **4.35×** |

### 4.3 Where the Time Went & Comparison to the 3.91 B/s Cache-Line Bus Ceiling

| Model & Design | GPU `expand` | `launch_wait` | CPU `dedup` | `handover` | Effective Lookup Rate | % of 3.91 B/s Bus Ceiling |
|---|---:|---:|---:|---:|---:|---:|
| `lm_n4c5` — Design A+ (`6.82 s`) | 3.35 s | 0.63 s | 5.43 s | 0.61 s | 969 M/s (GPU filter) / 310 M/s (CPU CAS) | 24.8% (W=6 state copy + CAS heavy) |
| `lm_n4c5` — Design B (`11.26 s`) | 3.58 s | 5.11 s | 5.38 s | 0.61 s | 603 M/s (CPU part table) | 15.4% (2-pass expand + 364 GB cand traffic) |
| `lm_n4c5` — Design C-MLX (`141.98 s`) | 9.38 s | 10.60 s | 129.71 s | 1.65 s | 25 M/s (LSM merge over 65 levels) | 0.6% (rereads multi-GB sorted runs) |
| **`pc_r3` — Design A+ (`12.34 s`)** | **6.64 s** | **2.11 s** | **8.01 s** | **1.85 s** | **3,884 M/s (GPU RO probe!)** | **99.4% of bus ceiling** (SLC hits on hot dups!) |
| `pc_r3` — Design B (`33.81 s`) | 7.97 s | 12.00 s | 19.53 s | 1.88 s | 1,321 M/s (CPU part table) | 33.8% (2.48 TB unfiltered cand traffic!) |
| `kvs_large` — Design A+ (`27.72 s`) | **26.52 s** | 24.71 s | **2.77 s** | 0.19 s | 505 M/s (arithmetic-bound SYMMETRY) | 97% of 26.9 s raw GPU arithmetic ceiling! |
| `ewd998p5_n4` — Design A+ (`16.97 s`) | **10.57 s** | 1.62 s | **14.93 s** | 0.31 s | **1,913 M/s (GPU RO probe on 24 GB)** | **49.0% of bus ceiling** (overlapped with CPU!) |

### 4.4 Why the Prior Was Overturned: Design A+ Beats Design B and Design C

The initial prior expected **Design B (Radix-Partitioned Table)** to win on large models by landing lookups in cache. The measurements overturned that prior for three concrete reasons:

1. **Candidate materialization kills unfiltered partitioning on multi-word, high-duplicate models.** On `pc_r3` (`W = 5`, 48 bytes per `(fp, state)`), materializing all 25.8B candidates writes 1,238 GB and reads 1,238 GB (**2.48 TB** = 5.0 s at peak 500 GB/s bus bandwidth before dedup even runs), and a 2-pass count+scatter also doubles arithmetic on compute-heavy `kvs_large` (`26.5 s -> 52.7 s`). By contrast, Design A+'s read-only GPU filter drops **88.6% (`pc_r3`) to 90.9% (`kvs_large`)** of candidates *in registers* after a single 8-byte table probe, shrinking candidate materialization by **9–11×**!
2. **GPU read-only probes beat CPU probes and exploit the 48 MiB SLC.** Step 1 already showed GPU random 8-byte reads beat 16 CPU cores (`2,353` vs `1,846 Mops/s`). On real BFS frontiers (`pc_r3`), neighboring states produce overlapping hot duplicates that hit the M4 Max's 48 MiB SLC, letting the GPU probe **3.88 BILLION candidates/s** (99.4% of the uncached bus ceiling!).
3. **True double-buffered GPU/CPU overlap hides almost all expand or dedup latency.** On `lm_n4c5`, `pc_r3`, and `ewd998p5_n4`, GPU expand+filter (`3.35 s`, `6.64 s`, `10.57 s`) runs concurrently with CPU prefetched CAS (`5.43 s`, `8.01 s`, `14.93 s`), cutting total BFS time close to `max(GPU, CPU) + handover` instead of `GPU + CPU`.
4. **Design C (Sort-and-Merge)** lost by **8.6×–15.6×** even on shallow models (`kvs_medium` depth 22, `pc_a4` depth 34) and **20.4×** on deep `lm_n4c5` (depth 65), even after adopting Apple MLX's 771–884 Mkeys/s GPU merge sort. Probing and compacting multi-GB sorted LSM runs across dozens of BFS levels cannot compete with `O(1)` in-RAM filtered hashing when the visited set fits in Apple Silicon's 128 GiB unified memory.

---

## 5. Chosen Architecture (Phase 1 First Correct Backend)

### 5.1 Single Visited Set + Two Adaptive Per-Level Paths

- **One visited-set form:** `SharedFpTable` — a `MTLStorageModeShared` open-addressed 64-bit fingerprint table (`0` = empty sentinel, 128-bit Lemire fast-range indexing `((fp >> 32) * cap) >> 32`, full 64-bit indexing everywhere for buffers > 4 GB).
- **Path 1 (Thin levels, `width < 16,384`):** 16-thread dynamic-stealing CPU expansion (`expand_batch_flat` + `expand_batch_cb` fallback) and ARM64-prefetched (`prfm pldl1keep`, depth 24) 64-bit CAS directly into `SharedFpTable`. Zero GPU launch latency.
- **Path 2 (Wide levels, `width >= 16,384`):** **Design A+ (`gpu-filter-cpu`)**:
  - Double-buffered shared candidate slots `(cand_fps, cand_states, cand_len, tg_stats)`.
  - GPU `metal_expand_emit_kernel` expands frontier chunk `i+1`, computes exact 64-bit fingerprints, performs lock-free read-only probe `ro_table_contains(visited_table, table_cap, fp)` to drop already-visited duplicates, and coalesces surviving writes with SIMD-group atomic reservation (`ws_simd_reserve`).
  - Concurrently, 16 CPU threads deduplicate surviving candidates from chunk `i` into `SharedFpTable` using ARM64-prefetched 64-bit CAS, evaluate `invariants_hold` on new states (maintaining lowest-code `first_failure` precedence), and append new states to per-worker frontier segments.
  - Adaptive chunk-span halving handles candidate-buffer spikes cleanly without ever dropping a state (falling back to CPU `expand_batch_cb` if a single state emits `> cand_cap` successors).
- **Automatic memory sizing:** The engine derives default `slots_cap` (`recommendedMaxWorkingSetSize / 2 / 8`) and `frontier_cap` (`recommendedMaxWorkingSetSize / 4 / (W * 8)`) from unified RAM when `--slots` / `--frontier` are omitted; explicit `--slots` / `--frontier` flags act as hard upper caps (validated upfront against `maxBufferLength`, enforcing named `table full` / `frontier full` errors). Both `SharedFpTable` (starting at `min(slots_cap, 4M)` = 32 MiB, SLC-sized, growing `4×` via parallel rehash at level barriers up to `slots_cap` whenever projected load > 70%) and frontier buffers (starting at `min(frontier_cap, 262K)`, growing on demand up to `frontier_cap`) use the exact same level-barrier growth path, emitting growth warnings under `--profile` when auto-sizing approaches RAM limits.
- **Unified `metal-set` deduplication test:** `metal-set` executes the exact same two-stage deduplication pipeline (GPU `ro_table_contains` filter kernel sharing the single-source `RO_FILTER_MSL` + multi-threaded CPU `SharedFpTable::insert` 64-bit CAS) so colliding-limb MBT tests both halves of the backend's deduplication directly.

### 5.2 Correctness & Memory-Ordering Proof (Concurrent GPU RO Filter + CPU 64-bit CAS)

During a wide BFS level, GPU chunk `i+1` executes non-atomic 64-bit reads (`uint64_t cur = table[i]`) from `SharedFpTable` concurrently with CPU chunk `i` executing `AtomicU64::compare_exchange(0, fp, Relaxed, Relaxed)` on the same `MTLStorageModeShared` buffer. Why is this 100% exact (zero lost states, zero duplicate states)?

1. **Monotonic single-write slots:** Every slot starts at `0` and transitions `0 -> final_fp` (nonzero) **at most once** for the entire lifetime of the table; keys are never deleted or overwritten.
2. **Single-copy atomicity on Apple Silicon:** All table slots are 8-byte aligned `uint64_t`s in unified memory; both Apple ARM64 CPUs and Apple Silicon GPUs perform aligned 64-bit loads/stores without tearing across 32-bit halves. Therefore a GPU read of slot `i` observes either `0` (before the CPU write is coherent) or the exact final 64-bit `final_fp` (never a torn or hybrid key).
3. **One-sided staleness guarantee ("only false negatives, never false positives"):**
   - If the GPU reads `cur == fp` (exact full 64-bit match), then `fp` has genuinely been committed to `SharedFpTable` (either in an earlier level or earlier in this level), so dropping `fp` is **sound**.
   - If the GPU observes a stale `0` (because the CPU's write in chunk `i` has not yet become visible to the GPU cache) or hits `MAX_PROBE_RO`, `ro_table_contains` returns `false`, passing `fp` as a **survivor** to the exact CPU 64-bit CAS stage, which definitively resolves duplicates.
4. **No multi-step atomic protocol:** Each key insertion on the CPU is a **single** 64-bit `compare_exchange(0, fp, Relaxed, Relaxed)` into the first empty slot in its probe chain; `loom` model checking is therefore skipped per `metal/TASK.md`.

### 5.3 What Measurements Would Change This Choice

1. **High intra-level duplicate ratio (Phase 2 structural candidate, keeping `SharedFpTable`):** On `lm_n4c5` (48% GPU filter drop vs 82.7% total duplicates) and `ewd998p5_n4` (71.4% vs 89.5%), ~18–35% of generated states are **same-level duplicates** that pass the read-only filter because they are not yet in `SharedFpTable`. Adding a small GPU-side per-chunk direct-mapped or Bloom duplicate filter in threadgroup/device memory (using 32-bit atomics only to drop *proven* in-chunk duplicates, or a 64-bit-checked slot) could eliminate another 2× of CPU CAS traffic without changing the visited set.
2. **Low prior-level duplicate share (< 30%) + huge table (> 32 GB) + single-pass partitioning:** If a model had < 30% prior-level duplicates (making GPU RO filter ineffective) AND a single-pass fused radix partition with `P >= 4096` L2-resident partitions (2–4 MiB each) could avoid doubling expand arithmetic, Design B could beat Design A+.
3. **State graphs exceeding unified RAM (> 115 GB):** Open-addressed hashing fails past RAM; Design C (sort-and-merge with MLX's 771–884 Mkeys/s GPU merge sort + disk/tiered runs) becomes mandatory.
4. **Future hardware with native Metal 64-bit `atomic_compare_exchange`:** If Apple10+ GPUs add 64-bit CAS, an all-GPU table insert could eliminate CPU dedup overhead on memory-bound models (`ewd998p5_n4`, `pc_r3`).

---

## 6. Phase 1 Final Score & Verification (First Correct Backend vs. CPU Path)

Measured on Apple M4 Max (16 CPU cores: 12P + 4E, 40 GPU cores, 128 GiB unified RAM), AC power, `pmset -g therm` clean (no thermal or performance warning), engine commit `496682a` (`metal/MUTANTS.tsv` at `c68d9a3`), via `metal/accept/run score` (whole-process external wall clock on a prebuilt binary, warm second run after one verified warmup). Baseline CPU scores are from `metal/accept/PROOF.md`.

| Family | Model | Distinct | Generated | Depth | W | CPU 16t Warm Wall (`PROOF.md`) | Metal Phase 1 Warm Wall | Metal Warmup | Metal Runner `seconds` (logged only) | Speedup vs. CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EWD998 | `ewd998p5_n4` | 2,127,805,446 | 23,823,264,566 | 136 | 1 | 74.7811 s | **25.7506 s** | 25.9574 s | 25.5255 s | **2.90×** |
| LamportMutex | `lm_n4c5` | 561,679,480 | 4,003,020,830 | 65 | 6 | 20.8816 s | **10.9362 s** | 11.5241 s | 10.7570 s | **1.91×** |
| PaxosCommit | `pc_r3` | 1,357,590,081 | 25,802,622,634 | 41 | 5 | 77.1105 s | **21.9164 s** | 21.3129 s | 21.5396 s | **3.52×** |
| KeyValueStore | `kvs_large` | 594,616,815 | 13,385,471,536 | 30 | 1 | 150.2868 s | **42.9274 s** | 45.2488 s | 42.7929 s | **3.50×** |
| **Geomean** | **4 models** | — | — | — | — | **65.2225 s** | **22.6877 s** | — | — | **2.87×** |

### Phase 1 Verification Summary (`496682a` / `c68d9a3`)

- **`metal/accept/run inner` (with `--build-cmd`):** **GREEN (5/5)** — `build=2.50s [28.4%]` (< 33.3% budget), `run=6.11s`, `wall=8.78s` (prebuilt: `wall=6.58s`).
- **`metal/accept/run full`:** **GREEN (8/8)** — `build=2.67s [5.6%]`, `run=45.09s`, `wall=47.78s`:
  - `corpus`: 161/161 non-holdout models matched reference (`run=11.82s`).
  - `scale`: `ewd998p5_n4` matched totals (`2127805446/23823264566/136`) and all 136 per-level CPU digests (`run=25.86s`, 24 GB visited table > 4 GB).
  - `validation`: `ewd998_n3` and `lm_c10` clean with both `Metal API Validation Enabled` and `Metal GPU Validation Enabled` (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, zero exemption).
- **Mutation testing (`metal/MUTANTS.tsv`):** **32/32 sites KILLED 3/3 (96/96 runs), 0 survivors, 0 crashes/panics** across all 4 required categories (3 atomics, 9 GPU/CPU & table handovers, 13 buffer index/capacity checks, 7 key/fingerprint comparisons).
- **Loom model check:** Skipped per `metal/TASK.md` — `SharedFpTable::insert` performs a single 64-bit `AtomicU64::compare_exchange(0, fp, Relaxed, Relaxed)` step per key.
- **Note for Phase 2:** The Phase 1 first-correct backend starts `SharedFpTable` at `4M` slots and grows `4×` up to `slots_cap` (which exercises `SharedFpTable::grow` under `inner`/`full`/`MUTANTS.tsv` and keeps tiny corpus/verdict models SLC-resident) and uses `cand_cap = 2_097_152` (exercising span-halving retry). On the 4 multi-GB score-set models, pre-sizing from `--slots` + `cand_cap = 4M` in the Step 2 bake-off already demonstrated `~14.1 s` geomean (`ewd998p5_n4` 17.2 s, `lm_n4c5` 7.0 s, `pc_r3` 12.6 s, `kvs_large` 27.9 s), giving Phase 2 immediate high-leverage starting hypotheses alongside GPU-side intra-chunk duplicate filtering.
