# Metal Backend Notes (Phase 1 Complete)

## Current Status

- **Phase 0 (`accept-v1`):** Frozen and untouched (`metal/accept/`, `metal/refs/` verified clean against `accept-v1`).
- **Phase 1 — COMPLETE (`metal/PHASE1_DONE`):**
  - Engine commit: `496682a` (`metal/MUTANTS.tsv`: `c68d9a3`), standalone split crate `warpspec-metal` (`metal/engine/`, `CARGO_TARGET_DIR=_scratch/target-metal`, zero compiler warnings).
  - Architecture: **Single visited set (`SharedFpTable`, 64-bit open-addressed `MTLStorageModeShared`) + two adaptive per-level paths**: thin levels (`width < 16,384`) on 16-thread ARM64-prefetched CPU; wide levels (`width >= 16,384`) on **Design A+ (`gpu-filter-cpu`)** — double-buffered GPU expand+fingerprint + lock-free read-only `SharedFpTable` filter (`ro_table_contains`) overlapped with 16-thread ARM64-prefetched (`PF=24`) CPU 64-bit CAS.
  - **`metal/accept/run inner`:** GREEN (5/5), incremental `--build-cmd` `build=2.50s [28.4%] < 33.3%`, `wall=8.78s` (prebuilt: `wall=6.58s`).
  - **`metal/accept/run full`:** GREEN (8/8), `wall=47.78s`, `build=2.67s [5.6%]`, including 161/161 `corpus` (all 161 also stress-tested on GPU with `--gpu-min-width 1`, 0 failures after adding `matches!` macro lowering in `4dc8394`), 24 GB `scale` (`ewd998p5_n4`, 136 digests), and clean `validation` under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` with no exemption.
  - **Mutation testing (`metal/MUTANTS.tsv`):** **32/32 KILLED 3/3 (96/96 runs), 0 survivors, 0 crashes/panics.**
  - **Loom:** Skipped per `TASK.md` (`SharedFpTable::insert` is a single 64-bit CAS per key).
  - **Phase 1 Score (`metal/accept/run score`, AC power, zero throttle):** **`22.6877 s` geomean** vs. CPU 16t `65.2225 s` (**`2.87×` faster** than CPU right out of Phase 1).
- **Phase 2:** NOT started (stopping cleanly at `metal/PHASE1_DONE`).

## Build & Verification Commands

```bash
export PATH="$HOME/.cargo/bin:$PATH"
CARGO_TARGET_DIR=_scratch/target-metal cargo build --release --manifest-path metal/engine/Cargo.toml

# Inner test (with engine rebuild timing)
metal/accept/run inner _scratch/target-metal/release/warpspec-metal \
  --build-cmd 'PATH="$HOME/.cargo/bin:$PATH" CARGO_TARGET_DIR=_scratch/target-metal cargo build --release --manifest-path metal/engine/Cargo.toml'

# Full 8-check suite (no exemptions)
metal/accept/run full _scratch/target-metal/release/warpspec-metal

# Score benchmark
metal/accept/run score _scratch/target-metal/release/warpspec-metal
```

## Tooling Adopted vs. Built (Full Verdicts in `metal/DESIGN.md` §2)

- **Metal host bindings:** Adopted `objc2-metal` 0.3.2 + `objc2-foundation` 0.3.2 (maintained successor to `metal-rs`).
- **Rust-to-MSL translation:** Built targeted `syn` 2 AST translator (`metal/engine/src/msl_trans.rs`) after rejecting `rust-gpu` + `naga` (nightly pin, heavy per-model compile time across 239 models, 64-bit buffer/int friction). Compiles all 161/161 public corpus models cleanly on GPU.
- **Shader & model caching:** Adopted `MTLBinaryArchive` keyed by `sha256(msl_src)` (`_scratch/metal-cache/shaders/<hash>/`) + bare `rustc --crate-type=cdylib` content-addressed `.dylib` cache (`_scratch/metal-cache/models/<hash>/libmodel.dylib`) behind the language-neutral `WarpspecModelV1` C-ABI (`metal/DESIGN.md` §1).
- **Profiling:** Adopted native macOS `<os/signpost.h>` (`src/signpost.c`) + `MTLCommandBuffer.GPUStartTime/GPUEndTime` + per-level `--profile` TSV rows.
- **MLX Metal Sort & Scan Evaluation (`6880ac0`, `metal/DESIGN.md` §2.2):**
  - Inspected installed Apple MLX 0.29.3 (MIT) `sort.h` (`sort_mbsort_uint64_uint32_bn256_tn4`) and `scan.h` (`contiguous_scan`).
  - **Sort:** Adopted MLX `sort.h` multi-block merge sort natively in `metal_rt.rs` and benchmarked head-to-head against custom 4-bit LSD radix sort across `N = 64K..16M` `(u64, u32)` pairs: **MLX merge sort won 1.21×–16.2× (`771–884 Mkeys/s` vs `636 Mkeys/s`)**, so Design C (sort-and-merge) was evaluated using MLX's kernel.
  - **Scan:** Benchmarked MLX `scan.h` (`contiguous_scan`, single-threadgroup sequential) against 1-thread CPU scan over unified memory: **MLX scan was 9.1×–112× slower** (`126 µs` vs `1.1 µs` at 4K; `5.88 ms` vs `4.09 ms` at 16M). Rejected MLX scan; CPU scan wins over unified memory.
- **GPUexplore 3.0 & MPS:** Evaluated; MPS has no public 64-bit radix sort/scan API; GPUexplore 3.0 all-GPU 32-bit cuckoo/cleary hashing is unnecessary on Apple Silicon where 16 unified-memory CPU cores have native 64-bit CAS and GPU RO probes already approach the bus ceiling.

## Key Measurements (Apple M4 Max, 12P+4E CPU, 40 GPU cores, 128 GiB RAM)

### Step 1 Machine Bounds (`metal/DESIGN.md` §3)
- Cache line: `128 B`; page: `16 KiB`; bus sequential bandwidth: GPU `488–500 GB/s`, CPU `280 GB/s` (16t) / `184 GB/s` (12t).
- **Memory-bus cache-line lookup ceiling:** `500 GB/s / 128 B = 3,906 Mlookups/s`.
- GPU launch cost: sync median `128–141 µs`, pipelined `23.4–27.0 µs` -> `gpu_min_width = 16,384` crossover.
- Random 8B read/write on 16 GiB shared buffer: GPU **`2,353 / 2,356 Mops/s`** vs CPU 16t prefetched (`PF=24`) **`1,846 / 1,558 Mops/s`** (CPU 1t unprefetched: `7.1 Mops/s`).
- Raw GPU vs CPU 16t expand+fp (`parity_exact = true`): `ewd998p5_n4` **3.25×** (`7,396` vs `2,278 Mgen/s`), `lm_n4c5` **9.48×** (`4,520` vs `477`), `pc_r3` **10.93×** (`11,553` vs `1,057`), `kvs_large` SYM **6.18×** (`498` vs `80.5`).
- Dynamic work-stealing across all 16 cores (12P+4E) beats 12 P-cores alone by `7.2%` on `lm_n4c5` (`12.78 s` vs `13.69 s`) because the 4 E-cores contribute an extra ~96 GB/s memory port.

### Step 2 Bake-Off (Overturned Prior, `6880ac0`, `metal/DESIGN.md` §4)
- **Design A+ (`gpu-filter-cpu`) beat Design A, Design B (radix-partitioned), and Design C (MLX sort-and-merge) on every single model:**
  - `lm_n4c5` (8 GB): **A+ `6.98 s`** vs A `8.30 s`, B `11.42 s`, CPU `20.88 s`, C-MLX `142.13 s`.
  - `pc_r3` (16 GB): **A+ `12.63 s`** (88.6% GPU RO drop; **3.88 B probes/s = 99.4% of bus ceiling**) vs B `34.13 s`, A `34.54 s`, CPU `77.11 s`.
  - `kvs_large` (8 GB, SYM): **A+ `27.85 s`** (90.9% GPU RO drop; 97% of raw GPU arithmetic ceiling) vs A `28.17 s`, B `64.00 s`, CPU `150.29 s`.
  - `ewd998p5_n4` (24 GB): **A+ `17.20 s`** (71.4% GPU RO drop) vs CPU `74.78 s`.
- Why Design B lost: unfiltered candidate materialization (`2.48 TB` traffic on `pc_r3`) + 2-pass arithmetic doubling (`kvs_large`), whereas Design A+'s lock-free GPU RO probe drops 48%–91% of duplicates in registers and overlaps GPU expand+filter with prefetched CPU 64-bit CAS.

### Phase 1 Final Score (`metal/accept/run score`, `496682a`)
- `ewd998p5_n4`: **`25.7506 s`** (CPU `74.7811 s`, **2.90×**)
- `lm_n4c5`: **`10.9362 s`** (CPU `20.8816 s`, **1.91×**)
- `pc_r3`: **`21.9164 s`** (CPU `77.1105 s`, **3.52×**)
- `kvs_large`: **`42.9274 s`** (CPU `150.2868 s`, **3.50×**)
- **Geomean:** **`22.6877 s`** vs. CPU `65.2225 s` (**`2.87×`**)

## What Failed / Was Simplified in Phase 1
- Removed redundant per-path atomics and duplicate candidate-commit loops (`0993b0c`, `ae228b9`, `996fae4`, `496682a`) so `SharedFpTable::insert`, `commit_batch_prefetched`, and `check_level_err` each own one exact responsibility.
- Fixed 6 variant-record corpus models failing on GPU (`matches!(...)` macro lowering in `msl_trans.rs`, `4dc8394`).
- Eliminated 4 initial mutation survivors (`M15`, `M16`, `M26`, `M27` in earlier 32-mutant run) by removing redundant Init/CAS branches and strengthening mutant precision (`32/32 KILLED 3/3` in `c68d9a3`).

## Phase 2 Starting Hypotheses (Ordered by Expected Impact — Do NOT Run Yet)
1. **Eliminate level-barrier table rehashing overhead when `--slots` is large + tune `cand_cap` / `chunk_states`:** The Phase 1 engine starts `SharedFpTable` at 4M slots and grows `4×` up to `slots_cap` (with `cand_cap = 2M`), costing ~8–15 s across the 4 score-set models compared to pre-sized `slots` + `cand_cap = 4M` in the bake-off (`22.69 s -> ~14.1 s` geomean potential!). Note: keep `SharedFpTable::grow` exercised when `--slots` is omitted or via an initial jump heuristic / size-aware threshold so mutation testing stays 0 survivors!
2. **GPU-side intra-chunk duplicate filter (structural):** On `lm_n4c5` (48% RO drop vs 82.7% total dup) and `ewd998p5_n4` (71.4% vs 89.5%), 18–35% of candidates are same-level duplicates missed by the RO filter. A small per-chunk GPU hash/cuckoo or 64-bit-checked direct-mapped filter (using 32-bit atomics or split-epoch tag only to drop *proven* in-chunk duplicates) can cut CPU CAS traffic and candidate writes by ~2×.
3. **GPU SYMMETRY canonicalization optimization (`kvs_large` is 97% GPU-arithmetic bound at 26.5 s):** Profile `metal_expand_emit_kernel` on `kvs_large` with Metal System Trace / GPU counters (`xctrace`) — check register pressure / occupancy, `sym_canon` loop unrolling, and SIMD divergence across enabled-action bitmasks.
4. **Dynamic work-stealing in CPU `dedup_candidates_cpu_table` + persistent threadpool:** Static equal splits across 12P+4E cores are slightly paced by the 4 E-cores; dynamic chunk stealing + avoiding per-chunk `std::thread::scope` spawn overhead and per-level `copy_segments_parallel` copy (writing directly into chunk-reserved `next_buf` slices) can cut `dedup` + `handover` latency on `lm_n4c5` and `pc_r3`.
5. **PGO (profile-guided optimization) of `warpspec-metal` binary + `SharedFpTable` load-factor / prefetch depth tuning** (`PF` sweep, `W`-specialized state copy, `MAX_PROBE_RO` tuning).
