# Metal Backend Notes (Phase 1)

## Current Status

- **Phase 0 (`accept-v1`):** Frozen and untouched (`metal/accept/`, `metal/refs/`).
- **Phase 1 — Build Split & Core Runtime:** Completed (`metal/engine/`).
  - Standalone crate `warpspec-metal` (`CARGO_TARGET_DIR=_scratch/target-metal`) compiles each generated model ONCE into a content-addressed `.dylib` (`_scratch/metal-cache/models/<sha256>/libmodel.dylib`) behind the language-neutral `WarpspecModelV1` C-ABI, plus a content-addressed `syn`-translated MSL shader + `MTLBinaryArchive` cache (`_scratch/metal-cache/shaders/<sha256>/`).
  - Inner test with incremental engine rebuild (`--build-cmd`) dropped from **26.94s [81.4%]** (Phase 0 monolithic `tla-gpu-host`) to **2.16s [27.6%]** (`ACCEPT INNER: GREEN`, wall `7.83s`).
  - `metal-fp` runs real Metal compute shader `metal_fp_kernel`: 20,480/20,480 states bit-for-bit identical across all 5 inner models (including SYMMETRY `kvs_medium`).
  - Per-level profiler (`--profile`) + native macOS `os_signpost` intervals (`src/signpost.c`) wired up.
- **Next:** Phase 1 Step 1 (Measure this M4 Max: CPU time split, raw GPU expand+fp rate, CPU vs GPU random 8B read/write on multi-GB shared buffer, GPU launch cost, level width & duplicate distribution), then Step 2 (bake-off of Designs A/A+, B, C).

## Build & Test Commands

```bash
export PATH="$HOME/.cargo/bin:$PATH"
CARGO_TARGET_DIR=_scratch/target-metal cargo build --release --manifest-path metal/engine/Cargo.toml
metal/accept/run inner _scratch/target-metal/release/warpspec-metal \
  --build-cmd 'PATH="$HOME/.cargo/bin:$PATH" CARGO_TARGET_DIR=_scratch/target-metal cargo build --release --manifest-path metal/engine/Cargo.toml'
```

## Tooling Adopted vs Built

- **Metal host bindings:** `objc2-metal` 0.3.2 + `objc2-foundation` 0.3.2 (maintained successor to deprecated `metal-rs`).
- **Rust-to-MSL translation:** `syn` 2 AST parser + targeted MSL 3.1 emitter (`src/msl_trans.rs`). Evaluated `rust-gpu` (`rustc_codegen_spirv` 0.11) + `naga` 30: rejected due to tightly pinned nightly toolchain, heavy per-model compile time across 239 corpus models, and 64-bit buffer/Int64 translation friction in `naga`'s MSL output.
- **Dynamic model loading:** `libloading` 0.9 + `sha2` 0.10 content-addressed `.dylib` cache compiled via bare `rustc --crate-type=cdylib` (zero external crate deps per model).
- **Profiling:** native macOS `<os/signpost.h>` via `cc` shim (`src/signpost.c`) + `MTLCommandBuffer.GPUStartTime/GPUEndTime` + per-level TSV rows (`--profile`).
- **GPU sort/partition:** Evaluated `MetalPerformanceShaders` / `MPSGraph` and MLX kernels; MPS has no public 64-bit radix sort/scan API, so implemented custom 4-bit strictly stable simdgroup-prefix-sum LSD radix sort and 256-bin threadgroup-histogram partition kernels in MSL.

## Measurements (Pending — Step 1)

_To be populated next._
