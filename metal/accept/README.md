# Metal Acceptance Test (`metal/accept/`)

This directory holds the language-neutral acceptance harness (`metal/accept/run`) and the host-side level-digest helper (`metal/accept/digest.rs`), paired with locked reference data in `metal/refs/`.

## Commands

```bash
metal/accept/run inner   <runner> [--build-cmd CMD]
metal/accept/run full    <runner> [--build-cmd CMD] [--exempt-cpu-standin-validation]
metal/accept/run score   <runner> [--runs N]
metal/accept/run holdout <runner>   # George only, at acceptance
```

Before running any check, `metal/accept/run` verifies that `metal/accept` and `metal/refs` match the git tag `accept-v1` (no working-tree diff, no staged diff, no untracked files). It prints `PASS` or `FAIL` (plus `build=...s, run=...s`) per check and exits `0` only when every check is green.

- **Build time vs. run time:** Every check prints `build=...s, run=...s`, combining any pre-check `<runner> metal-build` time clocked externally by the harness with any in-process `extra.build_s` reported by `gen-metal-bfs`. Passing `--build-cmd CMD` runs and clocks the runner build command first and adds it to the total build time and build percentage (`build=...s [XX.X%]`).
- **Metal validation engagement:** Check 8 (`validation`) runs `ewd998_n3` and `lm_c10` under `MTL_DEBUG_LAYER=1` and `MTL_SHADER_VALIDATION=1` and requires both `Metal API Validation Enabled` and `Metal GPU Validation Enabled` NSLog banners on stderr, proving a Metal device was created with validation active. A runner that never touches Metal fails check 8 (`RED`). The `--exempt-cpu-standin-validation` flag is solely for the Phase 0 CPU stand-in: it prints `EXEMPT validation (cpu-standin)` (never `PASS`), still verifies totals/digests and zero validation diagnostics, and fails if Metal validation actually engaged. It is forbidden for Phase 1/2 Metal backends.

## Building `<runner>`

The acceptance test never invokes TLA+ or TLC. All models are pre-generated `no_std` Rust state machines (`model/gen/*.rs` and `metal/refs/models/*.rs`). Build the host binary with:

- **Inner + Score** (~42 models, fast rebuild):
  ```bash
  CARGO_PROFILE_RELEASE_DEBUG=0 RUST_MIN_STACK=268435456 \
  TLA_SWEEP_MODELS="$PWD/metal/refs/models-inner.rs" \
  cargo +1.97.1 build --release --manifest-path host/Cargo.toml --features sweep
  ```
- **Full + Holdout** (all 239 models):
  ```bash
  CARGO_PROFILE_RELEASE_DEBUG=0 RUST_MIN_STACK=268435456 \
  TLA_SWEEP_MODELS="$PWD/metal/refs/models-full.rs" \
  cargo +1.97.1 build --release --manifest-path host/Cargo.toml --features sweep
  ```

## Adapter contract (subcommands of `<runner>`)

1. `gen-metal-bfs --model M [--slots N] [--frontier N] [--skip-liveness] [--no-trace] [--no-digests]`
   - On completion: exits `0` and prints `gen-gpu-bfs`'s JSON summary on stdout (`distinct`, `generated_all`, `depth`, `widest_level`, `seconds`, `extra`), with `extra.levels` holding one `[depth, count, sum, xor]` per nonempty BFS level (0-based), computed on the host from the frontier via `metal/accept/digest.rs` (omitted only when `--no-digests` is passed during pure score timing or corpus checks).
   - On safety violation / deadlock: exits nonzero, prints the TLC counterexample text on stderr followed by `checker error: <verdict>` (unless `--no-trace`), and prints the counterexample JSON on stdout.
   - On resource exhaustion (`--slots`, `--frontier`, or any additional bounded resource advertised in `--help`): exits nonzero cleanly with an error naming the exhausted resource.

2. `metal-set --capacity N --keys FILE --rounds R`
   - Reads `FILE` containing `BATCH` sections (nonzero hex `u64` keys, each submitted `R` times concurrently within its batch) and an optional `QUERY` section (absent keys queried after all batches).
   - Sized for `N` distinct keys (must succeed when total distinct keys `<= N`, and must fail nonzero with a named capacity error when capacity is exceeded).
   - Prints one line per distinct key across all `BATCH` and `QUERY` sections: `<16-hex-key> <new_count> <member_0_or_1>`.

3. `metal-fp --model M --states FILE`
   - Reads `FILE` (one packed state per line: `M::W` space-separated hex `u64` words; `#` comments and blank lines ignored).
   - Prints the backend shader's 64-bit fingerprint as 16 lowercase hex digits, one per input state.

4. `metal-build --check NAME [--model M ...]` *(optional; auto-detected from `<runner> --help`)*
   - Pre-builds and caches any per-model artifacts or Metal shaders required for check `NAME` so the acceptance harness can time build work apart from run work on its own wall clock.
   - `gen-metal-bfs` may additionally include `"build_s"` (seconds of in-process model/shader compilation) inside `extra`; the harness clamps it to `[0, wall]` and separates it from run time (never subtracted during `score`).
