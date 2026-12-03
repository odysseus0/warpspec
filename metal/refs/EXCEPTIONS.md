# Reference Exceptions and Error-Order Rules

## Reference hierarchy

References in `metal/refs/` follow the order specified in `metal/TASK.md`:

1. **TLC logs and counts** under `results/` (matching `xtask/src/verify.rs` lookup order: single-worker logs in `results/tlc/examples/`, `LOCAL_ORACLES` in `results/tlc/`, then manifest counts recorded in `results/gen/sweep-check.tsv` and `specs/regress/manifest.json`).
2. **Committed GPU results** under `results/gpu/` where no TLC count exists (`kvs_large` from `results/gpu/kvs2/kvs-large-r1.json`, `ewd998p5_n4` from `results/gpu/regate7/size-ewd998p5_n4-r1.json` — both independently reproduced on this Mac's unmodified CPU path).
3. **Unmodified CPU path** (`gen-cpu-bfs`) for per-level digests (`metal/refs/digests/`) and counterexample traces (`metal/refs/verdicts/`).

## Upstream CPU vs. NVIDIA error-ordering divergences

Every safety-eligible corpus model, regression fixture, and `trace_*` fixture in the acceptance test (43 failing models in total) was tested across three CPU modes:

- `gen-cpu-bfs --threads 1` (single-threaded plain)
- `gen-cpu-bfs --threads 16` (multi-threaded plain)
- `gen-cpu-bfs --threads 16 --compact` (three-phase expand/filter/insert, matching the GPU compact pipeline)

**Models with CPU vs. NVIDIA verdict or error-order divergence: none (0).**

Every failing model in the acceptance test produces a single unambiguous verdict identically across all modes, matching TLC's log/manifest.

### Multi-invariant precedence rule (required for Metal)

Per `docs/architecture.md` ("Errors and refusals") and `host/src/generated.rs::first_failure`:

- When multiple states in the same BFS level violate different invariants, Metal must report the invariant with the lowest nonzero `invariants_hold` code (earliest in cfg order; false invariant before evaluation error before encoding overflow).
- `trace_twoinv` directly tests this rule: both invariants `A` and `B` fail at depth 1, and the required verdict is `invariant violated: A`.

## Exclusions from `results/gen/sweep-check.tsv`

The Metal backend checks safety only (`--skip-liveness`). The following categories from `results/gen/sweep-check.tsv` and `specs/regress/manifest.json` are excluded from the corpus check:

1. **Models over 250,000 bytes of generated Rust** (45 models, matching `GPU_VERIFY_MAX_BYTES=250000` in `docs/benchmarks.md`).
2. **CPU-only liveness / temporal / action / initial-state property failure fixtures** (whose expected verdict is `liveness failure`, `action property failure`, `initial property failure`, or `error evaluating liveness atom ...`, including `specs/regress/LiveReviewImpliedError.cfg`, whose error is inside a liveness step atom skipped by `--skip-liveness`).
3. **Models without a passing CPU row in `results/gen/sweep-check.tsv`** (`NO ORACLE`, `TIMEOUT`, or `FAIL` rows in `results/gen/sweep-check.tsv`).
4. **Non-deterministic 64-bit fingerprint collision check**: all 201 remaining models (104 corpus + 97 regress), all 5 inner-test models, and the scale model `ewd998p5_n4` were run twice on the unmodified CPU path; **0 models** showed count or digest variation between runs, so **0 models** had to be removed for fingerprint collisions.
