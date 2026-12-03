# Phase 0 Broken Stand-in Proofs (`metal/proof/`)

This directory commits the seven broken stand-in patches required by `metal/TASK.md` ("Prove the acceptance test") together with an executable runner (`metal/proof/run-standins`) that rebuilds each patched stand-in out-of-tree and runs it through `metal/accept/run inner`, proving each named check turns red.

## Patches

| # | Patch | Defect | Check that must go red |
|---:|---|---|---|
| 1 | `01-totals-off-by-one.patch` | Adds `tot.distinct += 1` before reporting `gen-metal-bfs` JSON | `models` (totals mismatch) |
| 2 | `02-different-verdict.patch` | Reduces invariant failures with `.max()` instead of `first_failure` (`.min()`), flipping `trace_twoinv` from `A` to `B` | `verdicts` (verdict mismatch) |
| 3 | `03-state-replaced-same-level.patch` | Replaces one state at level 1 with another state from level 1 before digesting, keeping every count unchanged | `models`, by digest |
| 4 | `04-keys-low32-compare.patch` | Compares hash-table keys on their low 32 bits (`(cur as u32) == (fp as u32)`) | `set` |
| 5 | `05-non-atomic-insert.patch` | Replaces `compare_exchange` with non-atomic `slot.store` in `table_insert` | `set` or `models` |
| 6 | `06-fingerprint-shift-changed.patch` | Changes `fmix`'s first shift (`>> 30` -> `>> 29`) in `metal-fp` for `ewd998_n3` | `fingerprint` |
| 7 | `07-too-small-capacity-drops-states.patch` | Silently drops states on table/frontier overflow instead of setting `ERR_TABLE_FULL` / `ERR_FRONTIER_FULL` | `errors` |

## Usage

```bash
metal/proof/run-standins
```

By default `run-standins` checks out a detached git worktree at `accept-v1` under `_scratch/proof-standins/wt`, builds each patched stand-in into a shared target directory (`_scratch/proof-standins/target`) via `metal/accept/run inner ... --build-cmd ...`, verifies the expected check goes red with exit status `1`, and removes the temporary worktree on exit. Pass `--ref <git-ref>` to apply against another ref, or stand-in numbers (`1`..`7`) to rerun a subset.
