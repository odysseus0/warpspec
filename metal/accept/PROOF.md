# Phase 0 Acceptance Test Proof (`accept-v1`)

Machine: Apple M4 Max (16 CPU cores: 12P + 4E, 40 GPU cores, 128 GiB unified RAM; half RAM = 64 GiB = 68.72 GB), macOS 27.2.1, AC power (`pmset -g therm`: no thermal or performance warning).

Verified against `accept-v1` (`aa6cbce`), which adds explicit Metal validation banner enforcement (with an explicit, visible `--exempt-cpu-standin-validation` flag restricted to the Phase 0 CPU stand-in), per-check `build=...s, run=...s` separation (plus `--build-cmd` and `metal-build` timing), and committed broken stand-in patches with `metal/proof/run-standins`.

## 1. Green Proof: CPU Stand-in Runner

The CPU path (`host/src/metal.rs`) wraps warpspec's existing multi-threaded CPU BFS and open-addressed `FpTable` behind the language-neutral adapter subcommands (`gen-metal-bfs`, `metal-set`, `metal-fp`, and the optional `metal-build` hook), computing host-side per-level digests via `metal/accept/digest.rs` and reporting `extra.build_s` (`0.0` for the statically linked Phase 0 binary).

### Inner test (`metal/accept/run inner <runner>`)

#### With `--build-cmd` (incremental rebuild of 42-model inner runner)

- **Result:** `ACCEPT INNER: GREEN (5/5 checks)` (exit `0`)
- **Build / Run / Wall:** **`build=26.94s [81.4%]`**, **`run=5.91s`**, **`wall=33.09s`** (budget: < 120 s)

```text
PASS integrity: metal/accept and metal/refs match accept-v1
PASS build: runner built (build=26.92s, run=0.00s)
PASS set: 11 exact-limit + 2 overflow cases (build=0.01s, run=2.88s)
PASS fingerprint: 5 models, 20480 states bit-for-bit (build=0.00s, run=0.02s)
  ok models/ewd998_n3: 1520618/11238019/59 (59 digests matched, build=0.00s, run=0.03s)
  ok models/lm_c10: 6859761/25165148/89 (89 digests matched, build=0.00s, run=0.15s)
  ok models/pc_a4: 21180165/299056063/34 (34 digests matched, build=0.00s, run=0.83s)
  ok models/kvs_medium: 17220672/365609473/22 (22 digests matched, build=0.00s, run=0.74s)
  ok models/kvs_medium_nosym: 34433280/731042817/22 (22 digests matched, build=0.00s, run=1.15s)
PASS models: 5 models matched TLC totals and CPU digests (build=0.00s, run=2.90s)
PASS verdicts: 12 controls matched verdict and byte-for-byte trace (build=0.00s, run=0.06s)
PASS errors: 8 bounded-resource error cases stopped cleanly (build=0.00s, run=0.05s)
ACCEPT INNER: GREEN (5/5 checks, build=26.94s [81.4%], run=5.91s, wall=33.09s)
NOTE build-budget: build time is 81.4% of inner wall time (> 33.3%; per TASK.md 'Build time is part of the loop', fix build time before climbing)
```

#### Prebuilt inner runner (`metal/accept/run inner <runner>`)

- **Result:** `ACCEPT INNER: GREEN (5/5 checks)` (exit `0`)
- **Build / Run / Wall:** **`build=0.02s [0.3%]`**, **`run=5.68s`**, **`wall=5.70s`**

```text
PASS integrity: metal/accept and metal/refs match accept-v1
PASS set: 11 exact-limit + 2 overflow cases (build=0.00s, run=2.83s)
PASS fingerprint: 5 models, 20480 states bit-for-bit (build=0.00s, run=0.02s)
  ok models/ewd998_n3: 1520618/11238019/59 (59 digests matched, build=0.00s, run=0.03s)
  ok models/lm_c10: 6859761/25165148/89 (89 digests matched, build=0.00s, run=0.15s)
  ok models/pc_a4: 21180165/299056063/34 (34 digests matched, build=0.00s, run=0.75s)
  ok models/kvs_medium: 17220672/365609473/22 (22 digests matched, build=0.00s, run=0.65s)
  ok models/kvs_medium_nosym: 34433280/731042817/22 (22 digests matched, build=0.00s, run=1.13s)
PASS models: 5 models matched TLC totals and CPU digests (build=0.00s, run=2.71s)
PASS verdicts: 12 controls matched verdict and byte-for-byte trace (build=0.00s, run=0.06s)
PASS errors: 8 bounded-resource error cases stopped cleanly (build=0.00s, run=0.05s)
ACCEPT INNER: GREEN (5/5 checks, build=0.02s [0.3%], run=5.68s, wall=5.70s)
```

### Full test with Phase 0 CPU stand-in exemption (`metal/accept/run full <runner> --exempt-cpu-standin-validation`)

Check 8 (`validation`) runs `ewd998_n3` and `lm_c10` under `MTL_DEBUG_LAYER=1` and `MTL_SHADER_VALIDATION=1` and requires both `[<pid>:<tid>] Metal API Validation Enabled` and `[<pid>:<tid>] Metal GPU Validation Enabled` NSLog banners on stderr (verified against a real Metal device on this Mac) plus zero validation diagnostics and exact totals/digests. Because the Phase 0 CPU stand-in never touches Metal, passing `--exempt-cpu-standin-validation` records `EXEMPT validation (cpu-standin)` (never `PASS`), still verifies totals/digests and zero validation diagnostics, and fails if Metal validation actually engages. This exemption is solely for Phase 0 and forbidden for Phase 1/2 Metal backends.

#### With `--build-cmd` (incremental rebuild of 239-model full runner)

- **Result:** `ACCEPT FULL: GREEN WITH EXEMPTION (7/8 PASS, 1/8 EXEMPT [validation: cpu-standin])` (exit `0`)
- **Build / Run / Wall:** **`build=133.33s [59.9%]`**, **`run=88.70s`**, **`wall=222.59s`**

```text
PASS integrity: metal/accept and metal/refs match accept-v1
NOTE exemption: --exempt-cpu-standin-validation active (Phase 0 CPU stand-in only; forbidden for Metal backends)
PASS build: runner built (build=133.30s, run=0.00s)
PASS set: 11 exact-limit + 2 overflow cases (build=0.01s, run=3.08s)
PASS fingerprint: 5 models, 20480 states bit-for-bit (build=0.00s, run=0.03s)
  ok models/ewd998_n3: 1520618/11238019/59 (59 digests matched, build=0.00s, run=0.03s)
  ok models/lm_c10: 6859761/25165148/89 (89 digests matched, build=0.00s, run=0.18s)
  ok models/pc_a4: 21180165/299056063/34 (34 digests matched, build=0.00s, run=0.83s)
  ok models/kvs_medium: 17220672/365609473/22 (22 digests matched, build=0.00s, run=0.80s)
  ok models/kvs_medium_nosym: 34433280/731042817/22 (22 digests matched, build=0.00s, run=1.22s)
PASS models: 5 models matched TLC totals and CPU digests (build=0.00s, run=3.08s)
PASS verdicts: 12 controls matched verdict and byte-for-byte trace (build=0.00s, run=0.07s)
PASS errors: 8 bounded-resource error cases stopped cleanly (build=0.00s, run=0.06s)
PASS corpus: 161/161 non-holdout models matched reference (build=0.00s, run=2.01s)
PASS scale: ewd998p5_n4 2127805446/23823264566/136 (136 digests matched, build=0.00s, run=80.19s)
EXEMPT validation (cpu-standin): Metal validation layer did not engage on ewd998_n3, lm_c10 (CPU stand-in does not touch Metal; totals and digests verified under MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1) (build=0.00s, run=0.19s)
ACCEPT FULL: GREEN WITH EXEMPTION (7/8 PASS, 1/8 EXEMPT [validation: cpu-standin], build=133.33s [59.9%], run=88.70s, wall=222.59s)
```

#### Prebuilt full runner (`metal/accept/run full <runner> --exempt-cpu-standin-validation`)

- **Result:** `ACCEPT FULL: GREEN WITH EXEMPTION (7/8 PASS, 1/8 EXEMPT [validation: cpu-standin])` (exit `0`)
- **Build / Run / Wall:** **`build=0.03s [0.0%]`**, **`run=82.74s`**, **`wall=82.78s`**

```text
PASS integrity: metal/accept and metal/refs match accept-v1
NOTE exemption: --exempt-cpu-standin-validation active (Phase 0 CPU stand-in only; forbidden for Metal backends)
PASS set: 11 exact-limit + 2 overflow cases (build=0.00s, run=2.95s)
PASS fingerprint: 5 models, 20480 states bit-for-bit (build=0.00s, run=0.02s)
  ok models/ewd998_n3: 1520618/11238019/59 (59 digests matched, build=0.00s, run=0.03s)
  ok models/lm_c10: 6859761/25165148/89 (89 digests matched, build=0.00s, run=0.14s)
  ok models/pc_a4: 21180165/299056063/34 (34 digests matched, build=0.00s, run=0.74s)
  ok models/kvs_medium: 17220672/365609473/22 (22 digests matched, build=0.00s, run=0.67s)
  ok models/kvs_medium_nosym: 34433280/731042817/22 (22 digests matched, build=0.00s, run=1.13s)
PASS models: 5 models matched TLC totals and CPU digests (build=0.00s, run=2.70s)
PASS verdicts: 12 controls matched verdict and byte-for-byte trace (build=0.00s, run=0.07s)
PASS errors: 8 bounded-resource error cases stopped cleanly (build=0.00s, run=0.06s)
PASS corpus: 161/161 non-holdout models matched reference (build=0.00s, run=1.95s)
PASS scale: ewd998p5_n4 2127805446/23823264566/136 (136 digests matched, build=0.00s, run=74.79s)
EXEMPT validation (cpu-standin): Metal validation layer did not engage on ewd998_n3, lm_c10 (CPU stand-in does not touch Metal; totals and digests verified under MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1) (build=0.00s, run=0.19s)
ACCEPT FULL: GREEN WITH EXEMPTION (7/8 PASS, 1/8 EXEMPT [validation: cpu-standin], build=0.03s [0.0%], run=82.74s, wall=82.78s)
```

### Validation Red Control (without `--exempt-cpu-standin-validation`)

Running `metal/accept/run full <runner>` on the exact same CPU stand-in binary (which never touches Metal) **without** `--exempt-cpu-standin-validation` turns check 8 (`validation`) red and exits `1`:

- **Result:** `ACCEPT FULL: RED (7/8 PASS, 1/8 FAIL)` (exit `1`)
- **Build / Run / Wall:** **`build=0.03s [0.0%]`**, **`run=82.41s`**, **`wall=82.45s`**

```text
PASS integrity: metal/accept and metal/refs match accept-v1
PASS set: 11 exact-limit + 2 overflow cases (build=0.00s, run=2.89s)
PASS fingerprint: 5 models, 20480 states bit-for-bit (build=0.00s, run=0.02s)
  ok models/ewd998_n3: 1520618/11238019/59 (59 digests matched, build=0.00s, run=0.03s)
  ok models/lm_c10: 6859761/25165148/89 (89 digests matched, build=0.00s, run=0.14s)
  ok models/pc_a4: 21180165/299056063/34 (34 digests matched, build=0.00s, run=0.74s)
  ok models/kvs_medium: 17220672/365609473/22 (22 digests matched, build=0.00s, run=0.71s)
  ok models/kvs_medium_nosym: 34433280/731042817/22 (22 digests matched, build=0.00s, run=1.14s)
PASS models: 5 models matched TLC totals and CPU digests (build=0.00s, run=2.77s)
PASS verdicts: 12 controls matched verdict and byte-for-byte trace (build=0.00s, run=0.06s)
PASS errors: 8 bounded-resource error cases stopped cleanly (build=0.00s, run=0.06s)
PASS corpus: 161/161 non-holdout models matched reference (build=0.00s, run=1.93s)
PASS scale: ewd998p5_n4 2127805446/23823264566/136 (136 digests matched, build=0.00s, run=74.65s)
FAIL validation (ewd998_n3): Metal validation layer did not engage (missing 'Metal API Validation Enabled', 'Metal GPU Validation Enabled' on stderr; runner did not create a Metal device with validation enabled) (build=0.00s, run=0.04s)
ACCEPT FULL: RED (7/8 PASS, 1/8 FAIL, build=0.03s [0.0%], run=82.41s, wall=82.45s)
```

---

## 2. Red Proof: Seven Broken Stand-ins (`metal/proof/run-standins`)

All seven stand-in patches are committed under `metal/proof/` and re-executed via `metal/proof/run-standins`. For each patch, the script checks out a detached git worktree at `accept-v1` under `_scratch/proof-standins/wt` (leaving the main checkout clean), applies the patch, rebuilds and runs it through `metal/accept/run inner <stand-in> --build-cmd ...`, verifies that the named check goes red with exit status `1`, and cleans up the temporary worktree on exit:

| # | Patch (`metal/proof/`) | Stand-in defect | Expected red check | Actual red check(s) | Pass | Exit | Build | Run | Failure diagnostic |
|---:|---|---|---|---|---|---:|---:|---:|---|
| 1 | `01-totals-off-by-one.patch` | Totals off by one (`tot.distinct += 1` in `gen-metal-bfs`) | `models` | `models` | 4/5 | 1 | 32.62s | 3.22s | `FAIL models (ewd998_n3): totals mismatch on distinct: got 1520619 want 1520618 (got 1520619/11238019/59 want 1520618/11238019/59) (build=0.00s, run=0.03s)` |
| 2 | `02-different-verdict.patch` | Different verdict (`.max()` instead of `first_failure`, flipping `trace_twoinv` `A` -> `B`) | `verdicts` | `verdicts` | 4/5 | 1 | 27.67s | 5.81s | `FAIL verdicts (trace_twoinv): verdict mismatch: got 'invariant violated: B' want 'invariant violated: A' (build=0.00s, run=0.04s)` |
| 3 | `03-state-replaced-same-level.patch` | One state replaced by another of level 1, every count unchanged | `models`, by digest | `models` | 4/5 | 1 | 28.39s | 3.09s | `FAIL models (ewd998_n3): digest mismatch at level 1: got [1, 608, 2554187873142388154, 14726967797957224752] want [1, 608, 14295230261894142623, 10480196776066354203] (build=0.00s, run=0.03s)` |
| 4 | `04-keys-low32-compare.patch` | Keys compared on low 32 bits (`(cur as u32) == (fp as u32)`) | `set` | `set` (`models` stayed green, showing why colliding-limb set MBT is essential) | 4/5 | 1 | 27.56s | 2.87s | `FAIL set (cap8_exact, seed=1001, cap=8, rounds=16): present key 0001000100010001 got new=0 member=1, want new=1 member=1 (build=0.01s, run=0.01s)` |
| 5 | `05-non-atomic-insert.patch` | Non-atomic insert (`slot.store(fp)` instead of CAS) | `set` or `models` | `set`, `models` | 3/5 | 1 | 28.36s | 0.47s | `FAIL set (cap4096_exact, seed=1006, cap=4096, rounds=8): present key 0000000000020000 got new=2 member=1, want new=1 member=1 (build=0.01s, run=0.30s)`; `FAIL models (ewd998_n3): totals mismatch on distinct: got 1520765 want 1520618 (got 1520765/11239210/59 want 1520618/11238019/59) (build=0.00s, run=0.03s)` |
| 6 | `06-fingerprint-shift-changed.patch` | Fingerprint with one shift changed (`fmix` `>> 30` -> `>> 29` for `ewd998_n3`) | `fingerprint` | `fingerprint` | 4/5 | 1 | 27.68s | 5.72s | `FAIL fingerprint (ewd998_n3): mismatch at state #1 (00000000000b739c): got 'e9b787f90268c8d2' want 'ce837ba2bce2a2ec' (build=0.00s, run=0.00s)` |
| 7 | `07-too-small-capacity-drops-states.patch` | Too-small capacity drops states and exits 0 | `errors` | `errors` | 4/5 | 1 | 27.69s | 5.91s | `FAIL errors (ewd998_n3_slots_tiny): succeeded with exit 0 instead of stopping with named error (stdout: {"depth":3,"distinct":1024,...}) (build=0.00s, run=0.01s)` |

```text
=== Stand-in Proof Summary ===
 #  Patch                                      Expected            Actual red     Pass  Exit   Build    Run  Status
 1  01-totals-off-by-one.patch                 models              models         4/5      1  32.62s  3.22s  RED-OK
 2  02-different-verdict.patch                 verdicts            verdicts       4/5      1  27.67s  5.81s  RED-OK
 3  03-state-replaced-same-level.patch         models (by digest)  models         4/5      1  28.39s  3.09s  RED-OK
 4  04-keys-low32-compare.patch                set                 set            4/5      1  27.56s  2.87s  RED-OK
 5  05-non-atomic-insert.patch                 set or models       set, models    3/5      1  28.36s  0.47s  RED-OK
 6  06-fingerprint-shift-changed.patch         fingerprint         fingerprint    4/5      1  27.68s  5.72s  RED-OK
 7  07-too-small-capacity-drops-states.patch   errors              errors         4/5      1  27.69s  5.91s  RED-OK

PROOF STAND-INS: ALL VERIFIED RED (7/7, wall=230.48s)
```

### Integrity tamper guard (`accept-v1`)

| Tamper test | Exit | Output |
|---|---:|---|
| Modified tracked file (`metal/accept/README.md`) | 2 | `FAIL integrity: metal/accept or metal/refs differs from accept-v1` |
| Added untracked file (`metal/refs/_tamper_test`) | 2 | `FAIL integrity: untracked files under metal/accept or metal/refs: metal/refs/_tamper_test` |

---

## 3. Inner Test Coverage Summary

1. **Set test (`set`):** 11 exact-limit cases (capacities 8, 15, 16, 64, 256, 4096, 32768, 131072, same-low-32-bit torture, same-high-32-bit bucket-collision torture, 32-round contention torture; seeds `1001`–`1011`) + 2 overflow error cases (`cap=8` with 8,192 keys seed `2001`, `cap=512` with 16,384 keys seed `2002`). Absent colliding query keys verify no non-submitted key reports membership.
2. **Fingerprint check (`fingerprint`):** 4,096 structured + random states per inner-test model (20,480 states total: `INIT`, bit patterns, single-bit set/clear, single-bit flips of `INIT[0]`, limb-structured and random words; `kvs_medium` exercises 1,010 SYMMETRY orbit merges).
3. **Model runs (`models`):** Five models of 1.5M–34.4M states covering all four benchmark families, with and without SYMMETRY, verified against TLC totals and x2-verified CPU per-level digests:
   - `ewd998_n3` (EWD998, `1,520,618 / 11,238,019 / 59`, `W=1`, no SYMMETRY)
   - `lm_c10` (LamportMutex, `6,859,761 / 25,165,148 / 89`, `W=4`, no SYMMETRY)
   - `pc_a4` (PaxosCommit, `21,180,165 / 299,056,063 / 34`, `W=4`, no SYMMETRY)
   - `kvs_medium` (KeyValueStore, `17,220,672 / 365,609,473 / 22`, `W=1`, **SYMMETRY**)
   - `kvs_medium_nosym` (KeyValueStore, `34,433,280 / 731,042,817 / 22`, `W=1`, no SYMMETRY)
4. **Verdicts (`verdicts`):** 12 positive controls, checked for exact named verdict plus byte-for-byte JSON stdout trace and TLC stderr trace:
   - All 8 `trace_*` fixtures: `trace_diehard` (`NotSolved`), `trace_mcdieharder` (`NotSolved`), `trace_missionaries` (`Solution`), `trace_hanoi` (`NotSolved`), `trace_deadlock` (`deadlock`), `trace_rich` (`Safe`), `trace_values` (`Inv`), `trace_twoinv` (`A`, verifying cfg-order precedence).
   - 3 corpus invariant violations: `s_staleviewshrink_staleshrinkv3cascade` (`Safety`), `s_acp_acp_nb_wrong_tlc` (`AC1`), `s_spanning_mc_spanning` (`TypeOK`).
   - 1 regress evaluation error: `s_specs_regress_memochecks` (`error evaluating invariant Inv`).
5. **Error paths (`errors`):** 8 bounded-resource tests (`--slots` tiny/mid/oversize, `--frontier` < Init / mid / oversize on both `ewd998_n3` and multi-word `lm_c10`, plus auto-discovered `--compact` and `--candidates` when advertised by `--help`).

---

## 4. Score Set (`metal/refs/SCORESET`)

The largest committed configuration of each benchmark family whose CPU run fits in half this Mac's RAM (64 GiB = 68.72 GB). All four fit cleanly on this 128 GiB M4 Max and match TLC / committed GPU counts.

Baseline CPU score measured with `metal/accept/run score` (whole-process external wall clock on a prebuilt binary, warm second run after one warmup, AC power, zero thermal throttling):

| Family | Model | Distinct | Generated | Depth | W | CPU Peak RSS | Warm Wall (CPU 16t) | Runner `seconds` (logged only) | Reference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| EWD998 | `ewd998p5_n4` | 2,127,805,446 | 23,823,264,566 | 136 | 1 | 28.08 GB | 74.7811 s | 74.4310 s | `results/gpu/regate7/size-ewd998p5_n4-r1.json` |
| LamportMutex | `lm_n4c5` | 561,679,480 | 4,003,020,830 | 65 | 6 | 17.08 GB | 20.8816 s | 20.7614 s | `results/tlc/lm-n4-c5-w24.log` |
| PaxosCommit | `pc_r3` | 1,357,590,081 | 25,802,622,634 | 41 | 5 | 46.60 GB | 77.1105 s | 76.8615 s | `results/tlc/pc-r3-w24.log` |
| KeyValueStore | `kvs_large` | 594,616,815 | 13,385,471,536 | 30 | 1 | 12.16 GB | 150.2868 s | 150.1508 s | `results/gpu/kvs2/kvs-large-r1.json` |

- **Baseline CPU geometric mean (whole-process warm wall clock):** **`65.2225 s`**
- **Scale check (Full #7):** `ewd998p5_n4` (largest score-set model, 24 GB visited table > 4 GB; x2-verified CPU per-level digests across all 136 levels).

---

## 5. Held Out (`metal/refs/HOLDOUT`)

Run only by George at acceptance (`metal/accept/run holdout <runner>`).

### Timing holdout (2 benchmark models, distinct families, outside score set and inner test)

| Family | Model | Distinct | Generated | Depth | W | Reference |
|---|---|---:|---:|---:|---:|---|
| EWD998 | `ewd998big_n4` | 1,566,720,292 | 17,449,320,058 | 135 | 1 | `results/tlc/ewd998big-n4-w24.log` |
| LamportMutex | `lm_n4c4` | 37,706,250 | 274,500,203 | 51 | 6 | `results/tlc/lm-n4-c4-w24.log` |

### Corpus & regression holdout (40 / 201 models = 19.9%, seed `20261202`)

Chosen once via stratified `random.Random(20261202).shuffle` over sorted eligible safety models under 250,000 bytes (excluding the 4 inner-test verdict controls): **21** `tlaplus/Examples` corpus models and **19** `specs/regress/` fixtures (listed in full in `metal/refs/HOLDOUT`), leaving **161** public models in `metal/refs/corpus.tsv`:

- **Corpus (21):** `s_bcastbyz_bcastbyznobcast`, `s_byihive_voucherissue`, `s_byihive_vouchertransfer`, `s_cartalkpuzzle_cartalkpuzzle_toolbox_model_1_mc`, `s_chameneos_chameneos`, `s_cigarettesmokers_cigarettesmokers`, `s_dijkstra_mutex_dijkstramutex_toolbox_lspec_model_mc`, `s_echo_mcecho`, `s_ewd687a_mcewd687a`, `s_ewd840_ewd840`, `s_ewd998_ewd998`, `s_glowingraccoon_clean`, `s_majority_mcmajority`, `s_misrareachability_mcreachabilitytestallgraphs`, `s_moving_cat_puzzle_catoddboxes`, `s_specificationrefinement_abstract`, `s_specifyingsystems_advancedexamples_mcinnersequential`, `s_specifyingsystems_asynchronousinterface_asynchinterface`, `s_specifyingsystems_asynchronousinterface_printvalues`, `s_specifyingsystems_simplemath_simplemath`, `s_staleviewshrink_staleshrinkv6tooshort`.
- **Regress (19):** `s_specs_regress_chooseordersets`, `s_specs_regress_constraintboundhidesfield`, `s_specs_regress_constrainterrororder`, `s_specs_regress_emptydomainordercycle`, `s_specs_regress_enabledscope`, `s_specs_regress_guardedcase`, `s_specs_regress_guardedcount`, `s_specs_regress_invboundcon`, `s_specs_regress_invboundseen`, `s_specs_regress_livereviewif`, `s_specs_regress_liveterm`, `s_specs_regress_paramstateinst`, `s_specs_regress_paramstatelive`, `s_specs_regress_subsetfilter`, `s_specs_regress_symconstraint`, `s_specs_regress_theoremtuple`, `s_specs_regress_variantconstraintkey`, `s_specs_regress_variantfield`, `s_specs_regress_variantfieldexcept`.
