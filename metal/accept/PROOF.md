# Phase 0 Acceptance Test Proof (`accept-v1`)

Machine: Apple M4 Max (16 CPU cores: 12P + 4E, 40 GPU cores, 128 GiB unified RAM; half RAM = 64 GiB = 68.72 GB), macOS 27.2.1, AC power (`pmset -g therm`: no thermal or performance warning).

## 1. Green Proof: CPU Stand-in Runner

The CPU path (`host/src/metal.rs`) wraps warpspec's existing multi-threaded CPU BFS and open-addressed `FpTable` behind the three language-neutral adapter subcommands (`gen-metal-bfs`, `metal-set`, `metal-fp`), computing host-side per-level digests via `metal/accept/digest.rs`.

### Inner test (`metal/accept/run inner <runner>`)

- **Result:** `ACCEPT INNER: GREEN (5/5 checks)`
- **Wall clock:** **6.08 s** (budget: < 120 s)

```text
PASS integrity: metal/accept and metal/refs match accept-v1
PASS set: 11 exact-limit + 2 overflow cases (3.20s)
PASS fingerprint: 5 models, 20480 states bit-for-bit (0.03s)
  ok models/ewd998_n3: 1520618/11238019/59 (59 digests matched, 0.03s)
  ok models/lm_c10: 6859761/25165148/89 (89 digests matched, 0.15s)
  ok models/pc_a4: 21180165/299056063/34 (34 digests matched, 0.78s)
  ok models/kvs_medium: 17220672/365609473/22 (22 digests matched, 0.65s)
  ok models/kvs_medium_nosym: 34433280/731042817/22 (22 digests matched, 1.11s)
PASS models: 5 models matched TLC totals and CPU digests (2.72s)
PASS verdicts: 12 controls matched verdict and byte-for-byte trace (0.06s)
PASS errors: 8 bounded-resource error cases stopped cleanly (0.06s)
ACCEPT INNER: GREEN (5/5 checks, wall=6.08s)
```

### Full test (`metal/accept/run full <runner>`)

- **Result:** `ACCEPT FULL: GREEN (8/8 checks)`
- **Wall clock:** **83.97 s**

```text
PASS integrity: metal/accept and metal/refs match accept-v1
PASS set: 11 exact-limit + 2 overflow cases (3.59s)
PASS fingerprint: 5 models, 20480 states bit-for-bit (0.03s)
  ok models/ewd998_n3: 1520618/11238019/59 (59 digests matched, 0.03s)
  ok models/lm_c10: 6859761/25165148/89 (89 digests matched, 0.14s)
  ok models/pc_a4: 21180165/299056063/34 (34 digests matched, 0.72s)
  ok models/kvs_medium: 17220672/365609473/22 (22 digests matched, 0.64s)
  ok models/kvs_medium_nosym: 34433280/731042817/22 (22 digests matched, 1.11s)
PASS models: 5 models matched TLC totals and CPU digests (2.65s)
PASS verdicts: 12 controls matched verdict and byte-for-byte trace (0.07s)
PASS errors: 8 bounded-resource error cases stopped cleanly (0.06s)
PASS corpus: 161/161 non-holdout models matched reference (1.85s)
PASS scale: ewd998p5_n4 2127805446/23823264566/136 (136 digests matched, 75.53s)
PASS validation: ewd998_n3, lm_c10 clean under MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 (0.19s)
ACCEPT FULL: GREEN (8/8 checks, wall=83.97s)
```

---

## 2. Red Proof: Seven Broken Stand-ins

Each broken stand-in was built out-of-tree in `_scratch/standins/` (leaving the repo tree clean under `accept-v1`) and executed through the unmodified `metal/accept/run inner <stand-in>`:

| # | Stand-in defect | Expected red check | Actual red check(s) | Exit | Failure diagnostic |
|---|---|---|---|---:|---|
| 1 | Totals off by one (`distinct += 1` in `gen-metal-bfs` JSON) | `models` | `models` (4/5 passed) | 1 | `FAIL models (ewd998_n3): totals mismatch on distinct: got 1520619 want 1520618` |
| 2 | Different verdict (`NotSolved` replaced by `WrongInvariant`) | `verdicts` | `verdicts` (4/5 passed) | 1 | `FAIL verdicts (trace_diehard): verdict mismatch: got 'invariant violated: WrongInvariant' want 'invariant violated: NotSolved'` |
| 3 | One state replaced by another of level 1, every count unchanged | `models`, by digest | `models` (4/5 passed) | 1 | `FAIL models (ewd998_n3): digest mismatch at level 1: got [1, 608, 7589528576936345476, 14726967797957224752] want [1, 608, 14295230261894142623, 10480196776066354203]` |
| 4 | Keys compared on low 32 bits (`(cur as u32) == (fp as u32)`) | `set` | `set` (4/5 passed; models stayed green, showing why colliding-limb set MBT is essential) | 1 | `FAIL set (cap8_exact, seed=1001, cap=8, rounds=16): present key 0001000100010001 got new=0 member=1, want new=1 member=1` |
| 5 | Non-atomic insert (`slot.store(fp)` instead of CAS) | `set` or `models` | `set` and `models` (3/5 passed) | 1 | `FAIL set (cap4096_exact, seed=1006, cap=4096, rounds=8): present key 00000003fffe0003 got new=2 member=1, want new=1 member=1`; `FAIL models (ewd998_n3): totals mismatch on distinct: got 1520773 want 1520618` |
| 6 | Fingerprint with one shift changed (`fmix` `>> 30` changed to `>> 29`) | `fingerprint` | `fingerprint` (4/5 passed) | 1 | `FAIL fingerprint (ewd998_n3): mismatch at state #1 (00000000000b739c): got 'e9b787f90268c8d2' want 'ce837ba2bce2a2ec'` |
| 7 | Too-small capacity drops states and exits 0 | `errors` | `errors` (4/5 passed) | 1 | `FAIL errors (ewd998_n3_slots_tiny): succeeded with exit 0 instead of stopping with named error (stdout: {"depth":3,"distinct":1024,...})` |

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
