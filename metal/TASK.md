<!-- From odysseus0/systems memex/5_Projects/software-engineering/warpspec-metal.md, 2026-12-02. "The commit above" is f0aa021bbe061da37ab780f417198bc7b1ab6e9e (branch metal starts there). -->

## Task

Make warpspec's exhaustive check as fast as this Mac allows, using its GPU
wherever the GPU pays, with exactly the results warpspec's CPU path and TLC
give. The design is yours, and it should be native to this machine: the
CUDA engine is one answer to a discrete GPU's constraints, and most of
those constraints are absent here. Work in George's fork of warpspec, on a
branch from the commit above.

The work has three phases, each in its own session: build the acceptance test and stop
(Phase 0), choose a design and make it correct (Phase 1), then climb
(Phase 2). Phases 1 and 2 start from the acceptance test George accepted.

### What exists

Read `docs/architecture.md` and `docs/benchmarks.md` first; they are the
map. The parts this task touches:

- `model/gen/<model>.rs`: a generated `no_std` state machine. A state is
  `[u64; W]`; `successors` sends every next state through one emit site;
  `fingerprint` and `invariants_hold` are pure functions of a state.
- `host/src/generated.rs`: the CPU search (`gen-cpu-bfs`) and, behind the
  `gpu` feature, the NVIDIA one (`gen-gpu-bfs`). Each prints one JSON
  summary with `distinct`, `generated_all` and `depth`, or a
  `checker error:` line naming the verdict.
- `kernels/src/lib.rs`: the NVIDIA engine. Kernels seed, expand, filter and
  insert; the visited set is an open-addressed `u64` table filled by
  64-bit compare-and-swap, or the compact table of `model/cset.rs`. Read it
  for what the job is, not as the plan.
- `results/`: TLC logs and the committed CPU and GPU results; `xtask`
  runs the comparisons (`cargo xtask verify ...`).

### This machine is not a discrete GPU

The NVIDIA design follows from three premises. Re-derive each for this
Mac before designing:

- **Host memory is far away there, and shared here.** Across PCIe, random
  host access is too slow, so warpspec keeps the visited set and both
  frontiers in VRAM and does every step of a level on the GPU. On Apple
  silicon a shared-storage buffer is the same memory for the CPU cores and
  the GPU, with no copy. Any step of a level can run on either side.
- **The GPU has a 64-bit compare-and-swap there, and lacks one here**
  (below). The CPU cores have it.
- **VRAM is the ceiling there; RAM is here.** Structures that trade memory
  for simplicity or for sequential access (lower load factors, sorting,
  partitioning) become affordable.

What stays true anywhere: generating successors and fingerprints is
arithmetic that parallelizes freely, while deduplication is random memory
access, limited by a memory bandwidth the CPU and GPU share on this
machine. Where the time goes decides what the GPU should take, so measure
before designing (Phase 1). Levels also vary by orders of magnitude in
width, and a thin level may not be worth a GPU launch at all.

### What shared memory opens

Hypotheses to test, not a plan (George, 2026-12-02: unified memory "is the
design space we need to think the hardest from first principles about").
Each follows from one fact: any byte is reachable by the CPU cores and the
GPU at the same cost, so work can be placed by what it is, per step, per
level and per moment.

- **Place each step where its hardware is.** Expanding and fingerprinting
  are arithmetic, the GPU's strength. An exact insert needs a 64-bit
  compare-and-swap, which only the CPU has. So the GPU can write
  candidates (fingerprint and state) into a shared buffer and the CPU
  cores insert them, with no copy between.
- **Overlap instead of alternating.** A discrete design runs expand, then
  deduplicate. Here both sides can run at once: the CPU deduplicates
  chunk *i* while the GPU expands chunk *i*+1 of the same level. The
  level boundary stays; inside a level the two form a pipeline.
- **Remove duplicates early and cheaply.** Most generated states are
  duplicates (generated is several times distinct in the corpus). A
  duplicate dropped before the exact table saves a random memory access.
  Exact options on the GPU: deduplicate within a batch by sorting or a
  small local table. Measure the duplicate share per level first.
- **Turn random access into sequential.** The job is an exact membership
  test, not a hash table; the table is one way to answer it, and a hash
  spreads keys on purpose, so every lookup misses the cache. The
  alternatives have a literature. *Delayed duplicate detection* (Stern and
  Dill's disk Murphi, 1998; Korf, 2003): collect a level's candidates,
  sort them, and merge against a sorted visited set, all streaming, with
  no atomics; memory beyond the cache now stands where their disk stood.
  Its cost is rereading the visited set every level, which
  *log-structured runs* (the LSM-tree) cut by keeping a few sorted runs of
  growing size. *Radix-partitioned hashing* (from database hash joins:
  Manegold, Boncz and Kersten) keeps a table but partitions candidates by
  the high bits of the fingerprint (the GPU can scatter them) so each
  partition's slice of the table fits in cache and one CPU thread owns it.
  Which wins depends on level widths, the duplicate share and depth:
  estimate each from the measurements before building.
- **Use what is known before and during a run.** Before: the packed state
  size, the largest successor count and symmetry are exact at compile
  time; reachable counts, level widths and the duplicate share are not,
  short of running the check. A state that packs into few enough bits
  for one bit per possible state to fit in RAM needs no hashing at all,
  only a bitmap. During: widths and the duplicate share change smoothly,
  so the last levels forecast the next. Across runs: a model checked on
  every change repeats, so the last run's per-level rows forecast this
  one (profile-guided optimization); a smaller instance of the same spec
  previews the shape in seconds.
- **Place each level by its width.** A thin level runs on the CPU cores
  with no launch; a wide one goes to the GPU. Find the crossover from the
  measured launch cost.
- **A read-only GPU filter in front of CPU inserts.** The GPU probes the
  visited set without writing and drops what is certainly there; the CPU
  commits only the survivors. It needs no GPU atomics. A stale or torn
  read may only ever say "not found", never "found": compare the whole
  key, and treat any doubt as a survivor.
- **Speculate only when a side would idle.** The GPU may expand candidates
  the CPU has not yet confirmed as new and discard the work if they turn
  out to be duplicates. With most candidates duplicates this wastes more
  than it saves, unless the GPU is otherwise waiting.
- **Mind the two kinds of core.** Performance and efficiency cores differ
  severalfold; a table shared across both is paced by the slow ones.

**The shape to aim at is a database's** (George, 2026-12-02: "we should
just take the database lesson"). The spec and its bounds are the query;
the visited set is the storage layer, in one form; the deduplication
designs are operators over it, interchangeable like join methods; the
per-level choice is the optimizer, fed by compile-time facts, the run so
far and the last run's profile; the per-level profile is EXPLAIN; the
overrides are hints. Whatever plan runs, the answer is the same. Two
lessons databases paid for apply: optimizers fail on estimates, so decide
from the exact counts each level hands over (adaptive query execution)
and use compile-time facts only for per-state machinery; and pinned hints
go stale, so the profile says when an override overrules the choice the
engine would have made.

**Build the profiler first.** None of this can be chosen by guessing. The
backend prints, behind a flag, one row per level: its width, candidates
generated, duplicates dropped at each stage, and the time in each step on
each side (expand, hand-over, deduplicate, launch and wait). Add
`os_signpost` intervals for the same steps so Instruments (Metal System
Trace, CPU counters) lines up with them. Every structural hypothesis in
`LOG.tsv` cites the rows that motivated it.

### Constraints to design around

- **Atomics.** Metal's 32-bit atomics have the full set, including a weak
  compare-and-swap that may fail spuriously. Its 64-bit atomics have only
  `atomic_max_explicit` and `atomic_min_explicit`: device memory only,
  recent Apple GPUs only, returning nothing, with no atomic load, so a
  claim made with them is read back in a later kernel (MSL specification
  §6.16.4.6; check the Metal Feature Set Tables and this Mac's GPU family
  before relying on them). Before Metal 4.1 every atomic is
  `memory_order_relaxed`.
- **One model source.** Each model exists once, as the generated Rust.
  The generator has no target-neutral form: it builds Rust expression text
  where it stages each construct (about 370 `format!` sites across
  `gen/src/stage.rs`, `ty.rs`, `emit.rs` and `act.rs`), so a second emitter
  inside it is the radical route. Start from the generated file instead:
  compile it to something Metal loads (rust-gpu to SPIR-V, then naga or
  SPIRV-Cross), or translate it, since it keeps to a small subset (`u64`
  words, wrapping arithmetic, shifts, `count_ones`, `trailing_zeros`,
  branches, bounded loops, fixed arrays). Per-model hand-written shaders
  are out.
- **A language-neutral engine.** The engine's only input is the generated
  state machine: the packed state, `successors`, `fingerprint` and
  `invariants_hold`. Nothing in the backend, the adapters or the
  acceptance test may depend on TLA+ or TLC beyond that interface and the
  reference counts, because a second front end is planned on the same
  engine: Veil models, the Lean stack the frontier is moving to (George,
  2026-12-02: "we are not locked into TLA+ ... we mostly need to redo the
  frontend"). Write the interface down in `metal/DESIGN.md`.
- **Build time is part of the loop.** warpspec's runner cache is keyed on
  the generated Rust together with the driver sources
  (`docs/architecture.md`), so every change to the engine recompiles every
  model. Measured on this Mac (2026-12-02, 16 threads, machine busy): a
  CPU runner compiles in 5 to 7 s cold and 2 to 3 s after a driver edit,
  so about 10 to 15 s for the inner test's five models. That is
  affordable; shader compilation and new engine crates may change it. The
  acceptance test prints build time apart from run time for every check.
  Build the Metal engine split from the start, since it is new code and
  the split costs nothing yet (George, 2026-12-02: "if it is cheap to do
  then why not?"): compile each model once, keyed on its generated Rust
  alone, behind the batch interface the language-neutral constraint
  already asks for (expand a batch of states, fingerprint a batch);
  compile the engine once per candidate; cache compiled Metal shaders by
  their source. Leave upstream's CPU runner as it is, where the same
  split would mean restructuring its hot loop. If building still passes a
  third of the inner test, fix that before climbing. Cargo with that
  split is enough: sccache cannot cache binaries or linked crates, Cargo's shared cache has not shipped, and Bazel or
  Buck2 would add a second build to an upstream Cargo workspace for a
  cache the split already gives (assessed 2026-12-02).
- **What the user touches** (George, 2026-12-02: "limit the search space
  as much as possible for the user without taking the power away"). Every
  strategy gives the same exact result, so none is the user's to choose.
  The contract is one command with no new required flag, `warpspec check
  Spec.tla`, with selection automatic. Above it sit three optional
  layers (progressive disclosure): the per-level profile as the
  explanation of what was chosen and why, with an early warning when
  growth says the run will not fit in memory; overrides that force a
  design or cap memory, for experts and for this task's own prototypes
  and tests, never needed for a correct or fast run; and the engine
  interface for front ends. The user's own controls stay where they are:
  the model's bounds in its config, and a memory and time budget.
  Upstream today makes the user size the visited table and the frontier
  buffers by hand (`--slots`, `--frontier`) and pick the device (`--cpu`,
  `--gpu`). On Metal the engine sizes them itself from RAM and from the
  growth it sees level by level, growing at the level barrier, and picks
  the device; the flags stay as overrides. A wrong hand size must never
  be the reason a run stops.
- **Large buffers.** Size structures against this Mac's RAM. Buffers past
  4 GB need 64-bit indexing everywhere.
- **Scope.** Safety checking, as on NVIDIA: invariants, deadlock,
  evaluation errors, and counterexample traces through the host's existing
  CPU replay. Liveness, the spill tier and remote runs stay as they are.

### Phase 0: build the acceptance test, then stop

The acceptance test lives in `metal/accept/` with its reference files in `metal/refs/`.
`metal/accept/run inner <runner>` and `metal/accept/run full <runner>` print
PASS or FAIL per check and exit nonzero on any FAIL: the acceptance test is **green**
or **red**, nothing between. Before anything else the acceptance test verifies that
`metal/accept` and `metal/refs` match the tag `accept-v1`, and refuses to run
when they differ.

The acceptance test owns every generator, oracle and clock. The backend supplies only
adapters, as subcommands of the host binary:

- `gen-metal-bfs --model M`: the search, printing `gen-gpu-bfs`'s JSON plus
  `extra.levels`, one `[depth, count, sum, xor]` per BFS level: the count,
  wrapping sum and XOR of `fingerprint(state)` over the level's new states,
  computed on the host from the frontier the GPU produced, by code under
  `metal/accept/`.
- `metal-set --capacity N --keys FILE --rounds R`: runs the backend's own
  deduplication, whatever does that job (GPU kernels, CPU threads or
  both), sized for N distinct keys, on the `u64` keys in FILE, in the
  batches FILE marks (batches stand for BFS levels), each key submitted R
  times within its batch. It prints, per key, how many submissions were
  told "new" and whether the key is a member afterwards.
- `metal-fp --model M --states FILE`: the shader's fingerprint of each
  state in FILE.

**Inner test** (every candidate; target under two minutes, and measure it):

1. *Set test* (model-based testing; the reference model is a hash set).
   Keys are built to collide: a few values per 16-bit limb, so many share
   halves and limbs; duplicates within and across batches; capacities from
   8 keys up, filled to the limit. Across all batches exactly one
   submission of each key is "new", every submitted key is a member, and
   nothing else is. A capacity too small for its keys reports the named
   error. Seeds are fixed, and a failure prints its seed.
2. *Fingerprint check* (differential testing against the host's
   `fingerprint`): random and structured states of each inner-test model,
   bit for bit.
3. *Model runs* (differential testing against TLC and the CPU path): five
   models of 1 to 40 million states covering the four benchmark families,
   with and without SYMMETRY, each run once. Totals equal TLC's; every
   level's digest equals the CPU path's.
4. *Verdicts* (positive controls): each `trace_*` fixture, three corpus
   models with a violated invariant and one regress fixture with an
   evaluation error report that verdict by name and print the CPU path's
   counterexample trace byte for byte.
5. *Error paths*: each bounded resource the backend has, made too small,
   stops the run with its named error. A run that succeeds with fewer
   states is red.

**Full test** (only a candidate that is inner-green and improved the
score, and at the end):

6. *Corpus*: every model in `results/gen/sweep-check.tsv` that passes on
   the CPU with under 250 KB of generated Rust, and the `specs/regress/`
   fixtures that size allows, minus the held-out fifth. Totals or verdict
   equal the reference.
7. *Scale*: the largest score-set model, with buffers past 4 GB. Totals
   equal the reference, and digests equal the CPU path's.
8. *Validation*: two inner-test models with `MTL_DEBUG_LAYER=1` and
   `MTL_SHADER_VALIDATION=1`, clean.

**References**, in order: TLC's logs and counts under `results/` (the
lookup `xtask/src/verify.rs` uses); the committed GPU results under
`results/gpu/`; the unmodified CPU path, for digests and traces. Where
upstream's CPU and NVIDIA drivers report differently (the order of a
level's errors, `docs/architecture.md` "Errors and refusals"), list each
such model in `metal/refs/EXCEPTIONS.md` with the result Metal must match
and why. A model whose CPU counts vary between two runs (a 64-bit
fingerprint collision makes the survivor a race) leaves the acceptance test.

**The score.** The score set is the largest committed configuration of each
benchmark family (EWD998, LamportMutex, PaxosCommit, KeyValueStore) whose
CPU run fits in half this Mac's RAM. The acceptance test times whole-process wall
clock itself, on a prebuilt binary and a warm second run, and takes the
geometric mean over the set. The runner's own `seconds` is logged, never
scored.

**Held out.** A fifth of the corpus, chosen once by a seeded shuffle, and
two benchmark models for timing are listed in `metal/refs/HOLDOUT` and run
only by George at acceptance.

**Prove the acceptance test** before anyone relies on it. With the CPU path wrapped as
the runner, and the CPU path's table behind `metal-set`, the inner and full
tests are green. Then each of these broken stand-ins turns its named check red:

| Stand-in | Check that must go red |
| --- | --- |
| Totals off by one | model runs |
| A different verdict | verdicts |
| One state replaced by another of its level, every count unchanged | model runs, by digest |
| Keys compared on their low 32 bits | set test |
| A non-atomic insert | set test or model runs |
| A fingerprint with one shift changed | fingerprint check |
| A too-small capacity that drops states and succeeds | error paths |

Phase 0 is done when `metal/accept/PROOF.md` shows those results and the
inner test's wall time, the score set and holdout are listed, the commit is
tagged `accept-v1`, and you have stopped for George.

### Phase 1: choose the design, then make it correct

1. **Measure this machine.** On two score-set models: how the CPU path's
   time on all cores splits between generating successors and
   fingerprints, deduplicating, and handling frontiers; the GPU's raw rate
   at generating and fingerprinting alone, with no deduplication; the rate
   of random 8-byte reads and writes over a multi-gigabyte buffer from the
   CPU cores and from the GPU; the cost of one GPU launch; the
   distribution of level widths. These numbers bound every design.
2. **Bake off at least three structurally different designs**, each built
   only far enough to pass the inner test's run of one model and be timed.
   The three to build, in this order, with the priors behind the order
   (reasoned 2026-12-02, not measured; overturn them with numbers):
   - *GPU generates, CPU inserts*, then with a read-only GPU filter in
     front. The simplest correct design, since the CPU has the 64-bit
     compare-and-swap, and the first correct backend to have. With
     prefetching, sixteen cores can keep enough lookups in flight to
     approach the memory bus's limit, so the GPU is not needed for
     lookups, only to remove duplicates before them.
   - *Radix-partitioned table.* The expected winner on large models: the
     same lookups, landing in cache. More machinery (partition buffers,
     uneven partitions).
   - *Sort and merge* (delayed duplicate detection, with sorted runs).
     Needs no atomics and suits a GPU sort; expected to win on wide,
     shallow models and lose on deep ones.
   An all-GPU table built from 32-bit atomics, the direct translation of
   the NVIDIA engine, is optional: it has the hardest correctness
   argument and uses nothing this machine adds. Build it only as a
   baseline, or if the measurements say the GPU's lookups are cheaper
   than the CPU's. Speculative expansion comes last, if a side idles.
   The finished engine may choose per level by its width (thin levels on
   the CPU, wide ones on the winning design) but keeps at most two
   deduplication paths, because every path multiplies the mutation
   testing. Both paths write one form of visited set (a table, or sorted
   runs): switching the form mid-run costs a pass over everything found
   so far. The precedent for choosing per level is direction-optimizing
   breadth-first search (Beamer, 2012).
   As a ceiling for every table design: the memory bus's bytes per second
   divided by one cache line per lookup; compare each prototype with it.
3. **Write `metal/DESIGN.md`**: the measurements, each prototype's time
   and where it went, the design chosen and why, and the measurement that
   would change the choice.
4. **Complete the chosen design** until the inner and full tests are
   green. Speed does not count yet.

Then:

- **Mutation testing of the acceptance test.** List every site of these kinds in the
  backend: each atomic operation; each point where work hands over between
  kernels or between GPU and CPU (a wait, a buffer swap or reset); each
  buffer index and capacity check; each key or fingerprint comparison. For each
  site make one mutant that weakens it (non-atomic, wait removed, index
  off by one or cut to 32 bits, comparison on part of the key). Every
  mutant turns the inner test red through the intended check, not an
  unrelated crash, in each of three runs. Record sites, mutants and the
  check that caught each in `metal/MUTANTS.tsv`. A surviving mutant is a
  gap in the acceptance test: stop and report it.
- **If the insert takes more than one atomic step per key**, write its
  protocol once as a Rust function over an atomics trait and model-check it
  with loom: three threads, the smallest structure that still collides,
  colliding and duplicate keys; exactly one "new" per distinct key, every
  key a member. A single-step or sort-based design skips this.

Phase 1 is done when `DESIGN.md` compares at least three designs by
measurement, both tests are green, `MUTANTS.tsv` has no survivor, and the
score of this first correct backend is logged beside the CPU path's on the
same models.

### Phase 2: climb

Each iteration takes one **candidate** against the **incumbent**, the best
backend so far:

1. Write the hypothesis in one line: what changes, and why it should be
   faster. Profile before guessing (Metal System Trace, GPU counters).
   warpspec's own history says the large wins are structural: one emit
   site was worth 7× on LamportMutex on NVIDIA.
2. Make the one change.
3. Run the inner test. Red: revert and log.
4. Time candidate and incumbent alternately, three runs each per score-set
   model, on mains power with no thermal throttle reported
   (`pmset -g therm`). The candidate wins by at least 3% on the geometric
   mean and loses no model by more than 10%. Otherwise revert and log.
5. Run the full test. Red: revert and log. Green: the candidate becomes the
   incumbent; commit it.
6. Append a row to `metal/LOG.tsv` (commit, hypothesis, inner, score,
   full, kept or reverted) and update `metal/NOTES.md`: what is known, what
   failed and why, the next hypotheses in order. A new session starts by
   reading both.

At least one iteration in five tests a structural hypothesis: a different
division of a level between GPU and CPU, a different deduplication, a
different layout. It may take several commits on a side branch and is
judged as one candidate once its inner test is green. Tuning alone only
polishes the design the climb started from.

Rerun the mutation testing whenever the deduplication or the hand-overs
within a level change, and at the end.

**Several lines at once** (the island model of evolutionary search; George,
2026-12-02: "evolutionary/pareto style ... to keep the diversity"). The
climb may keep up to three lines alive, one per design that survived the
bake-off, each a branch in its own worktree with its own incumbent,
`LOG.tsv` and `NOTES.md`. Writing code and running correctness checks may
overlap across lines; timing may not: this Mac has one GPU and one memory
bus, so every scored timing runs alone, through one queue. All worktrees
share one build cache.
Every ten iterations, compare the lines on three measures: the score, the
time on the largest model, and peak memory. A line that another line
beats on all three is closed, with its last commit and the reason in
`LOG.tsv`; an idea that worked in one line may be tried in another as an
ordinary candidate. The first climb may run as one line; say in the
report which it was.

Stop when ten candidates in a row are reverted, when George says so, or at
the kill bar: after fifteen iterations, a backend still slower than the CPU
path on all cores of this Mac is reported as it stands, a negative result.

### Rules

- Adopt before building (George, 2026-12-02: "find and leverage all the
  available high quality toolings before rebuilding the wheels"). Before
  writing a component, look for a maintained tool or library that does the
  job, and record in `metal/DESIGN.md`, per component, what was found,
  what was used, and why anything was built instead. Leads to evaluate,
  checked 2026-12-02 only as far as noted: `objc2-metal` for Metal from
  Rust (`metal-rs` is deprecated in its favor); rust-gpu to SPIR-V, then
  naga or SPIRV-Cross to Metal Shading Language, for the generated Rust
  (wgpu itself hides Metal's 64-bit atomics and shared buffers, so it is
  unlikely to fit as the host); Metal's `MTLCounterSampleBuffer`,
  Instruments through `xctrace` and `os_signpost` for profiling;
  `cargo-mutants` for the Rust side of mutation testing; loom and
  proptest; published GPU sort, scan and partition kernels (MLX's Metal
  kernels, Metal Performance Shaders; not checked) and the hashing schemes
  of GPUexplore 3.0 for the deduplication designs; `MTLBinaryArchive`
  to cache compiled GPU pipelines, so a rerun never recompiles a kernel
  (not checked); profile-guided optimization of the engine binary as a
  Phase 2 candidate.
  A component built here whose lead above has no recorded verdict is
  unfinished: the first Phase 1 run wrote its own sort and partition
  kernels without weighing MLX's, so that verdict is owed before more
  work lands on them.
- The acceptance test is fixed after `accept-v1`. If a check seems wrong, stop and
  report the evidence; George re-tags.
- Every model in the acceptance test runs in full. A skipped, filtered or timed-out check is
  red.
- The CPU path, the generator's semantics and the NVIDIA path stay as they
  are, apart from the Metal emit target and the digest output.
- Work inside the fork's folder, without `sudo`, with build output kept out
  of iCloud-synced folders.

### Report

On stopping, write `metal/REPORT.md`: the design reached and the two or
three hypotheses from `LOG.tsv` that mattered, and where it departs from
the NVIDIA design and why; each check by its method and
bounds (model-based testing of the set, with seeds and capacities;
differential testing against TLC and the CPU path, with models and sizes;
mutation testing, with sites and survivors; model checking with loom and
its bounds, or not done); the score set's times beside the CPU path's on
this Mac and the published RTX 5090 times; the largest state graph run,
the memory it took, its time beside the CPU path's, and whether it is past
what 32 GB of VRAM holds; and what is still clearly wrong or improvable.

