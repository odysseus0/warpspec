# Moving `gen/` from `tla-mc` to `warpspec-syntax`

This guide maps each use of the `tla-mc` crate (0.2.2) in `gen/src` to `warpspec-syntax`, so the swap can be done mechanically. `warpspec_syntax::lower` builds the same expression tree `tla-mc`'s parser built, with the same type and variant names, so the generator's evaluator (`stage.rs`, `act.rs`, `liveness.rs`) needs only its imports changed. Most of the work is in the loader (`main.rs` `load`), the parameterized-instance pass (`pinst.rs`) and the cfg reader (`cfg.rs`), where the workarounds for `tla-mc`'s parser go away.

## Imports

| `tla-mc` | `warpspec-syntax` |
| --- | --- |
| `tla_mc::ast::{Ast, Bound, Def, PathEl, Module, Instance, Decl}` | `warpspec_syntax::lower::{Ast, Bound, Def, PathEl, Module, Instance, Decl}` |
| `tla_mc::compile::children` | `warpspec_syntax::lower::children` |
| `tla_mc::compile::map_children` | `warpspec_syntax::lower::map_children` |
| `tla_mc::instance::{expand, Expanded}` | `warpspec_syntax::lower::{expand, Expanded}` |
| `tla_mc::parser::CfgVal` | `warpspec_syntax::cfg::Value` |
| `tla_mc::parser::Cfg`, `parse_cfg` | `warpspec_syntax::cfg::{Config, parse, parse_file}` |
| `tla_mc::lexer::{lex_module, Tok, Token}`, `parser::Parser::module` | `warpspec_syntax::check_file` then `lower::lower` (no token-level access) |

Files that touch `tla_mc`: `act.rs`, `bundled.rs`, `liveness.rs` and `stage.rs` (types, `children` and `map_children` only); `main.rs`, `pinst.rs` and `cfg.rs` (as below).

## The tree

`lower::Ast`, `Bound`, `Def` and `PathEl` have `tla-mc`'s variants and fields. `Def` still has exactly `name`, `params`, `op_arity` and `body`, so the places that build one (`main.rs` theorems, `cfg::scope_value`, `pinst`) compile unchanged. `Ast` also derives `PartialEq`. The same names mean the same things: `$unbounded` (`lower::UNBOUNDED`) for unbounded `CHOOSE` and quantifiers, `$decimal` (`lower::DECIMAL`), `$l`/`$r` lambdas for an operator passed as an argument, `f!app($arg)` plus `f` for every function definition (`FUNCTION_APP`, `FUNCTION_ARG`), and `T!:` (`THEOREM_STATEMENT`) for `THEOREM T == e`. `children` and `map_children` visit children in `tla-mc`'s order, including `SetMap`'s body before its sets.

What changes:

- `Instance` gains `params` (a parameterized instance's parameters, in order) and `local`.
- `Module` gains `inner`, the modules nested in it, each lowered on its own. `gen` never saw nested modules; `check_file` resolves names in them.
- Operators keep SANY's canonical spelling, except for the synonyms `lower::spelling` folds into `tla-mc`'s (`#`, `<=`, `>=`, `<=>`, `\cup`, `\cap`, `\X`, `/\`, `\/`, `~`). Two operators `tla-mc` could not lex now come through as written: `\cdot` is `Bin("\\cdot", ..)` and Bitwise's `|` is `Bin("|", ..)`, with a definition named `|`.
- A qualified name with arguments on any part, `P(a)!Op(b)`, is `Apply("P!Op", [a, b])`, the form `pinst::rewrite` produced, but under the instance's own name rather than `P/1`.
- A LET-level `INSTANCE M` (no WITH, no parameters) is brought to module level as an `Instance` named `I!`; one with WITH or parameters fails to lower.

## Loading a spec

Replace `main.rs`'s `load` front half (reading the file, `rewrite_cdot`, `lex_module`, the `|` rewrite, `end_theorem_statements`, `pinst::rewrite`, `Parser::module`) with one `check_file` call, then lower each module it loaded:

```rust
use warpspec_syntax::{Library, check_file, lower};

let mut library = Library::new(args.lib.clone());
for (name, src) in bundled::all() {
    library = library.with_module(name, src);
}
let checked = check_file(&args.spec, &library);
if !checked.accepted() {
    // every error, SANY's message and location
    bail!(checked.errors().iter().map(ToString::to_string).collect::<Vec<_>>().join("\n"));
}
let mut lowered = Vec::new();
for file in checked.sources() {
    if STANDARD.contains(&&*file.name) {
        continue; // the generator evaluates these natively, as before
    }
    lowered.push(lower::lower(&file.module).map_err(|e| eyre!("{e}"))?);
}
```

- **Order.** `sources()` lists every module once, dependencies first, the root module last. Each `SourceFile` has `name`, the parsed `module` and `standard`, which is true only for the 21 modules built into the crate (`syntax/stdlib`). `gen`'s own recursion over `extends` and `instances` can then look modules up by name in `lowered` instead of reading files.
- **Search order.** `Library` looks in the root module's directory, then each library directory (`--lib`), then the in-memory modules from `with_module`, then the standard modules. That is `gen`'s order ("a spec or --lib copy wins" over a built-in module); a bundled module also wins over a standard module of the same name, so `gen`'s `Bags` (with `EXTENDS TLC`) and CommunityModules' `Json` replace SANY's. `bundled.rs` needs a public iterator over `SOURCES` for the loop above.
- **Proof modules.** `gen` never loads the modules in its `STANDARD` list. `check_file` loads every module the spec names, and `TLAPS`, `NaturalsInduction`, `WellFoundedInduction`, `FiniteSetTheorems`, `SequenceTheorems`, `SequencesExtTheorems` and `FunctionTheorems` are not built into `warpspec-syntax`. Bundle them from `tools/tlapm-lib` with `with_module`, as the CommunityModules are; otherwise a spec that extends `TLAPS` fails with a missing module.
- **Rejections.** SANY's semantic and level errors now come from `check_file`. A missing or unparsable module is an error there, where `gen` skipped an INSTANCE it could not load (`note: INSTANCE M not loaded`); TLC also stops on such a spec. `gen`'s `Rejected` checks (an implicit substitution with nothing to substitute, a variable substituted by an operator with arguments, a parameter that redeclares a name, a name defined twice) are SANY errors too; keep them until a regress spec shows `check_file` reports each one, then delete them.
- **Resolved facts.** `checked.spec()` (`resolved::Spec`) answers questions `gen` now works out from the tree: each definition's arity, parameters, level and whether it is LOCAL or RECURSIVE, each instance's explicit and implicit substitutions with their levels, and each module's constants, variables and assumptions. Use it where `gen` reimplements SANY (for example the `visible`/`implicit` scan in `load`, or `pinst::action_level`).

## What to delete

| `gen` code | Why it goes |
| --- | --- |
| `main.rs` `rewrite_cdot`, `act::CDOT = "\\oslash"`, `Uses::{cdot, oslash}` text flags and the "`\cdot` and `\oslash`" bail | `\cdot` lowers to `Bin("\\cdot", ..)`. Set `act::CDOT` to `"\\cdot"`, and compute `uses.cdot` by walking the lowered tree for that `Bin` (the TLC note at `main.rs` `g.cdot` stays). |
| the `|` → `\ominus` token rewrite, `Uses::{bar, ominus}` and the "`|` and `\ominus`" bail | `|` lowers to `Bin("|", ..)`, defined as `|`. Rename `bundled.rs`'s native `("Bitwise", "\\ominus", ..)` and `stage.rs`'s `"\\ominus"` match to `"|"`. |
| `end_theorem_statements` | The parser reads proofs, so a theorem's statement never runs into its proof. |
| `pinst::rewrite`, `count_args`, `arity_name` (`P/n`) and the `params.keys().rsplit_once('/')` checks | Parameters are `Instance::params`; the `Params` map is `m.instances.iter().filter(|i| !i.params.is_empty()).map(|i| (i.name.clone(), i.params.clone()))`. SANY rejects a name defined twice and a call with the wrong number of arguments, so no `/n` suffix is needed to tell arities apart. |
| `cfg.rs` `instance_params`, which reads `/n` out of `P/2!Q/1!X` | Sum `params.len()` of the instances named by each prefix of the qualified name, from the `Instance`s `gen` expanded. |
| `cfg.rs` `SECTIONS`, `take_scopes` and `skip_value` | `Config` keeps the module of each `X = [M] v` (`Constant::Value { module: Some(M), .. }`), and `scoped_values()` lists them. |
| `main.rs` `cfg_cv` | Same shape over `cfg::Value` (`Int`, `Str`, `Bool`, `Model`, `Set`, `Tuple`). |

## The cfg

`cfg::parse(file, src)` (or `parse_file(path)`) returns a `Config` or a `Diagnostic` with the config's line and column (`Phase::Config`). Each name is a `cfg::Name`, which keeps its range and compares equal to a `str`.

| `tla_mc::parser::Cfg` / `gen::cfg::Cfg` | `cfg::Config` |
| --- | --- |
| `spec`, `init`, `next` | `specification`, `init`, `next` (`Option<Name>`) |
| `invariants`, `properties`, `constraints`, `action_constraints` | same names, `Vec<Name>` |
| `symmetry`, `view`, `alias` | same names, `Option<Name>` |
| `check_deadlock: bool` | `check_deadlock()`, true unless `CHECK_DEADLOCK FALSE` (`deadlock: Option<bool>` keeps what was written) |
| `constants: Vec<(String, CfgVal)>` | `values()`: `(&Name, &Value)` for each unscoped `X = v` |
| `substitutions: Vec<(String, String)>` | `replacements()`: `(&Name, &Name)` for each unscoped `X <- Y` |
| `scoped_substitutions: Vec<(M, X, Y)>` | `scoped_replacements()`: `(&Name, &Name, &Name)` |
| `gen::cfg::Cfg::scoped_values` (`ScopedValue { module, name, value }`) | `scoped_values()`: `(&Name, &Name, &Value)` as (M, X, v) |
| (none) | `postconditions`, `periodic` (`_PERIODIC`) |

`constants` keeps every entry in file order, if `gen` needs the interleaving. Behavior differences to carry over deliberately:

- `POSTCONDITION` and `_PERIODIC` now parse instead of failing. `gen` does not evaluate them, so refuse a config that lists either (the 7 corpus configs `tla-mc` could not read, such as `EWD998ChanTrace.cfg` and `SIMccfraft.cfg`, then fail with that message instead of a parse error).
- `TYPE` and `TYPE_CONSTRAINT` are refused, as TLC refuses them.
- `CHECK_DEADLOCK` takes only `TRUE` or `FALSE`.
- The members of a set or tuple must be separated by commas, which `gen`'s `skip_value` already demanded.
- A single-name section given twice (`INIT A` then `INIT B`) keeps the last name; a list section given twice appends.

On the 438 configs under `specs/` and `corpus/examples` that `tla-mc` reads, `Config` holds the same entries.

## Differences in the lowered tree

Lowering every module `tla-mc` also parses (613 of the corpus's 663) gives the same definitions for 529. The others differ where `tla-mc` was wrong:

- **Proofs.** In 124 definitions `tla-mc` read past a theorem's statement into its proof (`<1>1` taken as `<`, `1`, `>`), even with `end_theorem_statements`; the statement now ends where the proof starts. 25 modules gain `T!:` definitions for theorems `tla-mc` lost.
- **`+` and `-`.** SANY gives binary `-` (11) a higher precedence than `+` (10), so `a + b - c` is `a + (b - c)`, where `tla-mc` built `(a + b) - c`. On integers the value is the same.
- **Strings.** A string with non-ASCII characters, such as `"▵"` in CCF's `MCAliases`, holds those characters, where `tla-mc` made each UTF-8 byte a character (`"â\u{96}µ"`); 3 modules change.

47 modules that `tla-mc` failed on now lower, and the 2 that only `warpspec-syntax` rejects (`BlockingQueuePoisonPill`, `SIMccfraft`: `SUBSET` and `\` without parentheses) are rejected by SANY as well. Every spec SANY accepts in the repository (622 root modules, 3867 modules with their dependencies) lowers without error; `syntax/tests/lower.rs` checks this.
