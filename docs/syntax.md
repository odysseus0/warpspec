# The Rust TLA+ front end

`syntax/` is `warpspec-syntax`, a TLA+ front end written in Rust that needs no Java at run time. It is a port of SANY, the parser and semantic analyzer in the [TLA+ tools](https://github.com/tlaplus/tlaplus) (rev `40a7882`, the `tla2tools.jar` v1.8.0 that the oracle scripts use). The goal is to accept and reject exactly the specs SANY does. The generator in `gen/` does not use it yet.

The crate holds the lexer, the parser and the semantic graph generator; level checking (`sema/level.rs`) is the remaining part of SANY's semantic pass. `warpspec_syntax::parse(module, src)` returns the module's syntax tree (`warpspec_syntax::ast`) or the first error. Errors carry SANY's line and column, where a tab advances the column to the next multiple of 8. As in SANY, a lexical error counts only if the parser gets that far, so a syntax error earlier in the module is the one reported. Two constructs that SANY's parser accepts but its semantic pass rejects, a bare bracket such as `[TRUE]` and an operator as a fairness action, fail with the semantic phase, but only once the whole module has parsed, so a later syntax error still comes first.

## What the parser follows

The parser is hand-written, but each rule follows a production of SANY's JavaCC grammar (`javacc/tla+.jj`), including the places where that grammar is unusual:

- **Tokens.** The longest match wins, and a tie goes to the token SANY declares first. `WF_` and `SF_` split off the front of an identifier. An identifier must contain a letter, so `1_000` is not one. Proof-step labels such as `<1>2.`, `<+>` and `<*>` are tokens. Comments nest. Text before the first `---- MODULE` line is skipped, and lexing stops at the `====` that closes the outermost module, so PlusCal and other text after it is never read.
- **Definition boundaries.** Before each definition, SANY's `belchDEF` scans ahead to the next `==` and inserts a marker in front of the left-hand side, which is how `A == x  B == y` splits into two definitions. The port inserts the same marker at the same points.
- **Operators.** Expressions go through SANY's operator stack, which gives each operator a precedence range (`ops.rs` copies SANY's table). Overlapping ranges with no rule between them are errors, as in SANY: `a /\ b \/ c`, `a = b = c` and `a => b => c` all fail to parse. `-` is unary or binary by position. `\X` takes any number of operands. Function application `f[x]` and record selection `r.f` are postfix operations.
- **Bulleted lists.** A `/\` or `\/` (or `∧`, `∨`) where an expression can start opens a list at its column. Another bullet in the same column continues the list, and any token at or left of the column ends it. As in SANY, every token of an item must sit right of its bullet.
- **Proofs.** Theorems, `ASSUME`/`PROVE`, proof steps with their levels, `USE`/`HIDE`/`BY`, `PICK`, `TAKE`, `WITNESS`, `HAVE`, `CASE`, `SUFFICES`, `QED`, `OBVIOUS` and `OMITTED` all parse. Step numbers take SANY's canonical form: `<*>` and `<+>` become the proof's level, so `BY <*>a` names `<1>a` inside a level-1 proof. Each step also keeps its number as written, which SANY's semantic pass checks.
- **Spellings.** Where SANY tests how a token is spelled rather than which operator it is, the port does too: `\X` may not be an operator argument but `×` may, and `{a \in S : b}` is an error but `{a ∈ S : b}` is not.
- **Unicode.** The unicode forms of the operators SANY accepts (`∧`, `∈`, `≜`, `⟨`, ...) lex as their ASCII forms. `ℕ`, `ℤ` and `ℝ` are identifiers.

## Semantic analysis

`warpspec_syntax::check_file(path, library)` loads the root module and every module it extends or instantiates, then runs SANY's `Generator` over each file in dependency order (`sema/generate.rs` and `sema/generate/*.rs`). The generator builds the semantic graph of `sema/graph.rs`, one node per SANY semantic node, and reports SANY's semantic errors with SANY's locations and messages. Like SANY, it stops at the first module with errors, and it drops an error already reported at the same place.

The port keeps the parts of SANY that decide orders and node identities, since the graph is compared with SANY's:

- **Symbol tables.** Each outermost module's context starts as a copy of the built-in operators, as `SymbolTable` does. A context mirrors SANY's `java.util.Hashtable`, keys hashing as Java strings, so views that SANY enumerates in hash order (an instantiated module's definitions, its declarations) come out in the same order. Inner modules get an empty context on top of the enclosing scopes.
- **Selectors.** `I(a)!Op(b)`, `Def!lab!2`, `<1>3!<<` and the other `!` forms go through a port of `selectorToNode`, which turns a selection with parameters into an application of a `LAMBDA` over them.
- **Odd behavior.** Where SANY's behavior is surprising, the port copies it and says so in a comment: for example, a RECURSIVE definition's parameter check looks only at the last parameter, and an error at a node without a location is reported in the `--TLA+ BUILTINS--` pseudo-module.

To check modules and print SANY-style verdicts, run:

```sh
cargo build --release -p warpspec-syntax --example check
TLA_LIBRARY=third_party/CommunityModules/modules:tools/tlapm-lib \
  target/release/examples/check M.tla ...
```

It prints `file`, `accept` or `reject` and the first error, one line per file. `CHECK_ALL=1` adds every error and `CHECK_DUMP=1` adds the graph dump that the parity harness compares with SANY's XMLExporter. Over the 711 modules of `results/syntax/sany-parity.tsv`, the verdicts agree with SANY on 695. Of the 16 that differ, 15 are modules SANY accepts that use a module written after the root module in the same file (`*_TTrace_*` files and `BufferedRandomAccessFile`); SANY reads those modules, but lexing stops at the root module's end, so the loader reports them missing. The last one is `x''`, which SANY rejects only in level checking.

## Tests

`cargo test -p warpspec-syntax` runs `syntax/tests/parse.rs`. It parses the 63 fixture modules under `syntax/tests/fixtures/parse` and checks that exactly the 22 that SANY's parser rejects fail to parse. It also checks a set of small modules against the verdict, phase and error position SANY gives for each. It also parses the 21 standard modules in `syntax/stdlib`, which are copies of those in `tla2tools.jar`. A few fixtures parse but fail SANY's semantic checks, such as `x''` or `-` with no `Integers` in scope.

It also runs `syntax/tests/sema.rs`, which checks the fixtures under `syntax/tests/fixtures/sema` and the parse fixtures that fail semantic checks against SANY: every semantic error SANY reports for the rejected ones, with location and message, and for the accepted ones the size of the graph and selected entries of its dump. `PrecPrimePrime` (`x''`) passes the generator; SANY rejects it with a level error.

The level checker (`syntax/src/sema/level.rs`), a port of SANY's `levelCheck` methods, has unit tests that build small semantic graphs by hand and check the levels, Leibniz flags and level errors SANY gives for the same TLA+ text: a parameter used at action level, primed and `ENABLED` parameters, `[]` of an action, a variable in an `ASSUME`, a recursive operator with a primed argument, a definition shared across a recursive section, and an `INSTANCE` of a non-constant module.

To parse any set of modules and time it, run:

```sh
cargo build --release -p warpspec-syntax --example parse
target/release/examples/parse $(find -L corpus/examples specs third_party/CommunityModules tools/tlapm-lib -name '*.tla')
```

On the 681 modules in `specs/`, the tlaplus/Examples checkout, CommunityModules and the TLAPS library, the parser fails on 3 Examples modules that SANY's parser also rejects (they mix `SUBSET` and `\` without parentheses) and takes about half a second.
