//! TLC model configs: every config in the repo's specs and corpus parses, representative ones
//! parse to the exact entries TLC reads, and malformed ones fail at the right place

use std::fs;
use std::path::{Path, PathBuf};

use warpspec_syntax::Phase;
use warpspec_syntax::cfg::{self, Config, Constant, Name, Value};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the crate is in the repository")
        .to_path_buf()
}

fn configs(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries =
        fs::read_dir(dir).unwrap_or_else(|err| panic!("cannot read {}: {err}", dir.display()));
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            configs(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "cfg") {
            out.push(path);
        }
    }
}

fn parse_repo(path: &str) -> Config {
    cfg::parse_file(&repo().join(path)).unwrap_or_else(|err| panic!("{path}: {err}"))
}

fn names(list: &[Name]) -> Vec<&str> {
    list.iter().map(Name::as_str).collect()
}

fn name(n: &Option<Name>) -> Option<&str> {
    n.as_ref().map(Name::as_str)
}

fn model(m: &str) -> Value {
    Value::Model(m.to_owned())
}

/// Every entry as text, `X = v`, `X = [M] v`, `X <- Y` or `X <- [M] Y`
fn entries(config: &Config) -> Vec<String> {
    config
        .constants
        .iter()
        .map(|c| match c {
            Constant::Value {
                name,
                module: None,
                value,
            } => format!("{name} = {value}"),
            Constant::Value {
                name,
                module: Some(m),
                value,
            } => format!("{name} = [{m}] {value}"),
            Constant::Replace {
                name,
                module: None,
                by,
            } => format!("{name} <- {by}"),
            Constant::Replace {
                name,
                module: Some(m),
                by,
            } => format!("{name} <- [{m}] {by}"),
        })
        .collect()
}

#[test]
fn every_repo_config_parses() {
    let root = repo();
    let mut files = Vec::new();
    for dir in ["specs", "corpus/examples"] {
        configs(&root.join(dir), &mut files);
    }
    assert!(
        files.len() >= 400,
        "expected the corpus's configs, found {} (is corpus/examples checked out?)",
        files.len()
    );
    let failed: Vec<String> = files
        .iter()
        .filter_map(|f| cfg::parse_file(f).err().map(|e| e.to_string()))
        .collect();
    assert_eq!(failed, Vec::<String>::new());
    // only the configs with no entries at all, which TLC runs to check ASSUMEs, parse empty
    let mut empty: Vec<String> = files
        .iter()
        .filter(|f| cfg::parse_file(f).unwrap() == Config::default())
        .map(|f| f.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    empty.sort();
    assert_eq!(
        empty,
        [
            "BlockDagTest.cfg",
            "PrintValues.cfg",
            "SmokeEWD998_SC.cfg",
            "TheoremTuple.cfg",
            "TransitiveClosure.cfg",
        ]
    );
}

#[test]
fn substitutions_and_scoped_replacements() {
    let c = parse_repo("specs/regress/SubstScope.cfg");
    assert_eq!(entries(&c), ["Seq <- Short", "Step <- [SubstCounter] Two"]);
    assert_eq!(
        c.replacements()
            .map(|(x, y)| (x.as_str(), y.as_str()))
            .collect::<Vec<_>>(),
        [("Seq", "Short")]
    );
    assert_eq!(
        c.scoped_replacements()
            .map(|(m, x, y)| (m.as_str(), x.as_str(), y.as_str()))
            .collect::<Vec<_>>(),
        [("SubstCounter", "Step", "Two")]
    );
    assert_eq!(name(&c.init), Some("Init"));
    assert_eq!(name(&c.next), Some("Next"));
    assert_eq!(names(&c.invariants), ["Inv"]);
    assert_eq!(c.deadlock, Some(false));
    assert!(!c.check_deadlock());
    // the name's range is where it is written: `  Step <-[SubstCounter] Two` on line 3
    let (module, step, two) = c.scoped_replacements().next().unwrap();
    assert_eq!(
        (
            step.range.begin_line,
            step.range.begin_col,
            step.range.end_col
        ),
        (3, 3, 6)
    );
    assert_eq!((module.range.begin_col, module.range.end_col), (11, 22));
    assert_eq!((two.range.begin_col, two.range.end_col), (25, 27));
}

#[test]
fn scoped_values_and_keyword_model_values() {
    let c = parse_repo("specs/regress/ScopedBoth.cfg");
    assert_eq!(
        entries(&c),
        [
            "Tag = {NEXT, INIT}",
            "Val <- [ScopedBothLib] One",
            "Other = [ScopedBothLib] 2",
            "Val = [ScopedBothLib] 5",
        ]
    );
    // a section keyword inside a value is a model value, not a new section
    assert_eq!(
        c.values()
            .map(|(x, v)| (x.as_str(), v.clone()))
            .collect::<Vec<_>>(),
        [("Tag", Value::Set(vec![model("NEXT"), model("INIT")]))]
    );
    assert_eq!(
        c.scoped_values()
            .map(|(m, x, v)| (m.as_str(), x.as_str(), v.clone()))
            .collect::<Vec<_>>(),
        [
            ("ScopedBothLib", "Other", Value::Int(2)),
            ("ScopedBothLib", "Val", Value::Int(5)),
        ]
    );
    assert_eq!(name(&c.init), Some("Init"));
    assert_eq!(c.deadlock, None);
    assert!(c.check_deadlock());
}

#[test]
fn model_values_symmetry_and_trailing_comments() {
    let c = parse_repo("specs/sym/Paxos/MCPaxos.cfg");
    assert_eq!(name(&c.specification), Some("Spec"));
    assert_eq!(
        entries(&c),
        [
            "a1 = a1",
            "a2 = a2",
            "a3 = a3",
            "v1 = v1",
            "v2 = v2",
            "Acceptor <- MCAcceptor",
            "Value <- MCValue",
            "Quorum <- MCQuorum",
            "Ballot <- MCBallot",
            "None = None",
            "Ballot <- [Voting] MCBallot",
        ]
    );
    assert_eq!(names(&c.invariants), ["Inv1", "Inv2", "Inv3", "Inv4"]);
    assert_eq!(names(&c.properties), ["VotingSpecBar"]);
    assert_eq!(name(&c.symmetry), Some("MCSymmetry"));
}

#[test]
fn trace_config_sections() {
    let c = parse_repo("corpus/examples/specifications/ewd998/EWD998ChanTrace.cfg");
    assert_eq!(name(&c.specification), Some("TraceSpec"));
    assert_eq!(entries(&c), ["N <- TraceN"]);
    assert_eq!(name(&c.view), Some("TraceView"));
    assert_eq!(names(&c.action_constraints), ["TraceNextConstraint"]);
    assert_eq!(names(&c.postconditions), ["TraceAccepted"]);
    // the file ends without a newline after the alias
    assert_eq!(name(&c.alias), Some("TraceAlias"));
}

#[test]
fn periodic_section() {
    let c = parse_repo("corpus/examples/specifications/CCF/tla/consensus/SIMccfraft.cfg");
    assert_eq!(names(&c.periodic), ["Periodically"]);
    assert_eq!(c.deadlock, Some(false));
    assert!(names(&c.properties).contains(&"CommittedLogAppendOnlyProp"));
}

#[test]
fn values_of_every_kind() {
    let src = r#"
(* a (* nested *) comment *)
CONSTANTS
  N = 3 \* a trailing comment
  M = -12
  S = "a \"quoted\" \\ string\n"
  B = FALSE
  E = {}
  T = <<1, <<>>, {a, b}, "x">>
  F <- G
INVARIANT Inv1 Inv2
INVARIANTS Inv3
CONSTRAINT Bound
ACTION_CONSTRAINTS Step
CHECK_DEADLOCK TRUE
INIT Init1
INIT Init2
"#;
    let c = cfg::parse("Test.cfg", src).unwrap();
    assert_eq!(
        c.values()
            .map(|(x, v)| (x.as_str(), v.clone()))
            .collect::<Vec<_>>(),
        [
            ("N", Value::Int(3)),
            ("M", Value::Int(-12)),
            ("S", Value::Str("a \"quoted\" \\ string\n".to_owned())),
            ("B", Value::Bool(false)),
            ("E", Value::Set(vec![])),
            (
                "T",
                Value::Tuple(vec![
                    Value::Int(1),
                    Value::Tuple(vec![]),
                    Value::Set(vec![model("a"), model("b")]),
                    Value::Str("x".to_owned()),
                ])
            ),
        ]
    );
    assert_eq!(entries(&c).last().map(String::as_str), Some("F <- G"));
    // a section given twice adds to the first; a single-name one keeps the last
    assert_eq!(names(&c.invariants), ["Inv1", "Inv2", "Inv3"]);
    assert_eq!(names(&c.constraints), ["Bound"]);
    assert_eq!(names(&c.action_constraints), ["Step"]);
    assert_eq!(name(&c.init), Some("Init2"));
    assert_eq!(c.deadlock, Some(true));
}

/// The error for `src`: its message and where it starts
fn error(src: &str) -> (String, Option<(u32, u32)>) {
    let err = cfg::parse("Bad.cfg", src).expect_err("the config is malformed");
    assert_eq!(err.phase, Phase::Config);
    assert_eq!(err.module, "Bad.cfg");
    (err.message, err.range.map(|r| (r.begin_line, r.begin_col)))
}

#[test]
fn malformed_configs_fail_where_they_go_wrong() {
    let cases: &[(&str, &str, (u32, u32))] = &[
        (
            "CONSTANT Val = {1 2}\n",
            "expected `,` or `}` in a value, found 2",
            (1, 19),
        ),
        (
            "Init\n",
            "expected a section keyword such as INIT or CONSTANTS, found Init",
            (1, 1),
        ),
        ("CONSTANTS\n  N 3\n", "expected `=`, found 3", (2, 5)),
        ("CONSTANTS N = \"open\n", "unterminated string", (1, 15)),
        (
            "INIT Init ; NEXT Next\n",
            "unexpected character ';'",
            (1, 11),
        ),
        (
            "CHECK_DEADLOCK maybe\n",
            "CHECK_DEADLOCK takes TRUE or FALSE, not maybe",
            (1, 16),
        ),
        (
            "CHECK_DEADLOCK FALSE Next\n",
            "expected a section keyword after CHECK_DEADLOCK's value, found Next",
            (1, 22),
        ),
        ("TYPE T\n", "the TYPE section is not supported", (1, 1)),
        (
            "CONSTANT N = 99999999999999999999\n",
            "the number 99999999999999999999 does not fit in 64 bits",
            (1, 14),
        ),
        (
            "CONSTANT N = -x\n",
            "expected a number after `-`, found x",
            (1, 15),
        ),
        ("CONSTANT N <- 3\n", "expected a name, found 3", (1, 15)),
        ("(* open\nINIT Init\n", "unterminated comment", (1, 1)),
        (
            "CONSTANT N = {1,\n",
            "expected a value, found the end of the file",
            (2, 1),
        ),
    ];
    for &(src, message, at) in cases {
        assert_eq!(error(src), (message.to_owned(), Some(at)), "{src:?}");
    }
}

#[test]
fn unreadable_file() {
    let err = cfg::parse_file(Path::new("/nonexistent/Missing.cfg")).unwrap_err();
    assert_eq!(err.phase, Phase::Config);
    assert_eq!(err.module, "Missing.cfg");
    assert_eq!(err.range, None);
    assert!(
        err.message
            .starts_with("cannot read /nonexistent/Missing.cfg")
    );
}
