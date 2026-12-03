//! TLC's model configuration files (`.cfg`)
//!
//! A config is a sequence of sections, each a keyword followed by its entries:
//!
//! | Keyword | Entries |
//! |---|---|
//! | `CONSTANT`, `CONSTANTS` | `X = v`, `X = [M] v`, `X <- Y`, `X <- [M] Y` |
//! | `INIT`, `NEXT`, `SPECIFICATION`, `SYMMETRY`, `VIEW`, `ALIAS` | one name |
//! | `INVARIANT(S)`, `PROPERTY`/`PROPERTIES`, `CONSTRAINT(S)`, `ACTION_CONSTRAINT(S)`, `POSTCONDITION`, `_PERIODIC` | names |
//! | `CHECK_DEADLOCK` | `TRUE` or `FALSE` |
//!
//! A value `v` is an integer (possibly negative), a string, `TRUE`, `FALSE`, a model value
//! (any other name), or a set `{...}` or tuple `<<...>>` of values separated by commas.
//! Comments are TLA+'s `\*` and nested `(* *)`. A section keyword starts a section only where
//! an entry could start, so `S = {NEXT}` is the set of the model value `NEXT`. A section given
//! twice adds to the first; a single-name section given twice keeps the last name. `TYPE` and
//! `TYPE_CONSTRAINT`, which TLC still reads but no longer uses, are refused

use std::fmt;
use std::path::Path;

use crate::diag::{Diagnostic, Phase, Range};

/// A parsed config
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Config {
    /// `SPECIFICATION`: the temporal formula to check
    pub specification: Option<Name>,
    /// `INIT`: the initial predicate
    pub init: Option<Name>,
    /// `NEXT`: the next-state action
    pub next: Option<Name>,
    /// The `CONSTANT` entries, in order
    pub constants: Vec<Constant>,
    /// `INVARIANT(S)`, in order
    pub invariants: Vec<Name>,
    /// `PROPERTY`/`PROPERTIES`, in order
    pub properties: Vec<Name>,
    /// `CONSTRAINT(S)`: state constraints, in order
    pub constraints: Vec<Name>,
    /// `ACTION_CONSTRAINT(S)`, in order
    pub action_constraints: Vec<Name>,
    /// `SYMMETRY`: the symmetry set
    pub symmetry: Option<Name>,
    /// `VIEW`: the state view
    pub view: Option<Name>,
    /// `ALIAS`: the operator TLC writes a trace's states through
    pub alias: Option<Name>,
    /// `POSTCONDITION`: properties of the finished search, in order
    pub postconditions: Vec<Name>,
    /// `_PERIODIC`: operators TLC evaluates periodically during the search, in order
    pub periodic: Vec<Name>,
    /// `CHECK_DEADLOCK`, when given; see [`Config::check_deadlock`]
    pub deadlock: Option<bool>,
}

impl Config {
    /// Whether TLC checks for deadlock: `CHECK_DEADLOCK`'s value, `true` when not given
    pub fn check_deadlock(&self) -> bool {
        self.deadlock.unwrap_or(true)
    }

    /// The values `X = v` with no module scope, in order
    pub fn values(&self) -> impl Iterator<Item = (&Name, &Value)> {
        self.constants.iter().filter_map(|c| match c {
            Constant::Value {
                name,
                module: None,
                value,
            } => Some((name, value)),
            _ => None,
        })
    }

    /// The replacements `X <- Y` with no module scope, as (X, Y), in order
    pub fn replacements(&self) -> impl Iterator<Item = (&Name, &Name)> {
        self.constants.iter().filter_map(|c| match c {
            Constant::Replace {
                name,
                module: None,
                by,
            } => Some((name, by)),
            _ => None,
        })
    }

    /// The values `X = [M] v`, as (M, X, v), in order
    pub fn scoped_values(&self) -> impl Iterator<Item = (&Name, &Name, &Value)> {
        self.constants.iter().filter_map(|c| match c {
            Constant::Value {
                name,
                module: Some(module),
                value,
            } => Some((module, name, value)),
            _ => None,
        })
    }

    /// The replacements `X <- [M] Y`, as (M, X, Y), in order
    pub fn scoped_replacements(&self) -> impl Iterator<Item = (&Name, &Name, &Name)> {
        self.constants.iter().filter_map(|c| match c {
            Constant::Replace {
                name,
                module: Some(module),
                by,
            } => Some((module, name, by)),
            _ => None,
        })
    }
}

/// A name in a config, with where it is
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Name {
    /// The name as written
    pub name: String,
    /// Where it is
    pub range: Range,
}

impl Name {
    /// The name as written
    pub fn as_str(&self) -> &str {
        &self.name
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)
    }
}

impl PartialEq<str> for Name {
    fn eq(&self, other: &str) -> bool {
        self.name == other
    }
}

impl PartialEq<&str> for Name {
    fn eq(&self, other: &&str) -> bool {
        self.name == *other
    }
}

/// One entry of a `CONSTANT` section
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Constant {
    /// `X = v`, or `X = [M] v`: the value v for the constant X, or with a module scope, for
    /// module M's definition X wherever M is extended or instantiated
    Value {
        /// X
        name: Name,
        /// M, when scoped
        module: Option<Name>,
        /// v
        value: Value,
    },
    /// `X <- Y`, or `X <- [M] Y`: the constant or definition X replaced by the definition Y,
    /// with a module scope, only module M's X
    Replace {
        /// X
        name: Name,
        /// M, when scoped
        module: Option<Name>,
        /// Y
        by: Name,
    },
}

impl Constant {
    /// The constant or definition the entry gives a value or replacement for
    pub fn name(&self) -> &Name {
        match self {
            Constant::Value { name, .. } | Constant::Replace { name, .. } => name,
        }
    }
}

/// A value in a config
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Value {
    /// An integer
    Int(i64),
    /// A string
    Str(String),
    /// `TRUE` or `FALSE`
    Bool(bool),
    /// A model value: a name that equals only itself
    Model(String),
    /// `{a, b}`, members in the order written
    Set(Vec<Value>),
    /// `<<a, b>>`
    Tuple(Vec<Value>),
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list = |f: &mut fmt::Formatter<'_>, open: &str, items: &[Value], close: &str| {
            f.write_str(open)?;
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{item}")?;
            }
            f.write_str(close)
        };
        match self {
            Value::Int(n) => write!(f, "{n}"),
            Value::Str(s) => write!(f, "{s:?}"),
            Value::Bool(b) => f.write_str(if *b { "TRUE" } else { "FALSE" }),
            Value::Model(m) => f.write_str(m),
            Value::Set(items) => list(f, "{", items, "}"),
            Value::Tuple(items) => list(f, "<<", items, ">>"),
        }
    }
}

/// Parses the config text `src`; `file` names it in errors
pub fn parse(file: &str, src: &str) -> Result<Config, Diagnostic> {
    let tokens = lex(src).map_err(|(range, message)| error(file, range, message))?;
    Parser {
        tokens,
        pos: 0,
        config: Config::default(),
    }
    .config()
    .map_err(|(range, message)| error(file, range, message))
}

/// Reads and parses the config in `path`, named in errors by its file name
pub fn parse_file(path: &Path) -> Result<Config, Diagnostic> {
    let file = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let src = std::fs::read_to_string(path).map_err(|err| {
        Diagnostic::new(
            Phase::Config,
            file.clone(),
            None,
            format!("cannot read {}: {err}", path.display()),
        )
    })?;
    parse(&file, &src)
}

fn error(file: &str, range: Range, message: String) -> Diagnostic {
    Diagnostic::new(Phase::Config, file.to_owned(), Some(range), message)
}

/// A token's kind
#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Num(String),
    Str(String),
    /// `=`, `<-`, `[`, `]`, `{`, `}`, `<<`, `>>`, `,`, `-`
    Sym(&'static str),
    Eof,
}

impl fmt::Display for Tok {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Tok::Ident(s) | Tok::Num(s) => f.write_str(s),
            Tok::Str(s) => write!(f, "{s:?}"),
            Tok::Sym(s) => f.write_str(s),
            Tok::Eof => f.write_str("the end of the file"),
        }
    }
}

struct Token {
    tok: Tok,
    range: Range,
}

const SYMBOLS: &[&str] = &["<<", ">>", "<-", "=", "[", "]", "{", "}", ",", "-"];

type Error = (Range, String);

fn lex(src: &str) -> Result<Vec<Token>, Error> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let (mut i, mut line, mut col) = (0usize, 1u32, 1u32);
    let at = |line: u32, col: u32, end: u32| Range {
        begin_line: line,
        begin_col: col,
        end_line: line,
        end_col: end,
    };
    // advances over chars[i..j], tracking the line and column
    let advance = |i: &mut usize, j: usize, line: &mut u32, col: &mut u32| {
        while *i < j {
            if chars[*i] == '\n' {
                *line += 1;
                *col = 1;
            } else {
                *col += 1;
            }
            *i += 1;
        }
    };
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if c.is_whitespace() {
            let j = i + 1;
            advance(&mut i, j, &mut line, &mut col);
        } else if c == '\\' && next == Some('*') {
            let end = chars[i..]
                .iter()
                .position(|&c| c == '\n')
                .map_or(chars.len(), |n| i + n);
            advance(&mut i, end, &mut line, &mut col);
        } else if c == '(' && next == Some('*') {
            let (start_line, start_col) = (line, col);
            let mut depth = 0usize;
            let mut j = i;
            loop {
                match (chars.get(j), chars.get(j + 1)) {
                    (Some('('), Some('*')) => {
                        depth += 1;
                        j += 2;
                    }
                    (Some('*'), Some(')')) => {
                        depth -= 1;
                        j += 2;
                        if depth == 0 {
                            break;
                        }
                    }
                    (Some(_), _) => j += 1,
                    (None, _) => {
                        return Err((
                            at(start_line, start_col, start_col + 1),
                            "unterminated comment".to_owned(),
                        ));
                    }
                }
            }
            advance(&mut i, j, &mut line, &mut col);
        } else if c.is_ascii_alphanumeric() || c == '_' {
            let mut j = i;
            while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_') {
                j += 1;
            }
            let text: String = chars[i..j].iter().collect();
            let tok = if text.bytes().all(|b| b.is_ascii_digit()) {
                Tok::Num(text)
            } else {
                Tok::Ident(text)
            };
            let width = (j - i) as u32;
            out.push(Token {
                tok,
                range: at(line, col, col + width - 1),
            });
            advance(&mut i, j, &mut line, &mut col);
        } else if c == '"' {
            let (start_line, start_col) = (line, col);
            let mut j = i + 1;
            let mut s = String::new();
            loop {
                match chars.get(j) {
                    Some('"') => break,
                    Some('\\') => {
                        s.push(match chars.get(j + 1) {
                            Some('n') => '\n',
                            Some('t') => '\t',
                            Some('r') => '\r',
                            Some('f') => '\u{c}',
                            Some(&other) => other,
                            None => break,
                        });
                        j += 2;
                    }
                    Some('\n') | None => {
                        return Err((
                            at(start_line, start_col, start_col),
                            "unterminated string".to_owned(),
                        ));
                    }
                    Some(&other) => {
                        s.push(other);
                        j += 1;
                    }
                }
            }
            let width = (j + 1 - i) as u32;
            out.push(Token {
                tok: Tok::Str(s),
                range: at(line, col, col + width - 1),
            });
            let end = j + 1;
            advance(&mut i, end, &mut line, &mut col);
        } else if let Some(sym) = SYMBOLS.iter().find(|s| {
            s.chars()
                .enumerate()
                .all(|(k, ch)| chars.get(i + k) == Some(&ch))
        }) {
            let width = sym.len() as u32;
            out.push(Token {
                tok: Tok::Sym(sym),
                range: at(line, col, col + width - 1),
            });
            let j = i + sym.len();
            advance(&mut i, j, &mut line, &mut col);
        } else {
            return Err((at(line, col, col), format!("unexpected character {c:?}")));
        }
    }
    out.push(Token {
        tok: Tok::Eof,
        range: at(line, col, col),
    });
    Ok(out)
}

/// The sections a keyword opens
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Section {
    Constants,
    Init,
    Next,
    Specification,
    Invariants,
    Properties,
    Constraints,
    ActionConstraints,
    Symmetry,
    View,
    Alias,
    Postcondition,
    Periodic,
    CheckDeadlock,
}

fn section(keyword: &str) -> Option<Section> {
    Some(match keyword {
        "CONSTANT" | "CONSTANTS" => Section::Constants,
        "INIT" => Section::Init,
        "NEXT" => Section::Next,
        "SPECIFICATION" => Section::Specification,
        "INVARIANT" | "INVARIANTS" => Section::Invariants,
        "PROPERTY" | "PROPERTIES" => Section::Properties,
        "CONSTRAINT" | "CONSTRAINTS" => Section::Constraints,
        "ACTION_CONSTRAINT" | "ACTION_CONSTRAINTS" => Section::ActionConstraints,
        "SYMMETRY" => Section::Symmetry,
        "VIEW" => Section::View,
        "ALIAS" => Section::Alias,
        "POSTCONDITION" => Section::Postcondition,
        "_PERIODIC" => Section::Periodic,
        "CHECK_DEADLOCK" => Section::CheckDeadlock,
        _ => return None,
    })
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    config: Config,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn peek_at(&self, k: usize) -> &Tok {
        &self.tokens[(self.pos + k).min(self.tokens.len() - 1)].tok
    }

    fn bump(&mut self) -> &Token {
        let t = &self.tokens[self.pos];
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        t
    }

    fn unexpected<T>(&self, wanted: &str) -> Result<T, Error> {
        let t = self.peek();
        Err((t.range, format!("expected {wanted}, found {}", t.tok)))
    }

    fn is(&self, sym: &str) -> bool {
        matches!(self.peek().tok, Tok::Sym(s) if s == sym)
    }

    fn expect(&mut self, sym: &str) -> Result<(), Error> {
        if self.is(sym) {
            self.bump();
            Ok(())
        } else {
            self.unexpected(&format!("`{sym}`"))
        }
    }

    fn name(&mut self) -> Result<Name, Error> {
        match &self.peek().tok {
            Tok::Ident(s) => {
                let name = Name {
                    name: s.clone(),
                    range: self.peek().range,
                };
                self.bump();
                Ok(name)
            }
            _ => self.unexpected("a name"),
        }
    }

    fn config(mut self) -> Result<Config, Error> {
        let mut current: Option<Section> = None;
        loop {
            let token = self.peek();
            let range = token.range;
            match &token.tok {
                Tok::Eof => return Ok(self.config),
                Tok::Ident(word) if section(word).is_some() => {
                    let opened = section(word).expect("checked above");
                    self.bump();
                    current = Some(opened);
                    if opened == Section::CheckDeadlock {
                        let value = self.name()?;
                        self.config.deadlock = Some(match value.as_str() {
                            "TRUE" => true,
                            "FALSE" => false,
                            _ => {
                                return Err((
                                    value.range,
                                    format!(
                                        "CHECK_DEADLOCK takes TRUE or FALSE, not {}",
                                        value.name
                                    ),
                                ));
                            }
                        });
                    }
                }
                Tok::Ident(word) if word == "TYPE" || word == "TYPE_CONSTRAINT" => {
                    return Err((range, format!("the {word} section is not supported")));
                }
                Tok::Ident(_) => match current {
                    None => return self.unexpected("a section keyword such as INIT or CONSTANTS"),
                    Some(Section::CheckDeadlock) => {
                        return self.unexpected("a section keyword after CHECK_DEADLOCK's value");
                    }
                    Some(Section::Constants) => {
                        let entry = self.constant()?;
                        self.config.constants.push(entry);
                    }
                    Some(s) => {
                        let name = self.name()?;
                        let config = &mut self.config;
                        match s {
                            Section::Init => config.init = Some(name),
                            Section::Next => config.next = Some(name),
                            Section::Specification => config.specification = Some(name),
                            Section::Symmetry => config.symmetry = Some(name),
                            Section::View => config.view = Some(name),
                            Section::Alias => config.alias = Some(name),
                            Section::Invariants => config.invariants.push(name),
                            Section::Properties => config.properties.push(name),
                            Section::Constraints => config.constraints.push(name),
                            Section::ActionConstraints => config.action_constraints.push(name),
                            Section::Postcondition => config.postconditions.push(name),
                            Section::Periodic => config.periodic.push(name),
                            Section::Constants | Section::CheckDeadlock => {
                                unreachable!("handled above")
                            }
                        }
                    }
                },
                _ => return self.unexpected("a name or a section keyword"),
            }
        }
    }

    /// `[M]` before a value or a replacement's name
    fn scope(&mut self) -> Result<Option<Name>, Error> {
        let scoped = self.is("[")
            && matches!(self.peek_at(1), Tok::Ident(_))
            && matches!(self.peek_at(2), Tok::Sym("]"));
        if !scoped {
            return Ok(None);
        }
        self.bump();
        let module = self.name()?;
        self.bump();
        Ok(Some(module))
    }

    fn constant(&mut self) -> Result<Constant, Error> {
        let name = self.name()?;
        if self.is("<-") {
            self.bump();
            let module = self.scope()?;
            let by = self.name()?;
            return Ok(Constant::Replace { name, module, by });
        }
        self.expect("=")?;
        let module = self.scope()?;
        let value = self.value()?;
        Ok(Constant::Value {
            name,
            module,
            value,
        })
    }

    fn value(&mut self) -> Result<Value, Error> {
        let range = self.peek().range;
        let int = |digits: &str, negative: bool| -> Result<Value, Error> {
            let text = if negative {
                format!("-{digits}")
            } else {
                digits.to_owned()
            };
            text.parse()
                .map(Value::Int)
                .map_err(|_| (range, format!("the number {text} does not fit in 64 bits")))
        };
        match self.peek().tok.clone() {
            Tok::Num(digits) => {
                self.bump();
                int(&digits, false)
            }
            Tok::Sym("-") => {
                self.bump();
                match self.peek().tok.clone() {
                    Tok::Num(digits) => {
                        self.bump();
                        int(&digits, true)
                    }
                    _ => self.unexpected("a number after `-`"),
                }
            }
            Tok::Str(s) => {
                self.bump();
                Ok(Value::Str(s))
            }
            Tok::Ident(s) => {
                self.bump();
                Ok(match s.as_str() {
                    "TRUE" => Value::Bool(true),
                    "FALSE" => Value::Bool(false),
                    _ => Value::Model(s),
                })
            }
            Tok::Sym(open @ ("{" | "<<")) => {
                self.bump();
                let close = if open == "{" { "}" } else { ">>" };
                let mut items = Vec::new();
                if !self.is(close) {
                    loop {
                        items.push(self.value()?);
                        if self.is(",") {
                            self.bump();
                        } else if self.is(close) {
                            break;
                        } else {
                            return self.unexpected(&format!("`,` or `{close}` in a value"));
                        }
                    }
                }
                self.bump();
                Ok(if open == "{" {
                    Value::Set(items)
                } else {
                    Value::Tuple(items)
                })
            }
            _ => self.unexpected("a value"),
        }
    }
}
