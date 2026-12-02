//! Finding, reading and parsing the files of a spec, as SANY's `modanalyzer` does
//!
//! A root file names other modules in EXTENDS and INSTANCE. A name that an inner module of the
//! same file answers needs no file; any other name is looked up as `Name.tla` in the root
//! file's directory, then in each library directory, then among the standard modules built
//! into this crate. The files come back dependencies first, the order SANY analyzes them in

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::ast::{self, DefKind, Unit};
use crate::diag::{Diagnostic, Phase};
use crate::{Library, parser};

/// The standard modules of `tla2tools.jar`, which SANY finds when no directory has them
const STANDARD_MODULES: &[(&str, &str)] = &[
    ("Bags", include_str!("../../stdlib/Bags.tla")),
    ("FiniteSets", include_str!("../../stdlib/FiniteSets.tla")),
    ("Integers", include_str!("../../stdlib/Integers.tla")),
    ("Json", include_str!("../../stdlib/Json.tla")),
    ("Naturals", include_str!("../../stdlib/Naturals.tla")),
    (
        "Randomization",
        include_str!("../../stdlib/Randomization.tla"),
    ),
    ("RealTime", include_str!("../../stdlib/RealTime.tla")),
    ("Reals", include_str!("../../stdlib/Reals.tla")),
    ("Sequences", include_str!("../../stdlib/Sequences.tla")),
    ("TLC", include_str!("../../stdlib/TLC.tla")),
    ("TLCExt", include_str!("../../stdlib/TLCExt.tla")),
    ("Toolbox", include_str!("../../stdlib/Toolbox.tla")),
    ("_CBORTrace", include_str!("../../stdlib/_CBORTrace.tla")),
    ("_DotTrace", include_str!("../../stdlib/_DotTrace.tla")),
    ("_JsonTrace", include_str!("../../stdlib/_JsonTrace.tla")),
    ("_Possible", include_str!("../../stdlib/_Possible.tla")),
    (
        "_TLAPlusCounterExample",
        include_str!("../../stdlib/_TLAPlusCounterExample.tla"),
    ),
    (
        "_TLCActionTrace",
        include_str!("../../stdlib/_TLCActionTrace.tla"),
    ),
    ("_TLCTESpec", include_str!("../../stdlib/_TLCTESpec.tla")),
    ("_TLCTrace", include_str!("../../stdlib/_TLCTrace.tla")),
    (
        "_TLCTracePlain",
        include_str!("../../stdlib/_TLCTracePlain.tla"),
    ),
];

/// One parsed file
#[derive(Debug)]
pub struct SourceFile {
    /// The outermost module's name, which is also the file's stem
    pub name: Rc<str>,
    /// The outermost module
    pub module: ast::Module,
    /// Whether it is one of the standard modules built into this crate
    pub standard: bool,
}

/// Reads and parses the module in `path` and every file it depends on, returning them
/// dependencies first and the root last, or the errors that stopped loading
pub fn load(path: &Path, library: &Library) -> Result<Vec<SourceFile>, Vec<Diagnostic>> {
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    let root_dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut loader = Loader {
        dirs: std::iter::once(root_dir)
            .chain(library.dirs().iter().cloned())
            .collect(),
        state: HashMap::new(),
        order: Vec::new(),
        errors: Vec::new(),
    };
    let src = match fs::read_to_string(path) {
        Ok(src) => src,
        Err(err) => {
            return Err(vec![Diagnostic::new(
                Phase::Load,
                stem,
                None,
                format!("cannot read {}: {err}", path.display()),
            )]);
        }
    };
    loader.visit_source(&stem, &src, false);
    if loader.errors.is_empty() {
        Ok(loader.order)
    } else {
        Err(loader.errors)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Visit {
    InProgress,
    Done,
}

struct Loader {
    dirs: Vec<PathBuf>,
    state: HashMap<Rc<str>, Visit>,
    order: Vec<SourceFile>,
    errors: Vec<Diagnostic>,
}

impl Loader {
    fn visit_name(&mut self, name: &str, importer: &str) {
        match self.state.get(name) {
            Some(Visit::Done) => return,
            Some(Visit::InProgress) => {
                self.errors.push(Diagnostic::new(
                    Phase::Load,
                    importer.to_owned(),
                    None,
                    format!("circular dependency among .tla files involving module {name}"),
                ));
                return;
            }
            None => {}
        }
        match self.find(name) {
            Some((src, standard)) => self.visit_source(name, &src, standard),
            None => self.errors.push(Diagnostic::new(
                Phase::Load,
                importer.to_owned(),
                None,
                format!("cannot find source file for module {name} imported in module {importer}"),
            )),
        }
    }

    fn find(&self, name: &str) -> Option<(String, bool)> {
        for dir in &self.dirs {
            if let Ok(src) = fs::read_to_string(dir.join(format!("{name}.tla"))) {
                return Some((src, false));
            }
        }
        STANDARD_MODULES
            .iter()
            .find(|(standard, _)| *standard == name)
            .map(|(_, src)| ((*src).to_owned(), true))
    }

    fn visit_source(&mut self, name: &str, src: &str, standard: bool) {
        let name: Rc<str> = Rc::from(name);
        self.state.insert(name.clone(), Visit::InProgress);
        let module = match parser::parse(src) {
            Ok(module) => module,
            Err(err) => {
                self.errors.push(Diagnostic::new(
                    err.phase,
                    name.to_string(),
                    err.range,
                    err.message,
                ));
                self.state.insert(name, Visit::Done);
                return;
            }
        };
        if *module.name.name != *name {
            self.errors.push(Diagnostic::new(
                Phase::Load,
                name.to_string(),
                Some(module.name.range),
                format!(
                    "file name '{name}' does not match the name '{}' of the top level module it contains",
                    module.name.name
                ),
            ));
            self.state.insert(name, Visit::Done);
            return;
        }
        let mut needed = Vec::new();
        external_names(&module, &[], &mut needed);
        for dep in needed {
            self.visit_name(&dep, &name);
        }
        self.state.insert(name.clone(), Visit::Done);
        self.order.push(SourceFile {
            name,
            module,
            standard,
        });
    }
}

/// Collects the names `module` and its inner modules need from other files, given the names
/// of the inner modules visible where `module` is defined: SANY resolves an EXTENDS against
/// those, and an INSTANCE against those and the inner modules defined before the first
/// top-level INSTANCE of the same name
fn external_names(module: &ast::Module, visible: &[Rc<str>], out: &mut Vec<Rc<str>>) {
    let mut push = |name: &Rc<str>| {
        if !out.contains(name) {
            out.push(name.clone());
        }
    };
    for ext in &module.extends {
        if !visible.contains(&ext.name) {
            push(&ext.name);
        }
    }
    let mut inner_seen: Vec<Rc<str>> = Vec::new();
    let mut first_instance: Vec<(Rc<str>, bool)> = Vec::new();
    for unit in &module.units {
        let instance = match unit {
            Unit::Module(inner) => {
                let mut inner_visible = visible.to_vec();
                inner_visible.extend(inner_seen.iter().cloned());
                external_names(inner, &inner_visible, out);
                inner_seen.push(inner.name.name.clone());
                continue;
            }
            Unit::Instance { instance, .. } => instance,
            Unit::Def(ast::Def {
                kind: DefKind::Instance { instance, .. },
                ..
            }) => instance,
            _ => continue,
        };
        let name = &instance.module.name;
        if !first_instance.iter().any(|(seen, _)| seen == name) {
            first_instance.push((name.clone(), inner_seen.contains(name)));
        }
    }
    let mut push = |name: &Rc<str>| {
        if !out.contains(name) {
            out.push(name.clone());
        }
    };
    for instantiated in &module.instantiated {
        let name = &instantiated.name;
        let internal = first_instance
            .iter()
            .any(|(seen, internal)| seen == name && *internal);
        if !visible.contains(name) && !internal {
            push(name);
        }
    }
}
