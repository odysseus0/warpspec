//! `cargo xtask verify sany-parity`: runs SANY (a dev-time oracle from `tools/tla2tools.jar`)
//! and the `warpspec-syntax` front end over every TLA+ module in the repo and compares their
//! accept/reject verdicts and, for modules both accept, the normalized semantic dumps

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, UNIX_EPOCH};

use color_eyre::eyre::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use warpspec_syntax::{Library, check_file};

use crate::util::{Waited, capture};
use crate::verify::sany_xml;

/// The directories swept, relative to the repo root; missing ones are skipped
pub const ROOTS: &[&str] = &[
    "corpus/examples",
    "specs",
    "third_party/CommunityModules",
    "tools/tlapm-lib",
    "syntax/stdlib",
    "syntax/tests/fixtures",
];

/// The module search path both front ends get, after the root module's directory
pub const LIBRARY: &[&str] = &["third_party/CommunityModules/modules", "tools/tlapm-lib"];

/// The parity TSV's header
pub const HEADER: &str = "file\tsany\trust\tverdict\tstructure\tdetail";

/// Options for [`sany_parity`]
#[derive(Debug)]
pub struct ParityOpts {
    /// Check these files instead of sweeping [`ROOTS`]
    pub files: Vec<PathBuf>,
    /// Keep only files whose repo-relative path contains one of these
    pub only: Vec<String>,
    /// SANY runs at once
    pub jobs: usize,
    /// Ignore and overwrite cached SANY results
    pub no_cache: bool,
    /// The limit on each JVM run
    pub timeout: Duration,
    /// The output TSV
    pub tsv: PathBuf,
}

/// What SANY said about one module
#[derive(Clone, Debug, Serialize, Deserialize)]
struct SanyRun {
    verdict: SanyVerdict,
    /// SANY's report for rejected modules, without the per-file progress lines
    report: String,
    /// XMLExporter's output for accepted modules, or why it failed
    xml: Option<Result<String, String>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum SanyVerdict {
    Accept,
    Reject,
    Timeout,
}

impl SanyVerdict {
    fn label(self) -> &'static str {
        match self {
            Self::Accept => "accept",
            Self::Reject => "reject",
            Self::Timeout => "timeout",
        }
    }
}

enum RustRun {
    Accept(Vec<String>),
    Reject(String),
    Panic(String),
}

impl RustRun {
    fn label(&self) -> &'static str {
        match self {
            Self::Accept(_) => "accept",
            Self::Reject(_) => "reject",
            Self::Panic(_) => "panic",
        }
    }
}

/// One TSV row
#[derive(Debug)]
pub struct ParityRow {
    /// The module's path relative to the repo root
    pub file: String,
    /// `accept`, `reject` or `timeout`
    pub sany: String,
    /// `accept`, `reject` or `panic`
    pub rust: String,
    /// `agree`, `disagree` or `known`
    pub verdict: String,
    /// `same`, `differ`, `oracle-error` or `-` when not compared
    pub structure: String,
    /// A one-line explanation
    pub detail: String,
}

impl ParityRow {
    /// Whether this row is an unlisted mismatch
    pub fn is_failure(&self) -> bool {
        self.verdict == "disagree"
    }
}

/// Runs the sweep, writes the TSV and per-file diffs, prints a summary and returns the rows
pub fn sany_parity(root: &Path, opts: &ParityOpts) -> Result<Vec<ParityRow>> {
    let jar = root.join("tools/tla2tools.jar");
    if !jar.is_file() {
        bail!("{} is missing; SANY is the oracle", jar.display());
    }
    let library: Vec<PathBuf> = LIBRARY.iter().map(|d| root.join(d)).collect();
    let files = select_files(root, opts)?;
    let known = known_mismatches(root)?;
    let cache = root.join("target/sany-cache");
    let out_dir = root.join("target/sany-parity");
    fs::create_dir_all(&cache)?;
    fs::create_dir_all(&out_dir)?;

    let oracle = Oracle {
        jar: &jar,
        jar_stamp: stamp(&jar)?,
        library: &library,
        cache: &cache,
        no_cache: opts.no_cache,
        timeout: opts.timeout,
    };
    let started = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.jobs.max(1))
        .build()?;
    let sany: Vec<Result<SanyRun>> =
        pool.install(|| files.par_iter().map(|f| oracle.run(f)).collect());
    let sany_time = started.elapsed();

    // the rust side runs on one thread so its total is an honest single-core figure
    let lib = Library::new(library.clone());
    let mut rust_total = Duration::ZERO;
    let mut rust_max = (Duration::ZERO, String::new());
    let mut rows = Vec::with_capacity(files.len());
    for (file, sany) in files.iter().zip(sany) {
        let sany = sany?;
        let rel = relative(root, file);
        let started = Instant::now();
        let rust = run_rust(file, &lib);
        let took = started.elapsed();
        rust_total += took;
        if took > rust_max.0 {
            rust_max = (took, rel.clone());
        }
        let row = compare(&rel, &sany, &rust, &known, &out_dir)?;
        rows.push(row);
    }

    write_tsv(&opts.tsv, &rows)?;
    summarize(&rows, &known, sany_time, rust_total, &rust_max);
    println!("wrote {}", opts.tsv.display());
    Ok(rows)
}

fn select_files(root: &Path, opts: &ParityOpts) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    if opts.files.is_empty() {
        for dir in ROOTS {
            let dir = root.join(dir);
            if dir.is_dir() {
                walk(&dir, &mut files)?;
            }
        }
    } else {
        for file in &opts.files {
            files.push(std::path::absolute(file)?);
        }
    }
    files.retain(|f| {
        let rel = relative(root, f);
        opts.only.is_empty() || opts.only.iter().any(|o| rel.contains(o.as_str()))
    });
    files.sort();
    files.dedup();
    Ok(files)
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .wrap_err_with(|| format!("reading {}", dir.display()))?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    entries.sort();
    for path in entries {
        // `metadata` follows symlinks, which `corpus`, `third_party` and `tools` are
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            if path.file_name().is_some_and(|n| n == ".git") {
                continue;
            }
            walk(&path, out)?;
        } else if path.extension().is_some_and(|e| e == "tla") {
            out.push(path);
        }
    }
    Ok(())
}

fn relative(root: &Path, file: &Path) -> String {
    file.strip_prefix(root)
        .unwrap_or(file)
        .to_string_lossy()
        .into_owned()
}

/// `syntax/parity-known.tsv`: `file\treason` rows for mismatches left on purpose
fn known_mismatches(root: &Path) -> Result<BTreeMap<String, String>> {
    let path = root.join("syntax/parity-known.tsv");
    let Ok(text) = fs::read_to_string(&path) else {
        return Ok(BTreeMap::new());
    };
    Ok(text
        .lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let (file, reason) = l.split_once('\t')?;
            Some((file.to_owned(), reason.to_owned()))
        })
        .collect())
}

fn stamp(path: &Path) -> Result<String> {
    let meta = fs::metadata(path)?;
    let mtime = meta
        .modified()?
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    Ok(format!("{}:{mtime}", meta.len()))
}

struct Oracle<'a> {
    jar: &'a Path,
    jar_stamp: String,
    library: &'a [PathBuf],
    cache: &'a Path,
    no_cache: bool,
    timeout: Duration,
}

impl Oracle<'_> {
    /// SANY's result for `file`, from the cache when nothing it could depend on changed
    fn run(&self, file: &Path) -> Result<SanyRun> {
        let key = self.key(file)?;
        let cached = self.cache.join(format!("{key}.json"));
        if !self.no_cache
            && let Ok(text) = fs::read_to_string(&cached)
            && let Ok(run) = serde_json::from_str(&text)
        {
            return Ok(run);
        }
        let run = self.run_fresh(file)?;
        fs::write(&cached, serde_json::to_string(&run)?)?;
        Ok(run)
    }

    /// A hash of the jar, the library path, the file and every module beside it, which is
    /// where SANY finds the modules a spec extends before it looks in the library
    fn key(&self, file: &Path) -> Result<String> {
        let mut hash = Sha256::new();
        hash.update(self.jar_stamp.as_bytes());
        for dir in self.library {
            hash.update(dir.as_os_str().as_encoded_bytes());
            hash.update([0]);
        }
        hash.update(file.as_os_str().as_encoded_bytes());
        hash.update([0]);
        let dir = file.parent().unwrap_or(Path::new("."));
        let mut siblings: Vec<PathBuf> = fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "tla"))
            .collect();
        siblings.sort();
        for sibling in siblings {
            hash.update(sibling.as_os_str().as_encoded_bytes());
            hash.update([0]);
            hash.update(fs::read(&sibling).unwrap_or_default());
            hash.update([0]);
        }
        let digest = hash.finalize();
        Ok(digest.iter().fold(String::new(), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        }))
    }

    fn java(&self, file: &Path, main: &str) -> Command {
        let lib = self
            .library
            .iter()
            .map(|d| d.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(":");
        let mut cmd = Command::new("java");
        cmd.current_dir(file.parent().unwrap_or(Path::new(".")))
            .arg("-XX:+UseSerialGC")
            .arg(format!("-DTLA-Library={lib}"))
            .arg("-cp")
            .arg(self.jar)
            .arg(main);
        cmd
    }

    fn run_fresh(&self, file: &Path) -> Result<SanyRun> {
        let name = file.file_name().unwrap_or_default();
        let mut sany = self.java(file, "tla2sany.SANY");
        sany.arg("-error-codes").arg(name);
        let checked = match capture(&mut sany, Some(self.timeout))? {
            Waited::TimedOut => {
                return Ok(SanyRun {
                    verdict: SanyVerdict::Timeout,
                    report: String::new(),
                    xml: None,
                });
            }
            Waited::Done(c) => c,
        };
        if !checked.status.success() {
            return Ok(SanyRun {
                verdict: SanyVerdict::Reject,
                report: checked.both(),
                xml: None,
            });
        }

        let mut export = self.java(file, "tla2sany.xml.XMLExporter");
        export.args(["-o", "-t"]);
        for dir in self.library {
            export.arg("-I").arg(dir);
        }
        export.arg(name);
        let xml = match capture(&mut export, Some(self.timeout))? {
            Waited::TimedOut => Err("XMLExporter timed out".to_owned()),
            Waited::Done(c) if c.status.success() && c.stdout.contains("<modules>") => Ok(c.stdout),
            Waited::Done(c) => Err(error_excerpt(&c.both())),
        };
        Ok(SanyRun {
            verdict: SanyVerdict::Accept,
            report: String::new(),
            xml: Some(xml),
        })
    }
}

/// The two lines after SANY's first error heading, or the last two lines when it has none
fn error_excerpt(text: &str) -> String {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let heading = lines.iter().position(|l| {
        l.starts_with("***Parse Error***")
            || l.starts_with("*** Errors:")
            || l.starts_with("Lexical error")
    });
    let (start, take) = match heading {
        Some(i) if lines[i].starts_with("Lexical error") => (i, 2),
        Some(i) => (i + 1, 2),
        None => (lines.len().saturating_sub(2), 2),
    };
    lines
        .iter()
        .skip(start)
        .take(take)
        .copied()
        .collect::<Vec<_>>()
        .join(" | ")
}

fn run_rust(file: &Path, library: &Library) -> RustRun {
    let result = catch_unwind(AssertUnwindSafe(|| check_file(file, library)));
    match result {
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_else(|| "panic".to_owned());
            RustRun::Panic(message)
        }
        Ok(checked) if checked.accepted() => {
            RustRun::Accept(checked.dump().map(<[String]>::to_vec).unwrap_or_default())
        }
        Ok(checked) => RustRun::Reject(
            checked
                .errors()
                .first()
                .map(ToString::to_string)
                .unwrap_or_default(),
        ),
    }
}

fn compare(
    rel: &str,
    sany: &SanyRun,
    rust: &RustRun,
    known: &BTreeMap<String, String>,
    out_dir: &Path,
) -> Result<ParityRow> {
    let agree = matches!(
        (sany.verdict, rust),
        (SanyVerdict::Accept, RustRun::Accept(_)) | (SanyVerdict::Reject, RustRun::Reject(_))
    );
    let mut structure = "-".to_owned();
    let mut detail = match rust {
        RustRun::Reject(e) | RustRun::Panic(e) if sany.verdict == SanyVerdict::Accept => {
            format!("rust: {e}")
        }
        RustRun::Accept(_) if sany.verdict != SanyVerdict::Accept => {
            format!("sany: {}", error_excerpt(&sany.report))
        }
        RustRun::Reject(e) => format!("sany: {} || rust: {e}", error_excerpt(&sany.report)),
        _ => String::new(),
    };
    let mut same_structure = true;
    if let (Some(xml), RustRun::Accept(ours)) = (&sany.xml, rust) {
        let base = out_dir.join(rel.replace('/', "__"));
        match xml.as_ref().map(|x| sany_xml::render(x)) {
            Err(e) => {
                same_structure = false;
                structure = "oracle-error".to_owned();
                detail = e.clone();
            }
            Ok(Err(e)) => {
                same_structure = false;
                structure = "oracle-error".to_owned();
                detail = format!("{e:#}");
            }
            Ok(Ok(theirs)) => {
                fs::write(base.with_extension("sany"), theirs.join("\n") + "\n")?;
                let (only_sany, only_rust) = multiset_diff(&theirs, ours);
                let diff_path = base.with_extension("diff");
                if only_sany.is_empty() && only_rust.is_empty() {
                    structure = "same".to_owned();
                    let _ = fs::remove_file(diff_path);
                } else {
                    same_structure = false;
                    structure = "differ".to_owned();
                    detail = format!(
                        "-{} +{}: {} ~ {}",
                        only_sany.len(),
                        only_rust.len(),
                        clip(only_sany.first().map_or("", |s| s.as_str()), 300),
                        clip(only_rust.first().map_or("", |s| s.as_str()), 300),
                    );
                    let mut text = String::new();
                    for line in &only_sany {
                        let _ = writeln!(text, "- {line}");
                    }
                    for line in &only_rust {
                        let _ = writeln!(text, "+ {line}");
                    }
                    fs::write(diff_path, text)?;
                }
            }
        }
    }
    let verdict = if agree && same_structure {
        "agree"
    } else if known.contains_key(rel) {
        "known"
    } else {
        "disagree"
    };
    Ok(ParityRow {
        file: rel.to_owned(),
        sany: sany.verdict.label().to_owned(),
        rust: rust.label().to_owned(),
        verdict: verdict.to_owned(),
        structure,
        detail: one_line(&detail),
    })
}

/// Lines only in `a` and only in `b`, counting repeats
fn multiset_diff(a: &[String], b: &[String]) -> (Vec<String>, Vec<String>) {
    let mut counts: BTreeMap<&str, i64> = BTreeMap::new();
    for line in a {
        *counts.entry(line).or_default() += 1;
    }
    for line in b {
        *counts.entry(line).or_default() -= 1;
    }
    let mut only_a = Vec::new();
    let mut only_b = Vec::new();
    for (line, n) in counts {
        for _ in 0..n.max(0) {
            only_a.push(line.to_owned());
        }
        for _ in 0..(-n).max(0) {
            only_b.push(line.to_owned());
        }
    }
    (only_a, only_b)
}

fn clip(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

fn one_line(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

fn write_tsv(path: &Path, rows: &[ParityRow]) -> Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut text = format!("{HEADER}\n");
    for r in rows {
        let _ = writeln!(
            text,
            "{}\t{}\t{}\t{}\t{}\t{}",
            r.file, r.sany, r.rust, r.verdict, r.structure, r.detail
        );
    }
    fs::write(path, text).wrap_err_with(|| format!("writing {}", path.display()))
}

fn summarize(
    rows: &[ParityRow],
    known: &BTreeMap<String, String>,
    sany_time: Duration,
    rust_total: Duration,
    rust_max: &(Duration, String),
) {
    let n = rows.len();
    let verdicts = rows.iter().filter(|r| r.sany == r.rust).count();
    let both = rows
        .iter()
        .filter(|r| r.sany == "accept" && r.rust == "accept")
        .count();
    let same = rows.iter().filter(|r| r.structure == "same").count();
    let failures: Vec<&ParityRow> = rows.iter().filter(|r| r.is_failure()).collect();
    let listed: Vec<&ParityRow> = rows.iter().filter(|r| r.verdict == "known").collect();
    println!("modules compared: {n}");
    println!("accept/reject agreement: {verdicts}/{n}");
    println!("structural agreement: {same}/{both} (modules both accept)");
    println!(
        "known mismatches: {} listed, {} hit",
        known.len(),
        listed.len()
    );
    for r in &listed {
        println!(
            "  known {}: {}",
            r.file,
            known.get(&r.file).map_or("", |s| s)
        );
    }
    let seen: HashSet<&str> = rows.iter().map(|r| r.file.as_str()).collect();
    for file in known.keys().filter(|f| seen.contains(f.as_str())) {
        if !listed.iter().any(|r| &r.file == file) {
            println!("  stale known entry (now agrees): {file}");
        }
    }
    println!("unlisted mismatches: {}", failures.len());
    for r in failures.iter().take(40) {
        println!(
            "  {} sany={} rust={} {} {}",
            r.file,
            r.sany,
            r.rust,
            r.structure,
            clip(&r.detail, 200)
        );
    }
    println!(
        "time: SANY {:.1}s (parallel), rust {:.3}s total on one thread, slowest {:.1}ms ({})",
        sany_time.as_secs_f64(),
        rust_total.as_secs_f64(),
        rust_max.0.as_secs_f64() * 1e3,
        rust_max.1
    );
}
