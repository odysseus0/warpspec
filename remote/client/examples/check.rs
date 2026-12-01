//! Checks one spec on the remote service
//!
//!   WARPSPEC_REMOTE_URL=https://... cargo run --example check -- [--skip-liveness] Spec.tla [Spec.cfg]
//!
//! Exits 0 when every checked property holds, 1 on an invariant violation or deadlock, and 2 when
//! the check could not give a verdict

use std::{path::PathBuf, process::ExitCode};

use color_eyre::eyre::{Result, bail};
use warpspec_remote_client::{CheckOptions, Outcome, RemoteClient, bundle};

fn main() -> Result<ExitCode> {
    color_eyre::install()?;
    let mut skip_liveness = false;
    let mut paths = Vec::new();
    for arg in std::env::args_os().skip(1) {
        match arg.to_str() {
            Some("--skip-liveness") => skip_liveness = true,
            Some(flag) if flag.starts_with("--") => bail!("unknown flag {flag}"),
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    let (spec, cfg) = match paths.as_slice() {
        [spec] => (spec, None),
        [spec, cfg] => (spec, Some(cfg.as_path())),
        _ => bail!("usage: check [--skip-liveness] Spec.tla [Spec.cfg]"),
    };
    let options = CheckOptions {
        skip_liveness,
        ..CheckOptions::default()
    };
    let req = bundle(spec, cfg, options)?;
    eprintln!(
        "sending {} files, {} bytes",
        req.files().len(),
        req.body_len()
    );
    let resp = RemoteClient::from_env()?.check(&req)?;
    let code = match &resp.outcome {
        Outcome::Ok(c) => {
            println!(
                "ok: {} distinct, {} generated, depth {}",
                c.distinct, c.generated, c.depth
            );
            if skip_liveness {
                println!("safety only: PROPERTY entries in the config were not checked");
            }
            0
        }
        Outcome::Invariant { name } => {
            println!("invariant violated: {name}");
            1
        }
        Outcome::Deadlock => {
            println!("deadlock");
            1
        }
        Outcome::Error { message } => {
            println!("error: {message}");
            2
        }
        Outcome::Unsupported { message } => {
            println!("unsupported: {message}");
            2
        }
    };
    eprintln!(
        "{:?}, cached {}, {}",
        resp.timing,
        resp.cached,
        resp.gpu_model.as_deref().unwrap_or("no GPU")
    );
    Ok(ExitCode::from(code))
}
