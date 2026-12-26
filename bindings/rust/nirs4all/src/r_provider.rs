//! Approved, relocatable Linux R distributions. All paths are supplied by
//! the local host. The workspace holds only versions and content digests.
use crate::native_workspace::{
    is_digest,
    resolution::{r_package, r_version, RLock},
    runtime_inventory,
};
use crate::runtime_provider::{self, command, run, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

fn copy_tree(source: &Path, destination: &Path) -> Result<()> {
    fs::create_dir(destination)?;
    for item in source.read_dir()? {
        let item = item?;
        let kind = item.file_type()?;
        let path = destination.join(item.file_name());
        if kind.is_file() {
            fs::copy(item.path(), path)?;
        } else if kind.is_dir() {
            copy_tree(&item.path(), &path)?;
        } else {
            return Err("unsupported_component_entry".into());
        }
    }
    Ok(())
}

fn installation(dir: &Path) -> Value {
    json!({"runtime":"r","executable":dir.join("R/bin/Rscript"),
           "components":[{"id":"distribution","path":dir}]})
}

fn checked_copy(bundle: &Path, generation: &Path, expected: &str) -> Result<std::path::PathBuf> {
    let source = bundle.canonicalize()?;
    if generation.starts_with(&source) {
        return Err("overlapping_runtime_paths".into());
    }
    let dir = generation.join("distribution");
    copy_tree(&source, &dir)?;
    // Verify the private copy before executing any of its code.
    let measured = runtime_inventory(&installation(&dir).to_string())?;
    if measured["lock_sha256"] != expected {
        return Err("runtime_inventory_mismatch".into());
    }
    Ok(dir)
}

/// The distribution of this `Rscript`, when Core prepared it.
pub(crate) fn distribution(rscript: &Path) -> Option<&Path> {
    let dir = rscript.ancestors().nth(3)?;
    (rscript.ends_with("distribution/R/bin/Rscript") && dir.join("packages").is_dir())
        .then_some(dir)
}

pub(crate) fn rscript(dir: &Path, scratch: &Path) -> Result<Command> {
    let home = dir.join("R");
    let libs = std::env::join_paths([home.join("lib"), dir.join("lib")])?;
    let mut cmd = command(&home.join("bin/Rscript"), scratch);
    cmd.env("RHOME", &home)
        .env("R_LIBS_USER", dir.join("packages"))
        .env("R_LIBS_SITE", "NULL")
        .env("LD_LIBRARY_PATH", libs)
        .arg("--vanilla");
    Ok(cmd)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bounds {
    min: String,
    before: String,
}

impl Bounds {
    fn valid(&self) -> bool {
        r_version(&self.min) && r_version(&self.before)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Requirements {
    schema: String,
    inventory_sha256: String,
    version: Bounds,
    packages: BTreeMap<String, Bounds>,
}

/// Check one approved binary distribution as a unit. R owns comparison of R
/// package versions. The complete private library is pinned for restoration.
pub(crate) fn resolve(input: &str, bundle: &Path) -> Result<Value> {
    let request: Requirements = serde_json::from_str(input)?;
    if request.schema != "nirs4all.r-requirements.v1" {
        return Err("unsupported_r_requirements".into());
    }
    if !is_digest(&request.inventory_sha256)
        || !request.version.valid()
        || request.packages.is_empty()
        || request
            .packages
            .iter()
            .any(|(name, range)| !r_package(name) || !range.valid())
    {
        return Err("invalid_r_requirements".into());
    }
    let scratch = tempfile::tempdir()?;
    let root = scratch.path().canonicalize()?;
    let dir = checked_copy(bundle, &root, &request.inventory_sha256)?;
    let script = root.join("resolve.R");
    fs::write(&script, include_str!("r_provider_resolve.R"))?;
    run(
        rscript(&dir, &root)?
            .env("R_DEFAULT_PACKAGES", "NULL")
            .arg(script)
            .arg(request.version.min)
            .arg(request.version.before)
            .args(
                request
                    .packages
                    .iter()
                    .flat_map(|(name, bounds)| [name, &bounds.min, &bounds.before]),
            ),
        "r_resolution_failed",
    )?;
    let pins = fs::read_to_string(root.join("pins.tsv"))?;
    let mut lines = pins.lines();
    let version = lines.next().ok_or("missing_r_version")?;
    let mut packages = BTreeMap::new();
    for line in lines {
        let (name, pin) = line.split_once('\t').ok_or("invalid_r_pin")?;
        if packages.insert(name, pin).is_some() {
            return Err("duplicate_r_pin".into());
        }
    }
    let spec = json!({"schema":"nirs4all.r-library.v1","inventory_sha256":request.inventory_sha256,"version":version,"packages":packages});
    serde_json::from_value::<RLock>(spec.clone())?.validate()?;
    Ok(spec)
}

fn install(lock: &RLock, bundle: &Path, generation: &Path) -> Result<()> {
    let dir = checked_copy(bundle, generation, &lock.inventory_sha256)?;
    // R refuses a temporary directory containing spaces. Keep working
    // files in the host temporary root, independent of the cache prefix.
    let scratch = tempfile::tempdir()?;
    let probe = scratch.path().join("probe.R");
    fs::write(&probe, include_str!("r_provider_probe.R"))?;
    run(
        rscript(&dir, scratch.path())?
            .arg(probe)
            .arg(&lock.version)
            .args(
                lock.packages
                    .iter()
                    .flat_map(|(name, version)| [name, version]),
            ),
        "r_probe_failed",
    )
}

pub(crate) fn prepare(
    input: &str,
    root: &Path,
    bundle: &Path,
    restore: Option<&str>,
) -> Result<Value> {
    let spec: Value = serde_json::from_str(input)?;
    let lock: RLock = serde_json::from_value(spec.clone())?;
    lock.validate()?;
    runtime_provider::prepare(
        &spec,
        root,
        restore,
        Some(&lock.inventory_sha256),
        |generation| install(&lock, bundle, generation),
        |generation| Ok(installation(&generation.join("distribution"))),
    )
}
