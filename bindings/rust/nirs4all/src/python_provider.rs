//! Explicit, host-authorized POSIX preparation of a local wheel set.
//! The workspace never invokes this provider or supplies executable paths.
use crate::native_workspace::resolution::{python_distribution, PythonLock};
use crate::runtime_provider::{self, command, run, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn sha256(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

fn check_tool(path: &Path, expected: &str) -> Result<()> {
    if !path.is_file() || sha256(path)? != expected {
        return Err("runtime_tool_mismatch".into());
    }
    Ok(())
}

fn site(env: &Path) -> Result<PathBuf> {
    let mut sites = Vec::new();
    for dir in env.join("lib").read_dir()? {
        let path = dir?.path().join("site-packages");
        if path.is_dir() {
            sites.push(path);
        }
    }
    if sites.len() != 1 {
        return Err("ambiguous_python_site".into());
    }
    Ok(sites.remove(0))
}

fn uv_command(uv: &Path, scratch: &Path) -> Command {
    let mut cmd = command(uv, scratch);
    cmd.args([
        "--offline",
        "--no-cache",
        "--no-config",
        "--no-python-downloads",
    ]);
    cmd
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Requirements {
    schema: String,
    python_sha256: String,
    uv_sha256: String,
    packages: BTreeMap<String, String>,
    imports: Vec<String>,
}

/// Resolve for the approved local interpreter. Only uv interprets version
/// constraints and dependency markers. Never import a selected wheel here.
pub fn resolve(input: &str, python: &Path, uv: &Path, wheels: &Path) -> Result<Value> {
    let request: Requirements = serde_json::from_str(input)?;
    if request.schema != "nirs4all.python-requirements.v1" {
        return Err("unsupported_python_requirements".into());
    }
    if request.packages.is_empty() || request.imports.is_empty() {
        return Err("incomplete_python_requirements".into());
    }
    let mut requirements = String::new();
    for (name, range) in &request.packages {
        if !python_distribution(name)
            || (!range.is_empty() && !range.starts_with(['=', '>', '<', '!', '~']))
            || !range
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b".+_!-~=,<>*".contains(&c))
        {
            return Err("invalid_python_requirement".into());
        }
        requirements.push_str(&format!("{name}{range}\n"));
    }
    let python = python.canonicalize()?;
    let uv = uv.canonicalize()?;
    check_tool(&python, &request.python_sha256)?;
    check_tool(&uv, &request.uv_sha256)?;
    let temp = tempfile::tempdir()?;
    let scratch = temp.path();
    fs::write(scratch.join("requirements.in"), requirements)?;
    run(
        uv_command(&uv, scratch)
            .args([
                "pip",
                "compile",
                "--no-header",
                "--no-annotate",
                "--no-sources",
                "--no-index",
                "--only-binary",
                ":all:",
                "--generate-hashes",
                "--output-file",
                "requirements.txt",
                "--python",
            ])
            .arg(python)
            .arg("--find-links")
            .arg(wheels.canonicalize()?)
            .arg("requirements.in"),
        "python_resolution_failed",
    )?;
    let pins = fs::read_to_string(scratch.join("requirements.txt"))?;
    // Accept only the strict one-wheel-per-pin subset of uv's generated
    // requirements output. Ambiguous archives must be curated by the host.
    let mut packages = BTreeMap::new();
    for line in pins
        .replace("\\\n", "")
        .lines()
        .filter(|s| !s.trim().is_empty())
    {
        let tokens: Vec<_> = line.split_ascii_whitespace().collect();
        let [pin, hash] = tokens.as_slice() else {
            return Err("expected_single_wheel_hash".into());
        };
        let (name, version) = pin.split_once("==").ok_or("expected_python_pin")?;
        let sha256 = hash
            .strip_prefix("--hash=sha256:")
            .ok_or("expected_single_wheel_hash")?;
        if packages
            .insert(name.to_owned(), json!({"version":version,"sha256":sha256}))
            .is_some()
        {
            return Err("duplicate_python_pin".into());
        }
    }
    if request
        .packages
        .keys()
        .any(|name| !packages.contains_key(name))
    {
        return Err("incomplete_python_resolution".into());
    }
    let spec = json!({"schema":"nirs4all.python-wheels.v2","python_sha256":request.python_sha256,
        "uv_sha256":request.uv_sha256,"packages":packages,"imports":request.imports});
    serde_json::from_value::<PythonLock>(spec.clone())?.requirements()?;
    Ok(spec)
}

fn install(
    lock: &PythonLock,
    requirements: &str,
    python: &Path,
    uv: &Path,
    wheels: &Path,
    env: &Path,
) -> Result<()> {
    let temp = tempfile::tempdir_in(env)?;
    let scratch = temp.path();
    let pins = scratch.join("requirements.txt");
    fs::write(&pins, requirements)?;
    let venv = env.join("venv");
    run(
        uv_command(uv, scratch)
            .args(["venv", "--relocatable", "--no-project", "--python"])
            .arg(python)
            .arg(&venv),
        "python_venv_failed",
    )?;
    let executable = venv.join("bin/python");
    // A supplied interpreter can itself be a copy inside another venv.
    // uv may follow that environment's unversioned base interpreter.
    check_tool(&executable, &lock.python_sha256)?;
    let mut installer = uv_command(uv, scratch);
    if lock.omit_installer_metadata() {
        // uv otherwise records the source wheel mtime and hashes it in
        // RECORD. Copying an identical wheel would change the inventory.
        installer.env("UV_NO_INSTALLER_METADATA", "1");
    }
    run(
        installer
            .args([
                "pip",
                "install",
                "--no-index",
                "--no-sources",
                "--require-hashes",
                "--only-binary",
                ":all:",
                "--no-deps",
                "--link-mode",
                "copy",
                "--python",
            ])
            .arg(&executable)
            .arg("--find-links")
            .arg(wheels)
            .arg("-r")
            .arg(pins),
        "python_install_failed",
    )?;
    run(
        uv_command(uv, scratch)
            .args(["pip", "check", "--python"])
            .arg(&executable),
        "python_dependencies_failed",
    )?;
    // Import approved probes in a separate interpreter, without startup hooks.
    run(
        command(&executable, scratch)
            .args([
                "-I",
                "-S",
                "-B",
                "-c",
                r#"
import importlib, pathlib, sys
site = pathlib.Path(sys.argv[1]).resolve(strict=True)
sys.path.append(str(site))
for name in sys.argv[2:]:
    module = importlib.import_module(name)
    if not pathlib.Path(module.__file__).resolve(strict=True).is_relative_to(site):
        raise ImportError(name)
"#,
            ])
            .arg(site(&venv)?)
            .args(&lock.imports),
        "python_probe_failed",
    )
}

pub fn prepare(
    input: &str,
    root: &Path,
    python: &Path,
    uv: &Path,
    wheels: &Path,
    restore: Option<&str>,
) -> Result<Value> {
    let spec: Value = serde_json::from_str(input)?;
    let lock: PythonLock = serde_json::from_value(spec.clone())?;
    let requirements = lock.requirements()?;
    let python = python.canonicalize()?;
    let uv = uv.canonicalize()?;
    check_tool(&python, &lock.python_sha256)?;
    check_tool(&uv, &lock.uv_sha256)?;
    runtime_provider::prepare(
        &spec,
        root,
        restore,
        None,
        |generation| {
            install(
                &lock,
                &requirements,
                &python,
                &uv,
                &wheels.canonicalize()?,
                generation,
            )
        },
        |generation| {
            let venv = generation.join("venv");
            Ok(
                json!({"runtime":"python","executable":venv.join("bin/python"),
                "components":[{"id":"site-packages","path":site(&venv)?}]}),
            )
        },
    )
}
