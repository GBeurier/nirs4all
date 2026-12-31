//! Host-local preparation and activation shared by the explicit providers.
use crate::native_workspace::resolution::resolution_digest;
use crate::native_workspace::runtime_inventory;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::process::Command;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(crate) fn command(program: &Path, scratch: &Path) -> Command {
    let mut cmd = Command::new(program);
    cmd.env_clear()
        .env("HOME", scratch)
        .env("TMPDIR", scratch)
        .env("PATH", "/usr/bin:/bin")
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .current_dir(scratch);
    cmd
}

pub(crate) fn run(cmd: &mut Command, phase: &str) -> Result<()> {
    let output = cmd.output()?;
    if !output.status.success() {
        return Err(format!("{phase}: {}", String::from_utf8_lossy(&output.stderr)).into());
    }
    Ok(())
}

const INCOMPLETE: &str = ".nirs4all-incomplete";

/// Only a writer for this resolution may reclaim interrupted installations.
/// A published directory may still have readers long after it stops being active.
fn reclaim_interrupted(cache: &Path, key: &str, active: Option<&str>) -> Result<()> {
    for entry in fs::read_dir(cache)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if Some(name) == active || !name.starts_with("generation-") || !entry.file_type()?.is_dir()
        {
            continue;
        }
        let marker = entry.path().join(INCOMPLETE);
        if let Ok(metadata) = marker.symlink_metadata() {
            if metadata.is_file() && fs::read(&marker)? == key.as_bytes() {
                fs::remove_dir_all(entry.path())?;
            }
        }
    }
    Ok(())
}

/// A separate local database per resolution serializes concurrent preparations.
/// Only a committed generation is discoverable. Worker environments stay at
/// their original absolute path and are never updated in place.
pub(crate) fn prepare(
    spec: &Value,
    root: &Path,
    restore: Option<&str>,
    pinned: Option<&str>,
    install: impl FnOnce(&Path) -> Result<()>,
    describe: impl Fn(&Path) -> Result<Value>,
) -> Result<Value> {
    if restore.is_some_and(|s| {
        s.len() != 64
            || !s
                .bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    }) {
        return Err("invalid_restore_digest".into());
    }
    if matches!((pinned, restore), (Some(a), Some(b)) if a != b) {
        return Err("runtime_inventory_mismatch".into());
    }
    let key = resolution_digest(spec)?;
    let cache = root.canonicalize()?.join(&key);
    fs::create_dir_all(&cache)?;
    let mut db = Connection::open(cache.join("installation.sqlite"))?;
    db.busy_timeout(std::time::Duration::from_secs(300))?;
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS active(id INTEGER PRIMARY KEY, generation TEXT, digest TEXT)",
    )?;
    let current = |db: &Connection| -> rusqlite::Result<Option<(String, String)>> {
        db.query_row(
            "SELECT generation,digest FROM active WHERE id=1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()
    };
    let inspect = |generation: &Path, expected: Option<&str>, reused: bool| -> Result<Value> {
        let installation = describe(generation)?;
        let inventory = runtime_inventory(&installation.to_string())?;
        if expected.is_some_and(|digest| inventory["lock_sha256"] != digest) {
            return Err("runtime_inventory_mismatch".into());
        }
        Ok(json!({"resolution_sha256":key, "installation":installation,
                  "inventory":inventory, "reused":reused}))
    };
    let expected = pinned.or(restore);
    // Previous generations stay available. Measure an existing generation
    // without holding the writer slot, even during concurrent restarts.
    let (tx, previous) = loop {
        let snapshot = current(&db)?;
        if let Some((name, saved)) = &snapshot {
            if expected.is_some_and(|digest| digest != saved) {
                return Err("runtime_inventory_mismatch".into());
            }
            let checked = inspect(&cache.join(name), Some(saved), true);
            if checked.is_ok() || restore.is_none() {
                return checked;
            }
        }
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if current(&tx)? == snapshot {
            break (tx, snapshot);
        }
        // A concurrent install or repair won. Check its actual bytes.
    };
    reclaim_interrupted(
        &cache,
        &key,
        previous.as_ref().map(|(name, _)| name.as_str()),
    )?;
    let stage = tempfile::Builder::new()
        .prefix("generation-")
        .tempdir_in(&cache)?;
    let marker = stage.path().join(INCOMPLETE);
    fs::write(&marker, &key)?;
    install(stage.path())?;
    let reply = inspect(stage.path(), expected, false)?;
    let name = stage
        .path()
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("invalid_generation")?;
    tx.execute(
        "INSERT OR REPLACE INTO active VALUES(1,?1,?2)",
        params![name, reply["inventory"]["lock_sha256"].as_str()],
    )?;
    // A crash between unlink and commit may leave unmarked files. Preserve
    // them rather than risking removal of a generation returned to a caller.
    fs::remove_file(marker)?;
    tx.commit()?;
    let _ = stage.keep();
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reclaim_only_marked_private_stages_of_the_same_resolution() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let key = "a".repeat(64);
        for name in [
            "generation-active",
            "generation-previous",
            "generation-abandoned",
            "generation-foreign",
            "unrelated",
        ] {
            let path = root.join(name);
            fs::create_dir(&path).unwrap();
            fs::write(path.join("payload"), "data").unwrap();
            if name != "generation-previous" {
                let digest = if name == "generation-foreign" {
                    "foreign"
                } else {
                    &key
                };
                fs::write(path.join(INCOMPLETE), digest).unwrap();
            }
        }
        std::os::unix::fs::symlink(root.join("unrelated"), root.join("generation-link")).unwrap();
        reclaim_interrupted(root, &key, Some("generation-active")).unwrap();
        assert!(!root.join("generation-abandoned").exists());
        for name in [
            "generation-active",
            "generation-previous",
            "generation-foreign",
            "generation-link",
            "unrelated",
        ] {
            assert!(root.join(name).join("payload").is_file());
        }
    }
}
