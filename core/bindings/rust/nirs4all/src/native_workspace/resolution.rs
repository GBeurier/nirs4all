//! Path-free installation inputs. Catalog validation never starts a provider.
use super::{digest, is_digest, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub(crate) fn resolution_digest(spec: &Value) -> Result<String> {
    let mut canonical = spec.clone();
    canonical.sort_all_objects();
    Ok(digest(&serde_json::to_vec(&canonical)?))
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Resolution {
    spec: Value,
    sha256: String,
}

impl Resolution {
    pub(super) fn validate(&self, runtime: &str, inventory: &str) -> Result<()> {
        if self.sha256 != resolution_digest(&self.spec)? {
            return Err("runtime_resolution_mismatch".into());
        }
        match runtime {
            "python" => {
                let lock: PythonLock = serde_json::from_value(self.spec.clone())?;
                lock.requirements()?;
            }
            "r" => {
                let lock: RLock = serde_json::from_value(self.spec.clone())?;
                lock.validate()?;
                if lock.inventory_sha256 != inventory {
                    return Err("runtime_resolution_mismatch".into());
                }
            }
            _ => return Err("unsupported_runtime_resolution".into()),
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PythonLock {
    schema: String,
    pub(crate) python_sha256: String,
    pub(crate) uv_sha256: String,
    packages: BTreeMap<String, Wheel>,
    pub(crate) imports: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wheel {
    version: String,
    sha256: String,
}

pub(crate) fn python_distribution(name: &str) -> bool {
    !name.split('-').any(|part| {
        part.is_empty()
            || !part
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
    })
}

impl PythonLock {
    pub(crate) fn omit_installer_metadata(&self) -> bool {
        self.schema == "nirs4all.python-wheels.v2"
    }

    pub(crate) fn requirements(&self) -> Result<String> {
        if self.schema != "nirs4all.python-wheels.v1" && !self.omit_installer_metadata() {
            return Err("unsupported_python_lock".into());
        }
        if self.packages.is_empty() || self.imports.is_empty() {
            return Err("incomplete_python_lock".into());
        }
        if !is_digest(&self.python_sha256) || !is_digest(&self.uv_sha256) {
            return Err("invalid_python_tool_digest".into());
        }
        // Each component is an ASCII module identifier, never a path or URL.
        for module in &self.imports {
            if module.split('.').any(|part| {
                part.is_empty()
                    || part.as_bytes()[0].is_ascii_digit()
                    || !part.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
            }) {
                return Err("invalid_python_import".into());
            }
        }
        let mut lines = String::new();
        for (name, wheel) in &self.packages {
            // Strictly normalized distribution IDs and literal version pins.
            // No paths, indexes, environment markers or requirement options.
            if !python_distribution(name)
                || wheel.version.is_empty()
                || !wheel
                    .version
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b".+_!-".contains(&c))
                || !is_digest(&wheel.sha256)
            {
                return Err("invalid_python_wheel_pin".into());
            }
            lines.push_str(&format!(
                "{name}=={} --hash=sha256:{}\n",
                wheel.version, wheel.sha256
            ));
        }
        Ok(lines)
    }
}

/// Prebuilt Linux library and private R home. The inventory includes both
/// the executable and all files in the distribution directory.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RLock {
    schema: String,
    pub(crate) inventory_sha256: String,
    pub(crate) version: String,
    pub(crate) packages: BTreeMap<String, String>,
}

pub(crate) fn r_version(value: &str) -> bool {
    value.contains(['.', '-'])
        && value
            .split(['.', '-'])
            .all(|part| !part.is_empty() && part.bytes().all(|c| c.is_ascii_digit()))
}

pub(crate) fn r_package(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_alphabetic())
        && !name.ends_with('.')
        && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'.')
}

impl RLock {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.schema != "nirs4all.r-library.v1" {
            return Err("unsupported_r_lock".into());
        }
        if !is_digest(&self.inventory_sha256)
            || !r_version(&self.version)
            || self.packages.is_empty()
            || self
                .packages
                .iter()
                .any(|(name, pin)| !r_package(name) || !r_version(pin))
        {
            return Err("invalid_r_resolution".into());
        }
        Ok(())
    }
}
