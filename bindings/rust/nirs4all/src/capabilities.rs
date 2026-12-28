use serde_json::Value;

#[path = "capability_profiles_data.rs"]
mod capability_profiles_data;

pub const RUNTIME_SURFACES: &[&str] = &["python", "javascript_wasm", "rust", "matlab_octave"];

/// Versioned native execution profiles and the external R federation record,
/// parsed from the data generated from `compat/capabilities.toml`.
pub fn execution_profiles() -> Value {
    serde_json::from_str(capability_profiles_data::EXECUTION_PROFILES_JSON)
        .expect("generated execution profiles are valid JSON")
}

pub fn capability_manifest() -> Value {
    serde_json::json!({
        "schema": "nirs4all-core.capabilities.v1",
        "aggregate": "nirs4all-core",
        "runtime_surfaces": RUNTIME_SURFACES,
        "execution_profiles": execution_profiles(),
    })
}
