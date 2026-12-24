//! What the launcher of the scenarios and the runner of the node battery share.

use std::path::Path;

use serde_json::Value;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

pub fn typed<T: serde::de::DeserializeOwned>(value: &Value) -> Result<T> {
    Ok(serde_json::from_value(value.clone())?)
}

/// Run an operation that the crate offers only through its archive command.
/// `flags` is an object: the name of each flag without its dashes, and its text.
pub fn command(operation: &str, input: &Value, flags: &Value) -> Result<Value> {
    let folder = tempfile::tempdir()?;
    let (source, output) = (folder.path().join("in"), folder.path().join("out"));
    std::fs::write(&source, input.to_string())?;
    let mut args = vec![operation.into(), "--input".into(), source.into()];
    args.extend(["--output".into(), output.clone().into()]);
    for (name, value) in flags.as_object().into_iter().flatten() {
        let value = value.as_str().ok_or("a flag needs a text")?;
        args.extend([format!("--{name}").into(), value.into()]);
    }
    nirs4all::archive_command::execute_archive_command(args)?;
    read(&output)
}
