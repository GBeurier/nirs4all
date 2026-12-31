//! JSON CLI transport for the closed neural regression archive.

use super::{emit_json, read_json_transport, required, write_new, Result};
use crate::n4a_onnx_neural as neural;
use serde::Deserialize;
use std::{collections::BTreeMap, ffi::OsString, path::PathBuf};

pub(super) fn supports(command: &str) -> bool {
    matches!(command, "onnx-neural-write" | "onnx-neural-inspect")
        || (cfg!(feature = "onnx-runtime") && command == "onnx-neural-predict")
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WriteRequest {
    graph: PathBuf,
    archive: PathBuf,
    feature_names: Vec<String>,
    target_names: Vec<String>,
    input_representation: String,
    output_representation: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InspectRequest {
    archive: PathBuf,
}

#[cfg(feature = "onnx-runtime")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictRequest {
    archive: PathBuf,
    feature_names: Vec<String>,
    sample_ids: Vec<String>,
    input_representation: String,
    values: Vec<Vec<f64>>,
}

pub(super) fn execute(command: &str, values: &BTreeMap<String, OsString>) -> Result<()> {
    let input = read_json_transport(required(values, "input")?.as_ref())?;
    let response = match command {
        "onnx-neural-write" => {
            let request: WriteRequest = serde_json::from_str(&input)?;
            let graph = std::fs::read(request.graph)?;
            let archive = neural::write(
                &graph,
                neural::Axes {
                    feature_names: request.feature_names,
                    target_names: request.target_names,
                    input_representation: request.input_representation,
                    output_representation: request.output_representation,
                },
            )?;
            write_new(&request.archive, &archive)?;
            serde_json::json!({"archive": request.archive, "profile": neural::PROFILE})
        }
        "onnx-neural-inspect" => {
            let request: InspectRequest = serde_json::from_str(&input)?;
            let archive = std::fs::read(request.archive)?;
            serde_json::to_value(neural::inspect(&archive)?)?
        }
        #[cfg(feature = "onnx-runtime")]
        "onnx-neural-predict" => predict(serde_json::from_str(&input)?)?,
        _ => return Err(format!("unknown neural archive command: {command}").into()),
    };
    emit_json(values, &response)
}

#[cfg(feature = "onnx-runtime")]
fn predict(request: PredictRequest) -> Result<serde_json::Value> {
    let columns = request.feature_names.len();
    let rows = request.values.len();
    if request.values.iter().any(|row| row.len() != columns) {
        return Err(crate::n4a::N4aError::Request(format!(
            "{}: expected {columns} values in every row",
            neural::PROFILE,
        ))
        .into());
    }
    let shape = [rows, columns];
    let elements = rows.checked_mul(columns).ok_or("matrix size overflows")?;
    let mut values = Vec::new();
    values.try_reserve_exact(elements)?;
    values.extend(request.values.into_iter().flatten());
    let archive = std::fs::read(request.archive)?;
    Ok(crate::n4a_onnx_neural_runtime::predict(
        &archive,
        neural::Request {
            sample_ids: request.sample_ids,
            feature_names: request.feature_names,
            input_representation: request.input_representation,
            shape,
        },
        values,
    )?)
}
