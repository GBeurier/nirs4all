//! CPU inference for admitted neural pipelines using a host-selected ONNX Runtime.

use crate::n4a::N4aError;
use crate::n4a_onnx_neural::{self, InputDtype, Request};
use ort::{session::Session, value::Tensor};
use serde_json::Value;
use std::path::PathBuf;

fn refused(error: impl std::fmt::Display) -> N4aError {
    N4aError::Request(format!("ONNX Runtime: {error}"))
}

/// Run a row-major batch with the CPU provider. Set ORT_DYLIB_PATH to an
/// absolute path to a trusted shared library before starting the process.
/// The runtime is process-wide. The archive cannot select a library or provider.
///
/// Returns the sealed receipt, the dense output rows and the runtime build.
pub fn predict(archive: &[u8], request: Request, values: Vec<f64>) -> Result<Value, N4aError> {
    let shape = request.shape;
    let plan = n4a_onnx_neural::prepare(archive, request, values.iter().copied())?;
    let path = std::env::var_os("ORT_DYLIB_PATH")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute() && p.is_file())
        .ok_or_else(|| {
            refused("set ORT_DYLIB_PATH to the absolute path of a trusted ONNX Runtime library")
        })?;
    ort::init_from(path).map_err(refused)?.commit();
    let mut session = Session::builder()
        .map_err(refused)?
        .with_intra_threads(1)
        .map_err(refused)?
        .commit_from_memory(plan.model())
        .map_err(refused)?;
    let graph = &plan.info().graph;
    let input = match graph.input_dtype {
        InputDtype::Float64 => Tensor::from_array((shape, values))
            .map_err(refused)?
            .into_dyn(),
        InputDtype::Float32 => {
            let values: Vec<f32> = values.into_iter().map(|value| value as f32).collect();
            Tensor::from_array((shape, values))
                .map_err(refused)?
                .into_dyn()
        }
    };
    let outputs = session
        .run(ort::inputs![graph.input_name.as_str() => input])
        .map_err(refused)?;
    let (dims, data) = outputs
        .get(graph.output_name.as_str())
        .ok_or_else(|| refused("missing prediction tensor"))?
        .try_extract_tensor::<f32>()
        .map_err(refused)?;
    let [rows, cols] = **dims else {
        return Err(refused("expected a rank-two prediction tensor"));
    };
    let output_shape = [rows as usize, cols as usize];
    let receipt = plan.seal(&graph.output_name, output_shape, data.iter().copied())?;
    let mut result = serde_json::to_value(receipt).map_err(refused)?;
    result["values"] = data
        .chunks_exact(output_shape[1])
        .map(serde_json::to_value)
        .collect::<Result<Vec<_>, _>>()
        .map_err(refused)?
        .into();
    result["profile"] = n4a_onnx_neural::PROFILE.into();
    result["runtime"] = ort::info().into();
    Ok(result)
}
