//! ONNX neural regression over a closed Core V1 archive.
//!
//! DAG-ML admits the raw graph. Core binds it to named axes and a predict-only
//! entrypoint. Inspection never loads a runtime.

use crate::n4a::N4aError;
use crate::n4a_onnx::{self, Graph};
pub use dag_ml_core::onnx_neural::InputDtype;
use dag_ml_core::onnx_neural::{self, NeuralGraph};

pub use crate::n4a_onnx::{Axes, Receipt, Request};

pub const PROFILE: &str = "onnx-neural-regression@1";

/// Verified archive identity and structural capabilities, independent of ORT.
pub type Info = n4a_onnx::Info<NeuralGraph>;
/// A snapshot of exactly the bytes admitted for a particular request.
pub type Plan = n4a_onnx::Plan<NeuralGraph>;

impl Graph for NeuralGraph {
    const PROFILE: &'static str = PROFILE;
    const SCHEMA: &'static str = "nirs4all.onnx-neural.v1";
    const CONTAINER_PREFIX: &'static str = "onnx-neural";
    const CLOSED_PROFILE_REFUSAL: &'static str =
        "archive does not declare the closed neural prediction profile";

    fn inspect(model: &[u8]) -> Result<Self, N4aError> {
        onnx_neural::inspect(model).map_err(n4a_onnx::refusal::<Self>)
    }

    fn feature_count(&self) -> usize {
        self.feature_count
    }

    fn target_count(&self) -> usize {
        self.target_count
    }

    fn output_name(&self) -> &str {
        &self.output_name
    }

    fn double_input(&self) -> bool {
        self.input_dtype == InputDtype::Float64
    }
}

/// Pack an existing admitted model. The bytes are never edited or converted.
pub fn write(model: &[u8], axes: Axes) -> Result<Vec<u8>, N4aError> {
    n4a_onnx::write::<NeuralGraph>(model, axes)
}

/// Inspect the prediction contract without importing an execution provider.
pub fn inspect(archive: &[u8]) -> Result<Info, N4aError> {
    n4a_onnx::inspect::<NeuralGraph>(archive)
}

/// Admit dense row-major input and capture the model for one host call.
pub fn prepare(
    archive: &[u8],
    request: Request,
    values: impl ExactSizeIterator<Item = impl Into<f64>>,
) -> Result<Plan, N4aError> {
    n4a_onnx::prepare::<NeuralGraph>(archive, request, values)
}
