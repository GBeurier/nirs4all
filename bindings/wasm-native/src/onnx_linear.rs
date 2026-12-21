//! JavaScript typed-array handoff to the common Core validation code.

use crate::n4a_onnx_linear as linear;
use wasm_bindgen::prelude::*;

fn refused(error: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}

#[wasm_bindgen]
pub fn write_onnx_linear(graph: &[u8], axes_json: &str) -> Result<Vec<u8>, JsValue> {
    let axes = serde_json::from_str(axes_json).map_err(refused)?;
    linear::write(graph, axes).map_err(refused)
}

#[wasm_bindgen]
pub fn inspect_onnx_linear(archive: &[u8]) -> Result<String, JsValue> {
    let info = linear::inspect(archive).map_err(refused)?;
    serde_json::to_string(&info).map_err(refused)
}

#[wasm_bindgen]
pub fn prepare_onnx_linear(
    archive: &[u8],
    request_json: &str,
    values: &[f32],
) -> Result<OnnxLinearPlan, JsValue> {
    let request = serde_json::from_str(request_json).map_err(refused)?;
    let plan = linear::prepare(archive, request, values.iter().copied()).map_err(refused)?;
    Ok(OnnxLinearPlan { plan })
}

#[wasm_bindgen]
pub struct OnnxLinearPlan {
    plan: linear::Plan,
}

#[wasm_bindgen]
impl OnnxLinearPlan {
    pub fn info(&self) -> Result<String, JsValue> {
        serde_json::to_string(self.plan.info()).map_err(refused)
    }

    pub fn model(&self) -> Vec<u8> {
        self.plan.model().to_vec()
    }

    pub fn seal(
        &self,
        output_name: &str,
        shape_json: &str,
        values: &[f32],
    ) -> Result<String, JsValue> {
        let shape = serde_json::from_str(shape_json).map_err(refused)?;
        let receipt = self
            .plan
            .seal(output_name, shape, values.iter().copied())
            .map_err(refused)?;
        serde_json::to_string(&receipt).map_err(refused)
    }
}
