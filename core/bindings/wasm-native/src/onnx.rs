//! JavaScript typed-array handoff to the common Core validation code.

use crate::refusal as refused;
use wasm_bindgen::prelude::*;

// Each plan remains bound to its own archive profile throughout the ORT call.
macro_rules! onnx_profile {
    ($profile:ident, $input:ty, $plan:ident, $write:ident, $inspect:ident, $prepare:ident) => {
        #[wasm_bindgen]
        pub fn $write(graph: &[u8], axes_json: &str) -> Result<Vec<u8>, JsValue> {
            let axes = serde_json::from_str(axes_json).map_err(refused)?;
            crate::$profile::write(graph, axes).map_err(refused)
        }

        #[wasm_bindgen]
        pub fn $inspect(archive: &[u8]) -> Result<String, JsValue> {
            let info = crate::$profile::inspect(archive).map_err(refused)?;
            serde_json::to_string(&info).map_err(refused)
        }

        #[wasm_bindgen]
        pub fn $prepare(
            archive: &[u8],
            request_json: &str,
            values: &[$input],
        ) -> Result<$plan, JsValue> {
            let request = serde_json::from_str(request_json).map_err(refused)?;
            let plan = crate::$profile::prepare(archive, request, values.iter().copied())
                .map_err(refused)?;
            Ok($plan { plan })
        }

        #[wasm_bindgen]
        pub struct $plan {
            plan: crate::$profile::Plan,
        }

        #[wasm_bindgen]
        impl $plan {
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
    };
}

onnx_profile!(
    n4a_onnx_linear,
    f32,
    OnnxLinearPlan,
    write_onnx_linear,
    inspect_onnx_linear,
    prepare_onnx_linear
);

onnx_profile!(
    n4a_onnx_neural,
    f64,
    OnnxNeuralPlan,
    write_onnx_neural,
    inspect_onnx_neural,
    prepare_onnx_neural
);
