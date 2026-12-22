//! Exact native variant generation shared with the aggregate Rust binding.
#[path = "../../rust/nirs4all/src/generation.rs"]
mod generation;

#[wasm_bindgen::prelude::wasm_bindgen]
pub fn generate_variants_json(input: &str) -> Result<String, wasm_bindgen::JsValue> {
    generation::generate_variants_json(input).map_err(crate::refusal)
}

/// Resolve public PLS controls through the native owner before host parameter transport.
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn pls_role_pipeline_contract_json(input: &str) -> Result<String, wasm_bindgen::JsValue> {
    let params: std::collections::BTreeMap<String, serde_json::Value> =
        serde_json::from_str(input).map_err(crate::refusal)?;
    let contract = crate::methods_contracts::methods_pls_role_pipeline_contract(&params)
        .map_err(crate::refusal)?;
    serde_json::to_string(&contract).map_err(crate::refusal)
}
