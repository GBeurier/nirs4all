//! Exact native variant generation shared with the aggregate Rust binding.
#[path = "../../rust/nirs4all/src/generation.rs"]
#[allow(dead_code)] // The browser needs only part of it.
pub(crate) mod generation;

/// Expand the generators of a recipe. The text keeps the order of the keys.
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn expand_recipe_json(input: &str) -> Result<String, wasm_bindgen::JsValue> {
    generation::expand_recipe_json(input).map_err(crate::refusal)
}

/// The words of the recipe language, with their place, status and text.
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn recipe_keywords_json() -> Result<String, wasm_bindgen::JsValue> {
    generation::recipe_keywords_json().map_err(crate::refusal)
}
