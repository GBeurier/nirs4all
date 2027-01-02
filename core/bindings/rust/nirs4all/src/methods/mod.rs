pub const UPSTREAM_KEY: &str = "methods";
pub mod contracts;
pub use contracts::*;
pub mod controllers;
pub use controllers::*;
pub(crate) use controllers::{
    admit_prediction_join, admit_stacked_models, METHODS_RESIDUAL_FUSION_CONTROLLER,
};
pub mod facets;
pub use facets::*;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod file_host;
pub mod host;
pub(crate) mod host_metric;
#[cfg(not(target_arch = "wasm32"))]
pub mod host_process;

#[cfg(feature = "methods-linked")]
mod linkage;
pub mod replay;
pub(crate) use replay::*;
mod runtime_config;
pub use runtime_config::{MethodsRuntime, MethodsRuntimeIdentity, MethodsRuntimeLinkage};
#[cfg(test)]
#[path = "../../tests/support/methods.rs"]
pub(crate) mod test_runtime;
pub use crate::methods_library::{configure_methods_runtime_for_source, find_methods_library_with};
