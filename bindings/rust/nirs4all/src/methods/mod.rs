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
pub mod host;
#[cfg(not(target_arch = "wasm32"))]
pub mod host_process;

#[cfg(feature = "methods-linked")]
mod linkage;
pub mod replay;
pub use replay::*;
pub mod robustness;
mod runtime_config;
pub use runtime_config::{MethodsRuntime, MethodsRuntimeIdentity, MethodsRuntimeLinkage};
#[cfg(test)]
#[path = "../../tests/support/methods.rs"]
pub(crate) mod test_runtime;
pub use crate::native_methods_replay::configure_methods_runtime_for_source;
