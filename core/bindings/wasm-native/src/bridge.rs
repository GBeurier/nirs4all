//! Synchronous calls to Methods and JavaScript for one command.
pub(crate) use crate::methods_contracts as contracts;
use dag_ml_core::training::PredictionSource;
use dag_ml_core::*;
use js_sys::{Array, BigInt64Array, Float64Array, Function, Object, Reflect, Uint8Array};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::result::Result;
use wasm_bindgen::prelude::*;
#[path = "../../rust/nirs4all/src/methods/controllers/estimator.rs"]
mod estimator;
#[path = "../../rust/nirs4all/src/methods/facets.rs"]
pub(crate) mod facets;
#[path = "../../rust/nirs4all/src/methods/host.rs"]
pub(crate) mod host;
#[path = "../../rust/nirs4all/src/methods/host_metric.rs"]
pub(crate) mod host_metric;
#[path = "../../rust/nirs4all/src/matrix_cohort.rs"]
mod matrix_cohort;
#[path = "../../rust/nirs4all/src/n4a_owner_native.rs"]
pub(crate) mod n4a_owner_native;
pub(crate) mod methods_library {
    pub(crate) use super::matrix_cohort::*;
    /// The host passes a Methods module that is already loaded, so there is no
    /// library file to attest here. `NativeRuntime` keeps the native signature.
    pub(crate) fn configure_attested_methods_runtime(
        path: &std::path::Path,
        _expected_sha256: &str,
    ) -> dag_ml_core::artifact_facets::FacetResult<super::methods::MethodsRuntime> {
        super::methods::configure_methods_runtime_for_source(path).map_err(|error| {
            dag_ml_core::artifact_facets::FacetRefusal::RuntimeUnavailable {
                source: error.into(),
            }
        })
    }
    pub(crate) use super::methods::configure_methods_runtime_for_source;
}
#[path = "../../rust/nirs4all/src/package_training.rs"]
pub(crate) mod package_training;
#[path = "../../rust/nirs4all/src/pipeline_workflow.rs"]
pub(crate) mod pipeline_workflow;
#[path = "../../rust/nirs4all/src/procedure_charts.rs"]
pub(crate) mod procedure_charts;
#[path = "../../rust/nirs4all/src/methods/replay.rs"]
mod replay;
#[path = "../../rust/nirs4all/src/methods/controllers/residual.rs"]
pub(crate) mod residual;
pub(crate) use crate::n4a_owner_portable::io_package_provider::DatasetPackageMethodsProvider;
pub(crate) use nirs4all_io_dagml::DatasetPackage;
pub(crate) mod methods {
    pub(crate) use super::{
        contracts,
        contracts::*,
        estimator::*,
        facets, host, host_metric,
        replay::*,
        residual,
        residual::{
            admit_prediction_join, admit_stacked_models, METHODS_RESIDUAL_FUSION_CONTROLLER,
        },
    };
    pub(crate) mod controllers {
        pub(crate) mod optimizer {
            pub(crate) use super::super::super::optimizer::{create_options, create_space};
        }
    }
    #[derive(Clone)]
    pub(crate) struct MethodsRuntime(u32, u32);
    pub(crate) fn configure_methods_runtime_for_source(
        _: &std::path::Path,
    ) -> Result<MethodsRuntime, String> {
        let version = super::call("abi", &[])?;
        let abi = version.as_string().ok_or("missing Methods ABI")?;
        let (major, minor) = abi.split_once('.').ok_or("invalid Methods ABI")?;
        Ok(MethodsRuntime(
            major.parse().map_err(|_| "invalid ABI major")?,
            minor.parse().map_err(|_| "invalid ABI minor")?,
        ))
    }
    impl MethodsRuntime {
        /// One module serves the whole invocation: there is nothing to rebind.
        pub(crate) fn ensure_process_binding(
            &self,
        ) -> Result<(), super::methods_library::MethodsError> {
            Ok(())
        }
        pub(crate) fn ensure_n4me_compatible(
            &self,
            a: &dag_ml_core::ArtifactRef,
        ) -> dag_ml_core::Result<()> {
            validate_methods_artifact(a)?;
            validate_methods_abi_compatibility(
                self.0,
                self.1,
                METHODS_ABI_MAJOR,
                METHODS_N4ME_MIN_ABI_MINOR,
            )
        }
    }
    /// Register the controllers of Methods for the joins of one graph.
    pub(crate) fn register_methods_for_graph(
        registry: &mut dag_ml_core::RuntimeControllerRegistry,
        runtime: MethodsRuntime,
        operands: MethodsOperandBindings,
        graph: Option<&dag_ml_core::GraphSpec>,
    ) -> dag_ml_core::Result<FeatureStore> {
        register_host_feature_store(registry, runtime, operands, None, None, graph)
    }
}
pub(crate) type Error = String;
type Transport<T> = std::result::Result<T, Error>;
thread_local! {
    static HOST: RefCell<Option<Function>> = const { RefCell::new(None) };
}
fn exception(e: JsValue) -> String {
    Reflect::get(&e, &"message".into())
        .ok()
        .and_then(|v| v.as_string())
        .or_else(|| e.as_string())
        .unwrap_or_else(|| format!("{e:?}"))
}
pub(crate) fn call(name: &str, args: &[JsValue]) -> Transport<JsValue> {
    HOST.with(|host| {
        let host = host.borrow();
        let host = host.as_ref().ok_or("Methods runtime is not bound")?;
        let a = Array::of1(&name.into());
        for v in args {
            a.push(v);
        }
        host.apply(&JsValue::UNDEFINED, &a).map_err(exception)
    })
}
pub(crate) fn decode<T: serde::de::DeserializeOwned>(v: JsValue) -> Transport<T> {
    serde_json::from_str(&v.as_string().ok_or("expected JSON from Methods")?)
        .map_err(|e| e.to_string())
}

/// The controller of a JavaScript operator lives in the page for this command.
pub(crate) struct JavaScript;

impl host::Host for JavaScript {
    fn language(&self) -> &str {
        "javascript"
    }

    fn call(&self, request: &host::HostCall<'_>) -> Result<host::HostAnswer, host::HostError> {
        let values = |matrix: Option<&dag_ml_core::runtime::NumericMatrix>| {
            matrix.map_or(JsValue::NULL, |m| Float64Array::from(&m.values[..]).into())
        };
        let args = [
            serde_json::to_string(request).unwrap().into(),
            values(request.rows.x),
            values(request.rows.y),
            request
                .state
                .map_or(JsValue::NULL, |bytes| Uint8Array::from(bytes).into()),
        ];
        let reply = call("javascript", &args).map_err(|message| host::HostError {
            message,
            refused: true,
            pruned: false,
        })?;
        let reply: Array = reply.unchecked_into();
        let fields = reply.get(0).as_string().unwrap();
        let block = Uint8Array::new(&reply.get(1)).to_vec();
        host::HostAnswer::from_frame(&fields, block.into())
    }
}

pub(crate) fn with_host<T, E: fmt::Display>(
    host: Function,
    action: impl FnOnce() -> Result<T, E>,
) -> Result<T, JsError> {
    HOST.with(|slot| {
        if slot.borrow().is_some() {
            return Err(JsError::new("reentrant Methods invocation"));
        }
        slot.replace(Some(host));
        let result = action();
        slot.replace(None);
        result.map_err(|e| JsError::new(&e.to_string()))
    })
}

pub(crate) struct Context;
impl Context {
    pub fn new() -> Transport<Self> {
        Ok(Self)
    }
}
#[derive(Clone, Copy)]
pub(crate) struct MatrixRef<'a> {
    data: &'a [f64],
    rows: usize,
    cols: usize,
}
impl<'a> MatrixRef<'a> {
    pub fn row_major(data: &'a [f64], rows: usize, cols: usize) -> Transport<Self> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err("invalid matrix dimensions".into());
        }
        Ok(Self { data, rows, cols })
    }
}
impl From<MatrixRef<'_>> for JsValue {
    fn from(m: MatrixRef<'_>) -> Self {
        let obj = Object::new();
        Reflect::set(&obj, &"data".into(), &Float64Array::from(m.data)).unwrap();
        Reflect::set(&obj, &"rows".into(), &m.rows.into()).unwrap();
        Reflect::set(&obj, &"cols".into(), &m.cols.into()).unwrap();
        obj.into()
    }
}
pub(crate) struct Matrix {
    pub data: Vec<f64>,
    pub rows: usize,
    pub cols: usize,
}
impl Matrix {
    pub fn as_ref(&self) -> MatrixRef<'_> {
        MatrixRef {
            data: &self.data,
            rows: self.rows,
            cols: self.cols,
        }
    }
}
fn matrix(v: JsValue) -> Transport<Matrix> {
    let get = |key: &str| Reflect::get(&v, &key.into()).map_err(exception);
    Ok(Matrix {
        data: get("data")?.unchecked_into::<Float64Array>().to_vec(),
        rows: get("rows")?.as_f64().ok_or("matrix rows")? as usize,
        cols: get("cols")?.as_f64().ok_or("matrix columns")? as usize,
    })
}
pub(crate) mod n4m_roles {
    use super::*;
    type OutputAxis = (Option<String>, Vec<f64>);

    pub(crate) fn context() -> Transport<Context> {
        Context::new()
    }

    pub(crate) fn output_axis(
        estimator: &roles::Estimator,
        label: &str,
        width: usize,
    ) -> Transport<Option<OutputAxis>> {
        decode(call(
            "outputAxis",
            &[estimator.0.clone(), label.into(), width.into()],
        )?)
    }

    /// Method id and parameters of one recipe token.
    pub(crate) fn recipe_step(_: &Context, token: &Value) -> Transport<(String, roles::Params)> {
        let class = token.as_str().or_else(|| token["class"].as_str());
        let id = class.and_then(|class| class.strip_prefix("n4m:"));
        let id = id.ok_or_else(|| format!("'{token}' is not an n4m:<method id> token"))?;
        let values = match token.get("params") {
            None | Some(Value::Null) => BTreeMap::new(),
            Some(values) => serde_json::from_value(values.clone())
                .map_err(|_| format!("{id}: params must be a mapping, got {values}"))?,
        };
        let mut method = roles::method_info(id)?;
        // The caller can add a parameter of the data to these: Methods refuses one that is absent.
        for parameter in &mut method.params {
            parameter.required = false;
        }
        method.resolve(&values).map_err(|e| e.to_string())?;
        Ok((id.into(), roles::Params(values, id.into())))
    }

    pub(crate) fn uses_axis(method: &crate::methods::N4mManifestMethod) -> bool {
        method.uses("axis")
    }

    pub(crate) fn scalars(result: &roles::MethodResult) -> Transport<Vec<(String, f64)>> {
        let read: Vec<(String, Value)> = decode(call("scalars", std::slice::from_ref(&result.0))?)?;
        let read = read.into_iter();
        Ok(read
            .map(|(name, value)| {
                (
                    name,
                    value
                        .as_f64()
                        .or_else(|| value.as_str()?.parse().ok())
                        .unwrap_or(f64::NAN),
                )
            })
            .collect())
    }
}
pub(crate) fn procedure_chart_runtime() -> Transport<procedure_charts::ProcedureChartRuntime> {
    let v: Value = decode(call("version", &[])?)?;
    let text = |k: &str| v[k].as_str().unwrap_or_default().to_owned();
    Ok(procedure_charts::ProcedureChartRuntime {
        linkage: "wasm".into(),
        library_path: String::new(),
        source_library_path: String::new(),
        library_sha256: text("sha256"),
        abi: text("abi"),
        version: text("version"),
        revision: text("revision"),
        controller_version: format!(
            "n4m-wasm-{}-{}-{}",
            text("abi"),
            text("revision"),
            text("sha256")
        ),
    })
}
pub(crate) fn procedure_outputs(result: &roles::MethodResult) -> Transport<Vec<ProcedureOutput>> {
    decode(call("outputs", std::slice::from_ref(&result.0))?)
}
#[path = "explain.rs"]
pub(crate) mod explain;
#[path = "optimizer.rs"]
mod optimizer;
pub(crate) use optimizer::{ConstraintKind, Optimizer, TrialError, TrialStatus};
#[path = "preflight.rs"]
pub(crate) mod preflight;
#[path = "role_transport.rs"]
pub(crate) mod roles;
#[path = "transfer.rs"]
pub(crate) mod transfer;
pub(crate) fn observing() -> bool {
    call("observing", &[])
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}
