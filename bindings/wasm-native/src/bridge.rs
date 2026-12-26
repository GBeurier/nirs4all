//! Synchronous, invocation-local transport to @nirs4all/methods.
use self::methods::{
    configure_methods_runtime_for_source, execute_loaded_methods_predictor_replay,
    MethodsPortablePredictorReplayInput,
};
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
#[allow(dead_code)] // No JavaScript host carries the calls yet.
#[path = "../../rust/nirs4all/src/methods/host.rs"]
pub(crate) mod host;
#[path = "../../rust/nirs4all/src/matrix_replay.rs"]
mod matrix_replay;
#[path = "../../rust/nirs4all/src/n4a_owner_native.rs"]
pub(crate) mod n4a_owner_native;
pub(crate) mod native_methods_replay {
    pub(crate) use super::matrix_replay::*;
    /// The host passes a Methods module that is already loaded, so there is no
    /// library file to attest here. `NativeRuntime` keeps the native signature.
    pub(crate) fn configure_attested_methods_runtime(
        path: &std::path::Path,
        _expected_sha256: &str,
    ) -> dag_ml_core::artifact_facets::FacetResult<super::methods::MethodsRuntime> {
        super::facets::configure_facet_methods_runtime(path)
    }
    pub(crate) fn configure_methods_runtime_for_source(_: &std::path::Path) -> Result<(), String> {
        Ok(())
    }
}
#[path = "../../rust/nirs4all/src/methods/controllers/pls.rs"]
mod pls;
#[path = "../../rust/nirs4all/src/portable_execution.rs"]
mod portable_execution;
#[path = "../../rust/nirs4all/src/methods/replay.rs"]
mod replay;
#[path = "../../rust/nirs4all/src/methods/controllers/residual.rs"]
pub(crate) mod residual;
#[path = "../../rust/nirs4all/src/methods/controllers/role_pipeline.rs"]
mod role_pipeline;
pub(crate) use native_methods_replay::MethodsArchiveMatrixPredictRequest;
#[path = "../../rust/nirs4all/src/pipeline_workflow.rs"]
pub(crate) mod pipeline_workflow;
#[path = "../../rust/nirs4all/src/procedure_charts.rs"]
pub(crate) mod procedure_charts;
#[path = "../../rust/nirs4all/src/package_training.rs"]
mod training;
pub(crate) use crate::n4a_owner_portable::io_package_provider::DatasetPackageMethodsProvider;
pub(crate) use nirs4all_io_dagml::DatasetPackage;
pub(crate) mod io_training {
    pub(crate) use super::{
        training::{execute_dataset_package_methods_training, execute_ranked_training},
        DatasetPackage, DatasetPackageMethodsProvider,
    };
}
pub(crate) mod methods {
    pub(crate) use super::{
        contracts,
        contracts::*,
        estimator::*,
        facets, host,
        pls::*,
        replay::*,
        residual,
        residual::{
            admit_prediction_join, admit_stacked_models, METHODS_RESIDUAL_FUSION_CONTROLLER,
        },
        role_pipeline::*,
    };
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
        pub(crate) fn configure(
            path: impl AsRef<std::path::Path>,
        ) -> Result<Self, super::native_methods_replay::NativeMethodsReplayError> {
            configure_methods_runtime_for_source(path.as_ref())
                .map_err(super::matrix_replay::replay_error)
        }
        /// One module serves the whole invocation: there is nothing to rebind.
        pub(crate) fn ensure_process_binding(
            &self,
        ) -> Result<(), super::native_methods_replay::NativeMethodsReplayError> {
            Ok(())
        }
        pub(crate) fn abi_version(&self) -> (u32, u32) {
            (self.0, self.1)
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
        pub(crate) fn ensure_n4mm_compatible(
            &self,
            a: &dag_ml_core::ArtifactRef,
        ) -> dag_ml_core::Result<()> {
            let (major, minor) = methods_n4mm_abi_requirement(a)?;
            validate_methods_abi_compatibility(self.0, self.1, major, minor)
        }
    }
    pub(crate) fn register_methods(
        registry: &mut dag_ml_core::RuntimeControllerRegistry,
        runtime: MethodsRuntime,
    ) -> dag_ml_core::Result<()> {
        register_methods_for_graph(registry, runtime, Default::default(), None).map(drop)
    }
    /// Register the same controller set for the joins of one signed graph.
    pub(crate) fn register_methods_for_graph(
        registry: &mut dag_ml_core::RuntimeControllerRegistry,
        runtime: MethodsRuntime,
        operands: MethodsOperandBindings,
        graph: Option<&dag_ml_core::GraphSpec>,
    ) -> dag_ml_core::Result<FeatureStore> {
        let store =
            register_host_feature_store(registry, runtime.clone(), operands, None, None, graph)?;
        registry.register(Box::new(MethodsRidgeController::new(runtime)))?;
        Ok(store)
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
#[wasm_bindgen]
pub fn browser_methods_json(
    op: &str,
    request: &str,
    source: &str,
    run: &str,
    host: Function,
) -> std::result::Result<String, JsError> {
    with_host(host, || execute(op, request, source, run))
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

/// Sealed `.n4a` bytes with the view of the same fit.
#[wasm_bindgen]
pub struct N4aSealed {
    bytes: Vec<u8>,
    view_json: String,
    warnings: Vec<String>,
}
#[wasm_bindgen]
impl N4aSealed {
    /// What the fit did not use.
    pub fn warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }
    /// The archive. It moves out: a second call returns an empty array.
    pub fn take_bytes(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.bytes)
    }
    pub fn view_json(&self) -> String {
        self.view_json.clone()
    }
}
fn sealed(production: n4a_owner_native::NativeProduction) -> Result<N4aSealed, String> {
    Ok(N4aSealed {
        view_json: crate::n4a_owner_portable::n4a_view_json(
            &production.container,
            &production.training,
        )?,
        warnings: production.training.outcome.warnings,
        bytes: production.container.into_archive_bytes().into_vec(),
    })
}
fn budget(working_bytes: Option<u64>) -> crate::n4a::N4aMemoryBudget {
    crate::n4a::N4aMemoryBudget::new(working_bytes)
}
fn open(
    archive: Vec<u8>,
    memory_budget: Option<u64>,
) -> Result<crate::n4a::OwnedN4a, crate::n4a::N4aError> {
    crate::n4a::open_owned_n4a_bytes(archive.into_boxed_slice(), budget(memory_budget))
}
fn loaded() -> n4a_owner_native::NativeRuntime<'static> {
    n4a_owner_native::NativeRuntime {
        library: Path::new("wasm"),
        expected_sha256: "",
    }
}

/// Train once from an IO record and a recipe, then seal the `.n4a` archive.
// Positional JavaScript signatures of the native actions.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen]
pub fn n4a_produce(
    record: &[u8],
    source_id: &str,
    recipe_json: &str,
    run_id: &str,
    container_id: &str,
    embed_training_record: bool,
    memory_budget: Option<u64>,
    host: Function,
    prediction_names: Option<Vec<String>>,
) -> Result<N4aSealed, JsError> {
    with_host(host, || {
        let recipe = n4a_owner_native::parse_native_recipe_json(recipe_json, budget(memory_budget))
            .map_err(|e| e.to_string())?;
        let request = n4a_owner_native::NativeProduceRequest {
            record,
            source_id,
            recipe: &recipe,
            runtime: loaded(),
            run_id,
            container_id,
            embed_training_record,
            memory_budget: budget(memory_budget),
        };
        if let Some(names) = prediction_names {
            let container = n4a_owner_native::produce_unscored_n4a_native(request, &names)
                .map_err(|e| e.to_string())?;
            return Ok(N4aSealed {
                view_json: crate::n4a_owner_portable::model_view_json(
                    &container,
                    Value::Null,
                    source_id,
                )?,
                warnings: Vec::new(),
                bytes: container.into_archive_bytes().into_vec(),
            });
        }
        n4a_owner_native::produce_n4a_native_with_view(request)
            .map_err(|e| e.to_string())
            .and_then(sealed)
    })
}

/// The recipe and source of a validated archive. The constructor needs no
/// Methods module, so an unsupported archive is refused before one is loaded.
#[wasm_bindgen]
pub struct N4aRetrainFacts {
    stored: crate::n4a_owner_portable::StoredTraining,
}
#[wasm_bindgen]
impl N4aRetrainFacts {
    #[wasm_bindgen(constructor)]
    pub fn new(archive: Vec<u8>, memory_budget: Option<u64>) -> Result<N4aRetrainFacts, JsError> {
        crate::n4a_owner_portable::read_stored_training(
            &open(archive, memory_budget)?,
            budget(memory_budget),
        )
        .map(|stored| Self { stored })
        .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Fit the stored recipe on a new IO record and seal the result. The mode
    /// `transfer` fits only the model, or the step of `new_model`.
    #[allow(clippy::too_many_arguments)]
    pub fn retrain(
        &self,
        record: &[u8],
        run_id: &str,
        container_id: &str,
        embed_training_record: bool,
        memory_budget: Option<u64>,
        host: Function,
        mode: &str,
        new_model: Option<String>,
    ) -> Result<N4aSealed, JsError> {
        with_host(host, || {
            let budget = budget(memory_budget);
            let mode = n4a_owner_native::RetrainMode::parse(mode, new_model.as_deref(), budget)
                .map_err(|e| e.to_string())?;
            let made = n4a_owner_native::retrain_stored(
                &self.stored,
                n4a_owner_native::NativeRetrainRequest {
                    mode,
                    record,
                    runtime: loaded(),
                    run_id,
                    container_id,
                    embed_training_record,
                    memory_budget: budget,
                },
            )
            .map_err(|e| e.to_string())?;
            Ok::<_, String>(N4aSealed {
                view_json: made.view_json()?,
                warnings: made.warnings,
                bytes: made.container.into_archive_bytes().into_vec(),
            })
        })
    }
}

/// One checked prediction. The constructor needs no Methods module, so an
/// unsupported archive or record is refused before one is loaded.
#[wasm_bindgen]
pub struct N4aPredictPlan {
    prepared: Option<crate::n4a_owner_portable::Prepared>,
    request_id: String,
}
#[wasm_bindgen]
impl N4aPredictPlan {
    /// `record` is `undefined` for the stored input or exact external IO bytes.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(constructor)]
    pub fn new(
        archive: Vec<u8>,
        entrypoint: &str,
        record: Option<Vec<u8>>,
        source_id: &str,
        partition: &str,
        require_training_schema: bool,
        request_id: &str,
        memory_budget: Option<u64>,
    ) -> Result<N4aPredictPlan, JsError> {
        use n4a_owner_native::{NativeInput, NativeSchemaPolicy};
        let request = n4a_owner_native::NativeActionRequest {
            entrypoint,
            input: record
                .as_deref()
                .map_or(NativeInput::Stored, NativeInput::External),
            source_id,
            partition,
            schema_policy: if require_training_schema {
                NativeSchemaPolicy::RequireTrainingSchema
            } else {
                NativeSchemaPolicy::AllowUnavailable
            },
            request_id,
            run_id: "",
            memory_budget: budget(memory_budget),
            runtime: loaded(),
        };
        n4a_owner_native::prepare_prediction(&open(archive, memory_budget)?, &request)
            .map(|prepared| Self {
                prepared: Some(prepared),
                request_id: request_id.into(),
            })
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Predict once. Returns `replay`, `receipt` and `sample_ids` as JSON.
    pub fn predict(&mut self, run_id: &str, host: Function) -> Result<String, JsError> {
        let prepared = self.prepared.take();
        with_host(host, || {
            let prediction = n4a_owner_native::predict_prepared_model(
                prepared.ok_or("this prediction has already run")?,
                &self.request_id,
                run_id,
                loaded(),
            )
            .map_err(|e| e.to_string())?;
            let replay = prediction.replay_json().map_err(|e| e.to_string())?;
            let names = pipeline_workflow::class_names(
                &replay,
                &prediction.sample_ids,
                &prediction.class_labels,
            )?;
            let mut value = json!({
                "replay": replay,
                "receipt": prediction.receipt,
                "sample_ids": prediction.sample_ids,
            });
            value.as_object_mut().unwrap().extend(names);
            serde_json::to_string(&value).map_err(|e| e.to_string())
        })
    }
}
fn execute(op: &str, request: &str, source: &str, run: &str) -> Transport<String> {
    use procedure_charts as charts;
    let input: Value = serde_json::from_str(request).map_err(|e| e.to_string())?;
    let runtime = Path::new("wasm");
    let result = match op {
        "portable" => {
            portable_execution::check_json_keys(request)?;
            // Validate the full catalog once before step lookups use the host index.
            methods::N4mManifest::from_json(&roles::manifest_json()?)
                .map_err(|error| error.to_string())?;
            portable_execution::run(&input, runtime)?
        }
        "train" => pipeline_workflow::run_pipeline(&input, source, runtime, run)?,
        "predict" => pipeline_workflow::predict_pipeline(&input, runtime, run)?,
        "procedure" => {
            let source =
                serde_json::from_value(input["source"].clone()).map_err(|e| e.to_string())?;
            let procedure =
                serde_json::from_value(input["operation"].clone()).map_err(|e| e.to_string())?;
            let chart =
                charts::run_procedure(&source, &procedure, run).map_err(|e| e.to_string())?;
            json!({"record_json":chart.record_json,"package_json":chart.package_json,"effective_input":chart.effective_input,"calls":chart.calls,"runtime":chart.runtime,"dsl_json":chart.dsl_json,"controller_manifests_json":chart.controller_manifests_json,"training_envelope_json":chart.training_envelope_json,"training_sample_ids_json":chart.training_sample_ids_json})
        }
        "numerical" => charts::run_numerical_procedure(
            &serde_json::from_value(input).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?,
        _ => return Err("unknown browser operation".into()),
    };
    Ok(result.to_string())
}

pub(crate) struct Context;
pub(crate) struct Config {
    scale_x: Option<bool>,
}
impl Context {
    pub fn new() -> Transport<Self> {
        Ok(Self)
    }
}
impl Config {
    pub fn new() -> Transport<Self> {
        Ok(Self { scale_x: None })
    }
    pub fn set_scale_x(&mut self, enabled: bool) -> Transport<&mut Self> {
        self.scale_x = Some(enabled);
        Ok(self)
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
fn matrix(v: JsValue) -> Transport<Matrix> {
    let get = |key: &str| Reflect::get(&v, &key.into()).map_err(exception);
    Ok(Matrix {
        data: get("data")?.unchecked_into::<Float64Array>().to_vec(),
        rows: get("rows")?.as_f64().ok_or("matrix rows")? as usize,
        cols: get("cols")?.as_f64().ok_or("matrix columns")? as usize,
    })
}
pub(crate) struct Model(JsValue);
impl Model {
    pub fn fit_ridge(
        _: &Context,
        config: &Config,
        x: MatrixRef,
        y: MatrixRef,
        lambda: f64,
    ) -> Transport<Self> {
        let scale_x = config.scale_x.into();
        call("ridge", &[x.into(), y.into(), lambda.into(), scale_x]).map(Self)
    }
    pub fn predict(&self, _: &Context, x: MatrixRef) -> Transport<Matrix> {
        matrix(call("predict", &[self.0.clone(), x.into()])?)
    }
    pub fn export_n4mm(&self) -> Transport<Vec<u8>> {
        Ok(Uint8Array::new(&call("n4mm", std::slice::from_ref(&self.0))?).to_vec())
    }
    pub fn import_n4mm(_: &Context, b: &[u8]) -> Transport<Self> {
        call("model", &[Uint8Array::from(b).into()]).map(Self)
    }
}
impl Drop for Model {
    fn drop(&mut self) {
        let _ = call("destroy", std::slice::from_ref(&self.0));
    }
}
pub(crate) fn inspect_methods_native_predictor_bytes_v1(
    id: &ControllerId,
    b: &[u8],
) -> dag_ml_core::Result<NativePredictorDescriptorV1> {
    let mut d: NativePredictorDescriptorV1 = call(
        "inspectModel",
        &[id.as_str().into(), Uint8Array::from(b).into()],
    )
    .and_then(decode)
    .map_err(DagMlError::RuntimeValidation)?;
    d.artifact_sha256 = format!("{:x}", sha2::Sha256::digest(b));
    d.descriptor_fingerprint = d.compute_fingerprint()?;
    d.validate()?;
    contracts::validate_methods_predictor_descriptor(&d)?;
    Ok(d)
}
use sha2::Digest;
pub(crate) mod n4m_roles {
    use super::*;
    type OutputAxis = (Option<String>, Vec<f64>);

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

    pub(crate) fn name_former_defaults(token: Value, state: &[u8]) -> Transport<Value> {
        let state = Uint8Array::from(state).into();
        decode(call("formerDefaults", &[token.to_string().into(), state])?)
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
        let method = roles::method_info(id)?;
        method.resolve(&values).map_err(|e| e.to_string())?;
        Ok((id.into(), roles::Params(values)))
    }

    pub(crate) fn uses_axis(method: &crate::methods::N4mManifestMethod) -> bool {
        method.uses("axis")
    }

    pub(crate) fn scalars(result: &roles::MethodResult) -> Transport<Vec<(String, f64)>> {
        let read: Vec<(String, Option<f64>)> =
            decode(call("scalars", std::slice::from_ref(&result.0))?)?;
        let read = read.into_iter();
        Ok(read
            .map(|(name, value)| (name, value.unwrap_or(f64::NAN)))
            .collect())
    }

    pub struct N4mRolePipeline;
    impl N4mRolePipeline {
        pub fn from_refit_states(recipe: &Value, states: &[&[u8]]) -> Transport<Value> {
            let bytes = states
                .iter()
                .map(|b| Uint8Array::from(*b))
                .collect::<Array>();
            decode(call(
                "roleEnvelope",
                &[recipe.to_string().into(), bytes.into()],
            )?)
        }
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
pub(crate) fn browser_options(req: &mut TrainingRequest, automatic: bool) -> Transport<()> {
    let opts: Value = decode(call("options", &[])?)?;
    if let Some(schema) = opts.get("schema") {
        req.campaign
            .metadata
            .insert("raw_source_schema".into(), schema.clone());
    }
    if let Some(seed) = opts["seed"].as_u64() {
        req.campaign.root_seed = Some(seed);
        req.options.seed = seed;
    }
    if automatic {
        if let Some(n) = opts["folds"].as_u64() {
            let split = req
                .campaign
                .split_invocation
                .as_mut()
                .and_then(|s| s.fold_set.as_mut())
                .ok_or("fold count requires automatic CV")?;
            let spec = KFoldSpec {
                n_splits: n as usize,
                shuffle: false,
                seed: None,
            };
            // Rows are dealt in dataset order, like the default folds.
            *split = spec
                .split_in_input_order("native:folds", &split.sample_ids)
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
