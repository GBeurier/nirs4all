//! Admission for the declared linear portable profiles. No buffers or operators run here.
use dag_ml_core::{
    compile_pipeline_dsl_with_generation_and_controller_registry, validate_branch_id,
    CompiledPipelineDsl, ControllerRegistry, DagMlError, DataBinding, GenerationChoice,
    GenerationDimension, GenerationSpec, GenerationStrategy, NodeId, PipelineDslSpec, Result,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// The qualified Methods 1.5 cohort uses the n4m 0.5 binding's ABI 2.24 floor.
/// This ABI floor does not qualify private numerical snapshots sharing that ABI.
pub const PORTABLE_RUN_METHODS_MIN_ABI: (u32, u32) =
    (super::METHODS_ABI_MAJOR, super::METHODS_RUNTIME_ABI_MINOR);

pub const PORTABLE_LINEAR_PROFILE: &str = "portable_linear_regression.v1";
pub const PORTABLE_STEPS_CONTROLLER: &str = "controller:methods.native.pipeline_steps";
pub const PORTABLE_STEPS_VERSION: &str = "1.1.0";
/// Declared `n4m.SparsePLSDA` terminal: accuracy over integral class ids.
pub const PORTABLE_CLASSIFICATION_PROFILE: &str = "portable_linear_classification.v1";
pub const PORTABLE_CLASSIFIER_CONTROLLER: &str =
    "controller:methods.native.pipeline_steps_classifier";
pub const PORTABLE_CLASSIFIER_VERSION: &str = "1.0.0";
pub(super) const SPARSE_PLS_DA: &str = "models.sparse.sparse_pls_da";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortableLinearAdmission {
    pub schema_version: u32,
    pub profile: String,
    pub owner_profile: String,
    pub mode: String,
    pub name: String,
    pub splitter: Option<Value>,
    pub preprocessing: Vec<Value>,
    #[serde(rename = "nComponents")]
    pub n_components: Vec<i32>,
    pub recipe: Vec<Value>,
    pub candidates: Vec<BTreeMap<String, Value>>,
    pub evaluation: Value,
    pub root_seed: Option<u64>,
}

pub(super) fn refuse(path: &str, message: impl std::fmt::Display) -> DagMlError {
    DagMlError::GraphValidation(format!("{path}: {message}"))
}

fn keys(object: &Map<String, Value>, allowed: &[&str], path: &str) -> Result<()> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) && !matches!(key.as_str(), "_comment" | "comment") {
            return Err(refuse(
                &format!("{path}.{key}"),
                if key.starts_with('_') {
                    "unsupported execution intent"
                } else {
                    "unsupported portable field"
                },
            ));
        }
    }
    Ok(())
}

fn object(value: &Value, path: &str) -> Result<Map<String, Value>> {
    value
        .as_object()
        .cloned()
        .ok_or_else(|| refuse(path, "object required"))
}

fn number(value: &Value, path: &str) -> Result<f64> {
    let n = value
        .as_f64()
        .or_else(|| value.as_str().and_then(|s| s.trim().parse().ok()));
    n.filter(|n| n.is_finite())
        .ok_or_else(|| refuse(path, "finite number required"))
}

fn integer(value: &Value, minimum: i32, path: &str) -> Result<i32> {
    let n = number(value, path)?;
    if n.fract() != 0.0 || n < minimum as f64 || n > i32::MAX as f64 {
        return Err(refuse(
            path,
            format!("integer in {minimum}..i32::MAX required"),
        ));
    }
    Ok(n as i32)
}

fn defaults(params: &mut Map<String, Value>, values: Value) {
    for (key, value) in values.as_object().expect("static defaults") {
        params.entry(key.clone()).or_insert_with(|| value.clone());
    }
}

/// Alias interpretation belongs to this owner profile, never to a binding runner.
pub(super) fn method(class: &str) -> Option<&str> {
    Some(match class {
        "n4m.SNV"
        | "preprocessing.snv"
        | "nirs4all.operators.transforms.SNV"
        | "nirs4all.operators.transforms.StandardNormalVariate"
        | "nirs4all.operators.transforms.scalers.StandardNormalVariate" => {
            "preprocessing.scatter.snv"
        }
        "n4m.SavitzkyGolay"
        | "preprocessing.savgol"
        | "nirs4all.operators.transforms.SavitzkyGolay"
        | "nirs4all.operators.transforms.nirs.SavitzkyGolay" => {
            "preprocessing.derivatives.savitzky_golay"
        }
        "sklearn.cross_decomposition.PLSRegression"
        | "sklearn.cross_decomposition._pls.PLSRegression"
        | "n4m.PLS"
        | "n4m.PLSRegression" => "models.pls.pls_regression",
        "n4m.SimplePLS" => "models.pls.pls_fit_simple",
        "vsn" => "preprocessing.scatter.vsn",
        "n4m.CorrelationWeightedSNV" => "preprocessing.scatter.correlation_weighted_snv",
        "n4m.LSNV" | "preprocessing.local_snv" => "preprocessing.scatter.local_snv",
        "n4m.RNV" | "preprocessing.robust_snv" => "preprocessing.scatter.robust_snv",
        "n4m.AreaNormalization" | "preprocessing.area_normalization" => {
            "preprocessing.scatter.area_normalization"
        }
        "n4m.Detrend" | "preprocessing.detrend" => "preprocessing.baselines.detrend",
        "n4m.MSC" | "preprocessing.msc" => "preprocessing.scatter.msc",
        "n4m.EMSC" | "preprocessing.emsc" => "preprocessing.scatter.emsc",
        "n4m.SPA" => "selection.spa",
        "n4m.Ridge" => "models.regularized.ridge",
        "n4m.RidgePLS" => "models.regularized.ridge_pls",
        "n4m.RobustPLS" => "models.regularized.robust_pls",
        "n4m.CPPLS" => "models.pls.cppls",
        "n4m.SparseSIMPLS" => "models.sparse.sparse_simpls",
        "n4m.ECR" => "models.specialized.ecr",
        "n4m.ContinuumRegression" => "models.regularized.continuum_regression",
        "n4m.MIRPLS" => "models.multiblock.mir_pls",
        "n4m.FusedSparsePLS" => "models.sparse.fused_sparse_pls",
        "n4m.BaggingPLS" => "models.ensembles.bagging_pls",
        "n4m.BoostingPLS" => "models.ensembles.boosting_pls",
        "n4m.RandomSubspacePLS" => "models.ensembles.random_subspace_pls",
        "n4m.NPLS" => "models.specialized.tensor_pls",
        "n4m.MBPLS" => "models.multiblock.mb_pls",
        "n4m.GroupSparsePLS" => "models.sparse.group_sparse_pls",
        _ => canonical_method(class).filter(|id| dag_ml_core::is_portable_procedure_id(id))?,
    })
}

/// The selector that `n4m.Selector` names. Its parameters become those of the method.
pub(super) fn selector(params: &mut Map<String, Value>, path: &str) -> Result<String> {
    keys(
        params,
        &["method", "method_id", "n_components", "method_params"],
        &format!("{path}.params"),
    )?;
    if params.contains_key("method") && params.contains_key("method_id") {
        return Err(refuse(path, "Selector method and method_id conflict"));
    }
    let method = params
        .remove("method_id")
        .or_else(|| params.remove("method"))
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| refuse(path, "Selector method required"))?;
    let count = params
        .remove("n_components")
        .ok_or_else(|| refuse(path, "Selector n_components required"))?;
    let nested = params.remove("method_params").unwrap_or_else(|| json!({}));
    *params = object(&nested, &format!("{path}.params.method_params"))?;
    params.insert("n_components".into(), json!(integer(&count, 1, path)?));
    if method.starts_with("selection.") {
        return Ok(method);
    }
    if method == "spa_select" && !params.contains_key("preset") && !params.contains_key("procedure")
    {
        return Err(refuse(path, "ambiguous historical SPA alias; declare selection.spa with an explicit preset or procedure"));
    }
    let name = method
        .strip_suffix("_select")
        .ok_or_else(|| refuse(path, "Selector requires a named native selector"))?;
    Ok(format!("selection.{name}"))
}

fn canonical_method(class: &str) -> Option<&str> {
    if let Some(id) = class.strip_prefix("n4m:") {
        return Some(id);
    }
    let (family, _) = class.split_once('.')?;
    matches!(
        family,
        "aom_pop"
            | "augmentation"
            | "diagnostics"
            | "filters"
            | "model_selection"
            | "models"
            | "preprocessing"
            | "selection"
            | "splitters"
            | "utilities"
    )
    .then_some(class)
}

/// Complete no-fit regression admission, shared by preview, Rust execution,
/// exports and sessions. A declared SparsePLSDA terminal stays unsupported here.
pub fn admit_portable_linear(value: &Value) -> Result<PortableLinearAdmission> {
    admit(value, false)
}

/// Owner admission for the portable commands: the profile is derived from the
/// declared terminal model (`n4m.SparsePLSDA` selects classification).
pub fn admit_portable_pipeline(value: &Value) -> Result<PortableLinearAdmission> {
    let steps = value.as_array().or_else(|| {
        value
            .get("pipeline")
            .or_else(|| value.get("steps"))
            .and_then(Value::as_array)
    });
    if steps.is_some_and(|steps| steps.iter().any(feature_graph_intent)) {
        return admit_portable_feature_graph(value);
    }
    admit(value, true)
}

/// Expand the strict portable generator grammar without loading operators.
/// GenerationSpec owns structural order; each resulting model owns its own
/// component sweep, which varies innermost even when no structural axes exist.
pub fn expand_portable_pipeline(value: &Value) -> Result<Vec<Value>> {
    enum Slot {
        Literal(Value),
        Axis(String),
    }

    fn mapping<'a>(value: &'a Value, path: &str) -> Result<&'a Map<String, Value>> {
        value
            .as_object()
            .filter(|map| map.keys().any(|key| !key.is_empty()))
            .ok_or_else(|| refuse(path, "portable generator stages must be mappings"))
    }

    fn axis(value: &Value, path: &str, dimensions: &mut Vec<GenerationDimension>) -> Result<Slot> {
        let map = mapping(value, path)?;
        let options = if let Some(options) = map.get("_or_") {
            if map.len() != 1 {
                return Err(refuse(path, "portable _or_ must be the only key"));
            }
            let options = options
                .as_array()
                .filter(|options| !options.is_empty())
                .ok_or_else(|| refuse(&format!("{path}._or_"), "non-empty step array required"))?;
            for (index, option) in options.iter().enumerate() {
                let path = format!("{path}._or_[{index}]");
                let option = mapping(option, &path)?;
                if option.contains_key("_or_") || option.contains_key("_cartesian_") {
                    return Err(refuse(&path, "nested portable generators are unsupported"));
                }
            }
            options.clone()
        } else {
            vec![value.clone()]
        };
        // Deterministic stages do not consume a GenerationSpec dimension.
        if options.len() == 1 {
            return Ok(Slot::Literal(
                options.into_iter().next().expect("non-empty options"),
            ));
        }
        let name = format!("axis:{:04}", dimensions.len());
        dimensions.push(GenerationDimension {
            name: name.clone(),
            choices: options
                .into_iter()
                .enumerate()
                .map(|(index, value)| GenerationChoice {
                    label: format!("choice:{index}"),
                    value,
                    param_overrides: Vec::new(),
                    active_subsequence: None,
                })
                .collect(),
        });
        Ok(Slot::Axis(name))
    }

    fn with_steps(value: &Value, key: Option<&str>, steps: Vec<Value>) -> Value {
        match key {
            Some(key) => {
                let mut definition = value.clone();
                definition[key] = Value::Array(steps);
                definition
            }
            None => Value::Array(steps),
        }
    }

    let (steps, key) = if let Some(steps) = value.as_array() {
        (steps, None)
    } else {
        let root = value
            .as_object()
            .ok_or_else(|| refuse("$", "object or step array required"))?;
        let key = if root.contains_key("pipeline") {
            "pipeline"
        } else {
            "steps"
        };
        let steps = root
            .get(key)
            .and_then(Value::as_array)
            .ok_or_else(|| refuse("$.pipeline", "step array required"))?;
        (steps, Some(key))
    };
    let mut dimensions = Vec::new();
    let mut slots = Vec::new();
    for (index, step) in steps.iter().enumerate() {
        let path = format!("$.pipeline[{index}]");
        let map = mapping(step, &path)?;
        if map.contains_key("_or_") {
            slots.push(axis(step, &path, &mut dimensions)?);
        } else if let Some(stages) = map.get("_cartesian_") {
            if map.len() != 1 {
                return Err(refuse(&path, "portable _cartesian_ must be the only key"));
            }
            let stages = stages
                .as_array()
                .filter(|stages| !stages.is_empty())
                .ok_or_else(|| {
                    refuse(
                        &format!("{path}._cartesian_"),
                        "non-empty stage array required",
                    )
                })?;
            for (index, stage) in stages.iter().enumerate() {
                let path = format!("{path}._cartesian_[{index}]");
                if mapping(stage, &path)?.contains_key("_cartesian_") {
                    return Err(refuse(
                        &path,
                        "nested portable cartesian generators are unsupported",
                    ));
                }
                slots.push(axis(stage, &path, &mut dimensions)?);
            }
        } else {
            slots.push(Slot::Literal(step.clone()));
        }
    }
    let generation = GenerationSpec {
        strategy: if dimensions.is_empty() {
            GenerationStrategy::None
        } else {
            GenerationStrategy::Cartesian
        },
        dimensions,
        max_variants: Some(10_000),
        ..GenerationSpec::default()
    };
    let structural = dag_ml_core::enumerate_variants(&generation, None)
        .map_err(|error| refuse("$.pipeline", error))?;
    let mut definitions = Vec::new();
    for variant in structural {
        let mut steps = Vec::new();
        for slot in &slots {
            match slot {
                Slot::Literal(value) => steps.push(value.clone()),
                Slot::Axis(name) => steps.push(variant.choices[name].value.clone()),
            }
        }
        let structural = with_steps(value, key, steps.clone());
        let admission = admit_portable_pipeline(&structural)?;
        if admission.splitter.is_some() {
            let index = steps
                .iter()
                .position(|step| {
                    step.get("class")
                        .and_then(Value::as_str)
                        .and_then(distance_splitter)
                        .is_some()
                })
                .expect("admitted portable splitter");
            return Err(refuse(
                &format!("$.pipeline[{index}]"),
                "portable pipeline variants do not include splitters",
            ));
        }
        let model_index = steps
            .iter()
            .rposition(|step| step.get("model").is_some())
            .expect("admitted terminal model");
        let ranged = steps[model_index].get("_range_").is_some();
        let count = if ranged {
            admission.n_components.len()
        } else {
            1
        };
        if definitions.len() + count > 10_000 {
            return Err(refuse(
                "$.pipeline",
                "portable generator exceeds 10000 variants including components",
            ));
        }
        if !ranged {
            definitions.push(structural);
            continue;
        }
        for components in admission.n_components {
            let mut concrete = steps.clone();
            // Rebuild instead of swap-removing keys: Core enables preserve_order.
            let mut step: Map<String, Value> = concrete[model_index]
                .as_object()
                .expect("admitted model step")
                .iter()
                .filter(|(key, _)| !matches!(key.as_str(), "_range_" | "param"))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            let model = step
                .get_mut("model")
                .and_then(Value::as_object_mut)
                .expect("admitted model mapping");
            let params = model
                .entry("params")
                .or_insert_with(|| json!({}))
                .as_object_mut()
                .expect("admitted model params");
            params.insert("n_components".into(), json!(components));
            concrete[model_index] = Value::Object(step);
            let definition = with_steps(value, key, concrete);
            admit_portable_pipeline(&definition)?;
            definitions.push(definition);
        }
    }
    Ok(definitions)
}

/// Branches, train augmentation and terminal per-column fit inputs exist only
/// in the feature graph profile. Without these declared intents MBPLS and
/// GroupSparsePLS keep their unchanged linear admission.
fn feature_graph_intent(step: &Value) -> bool {
    if step.get("branch").is_some()
        || step.get("merge").is_some()
        || step.get("train_augmentation").is_some()
    {
        return true;
    }
    let model = &step["model"];
    match model["class"].as_str() {
        Some("n4m.MBPLS") => model["params"].get("block_sizes").is_some(),
        Some("n4m.GroupSparsePLS") => model["params"].get("group_assignment").is_some(),
        _ => false,
    }
}

pub(crate) fn portable_seed(root: &Map<String, Value>) -> Result<Option<u64>> {
    root.get("random_state")
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| refuse("$.random_state", "nonnegative integer required"))
        })
        .transpose()
}

fn admit(value: &Value, classification_allowed: bool) -> Result<PortableLinearAdmission> {
    let root = if value.is_array() {
        json!({"pipeline":value})
    } else {
        value.clone()
    };
    let root = object(&root, "$")?;
    keys(
        &root,
        &["pipeline", "steps", "name", "description", "random_state"],
        "$",
    )?;
    if root.contains_key("pipeline") && root.contains_key("steps") {
        return Err(refuse("$", "ambiguous pipeline and steps"));
    }
    let steps = root
        .get("pipeline")
        .or_else(|| root.get("steps"))
        .and_then(Value::as_array)
        .ok_or_else(|| refuse("$.pipeline", "step array required"))?;
    let root_seed = portable_seed(&root)?;
    let mut splitter = None;
    let mut recipe = Vec::new();
    let mut preprocessing = Vec::new();
    let mut candidates = Vec::new();
    let mut components = Vec::new();
    let mut model_seen = false;
    let mut classification = false;
    for (index, value) in steps.iter().enumerate() {
        let path = format!("$.pipeline[{index}]");
        if value.is_object()
            && value
                .as_object()
                .unwrap()
                .keys()
                .all(|k| matches!(k.as_str(), "_comment" | "comment"))
        {
            continue;
        }
        if model_seen {
            return Err(refuse(&path, "model must be the final step"));
        }
        let step = object(value, &path)?;
        keys(
            &step,
            &["class", "params", "model", "_range_", "param", "name"],
            &path,
        )?;
        let terminal = step.contains_key("model");
        if terminal && step.contains_key("class") {
            return Err(refuse(&path, "class and model conflict"));
        }
        if terminal && step.contains_key("params") {
            return Err(refuse(
                &path,
                "terminal params must be declared inside model",
            ));
        }
        if !terminal && (step.contains_key("_range_") || step.contains_key("param")) {
            return Err(refuse(
                &path,
                "only terminal component ranges are supported",
            ));
        }
        let spec = if terminal {
            object(&step["model"], &format!("{path}.model"))?
        } else {
            step.clone()
        };
        if terminal {
            keys(&spec, &["class", "params"], &format!("{path}.model"))?;
        }
        let class = spec
            .get("class")
            .and_then(Value::as_str)
            .ok_or_else(|| refuse(&path, "class required"))?;
        let mut params = match spec.get("params") {
            None => Map::new(),
            Some(v) => object(v, &format!("{path}.params"))?,
        };
        params.remove("_comment");
        params.remove("comment");
        if let Some(kind) = distance_splitter(class) {
            if terminal || splitter.is_some() {
                return Err(refuse(&path, "one optional splitter required"));
            }
            if params.contains_key("n_train") {
                return Err(refuse(
                    &format!("{path}.params.n_train"),
                    format!("unsupported portable {kind} count, use test_size"),
                ));
            }
            keys(&params, &["test_size"], &format!("{path}.params"))?;
            let size = number(
                params.get("test_size").unwrap_or(&json!(0.25)),
                &format!("{path}.params.test_size"),
            )?;
            if size <= 0.0 || size >= 1.0 {
                return Err(refuse(&path, "test_size must be between zero and one"));
            }
            // The prefix belongs to the design of the split. Its fitted
            // state never becomes part of the estimator trained on a fold.
            let mut design = json!({"type":kind,"params":{"test_size":size}});
            if !recipe.is_empty() {
                if recipe.iter().any(|step: &Value| {
                    !step["methodId"]
                        .as_str()
                        .is_some_and(|id| id.starts_with("preprocessing."))
                }) {
                    return Err(refuse(&path, format!("only X preprocessing may precede {kind}. Place selection and sample filtering after the splitter")));
                }
                design["distance_prefix_length"] = json!(recipe.len());
            }
            splitter = Some(design);
            continue;
        }
        if matches!(
            class,
            "n4m.SparsePLS" | "sparse_pls" | "pls_fit_simple" | "continuum" | "spa"
        ) {
            return Err(refuse(&path, format!("ambiguous historical alias `{class}`; declare an exact Methods catalog ID and its parameters")));
        }
        let mut id = if matches!(class, "vsn" | "n4m.VSN") && params.contains_key("eps") {
            keys(&params, &["eps"], &format!("{path}.params"))?;
            "preprocessing.scatter.correlation_weighted_snv".to_string()
        } else if class == "n4m.VSN" {
            return Err(refuse(&path, "ambiguous historical VSN alias; declare preprocessing.scatter.vsn or preprocessing.scatter.correlation_weighted_snv"));
        } else if terminal
            && classification_allowed
            && (canonical_method(class) == Some(SPARSE_PLS_DA)
                || matches!(
                    class,
                    "n4m.SparsePLSDA" | "pls4all.sklearn.SparsePLSDAClassifier"
                ))
        {
            if splitter.as_ref().is_some_and(|s| s["type"] == "SPXY") {
                return Err(refuse(
                    &path,
                    "SPXY requires one continuous regression target",
                ));
            }
            classification = true;
            SPARSE_PLS_DA.to_string()
        } else if class == "n4m.Selector" {
            selector(&mut params, &path)?
        } else {
            method(class)
                .ok_or_else(|| refuse(&path, format!("unsupported profile/operator {class}")))?
                .to_string()
        };
        if canonical_method(class).is_none()
            && id == "models.pls.pls_regression"
            && params.get("algo").and_then(Value::as_str) == Some("opls_nipals")
        {
            params.remove("algo");
            id = "models.pls.opls".into();
        }
        if canonical_method(class).is_none()
            && id == "models.pls.pls_regression"
            && params.get("algo").and_then(Value::as_str) == Some("pcr_svd")
        {
            params.remove("algo");
            id = "models.pls.pcr".into();
        }
        // This name stands for scikit-learn's Ridge, as in the Python SDK and R; the owner ID has the defaults of Methods.
        if class == "n4m.Ridge" {
            defaults(&mut params, json!({"scale_x":false}));
        }
        match id.as_str() {
            "preprocessing.scatter.snv" => {
                keys(
                    &params,
                    &["with_mean", "with_std", "ddof"],
                    &format!("{path}.params"),
                )?;
                defaults(
                    &mut params,
                    json!({"with_mean":true,"with_std":true,"ddof":0}),
                );
                for key in ["with_mean", "with_std"] {
                    if !params[key].is_boolean() {
                        return Err(refuse(&format!("{path}.params.{key}"), "boolean required"));
                    }
                }
                params["ddof"] =
                    json!(integer(&params["ddof"], 0, &format!("{path}.params.ddof"))?);
            }
            "preprocessing.derivatives.savitzky_golay" => {
                keys(
                    &params,
                    &[
                        "window_length",
                        "window",
                        "polyorder",
                        "deriv",
                        "delta",
                        "mode",
                        "cval",
                    ],
                    &format!("{path}.params"),
                )?;
                if let Some(window) = params.remove("window") {
                    if params.contains_key("window_length") {
                        return Err(refuse(&path, "ambiguous SG window"));
                    }
                    params.insert("window_length".into(), window);
                }
                // The class paths of the Python SDK keep its defaults; an owner ID has those of Methods.
                let (window, order, mode) = if class.starts_with("nirs4all.operators.") {
                    (11, 3, "interp")
                } else {
                    (5, 2, "mirror")
                };
                defaults(
                    &mut params,
                    json!({"window_length":window,"polyorder":order,"deriv":0,"delta":1.0,"mode":mode,"cval":0.0}),
                );
                for (key, min) in [("window_length", 3), ("polyorder", 0), ("deriv", 0)] {
                    params[key] =
                        json!(integer(&params[key], min, &format!("{path}.params.{key}"))?);
                }
                if params["window_length"].as_i64().unwrap() % 2 == 0
                    || params["polyorder"].as_i64() >= params["window_length"].as_i64()
                    || params["deriv"].as_i64() > params["polyorder"].as_i64()
                {
                    return Err(refuse(&path, "invalid SG window/degree/derivative"));
                }
                if number(&params["delta"], &format!("{path}.params.delta"))? != 1.0 {
                    return Err(refuse(
                        &format!("{path}.params.delta"),
                        "only delta=1 is supported",
                    ));
                }
                params["delta"] = json!(1.0);
                params["cval"] = json!(number(&params["cval"], &format!("{path}.params.cval"))?);
                let modes = ["mirror", "constant", "nearest", "wrap", "interp"];
                if let Some(n) = params["mode"].as_u64() {
                    params["mode"] = json!(modes
                        .get(n as usize)
                        .ok_or_else(|| refuse(&path, "invalid SG mode"))?);
                }
                if !params["mode"].as_str().is_some_and(|m| modes.contains(&m)) {
                    return Err(refuse(
                        &format!("{path}.params.mode"),
                        "unsupported SG mode",
                    ));
                }
            }
            "models.pls.pls_regression" => {
                keys(
                    &params,
                    &[
                        "n_components",
                        "solver",
                        "algo",
                        "scale",
                        "center_x",
                        "scale_x",
                        "center_y",
                        "scale_y",
                    ],
                    &format!("{path}.model.params"),
                )?;
                if let Some(scale) = params.remove("scale") {
                    if !scale.is_boolean() {
                        return Err(refuse(
                            &format!("{path}.model.params.scale"),
                            "boolean required",
                        ));
                    }
                    for key in ["scale_x", "scale_y"] {
                        if params.get(key).is_some_and(|v| v != &scale) {
                            return Err(refuse(&path, "conflicting scale and native scale flag"));
                        }
                        params.insert(key.into(), scale.clone());
                    }
                }
                if let Some(algo) = params.remove("algo") {
                    if params.contains_key("solver") {
                        return Err(refuse(&path, "algo and solver conflict"));
                    }
                    let solver = if let Some(value) = algo.as_str() {
                        value
                            .strip_prefix("pls_")
                            .filter(|v| {
                                [
                                    "nipals",
                                    "simpls",
                                    "orthogonal_scores",
                                    "kernel_algorithm",
                                    "wide_kernel",
                                    "svd",
                                    "power",
                                    "randomized_svd",
                                ]
                                .contains(v)
                            })
                            .ok_or_else(|| {
                                refuse(
                                    &format!("{path}.model.params.algo"),
                                    "unsupported PLS algorithm",
                                )
                            })?
                            .to_owned()
                    } else {
                        match algo.as_i64() {
                            Some(0) => "nipals".into(),
                            Some(1) => "simpls".into(),
                            _ => return Err(refuse(&path, "unsupported PLS algorithm")),
                        }
                    };
                    params.insert("solver".into(), json!(solver));
                }
                defaults(
                    &mut params,
                    json!({"n_components":2,"solver":"simpls","center_x":true,"scale_x":true,"center_y":true,"scale_y":true}),
                );
                for key in ["center_x", "scale_x", "center_y", "scale_y"] {
                    if !params[key].is_boolean() {
                        return Err(refuse(
                            &format!("{path}.model.params.{key}"),
                            "boolean required",
                        ));
                    }
                }
                if !params["solver"].as_str().is_some_and(|s| {
                    [
                        "nipals",
                        "simpls",
                        "orthogonal_scores",
                        "kernel_algorithm",
                        "wide_kernel",
                        "svd",
                        "power",
                        "randomized_svd",
                    ]
                    .contains(&s)
                }) {
                    return Err(refuse(
                        &format!("{path}.model.params.solver"),
                        "unsupported PLS solver",
                    ));
                }
            }
            "models.pls.pcr" | "models.pls.opls" => {
                keys(
                    &params,
                    &["n_components", "center_x", "scale_x", "center_y", "scale_y"],
                    &format!("{path}.model.params"),
                )?;
                defaults(
                    &mut params,
                    json!({"n_components":2,"center_x":true,"scale_x":true,"center_y":true,"scale_y":true}),
                );
                for key in ["center_x", "scale_x", "center_y", "scale_y"] {
                    if !params[key].is_boolean() {
                        return Err(refuse(
                            &format!("{path}.model.params.{key}"),
                            "boolean required",
                        ));
                    }
                }
            }
            "preprocessing.scatter.local_snv" => defaults(
                &mut params,
                json!({"window":11,"pad_mode":"reflect","constant_value":0.0}),
            ),
            "preprocessing.scatter.robust_snv" => defaults(
                &mut params,
                json!({"with_center":true,"with_scale":true,"k":1.4826}),
            ),
            "preprocessing.scatter.area_normalization" => {
                defaults(&mut params, json!({"method":"sum"}))
            }
            "preprocessing.baselines.detrend" => defaults(&mut params, json!({"polyorder":1})),
            "preprocessing.scatter.emsc" => defaults(&mut params, json!({"degree":2})),
            "selection.spa" => {
                if canonical_method(class).is_none()
                    && params.contains_key("top_k")
                    && !params.contains_key("preset")
                    && !params.contains_key("procedure")
                {
                    return Err(refuse(&path, "ambiguous historical SPA top_k; declare selection.spa with an explicit preset or procedure"));
                }
            }
            "models.regularized.continuum_regression" if params.contains_key("tau") => {
                return Err(refuse(
                    &path,
                    "historical continuum tau is ambiguous; explicitly choose alpha and root_stop",
                ));
            }
            "models.sparse.group_sparse_pls" if params.contains_key("group_lambda") => {
                return Err(refuse(
                    &path,
                    "historical group_lambda is ambiguous; explicitly choose keep_groups and mode",
                ));
            }
            "models.regularized.ridge" => defaults(&mut params, json!({"alpha":1.0})),
            id if classification && id == SPARSE_PLS_DA => {
                keys(
                    &params,
                    &["n_components", "sparsity_lambda", "select", "classifier"],
                    &format!("{path}.model.params"),
                )?;
                defaults(
                    &mut params,
                    json!({"n_components":2,"sparsity_lambda":0.05}),
                );
                let lambda_path = format!("{path}.model.params.sparsity_lambda");
                let lambda = number(&params["sparsity_lambda"], &lambda_path)?;
                if lambda < 0.0 {
                    return Err(refuse(&lambda_path, "finite non-negative number required"));
                }
                params["sparsity_lambda"] = json!(lambda);
            }
            _ => {}
        }
        if terminal {
            model_seen = true;
            // The two models that draw random numbers; a seed of their own wins.
            if matches!(
                id.as_str(),
                "models.ensembles.bagging_pls" | "models.ensembles.random_subspace_pls"
            ) {
                defaults(&mut params, json!({"seed": root_seed.unwrap_or(0)}));
            }
            if id != "models.regularized.ridge" {
                defaults(&mut params, json!({"n_components":2}));
                let base = integer(
                    &params["n_components"],
                    1,
                    &format!("{path}.model.params.n_components"),
                )?;
                params["n_components"] = json!(base);
                components.push(base);
            }
            if let Some(range) = step.get("_range_") {
                if step.get("param").and_then(Value::as_str) != Some("n_components")
                    || id == "models.regularized.ridge"
                {
                    return Err(refuse(&path, "only component ranges supported"));
                }
                let range = range
                    .as_array()
                    .filter(|r| r.len() == 3)
                    .ok_or_else(|| refuse(&path, "range requires [start,stop,step]"))?;
                let start = integer(&range[0], 1, &path)?;
                let stop = integer(&range[1], 1, &path)?;
                let step = integer(&range[2], 1, &path)?;
                if start > stop {
                    return Err(refuse(&path, "range start exceeds stop"));
                }
                let count = (i64::from(stop) - i64::from(start)) / i64::from(step) + 1;
                if count > 10000 {
                    return Err(refuse(&path, "component range exceeds 10000 candidates"));
                }
                components = (0..count)
                    .map(|i| (i64::from(start) + i * i64::from(step)) as i32)
                    .collect();
            } else if step.contains_key("param") {
                return Err(refuse(&path, "param requires _range_"));
            }
            if components.is_empty() {
                candidates.push(params.clone().into_iter().collect());
            } else {
                for n in &components {
                    let mut p = params.clone();
                    p.insert("n_components".into(), json!(n));
                    candidates.push(p.into_iter().collect());
                }
            }
        } else {
            let kind = match id.as_str() {
                "preprocessing.scatter.snv" => "StandardNormalVariate",
                "preprocessing.derivatives.savitzky_golay" => "SavitzkyGolay",
                other => other,
            };
            preprocessing.push(json!({"type":kind,"params":params}));
        }
        recipe.push(json!({"methodId":id,"params":params}));
    }
    if !model_seen {
        return Err(refuse("$.pipeline", "one terminal regressor required"));
    }
    let scope = if splitter.is_some() {
        "selection_validation"
    } else {
        "training"
    };
    Ok(PortableLinearAdmission {
        schema_version: 1,
        profile: if classification {
            PORTABLE_CLASSIFICATION_PROFILE
        } else {
            PORTABLE_LINEAR_PROFILE
        }
        .into(),
        owner_profile: "pipeline_steps.v1".into(),
        mode: if splitter.is_some() {
            "single_holdout"
        } else {
            "training"
        }
        .into(),
        name: root
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("pipeline")
            .into(),
        splitter,
        preprocessing,
        n_components: components,
        recipe,
        candidates,
        evaluation: json!({"scope":scope,"independent_test":false}),
        root_seed,
    })
}

/// Compile into the existing DSL bank shape, with IO facts and optional Methods distance-based FoldSet.
pub fn compile_portable_linear(
    admission: &PortableLinearAdmission,
    binding: DataBinding,
    fold_set: Option<dag_ml_core::FoldSet>,
    registry: &ControllerRegistry,
) -> Result<CompiledPipelineDsl> {
    if matches!(
        admission.profile.as_str(),
        PORTABLE_FEATURE_PROFILE | PORTABLE_FEATURE_CLASSIFICATION_PROFILE
    ) {
        return compile_portable_feature_graph(admission, binding, fold_set, registry);
    }
    let target = binding.node_id.clone();
    let dimensions = json!([
        {"name":"chain","choices":[{"label":"chain:0","value":0,"param_overrides":[{"node_id":target,"params":{"pipeline_steps_v1":admission.recipe}}]}]},
        {"name":"model_parameters","choices":admission.candidates.iter().enumerate().map(|(i,p)|json!({"label":format!("candidate:{i}"),"value":i,"param_overrides":[{"node_id":target,"params":p}]})).collect::<Vec<_>>()}]);
    let policy = json!({"split_unit":"sample","forbid_origin_cross_fold":true,"allow_observation_split_with_shared_target":false,"require_group_ids":false,"unsafe_flags":[]});
    let spec: PipelineDslSpec = serde_json::from_value(
        json!({"id":"portable:linear","campaign_id":"portable:campaign","root_seed":admission.root_seed,
        "input":{"name":"x","representation":"tabular_numeric"},"generation_strategy":"cartesian","max_variants":admission.candidates.len(),"generation_dimensions":dimensions,
        "leakage_policy":policy,"data_bindings":[binding],
        "split_invocation":fold_set.map(|fold|json!({"id":fold.id,"controller_id":null,"params":{},"fold_set":fold,"leakage_policy":policy})),
        "steps":[{"kind":"model","id":target,"operator":{"type":"N4mRolePipeline"},"params":{"pipeline_steps_v1":admission.recipe}}]}),
    )?;
    compile_pipeline_dsl_with_generation_and_controller_registry(&spec, registry)
}

#[cfg(test)]
mod portable_tests {
    use super::*;
    #[test]
    fn flags_survive_ranges_and_four_b02_plans_remain_distinct() {
        let mut plans = Vec::new();
        for std in [false, true] {
            for scale in [false, true] {
                let value = json!({"pipeline":[{"class":"n4m.SNV","params":{"with_std":std}},{"model":{"class":"n4m.PLS","params":{"n_components":5,"scale":scale}},"_range_":[1,3,1],"param":"n_components"}]});
                let p = admit_portable_linear(&value).unwrap();
                assert_eq!(p.n_components, vec![1, 2, 3]);
                assert_eq!(p.recipe[0]["params"]["with_std"], json!(std));
                assert_eq!(p.candidates[0]["scale_x"], json!(scale));
                assert!(!p.candidates[0].contains_key("scale"));
                plans.push(serde_json::to_string(&p).unwrap());
            }
        }
        assert_eq!(plans.into_iter().collect::<BTreeSet<_>>().len(), 4);
    }
    #[test]
    fn unsupported_intent_and_parameters_are_refused_without_operators() {
        for v in [
            json!({"cv":3,"pipeline":[{"model":{"class":"n4m.PLS"}}]}),
            json!({"pipeline":[{"class":"n4m.SNV","params":{"unknown":true}},{"model":{"class":"n4m.PLS"}}]}),
            json!({"pipeline":[{"class":"n4m.KennardStone","params":{"n_train":5}},{"model":{"class":"n4m.PLS"}}]}),
            json!({"pipeline":[{"model":{"class":"n4m.PLS"},"params":{"scale":false}}]}),
        ] {
            assert!(admit_portable_linear(&v).is_err());
        }
    }
    #[test]
    fn count_refusal_identifies_only_the_splitter() {
        for class in ["n4m.KennardStone", "n4m.SNV"] {
            let value = json!({"pipeline":[{"class":class,"params":{"n_train":[]}},{"model":{"class":"n4m.PLS"}}]});
            let message = admit_portable_linear(&value).unwrap_err().to_string();
            assert!(message.contains("$.pipeline[0].params.n_train: unsupported"));
            assert_eq!(
                message.contains("KennardStone"),
                class == "n4m.KennardStone"
            );
        }
    }
    #[test]
    fn opls_maps_only_to_the_exact_methods_role_and_five_parameters() {
        let mut definition = json!({"pipeline":[{"model":{"class":"n4m.PLS","params":{"algo":"opls_nipals","n_components":3,"scale_x":false,"scale_y":false}}}]});
        let admitted = admit_portable_linear(&definition).unwrap();
        assert_eq!(admitted.recipe[0]["methodId"], "models.pls.opls");
        assert_eq!(admitted.candidates[0].len(), 5);
        assert_eq!(admitted.candidates[0]["n_components"], 3);
        assert_eq!(admitted.candidates[0]["scale_x"], false);
        assert_eq!(admitted.candidates[0]["center_y"], true);
        assert!(!admitted.candidates[0].contains_key("solver"));
        definition["pipeline"][0]["model"]["params"]["solver"] = json!("nipals");
        assert!(admit_portable_linear(&definition).is_err());
    }
    #[test]
    fn the_short_ridge_name_does_not_scale_and_other_names_keep_the_defaults_of_methods() {
        // The last admitted model of a recipe, which every candidate must repeat.
        let model = |definition: Value| {
            let admitted = admit_portable_pipeline(&definition).unwrap();
            let params = admitted.recipe.last().unwrap()["params"].clone();
            for candidate in &admitted.candidates {
                assert_eq!(candidate.get("scale_x"), params.get("scale_x"));
            }
            params
        };
        let own = json!({"alpha":1.0,"scale_x":false});
        let plain = json!({"model":{"class":"n4m.Ridge"}});
        assert_eq!(model(json!([plain])), own);
        assert_eq!(
            model(json!([{"model":{"class":"n4m.Ridge","params":{}}}])),
            own
        );
        assert_eq!(
            model(json!([{"model":{"class":"n4m.Ridge","params":{"scale_x":true}}}])),
            json!({"alpha":1.0,"scale_x":true})
        );
        let branch = json!({"branch":[[{"class":"n4m.SNV"}],[{"class":"n4m.MSC"}]]});
        assert_eq!(model(json!([branch, {"merge":"features"}, plain])), own);
        let expanded = json!([{"_or_":[{"class":"n4m.SNV"},{"class":"n4m.MSC"}]}, plain]);
        for definition in expand_portable_pipeline(&expanded).unwrap() {
            assert_eq!(model(definition), own);
        }
        for id in [
            "n4m.RidgePLS",
            "models.regularized.ridge",
            "n4m:models.regularized.ridge",
            "models.regularized.ridge_pls",
            "n4m:models.regularized.ridge_pls",
            "n4m.SparseSIMPLS",
        ] {
            let params = model(json!([{"model":{"class":id}}]));
            assert!(params.get("scale_x").is_none() && params.get("ridge_lambda").is_none());
        }
    }
    #[test]
    fn random_state_seeds_the_models_that_draw_unless_they_have_a_seed() {
        for class in ["n4m.BaggingPLS", "n4m.RandomSubspacePLS"] {
            for (random_state, seed, expected) in [
                (None, None, 0),
                (Some(7), None, 7),
                (Some(7), Some(5), 5),
                (None, Some(5), 5),
            ] {
                let mut definition = json!({"pipeline":[{"model":{"class":class,"params":{}},
                    "_range_":[1,2,1],"param":"n_components"}]});
                if let Some(value) = random_state {
                    definition["random_state"] = json!(value);
                }
                if let Some(value) = seed {
                    definition["pipeline"][0]["model"]["params"]["seed"] = json!(value);
                }
                let admitted = admit_portable_linear(&definition).unwrap();
                assert_eq!(admitted.recipe[0]["params"]["seed"], expected);
                assert!(admitted.candidates.iter().all(|c| c["seed"] == expected));
            }
        }
        let pls = json!({"random_state":7,"pipeline":[{"model":{"class":"n4m.PLS"}}]});
        let admitted = admit_portable_linear(&pls).unwrap();
        assert!(!admitted.candidates[0].contains_key("seed"));
    }
    #[test]
    fn sparse_pls_da_derives_classification_and_keeps_linear_admission_unchanged() {
        let definition = json!({"name":"cls","pipeline":[{"class":"n4m.SNV","params":{"with_std":false}},
            {"model":{"class":"n4m.SparsePLSDA","params":{"sparsity_lambda":0.1}},"_range_":[1,3,1],"param":"n_components"}]});
        let admitted = admit_portable_pipeline(&definition).unwrap();
        assert_eq!(admitted.profile, PORTABLE_CLASSIFICATION_PROFILE);
        assert_eq!(admitted.owner_profile, "pipeline_steps.v1");
        assert_eq!(admitted.recipe[1]["methodId"], SPARSE_PLS_DA);
        assert_eq!(admitted.recipe[0]["params"]["with_std"], false);
        assert_eq!(admitted.n_components, vec![1, 2, 3]);
        for (candidate, n) in admitted.candidates.iter().zip(1..) {
            assert_eq!(candidate.len(), 2);
            assert_eq!(candidate["n_components"], json!(n));
            assert_eq!(candidate["sparsity_lambda"], json!(0.1));
        }
        let default = admit_portable_pipeline(
            &json!({"pipeline":[{"model":{"class":"pls4all.sklearn.SparsePLSDAClassifier"}}]}),
        )
        .unwrap();
        assert_eq!(default.candidates[0]["n_components"], json!(2));
        assert_eq!(default.candidates[0]["sparsity_lambda"], json!(0.05));
        assert_eq!(default.evaluation["scope"], "training");
        // The regression entry point keeps refusing the declared classifier.
        let error = admit_portable_linear(&definition).unwrap_err().to_string();
        assert!(
            error.contains("unsupported profile/operator n4m.SparsePLSDA"),
            "{error}"
        );
        // A regression document is admitted identically by both entry points.
        let regression = json!({"pipeline":[{"class":"n4m.KennardStone"},{"class":"n4m.SNV"},
            {"model":{"class":"n4m.PLS","params":{"scale":false}},"_range_":[1,2,1],"param":"n_components"}]});
        assert_eq!(
            admit_portable_pipeline(&regression).unwrap(),
            admit_portable_linear(&regression).unwrap()
        );
    }
    #[test]
    fn sparse_pls_da_refuses_unsupported_parameters_only() {
        for (definition, expected) in [
            (
                json!({"pipeline":[{"model":{"class":"n4m.SparsePLSDA","params":{"scale":true}}}]}),
                "$.pipeline[0].model.params.scale",
            ),
            (
                json!({"pipeline":[{"model":{"class":"n4m.SparsePLSDA","params":{"sparsity_lambda":-0.5}}}]}),
                "$.pipeline[0].model.params.sparsity_lambda",
            ),
            (
                json!({"pipeline":[{"class":"n4m.SparsePLSDA"},{"model":{"class":"n4m.PLS"}}]}),
                "unsupported profile/operator n4m.SparsePLSDA",
            ),
        ] {
            let error = admit_portable_pipeline(&definition)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{expected}: {error}");
        }
    }
    #[test]
    fn qualification_preserves_exact_method_ids_and_refuses_ambiguous_migrations() {
        for (alias, exact) in [
            ("models.pls.pls_fit_simple", "models.pls.pls_fit_simple"),
            ("n4m:models.pls.pls_fit_simple", "models.pls.pls_fit_simple"),
            ("n4m.SimplePLS", "models.pls.pls_fit_simple"),
            ("models.pls.pls_regression", "models.pls.pls_regression"),
            ("models.sparse.sparse_simpls", "models.sparse.sparse_simpls"),
            (
                "models.regularized.continuum_regression",
                "models.regularized.continuum_regression",
            ),
            ("models.sparse.sparse_pls_da", "models.sparse.sparse_pls_da"),
        ] {
            let pipeline = admit_portable_pipeline(&json!([{"model":{"class":alias}}])).unwrap();
            assert_eq!(pipeline.recipe[0]["methodId"], exact);
        }
        for (step, exact) in [
            (json!({"class":"vsn"}), "preprocessing.scatter.vsn"),
            (
                json!({"class":"vsn","params":{"eps":1e-10}}),
                "preprocessing.scatter.correlation_weighted_snv",
            ),
            (
                json!({"class":"n4m:preprocessing.scatter.vsn"}),
                "preprocessing.scatter.vsn",
            ),
            (
                json!({"class":"n4m:selection.spa","params":{"procedure":"qr_prefix_mlr","m_min":2}}),
                "selection.spa",
            ),
        ] {
            let pipeline =
                admit_portable_pipeline(&json!([step, {"model":{"class":"n4m.PLS"}}])).unwrap();
            assert_eq!(pipeline.recipe[0]["methodId"], exact);
        }
        for steps in [
            json!([{"model":{"class":"n4m.SparsePLS"}}]),
            json!([{"model":{"class":"n4m.ContinuumRegression","params":{"tau":0.2}}}]),
            json!([{"class":"n4m.VSN"}, {"model":{"class":"n4m.PLS"}}]),
            json!([{"class":"n4m.Selector","params":{"method":"spa_select","n_components":2}}, {"model":{"class":"n4m.PLS"}}]),
        ] {
            assert!(admit_portable_pipeline(&steps)
                .unwrap_err()
                .to_string()
                .contains("ambiguous"));
        }
    }

    #[test]
    fn selector_and_generic_native_steps_stay_admitted_before_the_classifier() {
        // Width is the Methods classifier's admission on its actual terminal
        // input; the owner neither whitelists transforms nor infers widths.
        let admitted = admit_portable_pipeline(&json!({"pipeline":[{"class":"n4m.SNV"},
            {"class":"n4m.Selector","params":{"method_id":"selection.spa","n_components":4}},
            {"class":"n4m:preprocessing.scatter.msc"},
            {"model":{"class":"n4m.SparsePLSDA"},"_range_":[1,6,1],"param":"n_components"}]}))
        .unwrap();
        assert_eq!(admitted.profile, PORTABLE_CLASSIFICATION_PROFILE);
        assert_eq!(admitted.recipe[1]["methodId"], "selection.spa");
        assert_eq!(admitted.recipe[2]["methodId"], "preprocessing.scatter.msc");
        assert_eq!(admitted.candidates.len(), 6);
        assert_eq!(admitted.candidates[5]["n_components"], json!(6));
    }
}

/// Regression topology profile; linear/classifier contracts remain separate.
pub const PORTABLE_FEATURE_PROFILE: &str = "portable_feature_regression.v1";
pub const PORTABLE_FEATURE_CLASSIFICATION_PROFILE: &str = "portable_feature_classification.v1";
use dag_ml_core::GRAPH_BANK_RECIPE_METADATA_KEY;

pub(crate) fn distance_splitter(class: &str) -> Option<&'static str> {
    match class {
        "n4m.KennardStone"
        | "splitters.kennard_stone"
        | "n4m:splitters.kennard_stone"
        | "nirs4all.operators.splitters.KennardStoneSplitter"
        | "nirs4all.operators.splitters.splitters.KennardStoneSplitter" => Some("KennardStone"),
        "n4m.SPXY" | "splitters.spxy" | "n4m:splitters.spxy" => Some("SPXY"),
        _ => None,
    }
}

fn feature_branch_name(name: &str, path: &str) -> Result<()> {
    let mut chars = name.bytes();
    if matches!(name, "parallel" | "n_jobs")
        || !chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        || !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
    {
        return Err(refuse(
            path,
            "branch name must match ^[A-Za-z][A-Za-z0-9_.-]*$; parallel/n_jobs are reserved",
        ));
    }
    validate_branch_id(name)?;
    Ok(())
}

/// Largest integer the R wire (binary64) carries exactly.
const EXACT_INTEGER_MAX: i64 = (1 << 53) - 1;

/// An exact JSON integer in `minimum..=maximum`; an integral binary64 (R's
/// double `7`) is the same integer. Strings and fractions are refused.
fn exact_integer(value: &Value, minimum: i64, maximum: i64) -> Option<i64> {
    let n = value.as_i64().or_else(|| {
        value
            .as_f64()
            .filter(|v| v.fract() == 0.0 && v.abs() <= EXACT_INTEGER_MAX as f64)
            .map(|v| v as i64)
    })?;
    (minimum..=maximum).contains(&n).then_some(n)
}

/// Closed R wire node, kept unresolved: naming its Methods procedure and
/// parameters requires the live manifest, which only a run loads.
fn train_augmentation(node: &Value, path: &str) -> Result<Value> {
    let node = object(node, path)?;
    keys(&node, &["class", "params"], path)?;
    if node.get("class").and_then(Value::as_str) != Some("n4m.NativeXAugmentation") {
        return Err(refuse(
            &format!("{path}.class"),
            "n4m.NativeXAugmentation required",
        ));
    }
    let params_path = format!("{path}.params");
    let params = object(node.get("params").unwrap_or(&Value::Null), &params_path)?;
    keys(&params, &["kind", "values", "seed"], &params_path)?;
    let kind = params
        .get("kind")
        .and_then(Value::as_str)
        .filter(|kind| {
            !kind.is_empty()
                && kind
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
        })
        .ok_or_else(|| {
            refuse(
                &format!("{params_path}.kind"),
                "nonempty [a-z0-9_] augmentation kind required",
            )
        })?;
    let values = params
        .get("values")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            refuse(
                &format!("{params_path}.values"),
                "positional array of finite numbers required",
            )
        })?;
    for (i, value) in values.iter().enumerate() {
        if !value.is_number() || !value.as_f64().is_some_and(f64::is_finite) {
            return Err(refuse(
                &format!("{params_path}.values[{i}]"),
                "finite number required",
            ));
        }
    }
    let seed = params
        .get("seed")
        .and_then(|seed| exact_integer(seed, 0, EXACT_INTEGER_MAX))
        .ok_or_else(|| {
            refuse(
                &format!("{params_path}.seed"),
                "exact integer in 0..2^53-1 required",
            )
        })?;
    Ok(
        json!({"train_augmentation":{"class":"n4m.NativeXAugmentation",
        "params":{"kind":kind,"values":values,"seed":seed}}}),
    )
}

/// Lowers the terminal MBPLS `block_sizes` / GroupSparsePLS
/// `group_assignment` alias into the reserved fit-input carrier. Methods alone
/// checks widths and applicability on the actual terminal matrix.
pub(super) fn terminal_fit_inputs(step: &mut Value, path: &str) -> Result<Option<Value>> {
    let Some(model) = step.get_mut("model").and_then(Value::as_object_mut) else {
        return Ok(None);
    };
    let (alias, key, minimum) = match model.get("class").and_then(Value::as_str) {
        Some("n4m.MBPLS") => ("block_sizes", "blocks", 1),
        Some("n4m.GroupSparsePLS") => ("group_assignment", "feature_groups", 0),
        _ => return Ok(None),
    };
    let Some(params) = model.get_mut("params").and_then(Value::as_object_mut) else {
        return Ok(None);
    };
    if key == "feature_groups" && params.contains_key("groups") {
        return Err(refuse(
            &format!("{path}.model.params.groups"),
            "sample groups are not feature groups; declare group_assignment",
        ));
    }
    let Some(declared) = params.remove(alias) else {
        return Ok(None);
    };
    let alias_path = format!("{path}.model.params.{alias}");
    let values = declared
        .as_array()
        .filter(|values| values.len() >= 2)
        .ok_or_else(|| {
            refuse(
                &alias_path,
                "positional array of at least two exact integers required",
            )
        })?
        .iter()
        .enumerate()
        .map(|(i, value)| {
            exact_integer(value, minimum, EXACT_INTEGER_MAX).ok_or_else(|| {
                refuse(
                    &format!("{alias_path}[{i}]"),
                    format!("exact integer >= {minimum} required"),
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(json!({ key: values })))
}

/// Pure grammar/topology admission. All class/parameter lowering is delegated
/// once to the same linear admission, never to a second alias table.
pub fn admit_portable_feature_graph(value: &Value) -> Result<PortableLinearAdmission> {
    enum Slot {
        Augment(Value),
        Native(usize),
        Branch(Vec<(String, Vec<usize>)>),
        Merge,
    }
    let root_value = if value.is_array() {
        json!({"pipeline":value})
    } else {
        value.clone()
    };
    let mut root = object(&root_value, "$")?;
    keys(
        &root,
        &["pipeline", "steps", "name", "description", "random_state"],
        "$",
    )?;
    if root.contains_key("pipeline") && root.contains_key("steps") {
        return Err(refuse("$", "ambiguous pipeline and steps"));
    }
    let steps = root
        .get("pipeline")
        .or_else(|| root.get("steps"))
        .and_then(Value::as_array)
        .ok_or_else(|| refuse("$.pipeline", "step array required"))?
        .clone();
    let mut flat = Vec::new();
    let mut paths = Vec::new();
    let mut slots = Vec::new();
    let mut native_count = 0;
    let mut index = 0;
    let mut branches_seen = false;
    let mut augmentation_paths = Vec::new();
    let mut fit_inputs = None;
    while index < steps.len() {
        let value = &steps[index];
        let path = format!("$.pipeline[{index}]");
        let step = object(value, &path)?;
        if step
            .keys()
            .all(|k| matches!(k.as_str(), "_comment" | "comment"))
        {
            index += 1;
            continue;
        }
        if let Some(node) = step.get("train_augmentation") {
            keys(&step, &["train_augmentation"], &path)?;
            let path = format!("{path}.train_augmentation");
            // A preceding split declaration is not a graph slot.
            if slots.iter().any(|slot| !matches!(slot, Slot::Augment(_))) {
                return Err(refuse(
                    &path,
                    "train augmentation must precede every preprocessing step and the model",
                ));
            }
            slots.push(Slot::Augment(train_augmentation(node, &path)?));
            augmentation_paths.push(path);
            index += 1;
            continue;
        }
        if let Some(branches) = step.get("branch") {
            keys(&step, &["branch"], &path)?;
            let merge_path = format!("$.pipeline[{}]", index + 1);
            let merge = steps
                .get(index + 1)
                .ok_or_else(|| refuse(&path, "branch requires immediate merge: features"))?;
            let merge = object(merge, &merge_path)?;
            keys(&merge, &["merge"], &merge_path)?;
            if merge.get("merge").and_then(Value::as_str) != Some("features") {
                return Err(refuse(
                    &merge_path,
                    "branch requires immediate merge: features; prediction merging is unavailable",
                ));
            }
            let declared = match branches {
                Value::Object(map) => map
                    .iter()
                    .map(|(name, steps)| Ok((name.clone(), steps.clone())))
                    .collect::<Result<Vec<_>>>()?,
                Value::Array(list) => list
                    .iter()
                    .enumerate()
                    .map(|(i, branch)| {
                        if branch.is_array() {
                            return Ok((format!("branch_{i}"), branch.clone()));
                        }
                        let branch = object(branch, &format!("{path}.branch[{i}]"))?;
                        keys(&branch, &["name", "steps"], &format!("{path}.branch[{i}]"))?;
                        let name = match branch.get("name") {
                            None => format!("branch_{i}"),
                            Some(v) => v
                                .as_str()
                                .ok_or_else(|| refuse(&path, "branch name must be a string"))?
                                .into(),
                        };
                        Ok((
                            name,
                            branch
                                .get("steps")
                                .cloned()
                                .ok_or_else(|| refuse(&path, "branch steps required"))?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?,
                _ => return Err(refuse(&path, "branch must be an object or array")),
            };
            if declared.len() < 2 {
                return Err(refuse(&path, "at least two nonempty branches required"));
            }
            let mut names = BTreeSet::new();
            let mut branch_slots = Vec::new();
            for (name, body) in declared {
                let branch_path = format!("{path}.branch.{name}");
                feature_branch_name(&name, &branch_path)?;
                if !names.insert(name.clone()) {
                    return Err(refuse(&branch_path, "duplicate branch name"));
                }
                let body = body
                    .as_array()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| refuse(&branch_path, "nonempty branch step array required"))?;
                let mut positions = Vec::new();
                for (i, value) in body.iter().enumerate() {
                    let path = format!("{branch_path}[{i}]");
                    let step = object(value, &path)?;
                    keys(&step, &["class", "params", "name"], &path)?;
                    let class = step
                        .get("class")
                        .and_then(Value::as_str)
                        .ok_or_else(|| refuse(&path, "preprocessing class required"))?;
                    if distance_splitter(class).is_some()
                        || method(class).is_some_and(|id| {
                            id.starts_with("models.")
                                || id.starts_with("splitters.")
                                || id.starts_with("augmentation.")
                        })
                    {
                        return Err(refuse(&path, "branch accepts preprocessing only; models, splitters and augmentation are unavailable"));
                    }
                    flat.push(value.clone());
                    paths.push(path);
                    positions.push(native_count);
                    native_count += 1;
                }
                branch_slots.push((name, positions));
            }
            slots.push(Slot::Branch(branch_slots));
            slots.push(Slot::Merge);
            branches_seen = true;
            index += 2;
            continue;
        }
        if step.contains_key("merge") {
            return Err(refuse(&path, "merge must immediately follow a branch"));
        }
        // Common grammar admission and live pre-fit role admission refuse unsupported intent.
        let class = step.get("class").and_then(Value::as_str);
        let mut value = value.clone();
        if let Some(carrier) = terminal_fit_inputs(&mut value, &path)? {
            fit_inputs = Some((format!("{path}.model.params"), carrier));
        }
        flat.push(value);
        if let Some(kind) = class
            .and_then(distance_splitter)
            .filter(|_| branches_seen || !augmentation_paths.is_empty())
        {
            return Err(refuse(
                &path,
                format!("{kind} must precede branches and training augmentation"),
            ));
        }
        paths.push(path);
        if class.and_then(distance_splitter).is_none() {
            slots.push(Slot::Native(native_count));
            native_count += 1;
        }
        index += 1;
    }
    if !branches_seen && augmentation_paths.is_empty() && fit_inputs.is_none() {
        return Err(refuse("$.pipeline", "feature graph requires a branch"));
    }
    if branches_seen {
        if let Some(path) = augmentation_paths.first() {
            return Err(refuse(
                path,
                "train augmentation + feature_branch remains a declared residual profile",
            ));
        }
    }
    let native_paths = flat
        .iter()
        .zip(&paths)
        .filter(|(step, _)| {
            step.get("class")
                .and_then(Value::as_str)
                .and_then(distance_splitter)
                .is_none()
        })
        .map(|(_, path)| path.clone())
        .collect::<Vec<_>>();
    root.remove("steps");
    root.insert("pipeline".into(), json!(flat));
    let mut admitted = admit(&Value::Object(root), true).map_err(|error| {
        let mut message = error.to_string();
        if let Some(start) = message.find("$.pipeline[") {
            if let Some(end) = message[start..].find(']') {
                let end = start + end;
                if let Ok(index) = message[start + "$.pipeline[".len()..end].parse::<usize>() {
                    if let Some(path) = paths.get(index) {
                        message.replace_range(start..=end, path);
                    }
                }
            }
        }
        refuse("$", message)
    })?;
    let classification = admitted.profile == PORTABLE_CLASSIFICATION_PROFILE;
    let mut lowered = admitted.recipe.clone();
    for (step, path) in lowered.iter().zip(&native_paths) {
        // These are controller policy/routing keys, not native estimator
        // parameters. In particular, never overwrite a declared method_id.
        // Selector.method_id was already consumed by the common alias lowering.
        for key in [
            dag_ml_core::ESTIMATOR_METHOD_PARAM,
            super::METHODS_ESTIMATOR_FIT_INPUTS_PARAM,
            "unsafe_flags",
            "native_target_index",
        ] {
            if step["params"].get(key).is_some() {
                return Err(refuse(
                    &format!("{path}.params.{key}"),
                    "reserved native controller parameter is unavailable in method params",
                ));
            }
        }
    }
    if !augmentation_paths.is_empty() {
        if let Some((_, path)) = lowered.iter().zip(&native_paths).find(|(step, _)| {
            step["methodId"]
                .as_str()
                .is_some_and(|id| id.starts_with("selection."))
        }) {
            return Err(refuse(
                path,
                "train augmentation + feature selector remains a declared residual profile",
            ));
        }
    }
    if let Some((_, carrier)) = &fit_inputs {
        // The carrier is fixed across candidates and part of every identity.
        let terminal = lowered
            .last_mut()
            .ok_or_else(|| refuse("$.pipeline", "one terminal regressor required"))?;
        terminal["params"][super::METHODS_ESTIMATOR_FIT_INPUTS_PARAM] = carrier.clone();
        for candidate in &mut admitted.candidates {
            candidate.insert(
                super::METHODS_ESTIMATOR_FIT_INPUTS_PARAM.into(),
                carrier.clone(),
            );
        }
    }
    let mut topology = Vec::new();
    for slot in slots {
        match slot {
            Slot::Augment(entry) => topology.push(entry),
            Slot::Native(i) => topology.push(lowered.get(i).cloned().ok_or_else(|| refuse("$.pipeline", "native topology lowering disagrees with admission"))?),
            Slot::Merge => topology.push(json!({"merge":"features"})),
            Slot::Branch(branches) => topology.push(json!({"branch":branches.into_iter().map(|(id, indices)| {
                json!({"id":id,"steps":indices.into_iter().map(|i|lowered[i].clone()).collect::<Vec<_>>()})
            }).collect::<Vec<_>>()})),
        }
    }
    admitted.profile = if classification {
        PORTABLE_FEATURE_CLASSIFICATION_PROFILE
    } else {
        PORTABLE_FEATURE_PROFILE
    }
    .into();
    admitted.owner_profile = "feature_graph.v1".into();
    admitted.recipe = topology;
    admitted.preprocessing = admitted.recipe[..admitted.recipe.len() - 1].to_vec();
    Ok(admitted)
}

/// Existing DSL compiler owns graph structure. Only this profile records the
/// declared join input order in parameters before the plan is fingerprinted.
pub fn compile_portable_feature_graph(
    admission: &PortableLinearAdmission,
    binding: DataBinding,
    fold_set: Option<dag_ml_core::FoldSet>,
    registry: &ControllerRegistry,
) -> Result<CompiledPipelineDsl> {
    if !matches!(
        admission.profile.as_str(),
        PORTABLE_FEATURE_PROFILE | PORTABLE_FEATURE_CLASSIFICATION_PROFILE
    ) {
        return Err(refuse("$", "feature graph profile required"));
    }
    let target = binding.node_id.clone();
    let mut steps = Vec::new();
    let mut bindings = Vec::new();
    let mut joins = Vec::new();
    let mut count = 0usize;
    let mut external = true;
    let native = |step: &Value, id: &str, kind: &str| -> Result<Value> {
        let method = step["methodId"]
            .as_str()
            .ok_or_else(|| refuse("recipe", "native methodId required"))?;
        let mut params = object(&step["params"], "recipe.params")?;
        params.insert("method_id".into(), json!(method));
        Ok(json!({"kind":kind,"id":id,"operator":{"ref":format!("n4m:{method}")},"params":params}))
    };
    for (i, step) in admission.recipe.iter().enumerate() {
        if let Some(branches) = step.get("branch") {
            let branches = branches
                .as_array()
                .ok_or_else(|| refuse("recipe.branch", "array required"))?;
            let join_id = format!("portable:join:{}", joins.len());
            let mut compiled_branches = Vec::new();
            let mut branch_ids = Vec::new();
            for branch in branches {
                let id = branch["id"]
                    .as_str()
                    .ok_or_else(|| refuse("recipe.branch", "id required"))?;
                let mut body = Vec::new();
                for (j, step) in branch["steps"]
                    .as_array()
                    .ok_or_else(|| refuse("recipe.branch", "steps required"))?
                    .iter()
                    .enumerate()
                {
                    let node = format!("portable:step:{count}");
                    count += 1;
                    if external && j == 0 {
                        let mut b = binding.clone();
                        b.node_id = NodeId::new(&node)?;
                        bindings.push(b);
                    }
                    let mut op = native(step, &node, "transform")?;
                    op.as_object_mut().expect("native object").remove("kind");
                    body.push(op);
                }
                compiled_branches.push(json!({"id":id,"steps":body}));
                branch_ids.push(id.to_string());
            }
            steps
                .push(json!({"kind":"concat_transform","id":join_id,"branches":compiled_branches}));
            joins.push((join_id, branch_ids));
            external = false;
        } else if step.get("merge").is_some() {
            continue;
        } else if step.get("train_augmentation").is_some() {
            if step.get("methodId").is_none() {
                return Err(refuse(
                    &format!("recipe[{i}].train_augmentation"),
                    "unresolved; the run resolves it against the live Methods manifest before compile",
                ));
            }
            let node = format!("portable:step:{count}");
            count += 1;
            if external {
                let mut b = binding.clone();
                b.node_id = NodeId::new(&node)?;
                bindings.push(b);
            }
            let mut op = native(step, &node, "augmentation")?;
            // Fit rows only (fold-train in FIT_CV, all rows in the training
            // REFIT); rows are never added and other rows pass unchanged.
            op["shape"] = json!({
                "fit_rows": if fold_set.is_some() { "fold_train" } else { "full_train" },
                "augmentation_policy": {"sample_scope":"none","feature_scope":"train_only"}
            });
            steps.push(op);
            external = false;
        } else {
            let terminal = i + 1 == admission.recipe.len();
            let node = if terminal {
                target.to_string()
            } else {
                let id = format!("portable:step:{count}");
                count += 1;
                id
            };
            if external {
                let mut b = binding.clone();
                b.node_id = NodeId::new(&node)?;
                bindings.push(b);
            }
            steps.push(native(
                step,
                &node,
                if terminal { "model" } else { "transform" },
            )?);
            external = false;
        }
    }
    let model = admission
        .recipe
        .last()
        .ok_or_else(|| refuse("recipe", "terminal model required"))?;
    // Canonical identity keeps the declared, unresolved augmentation entries.
    let canonical = admission
        .recipe
        .iter()
        .map(|step| match step.get("train_augmentation") {
            Some(declared) => json!({"train_augmentation":declared}),
            None => step.clone(),
        })
        .collect::<Vec<_>>();
    let dimensions = json!([
        {"name":"chain","choices":[{"label":"chain:0","value":0,"param_overrides":[{"node_id":target,"params":{"method_id":model["methodId"]}}]}]},
        {"name":"model_parameters","choices":admission.candidates.iter().enumerate().map(|(i,p)|json!({"label":format!("candidate:{i}"),"value":i,"param_overrides":[{"node_id":target,"params":p}]})).collect::<Vec<_>>()}
    ]);
    let policy = json!({"split_unit":"sample","forbid_origin_cross_fold":true,"allow_observation_split_with_shared_target":false,"require_group_ids":false,"unsafe_flags":[]});
    let spec: PipelineDslSpec = serde_json::from_value(
        json!({"id":"portable:feature_graph","campaign_id":"portable:campaign","root_seed":admission.root_seed,
        "input":{"name":"x","representation":"tabular_numeric"},"generation_strategy":"cartesian","max_variants":admission.candidates.len(),"generation_dimensions":dimensions,
        "leakage_policy":policy,"data_bindings":bindings,"metadata":{(GRAPH_BANK_RECIPE_METADATA_KEY):canonical},
        "split_invocation":fold_set.map(|fold|json!({"id":fold.id,"controller_id":null,"params":{},"fold_set":fold,"leakage_policy":policy})),"steps":steps}),
    )?;
    let mut compiled =
        compile_pipeline_dsl_with_generation_and_controller_registry(&spec, registry)?;
    for (id, branches) in joins {
        let join = compiled
            .graph
            .nodes
            .iter_mut()
            .find(|node| node.id.as_str() == id)
            .ok_or_else(|| refuse("recipe.branch", "compiled join missing"))?;
        if join.ports.inputs.len() != branches.len() {
            return Err(refuse("recipe.branch", "join input count mismatch"));
        }
        join.params.insert(
            "branch_inputs_v1".into(),
            json!(branches
                .into_iter()
                .zip(&join.ports.inputs)
                .map(|(branch_id, port)| json!({"branch_id":branch_id,"input":port.name}))
                .collect::<Vec<_>>()),
        );
    }
    Ok(compiled)
}

#[cfg(test)]
mod feature_graph_admission_tests {
    use super::*;

    fn definition(branch: Value) -> Value {
        json!([{"branch":branch},{"merge":"features"},{"model":{"class":"n4m.PLS","params":{"scale":false}}}])
    }

    #[test]
    fn branch_forms_keep_canonical_topology_names_and_full_native_parameters() {
        for (branch, names) in [
            (
                json!({"z_first":[{"class":"n4m.SNV","params":{"with_std":false}}],
                "a_second":[{"class":"n4m.MSC"}]}),
                vec!["z_first", "a_second"],
            ),
            (
                json!([[{"class":"n4m.SNV"}],[{"class":"n4m.MSC"}]]),
                vec!["branch_0", "branch_1"],
            ),
            (
                json!([{"name":"z_first","steps":[{"class":"n4m.SNV"}]},
                {"name":"a_second","steps":[{"class":"n4m.MSC"}]}]),
                vec!["z_first", "a_second"],
            ),
        ] {
            let ordered_array = branch.is_array();
            let admitted = admit_portable_pipeline(&definition(branch)).unwrap();
            assert_eq!(admitted.profile, PORTABLE_FEATURE_PROFILE);
            let actual = admitted.recipe[0]["branch"]
                .as_array()
                .unwrap()
                .iter()
                .map(|branch| branch["id"].as_str().unwrap())
                .collect::<Vec<_>>();
            if ordered_array {
                assert_eq!(actual, names);
            } else {
                assert_eq!(
                    actual.iter().copied().collect::<BTreeSet<_>>(),
                    names.into_iter().collect()
                );
            }
            assert_eq!(admitted.recipe[1], json!({"merge":"features"}));
            assert_eq!(admitted.candidates[0]["scale_x"], false);
            assert_eq!(admitted.evaluation["scope"], "training");
            assert!(admitted.recipe[0].get("feature_blocks").is_none());
        }
        let selector = admit_portable_pipeline(&definition(json!([
            [{"class":"n4m.Selector","params":{"method_id":"selection.spa","n_components":2}}],
            [{"class":"n4m.SNV"}]
        ])))
        .unwrap();
        assert_eq!(
            selector.recipe[0]["branch"][0]["steps"][0]["methodId"],
            "selection.spa"
        );
    }

    #[test]
    fn branch_control_and_merge_intent_are_refused_by_path_without_fitting() {
        for (definition, path) in [
            (
                definition(json!([[{"branch":[]}],[{"class":"n4m.SNV"}]])),
                "$.pipeline[0].branch.branch_0[0].branch",
            ),
            (
                definition(json!([[{"model":{"class":"n4m.PLS"}}],[{"class":"n4m.SNV"}]])),
                "$.pipeline[0].branch.branch_0[0].model",
            ),
            (
                json!([{"branch":[[{"class":"n4m.SNV"}],[{"class":"n4m.MSC"}]]},{"merge":"predictions"}]),
                "$.pipeline[1]",
            ),
            (
                json!([{"branch":[[{"class":"n4m.SNV"}],[{"class":"n4m.MSC"}]]}]),
                "$.pipeline[0]",
            ),
            (
                definition(json!({"parallel":[{"class":"n4m.SNV"}],"b":[{"class":"n4m.MSC"}]})),
                "$.pipeline[0].branch.parallel",
            ),
            (
                json!([{"merge":"features"},{"model":{"class":"n4m.PLS"}}]),
                "$.pipeline[0]",
            ),
            (
                definition(
                    json!([[{"class":"n4m.MSC","params":{"method_id":"other"}}],[{"class":"n4m.SNV"}]]),
                ),
                "$.pipeline[0].branch.branch_0[0].params.method_id",
            ),
        ] {
            let error = admit_portable_pipeline(&definition)
                .unwrap_err()
                .to_string();
            assert!(error.contains(path), "{error}");
        }
    }

    fn augmentation(kind: &str, values: Value, seed: Value) -> Value {
        json!({"train_augmentation":{"class":"n4m.NativeXAugmentation",
            "params":{"kind":kind,"values":values,"seed":seed}}})
    }

    #[test]
    fn train_augmentation_and_fit_inputs_derive_the_graph_profile_unresolved() {
        let admitted = admit_portable_pipeline(&json!([
            {"class":"n4m.KennardStone","params":{"test_size":0.25}},
            augmentation("spline_x_perturb", json!([3, 0.05, -0.1, 0.1]), json!(7.0)),
            augmentation("gaussian_noise", json!([0.01]), json!(9007199254740991_u64)),
            {"class":"n4m.SNV"},
            {"model":{"class":"n4m.PLS","params":{"scale":false}},"_range_":[1,3,1],"param":"n_components"}
        ]))
        .unwrap();
        assert_eq!(admitted.profile, PORTABLE_FEATURE_PROFILE);
        assert_eq!(admitted.owner_profile, "feature_graph.v1");
        assert_eq!(admitted.mode, "single_holdout");
        // Pure plan: declared kind, values and exact integer seed; no lookup.
        assert_eq!(
            admitted.recipe[0],
            augmentation("spline_x_perturb", json!([3, 0.05, -0.1, 0.1]), json!(7))
        );
        assert!(admitted.recipe[0]["train_augmentation"]["params"]["seed"].is_u64());
        assert!(admitted.recipe[0].get("methodId").is_none());
        assert_eq!(
            admitted.recipe[1]["train_augmentation"]["params"]["seed"],
            json!(9007199254740991_u64)
        );
        assert_eq!(admitted.recipe[2]["methodId"], "preprocessing.scatter.snv");
        assert_eq!(admitted.preprocessing, admitted.recipe[..3].to_vec());
        assert_eq!(admitted.candidates.len(), 3);
        assert!(admitted
            .candidates
            .iter()
            .all(|c| !c.contains_key(super::super::METHODS_ESTIMATOR_FIT_INPUTS_PARAM)));

        let mbpls = admit_portable_pipeline(&json!([{"model":{"class":"n4m.MBPLS",
            "params":{"block_sizes":[10.0, 18]}},"_range_":[1,2,1],"param":"n_components"}]))
        .unwrap();
        assert_eq!(mbpls.profile, PORTABLE_FEATURE_PROFILE);
        assert_eq!(mbpls.recipe[0]["methodId"], "models.multiblock.mb_pls");
        assert_eq!(
            mbpls.recipe[0]["params"]["fit_inputs_v1"],
            json!({"blocks":[10, 18]})
        );
        assert!(mbpls.recipe[0]["params"].get("block_sizes").is_none());
        for (candidate, n) in mbpls.candidates.iter().zip(1..) {
            assert_eq!(candidate["n_components"], json!(n));
            assert_eq!(candidate["fit_inputs_v1"], json!({"blocks":[10, 18]}));
        }
        let group = admit_portable_pipeline(
            &json!([{"class":"n4m.SNV"},{"model":{"class":"n4m.GroupSparsePLS",
            "params":{"group_assignment":[0, 0, 1, 1],"keep_groups":[1],"n_components":2}}}]),
        )
        .unwrap();
        assert_eq!(group.profile, PORTABLE_FEATURE_PROFILE);
        assert_eq!(group.mode, "training");
        assert_eq!(
            group.candidates[0]["fit_inputs_v1"],
            json!({"feature_groups":[0, 0, 1, 1]})
        );
        assert_eq!(group.candidates[0]["keep_groups"], json!([1]));
        // Without the aliases both entry points keep the linear admission.
        let plain = json!([{"model":{"class":"n4m.MBPLS","params":{"n_components":2}}}]);
        assert_eq!(
            admit_portable_pipeline(&plain).unwrap(),
            admit_portable_linear(&plain).unwrap()
        );
        assert_eq!(
            admit_portable_pipeline(&plain).unwrap().profile,
            PORTABLE_LINEAR_PROFILE
        );
    }

    #[test]
    fn augmentation_and_fit_input_refusals_are_pure_and_by_path() {
        let pls = json!({"model":{"class":"n4m.PLS"}});
        let gaussian = augmentation("gaussian_noise", json!([0.01]), json!(1));
        let mbpls = |params: Value| json!([{"model":{"class":"n4m.MBPLS","params":params}}]);
        let group =
            |params: Value| json!([{"model":{"class":"n4m.GroupSparsePLS","params":params}}]);
        for (definition, expected) in [
            (
                json!([{"class":"n4m.SNV"}, gaussian, pls]),
                "$.pipeline[1].train_augmentation: train augmentation must precede",
            ),
            (
                json!([gaussian, {"branch":[[{"class":"n4m.SNV"}],[{"class":"n4m.MSC"}]]},{"merge":"features"}, pls]),
                "$.pipeline[0].train_augmentation: train augmentation + feature_branch",
            ),
            (
                json!([gaussian, {"class":"n4m.Selector","params":{"method_id":"selection.spa","n_components":4}}, pls]),
                "$.pipeline[1]: train augmentation + feature selector",
            ),
            (
                json!([
                    augmentation("gaussian_noise", json!([0.01]), json!(9007199254740992_u64)),
                    pls
                ]),
                "$.pipeline[0].train_augmentation.params.seed",
            ),
            (
                json!([
                    augmentation("gaussian_noise", json!([0.01]), json!(1.5)),
                    pls
                ]),
                "$.pipeline[0].train_augmentation.params.seed",
            ),
            (
                json!([
                    augmentation("gaussian_noise", json!([0.01]), json!(-1)),
                    pls
                ]),
                "$.pipeline[0].train_augmentation.params.seed",
            ),
            (
                json!([
                    augmentation("gaussian_noise", json!([0.01]), json!("7")),
                    pls
                ]),
                "$.pipeline[0].train_augmentation.params.seed",
            ),
            (
                json!([
                    augmentation("gaussian_noise", json!(["0.01"]), json!(1)),
                    pls
                ]),
                "$.pipeline[0].train_augmentation.params.values[0]",
            ),
            (
                json!([augmentation("gaussian_noise", json!(0.01), json!(1)), pls]),
                "$.pipeline[0].train_augmentation.params.values",
            ),
            (
                json!([augmentation("Gaussian-noise", json!([0.01]), json!(1)), pls]),
                "$.pipeline[0].train_augmentation.params.kind",
            ),
            (
                json!([{"train_augmentation":{"class":"n4m.Other","params":{}}}, pls]),
                "$.pipeline[0].train_augmentation.class",
            ),
            (
                json!([{"train_augmentation":{"class":"n4m.NativeXAugmentation",
                    "params":{"kind":"gaussian_noise","values":[0.01],"seed":1,"apply_to":"all"}}}, pls]),
                "$.pipeline[0].train_augmentation.params.apply_to",
            ),
            (
                json!([{"train_augmentation":gaussian["train_augmentation"],"name":"x"}, pls]),
                "$.pipeline[0].name",
            ),
            (
                mbpls(json!({"block_sizes":[28]})),
                "$.pipeline[0].model.params.block_sizes: positional array",
            ),
            (
                mbpls(json!({"block_sizes":{"a":10,"b":18}})),
                "$.pipeline[0].model.params.block_sizes: positional array",
            ),
            (
                mbpls(json!({"block_sizes":[0, 28]})),
                "$.pipeline[0].model.params.block_sizes[0]",
            ),
            (
                mbpls(json!({"block_sizes":[10, 18],"fit_inputs_v1":{"blocks":[10, 18]}})),
                "fit_inputs_v1: reserved native controller parameter",
            ),
            (
                group(json!({"group_assignment":[0, 1.5]})),
                "$.pipeline[0].model.params.group_assignment[1]",
            ),
            (
                group(json!({"group_assignment":[0, -1]})),
                "$.pipeline[0].model.params.group_assignment[1]",
            ),
            (
                group(json!({"group_assignment":[0, 1],"groups":[0, 1]})),
                "$.pipeline[0].model.params.groups",
            ),
        ] {
            let error = admit_portable_pipeline(&definition)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{expected}: {error}");
        }
    }

    #[test]
    fn residual_combinations_keep_declared_role_and_joined_fit_inputs() {
        let branch = json!({"branch":[
            {"name":"z_first","steps":[{"class":"n4m.SNV"}]},
            {"name":"a_second","steps":[{"class":"n4m.MSC"}]}]});
        let class = json!({"model":{"class":"n4m.SparsePLSDA"}});
        for definition in [
            json!([branch, {"merge":"features"}, class]),
            json!([
                augmentation("gaussian_noise", json!([0.01]), json!(7)),
                class
            ]),
        ] {
            let admission = admit_portable_pipeline(&definition).unwrap();
            assert_eq!(admission.profile, PORTABLE_FEATURE_CLASSIFICATION_PROFILE);
            assert_eq!(admission.owner_profile, "feature_graph.v1");
            assert_eq!(admission.recipe.last().unwrap()["methodId"], SPARSE_PLS_DA);
        }
        for (model, carrier) in [
            (
                json!({"class":"n4m.MBPLS","params":{"block_sizes":[4,4,4]}}),
                json!({"blocks":[4,4,4]}),
            ),
            (
                json!({"class":"n4m.GroupSparsePLS","params":{"group_assignment":[2,2,0,0]}}),
                json!({"feature_groups":[2,2,0,0]}),
            ),
        ] {
            // Admission does not infer widths or groups from branch count.
            let admission = admit_portable_pipeline(&json!([
                branch,{"merge":"features"},{"model":model}]))
            .unwrap();
            assert_eq!(admission.profile, PORTABLE_FEATURE_PROFILE);
            assert_eq!(admission.recipe[0]["branch"][0]["id"], "z_first");
            assert_eq!(admission.recipe[0]["branch"][1]["id"], "a_second");
            assert_eq!(
                admission.recipe.last().unwrap()["params"]["fit_inputs_v1"],
                carrier
            );
            assert_eq!(admission.candidates[0]["fit_inputs_v1"], carrier);
        }
    }

    #[test]
    fn resolved_augmentation_compiles_train_only_nodes_and_keeps_canonical_identity() {
        let manifest = json!({"abi":"2.14.0","methods":[
            {"method_id":"augmentation.noise.gaussian_noise","roles":["augmenter"],"node_kinds":["augmentation"]},
            {"method_id":"preprocessing.scatter.snv","roles":["transformer"],"node_kinds":["transform"]},
            {"method_id":"models.pls.pls_regression","roles":["regressor"],"node_kinds":["model"]}]})
        .to_string();
        let mut registry = ControllerRegistry::new();
        for spec in super::super::n4m_host_controller_specs(&manifest).unwrap() {
            let manifest = spec.derive().unwrap();
            if manifest.controller_id.as_str() != super::super::METHODS_FEATURE_JOIN_CONTROLLER {
                registry.register(manifest).unwrap();
            }
        }
        let hash = "0".repeat(64);
        let binding: DataBinding = serde_json::from_value(json!({"node_id":"model:portable","input_name":"x",
            "request_id":"test:opaque","schema_fingerprint":hash,"plan_fingerprint":hash,"relation_fingerprint":hash,
            "output_representation":"tabular_numeric","source_ids":["x"],"require_relations":true}))
        .unwrap();
        let mut admission = admit_portable_pipeline(&json!([
            augmentation("gaussian_noise", json!([0.01]), json!(7)),
            {"class":"n4m.SNV"},
            {"model":{"class":"n4m.PLS"},"_range_":[1,2,1],"param":"n_components"}
        ]))
        .unwrap();
        let canonical = admission.recipe.clone();
        let error = compile_portable_feature_graph(&admission, binding.clone(), None, &registry)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("recipe[0].train_augmentation: unresolved"),
            "{error}"
        );
        // The shape of the run-time resolution in methods_estimator.
        admission.recipe[0]["methodId"] = json!("augmentation.noise.gaussian_noise");
        admission.recipe[0]["params"] = json!({"sigma":0.01,"seed":7});
        let compiled =
            compile_portable_feature_graph(&admission, binding, None, &registry).unwrap();
        let node = compiled
            .graph
            .nodes
            .iter()
            .find(|node| node.kind == dag_ml_core::NodeKind::Augmentation)
            .unwrap();
        assert_eq!(
            node.params["method_id"],
            "augmentation.noise.gaussian_noise"
        );
        assert_eq!(node.params["sigma"], 0.01);
        assert_eq!(node.params["seed"], 7);
        let shape = &compiled.shape_plans[&node.id];
        assert_eq!(shape.fit_rows, dag_ml_core::FitBoundary::FullTrain);
        assert_eq!(
            shape.augmentation_policy.sample_scope,
            dag_ml_core::AugmentationScope::None
        );
        assert_eq!(
            shape.augmentation_policy.feature_scope,
            dag_ml_core::AugmentationScope::TrainOnly
        );
        assert_eq!(
            compiled.graph.metadata[GRAPH_BANK_RECIPE_METADATA_KEY],
            json!(canonical)
        );
    }
}

#[cfg(test)]
mod expansion_tests {
    use super::*;

    #[test]
    fn portable_expansion_matches_frozen_generator_order_with_components_innermost() {
        // The preprocessing choices and windows are the portable-generators.R recipe.
        let definition = json!({"name":"cartesian_n4m","description":"preserved",
            "random_state":7,"pipeline":[
            {"_comment":{"note":["keep",3,1]}},
            {"_cartesian_":[
                {"_or_":[{"class":"n4m.SNV"},{"class":"n4m.SavitzkyGolay","params":{"window_length":5,"polyorder":2}}]},
                {"_or_":[{"class":"n4m.SNV"},{"class":"n4m.SavitzkyGolay","params":{"window_length":7,"polyorder":2}}]}]},
            {"model":{"class":"n4m.PLS","params":{"scale":false}},"_range_":[1,2,1],"param":"n_components","name":"terminal"}]});
        let definitions = expand_portable_pipeline(&definition).unwrap();
        assert_eq!(definitions.len(), 8);
        let expected = [
            ["n4m.SNV", "n4m.SNV"],
            ["n4m.SNV", "n4m.SavitzkyGolay"],
            ["n4m.SavitzkyGolay", "n4m.SNV"],
            ["n4m.SavitzkyGolay", "n4m.SavitzkyGolay"],
        ];
        for (index, output) in definitions.iter().enumerate() {
            assert_eq!(output["name"], definition["name"]);
            assert_eq!(output["description"], definition["description"]);
            assert_eq!(output["random_state"], definition["random_state"]);
            let steps = output["pipeline"].as_array().unwrap();
            assert_eq!(steps.len(), 4, "cartesian stages are spliced in place");
            assert_eq!(steps[0], definition["pipeline"][0]);
            for stage in 0..2 {
                assert_eq!(steps[stage + 1]["class"], expected[index / 2][stage]);
                if expected[index / 2][stage] == "n4m.SavitzkyGolay" {
                    assert_eq!(
                        steps[stage + 1]["params"]["window_length"],
                        if stage == 0 { 5 } else { 7 }
                    );
                }
            }
            assert_eq!(steps[3]["name"], "terminal");
            assert_eq!(
                steps[3]["model"]["params"],
                json!({"scale":false,"n_components":index%2+1})
            );
            assert!(steps[3].get("_range_").is_none());
            assert!(steps[3].get("param").is_none());
        }
    }

    #[test]
    fn portable_expansion_model_or_ranges_are_ragged_per_structural_variant() {
        let definition = json!({"pipeline":[{"_or_":[
            {"model":{"class":"n4m.PLS"},"_range_":[1,2,1],"param":"n_components"},
            {"model":{"class":"n4m.PLS","params":{"scale":false}},"_range_":[4,8,2],"param":"n_components"}
        ]}]});
        let definitions = expand_portable_pipeline(&definition).unwrap();
        assert_eq!(definitions.len(), 5);
        assert_eq!(
            definitions
                .iter()
                .map(|d| d["pipeline"][0]["model"]["params"]["n_components"]
                    .as_i64()
                    .unwrap())
                .collect::<Vec<_>>(),
            [1, 2, 4, 6, 8]
        );
        for output in &definitions[2..] {
            assert_eq!(output["pipeline"][0]["model"]["params"]["scale"], false);
        }
        let plain = json!({"model":{"class":"n4m.PLS"}});
        let mixed = json!([{"_or_":[plain,
            {"model":{"class":"n4m.PLS"},"_range_":[3,4,1],"param":"n_components"}]}]);
        let definitions = expand_portable_pipeline(&mixed).unwrap();
        assert_eq!(definitions.len(), 3);
        assert_eq!(
            definitions[0],
            json!([plain]),
            "no default is injected into a non-ranged model option"
        );
        assert_eq!(definitions[1][0]["model"]["params"]["n_components"], 3);
        assert_eq!(definitions[2][0]["model"]["params"]["n_components"], 4);
    }

    #[test]
    fn portable_expansion_zero_axes_still_expands_components_and_echoes_plain_definitions() {
        let branch = json!({"name":"plain_branch","pipeline":[
            {"branch":{"z_msc":[{"class":"n4m.MSC"}],"a_snv":[{"class":"n4m.SNV"}]}},
            {"merge":"features"},{"model":{"class":"n4m.PLS"}}]});
        assert_eq!(expand_portable_pipeline(&branch).unwrap(), vec![branch]);
        let plain = json!([{"class":"n4m.SNV"},{"model":{"class":"n4m.PLS"}}]);
        assert_eq!(expand_portable_pipeline(&plain).unwrap(), vec![plain]);
        let ranged = json!({"name":"zero_axes","steps":[
            {"model":{"class":"n4m.PLS"},"_range_":[2,6,2],"param":"n_components"}]});
        let definitions = expand_portable_pipeline(&ranged).unwrap();
        assert_eq!(definitions.len(), 3);
        for (output, components) in definitions.iter().zip([2, 4, 6]) {
            assert_eq!(output["name"], "zero_axes");
            assert!(output.get("pipeline").is_none());
            assert_eq!(
                output["steps"][0]["model"]["params"]["n_components"],
                components
            );
        }
        // Plain stages inside cartesian substitute deterministically and splice.
        let staged = json!([{"_cartesian_":[{"_comment":"kept"},{"class":"n4m.SNV"}]},
            {"model":{"class":"n4m.PLS"}}]);
        assert_eq!(
            expand_portable_pipeline(&staged).unwrap(),
            vec![json!([{"_comment":"kept"},{"class":"n4m.SNV"},{"model":{"class":"n4m.PLS"}}])]
        );

        // More than 256 deterministic stages still splice in exact order,
        // including singleton _or_ choices, then expand the component range.
        let flat = (0..300)
            .map(|index| json!({"_comment":index}))
            .collect::<Vec<_>>();
        let stages = flat
            .iter()
            .enumerate()
            .map(|(index, step)| {
                if index % 2 == 0 {
                    json!({"_or_":[step]})
                } else {
                    step.clone()
                }
            })
            .collect::<Vec<_>>();
        let many_singletons = json!({"name":"singleton_splice","pipeline":[
            {"_cartesian_":stages},
            {"model":{"class":"n4m.PLS"},"_range_":[1,2,1],"param":"n_components"}]});
        let expected = (1..=2)
            .map(|components| {
                let mut steps = flat.clone();
                steps.push(
                    json!({"model":{"class":"n4m.PLS","params":{"n_components":components}}}),
                );
                json!({"name":"singleton_splice","pipeline":steps})
            })
            .collect::<Vec<_>>();
        assert_eq!(
            expand_portable_pipeline(&many_singletons).unwrap(),
            expected
        );
    }

    #[test]
    fn portable_expansion_refuses_old_r_grammar_violations_and_splitters_with_paths() {
        let model = json!({"model":{"class":"n4m.PLS"}});
        for (definition, path) in [
            (
                json!([{"_or_":[{"class":"n4m.SNV"}],"count":1},model]),
                "$.pipeline[0]",
            ),
            (
                json!([{"_cartesian_":[{"class":"n4m.SNV"}],"pick":1},model]),
                "$.pipeline[0]",
            ),
            (
                json!([{"_or_":[{"_or_":[{"class":"n4m.SNV"}]}]},model]),
                "$.pipeline[0]._or_[0]",
            ),
            (
                json!([{"_cartesian_":[{"_cartesian_":[{"class":"n4m.SNV"}]}]},model]),
                "$.pipeline[0]._cartesian_[0]",
            ),
            (json!([{"_or_":[7]},model]), "$.pipeline[0]._or_[0]"),
            (json!([{"_or_":[{}]},model]), "$.pipeline[0]._or_[0]"),
            (json!([{"_or_":[]},model]), "$.pipeline[0]._or_"),
            (
                json!([{"_or_":[{"class":"n4m.KennardStone"},{"class":"n4m.SNV"}]},model]),
                "$.pipeline[0]",
            ),
            (
                json!([{ "model":{"class":"n4m.PLS"},"_range_":[1,2,0],"param":"n_components"}]),
                "$.pipeline[0]",
            ),
            (
                json!([{"class":"not-a-portable-class"},model]),
                "$.pipeline[0]",
            ),
            (
                json!({"pipeline":[model],"unexpected":true}),
                "$.unexpected",
            ),
        ] {
            let error = expand_portable_pipeline(&definition)
                .unwrap_err()
                .to_string();
            assert!(error.contains(path), "{path}: {error}");
        }
    }

    #[test]
    fn portable_expansion_keeps_structural_and_total_component_search_bounds() {
        let model = json!({"model":{"class":"n4m.PLS"}});
        let a = vec![json!({"class":"n4m.SNV"}); 101];
        let b = vec![json!({"class":"n4m.SNV"}); 100];
        let error =
            expand_portable_pipeline(&json!([{"_cartesian_":[{"_or_":a},{"_or_":b}]},model]))
                .unwrap_err()
                .to_string();
        assert!(error.contains("$.pipeline"), "{error}");
        assert!(
            error.contains("generation product exceeds allocation limit 10000"),
            "{error}"
        );
        let ranged =
            json!({"model":{"class":"n4m.PLS"},"_range_":[1,5001,1],"param":"n_components"});
        let error = expand_portable_pipeline(&json!([{"_or_":[ranged,ranged]}]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("$.pipeline"), "{error}");
        assert!(
            error.contains("exceeds 10000 variants including components"),
            "{error}"
        );
    }
}
