//! Thin native aggregate composition. DAG owns admission, variants and SELECT;
//! IO owns records/views; Methods owns KS and every numerical operation.
use std::collections::BTreeMap;
use std::path::Path;

use dag_ml_core as dag;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema_version: u32,
    #[serde(default)]
    profile: Option<String>,
    definition: Value,
    #[serde(default)]
    dataset: Option<Value>,
    #[serde(default = "default_source")]
    source_id: String,
}
fn default_source() -> String {
    "spectra".into()
}
fn request(value: &Value) -> Result<Request, String> {
    let request: Request = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    if request.schema_version != 1
        || request.profile.as_deref().is_some_and(|p| {
            p != crate::methods_contracts::PORTABLE_LINEAR_PROFILE
                && p != crate::methods_contracts::PORTABLE_CLASSIFICATION_PROFILE
                && p != crate::methods_contracts::PORTABLE_FEATURE_PROFILE
                && p != crate::methods_contracts::PORTABLE_FEATURE_CLASSIFICATION_PROFILE
        })
    {
        return Err("unsupported portable request schema/profile".into());
    }
    Ok(request)
}

/// The owner derives the profile from the declared terminal model; an
/// explicit request profile must agree with it.
fn admit(request: &Request) -> Result<crate::methods_contracts::PortableLinearAdmission, String> {
    let admission = crate::methods_contracts::admit_portable_pipeline(&request.definition)
        .map_err(|e| e.to_string())?;
    if let Some(profile) = &request.profile {
        if profile != &admission.profile {
            return Err(format!(
                "declared profile {profile} disagrees with the definition's {}",
                admission.profile
            ));
        }
    }
    Ok(admission)
}

/// Pure owner admission. No native library, data materialization, import or fit.
pub fn plan(value: &Value) -> Result<Value, String> {
    let request = request(value)?;
    if request.dataset.is_some() {
        return Err("portable-pipeline-plan forbids dataset; inspection never executes".into());
    }
    serde_json::to_value(admit(&request)?).map_err(|e| e.to_string())
}

/// Pure structural/component expansion through the DAG owner. This operation
/// accepts only the original definition, without data or runtime controls.
pub fn expand(value: &Value) -> Result<Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ExpandRequest {
        schema_version: u32,
        definition: Value,
    }
    let request: ExpandRequest =
        serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    if request.schema_version != 1 {
        return Err("unsupported portable expansion request schema".into());
    }
    let definitions = crate::methods_contracts::expand_portable_pipeline(&request.definition)
        .map_err(|e| e.to_string())?;
    Ok(json!({"schema_version":1,"definitions":definitions}))
}

/// Marshals a dense host matrix to IO's existing public record. Validation and
/// package materialization use IO, including preservation of F64 storage.
fn record(
    value: &Value,
    source: &str,
    classification: bool,
) -> Result<(Value, String, Value, BTreeMap<String, Value>), String> {
    if value.get("schema").is_some() && classification {
        return Err(format!(
            "{} refuses record-backed datasets; train on the record with a native pipeline",
            crate::methods_contracts::PORTABLE_CLASSIFICATION_PROFILE
        ));
    }
    if value.get("schema").is_some() {
        let normalized = nirs4all_io_core::public_dataset::normalize_dataset(value)?;
        let raw = &normalized["dataset"];
        let sources = raw["sources"].as_array().ok_or("record requires sources")?;
        if sources.len() != 1 {
            return Err("portable profile refuses multiple sources".into());
        }
        let axis = json!({"axes":sources[0]["axes"],"axis_units":sources[0]["axis_units"],"axis_coordinates":sources[0]["axis_coordinates"],"feature_names":sources[0]["feature_names"]});
        return Ok((normalized, "declared".into(), axis, BTreeMap::new()));
    }
    let object = value
        .as_object()
        .ok_or("dataset must be a dense object or IO record")?;
    for key in object.keys() {
        if ![
            "X",
            "y",
            "rows",
            "cols",
            "n_samples",
            "n_features",
            "sample_ids",
            "axis",
            "metadata",
            "provenance",
        ]
        .contains(&key.as_str())
        {
            return Err(format!("dataset.{key}: unsupported dense dataset field"));
        }
    }
    let mut x = object
        .get("X")
        .and_then(Value::as_array)
        .ok_or("dataset.X must be an array")?
        .clone();
    if x.first().is_some_and(|v| !v.is_array()) {
        let rows = object
            .get("rows")
            .or_else(|| object.get("n_samples"))
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("flat X requires rows")?;
        let cols = object
            .get("cols")
            .or_else(|| object.get("n_features"))
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("flat X requires cols")?;
        if cols == 0 || rows.checked_mul(cols) != Some(x.len()) {
            return Err("flat X dimensions disagree".into());
        }
        x = x.chunks(cols).map(|r| json!(r)).collect();
    }
    let rows = x.len();
    let cols = x
        .first()
        .and_then(Value::as_array)
        .map(Vec::len)
        .filter(|n| *n > 0)
        .ok_or("nonempty matrix required")?;
    if x.iter()
        .any(|r| r.as_array().is_none_or(|r| r.len() != cols))
    {
        return Err("rectangular X required".into());
    }
    let mut y = object
        .get("y")
        .and_then(Value::as_array)
        .ok_or("dataset.y must be one numeric target")?
        .clone();
    if y.first().is_some_and(Value::is_array) {
        y = y
            .iter()
            .map(|r| {
                r.as_array()
                    .filter(|r| r.len() == 1)
                    .map(|r| r[0].clone())
                    .ok_or("one target required")
            })
            .collect::<Result<Vec<_>, _>>()?;
    }
    if y.len() != rows {
        return Err("X/y row counts disagree".into());
    }
    if classification {
        // Integral class ids only; the host keeps its label domain and lookup.
        for (row, cell) in y.iter_mut().enumerate() {
            let id = cell.as_i64().filter(|id| *id >= 0).ok_or_else(|| {
                format!("dataset.y[{row}]: nonnegative integer class id required")
            })?;
            *cell = json!(id);
        }
    }
    let mut row_annotations = BTreeMap::new();
    for key in ["metadata", "provenance"] {
        if let Some(value) = object.get(key) {
            let cells = value
                .as_array()
                .ok_or_else(|| format!("dataset.{key}: row-aligned array required"))?;
            if cells.len() != rows {
                return Err(format!("dataset.{key}: row count disagrees with X"));
            }
            for (index, cell) in cells.iter().enumerate() {
                if !cell.is_object() && !cell.is_array() {
                    return Err(format!(
                        "dataset.{key}[{index}]: opaque object or list required"
                    ));
                }
            }
            row_annotations.insert(key.into(), value.clone());
        }
    }
    for (keys, actual) in [
        (["rows", "n_samples"], rows),
        (["cols", "n_features"], cols),
    ] {
        for key in keys {
            if let Some(value) = object.get(key) {
                if value.as_u64().and_then(|v| usize::try_from(v).ok()) != Some(actual) {
                    return Err(format!(
                        "dataset.{key}: declared matrix dimension disagrees with X"
                    ));
                }
            }
        }
    }
    let kind = if object.contains_key("sample_ids") {
        "declared"
    } else {
        "positional"
    };
    let ids = object.get("sample_ids").cloned().unwrap_or_else(|| {
        json!((0..rows)
            .map(|i| format!("position_{i}"))
            .collect::<Vec<_>>())
    });
    let axis = object.get("axis").cloned().unwrap_or(Value::Null);
    if !axis.is_null() && !axis.is_object() {
        return Err("dataset.axis must be an object".into());
    }
    let raw = json!({"schema":"nirs4all.dataset.v1","schema_version":1,"origin_ids":ids,"fold_ids":vec![Value::Null;rows],
        "dataset":{"schema":"nirs4all.multimodal-dataset","schema_version":1,"name":"portable","sample_ids":ids,
        "sources":[{"name":source,"sample_ids":ids,"representation_id":"tabular_numeric","axes":["sample","feature"],"feature_names":null,
            "axis_units":{},"axis_coordinates":{},"array":{"dtype":"float64","shape":[rows,cols],"values":x}}],
        "y":{"dtype":if classification {"int64"} else {"float64"},"shape":[rows],"values":y},"groups":null,
        "partitions":{"dtype":"<U5","shape":[rows],"values":vec!["train";rows]},"target_names":["y"],"task_type":if classification {"classification"} else {"regression"}}});
    Ok((
        nirs4all_io_core::public_dataset::normalize_dataset(&raw)?,
        kind.into(),
        axis,
        row_annotations,
    ))
}

fn cohort(record: &Value, classification: bool) -> Result<Vec<String>, String> {
    let raw = &record["dataset"];
    let task = if classification {
        "classification"
    } else {
        "regression"
    };
    if raw["task_type"] != task || raw["y"]["shape"].as_array().is_none_or(|s| s.len() != 1) {
        return Err(if classification {
            "portable classification requires one integer class-id target".into()
        } else {
            "portable profile requires one numeric regression target".into()
        });
    }
    for key in ["groups", "independent_unit_ids", "repetition_ids"] {
        if raw.get(key).is_some_and(|v| !v.is_null()) {
            return Err(format!("portable profile refuses declared {key}"));
        }
    }
    if raw["partitions"]["values"]
        .as_array()
        .is_none_or(|v| v.iter().any(|v| v != "train"))
    {
        return Err("portable profile refuses non-train partitions".into());
    }
    if record["fold_ids"]
        .as_array()
        .is_none_or(|v| v.iter().any(|v| !v.is_null()))
    {
        return Err("portable profile refuses declared folds".into());
    }
    let ids: Vec<String> =
        serde_json::from_value(raw["sample_ids"].clone()).map_err(|e| e.to_string())?;
    let origins: Vec<String> =
        serde_json::from_value(record["origin_ids"].clone()).map_err(|e| e.to_string())?;
    if origins != ids {
        return Err("portable profile refuses dependent origin identities".into());
    }
    Ok(ids)
}

/// Adds an exact no-split refit order to the existing IO provider. Buffers,
/// content attestations and every scheduler view remain delegated to IO/Core.
struct PortableProvider<'a> {
    inner: &'a crate::DatasetPackageMethodsProvider,
    ordered_ids: Vec<dag::SampleId>,
    // Opaque dense input-row evidence, independent of numerical views/relations.
    row_annotations: BTreeMap<String, Value>,
}
impl dag::RuntimeDataProvider for PortableProvider<'_> {
    fn materialize(&self, r: &dag::DataMaterializationRequest) -> dag::Result<dag::HandleRef> {
        self.inner.materialize(r)
    }
    fn make_view(&self, r: &dag::DataViewRequest) -> dag::Result<dag::HandleRef> {
        self.inner.make_view(r)
    }
    fn training_data_identity(
        &self,
        b: &dag::DataBinding,
    ) -> dag::Result<Option<dag::TrainingDataIdentity>> {
        self.inner.training_data_identity(b)
    }
    fn coordinator_relations(
        &self,
        b: &dag::DataBinding,
    ) -> dag::Result<Option<dag::SampleRelationSet>> {
        self.inner.coordinator_relations(b)
    }
    fn numeric_view_capability(&self) -> dag::Result<()> {
        self.inner.numeric_view_capability()
    }
    fn preflight_numeric_view(&self, r: &dag::NumericViewRequest) -> dag::Result<()> {
        self.inner.preflight_numeric_view(r)
    }
    fn numeric_view(&self, r: &dag::NumericViewRequest) -> dag::Result<dag::NumericViewData> {
        self.inner.numeric_view(r)
    }
    fn refit_sample_ids(&self, b: &dag::DataBinding) -> dag::Result<Option<Vec<dag::SampleId>>> {
        self.inner.training_data_identity(b)?;
        Ok(Some(self.ordered_ids.clone()))
    }
}

fn registry(classification: bool) -> Result<dag::ControllerRegistry, String> {
    let (id, version) = if classification {
        (
            crate::methods_contracts::PORTABLE_CLASSIFIER_CONTROLLER,
            crate::methods_contracts::PORTABLE_CLASSIFIER_VERSION,
        )
    } else {
        (
            crate::methods_contracts::PORTABLE_STEPS_CONTROLLER,
            crate::methods_contracts::PORTABLE_STEPS_VERSION,
        )
    };
    let mut spec = dag::HostControllerSpec::new(id, version, dag::NodeKind::Model);
    spec.rng_policy = dag::RngPolicy::ExternallyDeterministic;
    spec.output_ports=Some(serde_json::from_value(json!([{"name":"oof","kind":"prediction","representation":null,"cardinality":"one","description":""}])).map_err(|e|e.to_string())?);
    let mut registry = dag::ControllerRegistry::new();
    registry
        .register(spec.derive().map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    Ok(registry)
}

/// Check the owner guarantees of the selected bank before either training
/// or holdout dispatch. DAG-ML checks the graph, recipe axes and fold scope.
fn execute_holdout(
    plan: &dag::ExecutionPlan,
    feature_graph: bool,
    classification: bool,
    run_id: &dag::RunId,
    seed: Option<u64>,
    controllers: &dag::RuntimeControllerRegistry,
    provider: &dyn dag::RuntimeDataProvider,
) -> Result<dag::SingleHoldoutBankResult, String> {
    let target = dag::NodeId::new("model:portable").map_err(|e| e.to_string())?;
    assert_bank_owner(plan, &target, feature_graph, classification)?;
    if feature_graph && classification {
        dag::execute_single_holdout_graph_classification_bank(
            plan,
            &dag::ClassificationBankRequest {
                schema_version: 1,
                profile: dag::SINGLE_HOLDOUT_GRAPH_CLASSIFICATION_BANK_PROFILE.into(),
                failure_group_dimension: "chain".into(),
                target_node: target,
            },
            run_id,
            seed,
            controllers,
            provider,
        )
    } else if feature_graph {
        dag::execute_single_holdout_graph_bank(
            plan,
            &dag::SingleHoldoutBankRequest {
                schema_version: 1,
                profile: dag::SINGLE_HOLDOUT_GRAPH_BANK_PROFILE.into(),
                report_profile: dag::RegressionReportProfile::PopulationRmseRatiosV1,
                failure_group_dimension: "chain".into(),
                target_node: target,
            },
            run_id,
            seed,
            controllers,
            provider,
        )
    } else if classification {
        dag::execute_single_holdout_bank_v2(
            plan,
            &dag::ClassificationBankRequest {
                schema_version: 1,
                profile: dag::SINGLE_HOLDOUT_BANK_V2_PROFILE.into(),
                failure_group_dimension: "chain".into(),
                target_node: target,
            },
            run_id,
            seed,
            controllers,
            provider,
        )
    } else {
        dag::execute_single_holdout_bank(
            plan,
            &dag::SingleHoldoutBankRequest {
                schema_version: 1,
                profile: dag::SINGLE_HOLDOUT_BANK_PROFILE.into(),
                report_profile: dag::RegressionReportProfile::PopulationRmseRatiosV1,
                failure_group_dimension: "chain".into(),
                target_node: target,
            },
            run_id,
            seed,
            controllers,
            provider,
        )
    }
    .map_err(|e| e.to_string())
}

fn assert_bank_owner(
    plan: &dag::ExecutionPlan,
    target: &dag::NodeId,
    feature_graph: bool,
    classification: bool,
) -> Result<(), String> {
    use crate::methods_contracts::*;
    let node = plan
        .node_plans
        .get(target)
        .ok_or("holdout bank score target is absent")?;
    let id = node.controller_id.as_str();
    let version = node.controller_version.as_str();
    if feature_graph {
        let role = if classification {
            N4mRole::Classifier
        } else {
            N4mRole::Regressor
        };
        if Some(id) != n4m_controller_id(role) || !version.starts_with("n4m-abi-") {
            return Err(if classification {
                "graph classification bank requires the native per-estimator classifier controller"
            } else {
                "graph bank requires the native per-estimator regressor controller"
            }
            .into());
        }
        for join in plan
            .node_plans
            .values()
            .filter(|n| n.params.contains_key("branch_inputs_v1"))
        {
            if join.controller_id.as_str() != METHODS_FEATURE_JOIN_CONTROLLER {
                return Err("graph bank requires the native feature join controller".into());
            }
        }
        return Ok(());
    }
    if classification {
        if id != PORTABLE_CLASSIFIER_CONTROLLER || version != PORTABLE_CLASSIFIER_VERSION {
            return Err("classification bank requires the pipeline_steps_classifier controller version 1.0.0".into());
        }
    } else if id != PORTABLE_STEPS_CONTROLLER || version != PORTABLE_STEPS_VERSION {
        return Err("holdout bank requires the pipeline_steps_v1 controller version 1.1.0".into());
    }
    let operator = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|n| &n.id == target)
        .and_then(|n| n.operator.as_ref())
        .ok_or("holdout bank requires a native pipeline operator")?;
    if operator.get("type").and_then(Value::as_str) != Some("N4mRolePipeline") {
        return Err("holdout bank target requires N4mRolePipeline".into());
    }
    Ok(())
}

fn in_order(
    block: &dag::PredictionBlock,
    targets: &dag::RegressionTargetBlock,
    ids: &[dag::SampleId],
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let positions = block
        .sample_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect::<BTreeMap<_, _>>();
    let truth = targets
        .unit_ids
        .iter()
        .enumerate()
        .filter_map(|(i, id)| match id {
            dag::PredictionUnitId::Sample(id) => Some((id, i)),
            _ => None,
        })
        .collect::<BTreeMap<_, _>>();
    let mut predicted = Vec::new();
    let mut actual = Vec::new();
    for id in ids {
        let p = positions
            .get(id)
            .ok_or("owner predictions omit a requested evaluation ID")?;
        let t = truth
            .get(id)
            .ok_or("owner targets omit a requested evaluation ID")?;
        if block.values[*p].len() != 1 || targets.values[*t].len() != 1 {
            return Err("portable result requires one target".into());
        }
        predicted.push(block.values[*p][0]);
        actual.push(targets.values[*t][0]);
    }
    Ok((predicted, actual))
}

/// One owner variant entry. Regression keeps its historical shape; class ids
/// cross as JSON integers with the native accuracy.
fn variant_entry(
    classification: bool,
    identity: &dag::HoldoutVariantIdentity,
    score: f64,
    predictions: Vec<f64>,
) -> Value {
    if classification {
        json!({"n_components":identity.n_components,"accuracy":score,"predictions":class_ids(&predictions),
            "params":identity.params,"ordinal":identity.ordinal,"variant_id":identity.variant_id})
    } else {
        json!({"n_components":identity.n_components,"rmse":score,"predictions":predictions,
            "params":identity.params,"ordinal":identity.ordinal,"variant_id":identity.variant_id})
    }
}

fn class_ids(values: &[f64]) -> Vec<i64> {
    values.iter().map(|value| *value as i64).collect()
}

fn require_portable_methods_abi((major, minor): (u32, u32)) -> Result<(), String> {
    let (required_major, required_minor) = crate::methods_contracts::PORTABLE_RUN_METHODS_MIN_ABI;
    // Core's n4m 0.8 binding requires ABI 2.32 even with an older DAG-ML floor.
    let required_minor = required_minor.max(32);
    if major != required_major || minor < required_minor {
        return Err(format!(
            "portable-pipeline-run requires Methods ABI {required_major}.{required_minor}; runtime provides {major}.{minor}"
        ));
    }
    Ok(())
}

/// Sole common owner executor for CLI/native extension and public Rust APIs.
pub fn run(value: &Value, library: &Path) -> Result<Value, String> {
    let request = request(value)?;
    let admission = admit(&request)?;
    let classification = matches!(
        admission.profile.as_str(),
        crate::methods_contracts::PORTABLE_CLASSIFICATION_PROFILE
            | crate::methods_contracts::PORTABLE_FEATURE_CLASSIFICATION_PROFILE
    );
    let feature_graph = matches!(
        admission.profile.as_str(),
        crate::methods_contracts::PORTABLE_FEATURE_PROFILE
            | crate::methods_contracts::PORTABLE_FEATURE_CLASSIFICATION_PROFILE
    );
    let dataset = request.dataset.as_ref().ok_or("run requires dataset")?;
    if feature_graph && classification && dataset.get("schema").is_some() {
        return Err(format!(
            "{} refuses record-backed datasets; train on the record with a native pipeline",
            crate::methods_contracts::PORTABLE_FEATURE_CLASSIFICATION_PROFILE
        ));
    }
    let (record, identity_kind, axis, row_annotations) =
        record(dataset, &request.source_id, classification)?;
    let ids = cohort(&record, classification)?;
    let provider = if classification {
        let package =
            nirs4all_io_core::public_dataset::matrix_dataset_package(&record, &request.source_id)?;
        let provider = crate::DatasetPackageMethodsProvider::for_product_pipeline(
            &package,
            &request.source_id,
            true,
        )?;
        provider.require_complete_targets()?;
        provider
    } else {
        let package =
            nirs4all_io_core::public_dataset::dense_dataset_package(&record, &request.source_id)?;
        crate::DatasetPackageMethodsProvider::new(&package, &request.source_id)?
    };
    let matrices = provider.training_matrices("portable:materialize", &ids)?;
    let sample_ids = ids
        .iter()
        .map(dag::SampleId::new)
        .collect::<dag::Result<Vec<_>>>()
        .map_err(|e| e.to_string())?;
    let runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    require_portable_methods_abi(runtime.abi_version())?;
    // The graph compiles live-resolved train augmentation nodes; the plan,
    // canonical identities and the response keep the declared recipe.
    let mut resolved;
    let executable = if feature_graph {
        resolved = admission.clone();
        resolved.recipe = crate::methods::preflight_methods_feature_graph_for(
            &admission.profile,
            &admission.recipe,
            &admission.candidates,
        )
        .map_err(|e| e.to_string())?;
        &resolved
    } else {
        for params in &admission.candidates {
            let mut selected =
                BTreeMap::from([("pipeline_steps_v1".into(), json!(admission.recipe))]);
            selected.extend(params.clone());
            let steps =
                crate::methods::pipeline_steps_recipe(&selected).map_err(|e| e.to_string())?;
            let terminal = if classification {
                crate::methods::PortableTerminal::Classifier
            } else {
                crate::methods::PortableTerminal::Regressor
            };
            crate::methods::preflight_pipeline_steps_for(&steps, terminal)
                .map_err(|e| e.to_string())?;
        }
        &admission
    };
    let split_kind = admission
        .splitter
        .as_ref()
        .map_or("all", |s| s["type"].as_str().expect("owner splitter type"));
    let (train, test) = if let Some(splitter) = &admission.splitter {
        let method = match split_kind {
            "KennardStone" => "splitters.kennard_stone",
            "SPXY" => "splitters.spxy",
            _ => return Err(format!("unsupported portable splitter {split_kind}")),
        };
        let context = n4m::Context::new().map_err(|e| e.to_string())?;
        let mut params = n4m::roles::Params::new(&context, method).map_err(|e| e.to_string())?;
        params
            .set_double(
                "test_size",
                splitter["params"]["test_size"]
                    .as_f64()
                    .ok_or("invalid owner splitter")?,
            )
            .map_err(|e| e.to_string())?;
        let x = n4m::MatrixRef::row_major(&matrices.x.values, matrices.x.rows, matrices.x.cols)
            .map_err(|e| e.to_string())?;
        let count = splitter["distance_prefix_length"].as_u64().unwrap_or(0) as usize;
        let coordinates =
            crate::methods::split_coordinates(&context, &admission.recipe[..count], x)
                .map_err(|e| e.to_string())?;
        let x = match &coordinates {
            Some(m) if m.rows != matrices.x.rows => {
                return Err(format!(
                    "{split_kind} preprocessing changed the sample count"
                ));
            }
            Some(m) => {
                n4m::MatrixRef::row_major(&m.data, m.rows, m.cols).map_err(|e| e.to_string())?
            }
            None => x,
        };
        let mut inputs = n4m::roles::FitInputs::new(x);
        if split_kind == "SPXY" {
            // Use IO's same ID-ordered calibration rows for X and y. SPXY uses
            // y for design only. DAG still fits on the resulting train IDs.
            let y = &matrices.y;
            inputs = inputs
                .y(n4m::MatrixRef::row_major(&y.values, y.rows, y.cols)
                    .map_err(|e| e.to_string())?);
        }
        let folds = n4m::roles::run_procedure(&context, method, Some(&params), &inputs)
            .map_err(|e| e.to_string())?
            .folds()
            .map_err(|e| e.to_string())?;
        let [fold] = folds.as_slice() else {
            return Err("Methods distance splitter must return exactly one split".into());
        };
        let convert = |indexes: &[i64]| {
            indexes
                .iter()
                .map(|i| {
                    usize::try_from(*i)
                        .ok()
                        .filter(|i| *i < ids.len())
                        .ok_or("Methods distance splitter index outside cohort")
                })
                .collect::<Result<Vec<_>, _>>()
        };
        (convert(&fold.train)?, convert(&fold.test)?)
    } else {
        let all = (0..ids.len()).collect::<Vec<_>>();
        (all.clone(), all)
    };
    let select_ids = |indexes: &[usize]| {
        indexes
            .iter()
            .map(|i| sample_ids[*i].clone())
            .collect::<Vec<_>>()
    };
    let training_ids = select_ids(&train);
    let evaluation_ids = select_ids(&test);
    let fold_set = if admission.splitter.is_some() {
        Some(serde_json::from_value::<dag::FoldSet>(json!({"id":if split_kind == "SPXY" {"portable:spxy"} else {"portable:ks"},"sample_ids":sample_ids,
        "partition_mode":"resampled","sample_groups":{},"folds":[{"fold_id":"portable:holdout","train_sample_ids":training_ids,"validation_sample_ids":evaluation_ids,"metadata":{}}]})).map_err(|e|e.to_string())?)
    } else {
        None
    };
    let envelope = provider.external_envelope();
    let binding:dag::DataBinding=serde_json::from_value(json!({"node_id":"model:portable","input_name":"x","request_id":"io:portable",
        "schema_fingerprint":envelope.schema_fingerprint,"plan_fingerprint":envelope.plan_fingerprint,"relation_fingerprint":envelope.relation_fingerprint,
        "output_representation":provider.provider.envelope().plan.output_representation,"feature_set_id":provider.provider.feature_set_id(),"source_ids":[request.source_id],"require_relations":true,
        "view_policy":{"fit_partition":"fold_train","predict_partition":"fold_validation","include_augmented_train":false,"include_augmented_validation":false,"include_excluded":false,"require_sample_ids":true},"metadata":{}})).map_err(|e|e.to_string())?;
    let registry = if feature_graph {
        crate::methods::methods_estimator_controller_registry(&runtime)
            .map_err(|e| e.to_string())?
    } else {
        registry(classification)?
    };
    let compiled =
        crate::methods_contracts::compile_portable_linear(executable, binding, fold_set, &registry)
            .map_err(|e| e.to_string())?;
    let plan = dag::build_execution_plan(
        "plan:portable",
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )
    .map_err(|e| e.to_string())?;
    let mut controllers = dag::RuntimeControllerRegistry::new();
    if feature_graph {
        crate::methods::register_methods_estimator_controllers(&mut controllers, runtime)
            .map_err(|e| e.to_string())?;
    } else {
        controllers
            .register(Box::new(if classification {
                crate::methods::MethodsNativeRegressionController::pipeline_steps_classifier(
                    runtime,
                )
            } else {
                crate::methods::MethodsNativeRegressionController::pipeline_steps_v1(runtime)
            }))
            .map_err(|e| e.to_string())?;
    }
    let run_id = dag::RunId::new("run:portable").map_err(|e| e.to_string())?;
    let scoped_provider = PortableProvider {
        inner: &provider,
        ordered_ids: sample_ids.clone(),
        row_annotations,
    };
    let mut variants = Vec::new();
    let mut targets = None;
    let metric = if classification { "accuracy" } else { "rmse" };
    let mut unseen = Vec::new();
    let (owner, selected_ordinal) = if admission.splitter.is_some() {
        let bank = execute_holdout(
            &plan,
            feature_graph,
            classification,
            &run_id,
            admission.root_seed,
            &controllers,
            &scoped_provider,
        )?;
        let winner = bank.selected.as_ref().ok_or_else(|| {
            format!(
                "portable candidate chain refused: {}",
                serde_json::to_string(&bank.chain_issues).unwrap_or_default()
            )
        })?;
        for entry in &bank.variants {
            if !entry.eligible {
                return Err("portable chain has an ineligible candidate".into());
            }
            let (pred, truth) = in_order(
                entry
                    .validation_predictions
                    .as_ref()
                    .ok_or("owner prediction missing")?,
                entry
                    .validation_targets
                    .as_ref()
                    .ok_or("owner targets missing")?,
                &evaluation_ids,
            )?;
            targets = Some(truth);
            let score = entry
                .selection_report
                .as_ref()
                .ok_or("owner score missing")?
                .metrics[metric];
            let mut variant = variant_entry(classification, &entry.identity, score, pred);
            if let Some(blocks) = &entry.feature_blocks {
                variant["feature_blocks"] = json!(blocks);
            }
            variants.push(variant);
        }
        if let Some(classes) = &bank.unseen_validation_classes {
            unseen = classes.clone();
        }
        let ordinal = winner.identity.ordinal.clone();
        (
            json!({"profile":bank.profile,"decision":bank.decision,"evidence":bank}),
            ordinal,
        )
    } else {
        let target = dag::NodeId::new("model:portable").map_err(|e| e.to_string())?;
        assert_bank_owner(&plan, &target, feature_graph, classification)?;
        let bank = if feature_graph && classification {
            dag::execute_training_graph_classification_bank(
                &plan,
                &dag::ClassificationBankRequest {
                    schema_version: 1,
                    profile: dag::TRAINING_GRAPH_CLASSIFICATION_BANK_PROFILE.into(),
                    failure_group_dimension: "chain".into(),
                    target_node: target,
                },
                envelope,
                &sample_ids,
                &run_id,
                admission.root_seed,
                &controllers,
                &scoped_provider,
            )
        } else if feature_graph {
            dag::execute_training_graph_bank(
                &plan,
                &dag::TrainingBankRequest {
                    schema_version: 1,
                    profile: dag::TRAINING_GRAPH_BANK_PROFILE.into(),
                    failure_group_dimension: "chain".into(),
                    target_node: target,
                },
                envelope,
                &sample_ids,
                &run_id,
                admission.root_seed,
                &controllers,
                &scoped_provider,
            )
        } else if classification {
            dag::execute_training_bank_v2(
                &plan,
                &dag::ClassificationBankRequest {
                    schema_version: 1,
                    profile: dag::TRAINING_BANK_V2_PROFILE.into(),
                    failure_group_dimension: "chain".into(),
                    target_node: target,
                },
                envelope,
                &sample_ids,
                &run_id,
                admission.root_seed,
                &controllers,
                &scoped_provider,
            )
        } else {
            dag::execute_training_bank(
                &plan,
                &dag::TrainingBankRequest {
                    schema_version: 1,
                    profile: dag::TRAINING_BANK_PROFILE.into(),
                    failure_group_dimension: "chain".into(),
                    target_node: target,
                },
                envelope,
                &sample_ids,
                &run_id,
                admission.root_seed,
                &controllers,
                &scoped_provider,
            )
        }
        .map_err(|e| e.to_string())?;
        for entry in &bank.variants {
            let (pred, truth) = in_order(&entry.predictions, &entry.targets, &evaluation_ids)?;
            targets = Some(truth);
            let mut variant = variant_entry(
                classification,
                &entry.identity,
                entry.report.metrics[metric],
                pred,
            );
            if let Some(blocks) = &entry.feature_blocks {
                variant["feature_blocks"] = json!(blocks);
            }
            variants.push(variant);
        }
        if let Some(classes) = &bank.unseen_validation_classes {
            unseen = classes.clone();
        }
        let ordinal = bank.selected.ordinal.clone();
        // The shared training operation captures REFIT state internally. The
        // graph profile offers evaluation only, so never publishes that package.
        let mut evidence = serde_json::to_value(&bank).map_err(|e| e.to_string())?;
        if feature_graph {
            evidence
                .as_object_mut()
                .expect("training bank evidence")
                .remove("selected_package");
        }
        (
            json!({"profile":bank.profile,"decision":bank.decision,"evidence":evidence}),
            ordinal,
        )
    };
    let selected = variants
        .iter()
        .find(|v| v["ordinal"] == selected_ordinal)
        .ok_or("native winner absent from owner evidence")?
        .clone();
    let mut identities = json!({"kind":identity_kind,"sample_ids":ids,"training_sample_ids":training_ids,"evaluation_sample_ids":evaluation_ids,"axis":axis});
    identities
        .as_object_mut()
        .expect("identity evidence object")
        .extend(scoped_provider.row_annotations);
    let targets = targets.ok_or("native target evidence absent")?;
    let mut result = json!({"schema_version":1,"profile":admission.profile,"owner_profile":admission.owner_profile,"mode":admission.mode,"name":admission.name,
        "rows":matrices.x.rows,"cols":matrices.x.cols,"split":{"kind":split_kind,"trainIndices":train,"testIndices":test},
        "preprocessing":admission.preprocessing,"variants":variants,"selected":selected,"targets":targets,"evaluation":admission.evaluation,
        "identities":identities,"owner":owner});
    if let Some(splitter) = &admission.splitter {
        result["splitter"] = splitter.clone();
    }
    if classification {
        // Projection of the owner evidence: the selected classifier's fitted
        // domain against all evaluated rows (validation fold, or all rows).
        let object = result.as_object_mut().expect("owner result object");
        object.insert("targets".into(), json!(class_ids(&targets)));
        object.insert("unseen_validation_classes".into(), json!(unseen));
    }
    Ok(result)
}

#[cfg(not(target_arch = "wasm32"))]
fn compact_splitter(value: &Value) -> crate::PortableSplitter {
    crate::PortableSplitter {
        kind: value["type"].as_str().expect("owner splitter type").into(),
        test_size: value["params"]["test_size"]
            .as_f64()
            .expect("owner checked size"),
        distance_prefix_length: value["distance_prefix_length"].as_u64().unwrap_or(0) as usize,
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn legacy_result(value: &Value) -> Result<crate::PortablePipelineResult, String> {
    let variant = |v: &Value| -> Result<crate::PortableVariant, String> {
        Ok(crate::PortableVariant {
            n_components: v["n_components"]
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or("Rust portable PLS surface requires components")?,
            rmse: v["rmse"].as_f64().ok_or("missing native RMSE")?,
            predictions: serde_json::from_value(v["predictions"].clone())
                .map_err(|e| e.to_string())?,
        })
    };
    Ok(crate::PortablePipelineResult {
        name: value["name"].as_str().unwrap_or("pipeline").into(),
        rows: value["rows"].as_u64().ok_or("missing rows")? as usize,
        cols: value["cols"].as_u64().ok_or("missing cols")? as usize,
        splitter: value.get("splitter").map(compact_splitter),
        split: crate::PortableSplitResult {
            kind: value["split"]["kind"]
                .as_str()
                .ok_or("missing split")?
                .into(),
            train_indices: serde_json::from_value(value["split"]["trainIndices"].clone())
                .map_err(|e| e.to_string())?,
            test_indices: serde_json::from_value(value["split"]["testIndices"].clone())
                .map_err(|e| e.to_string())?,
        },
        preprocessing: value["preprocessing"]
            .as_array()
            .ok_or("missing preprocessing")?
            .iter()
            .map(|v| crate::PortablePreprocessingResult {
                kind: v["type"].as_str().unwrap_or("").into(),
                params: legacy_preprocessing_params(v),
            })
            .collect(),
        variants: value["variants"]
            .as_array()
            .ok_or("missing variants")?
            .iter()
            .map(variant)
            .collect::<Result<_, _>>()?,
        selected: variant(&value["selected"])?,
        targets: serde_json::from_value(value["targets"].clone()).map_err(|e| e.to_string())?,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn legacy_preprocessing_params(value: &Value) -> Vec<f64> {
    let p = &value["params"];
    if value["type"] == "SavitzkyGolay" {
        let modes = ["mirror", "constant", "nearest", "wrap", "interp"];
        vec![
            p["window_length"].as_f64().unwrap_or(0.0),
            p["polyorder"].as_f64().unwrap_or(0.0),
            p["deriv"].as_f64().unwrap_or(0.0),
            modes
                .iter()
                .position(|s| Some(*s) == p["mode"].as_str())
                .unwrap_or(4) as f64,
            p["cval"].as_f64().unwrap_or(0.0),
        ]
    } else {
        Vec::new()
    }
}

// A Value alone cannot distinguish competing split parameters or dataset
// fields. Check the original JSON once at the native transport boundary.
pub(crate) fn check_json_keys(input: &str) -> Result<(), String> {
    crate::archive_codec::scan_json_structure_charged(input.as_bytes(), usize::MAX, &mut |_| true)
        .map_err(|error| {
            error
                .to_string()
                .replacen("manifest", "portable document", 1)
        })
}

/// The source of a recipe, before a run resolves its operators.
pub fn decode_definition(input: &str) -> Result<Value, String> {
    match serde_json::from_str(input) {
        Ok(value) => {
            check_json_keys(input)?;
            Ok(value)
        }
        Err(_) => serde_yaml::from_str::<serde_yaml::Value>(input)
            .map_err(|e| e.to_string())
            .and_then(|mut v| {
                v.apply_merge().map_err(|e| e.to_string())?;
                serde_json::to_value(v).map_err(|e| e.to_string())
            }),
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn admission_plan(
    admission: crate::methods_contracts::PortableLinearAdmission,
) -> Result<crate::ExecutionPlan, String> {
    if admission.recipe.last().and_then(|s| s["methodId"].as_str())
        != Some("models.pls.pls_regression")
    {
        return Err("compact Rust portable plan requires PLS; generic regression uses portable-pipeline-run".into());
    }
    let mut preprocessing = Vec::new();
    for step in &admission.preprocessing {
        match step["type"].as_str() {
            Some("StandardNormalVariate")=>preprocessing.push(crate::PortablePreprocessing::StandardNormalVariate),
            Some("SavitzkyGolay")=>{
                let p=&step["params"];let modes=["mirror","constant","nearest","wrap","interp"];
                preprocessing.push(crate::PortablePreprocessing::SavitzkyGolay(crate::SavitzkyGolayParams {
                    window_length:p["window_length"].as_i64().ok_or("owner SG window missing")? as i32,
                    polyorder:p["polyorder"].as_i64().ok_or("owner SG degree missing")? as i32,
                    deriv:p["deriv"].as_i64().ok_or("owner SG derivative missing")? as i32,
                    mode:modes.iter().position(|m|Some(*m)==p["mode"].as_str()).ok_or("owner SG mode missing")? as i32,
                    cval:p["cval"].as_f64().ok_or("owner SG cval missing")?,
                }));
            },
            _=>return Err("compact Rust portable plan admits SNV/SG; generic regression uses portable-pipeline-run".into()),
        }
    }
    Ok(crate::ExecutionPlan {
        splitter: admission.splitter.as_ref().map(compact_splitter),
        preprocessing,
        n_components: admission.n_components.clone(),
        owner_admission: admission,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bank_plan(classification: bool) -> (dag::ExecutionPlan, dag::NodeId) {
        let model = if classification {
            "n4m.SparsePLSDA"
        } else {
            "n4m.PLS"
        };
        let admission = crate::methods_contracts::admit_portable_pipeline(&json!({"pipeline":[
          {"model":{"class":model},"param":"n_components","_range_":[1,3,1]}]}))
        .unwrap();
        let registry = registry(classification).unwrap();
        let hash = "0".repeat(64);
        let binding=serde_json::from_value(json!({"node_id":"model:portable","input_name":"x","request_id":"test:opaque",
           "schema_fingerprint":hash,"plan_fingerprint":hash,"relation_fingerprint":hash,"output_representation":"tabular_numeric","source_ids":["x"],"require_relations":true})).unwrap();
        let compiled =
            crate::methods_contracts::compile_portable_linear(&admission, binding, None, &registry)
                .unwrap();
        let plan = dag::build_execution_plan(
            "plan:bank.test",
            compiled.graph,
            compiled.campaign_template,
            &registry,
        )
        .unwrap();
        (plan, dag::NodeId::new("model:portable").unwrap())
    }

    #[test]
    fn regression_bank_refuses_classifier_controller() {
        let (plan, _) = bank_plan(true);
        struct NoFit;
        impl dag::RuntimeDataProvider for NoFit {
            fn materialize(
                &self,
                _: &dag::DataMaterializationRequest,
            ) -> dag::Result<dag::HandleRef> {
                panic!("owner mismatch must precede data access")
            }
            fn make_view(&self, _: &dag::DataViewRequest) -> dag::Result<dag::HandleRef> {
                panic!("owner mismatch must precede fitting")
            }
        }
        assert!(execute_holdout(
            &plan,
            false,
            false,
            &dag::RunId::new("run:guard").unwrap(),
            None,
            &dag::RuntimeControllerRegistry::new(),
            &NoFit
        )
        .unwrap_err()
        .contains("controller version 1.1.0"));
    }

    #[test]
    fn v2_and_v1_require_distinct_controllers() {
        for classification in [false, true] {
            let (mut plan, target) = bank_plan(classification);
            assert_bank_owner(&plan, &target, false, classification).unwrap();
            let expected = if classification {
                "holdout bank requires the pipeline_steps_v1 controller version 1.1.0"
            } else {
                "classification bank requires the pipeline_steps_classifier controller version 1.0.0"
            };
            assert_eq!(
                assert_bank_owner(&plan, &target, false, !classification).unwrap_err(),
                expected
            );
            let mut impostor = plan.clone();
            impostor.node_plans.get_mut(&target).unwrap().controller_id =
                dag::ControllerId::new("controller:other").unwrap();
            assert!(assert_bank_owner(&impostor, &target, false, classification).is_err());
            plan.graph_plan
                .graph
                .nodes
                .iter_mut()
                .find(|n| n.id == target)
                .unwrap()
                .operator = Some(json!({"type":"Other"}));
            assert_eq!(
                assert_bank_owner(&plan, &target, false, classification).unwrap_err(),
                "holdout bank target requires N4mRolePipeline"
            );
        }
    }

    #[test]
    fn graph_bank_requires_the_terminal_role_and_abi_version() {
        for classification in [false, true] {
            let (mut plan, target) = bank_plan(classification);
            let role = if classification {
                dag::EstimatorRole::Classifier
            } else {
                dag::EstimatorRole::Regressor
            };
            let node = plan.node_plans.get_mut(&target).unwrap();
            node.controller_id =
                dag::ControllerId::new(crate::methods_contracts::n4m_controller_id(role).unwrap())
                    .unwrap();
            assert!(assert_bank_owner(&plan, &target, true, classification).is_err());
            plan.node_plans.get_mut(&target).unwrap().controller_version = "n4m-abi-2.29".into();
            assert_bank_owner(&plan, &target, true, classification).unwrap();
            assert!(assert_bank_owner(&plan, &target, true, !classification).is_err());
        }
    }
    #[test]
    fn portable_methods_abi_floor_refuses_231_and_accepts_232() {
        assert_eq!(
            require_portable_methods_abi((2, 20)).unwrap_err(),
            "portable-pipeline-run requires Methods ABI 2.32; runtime provides 2.20"
        );
        assert!(require_portable_methods_abi((2, 31)).is_err());
        assert_eq!(require_portable_methods_abi((2, 32)), Ok(()));
    }
    #[test]
    fn plan_needs_no_dataset_library_or_execution() {
        let result=plan(&json!({"schema_version":1,"definition":[{"model":{"class":"n4m.PLS","params":{"scale":false}}}]})).unwrap();
        assert_eq!(result["mode"], "training");
        assert_eq!(result["recipe"][0]["params"]["scale_x"], false);
        assert!(plan(&json!({"schema_version":1,"definition":[],"dataset":{}})).is_err());
    }
    #[test]
    fn portable_refusals_precede_dataset_and_library_access() {
        for (definition, reason) in [
            (
                json!([{"class":"sklearn.ensemble.RandomForestRegressor"}]),
                "sklearn.ensemble.RandomForestRegressor",
            ),
            (
                json!({"pipeline":[{"class":"n4m.SNV","params":{"unsupported_control":true}},
                {"model":{"class":"n4m.PLS"}}]}),
                "params.unsupported_control",
            ),
        ] {
            let mut request = json!({"schema_version":1,"definition":definition});
            let error = plan(&request).unwrap_err();
            assert!(error.contains(reason), "{error}");
            request["dataset"] = json!({});
            assert_eq!(run(&request, Path::new("missing")).unwrap_err(), error);
        }
    }

    #[test]
    fn portable_plan_keeps_scaling_controls_and_component_ranges() {
        let mut recipes = std::collections::BTreeSet::new();
        for with_std in [true, false] {
            for scale in [true, false] {
                let request = json!({"schema_version":1,"definition":{"pipeline":[
                    {"class":"nirs4all.operators.transforms.SNV","params":{"with_std":with_std}},
                    {"model":{"class":"sklearn.cross_decomposition.PLSRegression","params":{"n_components":2,"scale":scale}}}
                ]}});
                let result = plan(&request).unwrap();
                assert_eq!(result["mode"], "training");
                let recipe = &result["recipe"];
                assert_eq!(recipe[0]["params"]["with_std"], with_std);
                let model = &recipe[1]["params"];
                assert_eq!(model["scale_x"], scale);
                assert_eq!(model["scale_y"], scale);
                assert_eq!(model["solver"], "simpls");
                assert!(recipes.insert(recipe.to_string()));
            }
        }
        let request = json!({"schema_version":1,"definition":{"pipeline":[
            {"class":"n4m.SNV","params":{"with_std":false,"ddof":3}},
            {"model":{"class":"sklearn.cross_decomposition.PLSRegression","params":{"n_components":5,"scale":false}},
             "param":"n_components","_range_":[1,3,1]}
        ]}});
        let result = plan(&request).unwrap();
        assert_eq!(result["nComponents"], json!([1, 2, 3]));
        assert_eq!(result["recipe"][0]["params"]["ddof"], 3);
        assert_eq!(result["recipe"][0]["params"]["with_std"], false);
        for key in ["scale_x", "scale_y"] {
            assert_eq!(result["recipe"][1]["params"][key], false);
        }
    }

    #[test]
    fn portable_run_evaluates_every_training_row_without_a_splitter() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let oracle: Value = serde_json::from_str(include_str!(
            "../tests/parity/expected/portable_python_oracle.json"
        ))
        .unwrap();
        let data = &oracle["dataset"];
        let rows = data["rows"].as_u64().unwrap();
        for (snv, params, components) in [
            (
                json!({"with_std":false,"ddof":3}),
                json!({"n_components":2}),
                json!([2]),
            ),
            (
                json!({}),
                json!({"n_components":5,"scale":false}),
                json!([1, 2, 3]),
            ),
        ] {
            let mut model = json!({"model":{"class":"sklearn.cross_decomposition.PLSRegression","params":params}});
            if components.as_array().unwrap().len() > 1 {
                model["param"] = json!("n_components");
                model["_range_"] = json!([1, 3, 1]);
            }
            let mut request = json!({"schema_version":1,"definition":{"pipeline":[{"class":"n4m.SNV","params":snv},model]}});
            let plan = plan(&request).unwrap();
            request["dataset"] =
                json!({"X":data["X"],"y":data["y"],"rows":rows,"cols":data["cols"]});
            let answer = run(&request, Path::new(&library)).unwrap();
            assert_eq!(plan["nComponents"], components);
            assert_eq!(answer["preprocessing"], plan["preprocessing"]);
            let variants = answer["variants"].as_array().unwrap();
            assert_eq!(
                variants
                    .iter()
                    .map(|v| v["n_components"].clone())
                    .collect::<Vec<_>>(),
                *components.as_array().unwrap()
            );
            assert_eq!(
                answer["evaluation"],
                json!({"scope":"training","independent_test":false})
            );
            assert_eq!(answer["targets"], data["y"]);
            for key in ["trainIndices", "testIndices"] {
                assert_eq!(answer["split"][key], json!((0..rows).collect::<Vec<_>>()));
            }
            assert!(variants.contains(&answer["selected"]));
            assert!(answer["owner"]["decision"]
                .as_object()
                .is_some_and(|s| !s.is_empty()));
        }
    }

    #[test]
    fn split_geometry_has_a_single_calibration_view() {
        for (alias, expected) in [
            ("n4m.KennardStone", "KennardStone"),
            ("n4m:splitters.kennard_stone", "KennardStone"),
            ("n4m.SPXY", "SPXY"),
            ("splitters.spxy", "SPXY"),
            ("n4m:splitters.spxy", "SPXY"),
        ] {
            let splitter = json!({"class":alias});
            let scale = json!({"class":"n4m:preprocessing.scaling.standard_scale"});
            let model = json!({"model":{"class":"n4m.PLS"}});
            let branch =
                json!({"branch":{"one":[{"class":"n4m.SNV"}],"two":[{"class":"n4m.MSC"}]}});
            let merge = json!({"merge":"features"});
            let inspect = |steps: Value| plan(&json!({"schema_version":1,"definition":steps}));
            let graph = inspect(json!([scale, splitter, branch, merge, model])).unwrap();
            assert_eq!(graph["splitter"]["type"], expected);
            if expected == "SPXY" {
                let classifier = json!({"model":{"class":"n4m.SparsePLSDA"}});
                assert!(inspect(json!([splitter, classifier]))
                    .unwrap_err()
                    .contains("one continuous regression target"));
                assert!(
                    inspect(json!([splitter, {"class":"n4m.KennardStone"}, model]))
                        .unwrap_err()
                        .contains("one optional splitter")
                );
            }
            assert_eq!(graph["splitter"]["distance_prefix_length"], 1);
            assert!(inspect(json!([scale, branch, merge, splitter, model]))
                .unwrap_err()
                .contains("must precede branches"));
            let selector =
                json!({"class":"selection.spa","params":{"preset":"auswahl_0_9","top_k":2}});
            assert!(inspect(json!([selector, splitter, model]))
                .unwrap_err()
                .contains("only X preprocessing"));

            let (mut data, ..) = record(
                &json!({"X":[[1.,2.],[3.,5.],[4.,6.]],"y":[1.,2.,3.]}),
                "spectra",
                false,
            )
            .unwrap();
            data["dataset"]["partitions"]["values"][2] = json!("test");
            let request =
                json!({"schema_version":1,"definition":[scale,splitter,model],"dataset":data});
            assert_eq!(
                run(&request, Path::new("/no/native/library")).unwrap_err(),
                "portable profile refuses non-train partitions"
            );
        }
    }
    #[test]
    fn feature_graph_explicit_profile_is_admitted_without_fit_and_stays_strict() {
        let request = json!({
            "schema_version": 1,
            "profile": crate::methods_contracts::PORTABLE_FEATURE_PROFILE,
            "definition": [
                {"branch": [
                    {"name": "z_msc", "steps": [{"class": "n4m.MSC"}]},
                    {"name": "a_snv", "steps": [{"class": "n4m.SNV"}]}
                ]},
                {"merge": "features"},
                {"model": {"class": "n4m.PLS", "params": {"n_components": 1}}}
            ]
        });
        let explicit = plan(&request).unwrap();
        assert_eq!(
            explicit["profile"],
            crate::methods_contracts::PORTABLE_FEATURE_PROFILE
        );
        assert_eq!(explicit["owner_profile"], "feature_graph.v1");
        let mut implicit = request.clone();
        implicit.as_object_mut().unwrap().remove("profile");
        assert_eq!(explicit, plan(&implicit).unwrap());
        for profile in [
            crate::methods_contracts::PORTABLE_LINEAR_PROFILE,
            crate::methods_contracts::PORTABLE_CLASSIFICATION_PROFILE,
        ] {
            let mut conflicting = request.clone();
            conflicting["profile"] = json!(profile);
            let error = plan(&conflicting).unwrap_err();
            assert!(error.contains("disagrees with the definition"), "{error}");
        }
        for (key, value, expected) in [
            (
                "schema_version",
                json!(2),
                "unsupported portable request schema/profile",
            ),
            (
                "profile",
                json!("portable_feature_regression.v99"),
                "unsupported portable request schema/profile",
            ),
            ("schema", json!("unknown"), "unknown field"),
            ("unexpected", json!(true), "unknown field"),
        ] {
            let mut invalid = request.clone();
            invalid[key] = value;
            let error = plan(&invalid).unwrap_err();
            assert!(error.contains(expected), "{error}");
        }
    }
    #[test]
    fn feature_classification_explicit_profile_is_admitted_without_fit_and_stays_strict() {
        for prefix in [
            json!([
            {"branch":{"z_msc":[{"class":"n4m.MSC"}],"a_snv":[{"class":"n4m.SNV"}]}},
            {"merge":"features"}]),
            json!([
                {"train_augmentation":{"class":"n4m.NativeXAugmentation",
                    "params":{"kind":"gaussian_noise","values":[0.02],"seed":7}}}
            ]),
        ] {
            let mut definition = prefix.as_array().unwrap().clone();
            definition
                .push(json!({"model":{"class":"n4m.SparsePLSDA","params":{"n_components":2}}}));
            let request = json!({"schema_version":1,"profile":crate::methods_contracts::PORTABLE_FEATURE_CLASSIFICATION_PROFILE,"definition":definition});
            let explicit = plan(&request).unwrap();
            assert_eq!(
                explicit["profile"],
                crate::methods_contracts::PORTABLE_FEATURE_CLASSIFICATION_PROFILE
            );
            assert_eq!(explicit["owner_profile"], "feature_graph.v1");
            let mut implicit = request.clone();
            implicit.as_object_mut().unwrap().remove("profile");
            assert_eq!(explicit, plan(&implicit).unwrap());
            for profile in [
                crate::methods_contracts::PORTABLE_FEATURE_PROFILE,
                crate::methods_contracts::PORTABLE_CLASSIFICATION_PROFILE,
                crate::methods_contracts::PORTABLE_LINEAR_PROFILE,
            ] {
                let mut conflicting = request.clone();
                conflicting["profile"] = json!(profile);
                assert!(plan(&conflicting)
                    .unwrap_err()
                    .contains("disagrees with the definition"));
            }
            for (key, value, expected) in [
                (
                    "schema_version",
                    json!(2),
                    "unsupported portable request schema/profile",
                ),
                (
                    "profile",
                    json!("portable_feature_classification.v99"),
                    "unsupported portable request schema/profile",
                ),
                ("unexpected", json!(true), "unknown field"),
            ] {
                let mut invalid = request.clone();
                invalid[key] = value;
                assert!(plan(&invalid).unwrap_err().contains(expected));
            }
        }
    }

    #[test]
    fn dense_row_evidence_keeps_opaque_objects_lists_and_input_order() {
        let input = json!({"X":[[1.0,2.0],[3.0,4.0]],"y":[1.0,2.0],"sample_ids":["z","a"],
            "metadata":[{"groups":["opaque"],"nested":[[],{}]},[]],
            "provenance":[{},["source",{"rows":[2,1],"optional":null}]]});
        let (normalized, kind, _, annotations) = record(&input, "spectra", false).unwrap();
        assert_eq!(kind, "declared");
        assert_eq!(cohort(&normalized, false).unwrap(), vec!["z", "a"]);
        assert!(normalized["dataset"]["groups"].is_null());
        assert_eq!(annotations["metadata"], input["metadata"]);
        assert_eq!(annotations["provenance"], input["provenance"]);
        let mut column = input;
        column["y"] = json!([[1.0], [2.0]]);
        assert_eq!(record(&column, "spectra", false).unwrap().0, normalized);
        let (_, _, _, absent) = record(&json!({"X":[[1.0]],"y":[1.0]}), "spectra", false).unwrap();
        assert!(absent.is_empty());
    }
    #[test]
    fn malformed_dense_row_evidence_is_refused_before_native_load() {
        for key in ["metadata", "provenance"] {
            for (cells, expected) in [
                (json!([{}]), format!("dataset.{key}: row count")),
                (Value::Null, format!("dataset.{key}: row-aligned array")),
                (
                    json!([{}, null]),
                    format!("dataset.{key}[1]: opaque object or list"),
                ),
            ] {
                let mut dataset = json!({"X":[[1.0],[2.0]],"y":[1.0,2.0]});
                dataset[key] = cells;
                let error = run(&json!({"schema_version":1,"definition":[{"model":{"class":"n4m.PLS"}}],"dataset":dataset}), Path::new("/missing/native/library")).unwrap_err();
                assert!(error.contains(&expected), "{error}");
            }
        }
    }
    #[test]
    fn augmentation_and_fit_input_plans_are_pure_graph_plans_with_declared_entries() {
        let augmentation = json!({"train_augmentation":{"class":"n4m.NativeXAugmentation",
            "params":{"kind":"band_perturb","values":[2.0, 3, 6, 0.9, 1.1, -0.01, 0.01],"seed":42.0}}});
        let result = plan(
            &json!({"schema_version":1,"definition":[{"class":"n4m.KennardStone"},
            augmentation,{"class":"n4m.SNV"},
            {"model":{"class":"n4m.PLS"},"param":"n_components","_range_":[1,3,1]}]}),
        )
        .unwrap();
        assert_eq!(
            result["profile"],
            crate::methods_contracts::PORTABLE_FEATURE_PROFILE
        );
        assert_eq!(result["owner_profile"], "feature_graph.v1");
        assert_eq!(result["mode"], "single_holdout");
        // Unresolved and complete: no method id, names or library lookup.
        assert_eq!(
            result["recipe"][0],
            json!({"train_augmentation":{"class":"n4m.NativeXAugmentation",
            "params":{"kind":"band_perturb","values":[2.0, 3, 6, 0.9, 1.1, -0.01, 0.01],"seed":42}}})
        );
        assert_eq!(result["preprocessing"][0], result["recipe"][0]);
        assert_eq!(result["candidates"].as_array().unwrap().len(), 3);
        let mbpls = plan(&json!({"schema_version":1,"definition":[{"class":"n4m.SNV"},
            {"model":{"class":"n4m.MBPLS","params":{"block_sizes":[10, 18]}},"param":"n_components","_range_":[1,2,1]}]}))
        .unwrap();
        assert_eq!(
            mbpls["profile"],
            crate::methods_contracts::PORTABLE_FEATURE_PROFILE
        );
        assert_eq!(mbpls["mode"], "training");
        assert_eq!(
            mbpls["recipe"][1]["params"]["fit_inputs_v1"],
            json!({"blocks":[10, 18]})
        );
        assert_eq!(
            mbpls["candidates"],
            json!([{"n_components":1,"fit_inputs_v1":{"blocks":[10, 18]}},
                {"n_components":2,"fit_inputs_v1":{"blocks":[10, 18]}}])
        );
        // The remaining unsupported combination is refused before native load.
        let (definition, expected) = (
            json!([augmentation, {"branch":[[{"class":"n4m.SNV"}],[{"class":"n4m.MSC"}]]},
                    {"merge":"features"}, {"model":{"class":"n4m.PLS"}}]),
            "train augmentation + feature_branch",
        );
        let error = run(
            &json!({"schema_version":1,"definition":definition,"dataset":{"X":[[1.0],[2.0]],"y":[1.0,2.0]}}),
            Path::new("/missing/native/library"),
        )
        .unwrap_err();
        assert!(error.contains(expected), "{expected}: {error}");
    }
    #[test]
    fn sparse_pls_da_plan_derives_classification_and_checks_declared_profiles() {
        let definition = json!([{"class":"n4m.KennardStone"},
            {"model":{"class":"n4m.SparsePLSDA","params":{"sparsity_lambda":0.2}},"param":"n_components","_range_":[1,2,1]}]);
        let result = plan(&json!({"schema_version":1,"definition":definition})).unwrap();
        assert_eq!(
            result["profile"],
            crate::methods_contracts::PORTABLE_CLASSIFICATION_PROFILE
        );
        assert_eq!(result["mode"], "single_holdout");
        assert_eq!(
            result["recipe"][0]["methodId"],
            "models.sparse.sparse_pls_da"
        );
        assert_eq!(
            result["candidates"],
            json!([{"n_components":1,"sparsity_lambda":0.2},{"n_components":2,"sparsity_lambda":0.2}])
        );
        assert_eq!(
            result["evaluation"],
            json!({"scope":"selection_validation","independent_test":false})
        );
        let explicit = plan(&json!({"schema_version":1,"definition":definition,
            "profile":crate::methods_contracts::PORTABLE_CLASSIFICATION_PROFILE}))
        .unwrap();
        assert_eq!(explicit, result);
        let error = plan(&json!({"schema_version":1,"definition":definition,
            "profile":crate::methods_contracts::PORTABLE_LINEAR_PROFILE}))
        .unwrap_err();
        assert!(error.contains("disagrees with the definition"), "{error}");
        let regression = json!([{"model":{"class":"n4m.PLS"}}]);
        assert!(plan(&json!({"schema_version":1,"definition":regression,
            "profile":crate::methods_contracts::PORTABLE_CLASSIFICATION_PROFILE}))
        .is_err());
    }
    #[test]
    fn classification_ids_and_records_are_refused_before_native_load() {
        let definition = json!([{"model":{"class":"n4m.SparsePLSDA"}}]);
        for (y, expected) in [
            (
                json!([0, 1.5]),
                "dataset.y[1]: nonnegative integer class id required",
            ),
            (
                json!([0, -1]),
                "dataset.y[1]: nonnegative integer class id required",
            ),
            (
                json!([[0], ["a"]]),
                "dataset.y[1]: nonnegative integer class id required",
            ),
        ] {
            let error = run(
                &json!({"schema_version":1,"definition":definition,"dataset":{"X":[[1.0,2.0],[3.0,4.0]],"y":y}}),
                Path::new("/missing/native/library"),
            )
            .unwrap_err();
            assert!(error.contains(expected), "{error}");
        }
        let error = run(
            &json!({"schema_version":1,"definition":definition,"dataset":{"schema":"nirs4all.dataset.v1"}}),
            Path::new("/missing/native/library"),
        )
        .unwrap_err();
        assert!(error.contains("refuses record-backed datasets"), "{error}");
    }
    #[test]
    fn dense_classification_record_is_an_exact_int64_classification_package() {
        let input = json!({"X":[[1.0,2.0],[3.0,4.0],[5.0,7.0]],"y":[[2],[0],[2]],"sample_ids":["c","a","b"]});
        let (normalized, kind, _, _) = record(&input, "spectra", true).unwrap();
        assert_eq!(kind, "declared");
        assert_eq!(normalized["dataset"]["task_type"], "classification");
        assert_eq!(normalized["dataset"]["y"]["dtype"], "int64");
        assert_eq!(normalized["dataset"]["y"]["values"], json!([2, 0, 2]));
        assert_eq!(cohort(&normalized, true).unwrap(), vec!["c", "a", "b"]);
        assert!(
            cohort(&normalized, false).is_err(),
            "never a regression target"
        );
        let package =
            nirs4all_io_core::public_dataset::matrix_dataset_package(&normalized, "spectra")
                .unwrap();
        let provider =
            crate::DatasetPackageMethodsProvider::for_product_pipeline(&package, "spectra", true)
                .unwrap();
        provider.require_complete_targets().unwrap();
        assert!(crate::DatasetPackageMethodsProvider::new(&package, "spectra").is_err());
    }
}
