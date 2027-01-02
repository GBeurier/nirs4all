//! A model of a DAG-ML recipe outside its run: what its file holds, its training on new
//! rows, and its answer in the shape of `predict`.
use super::*;
use crate::conformal_rows::RowIdentity;
#[cfg(not(target_arch = "wasm32"))]
use crate::methods_library::read_methods_library_identity;
use crate::pipeline_workflow::class_names;
use crate::pipeline_workflow::dsl_cut_target::{CUT_POINTS, CUT_TARGETS};
use crate::pipeline_workflow::dsl_sources::{
    names_of_new_rows, several_repetitions, sources_of_rows, with_unread,
};
use crate::pipeline_workflow::pipeline_steps::{asked_step, StoredSteps};
use dag_ml_core::{GraphSpec, NodeId, NodeKind, NodeSpec, StateBytes};
use serde_json::{json, Value};

/// What the file of a model holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelFile {
    /// A refit of a run with folds, its scores and its recipe. See [`recipe_record`].
    Run,
    /// One fit without folds and scores, such as a transfer. Its archive is all that it has.
    Fit,
}

impl ModelFile {
    /// `None` when another part of the ecosystem wrote the file.
    pub fn of(manifest: &N4aManifest) -> Option<Self> {
        let recipe = |member: &N4aMember| member.path == RECIPE_MEMBER;
        let fit = |artifact: &N4aArtifact| artifact.kind == ArtifactKind::FullRefit;
        let ours = manifest.members.iter().any(recipe);
        let fitted_once = manifest.artifacts.iter().any(fit);
        ours.then_some(if fitted_once { Self::Fit } else { Self::Run })
    }

    /// The kind of model to load, with the file name when the caller has one.
    pub fn kind(
        manifest: &N4aManifest,
        file: impl std::fmt::Display,
    ) -> Result<&'static str, N4aError> {
        Self::of(manifest).map(Self::name).ok_or_else(|| {
            let results = |artifact: &N4aArtifact| artifact.id == "results";
            let reason = if manifest.artifacts.iter().any(results) {
                format!("{file} holds results and no fitted model: export it again with the part `model`.")
            } else if manifest.required_features.iter().any(|name| name == "nirs4all-web-host@1") {
                format!("{file} was saved by nirs4all Web and opens only there.")
            } else {
                format!("{file} is not a model file of this version of nirs4all. Train again or predict with the version that wrote it.")
            };
            N4aError::Request(reason)
        })
    }

    /// A fit stays in its archive. A run gives its record to the host.
    pub(crate) fn load(
        file: &impl N4aMemberBytes,
        name: impl std::fmt::Display,
    ) -> ActionResult<Value> {
        match Self::kind(file.metadata().manifest(), name)? {
            "fit" => Ok(json!({"kind":"fit"})),
            _ => recipe_record(file),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Fit => "fit",
        }
    }
}

/// The model to train again.
pub enum ModelSource<'a> {
    /// The record of a run.
    Run(&'a Value),
    Archive(&'a OwnedN4a),
}

/// Train `model` on the rows of `record`, the JSON of a dataset: [`RetrainMode::Transfer`]
/// keeps its fitted steps and fits its last model, or a new one, once on all the rows.
/// `random_state` is the seed of a full training, in place of the one of the recipe.
pub fn retrain_model(
    model: ModelSource<'_>,
    record: &[u8],
    mode: RetrainMode,
    random_state: Option<u64>,
    library: &Path,
    run_id: &str,
) -> ActionResult<NativeRetrained> {
    let budget = N4aMemoryBudget::host_allocator();
    let made;
    let container = match model {
        ModelSource::Archive(container) => container,
        ModelSource::Run(run) => {
            made = recipe_archive(run, budget)?;
            &made
        }
    };
    let request = NativeRetrainRequest {
        mode,
        random_state,
        record,
        runtime: NativeRuntime {
            library,
            expected_sha256: &library_sha256(library)?,
        },
        run_id,
        container_id: &format!("archive:{run_id}"),
        memory_budget: budget,
    };
    retrain_n4a_native(container, request)
}

/// [`retrain_model`] from a request with `dataset`, `mode`, `new_model`, `random_state` and,
/// without an archive, `model`.
pub fn retrain_request(
    archive: Option<&OwnedN4a>,
    request: &Value,
    library: &Path,
    run_id: &str,
) -> ActionResult<NativeRetrained> {
    let refused = |text: &str| NativeActionError::Record(text.into());
    let source = match (archive, request.get("model")) {
        (Some(archive), None) => ModelSource::Archive(archive),
        (None, Some(run)) => ModelSource::Run(run),
        _ => {
            let text = "give the model as an archive or in the request, and not both";
            return Err(refused(text));
        }
    };
    let new_model = request.get("new_model").filter(|model| !model.is_null());
    let new_model = new_model.map(Value::to_string);
    let mode = request["mode"].as_str();
    let mode = mode.ok_or_else(|| refused("mode must be full or transfer"))?;
    let budget = N4aMemoryBudget::host_allocator();
    let mode = RetrainMode::parse(mode, new_model.as_deref(), budget)?;
    let rows = serde_json::to_vec(&request["dataset"]).map_err(FacetRefusal::from)?;
    let seed = request.get("random_state").filter(|seed| !seed.is_null());
    let seed = seed.map(|seed| {
        let whole = seed.as_u64();
        whole.ok_or_else(|| refused("`random_state` is a whole number from 0"))
    });
    let seed = seed.transpose()?;
    retrain_model(source, &rows, mode, seed, library, run_id)
}

/// The program and a page take the same fields for a model.
pub(crate) fn model_fields(command: &str, input: &Value) -> Result<(), String> {
    let allowed: &[&str] = match command {
        "model" => &["model", "row"],
        "predict" => &["model", "dataset", "x", "sample_ids", "metadata", "predictor"],
        "transform" => &["model", "dataset", "x", "sample_ids", "metadata", "step"],
        "retrain" => &["model", "dataset", "mode", "new_model", "random_state"],
        _ => return Ok(()),
    };
    let fields = input.as_object().ok_or("the input is not an object")?;
    if let Some(name) = fields.keys().find(|name| !allowed.contains(&name.as_str())) {
        return Err(format!("the input of {command} has no `{name}`"));
    }
    Ok(())
}

/// Whether the bytes of a model are those of an `.onnx`, which starts with its version, and not of
/// a `.n4a`.
#[cfg(not(target_arch = "wasm32"))]
pub fn is_external_model(bytes: &[u8]) -> bool {
    bytes.first() == Some(&8)
}

/// Predict new rows with the bytes of an `.onnx` alone. The answer has the fields of
/// [`predict_rows`]; a classifier answers its own classes.
#[cfg(not(target_arch = "wasm32"))]
pub fn predict_external(model: Vec<u8>, rows: &Value) -> Result<Value, String> {
    use crate::methods::file_host::ModelBytes;
    use crate::pipeline_workflow::dsl_sources::read_matrix;
    let (x, ids) = match rows.get("dataset") {
        Some(record) => {
            let dataset = &record["dataset"];
            let sources = dataset["sources"].as_array().map(Vec::as_slice);
            let Some([source]) = sources else {
                return Err(
                    "an external model reads one table: give a dataset of one source".into(),
                );
            };
            (
                read_matrix(&source["array"]["values"])?,
                source["sample_ids"].clone(),
            )
        }
        None => {
            let x = read_matrix(&rows["x"])?;
            let ids = names_of_new_rows(rows, x.rows);
            (x, ids)
        }
    };
    let found = ModelBytes::open(model)?.predict(&x)?;
    let numbers = |matrix: &dag_ml_core::NumericMatrix| {
        let rows = matrix.values.chunks(matrix.cols.max(1));
        rows.map(|row| match row {
            [value] => json!(value),
            row => json!(row),
        })
        .collect::<Value>()
    };
    let best = || {
        let (scores, names) = found.scores.as_ref().zip(found.classes.as_ref())?;
        let rows = scores.values.chunks(scores.cols.max(1));
        let best = |row: &[f64]| {
            (0..row.len()).fold(0, |best, at| if row[at] > row[best] { at } else { best })
        };
        Some(rows.map(|row| names[best(row)].clone()).collect::<Vec<_>>())
    };
    let y_pred = match (&found.values, found.labels.clone().or_else(best)) {
        (_, Some(labels)) => json!(labels),
        (Some(values), None) => numbers(values),
        _ => return Err("this model gives no predictions".into()),
    };
    let targets = found.values.as_ref().map_or(1, |values| values.cols);
    let targets: Vec<_> = (0..targets).map(|at| at.to_string()).collect();
    let mut answer = json!({
        "sample_ids": ids, "y_pred": y_pred, "raw_values": y_pred, "warnings": [],
        "target_names": targets, "unnamed_targets": true,
    });
    if let Some(scores) = &found.scores {
        answer["y_proba"] = json!(scores.values.chunks(scores.cols.max(1)).collect::<Vec<_>>());
        answer["class_names"] = json!(found.classes);
    }
    RowIdentity::of_new_rows(rows, x.rows).write_to(&mut answer);
    Ok(answer)
}

/// Predict with a file or a run.
pub fn predict_request(
    archive: Option<&OwnedN4a>,
    input: Value,
    library: &Path,
    run_id: &str,
) -> Result<Value, String> {
    match (archive, input.get("model")) {
        (Some(file), None) => {
            predict_rows(file, &input, library, run_id).map_err(|e| e.to_string())
        }
        (None, Some(_)) => crate::pipeline_workflow::predict(&input, library, run_id),
        _ => Err("give the model as an archive or in the request, and not both".into()),
    }
}

/// Predict new rows with the model of an archive, as `predict` does with the one of a
/// run. `rows` has the record `dataset`, whose rows are all read without the name of a `partition`,
/// or `x` with `sample_ids` and `metadata`.
pub fn predict_rows(
    container: &OwnedN4a,
    rows: &Value,
    library: &Path,
    run_id: &str,
) -> ActionResult<Value> {
    let mut answer = answer_rows(container, rows, library, run_id)?;
    let count = rows["x"].as_array().map_or(0, Vec::len);
    RowIdentity::of_new_rows(rows, count).write_to(&mut answer);
    crate::pipeline_workflow::prediction_columns(&mut answer);
    Ok(answer)
}

fn answer_rows(
    container: &OwnedN4a,
    rows: &Value,
    library: &Path,
    run_id: &str,
) -> ActionResult<Value> {
    let refused = |text: &str| NativeActionError::Record(text.into());
    let fields = rows.as_object();
    let given = |name: &str| fields.is_some_and(|fields| fields.contains_key(name));
    let mut partition = "predict";
    let record = match (given("dataset"), given("x")) {
        (true, false) if fields.is_some_and(|fields| fields.len() == 2) && given("partition") => {
            let name = rows["partition"].as_str();
            partition = name.ok_or_else(|| refused("`partition` is the name of a partition"))?;
            rows["dataset"].clone()
        }
        (true, false) if fields.is_some_and(|fields| fields.len() == 1) => {
            // Every row is new, whatever its partition and its fold.
            let mut record = rows["dataset"].clone();
            let count = record["dataset"]["sample_ids"]
                .as_array()
                .map_or(0, Vec::len);
            record["dataset"]["partitions"] = predicted(count);
            record["fold_ids"] = json!(vec![Value::Null; count]);
            record
        }
        (false, true) => matrix_dataset(container, rows)?,
        _ => {
            let text = "give `dataset`, with or without a `partition`, or `x` with `sample_ids` and `metadata`";
            return Err(NativeActionError::Record(
                crate::pipeline_workflow::invalid_rows(rows, text),
            ));
        }
    };
    let record = serde_json::to_vec(&record).map_err(FacetRefusal::from)?;
    let answer = predict_model(container, &record, partition, library, run_id)?.answer_json();
    answer.map_err(|error| refused(&error))
}

/// The rows of [`predict_rows`] through the fitted steps of the model: see
/// [`crate::pipeline_workflow::transform`], whose optional `step` is in `rows`.
pub fn transform_rows(
    container: &OwnedN4a,
    mut rows: Value,
    library: &Path,
    run_id: &str,
) -> ActionResult<Value> {
    let step = rows.as_object_mut().and_then(|rows| rows.remove("step"));
    let step = asked_step(step.as_ref()).map_err(NativeActionError::Record)?;
    let stored = read_stored_training(container, container.memory_budget())?;
    let ids = match rows.get("dataset") {
        Some(dataset) => dataset["dataset"]["sample_ids"].clone(),
        None => names_of_new_rows(&rows, rows["x"].as_array().map_or(0, Vec::len)),
    };
    let ids = ids.as_array().into_iter().flatten();
    let ids = ids.filter_map(Value::as_str).map(str::to_owned);
    let predict =
        || predict_rows(container, &rows, library, run_id).map_err(|error| error.to_string());
    let answer = StoredSteps::of(stored.fit.plan()).rows(step, &ids.collect::<Vec<_>>(), predict);
    answer.map_err(NativeActionError::Record)
}

/// The steps before the model of an archive: those that `results` gives with `steps` for the
/// record of a run.
pub fn model_steps(container: &OwnedN4a) -> ActionResult<Vec<Value>> {
    let stored = read_stored_training(container, container.memory_budget())?;
    Ok(StoredSteps::of(stored.fit.plan()).describe())
}

/// The fitted object of the step `node`, as the host of its operator stored it, or the N4ME state
/// of a step of Methods. A step that learns nothing gives `None`. A step on the target is fitted with the model that it
/// leads to.
pub fn host_step(model: ModelSource<'_>, node: &str) -> ActionResult<Option<StateBytes>> {
    let (stored, package);
    let (graph, states) = match model {
        ModelSource::Archive(container) => {
            stored = read_stored_training(container, container.memory_budget())?;
            (&stored.fit.plan().graph_plan.graph, stored.fit.states())
        }
        ModelSource::Run(run) => {
            package = crate::native_pipeline_contract::validate_pipeline(run)
                .map_err(NativeActionError::Record)?;
            let bundle = &package.execution_bundle;
            let records = bundle.refit_artifacts.iter();
            let records = records.filter(|record| record.fold_id.is_none());
            let states = records.map(|own| (own, &bundle.raw_artifact_payloads[&own.artifact.id]));
            (&package.effective_plan.graph_plan.graph, states.collect())
        }
    };
    let (owner, place) = state_of(graph, node)
        .ok_or_else(|| NativeActionError::Record(format!("this model has no step `{node}`")))?;
    let state = states.into_iter().find(|(own, _)| {
        own.node_id == *owner && crate::methods::target_state_index(&own.artifact) == place
    });
    let host = crate::methods::host::HOST_ESTIMATOR_ARTIFACT_KIND;
    let native = crate::methods::NATIVE_ESTIMATOR_ARTIFACT_KIND;
    let state = state.filter(|(own, _)| [host, native].contains(&own.artifact.kind.as_str()));
    Ok(state.map(|(_, state)| state.clone()))
}

/// Give the session the states of the model. A fit uses those of the operators that were trained
/// before the first run, which the new rows do not train either.
pub(crate) fn keep_trained(
    graph: &GraphSpec,
    states: &[(&dag_ml_core::RefitArtifactRecord, &StateBytes)],
) {
    let Some(session) = crate::methods::host::host_session() else {
        return;
    };
    for node in &graph.nodes {
        let Some((owner, place)) = state_of(graph, node.id.as_str()) else {
            continue;
        };
        let own = states.iter().find(|(record, _)| {
            let index = crate::methods::target_state_index(&record.artifact);
            record.node_id == *owner && record.fold_id.is_none() && index == place
        });
        if let Some((record, state)) = own {
            if let Some(reference) = &record.artifact.plugin {
                session.keep_trained(reference, &node.params, state);
            }
        }
    }
}

/// The node that keeps the fitted state of a step, and the place of a step on the target.
fn state_of<'a>(graph: &'a GraphSpec, node: &str) -> Option<(&'a NodeId, Option<usize>)> {
    let find = |id: &str| graph.nodes.iter().find(|node| node.id.as_str() == id);
    let on_target = |node: &NodeSpec| node.kind == NodeKind::YTransform;
    let mut at = find(node)?;
    if !on_target(at) {
        return Some((&at.id, None));
    }
    let mut before = 0;
    let mut first = at;
    while let Some(edge) = graph
        .edges
        .iter()
        .find(|edge| edge.target.node_id == first.id)
    {
        first = find(edge.source.node_id.as_str())?;
        before += 1;
    }
    while on_target(at) {
        let edge = graph
            .edges
            .iter()
            .find(|edge| edge.source.node_id == at.id)?;
        at = find(edge.target.node_id.as_str())?;
    }
    Some((&at.id, Some(before)))
}

fn predicted(rows: usize) -> Value {
    json!({"dtype": "<U7", "shape": [rows], "values": vec!["predict"; rows]})
}

/// The record of a matrix for a model of one source, or of several ones side by side. Its columns
/// have no names, so the reader of the dataset warns when the model knows its bands.
fn matrix_dataset(container: &OwnedN4a, rows: &Value) -> ActionResult<Value> {
    let refused = |text: &str| NativeActionError::Record(text.into());
    let stored = read_stored_training(container, container.memory_budget())?;
    let x = rows["x"].as_array();
    let x = x.ok_or_else(|| refused("`x` is a list of rows"))?;
    let ids = names_of_new_rows(rows, x.len());
    let count = ids.as_array().map(Vec::len);
    let count =
        count.ok_or_else(|| refused("`sample_ids` is a list with one name for each row"))?;
    let plan = stored.fit.plan();
    let sources = if stored.source_id.is_empty() {
        let config = StoredRecipe::of(&plan.campaign)?.config(&plan.campaign, "");
        let config = with_unread(config, &plan.graph_plan.graph);
        if let Some(count) = config["repetitions"].as_u64() {
            return Err(NativeActionError::Record(several_repetitions(count)));
        }
        let schemas = config["sources"].as_array();
        let schemas = schemas.ok_or_else(|| refused("the model names no source"))?;
        sources_of_rows(schemas, x, &ids).map_err(NativeActionError::Record)?
    } else {
        let width = x.first().and_then(Value::as_array).map_or(0, Vec::len);
        let trained = plan.campaign.metadata.get("raw_source_schema");
        let trained = |name: &str, other: Value| match trained.map(|schema| &schema[name]) {
            Some(value) if !value.is_null() => value.clone(),
            _ => other,
        };
        vec![json!({
            "name": stored.source_id, "sample_ids": ids, "feature_names": null,
            "representation_id": trained("representation_id", json!("tabular_numeric")),
            "axes": trained("axes", json!(["sample", "feature"])),
            "axis_units": {}, "axis_coordinates": {},
            "array": {"dtype": "float64", "shape": [x.len(), width], "values": x},
        })]
    };
    let mut dataset = json!({
        "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "rows",
        "sample_ids": ids, "task_type": "regression", "groups": null, "y": null, "target_names": [],
        "sources": sources,
        "partitions": predicted(count),
    });
    if let Some(metadata) = rows.get("metadata") {
        dataset["metadata"] = metadata.clone();
    }
    Ok(json!({
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids,
        "fold_ids": vec![Value::Null; count], "dataset": dataset,
    }))
}

/// Predict the rows of a partition of `record` with the model of an archive, scored or not.
pub fn predict_model(
    container: &OwnedN4a,
    record: &[u8],
    partition: &str,
    library: &Path,
    run_id: &str,
) -> ActionResult<ModelPrediction> {
    let stored = read_stored_training(container, container.memory_budget())?;
    let request = NativeActionRequest {
        entrypoint: "predict-external",
        record,
        source_id: &stored.source_id,
        partition,
        request_id: &format!("request:{run_id}"),
        run_id,
        memory_budget: container.memory_budget(),
        runtime: NativeRuntime {
            library,
            expected_sha256: &library_sha256(library)?,
        },
    };
    predict_n4a_model(container, request)
}

/// The page has loaded its module, which is no file.
#[cfg(target_arch = "wasm32")]
fn library_sha256(_: &Path) -> ActionResult<String> {
    Ok(String::new())
}

#[cfg(not(target_arch = "wasm32"))]
fn library_sha256(library: &Path) -> ActionResult<String> {
    let refused = |e: &dyn std::fmt::Display| {
        NativeActionError::Record(format!("{}: {e}", library.display()))
    };
    let library = std::fs::canonicalize(library).map_err(|e| refused(&e))?;
    let read = read_methods_library_identity(&library).map_err(|e| refused(&e))?;
    Ok(read.sha256)
}

impl ModelPrediction {
    /// The answer of `predict`, with the rows in the order of the record.
    pub fn answer_json(&self) -> Result<Value, String> {
        let mut replay = self.replay_json().map_err(|e| e.to_string())?;
        let output = &replay["outputs"][0];
        let block = output
            .get("prediction")
            .unwrap_or(&output["predictions"][0]);
        let mut answer = json!({"outputs": [{"predictions": [self.in_order(block)?]}]});
        if let Some(blocks) = replay["classification_probabilities"].as_array() {
            let blocks = blocks.iter().map(|block| self.in_order(block));
            answer["classification_probabilities"] = blocks.collect::<Result<_, _>>()?;
        }
        let names = class_names(&replay, &self.sample_ids, &self.class_labels)?;
        let fields = answer.as_object_mut().expect("an object");
        fields.extend(names);
        fields.insert("warnings".into(), replay["warnings"].take());
        if self.unnamed_targets {
            fields.insert(
                nirs4all_io_core::public_dataset::UNNAMED_TARGETS.into(),
                true.into(),
            );
        }
        for (key, value) in [
            (CUT_POINTS, &self.cut_points),
            (CUT_TARGETS, &self.cut_targets),
        ] {
            if let Some(value) = value {
                fields.insert(key.into(), value.clone());
            }
        }
        Ok(answer)
    }

    fn in_order(&self, block: &Value) -> Result<Value, String> {
        let rows = |key: &str| block[key].as_array().into_iter().flatten();
        let ids = rows("sample_ids").filter_map(Value::as_str);
        let rows: BTreeMap<_, _> = ids.zip(rows("values")).collect();
        let values = self.sample_ids.iter().map(|id| rows.get(id.as_str()));
        let values: Option<Vec<_>> = values.collect();
        let mut block = block.clone();
        block["values"] = json!(values.ok_or("the model predicted other rows")?);
        block["sample_ids"] = json!(self.sample_ids);
        Ok(block)
    }
}

/// The fitted model of a run without its other steps, as the host of its operator stored
/// it: the final model, or the one of a `fold`. A model of Methods has no such object: `.n4a` is
/// its file.
pub fn host_model(run: &Value, fold: Option<&str>) -> Result<StateBytes, String> {
    let package = crate::native_pipeline_contract::validate_pipeline(run)?;
    let (node, fold) = crate::pipeline_workflow::fold_answers::fold_of_model(&package, fold)?;
    let bundle = &package.execution_bundle;
    let own = bundle.refit_artifacts.iter().find(|record| {
        record.node_id == node
            && record.fold_id == fold
            && crate::methods::target_state_index(&record.artifact).is_none()
    });
    let artifact = match own {
        Some(record) => &record.artifact,
        None => {
            return Err("the prediction of this recipe joins several models: `export` writes them together, as `.n4a`".into())
        }
    };
    if artifact.kind != crate::methods::host::HOST_ESTIMATOR_ARTIFACT_KIND {
        let graph = &package.effective_plan.graph_plan.graph;
        let operator = graph.nodes.iter().find(|other| other.id == node);
        let operator = operator.and_then(|node| node.operator.as_ref()?.as_str());
        return Err(format!(
            "`{}` is a model of Methods and no object of this language: `export` writes it as `.n4a`, which every language reads",
            operator.unwrap_or(node.as_str())
        ));
    }
    Ok(bundle.raw_artifact_payloads[&artifact.id].clone())
}
