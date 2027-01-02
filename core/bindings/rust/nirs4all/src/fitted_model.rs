//! A model of a DAG-ML recipe outside its run: what its file holds, its training on new
//! rows, and its answer in the shape of `predict`.
use std::collections::HashMap;

use super::*;
use crate::conformal_rows::RowIdentity;
#[cfg(not(target_arch = "wasm32"))]
use crate::methods_library::read_methods_library_identity;
use crate::pipeline_workflow::class_names;
use crate::pipeline_workflow::dsl_sources::{
    metadata_columns, names_of_new_rows, read_matrix, several_repetitions, sources_of_rows,
    with_unread,
};
use crate::pipeline_workflow::pipeline_steps::{asked_step, StoredSteps};
use crate::request::Request;
use crate::trained::Trained;
use dag_ml_core::{
    ClassificationProbabilityBlock, GraphSpec, NodeId, NodeKind, NodeSpec, NumericMatrix,
    PredictionBlock, SampleId, StateBytes,
};
use dag_ml_data_crate::{Codes, Matrix};
use nirs4all_io_core::dataset::{
    sample_names, Axis, Dataset, Representation, Rows, Source, SourceSchema, Values,
};
use serde::Deserialize;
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

    /// The model of a file: the one of a run, or a fit, which stays in its archive.
    pub(crate) fn load(
        file: &impl N4aMemberBytes,
        name: impl std::fmt::Display,
    ) -> ActionResult<LoadedModel> {
        match Self::kind(file.metadata().manifest(), name)? {
            "fit" => Ok(LoadedModel::Fit),
            _ => Ok(LoadedModel::Run(recipe_record(file)?)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Fit => "fit",
        }
    }
}

/// What [`ModelFile::load`] finds.
pub enum LoadedModel {
    Run(Trained),
    Fit,
}

/// A model of this process, or the one of a file.
pub enum ModelSource<'a> {
    Run(&'a Trained),
    Archive(&'a OwnedN4a),
}

/// Train `model` on the rows of `record`: [`RetrainMode::Transfer`] keeps its fitted steps and fits
/// its last model, or a new one, once on all the rows. `random_state` is the seed of a full
/// training, in place of the one of the recipe.
pub fn retrain_model(
    model: ModelSource<'_>,
    record: &CheckedDataset,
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

/// [`retrain_model`] from a request with `dataset`, `mode`, `new_model` and `random_state`.
pub fn retrain_request(
    source: ModelSource<'_>,
    request: &Request,
    library: &Path,
    run_id: &str,
) -> ActionResult<NativeRetrained> {
    let refused = |text: &str| NativeActionError::Record(text.into());
    let rows = request.dataset("dataset");
    let rows = rows.map_err(NativeActionError::Record)?;
    let request = &request.fields;
    let new_model = request.get("new_model").filter(|model| !model.is_null());
    let new_model = new_model.map(Value::to_string);
    let mode = request["mode"].as_str();
    let mode = mode.ok_or_else(|| refused("mode must be full or transfer"))?;
    let budget = N4aMemoryBudget::host_allocator();
    let mode = RetrainMode::parse(mode, new_model.as_deref(), budget)?;
    let seed = request.get("random_state").filter(|seed| !seed.is_null());
    let seed = seed.map(|seed| {
        let whole = seed.as_u64();
        whole.ok_or_else(|| refused("`random_state` is a whole number from 0"))
    });
    let seed = seed.transpose()?;
    retrain_model(source, rows, mode, seed, library, run_id)
}

/// The program and a page take the same fields for a model.
pub(crate) fn model_fields(command: &str, input: &Value) -> Result<(), String> {
    let allowed: &[&str] = match command {
        "model" => &["model", "row"],
        "predict" => &[
            "model",
            "dataset",
            "x",
            "sample_ids",
            "metadata",
            "predictor",
        ],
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
pub fn predict_external(
    model: Vec<u8>,
    rows: &Request,
    x: Option<NumericMatrix>,
) -> Result<Value, String> {
    use crate::methods::file_host::ModelBytes;
    let (x, ids) = match rows.datasets.given(&rows.fields["dataset"])? {
        Some(dataset) => {
            let [source] = dataset.sources.as_slice() else {
                return Err(
                    "an external model reads one table: give a dataset of one source".into(),
                );
            };
            if source.has_words() {
                return Err("an external model reads numbers, and the source of this dataset has words: leave their columns out".into());
            }
            let present =
                (0..dataset.len() as u32).filter(|row| source.line(*row as usize).is_some());
            let present = present.collect::<Vec<_>>();
            let names = present
                .iter()
                .map(|row| dataset.rows.names[*row as usize].as_str());
            (
                numeric(source.matrix(&present)?),
                json!(names.collect::<Vec<_>>()),
            )
        }
        None => {
            let x = x.map_or_else(|| read_matrix(&rows.fields["x"]), Ok)?;
            let ids = names_of_new_rows(&rows.fields, x.rows);
            (x, ids)
        }
    };
    let found = ModelBytes::open(model)?.predict(&x)?;
    let numbers = |matrix: &NumericMatrix| {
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

#[cfg(not(target_arch = "wasm32"))]
fn numeric(matrix: Matrix) -> NumericMatrix {
    NumericMatrix {
        rows: matrix.len(),
        cols: matrix.width(),
        values: matrix.into_numbers(),
    }
}

/// Predict with a file or a run.
pub fn predict_request(
    source: ModelSource<'_>,
    rows: &Request,
    library: &Path,
    run_id: &str,
) -> Result<Value, String> {
    match source {
        ModelSource::Archive(file) => {
            predict_rows(file, rows, None, library, run_id).map_err(|e| e.to_string())
        }
        ModelSource::Run(model) => crate::pipeline_workflow::predict(model, rows, library, run_id),
    }
}

/// Predict new rows with the model of an archive, as `predict` does with the one of a run. `rows`
/// has a `dataset`, whose rows are all read without the name of a `partition`, or a matrix with
/// `sample_ids` and `metadata`. The matrix is `x`, or the field of this name.
pub fn predict_rows(
    container: &OwnedN4a,
    rows: &Request,
    x: Option<NumericMatrix>,
    library: &Path,
    run_id: &str,
) -> ActionResult<Value> {
    let refused = |text: &str| NativeActionError::Record(text.into());
    let fields = rows.fields.as_object();
    let given = |name: &str| fields.is_some_and(|fields| fields.contains_key(name));
    let mut partition = "predict";
    let mut count = 0;
    let data = match (given("dataset"), x.is_some() || given("x")) {
        (true, false) if fields.is_some_and(|fields| fields.len() == 2) && given("partition") => {
            let name = rows.fields["partition"].as_str();
            partition = name.ok_or_else(|| refused("`partition` is the name of a partition"))?;
            rows.dataset("dataset").cloned()
        }
        // Every row is new, whatever its partition and its fold.
        (true, false) if fields.is_some_and(|fields| fields.len() == 1) => rows
            .dataset("dataset")
            .and_then(|data| data.with_one_partition(partition)),
        (false, true) => {
            let x = matrix_of(&rows.fields, x)?;
            count = x.rows;
            Ok(matrix_dataset(container, &rows.fields, x)?)
        }
        _ => {
            let text = "give `dataset`, with or without a `partition`, or `x` with `sample_ids` and `metadata`";
            Err(crate::pipeline_workflow::invalid_rows(&rows.fields, text))
        }
    };
    let data = data.map_err(NativeActionError::Record)?;
    let answer = predict_model(container, &data, partition, library, run_id)?.answer_json();
    let mut answer = answer.map_err(NativeActionError::Record)?;
    RowIdentity::of_new_rows(rows, count).write_to(&mut answer);
    crate::pipeline_workflow::prediction_columns(&mut answer);
    Ok(answer)
}

/// The matrix `x`, or the one of the field `x`.
fn matrix_of(fields: &Value, x: Option<NumericMatrix>) -> ActionResult<NumericMatrix> {
    let read = || match fields["x"].is_array() {
        true => read_matrix(&fields["x"]),
        false => Err("`x` is a list of rows".into()),
    };
    x.map_or_else(read, Ok).map_err(NativeActionError::Record)
}

/// The rows of [`predict_rows`] through the fitted steps of the model: see
/// [`crate::pipeline_workflow::transform`], whose optional `step` is in `rows`.
pub fn transform_rows(
    container: &OwnedN4a,
    mut rows: Request,
    x: Option<NumericMatrix>,
    library: &Path,
    run_id: &str,
) -> ActionResult<Value> {
    let fields = rows.fields.as_object_mut();
    let step = fields.and_then(|fields| fields.shift_remove("step"));
    let step = asked_step(step.as_ref()).map_err(NativeActionError::Record)?;
    let stored = read_stored_training(container, container.memory_budget())?;
    let data = rows.datasets.given(&rows.fields["dataset"]);
    let (ids, x) = match data.map_err(NativeActionError::Record)? {
        Some(data) => (data.rows.names.iter().map(ToString::to_string).collect(), x),
        None => {
            let x = matrix_of(&rows.fields, x)?;
            (names_of_matrix(&rows.fields, x.rows)?, Some(x))
        }
    };
    let predict =
        || predict_rows(container, &rows, x, library, run_id).map_err(|error| error.to_string());
    let answer = StoredSteps::of(stored.fit.plan()).rows(step, &ids, predict);
    answer.map_err(NativeActionError::Record)
}

fn names_of_matrix(fields: &Value, rows: usize) -> ActionResult<Vec<String>> {
    let names = Vec::deserialize(names_of_new_rows(fields, rows));
    names.map_err(|_| {
        NativeActionError::Record("`sample_ids` is a list with one name for each row".into())
    })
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
    let stored;
    let (graph, states) = match model {
        ModelSource::Archive(container) => {
            stored = read_stored_training(container, container.memory_budget())?;
            (&stored.fit.plan().graph_plan.graph, stored.fit.states())
        }
        ModelSource::Run(run) => {
            let package = run.package().map_err(NativeActionError::Record)?;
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

/// The dataset of a matrix for a model of one source, or of several ones side by side. Its columns
/// have no names, so the reader of the dataset warns when the model knows its bands.
fn matrix_dataset(
    container: &OwnedN4a,
    fields: &Value,
    x: NumericMatrix,
) -> ActionResult<CheckedDataset> {
    let refused = |text: &str| NativeActionError::Record(text.into());
    let stored = read_stored_training(container, container.memory_budget())?;
    let ids = names_of_matrix(fields, x.rows)?;
    let partitions = Codes::of(ids.iter().map(|_| Some("predict")));
    let names = sample_names(ids).map_err(NativeActionError::Record)?;
    let metadata = metadata_columns(&fields["metadata"], x.rows);
    let plan = stored.fit.plan();
    let sources = if stored.source_id.is_empty() {
        let config = with_unread(stored.config(), &plan.graph_plan.graph);
        if let Some(count) = config["repetitions"].as_u64() {
            return Err(NativeActionError::Record(several_repetitions(count)));
        }
        let schemas = config["sources"].as_array();
        let schemas = schemas.ok_or_else(|| refused("the model names no source"))?;
        sources_of_rows(schemas, &x).map_err(NativeActionError::Record)?
    } else {
        let trained = plan.campaign.metadata.get("raw_source_schema");
        let trained = trained.map(SourceSchema::deserialize).transpose();
        let trained = trained.map_err(|error| NativeActionError::Record(error.to_string()))?;
        let is = trained.as_ref().map(|schema| schema.representation);
        let axis = trained.as_ref().and_then(|schema| schema.axes.first());
        let axis = Axis::new(axis.map_or("feature", |axis| &*axis.name), x.cols);
        let values = Matrix::from_numbers(x.values, x.rows);
        let values = values.ok_or_else(|| refused("`x` is a list of rows"))?;
        let is = is.unwrap_or(Representation::NumericTable);
        let values = Values::Numbers(values.into());
        vec![Source::new(&*stored.source_id, is, values, [axis])]
    };
    let mut data = Dataset::new("rows", Rows::new(names, partitions), sources);
    data.metadata = metadata.map_err(NativeActionError::Record)?;
    data.check().map_err(NativeActionError::Record)
}

/// Predict the rows of a partition of `record` with the model of an archive, scored or not.
pub fn predict_model(
    container: &OwnedN4a,
    record: &CheckedDataset,
    partition: &str,
    library: &Path,
    run_id: &str,
) -> ActionResult<ModelPrediction> {
    let stored = read_stored_training(container, container.memory_budget())?;
    ModelPrediction::of(
        container,
        &stored.source_id,
        record,
        partition,
        library,
        run_id,
    )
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
    /// [`predict_model`] for a caller that knows the source of the model, empty for several.
    pub(crate) fn of(
        container: &OwnedN4a,
        source_id: &str,
        record: &CheckedDataset,
        partition: &str,
        library: &Path,
        run_id: &str,
    ) -> ActionResult<Self> {
        let request = NativeActionRequest {
            entrypoint: "predict-external",
            record,
            source_id,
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

    /// The answer of `predict`, with the rows in the order of the record.
    pub fn answer_json(&self) -> Result<Value, String> {
        let (block, probabilities) = self.blocks()?;
        let mut answer = json!({"outputs": [{"predictions": [block]}]});
        if !probabilities.is_empty() {
            answer["classification_probabilities"] = json!(probabilities);
        }
        let names = class_names(&answer, &self.sample_ids, &self.class_labels)?;
        let fields = answer.as_object_mut().expect("an object");
        fields.extend(names);
        fields.insert("warnings".into(), json!(self.warnings()));
        if self.unnamed_targets {
            fields.insert(UNNAMED_TARGETS.into(), true.into());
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

    pub(crate) fn warnings(&self) -> &[String] {
        match &self.replay {
            FacetMethodsReplayOutcome::Predictor(replay) => &replay.warnings,
            FacetMethodsReplayOutcome::InitialRefit(_, _, warnings) => warnings,
        }
    }

    /// The predictions and the probabilities of the classes, with the rows in the order of the
    /// record.
    pub(crate) fn blocks(
        &self,
    ) -> Result<(PredictionBlock, Vec<ClassificationProbabilityBlock>), String> {
        let (block, probabilities) = match &self.replay {
            FacetMethodsReplayOutcome::Predictor(replay) => {
                let output = replay.outputs.first();
                let block = output.and_then(|output| output.predictions.first());
                (block, &replay.classification_probabilities)
            }
            FacetMethodsReplayOutcome::InitialRefit(replay, probabilities, _) => {
                let output = replay.outputs.first();
                (output.map(|output| &output.prediction), probabilities)
            }
        };
        let block = block.ok_or("the model predicted no row")?;
        let (sample_ids, values) = self.in_order(&block.sample_ids, &block.values)?;
        let probabilities = probabilities.iter().map(|block| {
            let (sample_ids, values) = self.in_order(&block.sample_ids, &block.values)?;
            Ok(ClassificationProbabilityBlock {
                sample_ids,
                values,
                ..block.clone()
            })
        });
        let block = PredictionBlock {
            sample_ids,
            values,
            ..block.clone()
        };
        Ok((block, probabilities.collect::<Result<_, String>>()?))
    }

    fn in_order(
        &self,
        ids: &[SampleId],
        values: &Matrix,
    ) -> Result<(Vec<SampleId>, Matrix), String> {
        let rows = ids.iter().enumerate().map(|(row, id)| (id.as_str(), row));
        let rows = rows.collect::<HashMap<_, _>>();
        let rows = self
            .sample_ids
            .iter()
            .map(|id| rows.get(id.as_str()).copied());
        let rows = rows.collect::<Option<Vec<_>>>();
        let rows = rows.ok_or("the model predicted other rows")?;
        let ids = rows.iter().map(|row| ids[*row].clone()).collect();
        Ok((ids, values.at(rows)))
    }
}

/// The fitted model of a run without its other steps, as the host of its operator stored
/// it: the final model, or the one of a `fold`. A model of Methods has no such object: `.n4a` is
/// its file.
pub fn host_model(run: &Trained, fold: Option<&str>) -> Result<StateBytes, String> {
    let package = run.package()?;
    let (node, fold) = crate::pipeline_workflow::fold_answers::fold_of_model(package, fold)?;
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
