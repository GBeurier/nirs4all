//! A model of a DAG-ML recipe outside its run: what its file holds, its training on new
//! rows, and its answer in the shape of `pipeline-predict`.
use super::*;
use crate::archive_codec::sha256;
use crate::pipeline_workflow::class_names;
use dag_ml_core::StateBytes;
use serde_json::{json, Value};

/// What the file of a model holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelFile {
    /// A run: the refitted winner, its scores and its recipe. See [`recipe_record`].
    Run,
    /// One fit without folds and scores, such as a transfer. Its archive is all that it has.
    Fit,
}

impl ModelFile {
    /// `None` when another part of the ecosystem wrote the file.
    pub fn of(manifest: &N4aManifest) -> Option<Self> {
        let recipe = |member: &N4aMember| member.path == RECIPE_MEMBER;
        let scores = |artifact: &N4aArtifact| artifact.kind == ArtifactKind::Score;
        let ours = manifest.members.iter().any(recipe);
        let scored = manifest.artifacts.iter().any(scores);
        ours.then_some(if scored { Self::Run } else { Self::Fit })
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
pub fn retrain_model(
    model: ModelSource<'_>,
    record: &[u8],
    mode: RetrainMode,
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
        record,
        runtime: NativeRuntime {
            library,
            expected_sha256: &library_sha256(library)?,
        },
        run_id,
        container_id: &format!("archive:{run_id}"),
        embed_training_record: false,
        memory_budget: budget,
    };
    retrain_n4a_native(container, request)
}

/// Predict the rows of `record` with the model of an archive, scored or not.
pub fn predict_model(
    container: &OwnedN4a,
    record: &[u8],
    library: &Path,
    run_id: &str,
) -> ActionResult<ModelPrediction> {
    let stored = read_stored_training(container, container.memory_budget())?;
    let request = NativeActionRequest {
        entrypoint: "predict-external",
        input: NativeInput::External(record),
        source_id: &stored.source_id,
        partition: "predict",
        schema_policy: NativeSchemaPolicy::AllowUnavailable,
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

fn library_sha256(library: &Path) -> ActionResult<String> {
    let bytes = std::fs::read(library);
    let bytes = bytes.map_err(|e| NativeActionError::Record(format!("{}: {e}", library.display())));
    Ok(sha256(&bytes?))
}

impl ModelPrediction {
    /// The answer of `pipeline-predict`, with the rows in the order of the record.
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
/// it. A model of Methods has no such object: `.n4a` is its file.
pub fn host_model(run: &Value) -> Result<StateBytes, String> {
    let package = crate::native_pipeline_contract::validate_pipeline(run)?;
    let (bundle, node) = (
        &package.execution_bundle,
        &package.output_bindings[0].node_id,
    );
    let own = bundle.refit_artifacts.iter().find(|record| {
        record.node_id == *node
            && record.fold_id.is_none()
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
        let operator = graph.nodes.iter().find(|other| other.id == *node);
        let operator = operator.and_then(|node| node.operator.as_ref()?.as_str());
        return Err(format!(
            "`{}` is a model of Methods and no object of this language: `export` writes it as `.n4a`, which every language reads",
            operator.unwrap_or(node.as_str())
        ));
    }
    Ok(bundle.raw_artifact_payloads[&artifact.id].clone())
}
