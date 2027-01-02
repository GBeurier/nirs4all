//! Runtime-free canonical `.n4a` owner actions shared by native and WASM hosts.
//!
//! IO owns decoding and materialization; DAG owns admission, request assembly,
//! facet semantics and replay; Methods owns fitted state. This module validates
//! and prepares data, seals owner facets and builds the plans a host executes.
//! It loads no Methods runtime, reads no file and starts no thread, so it holds
//! no executable authority: a plan is data, and the executing host re-admits it.
//!
//! The record, admission and seal paths apply the unchanged native policy. The
//! closed WASM profile is added only by the `*_portable` entrypoints below.

use std::borrow::Cow;
use std::collections::BTreeSet;

use crate::methods_contracts::TrainingFacts;
use dag_ml_core::artifact_facets::*;
use dag_ml_core::{
    numeric_predict_feature_content_fingerprint, ArtifactLoadMode, ExecutionPlan,
    ExternalDataPlanEnvelope, InitialFullRefitPackage, NodeId, NumericView, Phase,
    PortablePredictorPackage, PredictCohortConstructionRequest, PredictCohortRole,
    RefitArtifactRecord, StateBytes, TrainingReplayRequest, TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
};
use dag_ml_data_crate::REPRESENTATION_TABULAR_NUMERIC;
use nirs4all_io_core::canonical_json::parse_json_value;
use nirs4all_io_core::dataset::{
    matrix_of, CheckedDataset, Dataset, SourceSchema, CONTENT_PROFILE,
};
use serde_json::{json, Value};

use crate::archive_codec::sha256;
use crate::n4a::*;
use crate::n4a_owner::{inspect_n4a_semantics, owner_snapshot, OwnerContentInspection};
use crate::n4a_physical::{scan_json_charged, try_copy, Ledger};
use crate::native_pipeline_contract::validate_package;

// File-relative path: this helper follows the module into every crate mounting it.
#[path = "io_package_provider.rs"]
pub mod io_package_provider;
use io_package_provider::{described, names_of, numeric, relations_of, sources_of, RunProvider};
#[path = "stored_recipe.rs"]
mod stored_recipe;
use crate::pipeline_workflow::dsl_series::has_series;
use crate::pipeline_workflow::dsl_sources::{as_read, with_training_bands, AsRead};
pub(crate) use stored_recipe::{StoredRecipe, RECIPE_MEMBER};

/// The owner of a dataset in the links of a file, and the written form that it reads.
const DATASETS: FacetDatasetContract<'static> = FacetDatasetContract {
    owner: "nirs4all-io",
    content_types: &[("nirs4all.dataset.v4", 4)],
};

/// Outputs of a model whose response columns are not what it predicts.
pub(crate) const PREDICTION_NAMES_METADATA: &str = "native_pipeline_prediction_names";
/// The class names of a model without folds, which has no output binding to hold them.
pub(crate) const CLASS_LABELS_METADATA: &str = "native_pipeline_class_labels";
/// Fingerprint of the model whose fitted steps a transfer kept.
pub(crate) const TRANSFER_OF_METADATA: &str = "native_pipeline_transfer_of";

/// The existing training adapters return text errors. Facet validation retains
/// its typed owner refusal; this type is not the native action admission API.
#[derive(Debug)]
pub enum NativePipelineProducerError {
    Training(String),
    Owner(FacetRefusal),
}

impl std::fmt::Display for NativePipelineProducerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Training(detail) => f.write_str(detail),
            Self::Owner(source) => std::fmt::Display::fmt(source, f),
        }
    }
}

impl std::error::Error for NativePipelineProducerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Training(_) => None,
            Self::Owner(source) => Some(source),
        }
    }
}

/// Closed dispatch implemented here; qualification remains cohort-specific.
/// Neither inspection nor a caller-supplied list can extend this set.
pub const NATIVE_ACTION_FEATURES: &[&str] = &["native-workflow@1", "native-conformal@1"];

#[derive(Debug)]
pub enum NativeActionError {
    Operation(OperationRefusal),
    Owner(FacetRefusal),
    Container(N4aError),
    Record(String),
    Schema(String),
    Identity(String),
    Producer(NativePipelineProducerError),
    Conformal(dag_ml_core::ConformalError),
}
impl std::fmt::Display for NativeActionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Operation(e) => e.fmt(f),
            Self::Owner(e) => e.fmt(f),
            Self::Container(e) => e.fmt(f),
            Self::Producer(e) => e.fmt(f),
            Self::Conformal(e) => e.fmt(f),
            Self::Record(e) | Self::Schema(e) | Self::Identity(e) => f.write_str(e),
        }
    }
}
impl std::error::Error for NativeActionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Operation(e) => Some(e),
            Self::Owner(e) => Some(e),
            Self::Container(e) => Some(e),
            Self::Producer(e) => Some(e),
            Self::Conformal(e) => Some(e),
            Self::Record(_) | Self::Schema(_) | Self::Identity(_) => None,
        }
    }
}
impl From<FacetRefusal> for NativeActionError {
    fn from(e: FacetRefusal) -> Self {
        Self::Owner(e)
    }
}
impl From<dag_ml_core::DagMlError> for NativeActionError {
    fn from(e: dag_ml_core::DagMlError) -> Self {
        Self::Owner(e.into())
    }
}
impl From<N4aError> for NativeActionError {
    fn from(e: N4aError) -> Self {
        Self::Container(e)
    }
}
pub(crate) type ActionResult<T> = Result<T, NativeActionError>;

/// Host-independent action selection. Hosts add their own runtime and labels.
#[derive(Clone, Copy)]
pub(crate) struct ActionInput<'a> {
    pub(crate) entrypoint: &'a str,
    /// The new rows, as the JSON of a dataset.
    pub(crate) record: &'a [u8],
    pub(crate) source_id: &'a str,
    pub(crate) partition: &'a str,
    pub(crate) memory_budget: N4aMemoryBudget,
    /// Prepares Methods, which summarizes the series of a record before the model reads them.
    pub(crate) runtime: &'a dyn Fn() -> ActionResult<()>,
}

/// Current-cohort evidence is kept distinct from frozen training evidence.
/// All hashes prove consistency only; no producer authenticity is established.
#[derive(Debug, serde::Serialize)]
pub struct NativeActionReceipt {
    pub binding: NativeBindingReceipt,
    pub record_sha256: String,
    pub io_content_identity: Value,
    pub schema_validation: String,
    pub envelope: ExternalDataPlanEnvelope,
    pub authenticity: String,
}
#[derive(Debug, serde::Serialize)]
pub struct NativeBindingReceipt {
    pub container_sha256: String,
    pub entrypoint_id: String,
    pub operation: String,
    pub root_id: String,
}

pub(crate) fn unsupported(detail: impl Into<String>) -> NativeActionError {
    FacetRefusal::UnsupportedOperation {
        operation: detail.into(),
    }
    .into()
}
pub(crate) fn mismatch(detail: impl Into<String>) -> NativeActionError {
    FacetRefusal::Mismatch {
        detail: detail.into(),
    }
    .into()
}

/// Scan exact JSON bytes under `budget`. A memory refusal stays a container
/// refusal; anything else is a defect of the document, reported by `refuse`.
fn scan_owner_json(
    bytes: &[u8],
    budget: N4aMemoryBudget,
    refuse: impl FnOnce(String) -> NativeActionError,
) -> ActionResult<()> {
    match scan_json_charged(bytes, &mut Ledger::new(budget)) {
        Ok(()) => Ok(()),
        Err(error @ N4aError::Memory(_)) => Err(error.into()),
        Err(error) => Err(refuse(error.to_string())),
    }
}

/// The dataset that these bytes write.
pub(crate) fn decode_record(bytes: &[u8], budget: N4aMemoryBudget) -> ActionResult<CheckedDataset> {
    scan_owner_json(bytes, budget, NativeActionError::Record)?;
    let text = std::str::from_utf8(bytes).map_err(|e| NativeActionError::Record(e.to_string()))?;
    let record = parse_json_value(text).map_err(|e| NativeActionError::Record(e.to_string()))?;
    let read = Dataset::from_record(&record).and_then(|built| built.dataset.check());
    read.map_err(NativeActionError::Record)
}

/// The rows of `dataset` as the model of `config` reads them, and whether the file says what its
/// sources must have. `signed` is the schema of the only source of a model.
fn rows_as_read(
    config: &Value,
    signed: Option<&Value>,
    dataset: &CheckedDataset,
) -> ActionResult<(AsRead, bool)> {
    let several = config["sources"].as_array();
    let (signed, trained) = match several {
        Some(schemas) => (&Value::Null, schemas.as_slice()),
        None => {
            let source_id = config["source_id"].as_str().unwrap_or_default();
            if dataset.sources.len() != 1 {
                return Err(unsupported("single source IO record required"));
            }
            if dataset.source(source_id).is_none() {
                return Err(NativeActionError::Schema("Unknown selected source".into()));
            }
            let schemas = signed.map_or(&[][..], std::slice::from_ref);
            (signed.unwrap_or(&Value::Null), schemas)
        }
    };
    let refused = match several {
        Some(_) => NativeActionError::Record,
        None => NativeActionError::Schema,
    };
    let read = as_read(config, signed, dataset, false).map_err(refused)?;
    for (source, schema) in read.dataset.sources.iter().zip(trained) {
        let trained = serde_json::from_value::<SourceSchema>(schema.clone());
        let trained = trained.map_err(|e| NativeActionError::Schema(e.to_string()))?;
        if !trained.accepts(&source.schema()) {
            return Err(NativeActionError::Schema(format!(
                "the schema of the source `{}` differs from the one of the training",
                trained.name
            )));
        }
    }
    Ok((read, !trained.is_empty()))
}

pub(crate) struct Prepared {
    pub(crate) snapshot: ArtifactFacetExport,
    pub(crate) root_id: String,
    pub(crate) binding_id: String,
    /// One key for each step that reads the source.
    pub(crate) cohort_keys: Vec<String>,
    pub(crate) cohort: NumericView,
    pub(crate) receipt: NativeActionReceipt,
    pub(crate) sample_ids: Vec<String>,
    /// What the user has to know about the rows that the model reads.
    pub(crate) warnings: Vec<String>,
}

/// The owner export keeps every member, so its complete copy is charged together
/// with retained metadata and resident archive bytes under the supplied budget.
pub(crate) fn complete_owner_snapshot<C: N4aMemberBytes>(
    container: &C,
    budget: N4aMemoryBudget,
) -> ActionResult<(ArtifactFacetExport, Vec<String>)> {
    let metadata = container.metadata();
    let mut ledger = Ledger::new(budget);
    ledger.charge(metadata.retained_bytes())?;
    ledger.charge(container.resident_bytes())?;
    for member in &metadata.manifest().members {
        ledger.charge(member.byte_length)?;
    }
    let inspected = owner_snapshot(container, budget)?;
    let mut members = inspected.states;
    for member in &metadata.manifest().members {
        if members.contains_key(&member.path) {
            continue;
        }
        let bytes = match container.member_bytes(&member.path)? {
            Cow::Borrowed(bytes) => try_copy(bytes)?,
            Cow::Owned(bytes) => bytes,
        };
        members.insert(member.path.clone(), bytes.into());
    }
    Ok((
        ArtifactFacetExport {
            graph: inspected.graph,
            context: inspected.context,
            members,
        },
        inspected.opaque_link_ids,
    ))
}

/// Resolve same-identity references only from already validated embedded owner
/// bytes. The owner rechecks descriptor kind, identity and optional raw hash.
/// No reference fetch, serialized token or fabricated companion is involved.
pub(crate) fn resolve_local_owner_references(
    snapshot: &mut ArtifactFacetExport,
) -> FacetResult<()> {
    resolve_owner_references(&snapshot.graph, &mut snapshot.context)
}

fn resolve_owner_references(
    graph: &ArtifactFacetGraph,
    context: &mut FacetValidationContext<'_>,
) -> FacetResult<()> {
    for artifact in &graph.artifacts {
        let ArtifactFacetStorage::Reference { root_sha256 } = &artifact.storage else {
            continue;
        };
        if artifact.owner != "dag-ml" {
            continue;
        }
        let proof = context
            .owner_proofs
            .values()
            .find(|proof| {
                proof.content_type() == &artifact.content_type
                    && proof.identity() == &artifact.identity
                    && root_sha256
                        .as_ref()
                        .is_none_or(|sha| sha == proof.raw_sha256())
            })
            .cloned()
            .ok_or_else(|| FacetRefusal::UnresolvedOwnerContent {
                artifact_id: artifact.id.clone(),
            })?;
        context.owner_proofs.insert(artifact.id.clone(), proof);
    }
    Ok(())
}

/// Closed native profile shared by actions and the read-only training view:
/// the complete recipe/parameter/graph/owner-state contract, portable-only
/// artifact loading and native controller families. All checks are static and
/// precede any MethodsRuntime loading.
fn validate_closed_native_profile(
    package: &PortablePredictorPackage,
    recipe: &StoredRecipe,
    source_id: &str,
) -> ActionResult<()> {
    let config = recipe.config(&package.template.campaign, source_id);
    validate_package(&config, package)
        .map_err(|detail| mismatch(format!("canonical recipe contract: {detail}")))?;
    if package
        .artifact_bindings
        .iter()
        .any(|b| b.load_mode != ArtifactLoadMode::NativePortable)
    {
        return Err(FacetRefusal::MissingTrust.into());
    }
    Ok(())
}

/// The fit in `container` and its recipe. It trains, predicts and loads nothing.
pub(crate) fn read_stored_training<C: N4aMemberBytes>(
    container: &C,
    budget: N4aMemoryBudget,
) -> ActionResult<StoredTraining> {
    let mut snapshot = owner_snapshot(container, budget)?;
    resolve_owner_references(&snapshot.graph, &mut snapshot.context)?;
    // Export validation also requires proofs for ALL embedded Models/FullRefits,
    // including foreign ones. Require those through the owner's inspection API
    // with the complete graph/context; opaque attachments need no member bytes.
    let required: Vec<_> = snapshot
        .graph
        .artifacts
        .iter()
        .filter(|artifact| {
            matches!(
                artifact.kind,
                ArtifactFacetKind::Model | ArtifactFacetKind::FullRefit
            ) && matches!(artifact.storage, ArtifactFacetStorage::Embedded { .. })
        })
        .map(|artifact| artifact.id.clone())
        .collect();
    if let Some((root, inputs)) = required.split_first() {
        require_facet_operation("inspect", root, inputs, &snapshot.graph, &snapshot.context)?;
    } else {
        validate_artifact_facet_links(&snapshot.graph, &snapshot.context)?;
    }
    let mut stored = stored_training_from_owner_context(
        &snapshot.graph,
        &snapshot.context,
        &snapshot.opaque_link_ids,
    )?;
    if container.metadata().member_digest(RECIPE_MEMBER).is_some() {
        let recipe = container.member_bytes(RECIPE_MEMBER)?;
        stored.recipe = stored.recipe.with_written(Some(&recipe))?;
    } else {
        stored.recipe = stored.recipe.with_written(None)?;
    }
    Ok(stored)
}

/// The validated fit of a model together with the recipe it was trained from.
pub(crate) struct StoredTraining {
    pub(crate) fit: StoredFit,
    /// The source that the recipe names. Empty when it reads several.
    pub(crate) source_id: String,
    pub(crate) recipe: StoredRecipe,
    /// The model that answers, when another model of the recipe reads its predictions.
    pub(crate) inner_output: Option<NodeId>,
}

/// A saved model fitted again without folds. A transfer names its model and keeps the
/// fitted steps in `kept`.
#[derive(Default)]
pub(crate) struct UnscoredRetrain {
    pub(crate) transfer_of: Option<String>,
    pub(crate) kept: crate::methods::KeptStates,
}

impl StoredTraining {
    fn metadata(&self, key: &str) -> Option<&Value> {
        self.fit.plan().campaign.metadata.get(key)
    }

    /// The recipe, with the sources and the repetitions that the model reads.
    pub(crate) fn config(&self) -> Value {
        self.recipe
            .config(&self.fit.plan().campaign, &self.source_id)
    }

    /// `dataset` with the bands of the training in each source, and what the user has to know.
    pub(crate) fn with_training_bands(
        &self,
        dataset: &CheckedDataset,
    ) -> ActionResult<(CheckedDataset, Vec<String>)> {
        let signed = self.metadata("raw_source_schema");
        with_training_bands(
            &self.config(),
            signed.unwrap_or(&Value::Null),
            dataset,
            false,
        )
        .map_err(|e| {
            NativeActionError::Schema(format!(
                "the new data does not match the fitted estimator: {e}"
            ))
        })
    }
}

pub(crate) enum StoredFit {
    /// The refitted winner of a run with folds.
    Scored(Box<PortablePredictorPackage>),
    /// A fit on every row, without folds.
    Unscored(Box<InitialFullRefitPackage>),
}

impl StoredFit {
    /// The package of a fit with folds.
    pub(crate) fn scored(&self) -> ActionResult<&PortablePredictorPackage> {
        match self {
            Self::Scored(package) => Ok(package),
            Self::Unscored(_) => Err(unsupported("this model was fitted without folds")),
        }
    }

    pub(crate) fn plan(&self) -> &ExecutionPlan {
        match self {
            Self::Scored(package) => &package.effective_plan,
            Self::Unscored(package) => &package.effective_plan,
        }
    }

    /// The records of every fitted state, also of those of the folds.
    pub(crate) fn records(&self) -> Vec<&RefitArtifactRecord> {
        match self {
            Self::Scored(package) => package.execution_bundle.refit_artifacts.iter().collect(),
            Self::Unscored(package) => {
                let artifacts = package.artifacts.iter();
                artifacts.map(|artifact| &artifact.record).collect()
            }
        }
    }

    /// The state of every fitted step, without the models of the folds.
    pub(crate) fn states(&self) -> Vec<(&RefitArtifactRecord, &StateBytes)> {
        let states = match self {
            Self::Scored(package) => &package.execution_bundle.raw_artifact_payloads,
            Self::Unscored(package) => &package.raw_artifact_payloads,
        };
        let states = self
            .records()
            .into_iter()
            .filter(|record| record.fold_id.is_none())
            .map(|record| (record, &states[&record.artifact.id]));
        states.collect()
    }

    /// What names the training that made the model.
    pub(crate) fn fingerprint(&self) -> &str {
        match self {
            Self::Scored(package) => &package.training_outcome.outcome_fingerprint,
            Self::Unscored(package) => &package.package_fingerprint,
        }
    }
}

/// The name of the run that made this model.
pub(crate) fn run_of(package: &PortablePredictorPackage) -> &str {
    let id = &package.training_outcome.outcome_id;
    id.strip_prefix("outcome:").unwrap_or(id)
}

/// Shared extraction after complete owner member/proof/link validation.
fn stored_training_from_owner_context(
    graph: &ArtifactFacetGraph,
    context: &FacetValidationContext<'_>,
    opaque_links: &[String],
) -> ActionResult<StoredTraining> {
    if !opaque_links.is_empty() {
        return Err(unsupported("unprovided foreign link validation"));
    }
    let mut models = graph
        .artifacts
        .iter()
        .filter(|a| matches!(a.kind, ArtifactFacetKind::Model));
    let (Some(model), None) = (models.next(), models.next()) else {
        return Err(unsupported("exactly one canonical model artifact"));
    };
    let root_id = model.id.clone();
    let proof = context
        .owner_proofs
        .get(&root_id)
        .ok_or_else(|| mismatch("selected owner proof absent"))?;
    let (campaign, requirements, outputs) =
        match (proof.predictor_package(), proof.initial_refit_package()) {
            (Some(package), _) => {
                package.validate()?;
                let requirements = package.execution_bundle.data_requirements.clone();
                let outputs = package.output_bindings.len();
                (&*package.template.campaign, requirements, outputs)
            }
            (_, Some(package)) => {
                let (campaign, requirements, outputs) = unscored_model_facts(package)?;
                (campaign, requirements, outputs.len())
            }
            _ => {
                return Err(unsupported(
                    "FullRefit/ChildRefit canonical action remains unqualified",
                ))
            }
        };
    let recipe = StoredRecipe::of(campaign)?;
    recipe.requirement(&requirements)?;
    if outputs != 1 {
        return Err(unsupported("exactly one validated output binding"));
    }
    let (_, source_id) = recipe.bindings(campaign)?;
    let config = recipe.config(campaign, source_id);
    let asked = config["source_id"].as_str().unwrap_or_default().to_owned();
    let Some(package) = proof.predictor_package() else {
        let package = proof.initial_refit_package().expect("matched above");
        return Ok(StoredTraining {
            fit: StoredFit::Unscored(Box::new(package.clone())),
            source_id: asked,
            recipe,
            inner_output: None,
        });
    };
    validate_closed_native_profile(package, &recipe, source_id)?;
    let inner = package.run_output_bindings.first();
    Ok(StoredTraining {
        inner_output: inner.map(|_| package.output_bindings[0].node_id.clone()),
        fit: StoredFit::Scored(Box::new(package.clone())),
        source_id: asked,
        recipe,
    })
}

type ModelFacts<'a> = (
    &'a dag_ml_core::CampaignSpec,
    Vec<dag_ml_core::BundleDataRequirement>,
    Vec<(String, Vec<String>)>,
);

/// The same facts from a DAG-ML full refit without folds or score. The producer
/// kept the names of its predictions: they are not the targets of the record.
fn unscored_model_facts(package: &InitialFullRefitPackage) -> ActionResult<ModelFacts<'_>> {
    let campaign = &package.effective_plan.campaign;
    let names = campaign
        .metadata
        .get(PREDICTION_NAMES_METADATA)
        .ok_or_else(|| unsupported("a full refit without declared prediction names"))?;
    let names: Vec<String> = serde_json::from_value(names.clone()).map_err(FacetRefusal::from)?;
    let artifacts = &package.artifacts;
    if artifacts
        .iter()
        .any(|a| a.load_mode != ArtifactLoadMode::NativePortable)
    {
        return Err(FacetRefusal::MissingTrust.into());
    }
    let requirements = campaign.data_bindings.values().flatten().map(|binding| {
        dag_ml_core::BundleDataRequirement {
            node_id: binding.node_id.clone(),
            input_name: binding.input_name.clone(),
            schema_fingerprint: binding.schema_fingerprint.clone(),
            plan_fingerprint: binding.plan_fingerprint.clone(),
            relation_fingerprint: binding.relation_fingerprint.clone(),
            output_representation: binding.output_representation.clone(),
            feature_set_id: binding.feature_set_id.clone(),
            representation_replay_manifest: None,
            representation_compatibility: None,
        }
    });
    let outputs = package.outputs.iter();
    Ok((
        campaign,
        requirements.collect(),
        outputs
            .map(|output| (output.output_id.clone(), names.clone()))
            .collect(),
    ))
}

pub(crate) fn prepare_action(
    container: &OwnedN4a,
    request: &ActionInput<'_>,
) -> ActionResult<Prepared> {
    let binding = container
        .operation_binding(request.entrypoint)
        .map_err(NativeActionError::Operation)?;
    let entry = container
        .manifest()
        .entrypoints
        .iter()
        .find(|e| e.id == request.entrypoint)
        .ok_or(NativeActionError::Operation(
            OperationRefusal::UnknownEntrypoint,
        ))?;
    let missing: Vec<_> = container
        .manifest()
        .required_features
        .iter()
        .chain(&entry.required_features)
        .filter(|feature| !NATIVE_ACTION_FEATURES.contains(&feature.as_str()))
        .cloned()
        .collect();
    if !missing.is_empty() {
        return Err(NativeActionError::Operation(
            OperationRefusal::UnknownRequiredFeatures(missing),
        ));
    }
    let (mut snapshot, opaque_links) = complete_owner_snapshot(container, request.memory_budget)?;
    resolve_local_owner_references(&mut snapshot)?;
    // Includes unrelated/foreign Models; never select a smaller proof map.
    snapshot.validate()?;
    if !opaque_links.is_empty() {
        return Err(unsupported("unprovided foreign link validation"));
    }
    let role = resolve_facet_entrypoint(
        &binding.owner,
        &binding.operation,
        &binding.root.id,
        &entry.input_artifacts,
        entry.requirements.as_ref().map(|r| r.artifact_id.as_str()),
        &snapshot.graph,
        &DATASETS,
    )?;
    let FacetEntrypointRole::ExternalPredict { root_id, .. } = role else {
        return Err(unsupported("an archive predicts new rows only"));
    };
    let proof = snapshot
        .context
        .owner_proofs
        .get(&root_id)
        .ok_or_else(|| mismatch("selected owner proof absent"))?;
    let (campaign, requirements, outputs) =
        match (proof.predictor_package(), proof.initial_refit_package()) {
            (Some(package), _) => {
                package.validate()?;
                (
                    &*package.template.campaign,
                    package.execution_bundle.data_requirements.clone(),
                    package
                        .output_bindings
                        .iter()
                        .map(|output| (output.binding_id.clone(), output.target_names.clone()))
                        .collect::<Vec<_>>(),
                )
            }
            (_, Some(package)) => unscored_model_facts(package)?,
            _ => {
                return Err(unsupported(
                    "FullRefit/ChildRefit canonical action remains unqualified",
                ))
            }
        };
    let recipe = StoredRecipe::of(campaign)?;
    let requirement = recipe.requirement(&requirements)?;
    let [(binding_id, target_names)] = outputs.as_slice() else {
        return Err(unsupported("exactly one validated output binding"));
    };
    let (_, source_id) = recipe.bindings(campaign)?;
    let config = recipe.config(campaign, source_id);
    if config["source_id"] != request.source_id {
        return Err(mismatch("selected source differs from owner binding"));
    }
    // Reuse the existing complete recipe/parameter/graph/owner-state contract.
    if let Some(package) = proof.predictor_package() {
        validate_closed_native_profile(package, &recipe, source_id)?;
    }
    let given = decode_record(request.record, request.memory_budget)?;
    if has_series(&given, request.source_id) {
        (request.runtime)()?;
    }
    let signed = campaign.metadata.get("raw_source_schema");
    let (read, known_schema) = rows_as_read(&config, signed, &given)?;
    if requirement.feature_set_id.as_deref() != Some(read.read.name.as_str())
        || requirement.output_representation != REPRESENTATION_TABULAR_NUMERIC
    {
        return Err(mismatch(
            "IO feature set/representation differs from owner requirement",
        ));
    }
    let dataset = &read.dataset;
    let rows = dataset.rows.of_partition(request.partition);
    if rows.is_empty() {
        return Err(NativeActionError::Record(format!(
            "cannot emit Methods PLS PREDICT cohort: unknown partition `{}`",
            request.partition
        )));
    }
    let sources = sources_of(dataset, &read.read);
    let x = matrix_of(&sources, read.read.presence, &rows).map_err(NativeActionError::Record)?;
    let x = numeric(x);
    // The executing host compares the matrix with this fingerprint of the signed envelope.
    let content = numeric_predict_feature_content_fingerprint(&x)?;
    let relations = relations_of(&described(dataset), &rows);
    let cohort = PredictCohortConstructionRequest {
        role: PredictCohortRole::Inference,
        relations: relations.clone(),
        target_names: target_names.clone(),
        data_content_fingerprint: content.clone(),
        target_content_fingerprint: None,
    }
    .derive()?;
    // DAG-ML compares an unscored model with the fingerprint of its training relations too.
    let relation_fingerprint = match proof.initial_refit_package() {
        Some(_) => requirement.relation_fingerprint.clone(),
        None => Some(
            relations
                .fingerprint()
                .map_err(dag_ml_core::DagMlError::from)?,
        ),
    };
    let envelope = ExternalDataPlanEnvelope {
        schema_version: 2,
        schema_fingerprint: requirement.schema_fingerprint.clone(),
        plan_fingerprint: requirement.plan_fingerprint.clone(),
        relation_fingerprint,
        data_content_fingerprint: Some(content),
        target_content_fingerprint: None,
        coordinator_relations: Some(relations),
        predict_cohort: Some(cohort),
    };
    envelope.validate()?;
    let (binding_id, target_names) = (binding_id.clone(), target_names.clone());
    let names = names_of(dataset, &rows);
    let sample_ids = names.iter().map(ToString::to_string).collect();
    let cohort_keys = requirements.iter().map(|r| r.key()).collect();
    let cohort = NumericView {
        sample_ids: names,
        x,
        y: None,
        target_names,
        y_validity_masks: None,
    };
    let identity = dataset.identity();
    let identity = identity.iter().map(|byte| format!("{byte:02x}"));
    let identity = identity.collect::<String>();
    let schema_validation = match known_schema {
        true => "io_source_schema",
        false => "unavailable",
    };
    let receipt = NativeActionReceipt {
        binding: NativeBindingReceipt {
            container_sha256: binding.container_sha256,
            entrypoint_id: binding.entrypoint_id,
            operation: binding.operation,
            root_id: root_id.clone(),
        },
        record_sha256: sha256(request.record),
        io_content_identity: json!({
            "profile": CONTENT_PROFILE, "algorithm": "sha256", "fingerprint": identity,
        }),
        schema_validation: schema_validation.into(),
        envelope,
        authenticity: "not_established".into(),
    };
    Ok(Prepared {
        snapshot,
        root_id,
        binding_id,
        cohort_keys,
        cohort,
        receipt,
        sample_ids,
        warnings: read.warnings,
    })
}

/// The signed target-free PREDICT request of one validated predictor binding.
pub(crate) fn predict_replay_request(
    predictor: &PortablePredictorPackage,
    binding_id: &str,
    request_id: &str,
) -> ActionResult<TrainingReplayRequest> {
    let requirements = predictor.execution_bundle.data_requirements.iter();
    let envelope_keys = requirements.map(|r| r.key()).collect::<BTreeSet<_>>();
    let mut replay_request = TrainingReplayRequest {
        schema_version: TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
        request_id: request_id.into(),
        source_outcome_fingerprint: predictor.training_outcome.outcome_fingerprint.clone(),
        phase: Phase::Predict,
        data_envelope_keys: envelope_keys.into_iter().collect(),
        output_binding_ids: vec![binding_id.to_string()],
        request_fingerprint: String::new(),
    };
    replay_request.request_fingerprint = replay_request.compute_fingerprint()?;
    Ok(replay_request)
}

pub(crate) fn compose(
    mut fresh: ArtifactFacetExport,
    container_id: &str,
    budget: N4aMemoryBudget,
    attachments: Vec<(N4aArtifact, &'static str, StateBytes)>,
) -> ActionResult<OwnedN4a> {
    let artifacts: Vec<N4aArtifact> =
        serde_json::from_value(json!(fresh.graph.artifacts)).map_err(FacetRefusal::from)?;
    let links: Vec<N4aLink> =
        serde_json::from_value(json!(fresh.graph.links)).map_err(FacetRefusal::from)?;
    // DAG-ML embeds an unscored model as `full_refit`; `model` refers to it.
    let unscored = fresh.context.owner_proofs["model"].initial_refit_package();
    let root_artifact = if unscored.is_some() {
        "full_refit"
    } else {
        "model"
    };
    let entrypoint = N4aEntrypoint {
        id: "predict-external".into(),
        owner: "dag-ml".into(),
        operation: "predict-external".into(),
        root_artifact: root_artifact.into(),
        input_artifacts: vec![],
        required_features: vec!["native-workflow@1".into()],
        requirements: None,
    };
    let mut manifest = N4aManifest {
        schema: N4A_SCHEMA.into(),
        schema_version: 1,
        minimum_reader_version: 1,
        container_id: container_id.into(),
        required_features: vec![],
        physical_profile: N4A_PHYSICAL_PROFILE.into(),
        members: fresh
            .members
            .iter()
            .map(|(path, bytes)| N4aMember {
                path: path.clone(),
                byte_length: bytes.len() as u64,
                sha256: String::new(),
            })
            .collect(),
        artifacts,
        links,
        entrypoints: vec![entrypoint],
    };
    for (artifact, path, bytes) in attachments {
        manifest.artifacts.push(artifact);
        manifest.members.push(N4aMember {
            path: path.into(),
            byte_length: bytes.len() as u64,
            sha256: String::new(),
        });
        fresh.members.insert(path.into(), bytes);
    }
    Ok(write_owner_members(manifest, &fresh.members, budget)?)
}

pub(crate) fn parse_closed_json<T: serde::de::DeserializeOwned>(
    text: &str,
    refusal: &str,
    budget: N4aMemoryBudget,
) -> ActionResult<T> {
    let refuse = |detail: String| {
        NativeActionError::Producer(NativePipelineProducerError::Training(format!(
            "{refusal}: {detail}"
        )))
    };
    scan_owner_json(text.as_bytes(), budget, refuse)?;
    let value = parse_json_value(text).map_err(|e| refuse(e.to_string()))?;
    serde_json::from_value(value).map_err(|e| refuse(e.to_string()))
}

/// What the compiler of a recipe has to know of the rows of a run.
pub(crate) fn training_facts(provider: &RunProvider) -> TrainingFacts {
    let (declared_folds, declared_fold_ids) = provider.listed_folds();
    let rows = provider.relations().records.iter();
    TrainingFacts {
        envelope: provider.external_envelope().clone(),
        relations: provider.relations().clone(),
        feature_set_id: provider.source_id().to_string(),
        source_id: provider.source_id().to_string(),
        target_names: provider.target_names().to_vec(),
        class_labels: provider.class_labels(),
        input_sample_ids: Some(rows.map(|row| row.sample_id.to_string()).collect()),
        declared_folds,
        declared_fold_ids,
    }
}

/// What a model file says of the only source that the model reads. None for several sources: each
/// one has its schema in the entry that names them.
pub(crate) fn raw_source_schema(dataset: &CheckedDataset, source_id: &str) -> Option<Value> {
    let source = dataset.source(source_id)?;
    Some(json!(source.schema()))
}

/// One charged, fallible copy: `archive_bytes` is the caller's and stays borrowed.
fn open_portable(archive_bytes: &[u8], budget: N4aMemoryBudget) -> ActionResult<OwnedN4a> {
    budget.admit(archive_bytes.len() as u64)?;
    Ok(open_owned_n4a_bytes(
        try_copy(archive_bytes)?.into_boxed_slice(),
        budget,
    )?)
}

/// [`n4a_container_view`] of the bytes of a `.n4a` file.
pub fn inspect_n4a(archive_bytes: &[u8], budget: N4aMemoryBudget) -> ActionResult<Value> {
    Ok(n4a_container_view(&open_portable(archive_bytes, budget)?))
}

/// Report-only owner semantics of any opened container. A refusal is reported,
/// never raised: readability is not executability. Unknown owners are opaque.
fn n4a_semantic_report<C: N4aMemberBytes>(container: &C) -> Value {
    let refused = |detail: String| json!({"status": "refused", "detail": detail});
    let report = match inspect_n4a_semantics(container) {
        Ok(report) => report,
        Err(refusal) => return refused(refusal.to_string()),
    };
    let build = || -> Result<Value, serde_json::Error> {
        let mut artifacts = Vec::new();
        for artifact in &report.artifacts {
            artifacts.push(match &artifact.content {
                OwnerContentInspection::Validated {
                    state_members,
                    model_states,
                } => json!({
                    "artifact_id": artifact.artifact_id, "content": "validated",
                    "state_members": serde_json::to_value(state_members)?,
                    "model_states": serde_json::to_value(model_states)?,
                }),
                OwnerContentInspection::Opaque => {
                    json!({"artifact_id": artifact.artifact_id, "content": "opaque"})
                }
                OwnerContentInspection::Unresolved => {
                    json!({"artifact_id": artifact.artifact_id, "content": "unresolved"})
                }
            });
        }
        let entrypoints: Vec<Value> = report
            .entrypoints
            .iter()
            .map(|entry| match &entry.content {
                Ok(()) => json!({"entrypoint_id": entry.entrypoint_id, "content": "resolved"}),
                Err(refusal) => json!({
                    "entrypoint_id": entry.entrypoint_id, "content": "refused",
                    "detail": refusal.to_string(),
                }),
            })
            .collect();
        Ok(json!({
            "status": "report_only", "artifacts": artifacts,
            "links": serde_json::to_value(&report.links)?,
            "opaque_link_ids": report.opaque_link_ids, "entrypoints": entrypoints,
        }))
    };
    build().unwrap_or_else(|error| refused(error.to_string()))
}

/// Static owner view of native training evidence. Containers outside the closed
/// native-produced model shape report `not_available`; they remain readable.
fn n4a_training_view_report<C: N4aMemberBytes>(container: &C) -> Value {
    // The native profile always carries a dag-ml owned Model artifact (the owner
    // test used throughout this module). Without one the manifest is outside the
    // closed native model shape, so no training owner data is scanned or parsed.
    let native_shape = container
        .metadata()
        .manifest()
        .artifacts
        .iter()
        .any(|a| a.owner == "dag-ml" && matches!(a.kind, ArtifactKind::Model));
    if !native_shape {
        return json!({
            "status": "not_available",
            "detail": "no dag-ml model artifact: outside the native-produced model profile",
        });
    }
    let budget = container.metadata().memory_budget();
    let stored = read_stored_training(container, budget);
    let read = stored.and_then(|stored| {
        let package = stored.fit.scored()?;
        Ok(json!({
            "status": "readable", "source_id": stored.source_id,
            "run_id": run_of(package),
            "selected_variant_id": package.execution_bundle.selected_variant_id,
            "outcome_fingerprint": package.training_outcome.outcome_fingerprint,
        }))
    });
    match read {
        Ok(view) => view,
        Err(refusal) => json!({"status": "not_available", "detail": refusal.to_string()}),
    }
}

/// Generic, owner-neutral view of any opened canonical container.
///
/// This is the one source of the `inspect_n4a` report body: storage identity,
/// the exact typed manifest, report-only owner semantics and the optional native
/// training view. It loads no runtime, deserializes no host payload and grants
/// no operation, so `executability` is always `not_evaluated`. Unknown owners
/// stay `opaque`. On a file handle, only member bytes the owner reports need are
/// read, each verified by that read; a failed read is a reported refusal.
pub fn n4a_container_view<C: N4aMemberBytes>(container: &C) -> Value {
    storage_view(
        container.metadata(),
        n4a_semantic_report(container),
        n4a_training_view_report(container),
    )
}

/// The view of a host that retains its own source and scanned only the metadata.
/// No member bytes were read, so owner reports are honestly `not_evaluated`.
pub fn n4a_metadata_view(metadata: &N4aMetadata) -> Value {
    let unread = json!({
        "status": "not_evaluated",
        "detail": "member bytes of this external source were not read",
    });
    storage_view(metadata, unread.clone(), unread)
}

fn storage_view(metadata: &N4aMetadata, semantics: Value, training_view: Value) -> Value {
    let inspection = metadata.inspect();
    json!({
        "readability": {
            "storage": "verified",
            "container_sha256": inspection.receipt.container_sha256,
            "manifest_sha256": inspection.receipt.manifest_sha256,
            "byte_length": inspection.receipt.byte_length,
            "manifest": inspection.manifest,
            "required_features": inspection.required_features,
            "semantics": semantics,
            "training_view": training_view,
        },
        "executability": "not_evaluated",
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "n4a_owner_portable_tests.rs"]
mod tests;
