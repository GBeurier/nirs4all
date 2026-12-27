//! Typed IO `DatasetPackage` provider, free of any Methods runtime or file IO.
//!
//! IO remains the authority for package materialization and numeric buffers;
//! DAG-ML remains the authority for folds, training, selection and replay.
//! This adapter is compiled into the native crate and, through
//! `n4a_owner_portable`, into `wasm-native`; each crate uses a subset of it.
#![allow(dead_code)]

use crate::methods::ShownSteps;
use crate::methods_contracts::{
    Domain, DomainMode, FeatureAxis, FitDeclarations, MethodsDatasetOperands, NativePipelineRecipe,
    NotGiven, SourceColumns,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use dag_ml_core::{
    data_binding_requirement_key, BundleDataRequirement, ConformalCalibrationTruth, ControllerId,
    DataBinding, DataMaterializationRequest, DataProviderViewSpec, DataViewRequest,
    EntityUnitLevel, ExternalDataPlanEnvelope, FoldAssignment, FoldId, FoldPartitionMode, FoldSet,
    HandleKind, HandleRef, NumericMatrix, NumericView, NumericViewData, NumericViewRequest, Phase,
    RuntimeDataProvider, SampleId, SampleRelation, SampleRelationSet, TrainingDataIdentity,
    TrainingReplayOutcome,
};
use dag_ml_data_crate::{
    CoordinatorDataMaterializationRequest, CoordinatorHandleKind, DataView, SampleId as IoSampleId,
    SourceId as IoSourceId,
};
use dag_ml_data_provider_crate::DagMlDataProvider;
use nirs4all_io_core::materialize::PayloadBlock;
use nirs4all_io_dagml::{methods_pls_predict_cohort, DatasetPackage, PackageProvider};

/// The folds that a request lists, each in the form of a DAG-ML `FoldAssignment`.
pub(crate) fn listed_folds(
    folds: Option<&serde_json::Value>,
) -> Result<Option<Vec<FoldAssignment>>, String> {
    let folds = folds.map(serde::Deserialize::deserialize).transpose();
    folds.map_err(|e: serde_json::Error| format!("folds: {e}"))
}

/// How many rows without a prediction a warning names.
const UNPLACED_ROWS_SHOWN: usize = 5;

/// The training and validation row positions of each fold.
type FoldPositions = Vec<(Vec<i64>, Vec<i64>)>;

/// Some rows of the dataset, for every node, variant and fold that reads them in this phase.
#[derive(Clone, Debug, PartialEq)]
struct ViewSlot {
    phase: Phase,
    view: DataProviderViewSpec,
    handle: HandleRef,
}

/// IO keeps the identities of the rows for each handle, so the same rows have one handle. The
/// rows never change, and every binding of this provider reads its only source.
#[derive(Default)]
struct ProviderHandles {
    data: Option<HandleRef>,
    views: Vec<ViewSlot>,
}

impl ProviderHandles {
    fn view(&self, phase: Phase, view: &DataProviderViewSpec) -> Option<&HandleRef> {
        let mut slots = self.views.iter();
        let slot = slots.find(|slot| slot.phase == phase && slot.view == *view);
        slot.map(|slot| &slot.handle)
    }
}

/// Complete row-major IO buffers of one training cohort, aligned by the caller's
/// sample identities. `y` holds one column per IO target, in target-name order.
pub(crate) struct ProviderTrainingMatrices {
    pub(crate) x: NumericMatrix,
    pub(crate) y: NumericMatrix,
}

fn feature_matrix<'a>(
    package: &'a DatasetPackage,
    source_id: &str,
) -> Option<&'a nirs4all_io_core::materialize::FeatureMatrix> {
    package
        .partitions
        .get("train")
        .or_else(|| package.partitions.values().next())?
        .payloads
        .iter()
        .find_map(|(_, payload)| match payload {
            PayloadBlock::FeatureMatrix(matrix) if matrix.source_id == source_id => Some(matrix),
            _ => None,
        })
}

/// Put the relations, which IO sorts by ID, in the row order of the dataset: the
/// sample IDs that IO audited or, for a package read from files, its ID column.
fn sort_by_input_rows(
    package: &DatasetPackage,
    relations: &mut SampleRelationSet,
) -> Result<(), String> {
    let mut audits = package.audits.iter();
    let audited = audits.find_map(|audit| audit.get("input_sample_ids"));
    let rows: Vec<String> = if let Some(ids) = audited {
        serde_json::from_value(ids.clone()).map_err(|error| error.to_string())?
    } else {
        let name = package.identity.sample_id.as_ref();
        let name = name.ok_or("the dataset has no sample ID column")?;
        let blocks = package.partitions.values().flat_map(|part| &part.payloads);
        blocks
            .filter_map(|(_, block)| match block {
                PayloadBlock::MetadataTable(table) => table.frame.column(name),
                _ => None,
            })
            .flat_map(|column| column.values.iter().map(|cell| cell.to_str_scalar()))
            .collect()
    };
    let positions: BTreeMap<_, usize> = rows.iter().map(String::as_str).zip(0..).collect();
    let records = &mut relations.records;
    let ids: BTreeSet<_> = records.iter().map(|r| r.sample_id.as_str()).collect();
    if [positions.len(), records.len()] != [rows.len(); 2] || !positions.keys().eq(&ids) {
        return Err("the sample IDs of the dataset must name each relation exactly once".into());
    }
    records.sort_by_key(|record| positions[record.sample_id.as_str()]);
    Ok(())
}

/// Add the source named by `fit_inputs.target_source` to the operands, as the
/// training rows of a paired domain. The rows are joined by sample ID. Other
/// recipes keep `operands` unchanged.
pub(crate) fn bind_reference_source(
    package: &DatasetPackage,
    record: &serde_json::Value,
    source_id: &str,
    recipe: &NativePipelineRecipe,
    operands: Option<MethodsDatasetOperands>,
) -> Result<Option<MethodsDatasetOperands>, String> {
    let Some(position) = recipe.target_source()? else {
        return Ok(operands);
    };
    let names = record["dataset"]["sources"]
        .as_array()
        .map(|sources| {
            sources
                .iter()
                .map(|s| s["name"].as_str())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let [Some(first), Some(second)] = names.as_slice() else {
        return Err("target_source requires a dataset with exactly two sources".into());
    };
    let reference = [*first, *second][position];
    if reference == source_id {
        return Err(format!(
            "target_source {position} is `{source_id}`, the source of the features"
        ));
    }
    let (other, _) =
        nirs4all_io_core::public_dataset::masked_matrix_dataset_package(record, reference)?;
    let rows = methods_pls_predict_cohort(&other.to_assembled(), "train", reference)
        .map_err(|error| error.to_string())?;
    let headers = |package, source| {
        feature_matrix(package, source)
            .map(|matrix| matrix.headers.clone())
            .ok_or("the paired source has no feature names")
    };
    let (features, own) = (headers(package, source_id)?, headers(&other, reference)?);
    // Instruments with as many channels are compared channel by channel, whatever
    // the two name them. Equal names in another order are matched by name.
    let same_names = features.iter().collect::<BTreeSet<_>>() == own.iter().collect();
    let feature_ids = if own.len() == features.len() && !same_names {
        features
    } else {
        own
    };
    let domain = Domain {
        mode: DomainMode::Paired,
        feature_ids,
        rows: rows
            .sample_ids
            .iter()
            .cloned()
            .zip(rows.values.chunks(rows.cols).map(<[f64]>::to_vec))
            .collect(),
        origins: BTreeMap::new(),
    };
    let mut operands = operands.unwrap_or_default();
    let name = FitDeclarations::source_domain(position);
    if operands.domains.insert(name.clone(), domain).is_some() {
        return Err(format!("domain `{name}` is reserved for target_source"));
    }
    Ok(Some(operands))
}

/// Runtime adapter over one exact numeric source selected from an IO package.
///
/// The adapter does not own or reinterpret feature buffers. It forwards every
/// scheduler-created identity view to IO's `PackageProvider`, projects the
/// resulting typed `f64` block, and releases all provider handles explicitly.
pub struct DatasetPackageMethodsProvider {
    pub(crate) provider: PackageProvider,
    pub(crate) operands: Arc<MethodsDatasetOperands>,
    external_envelope: ExternalDataPlanEnvelope,
    pub(crate) relations: SampleRelationSet,
    dataset_rows: SampleRelationSet,
    /// Declared rows and operands that training does not use, for the outcome.
    warnings: Vec<String>,
    source_id: String,
    pub(crate) declares_folds: bool,
    /// The training rows that take no part in the run.
    left_out: BTreeSet<SampleId>,
    /// The folds that the request lists by sample ID.
    listed_folds: Vec<FoldAssignment>,
    /// The samples of the dataset that each source lacks.
    absent: BTreeMap<String, BTreeSet<String>>,
    target_masks: Option<BTreeMap<String, Vec<bool>>>,
    /// The masks of the rows outside the training scope.
    other_masks: BTreeMap<String, Vec<bool>>,
    /// The class names that IO gave to the codes of each target, for text classes only.
    categories: Vec<Vec<String>>,
    /// What to say about the classes that only test rows have.
    test_classes: Vec<String>,
    /// Test rows that a step of this run cannot compute, for all its providers.
    handles: Mutex<ProviderHandles>,
    /// What the charts of the recipe show.
    pub(crate) shown: Option<Arc<ShownSteps>>,
    #[cfg(test)]
    pub(crate) training_views: Mutex<Vec<(Phase, DataProviderViewSpec)>>,
}

impl DatasetPackageMethodsProvider {
    /// Select one source from a dense numeric package. Fusion, N-D tensors and
    /// named processing stacks remain fail-closed in the IO owner.
    pub fn new(package: &DatasetPackage, source_id: &str) -> Result<Self, String> {
        let result = Self::from_package(package, source_id, false, false, None)?;
        result.require_complete_targets()?;
        Ok(result)
    }

    /// Only a recipe of the DSL trains with the copies that a dataset has.
    pub(crate) fn refuse_copies(self) -> Result<Self, String> {
        match self.operands.copies.len() {
            0 => Ok(self),
            count => Err(format!(
                "{count} rows of the dataset are copies of others (`copy_of`), which only a \
                 recipe of the DSL reads: write the recipe as a DSL, or leave the copies out"
            )),
        }
    }

    pub(crate) fn require_complete_targets(&self) -> Result<(), String> {
        if self.partial_target_masks().is_some() {
            return Err("Legacy complete-target workflow refuses partial target masks".into());
        }
        Ok(())
    }

    /// Native target masks of a record with at least one unobserved target cell.
    fn partial_target_masks(&self) -> Option<&BTreeMap<String, Vec<bool>>> {
        self.target_masks
            .as_ref()
            .filter(|rows| rows.values().any(|row| row.contains(&false)))
    }

    pub(crate) fn for_product_pipeline(
        package: &DatasetPackage,
        source_id: &str,
        classification: bool,
    ) -> Result<Self, String> {
        Self::from_package(package, source_id, classification, true, None)
    }

    /// Training rows of `recipe`, with the reference source that its steps
    /// fit against. `record` is the IO record that `package` was made from.
    pub(crate) fn for_recipe(
        package: &DatasetPackage,
        record: &serde_json::Value,
        source_id: &str,
        recipe: &NativePipelineRecipe,
    ) -> Result<Self, String> {
        let classification = recipe
            .steps
            .last()
            .is_some_and(|step| step.role == "classifier");
        let operands = bind_reference_source(package, record, source_id, recipe, None)?;
        Self::from_package(package, source_id, classification, true, operands)
    }

    pub(crate) fn from_package(
        package: &DatasetPackage,
        source_id: &str,
        classification: bool,
        training_scope: bool,
        supplied: Option<MethodsDatasetOperands>,
    ) -> Result<Self, String> {
        let provider = PackageProvider::from_package_source;
        let classification = Some(classification);
        Self::build(
            package,
            source_id,
            classification,
            training_scope,
            supplied,
            provider,
        )?
        .refuse_copies()
    }

    /// A package that this call has just made from its IO record. Data-only operations
    /// accept either IO task and may omit the target block.
    pub(crate) fn for_operation(
        package: &DatasetPackage,
        source_id: &str,
        model_classification: Option<bool>,
        training_scope: bool,
        supplied: Option<MethodsDatasetOperands>,
    ) -> Result<Self, String> {
        let provider = PackageProvider::from_built_source;
        Self::build(
            package,
            source_id,
            model_classification,
            training_scope,
            supplied,
            provider,
        )
    }

    fn build(
        package: &DatasetPackage,
        source_id: &str,
        model_classification: Option<bool>,
        training_scope: bool,
        supplied: Option<MethodsDatasetOperands>,
        provider: fn(
            &DatasetPackage,
            &str,
        ) -> Result<PackageProvider, nirs4all_io_core::spec::SpecError>,
    ) -> Result<Self, String> {
        let classification = model_classification.unwrap_or(package.task_type == "classification");
        if package.task_type
            != if classification {
                "classification"
            } else {
                "regression"
            }
        {
            return Err(format!(
                "Core native pipeline role/task_type disagree, got `{}`",
                package.task_type
            ));
        }
        let provider = provider(package, source_id).map_err(|error| error.to_string())?;
        if model_classification.is_some()
            && (provider.target_names().is_empty() || provider.target_ids().is_empty())
        {
            return Err("the dataset has no target that is a number. Give the targets with the data, or name their column of the file in `target_column`".to_string());
        }
        let mut relations = convert_relations(
            provider
                .envelope()
                .coordinator_relations
                .as_ref()
                .ok_or("Core Methods package training requires coordinator relations")?,
        )?;
        sort_by_input_rows(package, &mut relations)?;
        let mut content = provider.envelope().data_content_fingerprint.clone();
        if let Some(values) = &supplied {
            use sha2::{Digest, Sha256};
            let identity = serde_json::to_vec(&(&content, values)).map_err(|e| e.to_string())?;
            content = Some(format!("{:x}", Sha256::digest(identity)));
        }
        let mut operands = supplied.unwrap_or_default();
        if let Some(source) = feature_matrix(package, source_id) {
            if !operands.feature_ids.is_empty() && operands.feature_ids != source.headers {
                return Err("provider feature IDs disagree with IO".into());
            }
            operands.feature_ids = source.headers.clone();
            for axis in &source.axes {
                if let (Some(unit), Some(coords)) =
                    (axis["unit"].as_str(), axis["coordinates"].as_array())
                {
                    if coords.len() == source.headers.len() && coords.iter().all(|v| v.is_number())
                    {
                        if operands.axis.is_some() {
                            return Err("ambiguous feature axis".into());
                        }
                        operands.axis = Some(FeatureAxis {
                            unit: unit.into(),
                            coordinates: source
                                .headers
                                .iter()
                                .cloned()
                                .zip(coords.iter().map(|v| v.as_f64().unwrap()))
                                .collect(),
                        });
                    }
                }
            }
        }
        operands.prepare(&relations).map_err(|e| e.to_string())?;
        let train = package.partitions.get("train").filter(|_| classification);
        for (_, block) in train.into_iter().flat_map(|part| &part.payloads) {
            if let PayloadBlock::TargetTable(table) = block {
                for (column, name) in table.headers.iter().enumerate() {
                    let cells = table.matrix.data.iter().zip(&table.matrix.validity);
                    let cells = cells.skip(column).step_by(table.headers.len());
                    let mut labels: Vec<_> = cells.filter(|c| *c.1).map(|c| *c.0).collect();
                    labels.sort_by(f64::total_cmp);
                    labels.dedup();
                    operands.classes.insert(name.clone(), labels);
                }
            }
        }
        let mut categories = vec![Vec::new(); provider.target_names().len()];
        let blocks = package.partitions.values().flat_map(|part| &part.payloads);
        for (_, block) in blocks {
            if let PayloadBlock::TargetTable(table) = block {
                for (names, header) in categories.iter_mut().zip(&table.headers) {
                    if let Some(book) = table.categorical.get(header) {
                        *names = serde_json::from_value(book["categories"].clone())
                            .map_err(|error| error.to_string())?;
                    }
                }
            }
        }
        for (names, target) in categories.iter().zip(provider.target_names()) {
            let trained = operands.classes.get(target).into_iter().flatten();
            if !names.is_empty() && !trained.enumerate().all(|(i, code)| *code == i as f64) {
                return Err(format!(
                    "the training classes of `{target}` are not numbered first"
                ));
            }
        }
        let mut test_classes = Vec::new();
        let tests = package.partitions.get("test");
        for (_, block) in tests.into_iter().flat_map(|part| &part.payloads) {
            if let PayloadBlock::TargetTable(table) = block {
                for (column, target) in table.headers.iter().enumerate() {
                    let Some(trained) = operands.classes.get(target) else {
                        continue;
                    };
                    let cells = table.matrix.data.iter().zip(&table.matrix.validity);
                    let cells = cells.skip(column).step_by(table.headers.len());
                    let new = cells.filter(|(code, known)| **known && !trained.contains(code));
                    let mut new = Vec::from_iter(new.map(|(code, _)| *code));
                    new.sort_by(f64::total_cmp);
                    let place = provider.target_names().iter().position(|one| one == target);
                    let names = place.map(|place| &categories[place]);
                    for rows in new.chunk_by(|one, other| one == other) {
                        let name = names.and_then(|names| names.get(rows[0] as usize));
                        let name = name.cloned().unwrap_or_else(|| rows[0].to_string());
                        let (s, have) = [("s", "have"), ("", "has")][usize::from(rows.len() == 1)];
                        test_classes.push(format!(
                            "{} test row{s} {have} the class `{name}` of `{target}`, which no training row has: no model can predict it, so each prediction there is wrong",
                            rows.len()
                        ));
                    }
                }
            }
        }
        let dataset_rows = relations.clone();
        let mut other_masks = BTreeMap::new();
        let mut target_masks = None;
        let mut warnings = package.warnings.clone();
        for audit in &package.audits {
            if let Some(mask) = audit.get("target_mask").filter(|mask| !mask.is_null()) {
                let ids: Vec<String> = serde_json::from_value(audit["input_sample_ids"].clone())
                    .map_err(|e| e.to_string())?;
                let rows = mask["values"]
                    .as_array()
                    .ok_or("Invalid native target mask rows")?;
                if rows.len() != ids.len() {
                    return Err("Native mask/sample dimensions disagree".into());
                }
                let mut keyed = BTreeMap::new();
                for (id, row) in ids.into_iter().zip(rows) {
                    let cells = if let Some(value) = row.as_bool() {
                        vec![value]
                    } else {
                        row.as_array()
                            .ok_or("Invalid native target mask row")?
                            .iter()
                            .map(|value| value.as_bool().ok_or("Invalid native target mask cell"))
                            .collect::<Result<Vec<_>, _>>()?
                    };
                    if cells.len() != provider.target_names().len()
                        || keyed.insert(id, cells).is_some()
                    {
                        return Err("Native target mask schema or identity mismatch".into());
                    }
                }
                if keyed.len() != relations.records.len()
                    || relations
                        .records
                        .iter()
                        .any(|r| !keyed.contains_key(r.sample_id.as_str()))
                {
                    return Err("Native target mask identities disagree with provider".into());
                }
                target_masks = Some(keyed);
            }
        }
        if training_scope {
            for record in &relations.records {
                let partitions: Vec<_> = record
                    .tags
                    .iter()
                    .filter(|tag| tag.starts_with("partition:"))
                    .map(String::as_str)
                    .collect();
                if !matches!(
                    partitions.as_slice(),
                    ["partition:train" | "partition:test" | "partition:predict"]
                ) {
                    return Err("Native training requires one train, test or predict partition tag per relation".into());
                }
            }
            // IO keeps the complete record. Only the external training contract
            // is scoped; mask identities were validated against all rows above.
            // DAG-ML requires sorted warnings.
            for partition in ["predict", "test"] {
                let tag = format!("partition:{partition}");
                let rows = relations
                    .records
                    .iter()
                    .filter(|record| record.tags.contains(&tag))
                    .count();
                if rows > 0 {
                    warnings.push(format!(
                        "not predicted during training: {rows} rows of the `{partition}` partition"
                    ));
                }
            }
            warnings.sort();
            relations
                .records
                .retain(|record| record.tags.iter().any(|tag| tag == "partition:train"));
            if relations.records.is_empty() {
                return Err("Native training requires at least one train relation".into());
            }
            if let Some(masks) = &mut target_masks {
                let train_ids: BTreeSet<_> = relations
                    .records
                    .iter()
                    .map(|record| record.sample_id.as_str())
                    .collect();
                let (train, other) = std::mem::take(masks)
                    .into_iter()
                    .partition(|(id, _)| train_ids.contains(id.as_str()));
                *masks = train;
                other_masks = other;
            }
        }
        // A copy is in no relation, so no fold, split or score can read it.
        for row in relations.records.iter().filter(|row| row.is_augmented) {
            let copied = row.origin_sample_id.clone();
            let copied = copied.ok_or("a copy names no row of the dataset")?;
            operands.copies.insert(row.sample_id.clone(), copied);
        }
        relations.records.retain(|row| !row.is_augmented);
        let relation_fingerprint = relations.fingerprint().map_err(|error| error.to_string())?;
        let mut external_envelope = ExternalDataPlanEnvelope {
            schema_version: 1,
            schema_fingerprint: provider.envelope().schema_fingerprint.clone(),
            plan_fingerprint: provider.envelope().plan_fingerprint.clone(),
            relation_fingerprint: Some(relation_fingerprint),
            data_content_fingerprint: content,
            target_content_fingerprint: provider.envelope().target_content_fingerprint.clone(),
            coordinator_relations: Some(relations.clone()),
            predict_cohort: None,
        };
        if let Some(masks) = &target_masks {
            use sha2::{Digest, Sha256};
            let identity = serde_json::to_vec(&serde_json::json!({"target_content_fingerprint":external_envelope.target_content_fingerprint,"target_names":provider.target_names(),"observed_by_sample":masks})).map_err(|e|e.to_string())?;
            external_envelope.target_content_fingerprint =
                Some(format!("{:x}", Sha256::digest(identity)));
        }
        external_envelope
            .validate()
            .map_err(|error| error.to_string())?;
        Ok(Self {
            provider,
            operands: Arc::new(operands),
            external_envelope,
            relations,
            dataset_rows,
            warnings,
            source_id: source_id.to_string(),
            declares_folds: !package.folds.is_empty(),
            left_out: BTreeSet::new(),
            listed_folds: Vec::new(),
            absent: BTreeMap::new(),
            target_masks,
            other_masks,
            categories,
            test_classes,
            handles: Mutex::new(ProviderHandles::default()),
            shown: None,
            #[cfg(test)]
            training_views: Mutex::new(Vec::new()),
        })
    }

    /// Let the models of the folds and the final model predict the `test` rows, for
    /// their scores only: no fit and no selection reads them. A row with a hidden
    /// target is predicted and takes no part in the score of this target. The rows of
    /// `unplaced`, each with its reason, have no prediction.
    pub(crate) fn with_test_rows(
        mut self,
        unplaced: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let tagged = |tag: &str| tag == "partition:test";
        let mut rows = self.dataset_rows.clone();
        rows.records
            .retain(|row| row.tags.iter().any(|tag| tagged(tag)));
        let hidden = |row: &SampleRelation| {
            let mask = self.other_masks.get(row.sample_id.as_str());
            mask.is_some_and(|mask| mask.contains(&false))
        };
        let all = rows.records.len();
        rows.records
            .retain(|row| !unplaced.contains_key(row.sample_id.as_str()));
        if !unplaced.is_empty() {
            let shown = unplaced.iter().take(UNPLACED_ROWS_SHOWN);
            let mut shown = Vec::from_iter(shown.map(|(id, why)| format!("{id} ({why})")));
            if unplaced.len() > shown.len() {
                shown.push(format!("and {} more", unplaced.len() - shown.len()));
            }
            self.warnings.push(format!(
                "{} of {all} test rows have no prediction and are left out of the test scores: {}",
                unplaced.len(),
                shown.join(", ")
            ));
            self.warnings.sort();
        }
        if rows.records.is_empty() {
            return Ok(self);
        }
        let (all, hidden) = (
            rows.records.len(),
            rows.records.iter().filter(|r| hidden(r)),
        );
        let hidden = hidden.count();
        let cohort = dag_ml_core::PredictCohort::from_relations(
            dag_ml_core::PredictCohortRole::ExternalTest,
            rows,
            self.provider.target_names().to_vec(),
            self.external_envelope
                .data_content_fingerprint
                .clone()
                .ok_or("the dataset has no content fingerprint")?,
            self.external_envelope.target_content_fingerprint.clone(),
        )
        .map_err(|error| error.to_string())?;
        if let Some(masks) = &mut self.target_masks {
            masks.append(&mut self.other_masks);
        }
        self.external_envelope.schema_version = 2;
        self.external_envelope.predict_cohort = Some(cohort);
        self.external_envelope
            .validate()
            .map_err(|error| error.to_string())?;
        self.warnings
            .retain(|warning| !warning.ends_with("rows of the `test` partition"));
        if hidden > 0 {
            self.warnings.push(format!(
                "{hidden} of {all} test rows have a target without a value: they are predicted and \
                 left out of the test score of this target"
            ));
        }
        self.warnings.append(&mut self.test_classes);
        self.warnings.sort();
        Ok(self)
    }

    /// The sources whose columns stand side by side in the matrix.
    /// `absent` has the samples that each one lacks.
    pub(crate) fn with_sources(
        mut self,
        sources: &[SourceColumns],
        absent: &BTreeMap<String, BTreeSet<String>>,
    ) -> Self {
        Arc::make_mut(&mut self.operands).sources = sources.to_vec();
        self.absent.clone_from(absent);
        self
    }

    /// What the operators of a host have to know of the rows: the columns that the user did not
    /// give with them, and the groups that no fold reads.
    pub(crate) fn with_known_rows(
        mut self,
        not_given: &NotGiven,
        unread_groups: &BTreeMap<String, String>,
    ) -> Self {
        let operands = Arc::make_mut(&mut self.operands);
        operands.not_given = not_given.clone();
        operands.unread_groups.clone_from(unread_groups);
        self
    }

    /// The training samples that each source lacks.
    pub(crate) fn absent_training_samples(&self) -> BTreeMap<String, BTreeSet<SampleId>> {
        let of = |lacking: &BTreeSet<String>| {
            let rows = self.relations.records.iter().map(|row| &row.sample_id);
            let rows = rows.filter(|id| lacking.contains(id.as_str()));
            rows.cloned().collect::<BTreeSet<_>>()
        };
        let absent = self
            .absent
            .iter()
            .map(|(name, rows)| (name.clone(), of(rows)));
        absent.filter(|(_, rows)| !rows.is_empty()).collect()
    }

    /// Report operands that no step reads. The run ignores them.
    pub(crate) fn with_unused_operands(mut self, names: &[String]) -> Self {
        if !names.is_empty() {
            self.warnings.push(format!(
                "not used by any pipeline step: operands {}",
                names.join(", ")
            ));
            self.warnings.sort();
        }
        self
    }

    /// Leave training rows out of the run, each with its reason. The folds that the dataset
    /// declares keep their other rows.
    pub(crate) fn without_rows(
        mut self,
        package: &DatasetPackage,
        reasons: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let reason = |row: &SampleRelation| reasons.get(row.sample_id.as_str());
        let rows = &mut self.relations.records;
        let declared = rows.len();
        let named = rows.iter().map(|row| (&row.observation_id, &row.sample_id));
        let named = named.collect::<BTreeMap<_, _>>();
        let mut folds = Vec::new();
        for (index, fold) in package.fold_provenance.iter().enumerate() {
            let ids = |rows: &[String]| {
                let row = |id: &String| named.iter().find(|(row, _)| row.as_str() == id);
                let found = rows.iter().filter_map(row).map(|(_, sample)| *sample);
                let kept = found.filter(|sample| !reasons.contains_key(sample.as_str()));
                kept.cloned().collect::<Vec<_>>()
            };
            folds.push(FoldAssignment {
                fold_id: FoldId::new(format!("fold:declared:{index}"))
                    .map_err(|e| e.to_string())?,
                train_sample_ids: ids(&fold.train_observation_ids),
                validation_sample_ids: ids(&fold.validation_observation_ids),
                metadata: BTreeMap::new(),
            });
        }
        let mut counts = BTreeMap::<&str, usize>::new();
        for row in rows.iter() {
            if let Some(reason) = reason(row) {
                *counts.entry(reason).or_default() += 1;
                self.left_out.insert(row.sample_id.clone());
            }
        }
        if self.left_out.is_empty() {
            if self.renames_folds() {
                self.listed_folds = folds;
            }
            return Ok(self);
        }
        let counts = counts.iter().map(|(why, count)| format!("{count} {why}"));
        let counts = counts.collect::<Vec<_>>().join(", ");
        rows.retain(|row| !self.left_out.contains(&row.sample_id));
        if let Some(masks) = &mut self.target_masks {
            masks.retain(|id, _| !reasons.contains_key(id));
        }
        if rows.is_empty() {
            return Err(format!(
                "no training row can take part in the run: {counts}"
            ));
        }
        self.warnings.push(format!(
            "{} of {declared} training rows take no part in the run: {counts}",
            self.left_out.len()
        ));
        self.warnings.sort();
        self.listed_folds = folds;
        self.relations_changed()?;
        Ok(self)
    }

    /// Write the training rows that are left in the identity of the data.
    fn relations_changed(&mut self) -> Result<(), String> {
        let fingerprint = self.relations.fingerprint().map_err(|e| e.to_string())?;
        self.external_envelope.relation_fingerprint = Some(fingerprint);
        self.external_envelope.coordinator_relations = Some(self.relations.clone());
        let checked = self.external_envelope.validate();
        checked.map_err(|e| e.to_string())
    }

    /// Whether the folds of the dataset are in `listed_folds`, without the rows left out.
    pub(crate) fn renames_folds(&self) -> bool {
        !self.left_out.is_empty() || !self.operands.copies.is_empty()
    }

    /// Train on the folds that the request lists. A row may be validated several times or
    /// never. A row that no fold names leaves the training cohort.
    pub(crate) fn with_folds(mut self, folds: Option<Vec<FoldAssignment>>) -> Result<Self, String> {
        let Some(folds) = folds else {
            return Ok(self);
        };
        if self.declares_folds {
            return Err("the folds are given twice: in `folds` and in the dataset".into());
        }
        let mut set = FoldSet {
            id: "request:folds".into(),
            sample_ids: Vec::new(),
            folds,
            sample_groups: BTreeMap::new(),
            partition_mode: FoldPartitionMode::Resampled,
            train_exclusion: Default::default(),
            target_missing_sample_ids: Vec::new(),
        };
        if set.folds.is_empty() {
            return Err("`folds` lists no folds".into());
        }
        let mut named = BTreeSet::new();
        for fold in &mut set.folds {
            let kept = |id: &SampleId| !self.left_out.contains(id);
            fold.train_sample_ids.retain(kept);
            fold.validation_sample_ids.retain(kept);
            named.extend(fold.train_sample_ids.iter().cloned());
            named.extend(fold.validation_sample_ids.iter().cloned());
        }
        let declared = self.relations.records.len();
        self.keep_rows(&named)?;
        let rows = &self.relations.records;
        let known: BTreeSet<_> = rows.iter().map(|row| &row.sample_id).collect();
        if let Some(id) = named.iter().find(|id| !known.contains(id)) {
            return Err(format!(
                "a fold names `{id}`, which is not a training row of the dataset"
            ));
        }
        let left_out = declared - rows.len();
        set.sample_ids = named.into_iter().collect();
        set.validate().map_err(|e| e.to_string())?;
        if left_out > 0 {
            self.warnings.push(format!("{left_out} of {declared} training rows are in no fold, so the final model does not learn from them either"));
            self.warnings.sort();
        }
        self.listed_folds = set.folds;
        Ok(self)
    }

    /// Fit on the rows that the final model of a run learns from, or on all of them when
    /// there are too few to cut.
    pub(crate) fn with_learned_rows(
        mut self,
        rows: Result<Option<Vec<SampleId>>, String>,
    ) -> Result<Self, String> {
        let all = self.relations.records.len();
        self.listed_folds.clear();
        match rows {
            Ok(Some(rows)) if rows.len() < all => {
                self.keep_rows(&rows.iter().cloned().collect())?;
                self.warnings.push(format!("the model learns from {} of {all} training rows, as the final model of a run with these folds", rows.len()));
            }
            Ok(_) => {}
            Err(reason) => self.warnings.push(format!("the model learns from all training rows, because the splitter of the recipe cannot cut them: {reason}")),
        }
        self.warnings.sort();
        Ok(self)
    }

    /// Take the other rows out of the training cohort.
    pub(crate) fn keep_rows(&mut self, kept: &BTreeSet<SampleId>) -> Result<(), String> {
        let records = &mut self.relations.records;
        records.retain(|row| kept.contains(&row.sample_id));
        self.relations_changed()
    }

    /// The listed folds as row positions in `order` (relation order by default),
    /// and their names.
    pub(crate) fn listed_folds(&self, order: Option<&[String]>) -> (FoldPositions, Vec<FoldId>) {
        let records = self.relations.records.iter();
        let order: Vec<_> = match order {
            Some(ids) => ids.iter().map(String::as_str).collect(),
            None => records.map(|row| row.sample_id.as_str()).collect(),
        };
        let positions: BTreeMap<_, _> = order.into_iter().zip(0_i64..).collect();
        let rows = |ids: &[SampleId]| ids.iter().map(|id| positions[id.as_str()]).collect();
        let sides = |fold: &FoldAssignment| {
            let train = rows(&fold.train_sample_ids);
            let validation = rows(&fold.validation_sample_ids);
            ((train, validation), fold.fold_id.clone())
        };
        self.listed_folds.iter().map(sides).unzip()
    }

    /// Declared rows and operands that the training outcome does not cover.
    pub(crate) fn unused_input_warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }

    pub fn external_envelope(&self) -> &ExternalDataPlanEnvelope {
        &self.external_envelope
    }

    pub fn relations(&self) -> &SampleRelationSet {
        &self.relations
    }

    /// The relations of the training rows, and of the test rows that the run predicts.
    pub(crate) fn run_relations(&self) -> Vec<&SampleRelationSet> {
        let test = self.external_envelope.predict_cohort.as_ref();
        let test = test.map(|cohort| &cohort.relations);
        std::iter::once(&self.relations).chain(test).collect()
    }

    pub fn source_id(&self) -> &str {
        &self.source_id
    }

    /// Every row of the dataset, in its order. Training reads [`Self::relations`].
    pub(crate) fn dataset_rows(&self) -> &SampleRelationSet {
        &self.dataset_rows
    }

    pub(crate) fn feature_count(&self) -> usize {
        self.operands.feature_ids.len()
    }

    /// The names of all classes of one target, by class number.
    pub(crate) fn categories(&self, target: &str) -> Option<&[String]> {
        let mut names = self.provider.target_names().iter();
        let column = names.position(|name| name == target)?;
        Some(&self.categories[column])
    }

    /// The names of the training classes of each target, by class number. Empty when
    /// the numbers are the classes. IO puts the names that only other rows have last.
    pub(crate) fn class_labels(&self) -> Vec<Vec<String>> {
        let targets = self.provider.target_names().iter().zip(&self.categories);
        targets
            .map(|(target, names)| {
                let trained = self.operands.classes.get(target).map_or(0, Vec::len);
                names.iter().take(trained).cloned().collect()
            })
            .collect()
    }

    /// The numbers of the classes of the training rows.
    pub(crate) fn class_numbers(&self, target: &str) -> Vec<f64> {
        let classes = self.operands.classes.get(target);
        classes.cloned().unwrap_or_default()
    }

    /// The class of each training sample, by its name or else by its number.
    pub(crate) fn classes(&self, target: &str) -> Result<BTreeMap<SampleId, String>, String> {
        let records = self.relations.records.iter();
        let ids = records.map(|record| record.sample_id.to_string());
        let ids = ids.collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
        let rows = self.training_view("native:classes", &ids, Phase::Plan)?;
        let column = rows.target_names.iter().position(|name| name == target);
        let (Some(column), Some(y)) = (column, rows.y) else {
            return Err(format!("the dataset has no target `{target}`"));
        };
        let names = &self.class_labels()[column];
        let masks = rows.y_validity_masks;
        let classes = rows.sample_ids.into_iter().enumerate().map(|(row, id)| {
            if masks.as_ref().is_some_and(|masks| !masks[row][column]) {
                return Err(format!(
                    "`{id}` has no class; a stack of classifiers and `stratified_kfold` need it"
                ));
            }
            let code = y.values[row * y.cols + column];
            let name = names.get(code as usize).cloned();
            Ok((id, name.unwrap_or_else(|| code.to_string())))
        });
        classes.collect()
    }

    /// These targets of each training row, a class by its number. `None` for a missing value.
    pub(crate) fn training_targets(
        &self,
        targets: &[String],
    ) -> Result<BTreeMap<SampleId, Vec<Option<f64>>>, String> {
        let records = self.relations.records.iter();
        let ids = records.map(|record| record.sample_id.to_string());
        let rows = self.training_view("native:targets", &ids.collect::<Vec<_>>(), Phase::Plan)?;
        let columns = targets.iter().map(|target| {
            let mut names = rows.target_names.iter();
            let column = names.position(|name| name == target);
            column.ok_or_else(|| format!("the dataset has no target `{target}`"))
        });
        let columns = columns.collect::<Result<Vec<_>, _>>()?;
        let y = rows.y.as_ref().ok_or("the training rows have no target")?;
        let masks = rows.y_validity_masks.as_ref();
        let cells = rows.sample_ids.iter().enumerate().map(|(row, id)| {
            let seen = |column: usize| masks.is_none_or(|masks| masks[row][column]);
            let cell = |column: &usize| seen(*column).then(|| y.values[row * y.cols + column]);
            (id.clone(), columns.iter().map(cell).collect())
        });
        Ok(cells.collect())
    }

    /// One target cell as a number: IO delivers a text class by its name.
    fn target_number(&self, value: &serde_json::Value, column: usize) -> Result<f64, String> {
        let Some(name) = value.as_str() else {
            return finite_number(value, "target cell");
        };
        let code = self.categories[column].iter().position(|c| c == name);
        code.map(|code| code as f64)
            .ok_or_else(|| format!("`{name}` is not a class of the dataset"))
    }

    pub(crate) fn bind_replay_requirement(
        &mut self,
        requirement: &BundleDataRequirement,
    ) -> Result<(), String> {
        requirement.validate().map_err(|error| error.to_string())?;
        if requirement.feature_set_id.as_deref() != Some(self.provider.feature_set_id())
            || requirement.output_representation
                != self.provider.envelope().plan.output_representation.as_str()
        {
            return Err(format!(
                "Core calibration source `{}` is incompatible with signed data requirement `{}`",
                self.source_id,
                requirement.key()
            ));
        }
        // The bundle owns the training-time structural contract. A held-out
        // package naturally has different concrete relation/fold metadata,
        // while IO remains authoritative for its buffers and content proofs.
        self.external_envelope.schema_fingerprint = requirement.schema_fingerprint.clone();
        self.external_envelope.plan_fingerprint = requirement.plan_fingerprint.clone();
        self.external_envelope
            .validate()
            .map_err(|error| error.to_string())
    }

    /// Explicitly release all IO provider handles. `Drop` invokes the same
    /// operation, so early-return and error paths are deterministic too.
    pub fn release_all(&self) {
        let Ok(mut handles) = self.handles.lock() else {
            return;
        };
        for slot in handles.views.drain(..).rev() {
            self.provider.release(slot.handle.handle);
        }
        if let Some(data) = handles.data.take() {
            self.provider.release(data.handle);
        }
    }

    /// The rows of each handle, in the order of their first use.
    #[cfg(test)]
    pub(crate) fn views(&self) -> Vec<(Phase, DataProviderViewSpec)> {
        let handles = self.handles.lock().unwrap();
        let slots = handles.views.iter();
        slots.map(|slot| (slot.phase, slot.view.clone())).collect()
    }

    fn validate_binding(&self, binding: &DataBinding) -> Result<(), String> {
        // The envelope is validated where it is built or changed, never here.
        binding
            .validate_against(&self.external_envelope)
            .map_err(|error| error.to_string())?;
        if binding.feature_set_id() != self.provider.feature_set_id()
            || binding.source_ids.as_slice() != [self.source_id.as_str()]
            || binding.output_representation
                != self.provider.envelope().plan.output_representation.as_str()
        {
            return Err(format!(
                "Core Methods package binding `{}` must select only IO source `{}` and its exact output representation",
                data_binding_requirement_key(&binding.node_id, &binding.input_name),
                self.source_id
            ));
        }
        Ok(())
    }

    fn view_handle(
        &self,
        request: &NumericViewRequest,
        view: &DataProviderViewSpec,
    ) -> Result<u64, String> {
        let handles = self
            .handles
            .lock()
            .map_err(|_| "Core IO provider handle registry is poisoned".to_string())?;
        handles
            .view(request.phase, view)
            .map(|handle| handle.handle)
            .ok_or_else(|| {
                format!(
                    "Core IO provider has no scheduler-created view for `{}.{}` {:?}",
                    request.node_id, request.binding.input_name, request.phase
                )
            })
    }

    /// The view of the measured rows and every row to read, when a fit has copies too.
    fn with_copies(
        &self,
        view: &DataProviderViewSpec,
    ) -> Option<(DataProviderViewSpec, Vec<String>)> {
        let copies = &self.operands.copies;
        let ids = view.sample_ids.as_ref().filter(|_| !copies.is_empty())?;
        let measured = ids.iter().filter(|id| !copies.contains_key(*id));
        let measured = measured.cloned().collect::<Vec<_>>();
        if measured.len() == ids.len() {
            return None;
        }
        let ids = ids.iter().map(ToString::to_string).collect();
        let mut view = view.clone();
        view.sample_ids = Some(measured);
        Some((view, ids))
    }

    fn project_dataset(
        &self,
        request: &NumericViewRequest,
        view: &DataProviderViewSpec,
        require_targets: bool,
    ) -> Result<NumericView, String> {
        let view_handle = self.view_handle(request, view)?;
        self.project_view(view_handle, require_targets)
    }

    /// Project one IO view through the typed feature and target blocks.
    fn project_view(&self, view_handle: u64, require_targets: bool) -> Result<NumericView, String> {
        let feature = self
            .provider
            .feature_block_f64(view_handle)
            .map_err(|error| error.to_string())?;
        if feature.feature_set_id != self.provider.feature_set_id()
            || feature.observation_ids.len() != feature.sample_ids.len()
            || feature
                .sample_ids
                .len()
                .checked_mul(feature.feature_names.len())
                != Some(feature.values.len())
        {
            return Err("Core IO provider returned an invalid typed feature block".to_string());
        }
        let sample_ids = feature
            .sample_ids
            .iter()
            .map(|id| dag_ml_core::SampleId::new(id.as_str()).map_err(|error| error.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let target_names = self.provider.target_names().to_vec();
        let y = if require_targets {
            Some(self.project_targets(view_handle, &feature.sample_ids, &target_names)?)
        } else {
            None
        };
        let y_validity_masks = if require_targets {
            self.target_masks
                .as_ref()
                .map(|masks| {
                    sample_ids
                        .iter()
                        .map(|id| {
                            masks.get(id.as_str()).cloned().ok_or_else(|| {
                                "Native target mask missing sample identity".to_string()
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()
                })
                .transpose()?
        } else {
            None
        };
        let dataset = NumericView {
            y_validity_masks,
            sample_ids,
            x: NumericMatrix {
                rows: feature.sample_ids.len(),
                cols: feature.feature_names.len(),
                values: feature.values,
            },
            y,
            target_names,
        };
        dataset
            .validate("IO DatasetPackage", require_targets)
            .map_err(|error| error.to_string())?;
        Ok(dataset)
    }

    fn project_targets(
        &self,
        view_handle: u64,
        sample_ids: &[IoSampleId],
        target_names: &[String],
    ) -> Result<NumericMatrix, String> {
        let target_ids = self.provider.target_ids();
        let values = if target_ids.len() == 1 && target_names.len() > 1 {
            let block = self
                .provider
                .target_block(view_handle, &target_ids[0])
                .map_err(|error| error.to_string())?;
            validate_target_samples(sample_ids, &block.sample_ids)?;
            let mut values = Vec::with_capacity(sample_ids.len() * target_names.len());
            for value in &block.values {
                let row = value
                    .as_array()
                    .ok_or("Core IO provider multi-target block contains a non-array row")?;
                if row.len() != target_names.len() {
                    return Err(
                        "Core IO provider multi-target block width differs from target names"
                            .to_string(),
                    );
                }
                for (column, cell) in row.iter().enumerate() {
                    values.push(self.target_number(cell, column)?);
                }
            }
            values
        } else if let Some(masks) = self.partial_target_masks() {
            // IO serves a partial record as one scalar target per column, with
            // explicit per-target validity. An unobserved cell gets placeholder
            // storage that is only valid under the matching false
            // `y_validity_masks` bit; both must describe the same IO record.
            let block = self
                .provider
                .multi_target_block(view_handle)
                .map_err(|error| error.to_string())?;
            if block.target_ids.as_slice() != target_ids
                || target_ids.len() != target_names.len()
                || block.values.len() != target_ids.len()
                || block.validity_masks.len() != target_ids.len()
            {
                return Err(
                    "Core IO provider multi-target block differs from the target columns"
                        .to_string(),
                );
            }
            validate_target_samples(sample_ids, &block.sample_ids)?;
            let mut values = Vec::with_capacity(sample_ids.len() * target_names.len());
            for (row, sample_id) in sample_ids.iter().enumerate() {
                let observed = masks
                    .get(sample_id.as_str())
                    .ok_or("Native target mask missing sample identity")?;
                for (column, &mask_bit) in observed.iter().enumerate() {
                    let target_values = &block.values[column];
                    let validity = &block.validity_masks[column];
                    let valid = validity[row];
                    if valid != mask_bit {
                        return Err(format!(
                            "Core IO provider target validity for sample `{sample_id}` disagrees with the native target mask"
                        ));
                    }
                    values.push(if valid {
                        self.target_number(&target_values[row], column)?
                    } else {
                        0.0
                    });
                }
            }
            values
        } else {
            if target_ids.len() != target_names.len() {
                return Err(
                    "Core IO provider target identifiers differ from target-column names"
                        .to_string(),
                );
            }
            let blocks = target_ids
                .iter()
                .map(|target_id| {
                    self.provider
                        .target_block(view_handle, target_id)
                        .map_err(|error| error.to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            for block in &blocks {
                validate_target_samples(sample_ids, &block.sample_ids)?;
            }
            let mut values = Vec::with_capacity(sample_ids.len() * target_names.len());
            for row in 0..sample_ids.len() {
                for (column, block) in blocks.iter().enumerate() {
                    values.push(self.target_number(&block.values[row], column)?);
                }
            }
            values
        };
        Ok(NumericMatrix {
            values,
            rows: sample_ids.len(),
            cols: target_names.len(),
        })
    }

    /// Read every requested training row once, through the same typed IO view
    /// projection scheduler-created views use, and return it in `sample_ids`
    /// order. Temporary handles are released on every path. This reads buffers
    /// only; it derives no identity and never touches a fold or a partition.
    pub(crate) fn training_matrices(
        &self,
        run_id: &str,
        sample_ids: &[String],
    ) -> Result<ProviderTrainingMatrices, String> {
        let rows = self.training_view(run_id, sample_ids, Phase::Refit)?;
        Ok(ProviderTrainingMatrices {
            x: rows.x,
            y: rows.y.ok_or("Core training IO returned no target block")?,
        })
    }

    pub(crate) fn training_view(
        &self,
        run_id: &str,
        sample_ids: &[String],
        phase: Phase,
    ) -> Result<NumericView, String> {
        let view_ids = sample_ids
            .iter()
            .map(|id| IoSampleId::new(id.as_str()).map_err(|error| error.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let source_id = IoSourceId::new(&self.source_id).map_err(|error| error.to_string())?;
        let envelope = self.provider.envelope();
        let mut handles = Vec::new();
        let result = (|| {
            let data = self
                .provider
                .materialize(&CoordinatorDataMaterializationRequest {
                    run_id: run_id.to_string(),
                    node_id: "training_matrices".into(),
                    input_name: "x".into(),
                    phase: phase.as_str().into(),
                    variant_id: None,
                    fold_id: None,
                    request_id: run_id.to_string(),
                    schema_fingerprint: envelope.schema_fingerprint.clone(),
                    plan_fingerprint: envelope.plan_fingerprint.clone(),
                    relation_fingerprint: envelope.relation_fingerprint.clone(),
                    output_representation: envelope.plan.output_representation.clone(),
                    source_ids: vec![source_id.clone()],
                    require_relations: true,
                    predict_cohort: None,
                })
                .map_err(|error| error.to_string())?;
            handles.push(data.handle.handle);
            if data.handle.kind != CoordinatorHandleKind::Data {
                return Err("Core training IO returned a non-data handle".to_string());
            }
            let view = self
                .provider
                .make_view(
                    data.handle.handle,
                    &DataView {
                        sample_ids: Some(view_ids.clone()),
                        source_ids: Some(vec![source_id]),
                        // The caller names every copy that it reads.
                        include_augmented: true,
                        include_excluded: false,
                        ..Default::default()
                    },
                )
                .map_err(|error| error.to_string())?;
            handles.push(view.handle.handle);
            if view.handle.kind != CoordinatorHandleKind::View
                || view.parent_handle != data.handle
                || view.sample_count != sample_ids.len()
            {
                return Err("Core training IO view differs from its sample identities".to_string());
            }
            self.project_view(view.handle.handle, !self.provider.target_names().is_empty())
        })();
        let mut released = true;
        for handle in handles.into_iter().rev() {
            released &= self.provider.release(handle);
        }
        if !released {
            return Err("Core training IO failed to release temporary handles".into());
        }
        let dataset = result?;
        // Rows are joined by identity: the view may deliver its own order.
        let rows = dataset
            .sample_ids
            .iter()
            .enumerate()
            .map(|(row, id)| (id.as_str(), row))
            .collect::<BTreeMap<_, _>>();
        let order = sample_ids
            .iter()
            .map(|id| {
                rows.get(id.as_str())
                    .copied()
                    .ok_or("Core training IO block omits a requested sample")
            })
            .collect::<Result<Vec<_>, _>>()?;
        if order.len() != dataset.sample_ids.len() {
            return Err("Core training IO block row count differs from its identities".into());
        }
        let select = |matrix: &NumericMatrix| NumericMatrix {
            values: order
                .iter()
                .flat_map(|row| {
                    matrix.values[row * matrix.cols..(row + 1) * matrix.cols]
                        .iter()
                        .copied()
                })
                .collect(),
            rows: matrix.rows,
            cols: matrix.cols,
        };
        Ok(NumericView {
            sample_ids: order
                .iter()
                .map(|&i| dataset.sample_ids[i].clone())
                .collect(),
            x: select(&dataset.x),
            y: dataset.y.as_ref().map(select),
            target_names: dataset.target_names,
            y_validity_masks: dataset
                .y_validity_masks
                .map(|masks| order.iter().map(|&i| masks[i].clone()).collect()),
        })
    }

    /// Read complete regression truth from this package in replay row and
    /// selected binding target order. Construct this adapter with `new` over
    /// the same immutable package retained for the admitted replay.
    ///
    /// These IO handles belong only to this read. Admitted replay uses DAG's
    /// private provider, so no scheduler-created Core PREDICT view is required.
    pub(crate) fn conformal_truth_by_name(
        &self,
        replay: &TrainingReplayOutcome,
        binding_id: &str,
    ) -> Result<ConformalCalibrationTruth, String> {
        replay.validate().map_err(|error| error.to_string())?;
        if replay.phase != Phase::Predict {
            return Err("Core named calibration truth requires a PREDICT replay".into());
        }
        let output = replay
            .outputs
            .iter()
            .find(|output| output.binding.binding_id == binding_id)
            .ok_or("Core calibration replay has no requested output binding")?;
        if output.binding.prediction_kind != dag_ml_core::PredictionKind::RegressionPoint {
            return Err("Core named calibration truth requires regression point output".into());
        }
        let [point] = output.predictions.as_slice() else {
            return Err(
                "Core calibration replay requires one terminal point-prediction block".into(),
            );
        };
        let width = point
            .validate_content()
            .map_err(|error| error.to_string())?;
        let selected_names = &output.binding.target_names;
        if point.sample_ids.is_empty()
            || selected_names.is_empty()
            || point.target_names != *selected_names
            || width != selected_names.len()
            || selected_names.iter().collect::<BTreeSet<_>>().len() != selected_names.len()
        {
            return Err("Core calibration point identities or target schema are invalid".into());
        }
        if self
            .target_masks
            .as_ref()
            .is_some_and(|rows| rows.values().any(|row| row.contains(&false)))
        {
            return Err("Core named calibration truth refuses partial target masks".into());
        }

        let package_names = self.provider.target_names();
        if package_names.is_empty()
            || package_names.iter().any(|name| name.trim().is_empty())
            || package_names.iter().collect::<BTreeSet<_>>().len() != package_names.len()
        {
            return Err("Core calibration IO target names are empty or ambiguous".into());
        }
        let columns = selected_names
            .iter()
            .map(|name| {
                package_names
                    .iter()
                    .position(|candidate| candidate == name)
                    .ok_or_else(|| format!("Core calibration IO package has no target `{name}`"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        // IO emits homogeneous regression columns as one matrix-target table,
        // or a scalar table for one column. Never zip sorted target IDs with
        // column names or reproduce IO's target-ID sanitization here.
        let [target_id] = self.provider.target_ids() else {
            return Err(
                "Core calibration requires one IO scalar or matrix regression target table".into(),
            );
        };
        let sample_ids = point
            .sample_ids
            .iter()
            .map(|id| IoSampleId::new(id.as_str()).map_err(|error| error.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let requested = sample_ids.iter().cloned().collect::<BTreeSet<_>>();
        let source_id = IoSourceId::new(&self.source_id).map_err(|error| error.to_string())?;
        let envelope = self.provider.envelope();

        // Keep temporary handles out of the replay cache, and release every
        // handle even when view construction or target validation fails.
        let mut handles = Vec::new();
        let result = (|| {
            let data = self
                .provider
                .materialize(&CoordinatorDataMaterializationRequest {
                    run_id: replay.run_id.to_string(),
                    node_id: output.binding.node_id.to_string(),
                    input_name: "calibration_truth".into(),
                    phase: Phase::Predict.as_str().into(),
                    variant_id: None,
                    fold_id: None,
                    request_id: replay.replay_request_id.clone(),
                    schema_fingerprint: envelope.schema_fingerprint.clone(),
                    plan_fingerprint: envelope.plan_fingerprint.clone(),
                    relation_fingerprint: envelope.relation_fingerprint.clone(),
                    output_representation: envelope.plan.output_representation.clone(),
                    source_ids: vec![source_id.clone()],
                    require_relations: true,
                    predict_cohort: None,
                })
                .map_err(|error| error.to_string())?;
            handles.push(data.handle.handle);
            if data.handle.kind != CoordinatorHandleKind::Data {
                return Err("Core calibration IO returned a non-data handle".into());
            }
            let view = self
                .provider
                .make_view(
                    data.handle.handle,
                    &DataView {
                        sample_ids: Some(sample_ids.clone()),
                        source_ids: Some(vec![source_id]),
                        include_augmented: false,
                        include_excluded: false,
                        ..Default::default()
                    },
                )
                .map_err(|error| error.to_string())?;
            handles.push(view.handle.handle);
            if view.handle.kind != CoordinatorHandleKind::View
                || view.parent_handle != data.handle
                || view.sample_count != sample_ids.len()
            {
                return Err(
                    "Core calibration IO view differs from replay sample identities".into(),
                );
            }
            let block = self
                .provider
                .target_block(view.handle.handle, target_id)
                .map_err(|error| error.to_string())?;
            if block.target_id != *target_id
                || block.sample_ids.len() != sample_ids.len()
                || block.values.len() != sample_ids.len()
            {
                return Err("Core calibration IO target block is incomplete or mismatched".into());
            }
            let mut keyed = BTreeMap::new();
            for (id, value) in block.sample_ids.into_iter().zip(block.values) {
                let row = if package_names.len() == 1 {
                    vec![finite_number(&value, "calibration target cell")?]
                } else {
                    let cells = value
                        .as_array()
                        .filter(|cells| cells.len() == package_names.len())
                        .ok_or("Core calibration IO target row differs from named columns")?;
                    cells
                        .iter()
                        .map(|cell| finite_number(cell, "calibration target cell"))
                        .collect::<Result<Vec<_>, _>>()?
                };
                if !requested.contains(&id) || keyed.insert(id, row).is_some() {
                    return Err(
                        "Core calibration IO target samples are unexpected or duplicated".into(),
                    );
                }
            }
            let values = sample_ids
                .iter()
                .map(|id| {
                    let row = keyed
                        .get(id)
                        .ok_or("Core calibration IO target sample is missing")?;
                    Ok(columns.iter().map(|column| row[*column]).collect())
                })
                .collect::<Result<Vec<Vec<f64>>, String>>()?;
            Ok(ConformalCalibrationTruth {
                sample_ids: point.sample_ids.clone(),
                values,
            })
        })();
        let mut released = true;
        for handle in handles.into_iter().rev() {
            released &= self.provider.release(handle);
        }
        if !released {
            return Err("Core calibration IO failed to release temporary truth handles".into());
        }
        result
    }

    pub(crate) fn conformal_truth(
        &self,
        replay: &TrainingReplayOutcome,
        binding_id: &str,
    ) -> Result<ConformalCalibrationTruth, String> {
        let output = replay
            .outputs
            .iter()
            .find(|output| output.binding.binding_id == binding_id)
            .ok_or("Core calibration replay has no requested output binding")?;
        refuse_text_classes(&output.binding)?;
        if output.binding.target_names != self.provider.target_names() {
            return Err(
                "Core calibration target order differs from the replay output binding".to_string(),
            );
        }
        let [point] = output.predictions.as_slice() else {
            return Err(
                "Core calibration replay requires one terminal point-prediction block".to_string(),
            );
        };
        let handles = self
            .handles
            .lock()
            .map_err(|_| "Core IO provider handle registry is poisoned".to_string())?;
        let predict_views = handles
            .views
            .iter()
            .filter(|slot| slot.phase == Phase::Predict)
            .collect::<Vec<_>>();
        let [slot] = predict_views.as_slice() else {
            return Err(format!(
                "Core calibration replay requires exactly one IO PREDICT view, got {}",
                predict_views.len()
            ));
        };
        let feature = self
            .provider
            .feature_block_f64(slot.handle.handle)
            .map_err(|error| error.to_string())?;
        let sample_ids = feature
            .sample_ids
            .iter()
            .map(|id| dag_ml_core::SampleId::new(id.as_str()).map_err(|error| error.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        if sample_ids != point.sample_ids {
            return Err(
                "Core calibration truth rows differ from replay point-prediction identities"
                    .to_string(),
            );
        }
        let targets = self.project_targets(
            slot.handle.handle,
            &feature.sample_ids,
            self.provider.target_names(),
        )?;
        let values = targets
            .values
            .chunks_exact(targets.cols)
            .map(|row| row.to_vec())
            .collect();
        Ok(ConformalCalibrationTruth { sample_ids, values })
    }
}

impl Drop for DatasetPackageMethodsProvider {
    fn drop(&mut self) {
        self.release_all();
    }
}

impl RuntimeDataProvider for DatasetPackageMethodsProvider {
    fn materialize(&self, request: &DataMaterializationRequest) -> dag_ml_core::Result<HandleRef> {
        self.validate_binding(&request.binding)
            .map_err(dag_ml_core::DagMlError::RuntimeValidation)?;
        let cohort = &request.predict_cohort;
        if cohort.is_some() && *cohort != self.external_envelope.predict_cohort {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "the request reads other rows than the test rows of the dataset".into(),
            ));
        }
        let mut handles = self.handles.lock().map_err(|_| {
            dag_ml_core::DagMlError::RuntimeValidation(
                "Core IO provider handle registry is poisoned".to_string(),
            )
        })?;
        if let Some(data) = &handles.data {
            return Ok(data.clone());
        }
        let io_request = CoordinatorDataMaterializationRequest {
            run_id: request.run_id.to_string(),
            node_id: request.node_id.to_string(),
            input_name: request.input_name.clone(),
            phase: request.phase.as_str().to_string(),
            variant_id: request.variant_id.as_ref().map(ToString::to_string),
            fold_id: request.fold_id.as_ref().map(ToString::to_string),
            request_id: request.binding.request_id.clone(),
            schema_fingerprint: self.provider.envelope().schema_fingerprint.clone(),
            plan_fingerprint: self.provider.envelope().plan_fingerprint.clone(),
            relation_fingerprint: self.provider.envelope().relation_fingerprint.clone(),
            output_representation: self.provider.envelope().plan.output_representation.clone(),
            source_ids: vec![IoSourceId::new(&self.source_id)
                .map_err(|error| dag_ml_core::DagMlError::RuntimeValidation(error.to_string()))?],
            require_relations: request.binding.require_relations,
            // The IO provider holds every row of the dataset. The cohort is checked above.
            predict_cohort: None,
        };
        let record = self
            .provider
            .materialize(&io_request)
            .map_err(|error| dag_ml_core::DagMlError::RuntimeValidation(error.to_string()))?;
        if record.handle.kind != CoordinatorHandleKind::Data {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "IO PackageProvider returned a non-data materialization handle".to_string(),
            ));
        }
        let data = HandleRef {
            handle: record.handle.handle,
            kind: HandleKind::Data,
            owner_controller: ControllerId::new(record.handle.owner_controller)
                .map_err(|error| dag_ml_core::DagMlError::RuntimeValidation(error.to_string()))?,
        };
        Ok(handles.data.insert(data).clone())
    }

    fn make_view(&self, request: &DataViewRequest) -> dag_ml_core::Result<HandleRef> {
        self.validate_binding(&request.binding)
            .map_err(dag_ml_core::DagMlError::RuntimeValidation)?;
        let mut handles = self.handles.lock().map_err(|_| {
            dag_ml_core::DagMlError::RuntimeValidation(
                "Core IO provider handle registry is poisoned".to_string(),
            )
        })?;
        if handles.data.as_ref() != Some(&request.data_handle) {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(format!(
                "Core IO provider does not own data handle {}",
                request.data_handle.handle
            )));
        }
        // The controllers route the rows of a branch by metadata. They read all of
        // them here.
        let by_metadata = |view: &dag_ml_core::BranchViewPlan| {
            let selector = &view.selector;
            view.mode == dag_ml_core::BranchViewMode::ByMetadata
                && !selector.metadata.is_empty()
                && selector.source_ids.is_empty()
                && selector.tags.is_empty()
                && selector.filter.is_none()
        };
        if request
            .view
            .branch_view
            .as_ref()
            .is_some_and(|view| !by_metadata(view))
        {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "Core DATA-002 Methods training does not support branch/fusion views".to_string(),
            ));
        }
        #[cfg(test)]
        self.training_views
            .lock()
            .unwrap()
            .push((request.phase, request.view.clone()));
        if let Some(handle) = handles.view(request.phase, &request.view) {
            return Ok(handle.clone());
        }
        let view = DataView {
            sample_ids: request
                .view
                .sample_ids
                .as_ref()
                .map(|ids| {
                    ids.iter()
                        .map(|id| IoSampleId::new(id.as_str()).map_err(|error| error.to_string()))
                        .collect::<Result<Vec<_>, _>>()
                })
                .transpose()
                .map_err(dag_ml_core::DagMlError::RuntimeValidation)?,
            partition: None,
            fold_id: None,
            source_ids: Some(vec![IoSourceId::new(&self.source_id).map_err(|error| {
                dag_ml_core::DagMlError::RuntimeValidation(error.to_string())
            })?]),
            columns: request.view.columns.clone(),
            include_augmented: request.view.include_augmented,
            include_excluded: request.view.include_excluded,
            branch_view: None,
            extra: request.view.extra.clone(),
        };
        let record = self
            .provider
            .make_view(request.data_handle.handle, &view)
            .map_err(|error| dag_ml_core::DagMlError::RuntimeValidation(error.to_string()))?;
        if record.handle.kind != CoordinatorHandleKind::View {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "IO PackageProvider returned a non-view handle".to_string(),
            ));
        }
        let handle = HandleRef {
            handle: record.handle.handle,
            kind: HandleKind::DataView,
            owner_controller: ControllerId::new(record.handle.owner_controller)
                .map_err(|error| dag_ml_core::DagMlError::RuntimeValidation(error.to_string()))?,
        };
        handles.views.push(ViewSlot {
            phase: request.phase,
            view: request.view.clone(),
            handle: handle.clone(),
        });
        Ok(handle)
    }

    fn training_data_identity(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<TrainingDataIdentity>> {
        self.validate_binding(binding)
            .map_err(dag_ml_core::DagMlError::RuntimeValidation)?;
        if self.provider.target_names().is_empty() {
            return Ok(None);
        }
        TrainingDataIdentity::from_binding_envelope(binding, &self.external_envelope).map(Some)
    }

    fn refit_sample_ids(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<Vec<dag_ml_core::SampleId>>> {
        self.validate_binding(binding)
            .map_err(dag_ml_core::DagMlError::RuntimeValidation)?;
        Ok(Some(
            self.relations
                .records
                .iter()
                .map(|r| r.sample_id.clone())
                .collect(),
        ))
    }

    fn cv_test_cohort(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<dag_ml_core::PredictCohort>> {
        self.validate_binding(binding)
            .map_err(dag_ml_core::DagMlError::RuntimeValidation)?;
        Ok(self.external_envelope.predict_cohort.clone())
    }

    fn source_presence(
        &self,
        binding: &DataBinding,
        _phase: Phase,
        source: &str,
    ) -> dag_ml_core::Result<Option<Vec<(dag_ml_core::SampleId, bool)>>> {
        let cohort = self.cv_test_cohort(binding)?;
        let lacks = |id: &dag_ml_core::SampleId| {
            let absent = self.absent.get(source);
            absent.is_some_and(|absent| absent.contains(id.as_str()))
        };
        Ok(cohort.map(|cohort| {
            let ids = cohort.physical_sample_ids.into_iter();
            ids.map(|id| (id.clone(), !lacks(&id))).collect()
        }))
    }

    fn coordinator_relations(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<SampleRelationSet>> {
        self.validate_binding(binding)
            .map_err(dag_ml_core::DagMlError::RuntimeValidation)?;
        Ok(Some(self.relations.clone()))
    }

    fn numeric_view_capability(&self) -> dag_ml_core::Result<()> {
        Ok(())
    }

    fn preflight_numeric_view(&self, request: &NumericViewRequest) -> dag_ml_core::Result<()> {
        request.validate()?;
        self.validate_binding(&request.binding)
            .map_err(dag_ml_core::DagMlError::RuntimeValidation)
    }

    fn numeric_view(&self, request: &NumericViewRequest) -> dag_ml_core::Result<NumericViewData> {
        self.preflight_numeric_view(request)?;
        // PLAN runs before the node scheduler has allocated view handles.
        // Materialize the exact ordered universe selected by DAG's split task: all the
        // training rows, or those of one fold for the inner folds of a search.
        let fit = if request.phase == Phase::Plan {
            let ids = request
                .fit_view
                .sample_ids
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>();
            let records = self.relations.records.iter();
            let mut left = records
                .map(|record| record.sample_id.as_str())
                .collect::<BTreeSet<_>>();
            if ids.is_empty() || !ids.iter().all(|id| left.remove(id.as_str())) {
                return Err(dag_ml_core::DagMlError::RuntimeValidation(
                    "split scope differs from training relations".into(),
                ));
            }
            self.training_view("native:split", &ids, Phase::Plan)
        } else if let Some((view, ids)) = self.with_copies(&request.fit_view) {
            // The scheduler chose the view of the measured rows.
            self.view_handle(request, &view)
                .and_then(|_| self.training_view("native:copies", &ids, request.phase))
        } else {
            self.project_dataset(
                request,
                &request.fit_view,
                request.phase != Phase::Predict && !self.provider.target_names().is_empty(),
            )
        }
        .map_err(dag_ml_core::DagMlError::RuntimeValidation)?;
        let prediction = request
            .prediction_view
            .as_ref()
            .map(|view| self.project_dataset(request, view, true))
            .transpose()
            .map_err(dag_ml_core::DagMlError::RuntimeValidation)?;
        let data = NumericViewData { fit, prediction };
        data.validate_for(request)?;
        Ok(data)
    }
}

pub(crate) fn convert_relations(
    relations: &dag_ml_data_crate::CoordinatorRelationSet,
) -> Result<SampleRelationSet, String> {
    let records = relations
        .records
        .iter()
        .map(|record| {
            Ok(SampleRelation {
                unit_level: EntityUnitLevel::Observation,
                unit_id: None,
                observation_id: dag_ml_core::ObservationId::new(record.observation_id.as_str())
                    .map_err(|error| error.to_string())?,
                sample_id: dag_ml_core::SampleId::new(record.sample_id.as_str())
                    .map_err(|error| error.to_string())?,
                source_id: record.source_id.as_ref().map(ToString::to_string),
                rep_id: None,
                target_id: record
                    .target_id
                    .as_ref()
                    .map(|id| dag_ml_core::TargetId::new(id.as_str()))
                    .transpose()
                    .map_err(|error| error.to_string())?,
                group_id: record
                    .group_id
                    .as_ref()
                    .map(|id| dag_ml_core::GroupId::new(id.as_str()))
                    .transpose()
                    .map_err(|error| error.to_string())?,
                origin_sample_id: record
                    .origin_sample_id
                    .as_ref()
                    .map(|id| dag_ml_core::SampleId::new(id.as_str()))
                    .transpose()
                    .map_err(|error| error.to_string())?,
                derived_unit_id: None,
                component_observation_ids: Vec::new(),
                sample_influence_weight: None,
                quality_flag: None,
                is_augmented: record.is_augmented,
                excluded: record.excluded,
                metadata: record.metadata.clone(),
                tags: record.tags.clone(),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let converted = SampleRelationSet { records };
    converted.validate().map_err(|error| error.to_string())?;
    Ok(converted)
}

fn validate_target_samples(expected: &[IoSampleId], actual: &[IoSampleId]) -> Result<(), String> {
    if expected != actual {
        return Err(
            "Core IO provider target rows differ from feature sample identities".to_string(),
        );
    }
    Ok(())
}

/// A conformal interval is a distance between numbers, not between class numbers.
pub(crate) fn refuse_text_classes(binding: &dag_ml_core::OutputBinding) -> Result<(), String> {
    if binding.class_labels.iter().any(|names| !names.is_empty()) {
        return Err("Conformal intervals need a regression model".into());
    }
    Ok(())
}

fn finite_number(value: &serde_json::Value, label: &str) -> Result<f64, String> {
    let number = value
        .as_f64()
        .ok_or_else(|| format!("Core IO provider {label} is not numeric"))?;
    if !number.is_finite() {
        return Err(format!("Core IO provider {label} is non-finite"));
    }
    Ok(number)
}

pub(crate) fn validate_disjoint_calibration_relations(
    training: &SampleRelationSet,
    calibration: &SampleRelationSet,
) -> Result<(), String> {
    let training_ids = training
        .records
        .iter()
        .flat_map(|record| {
            std::iter::once(&record.sample_id).chain(record.origin_sample_id.as_ref())
        })
        .collect::<BTreeSet<_>>();
    if let Some(overlap) = calibration
        .records
        .iter()
        .flat_map(|record| {
            std::iter::once(&record.sample_id).chain(record.origin_sample_id.as_ref())
        })
        .find(|sample_id| training_ids.contains(sample_id))
    {
        return Err(format!(
            "Core conformal calibration identity `{overlap}` overlaps training"
        ));
    }
    let training_observations = training
        .records
        .iter()
        .map(|record| &record.observation_id)
        .collect::<BTreeSet<_>>();
    if let Some(overlap) = calibration
        .records
        .iter()
        .map(|record| &record.observation_id)
        .find(|observation_id| training_observations.contains(observation_id))
    {
        return Err(format!(
            "Core conformal calibration observation `{overlap}` overlaps training"
        ));
    }
    Ok(())
}
