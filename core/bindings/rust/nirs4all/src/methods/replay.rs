//! Prediction with the package of a Methods model. It registers the controllers, loads the fitted
//! states and runs the DAG-ML scheduler.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::methods::{
    methods_native_controller_ids, register_host_feature_store, FeatureStore,
    MethodsDatasetOperands, MethodsOperandBindings, MethodsRuntime, NotGiven, SourceColumns,
    SourceForm, METHODS_FEATURE_JOIN_CONTROLLER, METHODS_RESIDUAL_FUSION_CONTROLLER,
    N4M_TAG_CONTROLLERS, N4M_TARGET_CONTROLLER,
};
use dag_ml_core::data::{
    data_binding_requirement_key, ExternalDataPlanEnvelope, InMemoryDataProvider,
};
use dag_ml_core::replay::{
    OpenPredictor, PredictorAnswer, PredictorBatch, TrainingReplayOutcome, TrainingReplayRequest,
};
use dag_ml_core::runtime::{
    DataMaterializationRequest, DataViewRequest, NumericMatrix, NumericView, NumericViewData,
    NumericViewRequest, RuntimeControllerRegistry, RuntimeDataProvider,
};
use dag_ml_core::training::{LoadedPredictor, PortablePredictorPackage};
use dag_ml_core::{
    ControllerId, DagMlError, FoldId, HandleRef, Phase, Result, RunId, SampleId, SampleRelationSet, Shared,
};

/// The package of Methods that is opened once and answers for any number of
/// batches. It owns its controllers and the states that they hold.
pub(crate) struct MethodsPredictor {
    opened: OpenPredictor<Arc<LoadedPredictor<HandleRef>>, Arc<RuntimeControllerRegistry>>,
    store: FeatureStore,
    /// The sources that the model reads. Empty for one row of numbers.
    sources: Vec<SourceColumns>,
    /// Whether a model reads the groups or the metadata of the rows.
    pub(crate) labelled: bool,
    /// What the host says of the states that it loads.
    warnings: Vec<String>,
}

/// The current rows of a prediction, under the data requirements of a package.
pub(crate) struct MethodsCohort {
    pub request: TrainingReplayRequest,
    pub envelopes: BTreeMap<String, ExternalDataPlanEnvelope>,
    pub inputs: BTreeMap<String, Arc<NumericView>>,
    /// Whether nobody named the rows.
    pub numbered_rows: bool,
}

impl MethodsPredictor {
    /// Load the final model, or the models of these `folds`.
    pub(crate) fn open(
        package: PortablePredictorPackage,
        runtime: MethodsRuntime,
        folds: &[FoldId],
        run_id: &RunId,
    ) -> Result<Self> {
        let predictor = LoadedPredictor::new(package, BTreeMap::new())?;
        let package = predictor.package();
        let states = &package.execution_bundle.refit_artifacts;
        let warnings = crate::methods::host::admit_host_states(states)?;
        let mut native_controllers = methods_native_controller_ids();
        // The join copies the columns of its branches, and the fusion adds two
        // predictions; they have no fitted state. The model holds the states of the
        // steps on its target.
        native_controllers.push(ControllerId::new(N4M_TARGET_CONTROLLER)?);
        native_controllers.push(ControllerId::new(METHODS_FEATURE_JOIN_CONTROLLER)?);
        for id in N4M_TAG_CONTROLLERS {
            native_controllers.push(ControllerId::new(id)?);
        }
        native_controllers.push(ControllerId::new(METHODS_RESIDUAL_FUSION_CONTROLLER)?);
        if package
            .effective_plan
            .node_plans
            .values()
            .any(|node| !native_controllers.contains(&node.controller_id))
        {
            return Err(DagMlError::RuntimeValidation(
                "callback-free Methods package replay requires every executable node to use a registered native Methods controller"
                    .to_string(),
            ));
        }
        let mut controllers = RuntimeControllerRegistry::new();
        let sources = SourceColumns::signed(&package.template.campaign.metadata)?;
        let graph = &package.effective_plan.graph_plan.graph;
        let labelled = reads_labels(graph)?;
        let store = register_host_feature_store(
            &mut controllers,
            runtime,
            MethodsOperandBindings::new(),
            None,
            None,
            Some(graph),
        )?;
        let opened = OpenPredictor::open(
            Arc::new(predictor),
            Arc::new(controllers),
            Phase::Predict,
            folds,
            run_id,
        )?;
        Ok(Self {
            opened,
            store,
            sources,
            labelled,
            warnings: warnings.into_iter().collect(),
        })
    }

    pub(crate) fn package(&self) -> &PortablePredictorPackage {
        self.opened.package()
    }

    pub(crate) fn close(self) -> Result<()> {
        self.opened.close()
    }

    pub(crate) fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub(crate) fn predict(
        &mut self,
        cohort: MethodsCohort,
        run_id: RunId,
        masked: Option<&str>,
    ) -> Result<PredictorAnswer> {
        self.on_rows(cohort, run_id, masked, |opened, batch| {
            opened.predict(batch)
        })
    }

    /// The answer of each of these folds, for the same rows.
    pub(crate) fn predict_folds(
        &mut self,
        cohort: MethodsCohort,
        run_id: RunId,
        folds: &[FoldId],
    ) -> Result<Vec<PredictorAnswer>> {
        self.on_rows(cohort, run_id, None, |opened, batch| {
            let answers = folds.iter().map(|fold| {
                opened.predict(&PredictorBatch {
                    request: batch.request,
                    fold: Some(fold),
                    run_id: batch.run_id.clone(),
                    data_provider: batch.data_provider,
                    data_envelopes: batch.data_envelopes,
                })
            });
            answers.collect()
        })
    }

    /// The answer as a signed record, for a caller that keeps it.
    pub(crate) fn replay(
        &mut self,
        cohort: MethodsCohort,
        run_id: RunId,
        outcome_id: String,
        mut warnings: Vec<String>,
        diagnostics: BTreeMap<String, serde_json::Value>,
    ) -> Result<TrainingReplayOutcome> {
        warnings.extend(self.warnings.iter().cloned());
        warnings.sort();
        warnings.dedup();
        self.on_rows(cohort, run_id, None, |opened, batch| {
            opened.replay(batch, outcome_id, warnings, diagnostics)
        })
    }

    fn on_rows<T>(
        &mut self,
        cohort: MethodsCohort,
        run_id: RunId,
        masked: Option<&str>,
        answer: impl FnOnce(
            &mut OpenPredictor<Arc<LoadedPredictor<HandleRef>>, Arc<RuntimeControllerRegistry>>,
            &PredictorBatch<'_>,
        ) -> Result<T>,
    ) -> Result<T> {
        // The bindings of one recipe share one source, thus the same relations.
        let rows = cohort.envelopes.values().filter_map(new_relations);
        self.store.bind_rows(&rows.collect::<Vec<_>>())?;
        let numbered = cohort.numbered_rows;
        if self.labelled || numbered || !self.sources.is_empty() {
            let (sources, rows) = (&self.sources, &cohort.envelopes);
            let operands = source_operands(sources, rows, self.labelled, numbered)?;
            self.store
                .bind_operands(operands, masked.map(SampleId::new).transpose()?)?;
        }
        let provider = MethodsPortableReplayProvider::new(cohort.envelopes.clone(), cohort.inputs)?
            .with_sources(&self.sources);
        let batch = PredictorBatch {
            request: &cohort.request,
            fold: None,
            run_id,
            data_provider: &provider,
            data_envelopes: &cohort.envelopes,
        };
        answer(&mut self.opened, &batch)
    }
}

/// The relations of the rows that an envelope brings to a prediction.
pub(crate) fn new_relations(envelope: &ExternalDataPlanEnvelope) -> Option<&SampleRelationSet> {
    let new = envelope.predict_cohort.as_ref();
    let new = new.map(|new| &new.relations);
    new.or(envelope.coordinator_relations.as_ref())
        .map(|new| &**new)
}

/// Whether a prediction of this graph reads the groups or the metadata of its rows.
pub(crate) fn reads_labels(graph: &dag_ml_core::GraphSpec) -> Result<bool> {
    let session = crate::methods::host::host_session();
    let read = session.map_or(Ok(false), |session| session.reads_labels(graph));
    read.map_err(DagMlError::RuntimeValidation)
}

/// The columns of each source, for each input, with the words of its tables, or with the groups
/// and the metadata of the rows when a model is `labelled`. Empty for one row of numbers with a
/// name.
pub(crate) fn source_operands(
    sources: &[SourceColumns],
    envelopes: &BTreeMap<String, ExternalDataPlanEnvelope>,
    labelled: bool,
    numbered_rows: bool,
) -> Result<MethodsOperandBindings> {
    if sources.is_empty() && !labelled && !numbered_rows {
        return Ok(MethodsOperandBindings::new());
    }
    let table = |source: &SourceColumns| matches!(source.form, Some(SourceForm::Table(_)));
    let table = sources.iter().any(table);
    let bind = |(key, envelope): (&String, &ExternalDataPlanEnvelope)| {
        let mut data = MethodsDatasetOperands {
            sources: sources.to_vec(),
            ..MethodsDatasetOperands::default()
        };
        // The words of the new rows, or their names.
        if let Some(rows) = new_relations(envelope).filter(|_| table || labelled) {
            data.prepare(rows)?;
        }
        if let Some(rows) = new_relations(envelope).filter(|_| numbered_rows) {
            let names = rows.records.iter().map(|row| row.sample_id.to_string());
            let table = &mut data.not_given.0;
            table.insert(NotGiven::NAMES.into(), names.collect());
        }
        Ok((key.clone(), std::sync::Arc::new(data)))
    };
    envelopes.iter().map(bind).collect()
}

pub(crate) struct MethodsPortableReplayProvider {
    inner: InMemoryDataProvider,
    inputs: BTreeMap<String, Arc<NumericView>>,
    cohort_sample_ids: BTreeMap<String, Vec<SampleId>>,
    relations: BTreeMap<String, Shared<SampleRelationSet>>,
    /// The sources whose columns stand side by side in each input.
    sources: Vec<SourceColumns>,
}

impl MethodsPortableReplayProvider {
    pub(crate) fn with_sources(mut self, sources: &[SourceColumns]) -> Self {
        self.sources = sources.to_vec();
        self
    }

    pub(crate) fn new(
        envelopes: BTreeMap<String, ExternalDataPlanEnvelope>,
        inputs: BTreeMap<String, Arc<NumericView>>,
    ) -> Result<Self> {
        let mut inner = InMemoryDataProvider::new(ControllerId::new(
            "controller:dagml.methods.portable-replay-provider",
        )?);
        let mut cohort_sample_ids = BTreeMap::new();
        let mut relations = BTreeMap::new();
        for (key, envelope) in envelopes {
            if let Some(rows) = &envelope.coordinator_relations {
                relations.insert(key.clone(), rows.clone());
            }
            let ids = if let Some(cohort) = &envelope.predict_cohort {
                Some(cohort.physical_sample_ids.clone())
            } else {
                envelope.coordinator_relations.as_ref().map(|relations| {
                    // Without a cohort, the samples are those of the relations, in their order.
                    let mut seen = BTreeSet::new();
                    relations
                        .records
                        .iter()
                        .filter(|record| seen.insert(record.sample_id.clone()))
                        .map(|record| record.sample_id.clone())
                        .collect()
                })
            };
            inner.register_envelope(envelope)?;
            if let Some(ids) = ids {
                cohort_sample_ids.insert(key, ids);
            }
        }
        let mut checked: Option<&Arc<NumericView>> = None;
        for (key, dataset) in &inputs {
            // The nodes that read one source share its matrix.
            if checked.is_none_or(|seen| !Arc::ptr_eq(seen, dataset)) {
                dataset.validate(&format!("native Methods replay input `{key}`"), false)?;
                checked = Some(dataset);
            }
        }
        Ok(Self {
            inner,
            inputs,
            cohort_sample_ids,
            relations,
            sources: Vec::new(),
        })
    }

    /// The position in `dataset` of each requested sample, or none for its rows in their order.
    fn positions(dataset: &NumericView, sample_ids: &[SampleId]) -> Result<Option<Vec<usize>>> {
        if dataset.sample_ids == sample_ids {
            return Ok(None);
        }
        let index_by_id = dataset
            .sample_ids
            .iter()
            .enumerate()
            .map(|(index, sample_id)| (sample_id, index))
            .collect::<BTreeMap<_, _>>();
        sample_ids
            .iter()
            .map(|sample_id| index_by_id.get(sample_id).copied().ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "native Methods replay view requests sample `{sample_id}` absent from its attested input"
                ))
            }))
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    fn rows_for(&self, request: &NumericViewRequest) -> Result<(&NumericView, Option<Vec<usize>>)> {
        request.validate()?;
        if request.phase != Phase::Predict {
            return Err(DagMlError::RuntimeValidation(
                "native Methods portable replay provider supports PREDICT only".to_string(),
            ));
        }
        let key =
            data_binding_requirement_key(&request.binding.node_id, &request.binding.input_name);
        let dataset = self.inputs.get(&key).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!("native Methods replay has no input for `{key}`"))
        })?;
        let ids = match request.fit_view.sample_ids.as_deref() {
            Some(ids) => ids,
            None => self.cohort_sample_ids.get(&key).map(Vec::as_slice).ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "native Methods replay input `{key}` requires attested PREDICT cohort identities"
                ))
            })?,
        };
        Ok((dataset, Self::positions(dataset, ids)?))
    }
}

impl RuntimeDataProvider for MethodsPortableReplayProvider {
    fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef> {
        self.inner.materialize(request)
    }

    fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef> {
        self.inner.make_view(request)
    }

    fn predict_cohort(
        &self,
        binding: &dag_ml_core::data::DataBinding,
        phase: Phase,
    ) -> Result<Option<dag_ml_core::data::PredictCohort>> {
        self.inner.predict_cohort(binding, phase)
    }

    fn coordinator_relations(
        &self,
        binding: &dag_ml_core::data::DataBinding,
    ) -> Result<Option<Shared<SampleRelationSet>>> {
        let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
        Ok(self.relations.get(&key).cloned())
    }

    /// The column of the presence of a source is its last one.
    fn source_presence(
        &self,
        binding: &dag_ml_core::data::DataBinding,
        _phase: Phase,
        source: &str,
    ) -> Result<Option<Vec<(SampleId, bool)>>> {
        let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
        let before = self.sources.iter().position(|one| one.name == source);
        let (Some(rows), Some(place)) = (self.inputs.get(&key), before) else {
            return Ok(None);
        };
        let read = &self.sources[..=place];
        let column = read.iter().map(|one| one.columns).sum::<usize>();
        let ids = self.cohort_sample_ids.get(&key).unwrap_or(&rows.sample_ids);
        let places = Self::positions(rows, ids)?;
        let places = places.unwrap_or_else(|| (0..ids.len()).collect());
        let present = |row: usize| rows.x.values[row * rows.x.cols + column - 1] != 0.0;
        let presence = ids.iter().zip(places);
        Ok(Some(
            presence
                .map(|(id, row)| (id.clone(), present(row)))
                .collect(),
        ))
    }

    fn numeric_view_capability(&self) -> Result<()> {
        Ok(())
    }

    fn preflight_numeric_view(&self, request: &NumericViewRequest) -> Result<()> {
        self.rows_for(request).map(|_| ())
    }

    fn numeric_view(&self, request: &NumericViewRequest) -> Result<NumericViewData> {
        let (dataset, positions) = self.rows_for(request)?;
        let (sample_ids, x) = match positions {
            None => (dataset.sample_ids.clone(), dataset.x.clone()),
            Some(positions) => {
                let cols = dataset.x.cols;
                let rows = positions.iter();
                let values = rows.clone().flat_map(|row| {
                    dataset.x.values[row * cols..(row + 1) * cols]
                        .iter()
                        .copied()
                });
                let x = NumericMatrix {
                    values: values.collect(),
                    rows: positions.len(),
                    cols,
                };
                let sample_ids = rows.map(|row| dataset.sample_ids[*row].clone());
                (sample_ids.collect(), x)
            }
        };
        Ok(NumericViewData {
            fit: NumericView {
                y_validity_masks: None,
                sample_ids,
                x,
                y: None,
                target_names: dataset.target_names.clone(),
            },
            prediction: None,
        })
    }
}

#[cfg(test)]
mod cohort_identity_tests {
    use super::*;
    use dag_ml_core::data::{DataBinding, DataRequestPartition, DataViewPolicy};
    use dag_ml_core::runtime::DataProviderViewSpec;
    use dag_ml_core::{NodeId, ObservationId, SampleRelation, SampleRelationSet};

    fn fixture() -> (MethodsPortableReplayProvider, NumericViewRequest) {
        let node = NodeId::new("model:base").unwrap();
        let relations = Shared::from(SampleRelationSet {
            records: vec![
                SampleRelation::new(
                    ObservationId::new("observation:two").unwrap(),
                    SampleId::new("sample:two").unwrap(),
                ),
                SampleRelation::new(
                    ObservationId::new("observation:one").unwrap(),
                    SampleId::new("sample:one").unwrap(),
                ),
            ],
        });
        let envelope = ExternalDataPlanEnvelope {
            schema_version: 1,
            schema_fingerprint: "a".repeat(64),
            plan_fingerprint: "b".repeat(64),
            relation_fingerprint: Some(relations.fingerprint().unwrap()),
            data_content_fingerprint: None,
            target_content_fingerprint: None,
            coordinator_relations: Some(relations),
            predict_cohort: None,
        };
        let binding = DataBinding {
            node_id: node.clone(),
            input_name: "x".into(),
            request_id: "input:predict".into(),
            schema_fingerprint: envelope.schema_fingerprint.clone(),
            plan_fingerprint: envelope.plan_fingerprint.clone(),
            relation_fingerprint: envelope.relation_fingerprint.clone(),
            output_representation: "tabular_numeric".into(),
            feature_set_id: None,
            source_ids: vec![],
            require_relations: true,
            view_policy: DataViewPolicy::default(),
            metadata: BTreeMap::new(),
        };
        let key = data_binding_requirement_key(&node, "x");
        let dataset = NumericView {
            y_validity_masks: None,
            sample_ids: ["sample:unused", "sample:one", "sample:two"]
                .map(|id| SampleId::new(id).unwrap())
                .to_vec(),
            x: NumericMatrix {
                rows: 3,
                cols: 1,
                values: vec![99.0, 3.0, 8.0].into(),
            },
            y: None,
            target_names: vec!["protein".into()],
        };
        let provider = MethodsPortableReplayProvider::new(
            BTreeMap::from([(key.clone(), envelope)]),
            BTreeMap::from([(key, Arc::new(dataset))]),
        )
        .unwrap();
        let request = NumericViewRequest {
            node_id: node,
            phase: Phase::Predict,
            variant_id: None,
            fold_id: None,
            binding,
            identity: None,
            feature_only: false,
            fit_view: DataProviderViewSpec {
                sample_ids: None,
                partition: DataRequestPartition::Predict,
                fold_id: None,
                source_ids: None,
                columns: None,
                include_augmented: false,
                include_excluded: false,
                branch_view: None,
                extra: BTreeMap::new(),
            },
            prediction_view: None,
        };
        (provider, request)
    }

    #[test]
    fn predict_fallback_refuses_foreign_replacement_of_required_cohort_id() {
        let (mut provider, request) = fixture();
        let rows = provider.inputs.get_mut("model:base.x").unwrap();
        Arc::get_mut(rows).unwrap().sample_ids[2] = SampleId::new("predict.foreign").unwrap();
        let error = provider
            .preflight_numeric_view(&request)
            .unwrap_err()
            .to_string();
        assert!(error.contains("sample:two") && error.contains("absent from its attested input"));
    }

    #[test]
    fn predict_fallback_reindexes_permuted_rows_and_keeps_explicit_subset_views() {
        let (mut provider, mut request) = fixture();
        let expected = provider.numeric_view(&request).unwrap().fit;
        assert_eq!(
            expected.sample_ids,
            ["sample:two", "sample:one"].map(|id| SampleId::new(id).unwrap())
        );
        assert_eq!(expected.x.values, vec![8.0, 3.0]);
        let dataset = Arc::get_mut(provider.inputs.get_mut("model:base.x").unwrap()).unwrap();
        dataset.sample_ids.reverse();
        dataset.x.values.to_mut().reverse();
        assert_eq!(provider.numeric_view(&request).unwrap().fit, expected);
        request.fit_view.sample_ids = Some(vec![SampleId::new("sample:one").unwrap()]);
        let subset = provider.numeric_view(&request).unwrap().fit;
        assert_eq!(subset.x.values, vec![3.0]);
        assert_eq!(subset.sample_ids, request.fit_view.sample_ids.unwrap());
    }
}
