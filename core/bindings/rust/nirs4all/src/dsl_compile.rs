//! The recipe compiled on the dataset that its rules leave: the rows that a run reads, the request
//! of its training, and what the user has to know before any fit.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dag_ml_core::plan::RefitScope;
use dag_ml_core::{
    compile_training_request_with_places, inner_folds_warning, sources_read, DslPlaces, NodeKind,
    PortKind, SampleId, TrainingDataFacts, TrainingRequest, TrainingTargetFacts, TrainingTask,
    DSL_TRAINING_RECIPE_METADATA_KEY,
};
use nirs4all_io_core::dataset::NamesFrom;
use serde_json::{json, Value};

use super::dsl_aggregation::{self, Scans};
use super::dsl_cut_target::{CUT_POINTS, CUT_TARGETS};
use super::dsl_dataset_rules::RunRows;
use super::dsl_operators::{
    check_augmentations, check_probabilities, Catalog, Operators, COPIES_TRAIN,
};
use super::dsl_pipeline::{Place, ReadRecipe, Start, Told, CLASS_VALUES, LEARNED_TASK};
use super::dsl_repetitions::applied_step;
use super::dsl_rows::{group_of_rows, rows_of, EXCLUDED_ROWS};
use super::dsl_sources::{positions_without_unit, Features, LACKED, REFERENCE};
use super::{dsl_units, training_dataset, with_learned_rows};
use crate::conformal_rows::RowIdentity;
use crate::methods::{DomainMode, MethodsDatasetOperands, NotGiven, READ_SOURCES};
use crate::methods_contracts::{unused_operands, MethodStep, TrainingFacts};
use crate::n4a_owner_portable::io_package_provider::{
    bind_reference_source, with_domains, RunProvider, NO_TARGET,
};
use crate::n4a_owner_portable::{raw_source_schema, training_facts};
use crate::run_store::{RANDOM_STATE, TRANSFER_CHOICE};
use crate::runs::RunError;

/// What the compilation reads.
pub(super) struct Prepared<'a> {
    pub recipe: &'a ReadRecipe,
    pub rows: &'a RunRows,
    pub features: &'a Features,
    pub catalog: &'a Catalog,
    /// The columns that some rows were given without, and the rows that nobody named.
    pub not_given: NotGiven,
    /// The sources that the steps read side by side. None for a run on one source.
    pub joined: Vec<String>,
    /// How several rows give the prediction of one sample, when the user asks for it.
    pub scans: Option<Scans>,
}

/// A recipe with the rows that it trains on.
pub(super) struct Compiled<'a> {
    pub provider: RunProvider,
    facts: TrainingFacts,
    pub operators: Operators<'a>,
    pub request: TrainingRequest,
    pub places: DslPlaces,
    /// The targets that the models predict, among those of the dataset.
    pub targets: Vec<String>,
}

impl Compiled<'_> {
    /// The names of the classes of each target that the models predict. Numbers have none.
    pub(super) fn class_names(&self) -> Vec<Vec<String>> {
        let named = self.facts.target_names.iter().zip(&self.facts.class_labels);
        let named = named.filter(|(name, _)| self.targets.contains(name));
        named.map(|(_, classes)| classes.clone()).collect()
    }

    fn metadata(&mut self) -> &mut BTreeMap<String, Value> {
        &mut self.request.campaign.metadata
    }
}

impl<'a> Prepared<'a> {
    pub(super) fn of(
        recipe: &'a ReadRecipe,
        rows: &'a RunRows,
        features: &'a Features,
        catalog: &'a Catalog,
        mut not_given: NotGiven,
        told: &mut Told,
    ) -> Result<Self, String> {
        let data = &features.dataset;
        let unnamed = training_dataset::names(data, &data.rows.unnamed_rows());
        let unnamed = unnamed.into_iter().map(str::to_owned).collect();
        not_given.0.insert(NotGiven::NAMES.to_owned(), unnamed);
        let scans = dsl_aggregation::scans(data)?;
        let without = scans.as_ref().and_then(dsl_aggregation::unnamed);
        told.warnings.extend(without);
        let joined = features.columns.iter().map(|source| source.name.clone());
        Ok(Self {
            recipe,
            rows,
            features,
            catalog,
            not_given,
            joined: joined.collect(),
            scans,
        })
    }

    /// Whether the dataset has a target. Steps without a model can run on the spectra alone.
    fn is_taught(&self) -> bool {
        let target = self.features.dataset.target.as_ref();
        target.is_some_and(|target| !target.columns.is_empty())
    }

    /// The rows that the run reads, with their folds.
    fn provider(&self, operands: Option<MethodsDatasetOperands>) -> Result<RunProvider, String> {
        let (rows, data) = (self.rows, &self.features.dataset);
        let classes = self.catalog.task == TrainingTask::Classification;
        let classes = self.is_taught().then_some(classes);
        let provider = RunProvider::new(data, &self.features.read, classes, operands)?;
        let provider = provider.without_rows(&rows.unplaced.training)?;
        let of_file = rows.fold_file.as_ref().map(|folds| {
            let trained = provider.relations().records.iter();
            let trained = trained.map(|row| row.sample_id.as_str()).collect();
            folds.named(&rows_of(data, &[]), Some(&trained))
        });
        let of_file = of_file.transpose().map_err(|e| e.to_string())?;
        let grouped = rows.grouped.as_ref();
        let unread_groups = grouped.and_then(|grouped| group_of_rows(grouped, data));
        let provider = provider
            .with_folds(of_file.or_else(|| rows.folds.clone()))?
            .with_test_rows(&rows.unplaced.test)?
            .with_sources(&self.features.columns, &self.features.absent)
            .with_known_rows(&self.not_given, unread_groups.as_ref());
        Ok(provider)
    }

    fn data_facts(
        &self,
        provider: &RunProvider,
        facts: &TrainingFacts,
        targets: &[String],
    ) -> Result<TrainingDataFacts, String> {
        let named = facts.target_names.iter().zip(&facts.class_labels);
        let named = named.filter(|(name, _)| targets.contains(name));
        let input = facts.input_sample_ids.as_ref();
        let input = input.map(|ids| ids.iter().map(SampleId::new).collect());
        let joined_sources = match self.joined.len() {
            0 | 1 => Vec::new(),
            _ => self.joined.clone(),
        };
        let presence_columns = self.features.columns.iter().any(|source| source.presence);
        let absent_samples = match presence_columns && !joined_sources.is_empty() {
            true => provider.absent_training_samples(),
            false => BTreeMap::new(),
        };
        let refit_scope = match facts.declared_folds.is_empty() {
            false => self.rows.refit_scope.unwrap_or_default(),
            // A fit without folds has cut its rows already.
            true => RefitScope::FullTrain,
        };
        let sample_classes = match targets {
            [target] if self.catalog.stacks_classes => provider.classes(target)?,
            // A mean trains without the rows that have no class.
            [target] if self.catalog.averages_classes => {
                provider.classes(target).unwrap_or_default()
            }
            _ => BTreeMap::new(),
        };
        Ok(TrainingDataFacts {
            envelope: facts.envelope.clone(),
            relations: facts.relations.clone(),
            feature_set_id: facts.feature_set_id.clone(),
            source_ids: vec![facts.source_id.clone()],
            joined_sources,
            presence_columns,
            absent_samples,
            copied_rows: !provider.operands.copies.is_empty(),
            repetition_step: applied_step(&self.rows.dsl),
            targets: named
                .map(|(name, class_labels)| TrainingTargetFacts {
                    name: name.clone(),
                    unit: None,
                    class_labels: class_labels.clone(),
                })
                .collect(),
            task: self.catalog.task,
            input_sample_ids: input
                .transpose()
                .map_err(|e: dag_ml_data_crate::DataError| e.to_string())?,
            declared_folds: facts.declared_folds.clone(),
            declared_fold_ids: facts.declared_fold_ids.clone(),
            refit_scope,
            sample_classes,
            applied_steps: self.rows.applied_steps.clone(),
        })
    }

    /// Compile the recipe for these rows. `predicted` is the target that its models name.
    fn on(
        &self,
        provider: RunProvider,
        facts: TrainingFacts,
        targets: Vec<String>,
        predicted: Option<String>,
    ) -> Result<Compiled<'a>, RunError> {
        let catalog = self.catalog;
        let mut operators = Operators::new(catalog, &facts.target_names, predicted);
        if let (true, [target]) = (catalog.nearest_class, targets.as_slice()) {
            operators.classes = provider.class_numbers(target);
        }
        operators.several_sources = self.joined.len() > 1;
        operators.weigh_units = self.scans.is_none() && dsl_units::weigh_fits(&provider);
        let data = self.data_facts(&provider, &facts, &targets)?;
        let pipeline = &self.recipe.input.pipeline;
        let searched = pipeline.tuning.is_some();
        let compiled = compile_training_request_with_places(
            pipeline,
            &catalog.controllers,
            &data,
            &mut |operator| operators.admit(operator, searched),
        );
        let (request, places) = compiled.map_err(|error| match error.to_string() {
            message if !self.is_taught() && message.contains("requires fit input y") => {
                RunError::from(format!("{message}. {NO_TARGET}"))
            }
            _ => RunError::from(error),
        })?;
        Ok(Compiled {
            provider,
            facts,
            operators,
            request,
            places,
            targets,
        })
    }

    /// The operators name the target that they predict and the operands that they read. Both are
    /// part of the signed data identity, so a recipe that uses them is compiled again with them.
    /// `without_folds` is the library of a fit that has no folds: it learns from the rows of the
    /// final model.
    pub(super) fn compile(
        &self,
        operands: Option<MethodsDatasetOperands>,
        without_folds: Option<&Path>,
        told: &mut Told,
    ) -> Result<Compiled<'a>, RunError> {
        let provider = self.provider(None)?;
        let facts = training_facts(&provider);
        let first = Vec::from_iter(facts.target_names.first().cloned());
        let mut made = self.on(provider, facts, first, None)?;
        let mut predicted = None;
        let operands = self.operands(operands, &made.operators.seen, told)?;
        if operands.is_some() || made.facts.target_names.len() > 1 {
            predicted = made.operators.named_target()?;
            let targets = match &predicted {
                Some(name) => vec![name.clone()],
                None => made.facts.target_names,
            };
            let provider = self.provider(operands)?;
            let facts = training_facts(&provider);
            made = self.on(provider, facts, targets, predicted.clone())?;
        }
        if let Some(library) = without_folds {
            let mut facts = made.facts;
            let provider = with_learned_rows(made.provider, &mut facts, made.request, library)?;
            made = self.on(provider, facts, made.targets, predicted)?;
        }
        Ok(made)
    }

    /// The operands of the request with those of the dataset, and the source that a step fits
    /// against.
    fn operands(
        &self,
        given: Option<MethodsDatasetOperands>,
        steps: &[MethodStep],
        told: &mut Told,
    ) -> Result<Option<MethodsDatasetOperands>, String> {
        let (data, read) = (&self.features.dataset, &self.features.read);
        let mut given = with_domains(given, data, read)?;
        if let Some(supplied) = &mut given {
            let mut unused = unused_operands(steps, supplied)?;
            supplied.domains.retain(|name, domain| {
                let read = !unused.contains(&format!("domains.{name}"));
                if read || domain.mode != DomainMode::Partition {
                    return true;
                }
                unused.retain(|unread| *unread != format!("domains.{name}"));
                told.warnings.push(format!(
                    "The {} rows of the partition `{name}` are not used: a transfer method reads \
                     them with `\"fit_inputs\": {{\"target_partition\": \"{name}\"}}`.",
                    domain.rows.len()
                ));
                false
            });
            if !unused.is_empty() {
                return Err(format!(
                    "no pipeline step reads the operands {}",
                    unused.join(", ")
                ));
            }
        }
        bind_reference_source(data, read, steps, given)
    }

    /// Refuse what cannot run, and tell what the user has to know, before any fit.
    pub(super) fn check(&self, made: &Compiled<'_>, told: &mut Told) -> Result<(), RunError> {
        let (catalog, graph) = (self.catalog, &made.request.graph);
        let read = match made.operators.splits_spectra {
            true => self.joined.iter().map(String::as_str).collect(),
            false => sources_read(graph, &self.joined),
        };
        self.features.check_read(&read)?;
        let inner = inner_folds_warning(&made.operators.inner_folds, made.provider.relations());
        told.warnings.extend(inner);
        for name in &made.operators.trained {
            told.warnings.push(format!("`{name}` was trained before this run, and the run uses it as it is. If it saw rows of this dataset, the validation and test scores are too good"));
        }
        self.tell_classes(made, told)?;
        let weighs = made.operators.weigh_units;
        let notices = &mut told.notices;
        let warnings = check_augmentations(graph, catalog, &made.facts, weighs, notices)?;
        told.warnings.extend(warnings);
        self.tell_rows(made, &mut told.notices);
        check_probabilities(&made.request, catalog)?;
        let method = |id: &str| catalog.method(id).ok();
        let positions = positions_without_unit(graph, method, self.features);
        told.notices.extend(positions);
        Ok(())
    }

    /// What the classes of the target make of the predictions.
    fn tell_classes(&self, made: &Compiled<'_>, told: &mut Told) -> Result<(), String> {
        let names = &made.facts.target_names;
        let gives_probabilities = |step: &MethodStep| {
            let method = self.catalog.method(&step.method_id);
            step.role == "classifier"
                && method.is_ok_and(|method| method.capabilities.contains("predict_proba"))
        };
        if names.len() > 1
            && made.operators.named_target()?.is_none()
            && made.operators.seen.iter().any(gives_probabilities)
        {
            told.warnings.push("No class probabilities are kept for a target of several columns, which have no common classes: the results have the classes, and no metric of probabilities".into());
        }
        for (name, classes) in names.iter().zip(made.provider.class_labels()) {
            let learned = (self.catalog.task, classes.as_slice());
            if let (TrainingTask::Classification, [only]) = learned {
                told.warnings.push(format!("The training rows have one class of `{name}`, `{only}`: the model predicts it for every row, and the scores compare nothing"));
            }
        }
        Ok(())
    }

    /// What the rows are, when several of them are of one sample.
    fn tell_rows(&self, made: &Compiled<'_>, notices: &mut Vec<String>) {
        let copies = made.provider.operands.copies.len();
        if copies > 0 {
            let what = ["copies of training rows", "copy of a training row"];
            let what = what[usize::from(copies == 1)];
            notices.push(format!("the dataset has {copies} {what}. {COPIES_TRAIN}"));
        }
        // IO takes this column for the names of the samples, also when nobody declared it.
        let scans = self.rows.scans.as_ref().map(|(scans, _)| scans);
        let data = scans.unwrap_or(&self.rows.data);
        if data.scans.repetition.as_deref() == Some("sample_id") {
            let rows = data.len() - copies;
            let samples = (0..data.len()).map(|row| data.rows.origin(row));
            let samples = samples.collect::<BTreeSet<_>>().len();
            notices.push(format!("the metadata column `sample_id` names {samples} samples for {rows} rows: the rows of one sample stay in one part of each fold"));
        }
    }

    /// How several rows give one prediction. `aggregate` asks for the scores by unit beside a
    /// training that counts every row. Without it, each independent unit counts once.
    pub(super) fn count_units(&mut self, made: &mut Compiled<'_>) -> Result<(), String> {
        if self.scans.is_none() && dsl_units::count_once(&mut made.request, &made.provider)? {
            let units = dsl_units::units(&self.features.dataset, self.catalog.task)?;
            self.scans = Some(units);
        }
        Ok(())
    }

    /// Write in the request what its results and its model file tell beside the recipe.
    pub(super) fn write_facts(&self, made: &mut Compiled<'_>, told: &mut Told) {
        let (rows, needs) = (self.rows, &self.recipe.needs);
        leave_unused_controllers(&mut made.request);
        let random_state = self.catalog.random_state(&made.request, needs.seeded);
        let values = self.class_values(made);
        let names = json!(made.facts.target_names);
        // New rows must have the variables of the training data: a `.n4a` file checks them.
        let schema = raw_source_schema(&self.features.dataset, &self.features.source_id);
        let metadata = made.metadata();
        metadata.insert("native_pipeline_target_names".into(), names);
        metadata.insert(RANDOM_STATE.into(), random_state);
        metadata.extend(values.map(|values| (CLASS_VALUES.to_owned(), values)));
        metadata.extend(schema.map(|schema| ("raw_source_schema".to_owned(), schema)));
        let target = self.features.dataset.target.as_ref();
        if target.is_some_and(|target| target.names_from != NamesFrom::User) && self.is_taught() {
            metadata.insert(training_dataset::UNNAMED_TARGETS.into(), json!(true));
        }
        if rows.undeclared {
            metadata.insert(LEARNED_TASK.into(), json!(self.catalog.task));
        }
        if let Some(points) = &rows.cut_points {
            metadata.insert(CUT_POINTS.into(), json!(points));
            if !rows.cut_names.is_empty() {
                metadata.insert(CUT_TARGETS.into(), json!(rows.cut_names));
            }
        }
        if !rows.excluded.is_empty() {
            metadata.insert(EXCLUDED_ROWS.into(), json!(rows.excluded));
        }
        if let Some(transfer) = &rows.transfer {
            told.notices.push(format!(
                "`auto_transfer_preproc` chose {} from the spectra of the training rows and of the {} test rows, without any target",
                transfer.chosen, transfer.record["n_test"]
            ));
            metadata.insert(TRANSFER_CHOICE.into(), transfer.record.clone());
        }
    }

    /// The classes of each target that are numbers. The names of the others are in the model.
    fn class_values(&self, made: &Compiled<'_>) -> Option<Value> {
        let provider = &made.provider;
        let names = made.facts.target_names.iter().zip(provider.class_labels());
        let values = names.map(|(name, labels)| match labels.is_empty() {
            true => json!(provider.class_numbers(name)),
            false => json!([]),
        });
        (self.catalog.task == TrainingTask::Classification).then(|| values.collect())
    }

    /// Write which dataset trains the model, and the names that nobody gave to its rows.
    pub(super) fn write_dataset(&self, made: &mut Compiled<'_>, start: &Start) {
        let data = &self.features.dataset;
        let unnamed = data.rows.unnamed_rows();
        let parent = RowIdentity::parent_of(&start.given);
        let metadata = made.metadata();
        metadata.extend([training_dataset::identity(&start.dataset)]);
        metadata.extend(parent.as_ref().map(training_dataset::parent));
        metadata.extend(training_dataset::row_samples(data, &unnamed));
        let unnamed = training_dataset::names(data, &unnamed);
        metadata.insert(training_dataset::NUMBERED.into(), json!(unnamed));
    }

    /// Write the recipe as the user wrote it, which a new training needs.
    pub(super) fn write_recipe(&self, made: &mut Compiled<'_>) -> Result<(), String> {
        if self.recipe.as_written.is_some() {
            let recipe = self.recipe.written().signed_value();
            let recipe = recipe.map_err(|e| e.to_string())?;
            let key = DSL_TRAINING_RECIPE_METADATA_KEY;
            made.metadata().insert(key.into(), recipe);
        }
        Ok(())
    }

    /// What new rows must have. The model file keeps it beside the recipe. `reference` is the
    /// source that a step fits against.
    pub(super) fn write_sources(
        &self,
        made: &mut Compiled<'_>,
        at: Place<'_>,
        reference: Option<&str>,
    ) -> Value {
        let features = self.features;
        let mut read = json!({"source_id": features.source_id});
        if !self.joined.is_empty() {
            read = json!({"source_id": "", "sources": features.schemas});
            if self.recipe.needs.fills_missing_sources {
                read["presence"] = json!(true);
                read[LACKED] = json!(features.lacked);
            }
        }
        if let Some((_, count)) = &self.rows.scans {
            read["source_id"] = json!(at.source_id);
            read["repetitions"] = json!(count);
            if self.joined.is_empty() {
                let source = self.rows.data.source(&features.source_id);
                let schema = source.map(|source| json!([source.schema()]));
                read["sources"] = schema.unwrap_or_default();
            }
        }
        if let Some(reference) = reference {
            read[REFERENCE] = json!(reference);
        }
        if read.get("sources").is_some() || reference.is_some() {
            made.metadata().insert(READ_SOURCES.into(), read.clone());
        }
        read
    }
}

/// A recipe without one of these steps keeps its request and its fingerprint.
fn leave_unused_controllers(request: &mut TrainingRequest) {
    for kind in [
        NodeKind::Tag,
        NodeKind::YTransform,
        NodeKind::PredictionJoin,
    ] {
        if request.graph.nodes.iter().any(|node| node.kind == kind) {
            continue;
        }
        let manifests = &mut request.controller_manifests;
        manifests.retain(|manifest| manifest.operator_kind != kind);
        if kind == NodeKind::YTransform {
            for manifest in manifests {
                let ports = &mut manifest.input_ports;
                ports.retain(|port| port.kind != PortKind::Target);
            }
        }
    }
}
