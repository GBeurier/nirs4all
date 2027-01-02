//! The rows of a run for DAG-ML: which ones train, which ones test, and their numbers.
//!
//! IO has the checked dataset and gathers its numbers. DAG-ML has the folds, the training and the
//! selection. This module has no Methods runtime and reads no file: the native crate and, through
//! `n4a_owner_portable`, `wasm-native` compile it, and each one uses a part of it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, PoisonError};

use dag_ml_core::{
    data_binding_requirement_key, BranchViewMode, BranchViewPlan, ControllerId, DagMlError,
    DataBinding, DataMaterializationRequest, DataProviderViewSpec, DataViewRequest,
    ExternalDataPlanEnvelope, FoldAssignment, FoldId, FoldPartitionMode, FoldSet, HandleKind,
    HandleRef, NumericMatrix, NumericView, NumericViewData, NumericViewRequest, Phase,
    PredictCohort, PredictCohortRole, RuntimeDataProvider, SampleId, SampleRelationSet, Shared,
    SplitFoldIndices, TrainingDataIdentity, TrainingTargets,
};
use dag_ml_data_crate::{digest, Codes, Matrix, NONE};
use nirs4all_io_core::dataset::{
    self as io, matrix_of, Cell, CheckedDataset, Classes, Dataset, Digest, Joined, Name, Source,
    Task,
};
use nirs4all_io_dagml::{DatasetProvider, ReadSources};
use serde_json::Value;

use crate::methods::ShownSteps;
use crate::methods_contracts::{
    target_source, Domain, DomainMode, FeatureAxis, FitDeclarations, MethodStep,
    MethodsDatasetOperands, NotGiven, SourceColumns,
};

pub(crate) const NO_TARGET: &str = "the dataset has no target that is a number. Give the targets with the data, or name their column of the file in `target_column`";

/// How many rows without a prediction a warning names.
const UNPLACED_ROWS_SHOWN: usize = 5;

/// The sets of rows that a run keeps.
const KEPT_SETS: usize = 64;

/// The numbers that a run of a small dataset keeps: 64 MiB.
const KEPT_NUMBERS: usize = 8 << 20;

/// The folds that the dataset lists by their rows.
pub(crate) fn listed_folds(data: &CheckedDataset) -> Result<Option<Vec<FoldAssignment>>, String> {
    let folds = data.listed_folds.iter().map(|fold| {
        let named = FoldAssignment {
            fold_id: FoldId::new(&*fold.id).map_err(|error| format!("folds: {error}"))?,
            train_sample_ids: names_of(data, &fold.train),
            validation_sample_ids: names_of(data, &fold.validation),
            metadata: BTreeMap::new(),
        };
        Ok(named.of_repetition(fold.repetition))
    });
    let folds = folds.collect::<Result<Vec<_>, String>>()?;
    Ok((!folds.is_empty()).then_some(folds))
}

pub(super) fn names_of(data: &Dataset, rows: &[u32]) -> Vec<SampleId> {
    let names = rows
        .iter()
        .map(|row| data.rows.names[*row as usize].clone());
    names.collect()
}

/// Whether each of `count` rows is one of these.
fn marked(rows: &[u32], count: usize) -> Vec<bool> {
    let mut marks = vec![false; count];
    for row in rows {
        marks[*row as usize] = true;
    }
    marks
}

/// The sources that the run reads, in the order of their columns.
pub(super) fn sources_of<'a>(data: &'a Dataset, read: &ReadSources) -> Vec<&'a Source> {
    let places = read.places.iter();
    places.map(|place| &data.sources[*place]).collect()
}

/// The only source, when each of its rows is a line of numbers. Its columns then have their own
/// names, without the one of the source.
fn plain<'a>(sources: &[&'a Source], presence: bool) -> Option<&'a Source> {
    let [source] = sources else {
        return None;
    };
    let lines = source.axes.len() == 1 && !source.is_series() && !source.has_words();
    (lines && !presence).then_some(*source)
}

/// The names of the columns of a matrix. Spectra without names have those of their wavelengths.
fn feature_names(sources: &[&Source], presence: bool) -> Result<Vec<String>, String> {
    let Some(source) = plain(sources, presence) else {
        let joined = Joined::of(sources, presence, &Default::default())?;
        return Ok(joined.names.iter().map(ToString::to_string).collect());
    };
    let mut axes = source.axes.iter();
    let axis = axes.find(|axis| *axis.name == *"wavelength" && source.features.is_none());
    if let Some(places) = axis.and_then(|axis| axis.places.as_ref()) {
        let name = |place: Cell| match place {
            Cell::Text(text) => text.to_string(),
            number => number.json().to_string(),
        };
        return Ok(places.cells().map(name).collect());
    }
    let names = source.column_names()?;
    Ok(names.iter().map(ToString::to_string).collect())
}

/// The domain with one line of `numbers` for each of these rows.
fn domain_of(
    mode: DomainMode,
    feature_ids: Vec<String>,
    names: impl Iterator<Item = String>,
    numbers: &Matrix,
) -> Domain {
    Domain {
        mode,
        feature_ids,
        rows: names.zip(numbers.iter().map(<[f64]>::to_vec)).collect(),
        origins: BTreeMap::new(),
    }
}

/// Add the domains of the dataset to the operands of a request. A domain with the sources of the
/// dataset gives those that the run reads.
pub(crate) fn with_domains(
    operands: Option<MethodsDatasetOperands>,
    data: &CheckedDataset,
    read: &ReadSources,
) -> Result<Option<MethodsDatasetOperands>, String> {
    if data.domains.is_empty() {
        return Ok(operands);
    }
    let mut operands = operands.unwrap_or_default();
    for (name, apart) in &data.domains {
        let names = |sources: &[Source]| sources.iter().map(|s| s.name.clone()).collect::<Vec<_>>();
        let same = names(&apart.sources) == names(&data.sources);
        let sources = match same {
            true => read.places.iter().map(|at| &apart.sources[*at]).collect(),
            false => apart.sources.iter().collect::<Vec<_>>(),
        };
        let presence = same && read.presence;
        if !presence
            && sources
                .iter()
                .any(|source| !source.absent_rows().is_empty())
        {
            return Err(format!("invalid reference domain `{name}`"));
        }
        let mode = match apart.mode {
            io::DomainMode::Paired => DomainMode::Paired,
            io::DomainMode::Independent => DomainMode::Independent,
            io::DomainMode::Partition => DomainMode::Partition,
        };
        let rows = (0..apart.names.len() as u32).collect::<Vec<_>>();
        let numbers = matrix_of(&sources, presence, &rows)?;
        let columns = feature_names(&sources, presence)?;
        let rows = apart.names.iter().map(ToString::to_string);
        let mut domain = domain_of(mode, columns, rows, &numbers);
        for (row, name) in apart.names.iter().enumerate() {
            if let Some(origin) = apart.origins.text(row).filter(|origin| *origin != &**name) {
                domain.origins.insert(name.to_string(), origin.to_owned());
            }
        }
        operands.domains.insert(name.clone(), domain);
    }
    Ok(Some(operands))
}

/// Add the source that `fit_inputs.target_source` names to the operands, as the training rows of a
/// paired domain. Other recipes keep `operands` unchanged.
pub(crate) fn bind_reference_source(
    data: &CheckedDataset,
    read: &ReadSources,
    steps: &[MethodStep],
    operands: Option<MethodsDatasetOperands>,
) -> Result<Option<MethodsDatasetOperands>, String> {
    let Some(position) = target_source(steps)? else {
        return Ok(operands);
    };
    let ([_, _], [place]) = (data.sources.as_slice(), read.places.as_slice()) else {
        return Err("target_source requires a dataset with exactly two sources".into());
    };
    let other = &data.sources[position];
    if position == *place {
        return Err(format!(
            "target_source {position} is `{}`, the source of the features",
            other.name
        ));
    }
    if let Some(reason) = other.incomplete(&data.rows.names) {
        return Err(reason);
    }
    let features = feature_names(&[&data.sources[*place]], read.presence)?;
    let own = feature_names(&[other], false)?;
    // Instruments with as many channels are compared channel by channel, whatever
    // the two name them. Equal names in another order are matched by name.
    let same_names = features.iter().collect::<BTreeSet<_>>() == own.iter().collect();
    let columns = match own.len() == features.len() && !same_names {
        true => features,
        false => own,
    };
    let rows = data.rows.of_partition("train");
    let numbers = other.matrix(&rows)?;
    let names = names_of(data, &rows).into_iter();
    let names = names.map(|name| name.to_string());
    let domain = domain_of(DomainMode::Paired, columns, names, &numbers);
    let mut operands = operands.unwrap_or_default();
    let name = FitDeclarations::source_domain(position);
    if operands.domains.insert(name.clone(), domain).is_some() {
        return Err(format!("domain `{name}` is reserved for target_source"));
    }
    Ok(Some(operands))
}

/// The identity of what the steps read beside the dataset.
fn operands_digest(operands: &mut MethodsDatasetOperands) -> Result<Digest, String> {
    let domains = std::mem::take(&mut operands.domains);
    let settings = serde_json::to_string(operands).map_err(|error| error.to_string())?;
    let made = digest("nirs4all.core.operands.1", |hash| {
        hash.text(&settings);
        hash.count(domains.len());
        for (name, domain) in &domains {
            hash.text(name);
            hash.bytes(&[domain.mode as u8]);
            hash.texts(domain.feature_ids.iter().map(String::as_str));
            hash.count(domain.rows.len());
            for (row, cells) in &domain.rows {
                hash.text(row);
                hash.count(cells.len());
                hash.numbers(cells);
            }
            hash.count(domain.origins.len());
            for (row, origin) in &domain.origins {
                hash.text(row);
                hash.text(origin);
            }
        }
    });
    operands.domains = domains;
    Ok(made)
}

/// The relations of every row, with the columns of metadata as texts. The splitters, the branches
/// and the operands read them there.
pub(super) fn described(data: &CheckedDataset) -> Shared<SampleRelationSet> {
    let mut relations = data.relations().clone();
    if data.metadata.is_empty() {
        return relations;
    }
    let records = &mut relations.records;
    for (name, column) in &data.metadata {
        let texts = column.texts();
        for (row, record) in records.iter_mut().enumerate() {
            let cell = texts.text(row).map_or(Value::Null, Value::from);
            record.metadata.insert(name.clone(), cell);
        }
    }
    relations
}

/// The relations of these rows.
pub(super) fn relations_of(
    all: &Shared<SampleRelationSet>,
    rows: &[u32],
) -> Shared<SampleRelationSet> {
    if rows.len() == all.records.len() {
        return all.clone();
    }
    let records = rows.iter().map(|row| all.records[*row as usize].clone());
    let records = records.collect();
    SampleRelationSet { records }.into()
}

/// The numbers that the training rows have for each target, and what to say of the classes that
/// only test rows have.
fn read_classes(
    data: &Dataset,
    names: &[String],
    classes: &Classes,
    operands: &mut MethodsDatasetOperands,
) -> Vec<String> {
    let (train, test) = (
        data.rows.of_partition("train"),
        data.rows.of_partition("test"),
    );
    let mut test_classes = Vec::new();
    for (target, column) in names.iter().zip(&classes.columns) {
        let known = |rows: &[u32]| {
            let codes = rows.iter().map(|row| column.numbers[*row as usize]);
            let mut codes = codes.filter(|code| !code.is_nan()).collect::<Vec<_>>();
            codes.sort_by(f64::total_cmp);
            codes
        };
        let mut trained = known(&train);
        trained.dedup();
        for rows in known(&test).chunk_by(|one, other| one == other) {
            let code = rows[0];
            let order = |class: &f64| class.partial_cmp(&code).expect("a class is a number");
            if trained.binary_search_by(order).is_ok() {
                continue;
            }
            let names = column.names.as_ref();
            let name = names.and_then(|names| names.get(code as usize));
            let name = name.map_or_else(|| code.to_string(), ToString::to_string);
            let (s, have) = [("s", "have"), ("", "has")][usize::from(rows.len() == 1)];
            test_classes.push(format!(
                "{} test row{s} {have} the class `{name}` of `{target}`, which no training row has: no model can predict it, so each prediction there is wrong",
                rows.len()
            ));
        }
        if let Some(names) = column.names.as_ref().filter(|names| !names.is_empty()) {
            let names = names.iter().map(ToString::to_string).collect();
            operands.class_names.insert(target.clone(), names);
        }
        operands.classes.insert(target.clone(), trained);
    }
    test_classes
}

/// The numbers of some rows, for the next step that reads the same ones.
struct Gathered {
    rows: Vec<u32>,
    view: NumericView,
}

/// Take away the sets read the longest ago, until `numbers` more make `room` or less.
fn make_room(kept: &mut Vec<Gathered>, numbers: usize, room: usize) {
    let sizes = kept.iter().map(|set| {
        let targets = set.view.y.as_ref().map_or(0, |y| y.values.len());
        set.view.x.values.len() + targets
    });
    let mut left = sizes.clone().sum::<usize>() + numbers;
    let out = sizes.take_while(|size| {
        let out = left > room;
        left -= size;
        out
    });
    let out = out.count().max((kept.len() + 1).saturating_sub(KEPT_SETS));
    kept.drain(..out);
}

/// The rows of one run. A row is its place in the dataset.
///
/// A set of rows, such as the training side of a fold, is gathered once: the steps, the variants
/// and the phases that read it share its numbers. The sets that are kept have together as many
/// numbers as the whole dataset, or [`KEPT_NUMBERS`] when it is smaller. The ones read the longest
/// ago go before a new set is gathered, so a large dataset keeps the sides of one fold.
pub struct RunProvider {
    dataset: CheckedDataset,
    provider: DatasetProvider,
    pub(crate) operands: Arc<MethodsDatasetOperands>,
    external_envelope: ExternalDataPlanEnvelope,
    /// Every row of the dataset.
    dataset_rows: Shared<SampleRelationSet>,
    /// The training rows of the run, in the order of the dataset. A copy is not one of them, so no
    /// fold, split or score can read it.
    training: Vec<u32>,
    relations: Shared<SampleRelationSet>,
    /// For each row, whether a model can learn from it: the training rows and their copies.
    teaches: Vec<bool>,
    /// For each row, whether it is a training row that takes no part in the run.
    left_out: Vec<bool>,
    /// The rows and operands that training does not use.
    warnings: Vec<String>,
    source_id: String,
    pub(crate) declares_folds: bool,
    /// The folds that the request lists, or those of the dataset without the rows left out.
    listed_folds: Vec<FoldAssignment>,
    /// The rows that each source lacks.
    absent: Vec<(String, Vec<u32>)>,
    /// Empty when no target has a value.
    target_names: Vec<String>,
    /// The names that IO gave to the classes of each target, for classes of texts only.
    categories: Vec<Vec<String>>,
    /// What to say about the classes that only test rows have.
    test_classes: Vec<String>,
    gathered: Mutex<Vec<Gathered>>,
    identities: Mutex<BTreeMap<String, TrainingDataIdentity>>,
    /// What the charts of the recipe show.
    pub(crate) shown: Option<Arc<ShownSteps>>,
}

impl RunProvider {
    /// `classification` is what the models learn. Steps without a model have none, and then the
    /// dataset can have no target.
    pub(crate) fn new(
        data: &CheckedDataset,
        read: &ReadSources,
        classification: Option<bool>,
        mut operands: Option<MethodsDatasetOperands>,
    ) -> Result<Self, String> {
        let declared = data.task.unwrap_or(Task::Regression);
        let classes = classification.unwrap_or(declared == Task::Classification);
        if classes != (declared == Task::Classification) {
            return Err(format!(
                "the role of the model and the task_type `{}` of the dataset disagree",
                declared.text()
            ));
        }
        let operands_digest = operands.as_mut().map(operands_digest).transpose()?;
        let provider = DatasetProvider::new(data, read, operands_digest.as_ref())?;
        let columns = &provider.classes().columns;
        let target = data.target.as_ref().filter(|_| !columns.is_empty());
        let target_names = target.into_iter().flat_map(|target| &target.names);
        let target_names = target_names.map(ToString::to_string).collect::<Vec<_>>();
        if classification.is_some() && target_names.is_empty() {
            return Err(NO_TARGET.to_string());
        }

        let mut operands = operands.unwrap_or_default();
        give_features(&mut operands, &sources_of(data, read), read.presence)?;
        let dataset_rows = described(data);
        operands
            .prepare(&dataset_rows)
            .map_err(|error| error.to_string())?;
        for (row, name) in data.rows.names.iter().enumerate() {
            if let Some(copied) = data.rows.copied(row) {
                let copied = data.rows.names[copied].clone();
                operands.copies.insert(name.clone(), copied);
            }
        }
        let test_classes = match classes {
            true => read_classes(data, &target_names, provider.classes(), &mut operands),
            false => Vec::new(),
        };
        let names = |names: &Arc<[Name]>| names.iter().map(ToString::to_string).collect();
        let categories = columns.iter().map(|column| column.names.as_ref());
        let categories = categories.map(|known| known.map(names).unwrap_or_default());
        let categories = categories.collect();

        let sizes = data.rows.partition_sizes();
        let mut partitions = sizes.keys();
        if !partitions.all(|part| ["train", "test", "predict"].contains(&&**part)) {
            return Err(
                "Native training requires one train, test or predict partition tag per relation"
                    .into(),
            );
        }
        let mut warnings = data.warnings().to_vec();
        for partition in ["predict", "test"] {
            if let Some(rows) = sizes.get(partition) {
                warnings.push(format!(
                    "not predicted during training: {rows} rows of the `{partition}` partition"
                ));
            }
        }
        // DAG-ML requires sorted warnings.
        warnings.sort();
        let mut training = data.rows.of_partition("train");
        if training.is_empty() {
            return Err("Native training requires at least one train relation".into());
        }
        training.retain(|row| data.rows.copied(*row as usize).is_none());

        let envelope = provider.envelope();
        let target_fingerprint = envelope.target_content_fingerprint.clone();
        let external_envelope = ExternalDataPlanEnvelope {
            schema_version: 1,
            schema_fingerprint: envelope.schema_fingerprint.clone(),
            plan_fingerprint: envelope.plan_fingerprint.clone(),
            relation_fingerprint: None,
            data_content_fingerprint: envelope.data_content_fingerprint.clone(),
            target_content_fingerprint: target_fingerprint.filter(|_| !target_names.is_empty()),
            coordinator_relations: None,
            predict_cohort: None,
        };
        let mut run = Self {
            relations: dataset_rows.clone(),
            dataset_rows,
            training,
            teaches: Vec::new(),
            left_out: vec![false; data.len()],
            operands: Arc::new(operands),
            external_envelope,
            warnings,
            source_id: read.name.clone(),
            declares_folds: data.rows.folds.is_some(),
            listed_folds: Vec::new(),
            absent: Vec::new(),
            target_names,
            categories,
            test_classes,
            gathered: Mutex::default(),
            identities: Mutex::default(),
            shown: None,
            dataset: data.clone(),
            provider,
        };
        run.training_changed()?;
        Ok(run)
    }

    /// Write the training rows of the run in its relations and in the identity of its data.
    fn training_changed(&mut self) -> Result<(), String> {
        self.relations = relations_of(&self.dataset_rows, &self.training);
        self.teaches = marked(&self.training, self.dataset.len());
        for row in 0..self.dataset.len() {
            if let Some(copied) = self.dataset.rows.copied(row) {
                self.teaches[row] = self.teaches[copied];
            }
        }
        let fingerprint = self.relations.fingerprint();
        let fingerprint = fingerprint.map_err(|error| error.to_string())?;
        self.external_envelope.relation_fingerprint = Some(fingerprint);
        self.external_envelope.coordinator_relations = Some(self.relations.clone());
        self.identities = Mutex::default();
        Ok(())
    }

    /// Let the models of the folds and the final model predict the `test` rows, for
    /// their scores only: no fit and no selection reads them. A row with a hidden
    /// target is predicted and takes no part in the score of this target. The rows of
    /// `unplaced`, each with its reason, have no prediction.
    pub(crate) fn with_test_rows(
        mut self,
        unplaced: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let mut rows = self.dataset.rows.of_partition("test");
        if !unplaced.is_empty() {
            let shown = unplaced.iter().take(UNPLACED_ROWS_SHOWN);
            let mut shown = Vec::from_iter(shown.map(|(id, why)| format!("{id} ({why})")));
            if unplaced.len() > shown.len() {
                shown.push(format!("and {} more", unplaced.len() - shown.len()));
            }
            self.warnings.push(format!(
                "{} of {} test rows have no prediction and are left out of the test scores: {}",
                unplaced.len(),
                rows.len(),
                shown.join(", ")
            ));
            self.warnings.sort();
            let names = unplaced.keys().map(String::as_str);
            let mut places = self.dataset.rows.places(names);
            places.retain(|place| *place != NONE);
            let unplaced = marked(&places, self.dataset.len());
            rows.retain(|row| !unplaced[*row as usize]);
        }
        if rows.is_empty() {
            return Ok(self);
        }
        let columns = &self.provider.classes().columns;
        let hidden = rows.iter().filter(|row| {
            let mut targets = columns.iter().map(|column| column.numbers[**row as usize]);
            targets.any(f64::is_nan)
        });
        let hidden = hidden.count();
        let envelope = &mut self.external_envelope;
        let content = envelope.data_content_fingerprint.clone();
        let cohort = PredictCohort::from_relations(
            PredictCohortRole::ExternalTest,
            relations_of(&self.dataset_rows, &rows),
            self.target_names.clone(),
            content.ok_or("the dataset has no content fingerprint")?,
            envelope.target_content_fingerprint.clone(),
        );
        envelope.schema_version = 2;
        envelope.predict_cohort = Some(cohort.map_err(|error| error.to_string())?);
        envelope.validate().map_err(|error| error.to_string())?;
        self.identities = Mutex::default();
        self.warnings
            .retain(|warning| !warning.ends_with("rows of the `test` partition"));
        if hidden > 0 {
            self.warnings.push(format!(
                "{hidden} of {} test rows have a target without a value: they are predicted and \
                 left out of the test score of this target",
                rows.len()
            ));
        }
        self.warnings.append(&mut self.test_classes);
        self.warnings.sort();
        Ok(self)
    }

    /// The sources whose columns stand side by side in the matrix.
    /// `absent` has the rows that each one lacks.
    pub(crate) fn with_sources(mut self, sources: &[SourceColumns], absent: &[Vec<u32>]) -> Self {
        Arc::make_mut(&mut self.operands).sources = sources.to_vec();
        let absent = sources.iter().zip(absent);
        let absent = absent.map(|(source, rows)| (source.name.clone(), rows.clone()));
        self.absent = absent.collect();
        self
    }

    /// What the operators of a host have to know of the rows: the columns that the user did not
    /// give with them, and the group of each row when no fold reads it.
    pub(crate) fn with_known_rows(
        mut self,
        not_given: &NotGiven,
        unread_groups: Option<&Codes>,
    ) -> Self {
        let operands = Arc::make_mut(&mut self.operands);
        operands.not_given = not_given.clone();
        operands.unread_groups = unread_groups.cloned();
        self
    }

    /// The training samples that each source lacks.
    pub(crate) fn absent_training_samples(&self) -> BTreeMap<String, BTreeSet<SampleId>> {
        let training = marked(&self.training, self.dataset.len());
        let absent = self.absent.iter().map(|(name, rows)| {
            let rows = rows.iter().filter(|row| training[**row as usize]);
            let rows = rows.copied().collect::<Vec<_>>();
            let names = names_of(&self.dataset, &rows).into_iter().collect();
            (name.clone(), names)
        });
        absent
            .filter(|(_, rows): &(_, BTreeSet<_>)| !rows.is_empty())
            .collect()
    }

    /// Leave training rows out of the run, each with its reason. The folds that the dataset
    /// declares keep their other rows.
    pub(crate) fn without_rows(
        mut self,
        reasons: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let training = marked(&self.training, self.dataset.len());
        let places = self.dataset.rows.places(reasons.keys().map(String::as_str));
        let mut counts = BTreeMap::<&str, usize>::new();
        for (row, reason) in places.into_iter().zip(reasons.values()) {
            if row != NONE && training[row as usize] {
                *counts.entry(reason).or_default() += 1;
                self.left_out[row as usize] = true;
            }
        }
        if self.renames_folds() {
            self.listed_folds = self.declared_folds();
        }
        let left_out = counts.values().sum::<usize>();
        if left_out == 0 {
            return Ok(self);
        }
        let counts = counts.iter().map(|(why, count)| format!("{count} {why}"));
        let counts = counts.collect::<Vec<_>>().join(", ");
        let declared = self.training.len();
        let out = &self.left_out;
        self.training.retain(|row| !out[*row as usize]);
        if self.training.is_empty() {
            return Err(format!(
                "no training row can take part in the run: {counts}"
            ));
        }
        self.warnings.push(format!(
            "{left_out} of {declared} training rows take no part in the run: {counts}"
        ));
        self.warnings.sort();
        self.training_changed()?;
        Ok(self)
    }

    /// The folds that the rows of the dataset name, in the order of their names, without the rows
    /// left out. A copy is in no list: it trains where the row that it copies trains.
    fn declared_folds(&self) -> Vec<FoldAssignment> {
        let Some(labels) = &self.dataset.rows.folds else {
            return Vec::new();
        };
        let label = |row: &u32| labels.rows()[*row as usize];
        let used = self.training.iter().map(label).collect::<BTreeSet<_>>();
        let mut used = used.into_iter().collect::<Vec<_>>();
        used.sort_by_key(|code| &labels.words()[*code as usize]);
        let kept = self.training.iter().copied();
        let kept = kept.filter(|row| !self.left_out[*row as usize]);
        let folds = used.iter().enumerate().map(|(index, fold)| {
            let (validation, train) = kept
                .clone()
                .partition::<Vec<_>, _>(|row| label(row) == *fold);
            let fold_id = FoldId::new(format!("fold:declared:{index}"));
            FoldAssignment {
                fold_id: fold_id.expect("a number is a name of DAG-ML"),
                train_sample_ids: names_of(&self.dataset, &train),
                validation_sample_ids: names_of(&self.dataset, &validation),
                metadata: BTreeMap::new(),
            }
        });
        folds.collect()
    }

    /// Whether the folds of the dataset are in `listed_folds`, without the rows left out.
    fn renames_folds(&self) -> bool {
        self.left_out.contains(&true) || !self.operands.copies.is_empty()
    }

    /// Train on the folds that the request lists. A row may be validated several times or
    /// never. A row that no fold names leaves the training rows.
    pub(crate) fn with_folds(mut self, folds: Option<Vec<FoldAssignment>>) -> Result<Self, String> {
        let Some(mut folds) = folds else {
            return Ok(self);
        };
        if self.declares_folds {
            return Err("the folds are given twice: in `folds` and in the dataset".into());
        }
        if folds.is_empty() {
            return Err("`folds` lists no folds".into());
        }
        let ids = || {
            let folds = folds.iter();
            folds.flat_map(|fold| {
                let train = fold.train_sample_ids.iter();
                train.chain(&fold.validation_sample_ids)
            })
        };
        let places = self.dataset.rows.places(ids().map(SampleId::as_str));
        let training = marked(&self.training, self.dataset.len());
        let (mut named, mut unknown) = (vec![false; self.dataset.len()], BTreeSet::new());
        for (id, place) in ids().zip(&places) {
            let place = *place as usize;
            if training.get(place) == Some(&true) {
                named[place] = true;
            } else if self.left_out.get(place) != Some(&true) {
                unknown.insert(id);
            }
        }
        if let Some(id) = unknown.first() {
            return Err(format!(
                "a fold names `{id}`, which is not a training row of the dataset"
            ));
        }
        let mut places = places.into_iter();
        for fold in &mut folds {
            let sides = [&mut fold.train_sample_ids, &mut fold.validation_sample_ids];
            for side in sides {
                let mut out = places.by_ref().map(|place| self.left_out[place as usize]);
                side.retain(|_| out.next() == Some(false));
            }
        }
        let declared = self.training.len();
        self.training.retain(|row| named[*row as usize]);
        let mut sample_ids = names_of(&self.dataset, &self.training);
        sample_ids.sort();
        let set = FoldSet {
            id: "request:folds".into(),
            sample_ids,
            folds,
            sample_groups: BTreeMap::new(),
            partition_mode: FoldPartitionMode::Resampled,
            train_exclusion: Default::default(),
            target_missing_sample_ids: Vec::new(),
        };
        set.validate().map_err(|e| e.to_string())?;
        self.listed_folds = set.folds;
        let left_out = declared - self.training.len();
        if left_out > 0 {
            self.warnings.push(format!("{left_out} of {declared} training rows are in no fold, so the final model does not learn from them either"));
            self.warnings.sort();
            self.training_changed()?;
        }
        Ok(self)
    }

    /// Fit on the rows that the final model of a run learns from, or on all of them when
    /// there are too few to cut.
    pub(crate) fn with_learned_rows(
        mut self,
        rows: Result<Option<Vec<SampleId>>, String>,
    ) -> Result<Self, String> {
        let all = self.training.len();
        self.listed_folds.clear();
        match rows {
            Ok(Some(rows)) if rows.len() < all => {
                let kept = marked(&self.provider.rows(&rows)?, self.dataset.len());
                self.training.retain(|row| kept[*row as usize]);
                self.training_changed()?;
                self.warnings.push(format!("the model learns from {} of {all} training rows, as the final model of a run with these folds", rows.len()));
            }
            Ok(_) => {}
            Err(reason) => self.warnings.push(format!("the model learns from all training rows, because the splitter of the recipe cannot cut them: {reason}")),
        }
        self.warnings.sort();
        Ok(self)
    }

    /// The folds of the run as places among its training rows, and their names. The folds that the
    /// dataset declares for the same rows have no name: DAG-ML names them.
    pub(crate) fn listed_folds(&self) -> (Vec<SplitFoldIndices>, Vec<FoldId>) {
        let mut places = vec![0; self.dataset.len()];
        for (place, row) in self.training.iter().enumerate() {
            places[*row as usize] = place;
        }
        let rows = |ids: &[SampleId]| {
            let rows = self.provider.rows(ids);
            let rows = rows.expect("the folds name rows of the dataset");
            rows.into_iter().map(|row| places[row as usize]).collect()
        };
        let sides = |fold: &FoldAssignment| {
            let places = SplitFoldIndices {
                train: rows(&fold.train_sample_ids),
                validation: rows(&fold.validation_sample_ids),
                repetition: fold.repetition(),
            };
            (places, fold.fold_id.clone())
        };
        if self.declares_folds && !self.renames_folds() {
            let folds = self.declared_folds();
            return (folds.iter().map(|fold| sides(fold).0).collect(), Vec::new());
        }
        self.listed_folds.iter().map(sides).unzip()
    }

    /// The rows and operands that the training does not cover.
    pub(crate) fn unused_input_warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }

    pub fn external_envelope(&self) -> &ExternalDataPlanEnvelope {
        &self.external_envelope
    }

    /// The training rows of the run, without their copies.
    pub fn relations(&self) -> &Shared<SampleRelationSet> {
        &self.relations
    }

    /// The relations of the training rows, and of the test rows that the run predicts.
    pub(crate) fn run_relations(&self) -> Vec<&SampleRelationSet> {
        let test = self.external_envelope.predict_cohort.as_ref();
        let test = test.map(|cohort| &*cohort.relations);
        std::iter::once(&*self.relations).chain(test).collect()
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

    /// The names of the targets. Empty when the dataset has no value of a target.
    pub(crate) fn target_names(&self) -> &[String] {
        &self.target_names
    }

    /// The names of all classes of one target, by class number.
    pub(crate) fn categories(&self, target: &str) -> Option<&[String]> {
        let column = self.target_names.iter().position(|name| name == target)?;
        Some(&self.categories[column])
    }

    /// The names of the training classes of each target, by class number. Empty when
    /// the numbers are the classes. IO puts the names that only other rows have last.
    pub(crate) fn class_labels(&self) -> Vec<Vec<String>> {
        let targets = self.target_names.iter().zip(&self.categories);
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

    /// The place of a target among those of the dataset.
    fn target(&self, target: &str) -> Result<usize, String> {
        let column = self.target_names.iter().position(|name| name == target);
        column.ok_or_else(|| format!("the dataset has no target `{target}`"))
    }

    /// The class of each training sample, by its name or else by its number.
    pub(crate) fn classes(&self, target: &str) -> Result<BTreeMap<SampleId, String>, String> {
        let column = self.target(target)?;
        let names = &self.class_labels()[column];
        let codes = &self.provider.classes().columns[column].numbers;
        let classes = self.training.iter().map(|row| {
            let (id, code) = (
                &self.dataset.rows.names[*row as usize],
                codes[*row as usize],
            );
            if code.is_nan() {
                return Err(format!(
                    "`{id}` has no class; a stack of classifiers and `stratified_kfold` need it"
                ));
            }
            let name = names.get(code as usize).cloned();
            Ok((id.clone(), name.unwrap_or_else(|| code.to_string())))
        });
        classes.collect()
    }

    /// These targets of each training row, a class by its number. `None` for a missing value.
    pub(crate) fn training_targets(
        &self,
        targets: &[String],
    ) -> Result<BTreeMap<SampleId, Vec<Option<f64>>>, String> {
        let columns = targets.iter().map(|target| self.target(target));
        let columns = columns.collect::<Result<Vec<_>, _>>()?;
        if self.target_names.is_empty() {
            return Err("the training rows have no target".into());
        }
        let all = &self.provider.classes().columns;
        let rows = self.training.iter().map(|row| {
            let cells = columns.iter().map(|at| all[*at].numbers[*row as usize]);
            let cells = cells.map(|cell| (!cell.is_nan()).then_some(cell));
            let name = self.dataset.rows.names[*row as usize].clone();
            (name, cells.collect())
        });
        Ok(rows.collect())
    }

    /// The names of the rows, in the order of the dataset.
    pub(crate) fn given_order(&self) -> Vec<String> {
        let names = self.dataset.rows.names.iter();
        names.map(ToString::to_string).collect()
    }

    /// The envelope was checked where it was made, and never here.
    fn validate_binding(&self, binding: &DataBinding) -> dag_ml_core::Result<()> {
        binding.validate_against(&self.external_envelope)?;
        let representation = &self.provider.envelope().plan.output_representation;
        if binding.feature_set_id() != self.source_id
            || binding.source_ids.as_slice() != [self.source_id.as_str()]
            || binding.output_representation != representation.as_str()
        {
            return Err(refusal(format!(
                "Core Methods package binding `{}` must select only IO source `{}` and its exact output representation",
                data_binding_requirement_key(&binding.node_id, &binding.input_name),
                self.source_id
            )));
        }
        Ok(())
    }

    /// The places of the rows that a view names.
    fn rows_of(&self, view: &DataProviderViewSpec) -> dag_ml_core::Result<Vec<u32>> {
        let names = view.sample_ids.as_deref();
        let names = names.ok_or_else(|| refusal("the view names no row of the dataset"))?;
        self.provider.rows(names).map_err(refusal)
    }

    /// Refuse a fit on a row that is not a training row of the run, or a copy of one.
    fn check_taught(&self, rows: &[u32]) -> dag_ml_core::Result<()> {
        if rows.is_empty() || !rows.iter().all(|row| self.teaches[*row as usize]) {
            return Err(refusal("split scope differs from training relations"));
        }
        Ok(())
    }

    /// The features and the targets of these rows. The lock is held while they are gathered, so
    /// that two workers do not gather the same ones.
    fn view(&self, rows: Vec<u32>) -> dag_ml_core::Result<NumericView> {
        // Each step leaves a valid list, so the one of a worker that failed can be read.
        let kept = self.gathered.lock();
        let mut kept = kept.unwrap_or_else(PoisonError::into_inner);
        if let Some(at) = kept.iter().position(|set| set.rows == rows) {
            kept[at..].rotate_left(1);
        } else {
            let width = self.feature_count() + self.target_names.len();
            let room = (self.dataset.len() * width).max(KEPT_NUMBERS);
            make_room(&mut kept, rows.len() * width, room);
            let view = self.gather(&rows).map_err(refusal)?;
            kept.push(Gathered { rows, view });
        }
        let last = kept.last().expect("the list has the rows that were read");
        Ok(last.view.clone())
    }

    fn gather(&self, rows: &[u32]) -> Result<NumericView, String> {
        let (y, y_validity_masks) = match self.target_names.is_empty() {
            true => (None, None),
            false => {
                let (values, masks) = placeholders(self.provider.targets(rows));
                (Some(numeric(values)), masks)
            }
        };
        Ok(NumericView {
            y_validity_masks,
            sample_ids: names_of(&self.dataset, rows),
            x: numeric(self.provider.features(rows)?),
            y,
            target_names: self.target_names.clone(),
        })
    }
}

/// Give the operands the names of the columns, and the axis of a lone source.
fn give_features(
    operands: &mut MethodsDatasetOperands,
    sources: &[&Source],
    presence: bool,
) -> Result<(), String> {
    let names = feature_names(sources, presence)?;
    if !operands.feature_ids.is_empty() && operands.feature_ids != names {
        return Err("provider feature IDs disagree with IO".into());
    }
    let axes = plain(sources, presence).into_iter();
    let axes = axes.flat_map(|source| source.axes.iter());
    for (unit, places) in axes.filter_map(|axis| axis.positions()) {
        if operands.axis.is_some() {
            return Err("ambiguous feature axis".into());
        }
        operands.axis = Some(FeatureAxis {
            unit: unit.to_string(),
            coordinates: names.iter().cloned().zip(places.iter().copied()).collect(),
        });
    }
    operands.feature_ids = names;
    Ok(())
}

/// The targets with 0 for each value that was not measured, and the mask that tells which ones
/// were. None when all of them were.
fn placeholders(mut targets: Matrix) -> (Matrix, Option<Vec<Vec<bool>>>) {
    if !targets.values().iter().any(|cell| cell.is_nan()) {
        return (targets, None);
    }
    let measured = |line: &[f64]| line.iter().map(|cell| !cell.is_nan()).collect();
    let masks = targets.iter().map(measured).collect();
    for cell in targets.values_mut().iter_mut().filter(|cell| cell.is_nan()) {
        *cell = 0.0;
    }
    (targets, Some(masks))
}

pub(super) fn numeric(matrix: Matrix) -> NumericMatrix {
    NumericMatrix {
        rows: matrix.len(),
        cols: matrix.width(),
        values: matrix.into_numbers(),
    }
}

fn refusal(message: impl Into<String>) -> DagMlError {
    DagMlError::RuntimeValidation(message.into())
}

/// The dataset for DAG-ML. Its rows are in no table of handles: a request names the rows that it
/// reads.
fn handle(kind: HandleKind) -> dag_ml_core::Result<HandleRef> {
    Ok(HandleRef {
        handle: 1,
        kind,
        owner_controller: ControllerId::new("controller:data.provider")?,
    })
}

impl RuntimeDataProvider for RunProvider {
    fn materialize(&self, request: &DataMaterializationRequest) -> dag_ml_core::Result<HandleRef> {
        self.validate_binding(&request.binding)?;
        let cohort = &request.predict_cohort;
        if cohort.is_some() && *cohort != self.external_envelope.predict_cohort {
            return Err(refusal(
                "the request reads other rows than the test rows of the dataset",
            ));
        }
        handle(HandleKind::Data)
    }

    fn make_view(&self, request: &DataViewRequest) -> dag_ml_core::Result<HandleRef> {
        self.validate_binding(&request.binding)?;
        // The controllers choose the rows of a branch by metadata. They read all of them here.
        let by_metadata = |view: &BranchViewPlan| {
            let selector = &view.selector;
            view.mode == BranchViewMode::ByMetadata
                && !selector.metadata.is_empty()
                && selector.source_ids.is_empty()
                && selector.tags.is_empty()
                && selector.filter.is_none()
        };
        let branch = request.view.branch_view.as_ref();
        if branch.is_some_and(|view| !by_metadata(view)) {
            return Err(refusal(
                "Core DATA-002 Methods training does not support branch/fusion views",
            ));
        }
        handle(HandleKind::DataView)
    }

    fn training_data_identity(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<TrainingDataIdentity>> {
        self.validate_binding(binding)?;
        if self.target_names.is_empty() {
            return Ok(None);
        }
        let known = self.identities.lock();
        let mut known = known.unwrap_or_else(PoisonError::into_inner);
        let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
        if let Some(identity) = known.get(&key) {
            return Ok(Some(identity.clone()));
        }
        let envelope = &self.external_envelope;
        let identity = TrainingDataIdentity::from_binding_envelope(binding, envelope)?;
        known.insert(key, identity.clone());
        Ok(Some(identity))
    }

    fn refit_sample_ids(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<Vec<SampleId>>> {
        self.validate_binding(binding)?;
        Ok(Some(names_of(&self.dataset, &self.training)))
    }

    fn cv_test_cohort(&self, binding: &DataBinding) -> dag_ml_core::Result<Option<PredictCohort>> {
        self.validate_binding(binding)?;
        Ok(self.external_envelope.predict_cohort.clone())
    }

    fn source_presence(
        &self,
        binding: &DataBinding,
        _phase: Phase,
        source: &str,
    ) -> dag_ml_core::Result<Option<Vec<(SampleId, bool)>>> {
        let Some(cohort) = self.cv_test_cohort(binding)? else {
            return Ok(None);
        };
        let absent = self.absent.iter().find(|(name, _)| name == source);
        let absent = absent.map_or(&[][..], |(_, rows)| rows.as_slice());
        let absent = marked(absent, self.dataset.len());
        let ids = &cohort.physical_sample_ids;
        let rows = self.provider.rows(ids).map_err(refusal)?;
        let present = rows.into_iter().map(|row| !absent[row as usize]);
        Ok(Some(ids.iter().cloned().zip(present).collect()))
    }

    fn coordinator_relations(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<Shared<SampleRelationSet>>> {
        self.validate_binding(binding)?;
        Ok(Some(self.relations.clone()))
    }

    /// The targets alone: their features are not gathered.
    fn training_targets(
        &self,
        binding: &DataBinding,
        samples: &[SampleId],
    ) -> dag_ml_core::Result<Option<TrainingTargets>> {
        self.validate_binding(binding)?;
        if self.target_names.is_empty() {
            return Ok(None);
        }
        let rows = self.provider.rows(samples).map_err(refusal)?;
        self.check_taught(&rows)?;
        let (values, masks) = placeholders(self.provider.targets(&rows));
        Ok(Some(TrainingTargets {
            sample_ids: samples.to_vec(),
            values: values.into_vec(),
            mask: masks.map(|masks| masks.concat()),
            names: self.target_names.clone(),
        }))
    }

    fn numeric_view_capability(&self) -> dag_ml_core::Result<()> {
        Ok(())
    }

    fn preflight_numeric_view(&self, request: &NumericViewRequest) -> dag_ml_core::Result<()> {
        request.validate()?;
        self.validate_binding(&request.binding)
    }

    /// The dataset was checked at the entry, and the caller checks the answer with the request.
    fn numeric_view(&self, request: &NumericViewRequest) -> dag_ml_core::Result<NumericViewData> {
        let rows = self.rows_of(&request.fit_view)?;
        if request.phase != Phase::Predict {
            self.check_taught(&rows)?;
        }
        let mut fit = self.view(rows)?;
        if request.phase == Phase::Predict {
            (fit.y, fit.y_validity_masks) = (None, None);
        }
        let prediction = request.prediction_view.as_ref();
        let prediction = prediction.map(|view| self.view(self.rows_of(view)?));
        Ok(NumericViewData {
            fit,
            prediction: prediction.transpose()?,
        })
    }

    /// The rows to predict, without those of the fit.
    fn numeric_prediction_view(
        &self,
        request: &NumericViewRequest,
    ) -> dag_ml_core::Result<NumericView> {
        self.preflight_numeric_view(request)?;
        let view = request.prediction_view.as_ref();
        let view = view.ok_or_else(|| refusal("the request has no rows to predict"))?;
        self.view(self.rows_of(view)?)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "io_package_provider_tests.rs"]
mod tests;
