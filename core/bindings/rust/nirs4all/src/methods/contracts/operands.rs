//! Recipe references and provider data. Only references belong in a DAG node.
use super::{N4mManifestMethod, METHODS_ESTIMATOR_FIT_INPUTS_PARAM};
use dag_ml_core::{
    DagMlError, NumericMatrix, Result, SampleId, SampleRelation, SampleRelationSet, Shared,
};
use dag_ml_data_crate::{Codes, NONE};
use nirs4all_io_core::dataset::{Cell, Column, SourceSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct MethodsDatasetOperands {
    /// The cells that the user gives beside the dataset: metadata column -> sample or observation
    /// ID -> cell.
    pub metadata: BTreeMap<String, BTreeMap<String, Value>>,
    pub feature_ids: Vec<String>,
    pub axis: Option<FeatureAxis>,
    pub feature_groups: BTreeMap<String, i64>,
    /// The sources whose columns stand side by side, in their order. Empty for one source.
    #[serde(skip)]
    pub sources: Vec<SourceColumns>,
    pub domains: BTreeMap<String, Domain>,
    /// The rows of each domain as one matrix, from [`MethodsDatasetOperands::prepare`].
    #[serde(skip)]
    pub(crate) references: BTreeMap<String, ReferenceRows>,
    /// The rows of the run, from [`MethodsDatasetOperands::prepare`].
    #[serde(skip)]
    pub(crate) rows: KnownRows,
    /// The copies that the dataset has, each with the training row that it copies. A fit of
    /// this row reads them too.
    #[serde(skip)]
    pub copies: BTreeMap<SampleId, SampleId>,
    /// The groups that the user gave and that the folds do not keep together, for the operators
    /// of a host, in the order of the relations: these have none of them.
    #[serde(skip)]
    pub unread_groups: Option<Codes>,
    #[serde(skip)]
    pub not_given: NotGiven,
    /// Target -> sorted class labels of the training rows. Empty for a regression.
    #[serde(skip)]
    pub classes: BTreeMap<String, Vec<f64>>,
    /// Target -> the names of these classes, when they have some.
    #[serde(skip)]
    pub class_names: BTreeMap<String, Vec<String>>,
}

/// For a column of the rows, the rows that the user gave without it: [`NotGiven::NAMES`],
/// [`NotGiven::GROUPS`], or the name of a metadata column. IO fills their cells, because the rows
/// of a run can come from several inputs.
#[derive(Debug, Clone, Default)]
pub struct NotGiven(pub BTreeMap<String, BTreeSet<String>>);

impl NotGiven {
    pub const NAMES: &'static str = "/sample_ids";
    pub const GROUPS: &'static str = "/groups";

    /// Whether the user gave the column with every one of these rows. An operator of a host
    /// receives no other column, but for the names, which are numbers then.
    pub fn has<'a>(&self, column: &str, mut rows: impl Iterator<Item = &'a str>) -> bool {
        let without = self.0.get(column);
        without.is_none_or(|without| !rows.any(|row| without.contains(row)))
    }
}

/// Signed campaign entry of a model that reads several sources or repetitions: what its rows
/// must have. `source_id` is the source that the user named, `sources` has the schema of each
/// one, `presence` tells that each one ends with the column of [`SourceColumns::presence`], and
/// `repetitions` is the number of rows of each sample.
pub const READ_SOURCES: &str = "native_sources";

/// What a source has for each sample, when it is not a row of numbers.
#[derive(Debug, Clone, PartialEq)]
pub enum SourceForm {
    /// The lengths of the axes of an image or of a series. In the row of a sample, the last
    /// axis changes first.
    Tensor(Vec<usize>),
    /// A table. A cell that is not a number is 0, and one metadata column for each column of
    /// the table, with these names, has its JSON text.
    Table(Vec<String>),
}

/// The columns of one source in a matrix that holds several.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceColumns {
    pub name: String,
    /// With the presence.
    pub columns: usize,
    /// Unit and coordinates of the columns, at a fit.
    pub axis: Option<Arc<(String, Vec<f64>)>>,
    /// The last column is 1 for the samples that the source has, and 0 for the others, whose
    /// cells are 0.
    pub presence: bool,
    pub form: Option<SourceForm>,
    /// For a view that `feature_augmentation` made: its source, without a name when the step
    /// read every column.
    pub view_of: Option<String>,
}

impl SourceColumns {
    /// The columns of a source with this schema. None for series, which have no matrix.
    pub(crate) fn of_schema(schema: &SourceSchema, presence: bool) -> Option<Self> {
        let columns = schema.columns()?;
        let names = schema.features.as_ref();
        let names = names.filter(|names| names.len() == columns);
        let name = |column: usize| match names {
            Some(names) => format!("{}:{}", schema.name, names[column]),
            None => format!("{}:x{column}", schema.name),
        };
        let form = match schema.words {
            true => Some(SourceForm::Table((0..columns).map(name).collect())),
            false => {
                let shape = schema.axes.iter().map(|axis| axis.size);
                (schema.axes.len() > 1).then(|| SourceForm::Tensor(shape.collect()))
            }
        };
        Some(Self {
            name: schema.name.to_string(),
            columns: columns + usize::from(presence),
            axis: None,
            presence,
            form,
            view_of: None,
        })
    }

    /// The joined sources that the metadata of a campaign names. Empty for one row of numbers.
    pub fn signed(metadata: &BTreeMap<String, Value>) -> Result<Vec<Self>> {
        let read = metadata.get(READ_SOURCES);
        let presence = read.is_some_and(|read| read["presence"] == true);
        let sources = read.and_then(|read| read["sources"].as_array());
        let columns = sources.into_iter().flatten();
        let columns = columns.map(|schema| {
            let schema = SourceSchema::deserialize(schema).ok()?;
            Self::of_schema(&schema, presence)
        });
        let columns = columns.collect::<Option<Vec<_>>>().ok_or_else(|| {
            DagMlError::RuntimeValidation("a signed source has no name or no columns".into())
        })?;
        Ok(match columns.as_slice() {
            [one] if one.form.is_none() => Vec::new(),
            _ => columns,
        })
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureAxis {
    pub unit: String,
    pub coordinates: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Domain {
    pub mode: DomainMode,
    /// Absent: the columns of the training rows.
    #[serde(default)]
    pub feature_ids: Vec<String>,
    /// [`MethodsDatasetOperands::prepare`] takes them.
    pub rows: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    pub origins: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainMode {
    Paired,
    Independent,
    /// The raw rows of a partition of the dataset that has no fold and no score. They pass
    /// through the fitted steps before the one that reads them.
    Partition,
}

/// The rows of a domain. Their names are in order.
#[derive(Debug, Clone)]
pub(crate) struct ReferenceRows {
    pub places: Arc<BTreeMap<String, usize>>,
    pub x: NumericMatrix,
}

impl ReferenceRows {
    fn of(rows: BTreeMap<String, Vec<f64>>, cols: usize) -> Self {
        Self {
            places: Arc::new(rows.keys().cloned().zip(0..).collect()),
            x: NumericMatrix {
                values: rows.values().flatten().copied().collect(),
                rows: rows.len(),
                cols,
            },
        }
    }
}

/// What the relations say of the rows of a run.
#[derive(Debug, Clone, Default)]
pub(crate) struct KnownRows {
    relations: Shared<SampleRelationSet>,
    places: Arc<HashMap<SampleId, u32>>,
    /// For each row, the row that has the name of its sample, or [`NONE`].
    samples: Arc<[u32]>,
    groups: Option<Codes>,
    /// The rank of each word of `groups`.
    ranks: Arc<[i64]>,
    /// The groups say more than the names of the samples, which IO gives to each row in any case.
    grouped: bool,
    pub weighted: bool,
    /// The metadata that every row has.
    columns: OnceLock<BTreeMap<String, Column>>,
}

/// The rank of each word among those that a row has.
pub(crate) fn word_ranks(groups: &Codes) -> Arc<[i64]> {
    let mut used = vec![false; groups.words().len()];
    for code in groups.rows().iter().filter(|code| **code != NONE) {
        used[*code as usize] = true;
    }
    let words = groups.words().iter();
    let names = words.clone().zip(&used).filter(|(_, used)| **used);
    let ranks = dag_ml_core::group_ranks(names.map(|(word, _)| &**word));
    let ranks = words.map(|word| ranks.get(&**word).copied().unwrap_or(-1));
    ranks.collect()
}

/// The name of the sample of a row, when the row has another one.
fn sample_of(row: &SampleRelation) -> Option<&str> {
    let declared = || row.metadata.get("origin_id").and_then(Value::as_str);
    let origin = row.origin_sample_id.as_ref().map(SampleId::as_str);
    let origin = origin.or_else(declared);
    origin.filter(|origin| *origin != row.sample_id.as_str())
}

/// The cells of one column of metadata.
pub(crate) fn metadata_column(cells: &[&Value]) -> Column {
    if cells.iter().all(|cell| cell.is_null() || cell.is_string()) {
        return Column::of_texts(cells.iter().map(|cell| cell.as_str()));
    }
    Column::Mixed(cells.iter().map(|cell| metadata_cell(cell)).collect())
}

pub(crate) fn metadata_cell(cell: &Value) -> Cell {
    match cell {
        Value::Null => Cell::None,
        Value::Bool(cell) => Cell::Bool(*cell),
        Value::String(text) => Cell::Text(text.as_str().into()),
        Value::Number(number) => match number.as_f64() {
            Some(cell) => Cell::Number(cell, !number.is_f64()),
            None => Cell::Text(number.to_string().into()),
        },
        list => Cell::Text(list.to_string().into()),
    }
}

impl KnownRows {
    fn of(relations: &Shared<SampleRelationSet>) -> Result<Self> {
        let records = &relations.records;
        let mut places = HashMap::with_capacity(records.len());
        for (place, row) in (0..).zip(records) {
            let id = &row.sample_id;
            let Some(before) = places.insert(id.clone(), place) else {
                continue;
            };
            let before = &records[before as usize].metadata;
            refuse_conflict(id, &row.metadata, |name| before.get(name))?;
        }
        let named = records.iter().any(|row| sample_of(row).is_some());
        let samples = match named {
            true => {
                let names = records.iter().map(|row| row.sample_id.as_str());
                let names = names.zip(0..).collect::<HashMap<_, u32>>();
                let sample = |row| names.get(sample_of(row)?).copied();
                let samples = records.iter().map(|row| sample(row).unwrap_or(NONE));
                samples.collect()
            }
            false => Arc::default(),
        };
        let groups = records.iter().map(|row| row.group_id.as_ref());
        let groups = Codes::of(groups.map(|group| group.map(|group| group.as_str())));
        let has = |name: &str| records.iter().any(|row| row.metadata.contains_key(name));
        Ok(Self {
            relations: relations.clone(),
            places: Arc::new(places),
            samples,
            ranks: word_ranks(&groups),
            groups: Some(groups),
            grouped: named
                || !has("origin_id")
                || has("group_id")
                || has(dag_ml_core::INDEPENDENT_UNIT_KEY),
            weighted: records
                .iter()
                .any(|row| row.sample_influence_weight.is_some()),
            columns: OnceLock::new(),
        })
    }

    /// The place of a row among the relations.
    pub fn place(&self, id: &SampleId) -> Option<usize> {
        self.places.get(id).map(|place| *place as usize)
    }

    pub fn row(&self, id: &SampleId) -> Option<&SampleRelation> {
        Some(&self.relations.records[self.place(id)?])
    }

    /// The name of the sample of a row, when the row has another one.
    pub fn sample(&self, id: &SampleId) -> Option<&str> {
        sample_of(self.row(id)?)
    }

    pub fn group(&self, id: &SampleId) -> Option<&str> {
        self.groups.as_ref()?.text(self.place(id)?)
    }

    /// The rank of the group of a row among the groups of the run.
    pub fn group_rank(&self, id: &SampleId) -> Option<i64> {
        let code = self.groups.as_ref()?.rows()[self.place(id)?];
        self.ranks.get(code as usize).copied()
    }

    /// The metadata of a row, or else of the row that has the name of its sample.
    pub fn cell(&self, id: &SampleId, column: &str) -> Option<&Value> {
        let place = self.place(id)?;
        let records = &self.relations.records;
        records[place].metadata.get(column).or_else(|| {
            let sample = *self.samples.get(place)?;
            records.get(sample as usize)?.metadata.get(column)
        })
    }

    /// Every cell of a column.
    pub fn cells<'a>(&'a self, column: &'a str) -> impl Iterator<Item = &'a Value> {
        let records = self.relations.records.iter();
        records.filter_map(move |row| row.metadata.get(column))
    }

    /// The metadata columns that every row has, in the order of the relations.
    pub fn columns(&self) -> &BTreeMap<String, Column> {
        self.columns.get_or_init(|| {
            let records = &self.relations.records;
            let names = records.iter().take(1).flat_map(|row| row.metadata.keys());
            let columns = names.filter_map(|name| {
                let cells = records.iter().map(|row| row.metadata.get(name));
                let cells = cells.collect::<Option<Vec<_>>>()?;
                Some((name.clone(), metadata_column(&cells)))
            });
            columns.collect()
        })
    }
}

/// Refuse two cells of one row in one metadata column.
fn refuse_conflict<'a>(
    id: &SampleId,
    cells: &BTreeMap<String, Value>,
    other: impl Fn(&str) -> Option<&'a Value>,
) -> Result<()> {
    let mut cells = cells.iter();
    let differ = cells.find(|(name, cell)| other(name).is_some_and(|other| other != *cell));
    differ.map_or(Ok(()), |(name, _)| {
        Err(DagMlError::RuntimeValidation(format!(
            "conflicting metadata {name} for {id}"
        )))
    })
}

impl MethodsDatasetOperands {
    /// The groups of a dataset that has groups, units or several rows of a sample. IO gives a
    /// group to each row in any case: the name of its sample, which is in `origin_id`.
    pub(crate) fn known_groups(&self) -> Option<&Codes> {
        let unread = self.unread_groups.as_ref();
        unread.or_else(|| self.rows.groups.as_ref().filter(|_| self.rows.grouped))
    }

    /// The cell of a row in a metadata column of the user or of the dataset.
    pub(crate) fn cell(&self, id: &SampleId, column: &str) -> Option<&Value> {
        let given = self.metadata.get(column);
        let given = given.and_then(|cells| self.of_row(cells, id));
        given.or_else(|| self.rows.cell(id, column))
    }

    /// What a table of the user has for a row: under its name, under the one of its observation or
    /// under the one of its sample.
    pub(crate) fn of_row<'a, T>(
        &self,
        table: &'a BTreeMap<String, T>,
        id: &SampleId,
    ) -> Option<&'a T> {
        table.get(id.as_str()).or_else(|| {
            let row = self.rows.row(id)?;
            let observed = table.get(row.observation_id.as_str());
            observed.or_else(|| table.get(sample_of(row)?))
        })
    }

    /// Called once per binding, before the first scheduler view.
    pub fn prepare(&mut self, relations: &Shared<SampleRelationSet>) -> Result<()> {
        self.rows = KnownRows::of(relations)?;
        let records = &relations.records;
        for row in records.iter().filter(|_| !self.metadata.is_empty()) {
            let id = &row.sample_id;
            let given = |name: &str| self.metadata.get(name)?.get(id.as_str());
            refuse_conflict(id, &row.metadata, given)?;
        }
        let unique = |ids: &[String]| {
            ids.iter().all(|id| !id.is_empty())
                && ids.iter().collect::<BTreeSet<_>>().len() == ids.len()
        };
        if !unique(&self.feature_ids) {
            return Err(DagMlError::RuntimeValidation(
                "ambiguous feature IDs".into(),
            ));
        }
        let (mut population, mut samples) = (HashMap::new(), BTreeSet::new());
        if !self.domains.is_empty() {
            for row in records {
                population
                    .entry(row.observation_id.as_str())
                    .or_insert(true);
                let sample = sample_of(row);
                samples.extend(sample);
                population.insert(row.sample_id.as_str(), sample.is_none());
            }
        }
        // Whether a name is the one of a sample, and not only of a row of another sample.
        let is_sample = |name: &str| samples.contains(name) || population.get(name) == Some(&true);
        let is_known = |name: &str| samples.contains(name) || population.contains_key(name);
        for (name, domain) in &mut self.domains {
            if domain.feature_ids.is_empty() {
                domain.feature_ids.clone_from(&self.feature_ids);
            }
            if domain.rows.is_empty()
                || domain.feature_ids.is_empty()
                || !unique(&domain.feature_ids)
                || domain.rows.iter().any(|(id, row)| {
                    id.is_empty()
                        || row.len() != domain.feature_ids.len()
                        || row.iter().any(|x| !x.is_finite())
                })
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "invalid reference domain `{name}`"
                )));
            }
            // The names of rows that have a sample say nothing: `other:0` can be a row of the run.
            let shared = domain
                .rows
                .keys()
                .find_map(|row| match domain.origins.get(row) {
                    Some(sample) => Some(sample).filter(|sample| is_sample(sample)),
                    None => Some(row).filter(|row| is_known(row)),
                });
            if let (false, Some(sample)) = (domain.mode == DomainMode::Paired, shared) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "the reference rows `{name}` hold the sample `{sample}`, which the run has too: take it out of one of them"
                )));
            }
            // Match source coordinates once. A genuinely different width
            // remains an independent feature space for the owner to admit.
            if !self.feature_ids.is_empty()
                && domain.feature_ids.len() == self.feature_ids.len()
                && domain.feature_ids != self.feature_ids
            {
                let by_id = domain
                    .feature_ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| (id, i))
                    .collect::<BTreeMap<_, _>>();
                let order = self
                    .feature_ids
                    .iter()
                    .map(|id| {
                        by_id.get(id).copied().ok_or_else(|| {
                            DagMlError::RuntimeValidation(
                                "incompatible reference feature identities".into(),
                            )
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                for row in domain.rows.values_mut() {
                    *row = order.iter().map(|i| row[*i]).collect();
                }
                domain.feature_ids.clone_from(&self.feature_ids);
            }
            let rows = std::mem::take(&mut domain.rows);
            let rows = ReferenceRows::of(rows, domain.feature_ids.len());
            self.references.insert(name.clone(), rows);
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetRef {
    pub target: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowOperand<T> {
    Metadata(String),
    Values(BTreeMap<String, T>),
    Relations(bool),
    Influence(bool),
    /// Validation folds keyed by the original numeric fold IDs.
    Folds(BTreeMap<i64, Vec<String>>),
    InnerCv(dag_ml_core::fold::NestedCvSpec),
}

#[derive(Debug, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Columns {
    Sizes(Vec<i64>),
    Features { features: BTreeMap<String, i64> },
    Source { source: bool },
}

#[derive(Debug, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum AxisRef {
    Source { source: bool, unit: Option<String> },
    Explicit(FeatureAxis),
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedDraws {
    pub node_id: String,
    pub phase: String,
    pub fold_id: Option<String>,
    pub candidate: BTreeMap<String, Value>,
    pub sample_ids: Vec<String>,
    pub records: Vec<Vec<f64>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitDeclarations {
    pub y: Option<TargetRef>,
    pub labels: Option<TargetRef>,
    pub sample_weight: Option<RowOperand<f64>>,
    pub groups: Option<RowOperand<i64>>,
    pub feature_groups: Option<Columns>,
    pub blocks: Option<Columns>,
    pub axis: Option<AxisRef>,
    #[serde(alias = "X_target")]
    pub target_domain: Option<String>,
    /// The domain that has the rows of this partition of the dataset.
    pub target_partition: Option<String>,
    /// Position of the record's other source, measured on the same samples.
    /// It is a fit input: neither the model nor a new prediction receives it.
    pub target_source: Option<usize>,
    pub fold_ids: Option<RowOperand<i64>>,
    pub external_parameter: Option<RowOperand<f64>>,
    pub draws: Option<Vec<RecordedDraws>>,
}

impl FitDeclarations {
    pub fn parse(method: &N4mManifestMethod, params: &BTreeMap<String, Value>) -> Result<Self> {
        let Some(value) = params.get(METHODS_ESTIMATOR_FIT_INPUTS_PARAM) else {
            return Ok(Self::default());
        };
        let invalid = |reason: String| {
            DagMlError::RuntimeValidation(format!(
                "fit_inputs_v1 for {}: {reason}",
                method.method_id
            ))
        };
        let map = value
            .as_object()
            .filter(|o| !o.is_empty())
            .ok_or_else(|| invalid("nonempty object required".into()))?;
        for (key, value) in map {
            let name = match key.as_str() {
                "X_target" | "target_source" | "target_partition" => "target_domain",
                key => key,
            };
            if value.is_null() || !method.uses(name) {
                return Err(invalid(format!(
                    "unknown fit input `{key}` or not used by this method"
                )));
            }
        }
        let mut declared = Self::deserialize(value).map_err(|e| invalid(e.to_string()))?;
        if let Some(partition) = declared.target_partition.take() {
            if ["train", "val", "validation", "test", "predict", "all"].contains(&&*partition) {
                return Err(invalid(format!(
                    "`target_partition` takes a separate target reference partition, whose rows \
                     are in no fold and in no score, and not `{partition}`"
                )));
            }
            if declared.target_domain.is_some() || declared.target_source.is_some() {
                return Err(invalid(
                    "write one of `target_partition`, `target_source` and `target_domain`".into(),
                ));
            }
            declared.target_domain = Some(partition);
        }
        if let Some(source) = declared.target_source {
            if declared.target_domain.is_some() {
                return Err(invalid(
                    "declare either target_domain or target_source".into(),
                ));
            }
            declared.target_domain = Some(Self::source_domain(source));
        }
        Ok(declared)
    }

    /// Name of the paired domain that holds one source of the record.
    pub(crate) fn source_domain(source: usize) -> String {
        format!("source:{source}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn columns(schema: Value, presence: bool) -> Option<SourceColumns> {
        let schema = SourceSchema::deserialize(&schema).unwrap();
        SourceColumns::of_schema(&schema, presence)
    }

    #[test]
    fn a_schema_gives_the_columns_of_its_source() {
        let spectra = json!({
            "name": "nir", "representation_id": "signal_1d", "shape": [4, 3],
            "axes": ["sample", "wavelength"],
        });
        let read = columns(spectra.clone(), true).unwrap();
        assert_eq!((&*read.name, read.columns, read.form), ("nir", 4, None));
        assert_eq!(columns(spectra.clone(), false).unwrap().columns, 3);
        // One row of numbers needs no sources apart.
        let signed = |sources: &[&Value]| {
            let read = json!({"sources": sources, "presence": false});
            SourceColumns::signed(&BTreeMap::from([(READ_SOURCES.into(), read)]))
        };
        assert!(signed(&[&spectra]).unwrap().is_empty());
        assert_eq!(signed(&[&spectra, &spectra]).unwrap().len(), 2);
        let error = signed(&[&json!({"shape": [4, 3]})]).unwrap_err();
        let expected = "a signed source has no name or no columns";
        assert!(error.to_string().contains(expected), "{error}");
    }
}
