//! Recipe references and provider data. Only references belong in a DAG node.
use super::{N4mManifestMethod, METHODS_ESTIMATOR_FIT_INPUTS_PARAM};
use dag_ml_core::{DagMlError, Result, SampleId, SampleRelationSet};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct MethodsDatasetOperands {
    /// Metadata column -> sample or observation ID -> cell.
    pub metadata: BTreeMap<String, BTreeMap<String, Value>>,
    pub feature_ids: Vec<String>,
    pub axis: Option<FeatureAxis>,
    pub feature_groups: BTreeMap<String, i64>,
    /// The sources whose columns stand side by side, in their order. Empty for one source.
    #[serde(skip)]
    pub sources: Vec<SourceColumns>,
    pub domains: BTreeMap<String, Domain>,
    /// Complete population, including retained evaluation identities.
    #[serde(skip)]
    pub population: BTreeSet<String>,
    #[serde(skip)]
    pub origins: BTreeMap<String, String>,
    /// The copies that the dataset has, each with the training row that it copies. A fit of
    /// this row reads them too.
    #[serde(skip)]
    pub copies: BTreeMap<SampleId, SampleId>,
    #[serde(skip)]
    pub groups: BTreeMap<String, String>,
    /// The groups that the user gave and that the folds do not keep together, for the operators
    /// of a host: `groups` has none of them.
    #[serde(skip)]
    pub unread_groups: BTreeMap<String, String>,
    #[serde(skip)]
    pub not_given: NotGiven,
    #[serde(skip)]
    pub observations: BTreeMap<String, String>,
    #[serde(skip)]
    pub group_codes: BTreeMap<String, i64>,
    #[serde(skip)]
    pub influence: BTreeMap<String, f64>,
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
    pub axis: Option<std::sync::Arc<(String, Vec<f64>)>>,
    /// The last column is 1 for the samples that the source has, and 0 for the others, whose
    /// cells are 0.
    pub presence: bool,
    pub form: Option<SourceForm>,
    /// For a view that `feature_augmentation` made: its source, without a name when the step
    /// read every column.
    pub view_of: Option<String>,
}

impl SourceColumns {
    /// The columns of a source with this schema.
    pub(crate) fn of_schema(schema: &Value, presence: bool) -> Option<Self> {
        let name = schema["name"].as_str()?.to_owned();
        let shape = schema["shape"].as_array()?.iter().skip(1);
        let shape = shape.map(|length| Some(length.as_u64()? as usize));
        let shape = shape.collect::<Option<Vec<_>>>()?;
        let columns = shape.iter().product::<usize>();
        let form = if nirs4all_io_core::public_dataset::is_table(schema) {
            let names = schema["feature_names"].as_array();
            let name = |column: usize| match names {
                Some(names) => Some(format!("{name}:{}", names.get(column)?.as_str()?)),
                None => Some(format!("{name}:x{column}")),
            };
            Some(SourceForm::Table(
                (0..columns).map(name).collect::<Option<_>>()?,
            ))
        } else {
            (shape.len() > 1).then_some(SourceForm::Tensor(shape))
        };
        Some(Self {
            name,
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
        let columns = columns.map(|schema| Self::of_schema(schema, presence));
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

impl MethodsDatasetOperands {
    /// The groups of a dataset that has groups, units or several rows of a sample. IO gives a
    /// group to each row in any case: the name of its sample, which is in `origin_id`.
    pub fn known_groups(&self) -> Option<&BTreeMap<String, String>> {
        if !self.unread_groups.is_empty() {
            return Some(&self.unread_groups);
        }
        let named = |name: &str| self.metadata.contains_key(name);
        let known = !self.origins.is_empty()
            || !named("origin_id")
            || named("group_id")
            || named(dag_ml_core::INDEPENDENT_UNIT_KEY);
        known.then_some(&self.groups)
    }

    /// Called once per binding, before the first scheduler view.
    pub fn prepare(&mut self, relations: &SampleRelationSet) -> Result<()> {
        for r in &relations.records {
            let id = r.sample_id.to_string();
            self.population.insert(id.clone());
            self.population.insert(r.observation_id.to_string());
            self.observations
                .insert(id.clone(), r.observation_id.to_string());
            if let Some(origin) = r
                .origin_sample_id
                .as_ref()
                .map(|id| id.as_str())
                .or_else(|| r.metadata.get("origin_id").and_then(Value::as_str))
            {
                self.population.insert(origin.to_string());
                if origin != id {
                    self.origins.insert(id.clone(), origin.to_string());
                }
            }
            if let Some(group) = &r.group_id {
                self.groups.insert(id.clone(), group.to_string());
            }
            if let Some(weight) = r.sample_influence_weight {
                self.influence.insert(id.clone(), weight);
            }
            for (name, value) in &r.metadata {
                if let Some(prev) = self
                    .metadata
                    .entry(name.clone())
                    .or_default()
                    .insert(id.clone(), value.clone())
                {
                    if &prev != value {
                        return Err(DagMlError::RuntimeValidation(format!(
                            "conflicting metadata {name} for {id}"
                        )));
                    }
                }
            }
        }
        self.group_codes = dag_ml_core::group_ranks(self.groups.values().map(String::as_str))
            .into_iter()
            .map(|(group, rank)| (group.to_string(), rank))
            .collect();
        let unique = |ids: &[String]| {
            ids.iter().all(|id| !id.is_empty())
                && ids.iter().collect::<BTreeSet<_>>().len() == ids.len()
        };
        if !unique(&self.feature_ids) {
            return Err(DagMlError::RuntimeValidation(
                "ambiguous feature IDs".into(),
            ));
        }
        // Whether a name is the one of a sample, and not only of a row of another sample.
        let is_sample = |name: &&String| {
            !self.origins.contains_key(*name) || self.origins.values().any(|own| own == *name)
        };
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
                    Some(sample) => self.population.get(sample).filter(is_sample),
                    None => self.population.get(row),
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
