//! Recipe references and provider data. Only references belong in a DAG node.
use super::{N4mManifestMethod, METHODS_ESTIMATOR_FIT_INPUTS_PARAM};
use dag_ml_core::{DagMlError, Result, SampleRelationSet};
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
    #[serde(skip)]
    pub groups: BTreeMap<String, String>,
    #[serde(skip)]
    pub observations: BTreeMap<String, String>,
    #[serde(skip)]
    pub group_codes: BTreeMap<String, i64>,
    #[serde(skip)]
    pub influence: BTreeMap<String, f64>,
    /// Target -> sorted class labels of the training rows. Empty for a regression.
    #[serde(skip)]
    pub classes: BTreeMap<String, Vec<f64>>,
}

/// Signed campaign entry of a model that reads several sources or repetitions: what its rows
/// must have. `source_id` is the source that the user named, `sources` has the schema of each
/// one, and `repetitions` the number of rows of each sample.
pub const READ_SOURCES: &str = "native_sources";

/// The columns of one source in a matrix that holds several.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceColumns {
    pub name: String,
    pub columns: usize,
    /// Unit and coordinates of the columns, at a fit.
    pub axis: Option<std::sync::Arc<(String, Vec<f64>)>>,
}

impl SourceColumns {
    /// The joined sources that the metadata of a campaign names. Empty for one source.
    pub fn signed(metadata: &BTreeMap<String, Value>) -> Result<Vec<Self>> {
        let sources = metadata.get(READ_SOURCES).map(|read| &read["sources"]);
        let sources = sources.and_then(Value::as_array);
        let sources = sources.filter(|sources| sources.len() > 1);
        let column = |schema: &Value| {
            let name = schema["name"].as_str()?.to_owned();
            let columns = schema["shape"][1].as_u64()? as usize;
            Some(Self {
                name,
                columns,
                axis: None,
            })
        };
        let columns = sources.into_iter().flatten().map(column);
        columns.collect::<Option<_>>().ok_or_else(|| {
            DagMlError::RuntimeValidation("a signed source has no name or no columns".into())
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
}

impl MethodsDatasetOperands {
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
                self.population.insert(group.to_string());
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
        self.group_codes = self
            .groups
            .values()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .enumerate()
            .map(|(i, g)| (g, i as i64))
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
        for (name, domain) in &mut self.domains {
            if domain.rows.is_empty()
                || domain.feature_ids.is_empty()
                || !unique(&domain.feature_ids)
                || domain.rows.iter().any(|(id, row)| {
                    id.is_empty()
                        || row.len() != domain.feature_ids.len()
                        || row.iter().any(|x| !x.is_finite())
                })
                || (domain.mode == DomainMode::Independent
                    && domain
                        .rows
                        .keys()
                        .chain(domain.origins.values())
                        .any(|id| self.population.contains(id)))
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "invalid or overlapping reference domain `{name}`"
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
            let name = if key == "X_target" || key == "target_source" {
                "target_domain"
            } else {
                key
            };
            if value.is_null() || !method.uses(name) {
                return Err(invalid(format!(
                    "unknown fit input `{key}` or not used by this method"
                )));
            }
        }
        let mut declared = Self::deserialize(value).map_err(|e| invalid(e.to_string()))?;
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
