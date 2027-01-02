//! What a language asks about results: a selection of models, then one question on them.
use std::collections::BTreeMap;

use dag_ml_results::store::Unit;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Question {
    /// Applied in this order: the best five of a branch are not those of a branch among the
    /// best five.
    #[serde(default)]
    pub select: Vec<Operation>,
    /// Ask about these predictions of the selected models, and not about the models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predictions: Option<PredictionsOf>,
    pub ask: Ask,
}

/// One value or a list of them.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum OneOrMore<T> {
    One(T),
    More(Vec<T>),
}

/// What a field must be.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Condition {
    Limits(Limits),
    /// Conditions on the members of a field: `params`, `scores`, `metadata`.
    Members(BTreeMap<String, Condition>),
    /// One of these values. A text with `*` is a pattern; null means "has none".
    Values(Value),
}

/// Both limits are accepted values.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(try_from = "BTreeMap<String, Option<f64>>")]
pub struct Limits {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
}

/// Read by name only: a list of two numbers is a list of accepted values, and a struct would take
/// it for its two fields.
impl TryFrom<BTreeMap<String, Option<f64>>> for Limits {
    type Error = String;
    fn try_from(given: BTreeMap<String, Option<f64>>) -> Result<Self, String> {
        let mut limits = Self::default();
        for (name, value) in given {
            match name.as_str() {
                "min" => limits.min = value,
                "max" => limits.max = value,
                other => return Err(format!("limits are `min` and `max`, not `{other}`")),
            }
        }
        Ok(limits)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    Filter {
        #[serde(rename = "where")]
        conditions: BTreeMap<String, Condition>,
    },
    Sort {
        /// The score that chose the model, when absent.
        #[serde(default)]
        by: Option<String>,
        #[serde(default)]
        descending: Option<bool>,
    },
    Top {
        n: usize,
        #[serde(default)]
        by: Option<String>,
        /// `n` models for each value of these fields.
        #[serde(default)]
        each: Option<OneOrMore<String>>,
    },
    /// The models with these ids, or at these places.
    Get {
        models: Vec<Value>,
    },
    ScoreOn(ScoreOn),
    AverageScans(AverageScans),
}

/// Which predictions the scores of the next operations and of the question count.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScoreOn {
    pub unit: Option<Unit>,
    pub target: Option<String>,
    pub output: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct AverageScans {
    /// A metadata column, or several that name a sample together. The repetitions that the run
    /// declares, when absent.
    pub by: Option<OneOrMore<String>>,
    /// `mean`, `median` or `vote`.
    pub method: Option<String>,
    pub exclude_outliers: Option<bool>,
    pub outlier_level: Option<f64>,
    /// The metadata column that says how much each scan counts in a mean.
    pub weights: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(tag = "what", rename_all = "snake_case", deny_unknown_fields)]
pub enum Ask {
    Table(TableOf),
    /// The full description of each model.
    Models,
    Best,
    Score {
        /// `cv.rmse`, or `rmse` alone for the partition that chose.
        #[serde(default)]
        score: Option<String>,
        /// `test`, `cv_mean`...: what `score` can also begin with.
        #[serde(default)]
        partition: Option<String>,
        /// A metric of the user, as a recipe writes it, in place of `score`.
        #[serde(default)]
        metric: Option<Value>,
    },
    Scores {
        /// `target`, `class` or `fold`.
        #[serde(default)]
        each: Option<OneOrMore<String>>,
    },
    Folds,
    Predictions(PredictionsOf),
    SampleErrors {
        #[serde(default)]
        partition: Option<String>,
    },
    Compare(Compare),
    Summary(Summary),
    Consensus {
        #[serde(default)]
        by: Option<String>,
        #[serde(default)]
        over: Option<String>,
        /// `borda`, `copeland` or `geometric_mean`.
        #[serde(default)]
        method: Option<String>,
    },
    Report {
        /// `nirs` or `ml`.
        #[serde(default)]
        vocabulary: Option<String>,
    },
    TopPreprocessings {
        #[serde(default)]
        n: Option<usize>,
        #[serde(default)]
        by: Option<String>,
        #[serde(default)]
        exclude: Option<OneOrMore<String>>,
    },
    Chart {
        name: String,
        #[serde(default)]
        options: BTreeMap<String, Value>,
        /// `description`, `svg` or `png`.
        #[serde(default)]
        format: Option<String>,
    },
    Save(Save),
    Runs,
    Datasets,
    Failures,
    Searches,
    Choices,
    FoldSamples,
    Timings,
    Provenance,
    /// Warnings, notices, random state, versions, recipe and selection of each run.
    Facts,
    Validate {
        #[serde(default)]
        threshold: Option<f64>,
    },
    /// What a person reads first.
    #[default]
    Text,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TableOf {
    /// Fields of a model and scores. The usual ones, when absent.
    pub columns: Option<Vec<String>>,
    pub offset: usize,
    pub limit: Option<usize>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct PredictionsOf {
    /// `cv`, `validation`, `test`, `train`, `new`, or a list. The partition that chose the model,
    /// when absent.
    pub partition: Option<OneOrMore<String>>,
    /// `refit`, `average`, `weighted_average` or the name of a fold.
    pub predictor: Option<String>,
    /// Conditions on the rows: `sample_ids`, `fold`, `group`, `metadata`.
    #[serde(rename = "filter")]
    pub conditions: BTreeMap<String, Condition>,
    /// `long`, a line for each sample and model, or `wide`, a column for each model.
    pub layout: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Compare {
    /// A model by its id, or `all` for every pair. The best model of the run, when absent.
    pub reference: Option<String>,
    pub score: Option<String>,
    /// `bootstrap`, `t`, `wilcoxon`, `corrected_t`, `mcnemar` or `friedman`. None describes.
    pub test: Option<String>,
    /// `holm`, `bh` or `none`.
    pub adjust: Option<String>,
    /// The metadata column of the independent groups.
    pub group: Option<String>,
    pub level: Option<f64>,
    pub random_state: Option<u64>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Summary {
    pub each: Option<OneOrMore<String>>,
    pub scores: Option<OneOrMore<String>>,
    /// Count the folds of the models, and not the models.
    pub folds: bool,
    pub level: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Save {
    /// The question whose table is written.
    pub content: Option<Box<Ask>>,
    /// `csv`, `parquet`, `md`, `tex`, `html` or `json`.
    pub format: String,
    pub caption: Option<String>,
    pub label: Option<String>,
    pub digits: Option<u32>,
}
