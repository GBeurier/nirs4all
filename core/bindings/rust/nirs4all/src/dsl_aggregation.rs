//! Scores by sample: the results give one prediction for the scans of each sample, beside the
//! scored rows. This module reads which rows are of one sample.
use std::collections::{BTreeMap, BTreeSet};

use crate::ask::OUTLIER_LEVEL;
use dag_ml_core::{FoldSet, SampleId};
use dag_ml_results::store::{ScanMethod, ScanRule};
use nirs4all_io_core::public_dataset::metadata_text;
use serde::Deserialize;
use serde_json::Value;

/// The member `aggregate` of a run.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Aggregate {
    /// The metadata column that names the sample of each row. Without it, the
    /// `independent_unit_ids` of the dataset.
    column: Option<String>,
    #[serde(default)]
    method: ScanMethod,
    #[serde(default)]
    exclude_outliers: bool,
}

/// The scans of a run: the sample of each row, and how its scans give one prediction.
pub(crate) struct Scans {
    pub rule: ScanRule,
    pub sample_of: BTreeMap<String, String>,
}

/// The sample of a row that names none: nothing says that two such rows are one sample.
pub(crate) fn alone(id: &str, by: &str) -> String {
    format!("{id} without {by}")
}

/// A warning when some rows name no sample.
pub(crate) fn unnamed(scans: &Scans) -> Option<String> {
    let rows = scans.sample_of.iter();
    let count = rows
        .filter(|(id, unit)| **unit == alone(id, &scans.rule.by))
        .count();
    (count > 0).then(|| {
        format!(
            "{count} of {} rows have no value in `{}`: in the scores of the samples, each of these rows is one sample",
            scans.sample_of.len(),
            scans.rule.by
        )
    })
}

impl Aggregate {
    /// The sample of each row of a dataset record that IO accepted.
    pub(crate) fn scans(self, record: &Value) -> Result<Scans, String> {
        let invalid = |reason: String| Err(format!("`aggregate`: {reason}"));
        let raw = &record["dataset"];
        if raw["task_type"] == "classification" && self.method == ScanMethod::Median {
            return invalid("classes have no median; write the method `vote` or `mean`".into());
        }
        let (by, cells) = match &self.column {
            None => ("independent_unit_ids", &raw["independent_unit_ids"]),
            Some(column) => (column.as_str(), &raw["metadata"][column]),
        };
        let Some(cells) = cells.as_array() else {
            let columns = raw["metadata"].as_object().into_iter().flatten();
            let columns = columns.map(|(name, _)| name.as_str()).collect::<Vec<_>>();
            let columns = match columns.is_empty() {
                true => "none".into(),
                false => columns.join(", "),
            };
            return invalid(format!(
                "`column` names the metadata column of the sample; the dataset has no `{by}`. Its metadata columns: {columns}"
            ));
        };
        let ids = raw["sample_ids"].as_array().into_iter().flatten();
        let ids = ids.map(|id| id.as_str().unwrap_or_default().to_owned());
        let units = ids.zip(cells.iter().map(metadata_text)).collect::<Vec<_>>();
        let lost = units.iter().filter(|(_, unit)| unit.is_none());
        let lost = lost.map(|(id, _)| id.as_str()).collect::<Vec<_>>();
        if lost.len() == units.len() {
            let shown = lost[..lost.len().min(10)].join(", ");
            return invalid(format!(
                "{} row(s) have no value in `{by}`: {shown}; each row needs its sample",
                lost.len()
            ));
        }
        let units = units.into_iter().map(|(id, unit)| {
            let unit = unit.unwrap_or_else(|| alone(&id, by));
            (id, unit)
        });
        Ok(Scans {
            rule: ScanRule {
                by: by.into(),
                method: self.method,
                outlier_level: self.exclude_outliers.then_some(OUTLIER_LEVEL),
            },
            sample_of: units.collect(),
        })
    }
}

impl Scans {
    /// What to tell when scans of one sample are on both sides of a split: its score is then too
    /// good, because the model learned from other scans of the sample.
    pub(crate) fn notices<'a>(
        &self,
        folds: Option<&FoldSet>,
        tested: impl IntoIterator<Item = &'a SampleId>,
    ) -> Vec<String> {
        let units = |ids: &mut dyn Iterator<Item = &SampleId>| -> BTreeSet<&String> {
            ids.filter_map(|id| self.sample_of.get(id.as_str()))
                .collect()
        };
        let by = &self.rule.by;
        let mut found = Vec::new();
        let mut trained = BTreeSet::new();
        let (mut shared, mut validated) = (BTreeSet::new(), BTreeSet::new());
        for fold in folds.iter().flat_map(|folds| &folds.folds) {
            let train = units(&mut fold.train_sample_ids.iter());
            let validation = units(&mut fold.validation_sample_ids.iter());
            shared.extend(validation.intersection(&train).copied());
            validated.extend(validation);
            trained.extend(train);
        }
        if !shared.is_empty() {
            found.push(format!(
                "{} of {} units of `{by}` have rows in the training and in the validation rows of a fold, so their validation scores are too good; `group_by` in the split keeps the rows of a unit together",
                shared.len(),
                validated.len()
            ));
        }
        // The refit learns from the validation rows too.
        trained.extend(validated);
        let tested = units(&mut tested.into_iter());
        let shared = tested.intersection(&trained).count();
        if shared > 0 {
            found.push(format!(
                "{shared} of {} units of `{by}` have rows in the training and in the test rows, so their test scores are too good",
                tested.len()
            ));
        }
        found
    }
}
