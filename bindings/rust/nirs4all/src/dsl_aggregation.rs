//! Scores by sample: DAG-ML gives one prediction for the scans of each sample, beside the
//! scored rows. This module reads which rows are of one sample.
use dag_ml_results::{AggregationUnits, RowReduction};
use nirs4all_io_core::public_dataset::{metadata_text, samples_without_target};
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
    method: RowReduction,
    #[serde(default)]
    exclude_outliers: bool,
}

/// The sample of a row that names none: nothing says that two such rows are one sample.
pub(crate) fn alone(id: &str, by: &str) -> String {
    format!("{id} without {by}")
}

/// A warning when some rows name no sample.
pub(crate) fn unnamed(units: &AggregationUnits) -> Option<String> {
    let rows = units.unit_by_sample.iter();
    let count = rows
        .filter(|(id, unit)| **unit == alone(id, &units.by))
        .count();
    (count > 0).then(|| {
        format!(
            "{count} of {} rows have no value in `{}`: in the scores of the samples, each of these rows is one sample",
            units.unit_by_sample.len(),
            units.by
        )
    })
}

impl Aggregate {
    /// The sample of each row of a dataset record that IO accepted.
    pub(crate) fn units(self, record: &Value) -> Result<AggregationUnits, String> {
        let invalid = |reason: String| Err(format!("`aggregate`: {reason}"));
        let raw = &record["dataset"];
        if raw["task_type"] == "classification" && self.method == RowReduction::Median {
            return invalid("classes have no median; write the method `vote` or `mean`".into());
        }
        if !samples_without_target(raw).is_empty() {
            return invalid("a row has no value for a target; the score of a sample needs the targets of all its rows".into());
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
        Ok(AggregationUnits {
            by: by.into(),
            unit_by_sample: units.collect(),
            method: self.method,
            exclude_outliers: self.exclude_outliers,
        })
    }
}
