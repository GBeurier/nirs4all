//! Scores by sample: the results give one prediction for the scans of each sample, beside the
//! scored rows. This module reads which rows are of one sample.
use std::collections::BTreeSet;

use crate::ask::OUTLIER_LEVEL;
use dag_ml_core::{FoldSet, SampleId};
use dag_ml_data_crate::{Codes, NONE};
use dag_ml_results::store::{ScanMethod, ScanRule};
use nirs4all_io_core::dataset::{Aggregate, AggregateMethod, CheckedDataset, Column, Task};

use super::dsl_rows::codes_at;

/// The scans of a run: the sample of each row, and how its scans give one prediction.
pub(crate) struct Scans {
    pub rule: ScanRule,
    data: CheckedDataset,
    /// The sample of each row of `data`.
    sample_of: Codes,
    /// The number of rows that name no sample.
    unnamed: usize,
}

/// The sample of a row that names none: nothing says that two such rows are one sample.
pub(crate) fn alone(id: &str, by: &str) -> String {
    format!("{id} without {by}")
}

/// A warning when some rows name no sample.
pub(crate) fn unnamed(scans: &Scans) -> Option<String> {
    let (count, by) = (scans.unnamed, &scans.rule.by);
    (count > 0).then(|| {
        format!(
            "{count} of {} rows have no value in `{by}`: in the scores of the samples, each of these rows is one sample",
            scans.data.len()
        )
    })
}

/// The member of a dataset that names the independent unit of each row.
const UNITS: &str = "independent_unit_ids";

/// How a dataset asks to join the rows of a sample: by the vote of `classes` and by the mean of
/// amounts when it names no method. Without a column, its independent units are the samples.
fn rule(asked: &Aggregate, classes: bool) -> Result<ScanRule, String> {
    let method = match asked.method {
        None if classes => ScanMethod::Vote,
        None | Some(AggregateMethod::Mean) => ScanMethod::Mean,
        Some(AggregateMethod::Median) => ScanMethod::Median,
        Some(AggregateMethod::Vote) => ScanMethod::Vote,
        Some(AggregateMethod::RobustMean) => return Err(
            "`aggregate`: unknown variant `robust_mean`, expected one of `mean`, `median`, `vote`"
                .into(),
        ),
    };
    let by = match asked.column.as_str() {
        "" => UNITS,
        column => column,
    };
    Ok(ScanRule {
        by: by.into(),
        method,
        outlier_level: asked.exclude_outliers.then_some(OUTLIER_LEVEL),
    })
}

/// The same for the predictions of other rows, which have no independent units.
pub(crate) fn scan_rule(asked: &Aggregate, classes: bool) -> Result<Option<ScanRule>, String> {
    let named = Some(asked).filter(|asked| !asked.column.is_empty());
    named.map(|asked| rule(asked, classes)).transpose()
}

/// The samples that the user asks to score, or none without `aggregate`.
pub(crate) fn scans(data: &CheckedDataset) -> Result<Option<Scans>, String> {
    let Some(asked) = &data.scans.aggregate else {
        return Ok(None);
    };
    let rule = rule(asked, data.task == Some(Task::Classification))?;
    let samples = match asked.column.as_str() {
        "" => data.rows.units.clone(),
        column => data.metadata.get(column).map(Column::texts),
    };
    joined(data, rule, samples).map(Some)
}

/// The independent units as samples.
pub(crate) fn units(data: &CheckedDataset, method: ScanMethod) -> Result<Scans, String> {
    let rule = ScanRule {
        by: UNITS.into(),
        method,
        outlier_level: None,
    };
    joined(data, rule, data.rows.units.clone())
}

fn joined(data: &CheckedDataset, rule: ScanRule, samples: Option<Codes>) -> Result<Scans, String> {
    let by = &rule.by;
    let invalid = |reason: String| Err(format!("`aggregate`: {reason}"));
    if data.task == Some(Task::Classification) && rule.method == ScanMethod::Median {
        return invalid("classes have no median; write the method `vote` or `mean`".into());
    }
    let Some(samples) = samples else {
        let columns = data.metadata.keys().map(String::as_str);
        let columns = columns.collect::<Vec<_>>();
        let columns = match columns.is_empty() {
            true => "none".into(),
            false => columns.join(", "),
        };
        return invalid(format!(
            "`column` names the metadata column of the sample; the dataset has no `{by}`. Its metadata columns: {columns}"
        ));
    };
    let name = |row: usize| data.rows.names[row].as_str();
    let lost = samples.rows().iter().enumerate();
    let lost = lost.filter(|(_, sample)| **sample == NONE);
    let lost = lost.map(|(row, _)| row).collect::<Vec<_>>();
    if lost.len() == data.len() {
        let shown = lost.iter().take(10).map(|row| name(*row));
        return invalid(format!(
            "{} row(s) have no value in `{by}`: {}; each row needs its sample",
            lost.len(),
            shown.collect::<Vec<_>>().join(", ")
        ));
    }
    let sample_of = match lost.is_empty() {
        true => samples,
        false => Codes::of((0..data.len()).map(|row| {
            let sample = samples.text(row).map(str::to_owned);
            Some(sample.unwrap_or_else(|| alone(name(row), by)))
        })),
    };
    Ok(Scans {
        rule,
        data: data.clone(),
        sample_of,
        unnamed: lost.len(),
    })
}

impl Scans {
    /// The sample of each of these rows, none for a row that the run does not have.
    pub(crate) fn samples<'a>(&self, ids: impl IntoIterator<Item = &'a str>) -> Codes {
        codes_at(&self.sample_of, &self.data.rows.places(ids))
    }

    /// What to tell when scans of one sample are on both sides of a split: its score is then too
    /// good, because the model learned from other scans of the sample.
    pub(crate) fn notices<'a>(
        &self,
        folds: Option<&FoldSet>,
        tested: impl IntoIterator<Item = &'a SampleId>,
    ) -> Vec<String> {
        let parts = folds.iter().flat_map(|folds| &folds.folds);
        let parts = parts.flat_map(|fold| [&fold.train_sample_ids, &fold.validation_sample_ids]);
        let parts = parts.map(|ids| ids.iter().collect::<Vec<_>>());
        let mut parts = parts.collect::<Vec<_>>();
        parts.push(tested.into_iter().collect());
        // The rows are looked up together, because the table of their names is made for each call.
        let every = parts.iter().flatten().map(|id| id.as_str());
        let samples = self.samples(every);
        let mut samples = samples.rows().iter().copied();
        let mut units = |part: &Vec<&SampleId>| {
            let units = samples.by_ref().take(part.len());
            units.filter(|unit| *unit != NONE).collect::<BTreeSet<_>>()
        };
        let mut parts = parts.iter().map(&mut units).collect::<Vec<_>>();
        let tested = parts.pop().unwrap_or_default();

        let by = &self.rule.by;
        let mut found = Vec::new();
        let mut trained = BTreeSet::<u32>::new();
        let (mut shared, mut validated) = (BTreeSet::new(), BTreeSet::<u32>::new());
        for fold in parts.chunks_exact(2) {
            shared.extend(fold[1].intersection(&fold[0]).copied());
            trained.extend(&fold[0]);
            validated.extend(&fold[1]);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline_workflow::dsl_rows::tests::{codes, rows};
    use dag_ml_core::{FoldAssignment, FoldId, FoldSet};
    use nirs4all_io_core::dataset::Dataset;

    fn asked(cells: &[&str], method: AggregateMethod) -> CheckedDataset {
        let names = ["a", "b", "c", "d"];
        let mut data = rows(&names, &["train", "train", "train", "test"]);
        data.metadata
            .insert("leaf".into(), Column::Text(codes(cells)));
        data.scans.aggregate = Some(Aggregate {
            column: "leaf".into(),
            method: Some(method),
            exclude_outliers: true,
        });
        data.check().unwrap()
    }

    fn ids(ids: &[&str]) -> Vec<SampleId> {
        ids.iter().map(|id| SampleId::new(*id).unwrap()).collect()
    }

    #[test]
    fn a_row_that_names_no_sample_is_one_sample() {
        let data = asked(&["L1", "L1", "", "L1"], AggregateMethod::Mean);
        let found = scans(&data).unwrap().unwrap();
        assert_eq!(found.rule.outlier_level, Some(OUTLIER_LEVEL));
        let samples = found.samples(["c", "other", "b"]);
        let samples = (0..3).map(|row| samples.text(row)).collect::<Vec<_>>();
        assert_eq!(samples, [Some("c without leaf"), None, Some("L1")]);
        let told = unnamed(&found).unwrap();
        assert!(told.starts_with("1 of 4 rows have no value in `leaf`"));
    }

    /// Whole numbers can be classes or amounts: the task that the run learns decides.
    #[test]
    fn the_task_chooses_the_usual_method() {
        let mut data = Dataset::clone(&asked(&["L1", "L1", "L2", "L2"], AggregateMethod::Mean));
        data.scans.aggregate.as_mut().unwrap().method = None;
        for (task, method) in [
            (Task::Regression, ScanMethod::Mean),
            (Task::Classification, ScanMethod::Vote),
        ] {
            data.task = Some(task);
            let found = scans(&data.clone().check().unwrap()).unwrap().unwrap();
            assert_eq!(found.rule.method, method);
        }
    }

    #[test]
    fn a_sample_on_both_sides_is_told() {
        let data = asked(&["L1", "L1", "L2", "L2"], AggregateMethod::Vote);
        let found = scans(&data).unwrap().unwrap();
        let folds = FoldSet {
            id: "folds".into(),
            sample_ids: ids(&["a", "b", "c"]),
            folds: vec![FoldAssignment {
                fold_id: FoldId::new("fold0").unwrap(),
                train_sample_ids: ids(&["a", "c"]),
                validation_sample_ids: ids(&["b"]),
                metadata: Default::default(),
            }],
            sample_groups: Default::default(),
            partition_mode: Default::default(),
            train_exclusion: Default::default(),
            target_missing_sample_ids: Vec::new(),
        };
        let tested = ids(&["d"]);
        let told = found.notices(Some(&folds), &tested);
        assert!(told[0]
            .starts_with("1 of 1 units of `leaf` have rows in the training and in the validation"));
        assert!(
            told[1].starts_with("1 of 1 units of `leaf` have rows in the training and in the test")
        );
        assert!(found.notices(None, &tested).is_empty());
    }

    #[test]
    fn samples_that_cannot_be_joined_are_refused() {
        let error = |data: &CheckedDataset| scans(data).err().unwrap();
        let none = error(&asked(&["", "", "", ""], AggregateMethod::Mean));
        assert!(
            none.contains("4 row(s) have no value in `leaf`: a, b, c, d;"),
            "{none}"
        );
        let data = asked(&["L1", "L1", "L2", "L2"], AggregateMethod::Median);
        let mut classes = nirs4all_io_core::dataset::Dataset::clone(&data);
        classes.task = Some(Task::Classification);
        let classes = error(&classes.check().unwrap());
        assert!(classes.contains("classes have no median"), "{classes}");
        let units = units(&data, ScanMethod::Mean).err().unwrap();
        assert!(
            units.ends_with("has no `independent_unit_ids`. Its metadata columns: leaf"),
            "{units}"
        );
    }
}
