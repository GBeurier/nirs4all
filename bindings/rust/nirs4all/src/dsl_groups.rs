//! Folds of the user that separate the groups of the dataset.
use super::*;
use dag_ml_core::SampleRelationSet;
use std::collections::{BTreeMap, BTreeSet};

/// The warning when the listed folds separate the groups of the dataset. The user wrote both,
/// so the run obeys the folds, and the caller leaves the groups out. The scans of one sample
/// are no such groups: DAG-ML refuses folds that separate them.
pub(super) fn separated_groups(
    record: &Value,
    folds: &Value,
    columns: &[String],
) -> Option<String> {
    let data = &record["dataset"];
    let folds = folds.as_array().filter(|folds| !folds.is_empty())?;
    let labels = data["groups"]["values"].as_array()?;
    let ids = data["sample_ids"].as_array()?.iter();
    let ids = ids.filter_map(Value::as_str);
    let group = ids.zip(labels).collect::<BTreeMap<_, _>>();
    let of = |fold: &Value, part: &str| {
        let rows = fold[part].as_array().into_iter().flatten();
        let labels = rows.filter_map(|id| group.get(id.as_str()?).map(|label| label.to_string()));
        labels.collect::<BTreeSet<_>>()
    };
    let (mut all, mut separated, mut count) = (BTreeSet::new(), BTreeSet::new(), 0);
    for fold in folds {
        let train = of(fold, "train_sample_ids");
        let validation = of(fold, "validation_sample_ids");
        let both = train.intersection(&validation).cloned();
        let both = both.collect::<Vec<_>>();
        count += usize::from(!both.is_empty());
        separated.extend(both);
        all.extend(train);
        all.extend(validation);
    }
    (count > 0).then(|| {
        let column = match columns {
            [] => "groups".to_string(),
            columns => columns.join(", "),
        };
        format!(
            "{} of {} groups of '{column}' are in both the training and the validation part of a fold ({count} of {} folds). The run obeys the folds that you declare and does not use the groups: for a new group, the validation scores are too good",
            separated.len(),
            all.len(),
            folds.len(),
        )
    })
}

/// What to add when groups that no fold reads have rows in the training and in the test part.
pub(super) fn tested_groups(record: &Value) -> Option<String> {
    let data = &record["dataset"];
    let labels = data["groups"]["values"].as_array()?.iter();
    let rows = labels.zip(data["partitions"]["values"].as_array()?);
    let of = |test: bool| {
        let rows = rows
            .clone()
            .filter(move |(_, part)| (*part == "test") == test);
        rows.map(|(label, _)| label.to_string())
    };
    let taught = of(false).collect::<BTreeSet<_>>();
    let shared = of(true).filter(|label| taught.contains(label));
    let shared = shared.collect::<Vec<_>>();
    let groups = shared.iter().collect::<BTreeSet<_>>().len();
    (groups > 0).then(|| {
        format!(
            " {groups} of these groups have {} of the {} test rows and rows in the training part: \
             the test score measures new rows of known groups, not new groups.",
            shared.len(),
            of(true).count()
        )
    })
}

/// The warning when operators make folds of their own from rows that belong together.
pub(super) fn inner_folds_warning(
    operators: &BTreeSet<String>,
    relations: &SampleRelationSet,
) -> Option<String> {
    let first = operators.first()?;
    let shared = |of: fn(&dag_ml_core::SampleRelation) -> Option<String>| {
        let mut rows = BTreeMap::<String, BTreeSet<_>>::new();
        for row in &relations.records {
            if let Some(label) = of(row) {
                rows.entry(label).or_default().insert(&row.sample_id);
            }
        }
        let shared = rows.values().map(BTreeSet::len).filter(|rows| *rows > 1);
        shared.fold((0, 0), |(labels, all), rows| (labels + 1, all + rows))
    };
    let samples = shared(|row| row.origin_sample_id.as_ref().map(ToString::to_string));
    let groups = shared(|row| row.group_id.as_ref().map(ToString::to_string));
    let (kind, (labels, rows)) = match (samples, groups) {
        ((0, _), (0, _)) => return None,
        ((0, _), groups) => ("groups", groups),
        (samples, _) => ("samples", samples),
    };
    let names = operators.iter().map(|name| format!("`{name}`"));
    let names = names.collect::<Vec<_>>().join(", ");
    let own = if operators.len() == 1 { "its" } else { "their" };
    Some(format!(
        "{names}: the folds of {own} own `cv` are drawn by rows, and {labels} {kind} of the dataset \
         have several rows ({rows} rows). Rows of one of them can be in both parts of such a fold, \
         and the scores inside `{first}` are then too good. The folds of the run keep them \
         together. The inner folds of a stack do so too when it is a `branch` with \
         `{{\"merge\": \"predictions\"}}`",
    ))
}
