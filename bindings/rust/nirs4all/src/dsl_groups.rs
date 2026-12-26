//! Folds of the user that separate the groups of the dataset.
use super::*;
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
