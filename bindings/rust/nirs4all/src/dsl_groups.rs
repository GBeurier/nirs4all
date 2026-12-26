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

/// A sample that was measured in two groups joins them: apart, they would put its scans on both
/// sides of a fold. The joined groups take the label of the first one. Returns the warning.
pub(super) fn join_groups_of_a_sample(
    record: &mut Cow<'_, Value>,
    columns: &[String],
) -> Option<String> {
    let labels = record["dataset"]["groups"]["values"].as_array()?;
    let origins = record["origin_ids"].as_array()?;
    let mut names = Vec::<&Value>::new();
    let mut place = BTreeMap::new();
    let rows = labels.iter().map(|label| {
        *place.entry(label.to_string()).or_insert_with(|| {
            names.push(label);
            names.len() - 1
        })
    });
    let rows = rows.collect::<Vec<_>>();
    let mut head = (0..names.len()).collect::<Vec<_>>();
    let mut first = BTreeMap::new();
    for (group, sample) in rows.iter().zip(origins).filter(|(_, sample)| !sample.is_null()) {
        let other = *first.entry(sample.to_string()).or_insert(*group);
        let (kept, joined) = (head[*group].min(head[other]), head[*group].max(head[other]));
        head.iter_mut()
            .filter(|head| **head == joined)
            .for_each(|head| *head = kept);
    }
    let sizes = head.iter().fold(BTreeMap::new(), |mut sizes, head| {
        *sizes.entry(*head).or_insert(0) += 1;
        sizes
    });
    let joined: usize = sizes.values().filter(|size| **size > 1).sum();
    if joined == 0 {
        return None;
    }
    let made = sizes.values().filter(|size| **size > 1).count();
    let column = match columns {
        [] => "groups".to_string(),
        columns => columns.join(", "),
    };
    let told = format!(
        "{joined} of {} groups of '{column}' share samples with another one, so they are joined into {made}: the scans of one sample stay on one side of each fold. {} groups remain",
        names.len(),
        sizes.len(),
    );
    let values = rows.iter().map(|group| names[head[*group]].clone());
    let values = values.collect::<Value>();
    record.to_mut()["dataset"]["groups"]["values"] = values;
    Some(told)
}
