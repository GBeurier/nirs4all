//! The groups that a split keeps together, from the metadata columns that the recipe names.
use super::*;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

/// Write the groups of `columns` in the dataset record. With several columns, a group is a
/// combination of their values. The leakage rules of DAG-ML then hold for these groups. The rows
/// without a value are one group, because they can be scans of one sample. The answer is the
/// warning about them.
pub(super) fn declare_groups(
    record: &mut Value,
    columns: &[String],
) -> Result<Option<String>, String> {
    let mut warnings = Vec::new();
    let data = &mut record["dataset"];
    let names = data["sample_ids"].as_array().cloned().unwrap_or_default();
    let mut labels = vec![Vec::new(); names.len()];
    for column in columns {
        let values = data["metadata"][column].as_array();
        let values = values.filter(|values| values.len() == names.len());
        let values = values.ok_or_else(|| {
            let known = data["metadata"].as_object().into_iter().flatten();
            let known = known.map(|(name, _)| format!("`{name}`"));
            let known = known.collect::<Vec<_>>().join(", ");
            format!(
                "`group_by`: the metadata of the dataset has no column `{column}`; it has: {known}"
            )
        })?;
        let trains = |row: usize| {
            let part = &data["partitions"]["values"][row];
            part.is_null() || part == "train"
        };
        let (mut missing, mut all) = (0, 0);
        for (row, (label, value)) in labels.iter_mut().zip(values).enumerate() {
            let blank = value.as_str().is_some_and(|text| text.trim().is_empty());
            let empty = value.is_null() || blank;
            all += usize::from(trains(row));
            missing += usize::from(empty && trains(row));
            label.push(if empty { Value::Null } else { value.clone() });
        }
        if missing > 0 {
            warnings.push(format!("{missing} of {all} training rows have no label in '{column}', so their group is unknown. No fold separates them, because they can belong together"));
        }
    }
    let warning = (!warnings.is_empty()).then(|| warnings.join(". "));
    let text = |label: Vec<Value>| match label.as_slice() {
        [Value::Null] => format!("no {}", columns[0]),
        [Value::String(text)] => text.clone(),
        [value] => value.to_string(),
        values => json!(values).to_string(),
    };
    let labels = labels.into_iter().map(text).collect::<Vec<_>>();
    if let Some(declared) = data["groups"]["values"].as_array() {
        let pairs = declared.iter().map(Value::to_string).zip(&labels);
        let pairs = pairs.collect::<BTreeSet<_>>();
        let sides = |side: fn(&(String, &String)) -> String| {
            pairs.iter().map(side).collect::<BTreeSet<_>>().len()
        };
        if sides(|pair| pair.0.clone()) != pairs.len()
            || sides(|pair| pair.1.clone()) != pairs.len()
        {
            return Err(
                "the dataset has other groups than those of `group_by`; keep one of them".into(),
            );
        }
        return Ok(warning);
    }
    let width = labels.iter().map(|label| label.chars().count()).max();
    data["groups"] = json!({
        "dtype": format!("<U{}", width.unwrap_or_default()),
        "shape": [labels.len()],
        "values": labels,
    });
    Ok(warning)
}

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
