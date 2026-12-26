//! The groups that a split keeps together, from the metadata columns that the recipe names.
use super::*;
use serde_json::json;
use std::collections::BTreeSet;

/// Write the groups of `columns` in the dataset record. With several columns, a group is a
/// combination of their values. The leakage rules of DAG-ML then hold for these groups.
pub(super) fn declare_groups(record: &mut Value, columns: &[String]) -> Result<(), String> {
    if columns.is_empty() {
        return Ok(());
    }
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
        for ((label, value), name) in labels.iter_mut().zip(values).zip(&names) {
            if value.is_null() || value.as_str().is_some_and(|text| text.trim().is_empty()) {
                return Err(format!("`group_by`: sample {name} has no `{column}`"));
            }
            label.push(value.clone());
        }
    }
    let text = |label: Vec<Value>| match label.as_slice() {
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
        return Ok(());
    }
    let width = labels.iter().map(|label| label.chars().count()).max();
    data["groups"] = json!({
        "dtype": format!("<U{}", width.unwrap_or_default()),
        "shape": [labels.len()],
        "values": labels,
    });
    Ok(())
}
