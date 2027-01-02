//! What the data of a scenario declares: who trains, who is held out, and what was measured.

use crate::results::Fold;
use crate::values::{flat, list, members, number, push, short, strings, Checks};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub type Ids = BTreeSet<String>;

/// The training rows, the rows that no fit may use, and the predicted rows of each fold.
#[derive(Default)]
pub struct Partition {
    pub train: Ids,
    pub excluded: Ids,
    pub folds: BTreeMap<String, Ids>,
}

impl Partition {
    /// The rows that the folds predict.
    pub fn scored(&self) -> Ids {
        if self.folds.is_empty() {
            self.train.clone()
        } else {
            self.folds.values().flatten().cloned().collect()
        }
    }

    /// The rows, the folds and the excluded rows that the record declares.
    pub fn declared(data: &Value) -> Self {
        let dataset = &data["dataset"];
        let roles = strings(&dataset["partitions"]["values"]);
        let mut out = Self::default();
        for (index, id) in strings(&dataset["sample_ids"]).into_iter().enumerate() {
            // A copy is in no fold and no score. It trains with its row, which the values prove.
            if !data["copy_of"][index].is_null() {
                continue;
            }
            // A training row without a label teaches nothing.
            let unlabelled = list(&dataset["y"]["values"])
                .get(index)
                .is_some_and(Value::is_null);
            if unlabelled || roles.get(index).map(String::as_str) != Some("train") {
                out.excluded.insert(id);
                continue;
            }
            if let Some(label) = data["fold_ids"][index].as_str() {
                let fold = out.folds.entry(label.to_owned()).or_default();
                fold.insert(id.clone());
            }
            out.train.insert(id);
        }
        out
    }

    /// The partition that a scenario expects. The folds come from the data (`declared`), from the
    /// default rule (`interleaved`), from the anchor (`anchor`), from a list (`listed`) or from
    /// the partition `val` (`validation`). With `recorded`, a splitter without an anchor made
    /// them, and the checks of the groups judge them.
    pub fn expected(found: &[Fold], data: &Value, spec: &Value, anchor: &Value) -> Self {
        let mut part = Self::declared(data);
        let set = |rows: &Value| strings(rows).into_iter().collect::<Ids>();
        match spec["folds"].as_str() {
            Some("interleaved") => {
                let mut rows = strings(&data["dataset"]["sample_ids"]);
                rows.retain(|id| part.train.contains(id));
                part.folds = interleaved(&rows, spec["count"].as_u64().unwrap_or(2) as usize);
            }
            Some("anchor") => {
                let folds = list(&anchor["folds"]).iter().enumerate();
                let folds = folds.map(|(at, rows)| (format!("anchor.{at}"), set(rows)));
                part.folds = folds.collect();
            }
            Some("recorded") => {
                let folds = found.iter();
                let folds = folds.map(|fold| (fold.name.clone(), fold.predicted.clone()));
                part.folds = folds.collect();
            }
            Some("validation") => {
                let parts = strings(&data["dataset"]["partitions"]["values"]);
                let rows = strings(&data["dataset"]["sample_ids"])
                    .into_iter()
                    .zip(parts);
                let held = rows.filter(|(_, part)| part == "val").map(|(id, _)| id);
                let held: Ids = held.collect();
                part.excluded.retain(|id| !held.contains(id));
                part.train.extend(held.iter().cloned());
                part.folds = BTreeMap::from([("fold0".to_owned(), held)]);
            }
            // A row that no fold names must not be fitted.
            Some("listed") => {
                let mut named = Ids::new();
                for fold in list(&data["listed_folds"]) {
                    let held = set(&fold["validation_sample_ids"]);
                    named.extend(held.iter().cloned());
                    named.extend(set(&fold["train_sample_ids"]));
                    let name = fold["fold_id"].as_str().unwrap_or("");
                    part.folds.insert(name.to_owned(), held);
                }
                part.excluded.extend(part.train.difference(&named).cloned());
                part.train = named;
            }
            _ => {}
        }
        // A training row without a target takes no part in the run.
        if spec["unlabelled"] == "left_out" {
            let mask = &data["dataset"]["target_mask"];
            let mask = mask["values"].as_array().or(mask.as_array());
            let rows = strings(&data["dataset"]["sample_ids"]).into_iter();
            for (id, observed) in rows.zip(mask.into_iter().flatten()) {
                if observed == &json!(false) && part.train.remove(&id) {
                    part.folds.values_mut().for_each(|rows| {
                        rows.remove(&id);
                    });
                    part.excluded.insert(id);
                }
            }
        }
        part
    }
}

/// The folds of a dataset without folds: the training rows dealt in turn, in dataset order.
fn interleaved(rows: &[String], count: usize) -> BTreeMap<String, Ids> {
    let mut folds: BTreeMap<String, Ids> = BTreeMap::new();
    for (index, id) in rows.iter().enumerate() {
        let fold = folds.entry(format!("fold{}", index % count)).or_default();
        fold.insert(id.clone());
    }
    folds
}

/// The unit of every row that must stay on one side of a fold: `origin` reads the `origin_ids` of
/// the record, `unit` its `independent_unit_ids`, `declared` the `groups` of the dataset.
/// `joined` merges the groups that share an origin.
pub fn unit_ids(data: &Value, source: &Value) -> Option<BTreeMap<String, String>> {
    let units = match source.as_str()? {
        "origin" => strings(&data["origin_ids"]),
        "unit" => strings(&data["dataset"]["independent_unit_ids"]),
        "joined" => {
            let origins = strings(&data["origin_ids"]);
            let mut groups = strings(&data["dataset"]["groups"]["values"]);
            for row in 0..groups.len() {
                let first = origins.iter().position(|one| *one == origins[row]).unwrap();
                let (from, to) = (groups[row].clone(), groups[first].clone());
                let same = groups.iter_mut().filter(|group| **group == from);
                same.for_each(|group| *group = to.clone());
            }
            groups
        }
        _ => strings(&data["dataset"]["groups"]["values"]),
    };
    let rows = strings(&data["dataset"]["sample_ids"]).into_iter();
    Some(rows.zip(units).collect())
}

/// The names of the classes of one target, and how many of them the training rows have. The names
/// of the observed training rows come first, then the others, each part in code point order.
/// Empty when the classes are numbers.
pub fn class_names(data: &Value, target: usize) -> (Vec<String>, usize) {
    let dataset = &data["dataset"];
    let cell = |values: &Value, row: usize| match &values[row] {
        Value::Array(cells) => cells.get(target).cloned().unwrap_or(Value::Null),
        other => other.clone(),
    };
    let (mut trained, mut others) = (BTreeSet::new(), BTreeSet::new());
    for (row, part) in strings(&dataset["partitions"]["values"]).iter().enumerate() {
        let observed = cell(&dataset["target_mask"]["values"], row) != false;
        if let (Value::String(name), true) = (cell(&dataset["y"]["values"], row), observed) {
            let side = if part == "train" {
                &mut trained
            } else {
                &mut others
            };
            side.insert(name);
        }
    }
    let count = trained.len();
    others.retain(|name| !trained.contains(name));
    (trained.into_iter().chain(others).collect(), count)
}

/// The number of a class that a table gives by its name. A class without a name is a number,
/// which a table can write as a text.
pub fn class_number(cell: &Value, names: &[String]) -> Option<f64> {
    match cell {
        Value::String(text) => match names.iter().position(|name| name == text) {
            Some(place) => Some(place as f64),
            None if names.is_empty() => text.parse().ok(),
            None => None,
        },
        other => number(other),
    }
}

/// The measured values of each row, one for each target. None when the mask hides it.
pub type Labels = BTreeMap<String, Vec<Option<f64>>>;

pub fn labels(data: &Value) -> Labels {
    let dataset = &data["dataset"];
    let (names, _) = class_names(data, 0);
    let row = |value: &Value| match value {
        Value::Array(cells) => cells.clone(),
        other => vec![other.clone()],
    };
    let rows = strings(&dataset["sample_ids"]).into_iter().enumerate();
    let rows = rows.map(|(at, id)| {
        let mask = row(&dataset["target_mask"]["values"][at]);
        let cells = row(&dataset["y"]["values"][at]);
        let cells = cells.iter().enumerate().map(|(target, value)| {
            let hidden = mask.get(target) == Some(&Value::Bool(false));
            class_number(value, &names).filter(|_| !hidden)
        });
        (id, cells.collect())
    });
    rows.collect()
}

/// The classes of the observed training labels, in increasing order.
pub fn vocabulary(labels: &Labels, part: &Partition) -> Vec<f64> {
    let rows = part.train.iter();
    let classes = rows.filter_map(|id| *labels.get(id)?.first()?);
    let mut classes: Vec<f64> = classes.collect();
    classes.sort_by(f64::total_cmp);
    classes.dedup();
    classes
}

/// The record that the host read from files has the rows of `data`, bit for bit.
pub fn check_dataset(read: &Value, data: &Value, checks: &mut Checks) {
    let (read, data) = (&read["dataset"], &data["dataset"]);
    for (name, path) in [
        ("sample_ids", "/sample_ids"),
        ("partitions", "/partitions/values"),
    ] {
        let of = |record: &Value| strings(record.pointer(path).unwrap_or(&Value::Null));
        let ok = !of(read).is_empty() && of(read) == of(data);
        push(
            checks,
            &format!("dataset.{name}"),
            ok,
            format!("{:?}", of(read)),
        );
    }
    let bits = |array: &Value| -> Vec<Option<u64>> {
        let values = flat(&array["values"]).into_iter();
        values.map(|value| value.map(f64::to_bits)).collect()
    };
    let same = |a: &Value, b: &Value| {
        a["shape"] == b["shape"] && !bits(a).contains(&None) && bits(a) == bits(b)
    };
    let detail = short(&read["y"]["values"]);
    push(
        checks,
        "dataset.targets",
        same(&read["y"], &data["y"]),
        detail,
    );
    let (found, want) = (list(&read["sources"]), list(&data["sources"]));
    let mut pairs = found.iter().zip(want);
    let ok = found.len() == want.len() && pairs.all(|(a, b)| same(&a["array"], &b["array"]));
    push(
        checks,
        "dataset.sources",
        ok,
        format!("{} sources", found.len()),
    );
}

/// The values of the training rows, by sample ID.
pub fn training_rows(record: &Value) -> BTreeMap<String, (Value, Value)> {
    let dataset = &record["dataset"];
    let roles = strings(&dataset["partitions"]["values"]);
    let rows = strings(&dataset["sample_ids"])
        .into_iter()
        .zip(roles)
        .enumerate();
    let rows = rows.filter(|(_, (_, role))| role == "train");
    let rows = rows.map(|(at, (id, _))| {
        let x = dataset["sources"][0]["array"]["values"][at].clone();
        (id, (x, dataset["y"]["values"][at].clone()))
    });
    rows.collect()
}

/// An anchor by fold in the form of the others: the mean prediction of each row, the score that
/// ranks, and the predictions in the order of the query.
pub fn native_anchor(mut anchor: Value, query: &Value) -> Value {
    if anchor["average"].is_object() {
        let ids = strings(&query["sample_ids"]);
        let values: Vec<Value> = ids.iter().map(|id| anchor["replay"][id].clone()).collect();
        anchor["oof"] = anchor["average"].clone();
        anchor["selection"] = json!({"ranked_scores": [anchor["rmse"]]});
        anchor["replay"] = json!({"sample_ids": ids, "values": values});
    }
    anchor
}

/// The values of an anchor, by sample ID.
pub fn by_id(value: &Value) -> Vec<(String, Vec<Option<f64>>)> {
    members(value)
        .map(|(id, value)| (id.clone(), flat(value)))
        .collect()
}
