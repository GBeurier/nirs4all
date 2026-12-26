//! What a variant of a recipe changes from the first one, in words: `step 3 (ridge): alpha 10,
//! was 0.1`.
use serde_json::{Map, Value};

/// The keys that hold the operator of a step, in the order in which a recipe uses them.
const OPERATORS: [&str; 5] = ["class", "ref", "method_id", "model", "step"];

/// The steps of a recipe, one text for each.
pub(crate) fn steps(recipe: &Value) -> Vec<String> {
    match recipe {
        Value::Array(steps) => steps.iter().map(written).collect(),
        one => vec![written(one)],
    }
}

/// The differences between the first recipe and another one. None for the same recipe.
pub(crate) fn changes(first: &Value, other: &Value) -> Vec<String> {
    let mut found = Vec::new();
    match (first, other) {
        _ if first == other => {}
        (Value::Array(old), Value::Array(new)) if old.len() == new.len() => {
            for (place, (old, new)) in old.iter().zip(new).enumerate() {
                step(&format!("step {}", place + 1), old, new, &mut found);
            }
        }
        (Value::Array(_), Value::Array(_)) => {
            found.push(format!("the steps are {}", steps(other).join(", ")));
        }
        _ => step("", first, other, &mut found),
    }
    found
}

/// The name of the operator of a step. None for a step of the language, such as a branch.
fn operator(step: &Value) -> Option<&str> {
    match step {
        Value::String(name) => Some(name),
        Value::Object(fields) => {
            let mut held = OPERATORS.iter().filter_map(|key| fields.get(*key));
            held.find_map(operator)
        }
        _ => None,
    }
}

/// `snv` for `n4m:preprocessing.scatter.snv`. The text of an object of a host stays.
fn short(name: &str) -> &str {
    if name.contains('(') {
        return name;
    }
    let name = name.rsplit(':').next().unwrap_or(name);
    name.rsplit('.').next().unwrap_or(name)
}

/// The parameters of a step, without the levels that hold its operator.
fn params(step: &Value, found: &mut Map<String, Value>) {
    let Value::Object(fields) = step else { return };
    let holder = OPERATORS.iter().find(|key| fields.contains_key(**key));
    for (key, value) in fields {
        match value {
            _ if Some(&key.as_str()) == holder => params(value, found),
            Value::Object(own) if key == "params" => found.extend(own.clone()),
            _ => {
                found.insert(key.clone(), value.clone());
            }
        }
    }
}

fn written(step: &Value) -> String {
    let mut own = Map::new();
    params(step, &mut own);
    match (operator(step), step) {
        (Some(name), _) if own.is_empty() => short(name).to_owned(),
        (Some(name), _) => format!("{}({})", short(name), named_values(&own)),
        (None, Value::Null) => "no step".into(),
        (None, Value::Object(fields)) => named_values(fields),
        (None, other) => plain(other),
    }
}

fn named_values(fields: &Map<String, Value>) -> String {
    let fields = fields.iter();
    let fields = fields.map(|(name, value)| format!("{name}={}", plain(value)));
    fields.collect::<Vec<_>>().join(", ")
}

/// A value, or the steps that it holds, without the marks of JSON.
fn plain(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(items) => {
            let items = items.iter().map(|item| match item {
                Value::Object(_) => written(item),
                item => plain(item),
            });
            format!("[{}]", items.collect::<Vec<_>>().join(", "))
        }
        Value::Object(_) if operator(value).is_some() => written(value),
        Value::Object(fields) => format!("({})", named_values(fields)),
        other => other.to_string(),
    }
}

fn step(place: &str, old: &Value, new: &Value, found: &mut Vec<String>) {
    if old == new {
        return;
    }
    let named = |text: String| match place.is_empty() {
        true => text,
        false => format!("{place}: {text}"),
    };
    match (operator(old), operator(new)) {
        (Some(one), Some(other)) if one == other => {
            let (mut before, mut after) = (Map::new(), Map::new());
            params(old, &mut before);
            params(new, &mut after);
            let place = format!("{place} ({})", short(one));
            fields(place.trim_start(), &before, &after, found);
        }
        (None, None) => match (old, new) {
            (Value::Object(before), Value::Object(after)) if before.keys().eq(after.keys()) => {
                for (key, value) in before {
                    nested(&format!("{place} {key}"), value, &after[key], found);
                }
            }
            _ => found.push(named(format!("{}, was {}", written(new), written(old)))),
        },
        _ => found.push(named(format!("{}, was {}", written(new), written(old)))),
    }
}

/// The steps inside a step of the language: those of a branch, or the choices of an augmentation.
fn nested(place: &str, old: &Value, new: &Value, found: &mut Vec<String>) {
    match (old, new) {
        _ if old == new => {}
        (Value::Array(before), Value::Array(after)) if before.len() == after.len() => {
            for (at, (old, new)) in before.iter().zip(after).enumerate() {
                step(&format!("{place}, step {}", at + 1), old, new, found);
            }
        }
        (Value::Object(before), Value::Object(after))
            if operator(old).is_none() && before.keys().eq(after.keys()) =>
        {
            for (key, value) in before {
                nested(&format!("{place} {key}"), value, &after[key], found);
            }
        }
        _ => step(place, old, new, found),
    }
}

fn fields(
    place: &str,
    before: &Map<String, Value>,
    after: &Map<String, Value>,
    found: &mut Vec<String>,
) {
    let added = after.keys().filter(|key| !before.contains_key(*key));
    let texts = before.keys().chain(added).filter_map(|key| {
        let text = |value: Option<&Value>| value.map_or("not set".into(), plain);
        let (old, new) = (before.get(key), after.get(key));
        (old != new).then(|| format!("{key} {}, was {}", text(new), text(old)))
    });
    let texts = texts.collect::<Vec<_>>();
    found.push(format!("{place}: {}", texts.join("; ")));
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_variant_says_in_words_what_it_changes() {
        let ridge = |alpha: f64| json!({"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": alpha}}});
        let snv = json!({"class": "n4m:preprocessing.scatter.snv"});
        let gap = |window: i64| json!({"class": "n4m:preprocessing.derivatives.savgol", "params": {"window": window}});
        let first = json!([snv, ridge(0.1)]);
        assert_eq!(steps(&first), ["snv", "ridge(alpha=0.1)"]);
        for (other, expected) in [
            (first.clone(), vec![]),
            (
                json!([snv, ridge(10.0)]),
                vec!["step 2 (ridge): alpha 10.0, was 0.1"],
            ),
            (
                json!([null, {"model": "SVR(C=1.0)"}]),
                vec![
                    "step 1: no step, was snv",
                    "step 2: SVR(C=1.0), was ridge(alpha=0.1)",
                ],
            ),
            (
                json!([[snv, gap(11)], ridge(0.1)]),
                vec!["step 1: [snv, savgol(window=11)], was snv"],
            ),
            (json!([ridge(0.1)]), vec!["the steps are ridge(alpha=0.1)"]),
        ] {
            assert_eq!(changes(&first, &other), expected);
        }
        let branch = |window: i64| json!([{"branch": {"a": [snv, gap(window)], "b": [snv]}}, {"merge": "concat"}]);
        assert_eq!(
            steps(&branch(11)),
            [
                "branch=(a=[snv, savgol(window=11)], b=[snv])",
                "merge=concat"
            ]
        );
        assert_eq!(
            changes(&branch(11), &branch(15)),
            ["step 1 branch a, step 2 (savgol): window 15, was 11"]
        );
        let beside = |alpha: Value| json!([{"model": "Ridge()", "alpha": alpha}]);
        assert_eq!(
            changes(&beside(json!(1)), &beside(json!(2))),
            ["step 1 (Ridge()): alpha 2, was 1"]
        );
    }
}
