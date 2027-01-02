//! Reading and comparing JSON values.

use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

pub type Checks = Vec<Value>;

pub fn push(checks: &mut Checks, name: &str, ok: bool, detail: impl Into<String>) {
    checks.push(json!({"check": name, "ok": ok, "detail": detail.into()}));
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

pub fn read_json(path: &Path) -> Value {
    serde_json::from_str(&read(path))
        .unwrap_or_else(|e| panic!("invalid JSON {}: {e}", path.display()))
}

pub fn read_scenario(path: &Path) -> Value {
    let value: Value = serde_yaml::from_str(&read(path))
        .unwrap_or_else(|e| panic!("invalid YAML {}: {e}", path.display()));
    assert_eq!(
        value["schema"],
        "nirs4all.test-scenario.v0",
        "unsupported scenario schema in {}",
        path.display()
    );
    value
}

/// A path of the scenario, from the folder of its file.
pub fn relative(scenario: &Path, value: &Value) -> Option<PathBuf> {
    value.as_str().map(|name| {
        let base = scenario.parent().unwrap_or(Path::new("."));
        std::fs::canonicalize(base.join(name)).unwrap_or_else(|_| base.join(name))
    })
}

pub fn list(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

pub fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::Array(items) if items.len() == 1 => number(&items[0]),
        _ => None,
    }
}

pub fn numbers(value: &Value) -> Vec<Option<f64>> {
    match value {
        Value::Array(items) => items.iter().map(number).collect(),
        other => vec![number(other)],
    }
}

/// Every number of a (nested) array in reading order; None marks a non-number.
pub fn flat(value: &Value) -> Vec<Option<f64>> {
    match value {
        Value::Array(items) => items.iter().flat_map(flat).collect(),
        other => vec![other.as_f64()],
    }
}

pub fn strings(value: &Value) -> Vec<String> {
    let texts = list(value).iter().filter_map(Value::as_str);
    texts.map(str::to_owned).collect()
}

/// The largest absolute difference. None when a number is missing or there is nothing to compare.
pub fn max_abs(left: &[Option<f64>], right: &[Option<f64>]) -> Option<f64> {
    if left.is_empty() || left.len() != right.len() {
        return None;
    }
    let mut worst: f64 = 0.0;
    for (a, b) in left.iter().zip(right) {
        worst = worst.max((a.as_ref()? - b.as_ref()?).abs());
    }
    Some(worst)
}

/// The largest absolute difference with the values expected by sample ID. None when an ID or a
/// value is missing or repeated, or when there is nothing to compare.
pub fn worst_by_id<'a>(
    rows: impl IntoIterator<Item = (&'a str, &'a [Option<f64>])>,
    expected: &Value,
) -> Option<f64> {
    let (mut seen, mut worst) = (BTreeSet::new(), None);
    for (id, values) in rows {
        if !seen.insert(id) {
            return None;
        }
        let own = max_abs(values, &flat(expected.get(id)?))?;
        worst = Some(own.max(worst.unwrap_or(0.0)));
    }
    worst
}

/// The verdict on a largest difference, with its detail.
pub fn within(worst: Option<f64>, atol: f64) -> (bool, String) {
    let ok = worst.is_some_and(|worst| worst <= atol);
    (ok, format!("max abs {worst:?}, atol {atol}"))
}

/// Whether the numbers agree to `atol` and everything else is equal. JavaScript writes 1.0 as 1.
pub fn close(found: &Value, want: &Value, atol: f64) -> bool {
    if let (Some(found), Some(want)) = (number(found), number(want)) {
        return (found - want).abs() <= atol;
    }
    match (found, want) {
        (Value::Object(found), Value::Object(want)) => {
            let same = |(key, value)| found.get(key).is_some_and(|own| close(own, value, atol));
            found.len() == want.len() && want.iter().all(same)
        }
        (Value::Array(found), Value::Array(want)) => {
            let mut pairs = found.iter().zip(want);
            found.len() == want.len() && pairs.all(|(found, want)| close(found, want, atol))
        }
        _ => found == want,
    }
}

/// Where two values differ.
pub fn equal(a: &Value, b: &Value, atol: f64, path: &str, diffs: &mut Vec<String>) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let value = |n: &serde_json::Number| n.as_f64().unwrap_or(f64::NAN);
            if (value(x) - value(y)).abs() > atol {
                diffs.push(format!("{path}: {x} != {y}"));
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                equal(p, q, atol, &format!("{path}[{i}]"), diffs);
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            for key in x.keys().chain(y.keys()).collect::<BTreeSet<_>>() {
                match (x.get(key), y.get(key)) {
                    (Some(p), Some(q)) => equal(p, q, atol, &format!("{path}.{key}"), diffs),
                    _ => diffs.push(format!("{path}.{key}: present on one side only")),
                }
            }
        }
        _ if a == b => {}
        _ => diffs.push(format!("{path}: {} != {}", short(a), short(b))),
    }
}

/// What `found` lacks of `want`. Found objects can have more members: a scenario names the
/// columns that it proves.
pub fn lacks(found: &Value, want: &Value, atol: f64, path: &str, diffs: &mut Vec<String>) {
    match (found, want) {
        (_, Value::Object(want)) => {
            for (key, value) in want {
                match found.get(key) {
                    Some(own) => lacks(own, value, atol, &format!("{path}.{key}"), diffs),
                    None => diffs.push(format!("{path}.{key}: absent")),
                }
            }
        }
        (Value::Array(own), Value::Array(want)) if own.len() == want.len() => {
            for (i, (p, q)) in own.iter().zip(want).enumerate() {
                lacks(p, q, atol, &format!("{path}[{i}]"), diffs);
            }
        }
        _ => equal(found, want, atol, path, diffs),
    }
}

pub fn short(value: &Value) -> String {
    value.to_string().chars().take(80).collect()
}

/// The members of an object, none for another value.
pub fn members(value: &Value) -> impl Iterator<Item = (&String, &Value)> {
    value.as_object().into_iter().flat_map(Map::iter)
}

/// A check that two values are equal, with the first differences.
pub fn push_same(checks: &mut Checks, name: &str, found: &Value, want: &Value, atol: f64) {
    let mut diffs = Vec::new();
    equal(found, want, atol, "", &mut diffs);
    diffs.truncate(6);
    push(checks, name, diffs.is_empty(), diffs.join("; "));
}
