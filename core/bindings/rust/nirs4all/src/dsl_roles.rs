//! The place of an operator that a recipe writes without the key of its step, as `Ridge()` in
//! a list of steps: `split` for a splitter, `model` for a regressor or a classifier. Any
//! other operator is a transformer, which DAG-ML reads without a key.
use crate::methods_contracts::N4mRole;
use serde_json::{json, Value};

/// The keys that hold steps. The other lists hold operators of one step, as
/// `concat_transform`.
const STEP_LISTS: [&str; 6] = ["dsl", "pipeline", "steps", "branch", "_or_", "_chain_"];

/// The key of the step of an operator with these roles. A model that can also transform is a
/// model.
fn key_of(roles: &[N4mRole]) -> Option<&'static str> {
    let has = |role| roles.contains(&role);
    match () {
        () if has(N4mRole::Splitter) => Some("split"),
        () if has(N4mRole::Regressor) || has(N4mRole::Classifier) => Some("model"),
        () => None,
    }
}

/// The reference of an operator with nothing beside it.
fn operator(value: &Value) -> Option<&str> {
    match value {
        Value::String(reference) => Some(reference),
        Value::Object(fields) => {
            let own = |name: &String| ["class", "params"].contains(&name.as_str());
            fields.keys().all(own).then(|| value["class"].as_str())?
        }
        _ => None,
    }
}

/// Write the step of each operator without one in `value`: a step, or steps. `roles` gives
/// the roles of a reference that Methods or a host has.
pub(super) fn place_operators<'a>(
    value: &mut Value,
    roles: &impl Fn(&str) -> Option<&'a [N4mRole]>,
) {
    let key = |value: &Value| operator(value).and_then(roles).and_then(key_of);
    if let Some(key) = key(value) {
        *value = json!({key: value.take()});
        return;
    }
    match value {
        Value::Array(steps) => {
            for step in steps {
                place_operators(step, roles);
            }
        }
        Value::Object(fields) => {
            // `{"name": ..., "step": ...}` gives a name to a step.
            if let Some(key) = fields.get("step").and_then(key) {
                let named = fields.remove("step").unwrap_or_default();
                fields.insert(key.into(), named);
            }
            for (key, value) in fields {
                match value {
                    // The steps of each name.
                    Value::Object(named) if ["branch", "steps"].contains(&key.as_str()) => {
                        for steps in named.values_mut() {
                            place_operators(steps, roles);
                        }
                    }
                    value if STEP_LISTS.contains(&key.as_str()) => place_operators(value, roles),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}
