//! The fitted states in the record of a run. `states` holds each one once, by its SHA-256, and
//! the outcome and the package of the record do not repeat it. It is base64 in a JSON that goes
//! alone, and `null` for a caller that carries the bytes beside the JSON: see [`beside`].
use std::cell::RefCell;

use dag_ml_core::{
    without_states, PortablePredictorPackage, StateBytes, StatesBeside, TrainingOutcome,
};
use serde::{Serialize, Serializer};
use serde_json::{json, Map, Value};

/// The version of a record with `states`. Version 1 is the one of release 1.10, whose outcome
/// and package hold their states as lists of numbers.
pub const RUN_RECORD_VERSION: u32 = 2;

#[derive(Default)]
struct Carried {
    given: StatesBeside,
    made: StatesBeside,
}

thread_local! {
    static CARRIED: RefCell<Option<Carried>> = const { RefCell::new(None) };
}

/// Call `run` for a caller that carries the bytes of states beside its JSON. `given` are those
/// of the records in its request. The answer has those of the records that `run` made.
pub fn beside<T>(given: Vec<StateBytes>, run: impl FnOnce() -> T) -> (T, StatesBeside) {
    struct Restore(Option<Carried>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CARRIED.set(self.0.take());
        }
    }
    let given = given.into_iter();
    let given = given.map(|state| (state.sha256().to_owned(), state));
    let carried = Carried {
        given: given.collect(),
        made: StatesBeside::new(),
    };
    let _before = Restore(CARRIED.replace(Some(carried)));
    let answer = run();
    let made = CARRIED.with_borrow_mut(|carried| carried.take().unwrap_or_default().made);
    (answer, made)
}

/// The field `states` of a record.
pub(crate) fn write(states: StatesBeside) -> Value {
    CARRIED.with_borrow_mut(|carried| {
        let mut written = Map::new();
        for (sha256, state) in states {
            let text = match carried {
                Some(_) => Value::Null,
                None => state.to_base64().into(),
            };
            written.insert(sha256.clone(), text);
            if let Some(carried) = carried {
                carried.made.insert(sha256, state);
            }
        }
        Value::Object(written)
    })
}

/// The states of a record. Release 1.10 has them in its outcome and in its package.
fn read(record: &Value) -> Result<StatesBeside, String> {
    let states = record["states"].as_object().into_iter().flatten();
    let states = states.map(|(sha256, text)| {
        let state = match text {
            Value::String(text) => StateBytes::from_base64(text)
                .map_err(|error| format!("the state `{sha256}` of the model: {error}"))?,
            _ => CARRIED
                .with_borrow(|carried| {
                    let carried = carried.as_ref()?;
                    let given = carried.given.get(sha256);
                    given.or_else(|| carried.made.get(sha256)).cloned()
                })
                .ok_or_else(|| {
                    format!("the record of the model has no bytes for its state `{sha256}`: give its complete JSON, or its .n4a file")
                })?,
        };
        Ok((sha256.clone(), state))
    });
    states.collect()
}

/// The record with the text of each state, for a file.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn complete(mut record: Value) -> Result<Value, String> {
    let mut texts = Map::new();
    for (sha256, state) in read(&record)? {
        texts.insert(sha256, state.to_base64().into());
    }
    if let Some(states) = record.get_mut("states") {
        *states = Value::Object(texts);
    }
    let complete_in = |list: &mut Value, model: &str| -> Result<(), String> {
        for item in list.as_array_mut().into_iter().flatten() {
            let inner = match model {
                "" => &mut *item,
                name => &mut item[name],
            };
            *inner = complete(inner.take())?;
        }
        Ok(())
    };
    for (list, model) in [("other_refits", ""), ("target_models", "model")] {
        if let Some(list) = record.get_mut(list) {
            complete_in(list, model)?;
        }
    }
    Ok(record)
}

fn text(part: &Value) -> Result<String, String> {
    serde_json::to_string(part).map_err(|error| error.to_string())
}

/// The outcome of a record, with its states.
pub(crate) fn outcome(record: &Value) -> Result<TrainingOutcome, String> {
    let text = text(&record["training_outcome"])?;
    TrainingOutcome::from_json_beside(&text, &read(record)?).map_err(|error| error.to_string())
}

/// The outcome and the package of a record, with their states.
pub(crate) fn trained(
    record: &Value,
) -> Result<(TrainingOutcome, PortablePredictorPackage), String> {
    let states = read(record)?;
    let package = text(&record["package"])?;
    let package = PortablePredictorPackage::from_json_beside(&package, &states);
    let outcome = text(&record["training_outcome"])?;
    let outcome = TrainingOutcome::from_json_beside(&outcome, &states);
    Ok((
        outcome.map_err(|error| error.to_string())?,
        package.map_err(|error| error.to_string())?,
    ))
}

/// The record of a run, without its results.
pub(crate) fn trained_record(
    schema: &str,
    config: Value,
    outcome: &TrainingOutcome,
    package: Option<&PortablePredictorPackage>,
) -> Value {
    let mut record = without_states(|| {
        json!({
            "schema": schema, "schema_version": RUN_RECORD_VERSION, "config": config,
            "training_outcome": outcome, "package": package,
        })
    });
    record["states"] = write(outcome.execution_bundle.states());
    record
}

/// A part of a record whose states are in the field `states` of the record.
pub(crate) fn serialize_part<T: Serialize, S: Serializer>(
    part: &T,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    without_states(|| part.serialize(serializer))
}

pub(crate) fn serialize_states<S: Serializer>(
    states: &StatesBeside,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    write(states.clone()).serialize(serializer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_names_its_states_when_their_bytes_go_beside_it() {
        let state = StateBytes::from(b"fitted".to_vec());
        let states = StatesBeside::from([(state.sha256().to_owned(), state.clone())]);
        let alone = json!({"states": write(states.clone())});
        assert_eq!(alone["states"][state.sha256()], "Zml0dGVk");
        assert_eq!(read(&alone).unwrap(), states);

        let (named, made) = beside(Vec::new(), || json!({"states": write(states.clone())}));
        assert_eq!(named["states"], json!({(state.sha256()): null}));
        assert_eq!(made, states);
        let missing = read(&named).unwrap_err();
        assert!(missing.contains("no bytes for its state"), "{missing}");
        let (found, made) = beside(vec![state], || read(&named));
        assert_eq!(found.unwrap(), states);
        assert!(made.is_empty(), "the caller has the states that it gave");
    }

    #[test]
    fn a_file_has_the_text_of_the_states_of_every_model() {
        let state = StateBytes::from(b"fitted".to_vec());
        let one = json!({"states": {(state.sha256()): null}});
        let record = json!({
            "states": one["states"], "other_refits": [one],
            "target_models": [{"target_name": "y", "model": one}],
        });
        let (written, _) = beside(vec![state], || complete(record));
        assert_eq!(written.unwrap().to_string().matches("Zml0dGVk").count(), 3);
    }
}
