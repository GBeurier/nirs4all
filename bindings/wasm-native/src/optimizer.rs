//! The optimiser of Methods for the searches of a recipe, with the types of the crate `n4m`. Its
//! sampler, its pruner and its trials stay in the memory of Methods: Core creates it, asks for a
//! trial and tells its score.
use super::{call, decode, Context, Transport};
use dag_ml_core::hpo::{HpoCategory, HpoOptimizerConfig, HpoParameter, HpoSearchSpace};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use wasm_bindgen::JsValue;

pub enum ConstraintKind {
    ConditionIn,
}

/// The axes by name in their order, which is part of the draw, and the conditions between them.
pub struct SearchSpace {
    axes: Map<String, Value>,
    constraints: Vec<Value>,
}
impl SearchSpace {
    pub fn add_constraint(
        &mut self,
        kind: ConstraintKind,
        refs: &[&str],
        labels: &[Option<&str>],
    ) -> Transport<&mut Self> {
        let ConstraintKind::ConditionIn = kind;
        self.constraints
            .push(json!({"kind": "condition_in", "refs": refs, "labels": labels}));
        Ok(self)
    }
}

pub(crate) fn create_space(space: &HpoSearchSpace) -> Transport<SearchSpace> {
    let axes = space.parameters.iter();
    Ok(SearchSpace {
        axes: axes.map(|one| (one.name().into(), axis(one))).collect(),
        constraints: Vec::new(),
    })
}

fn axis(parameter: &HpoParameter) -> Value {
    let scale = |log: &bool, name: &str| format!("{}{name}", if *log { "log_" } else { "" });
    match parameter {
        HpoParameter::Int {
            low,
            high,
            step,
            log,
            ..
        } => json!({"kind": scale(log, "int"), "low": low, "high": high, "step": step}),
        HpoParameter::Float {
            low,
            high,
            step,
            log,
            ..
        } => json!({"kind": scale(log, "float"), "low": low, "high": high, "step": step}),
        HpoParameter::Categorical { values, .. } => {
            let kind = match values.first() {
                Some(HpoCategory::Integer(_)) => "integer",
                Some(HpoCategory::Float(_)) => "float",
                Some(HpoCategory::Boolean(_)) => "boolean",
                Some(HpoCategory::String(_)) | None => "string",
            };
            json!({"kind": "categorical", "type": kind, "choices": values})
        }
        HpoParameter::Ordinal { values, .. } => json!({"kind": "ordinal", "choices": values}),
        HpoParameter::SortedTuple {
            length,
            low,
            high,
            integer,
            ..
        } => json!({
            "kind": "sorted_tuple", "length": length, "low": low, "high": high,
            "integer": integer,
        }),
    }
}

pub(crate) fn create_options(config: &HpoOptimizerConfig) -> Value {
    json!({
        "sampler": config.sampler, "pruner": config.pruner, "direction": config.direction,
        "metric": config.metric, "seed": config.seed, "startupTrials": config.n_startup_trials,
        "maxResource": config.max_resource, "reductionFactor": config.reduction_factor,
    })
}

pub enum TrialStatus {
    Failed,
    Pruned,
}
pub struct TrialError {
    pub code: String,
    pub message: String,
    pub retryable: bool,
}

/// A trial, with the place of each choice. A parameter whose condition is not met is absent.
#[derive(Deserialize)]
pub struct Trial {
    id: i64,
    values: BTreeMap<String, Value>,
}
impl Trial {
    pub fn id(&self) -> Transport<i64> {
        Ok(self.id)
    }
    pub fn is_active(&self, name: &str) -> Transport<bool> {
        Ok(self.values.contains_key(name))
    }
    pub fn category(&self, name: &str) -> Transport<(i64, ())> {
        Ok((self.int(name)?, ()))
    }
    pub fn int(&self, name: &str) -> Transport<i64> {
        let value = self.value(name).and_then(Value::as_i64);
        value.ok_or_else(|| format!("the trial has no integer for {name}"))
    }
    pub fn float(&self, name: &str) -> Transport<f64> {
        let value = self.value(name).and_then(Value::as_f64);
        value.ok_or_else(|| format!("the trial has no number for {name}"))
    }
    /// `name#2` is the third number of a sorted list.
    fn value(&self, name: &str) -> Option<&Value> {
        match name.rsplit_once('#') {
            Some((list, place)) => self.values.get(list)?.get(place.parse::<usize>().ok()?),
            None => self.values.get(name),
        }
    }
}

pub struct Optimizer(JsValue);
impl Drop for Optimizer {
    fn drop(&mut self) {
        let _ = call("dispose", std::slice::from_ref(&self.0));
    }
}
impl Optimizer {
    pub fn new(_: &Context, space: &SearchSpace, options: &Value) -> Transport<Self> {
        let given = json!([space.axes, options, space.constraints]);
        call("optimizer", &[given.to_string().into()]).map(Self)
    }
    pub fn enqueue(&self, values: &[(&str, f64)]) -> Transport<()> {
        let values: BTreeMap<_, _> = values.iter().copied().collect();
        call(
            "enqueue",
            &[self.0.clone(), json!(values).to_string().into()],
        )
        .map(drop)
    }
    pub fn ask(&self) -> Transport<Trial> {
        decode(call("ask", std::slice::from_ref(&self.0))?)
    }
    pub fn tell(&self, trial: i64, score: f64) -> Transport<()> {
        self.end(trial, "completed", &[score.into()])
    }
    pub fn tell_result(
        &self,
        trial: i64,
        status: TrialStatus,
        _: f64,
        error: Option<&TrialError>,
    ) -> Transport<()> {
        let status = match status {
            TrialStatus::Failed => "failed",
            TrialStatus::Pruned => "pruned",
        };
        let error = error.map(|error| {
            let retryable = i32::from(error.retryable);
            format!("n4m.error.v1|{}|{retryable}|{}", error.code, error.message)
        });
        self.end(trial, status, &[JsValue::UNDEFINED, error.into()])
    }
    fn end(&self, trial: i64, status: &str, told: &[JsValue]) -> Transport<()> {
        let trial = [self.0.clone(), trial.into(), status.into()];
        call("tell", &[&trial, told].concat()).map(drop)
    }
    /// Whether the pruner ends the trial.
    pub fn tell_intermediate(&self, trial: i64, step: i32, score: f64) -> Transport<bool> {
        let told = [self.0.clone(), trial.into(), step.into(), score.into()];
        let ends = call("intermediate", &told)?.as_bool();
        ends.ok_or("the pruner of Methods gives no answer".into())
    }
}
