//! The metrics of the user: a recipe names one where it ranks models, and its host computes it.
use std::collections::BTreeMap;
use std::sync::Arc;

use dag_ml_core::runtime::NumericMatrix;
use dag_ml_core::selection::MetricObjective;
use dag_ml_core::{DslHostMetric, DslTrainingRecipe, HostMetric, RuntimeControllerRegistry};
use serde_json::{json, Value};

use super::host::{host_session, Host, HostAction, HostCall, HostRows, HostSession, HostTask};

/// The role that a host reads in `Describe` and in `Score`.
const ROLE: &str = "metric";

pub(crate) struct UserMetric {
    name: String,
    objective: MetricObjective,
    reference: String,
    params: BTreeMap<String, Value>,
    /// For a thread without a session.
    host: Arc<dyn Host>,
}

impl UserMetric {
    fn of(
        metric: &DslHostMetric,
        objective: MetricObjective,
        session: &HostSession,
    ) -> Result<Self, String> {
        let refused = |error: String| format!("the metric `{}`: {error}", metric.class);
        let unknown = || refused(session.refusal(&metric.class));
        let own = Self {
            name: metric.name().into(),
            objective,
            params: metric.params.clone().into_iter().collect(),
            reference: metric.class.clone(),
            host: session.host(&metric.class).ok_or_else(unknown)?,
        };
        let described = own.call(HostAction::Describe, HostRows::default());
        described.map_err(refused)?.ok_or_else(unknown)?;
        Ok(own)
    }

    fn call(&self, action: HostAction, rows: HostRows<'_>) -> Result<Option<Value>, String> {
        let own = host_session().and_then(|session| session.host(&self.reference));
        let host = own.as_ref().unwrap_or(&self.host);
        let call = HostCall {
            action,
            operator: &self.reference[host.language().len() + 1..],
            params: &self.params,
            task: &HostTask {
                role: Some(ROLE),
                ..HostTask::default()
            },
            handle: None,
            rows,
            state: None,
        };
        let answer = host.call(&call).map_err(|error| error.message)?;
        Ok(match action {
            HostAction::Describe => answer.operator.map(|operator| json!(operator.library)),
            _ => answer.result,
        })
    }
}

impl HostMetric for UserMetric {
    fn name(&self) -> &str {
        &self.name
    }

    fn objective(&self) -> MetricObjective {
        self.objective
    }

    fn score(&self, measured: &[f64], predicted: &[f64], width: usize) -> Result<f64, String> {
        let matrix = |values: &[f64]| NumericMatrix {
            rows: values.len() / width,
            cols: width,
            values: values.to_vec().into(),
        };
        let (measured, predicted) = (matrix(measured), matrix(predicted));
        let rows = HostRows {
            x: Some(&predicted),
            y: Some(&measured),
            ..HostRows::default()
        };
        let value = self.call(HostAction::Score, rows)?;
        let value = value.as_ref().and_then(Value::as_f64);
        value.ok_or_else(|| "your function gave no number".into())
    }
}

/// Write each metric that a recipe names as `python:lab.cost`, or as `lab.cost` for the language
/// of the caller, in its long form.
pub(crate) fn bind(pipeline: &mut Value, session: Option<&HostSession>) -> Result<(), String> {
    for place in ["/selection/metric", "/tuning/metric", "/refit/metric"] {
        pipeline
            .pointer_mut(place)
            .map_or(Ok(()), |metric| bind_one(metric, session))?;
    }
    if let Some(Value::Array(refits)) = pipeline.get_mut("refit") {
        let metrics = refits.iter_mut().filter_map(|one| one.get_mut("metric"));
        metrics
            .into_iter()
            .try_for_each(|metric| bind_one(metric, session))?;
    }
    pipeline
        .get_mut("dsl")
        .map_or(Ok(()), |dsl| bind_searches(dsl, session))
}

fn bind_searches(step: &mut Value, session: Option<&HostSession>) -> Result<(), String> {
    match step {
        Value::Array(steps) => steps
            .iter_mut()
            .try_for_each(|step| bind_searches(step, session)),
        Value::Object(fields) => fields.iter_mut().try_for_each(|(key, step)| {
            match step.get_mut("metric").filter(|_| key == "finetune_params") {
                Some(metric) => bind_one(metric, session),
                None => bind_searches(step, session),
            }
        }),
        _ => Ok(()),
    }
}

fn bind_one(metric: &mut Value, session: Option<&HostSession>) -> Result<(), String> {
    if let Value::String(text) = metric {
        // No metric of Core has such a name.
        if !text.contains(['.', ':', '#']) {
            return Ok(());
        }
        *metric = json!({"class": text});
    }
    let Some(Value::String(class)) = metric.get_mut("class") else {
        return Ok(());
    };
    let refused = || format!("the metric `{class}` needs the host of its language");
    let session = session.ok_or_else(refused)?;
    *class = session
        .reference(class)
        .ok_or_else(|| session.refusal(class))?;
    Ok(())
}

/// Find the metrics of a bound recipe in their hosts, before any fit.
pub(crate) fn keep(recipe: &DslTrainingRecipe) -> Result<(), String> {
    let Some(session) = host_session() else {
        return Ok(());
    };
    let mut found = Vec::new();
    for (metric, objective) in recipe.host_metrics().map_err(|e| e.to_string())? {
        let own = UserMetric::of(&metric, objective, &session)?;
        found.push(Arc::new(own));
    }
    session.keep_metrics(found);
    Ok(())
}

/// The metric of a question on results, in its host.
pub(crate) fn find(metric: &Value) -> Result<Arc<dyn HostMetric>, String> {
    let session = host_session();
    let mut bound = metric.clone();
    bind_one(&mut bound, session.as_deref())?;
    let found = serde_json::from_value::<DslHostMetric>(bound).map_err(|_| {
        format!(
            "{metric} is no metric of yours, which is a function or an object. Give the name of a \
             metric as the score"
        )
    })?;
    let session = session.ok_or("a metric of yours needs the host of its language")?;
    Ok(Arc::new(UserMetric::of(
        &found,
        MetricObjective::Minimize,
        &session,
    )?))
}

/// The metrics of the recipe that runs.
pub(crate) fn kept() -> Vec<Arc<dyn HostMetric>> {
    let metrics = host_session().map(|session| session.metrics());
    let metrics = metrics.into_iter().flatten();
    metrics
        .map(|metric| metric as Arc<dyn HostMetric>)
        .collect()
}

/// Give the metrics of the recipe that runs to its controllers.
pub(crate) fn register(controllers: &mut RuntimeControllerRegistry) -> dag_ml_core::Result<()> {
    let mut metrics = kept().into_iter();
    metrics.try_for_each(|metric| controllers.register_metric(metric))
}
