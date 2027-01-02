//! The metrics of the user: a recipe names one where it ranks models, and its host computes it.
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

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
    /// The names of the classes of each target, by number. Empty for a target without them.
    class_names: Vec<Vec<String>>,
    /// The first error of the function.
    failure: OnceLock<String>,
    /// For a thread without a session.
    host: Arc<dyn Host>,
}

impl UserMetric {
    fn of(
        metric: &DslHostMetric,
        objective: MetricObjective,
        class_names: &[Vec<String>],
        session: &HostSession,
    ) -> Result<Self, String> {
        let refused = |error: String| format!("the metric `{}`: {error}", metric.class);
        let unknown = || refused(session.refusal(&metric.class));
        let own = Self {
            name: metric.name().into(),
            objective,
            params: metric.params.clone().into_iter().collect(),
            reference: metric.class.clone(),
            class_names: class_names.to_vec(),
            failure: OnceLock::new(),
            host: session.host(&metric.class).ok_or_else(unknown)?,
        };
        let described = own.call(HostAction::Describe, HostRows::default());
        described.map_err(refused)?.ok_or_else(unknown)?;
        Ok(own)
    }

    /// The first error of the function, in the words of its host.
    pub(crate) fn failure(&self) -> Option<&str> {
        self.failure.get().map(String::as_str)
    }

    /// The names of the classes of `width` targets, when every one has some. One target of several
    /// comes without its place, so it has names when those of all the targets are the same.
    fn names(&self, width: usize) -> Vec<&[String]> {
        let names = &self.class_names;
        let same = names.windows(2).all(|pair| pair[0] == pair[1]);
        let names: &[Vec<String>] = match names.len() {
            count if count == width => &names[..],
            0 => &[],
            _ if width == 1 && same => &names[..1],
            _ => &[],
        };
        match names.iter().any(Vec::is_empty) {
            true => Vec::new(),
            false => names.iter().map(Vec::as_slice).collect(),
        }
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
            class_names: self.names(width),
            ..HostRows::default()
        };
        let value = self.call(HostAction::Score, rows).and_then(|value| {
            let value = value.as_ref().and_then(Value::as_f64);
            value.ok_or_else(|| "your function gave no number".into())
        });
        value.inspect_err(|error| {
            self.failure.get_or_init(|| error.clone());
        })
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

/// Find the metrics of a bound recipe in their hosts, before any fit. `class_names` has a list for
/// each target of the dataset.
pub(crate) fn keep(recipe: &DslTrainingRecipe, class_names: &[Vec<String>]) -> Result<(), String> {
    let Some(session) = host_session() else {
        return Ok(());
    };
    let mut found = Vec::new();
    for (metric, objective) in recipe.host_metrics().map_err(|e| e.to_string())? {
        let own = UserMetric::of(&metric, objective, class_names, &session)?;
        found.push(Arc::new(own));
    }
    session.keep_metrics(found);
    Ok(())
}

/// The first error of a metric of the recipe that runs.
pub(crate) fn failure() -> Option<String> {
    let session = host_session()?;
    let metrics = session.metrics();
    let mut failures = metrics.iter().filter_map(|metric| metric.failure());
    failures.next().map(str::to_owned)
}

/// The metric of a question on results, in its host. `class_names` has a list for each target that
/// it scores.
pub(crate) fn find(metric: &Value, class_names: &[Vec<String>]) -> Result<Arc<UserMetric>, String> {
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
        class_names,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::host::{with_hosts, HostAnswer, HostError};
    use crate::open_results::OpenResults;
    use crate::run_store::labels;
    use dag_ml_results::store::Column;
    use dag_ml_results::table::{Answer, Table};

    /// `lab.names` gives the number of classes of the first target, and fails without their names.
    struct Lab;

    impl Host for Lab {
        fn language(&self) -> &str {
            "toy"
        }

        fn call(&self, call: &HostCall) -> Result<HostAnswer, HostError> {
            let answer = match (call.action, call.rows.class_names.first()) {
                (HostAction::Describe, _) => json!({"operator": {"roles": []}}),
                (_, Some(names)) => json!({"result": names.len()}),
                (_, None) => {
                    return Err(HostError {
                        message: "ValueError: no class has a name".into(),
                        refused: false,
                        pruned: false,
                    })
                }
            };
            Ok(serde_json::from_value(answer).unwrap())
        }
    }

    #[test]
    fn a_metric_of_the_user_reads_the_names_of_the_classes_and_tells_its_error() {
        let metric = json!({"class": "toy:lab.names"});
        let named = |names: &[&str]| names.iter().map(ToString::to_string).collect::<Vec<_>>();
        let (two, three) = (named(&["a", "b"]), named(&["a", "b", "c"]));
        with_hosts(vec![Arc::new(Lab)], || {
            let of = |names: &[Vec<String>]| find(&metric, names).unwrap();
            let both = of(&[three.clone(), two.clone()]);
            assert_eq!(both.score(&[0.0, 1.0], &[0.0, 1.0], 2), Ok(3.0));
            assert_eq!(both.failure(), None);
            assert_eq!(
                of(std::slice::from_ref(&two)).score(&[1.0], &[1.0], 1),
                Ok(2.0)
            );
            assert_eq!(
                of(&[two.clone(), two.clone()]).score(&[1.0], &[1.0], 1),
                Ok(2.0)
            );
            // One of two targets with other classes, and a target without classes.
            for other in [both, of(&[Vec::new()]), of(&[])] {
                let error = other.score(&[1.0], &[1.0], 1).unwrap_err();
                assert_eq!(error, "ValueError: no class has a name");
                assert_eq!(other.failure(), Some(&*error));
            }
        });
    }

    #[test]
    fn the_error_of_a_metric_is_the_answer_of_score() {
        let text = |cells: [&str; 2]| labels(cells.map(|cell| Some(cell.to_string())).into_iter());
        let score = |predicted: Column, measured: Column| {
            let names = Column::Text(text(["s1", "s2"]).unwrap());
            let columns = [
                ("sample_ids", names),
                ("predicted", predicted),
                ("measured", measured),
            ];
            let table = Table {
                name: "predictions".into(),
                columns: columns.map(|(name, cells)| (name.into(), cells)).into(),
                rows: 2,
                notes: Vec::new(),
            };
            let answer = Answer {
                record: json!({}),
                tables: vec![table],
                ..Answer::default()
            };
            let results = OpenResults::of_predictions(crate::given_results::of_frame(&answer)?);
            let question = json!({"ask": {"what": "score", "metric": "toy:lab.names"}});
            results.ask(&serde_json::from_value(question).unwrap())
        };
        with_hosts(vec![Arc::new(Lab)], || {
            let classes = || Column::Text(text(["soft", "hard"]).unwrap());
            assert_eq!(score(classes(), classes()).unwrap().record["value"], 2.0);
            let numbers = || Column::Number([1.0, 2.0].as_slice().into());
            let error = score(numbers(), numbers()).unwrap_err();
            assert!(
                error.ends_with("ValueError: no class has a name"),
                "{error}"
            );
        });
    }
}
