//! Reading of a run in the tests: its predictions as JSON lines, and its scores by their names.
use dag_ml_results::names::ScoreName;
use dag_ml_results::read::{Scans, Wanted};
use dag_ml_results::store::{Basis, ModelRole, Partition, Predictor, RunStore, Task};
use serde_json::{json, Value};
use std::ops::Deref;
use std::path::Path;

use crate::ask::ask;
use crate::request::Request;
use crate::run_output::RunOutput;
use crate::runs::RunError;
use crate::test_fixture::written;
use crate::trained::Trained;
use dag_ml_results::table::Answer;

/// The answer of a run, which reads as the model that predicts first.
#[derive(Clone, Debug)]
pub(crate) struct Run(pub RunOutput);

impl Deref for Run {
    type Target = Trained;

    fn deref(&self) -> &Trained {
        let mut models = self.0.runs.iter().flat_map(|run| &run.models);
        models.next().expect("a run with a model")
    }
}

impl Run {
    /// The results of a run of one recipe on one dataset.
    pub(crate) fn store(&self) -> &RunStore {
        let [store] = self.0.stores.as_slice() else {
            panic!("{} runs", self.0.stores.len());
        };
        store
    }

    /// [`lines`] whose fields have the values of `wanted`.
    pub(crate) fn lines(&self, wanted: Value) -> Vec<Value> {
        let wanted = wanted.as_object().expect("fields").clone();
        let all = self.0.stores.iter().flat_map(|store| lines(store));
        all.filter(|line| wanted.iter().all(|(name, value)| line[name] == *value))
            .collect()
    }

    /// The only one of [`Run::lines`].
    pub(crate) fn line(&self, wanted: Value) -> Value {
        let mut found = self.lines(wanted.clone());
        assert_eq!(found.len(), 1, "{wanted}: {found:#?}");
        found.remove(0)
    }

    /// A score, such as `cv.rmse`, of the model that the run chose, or of its only one.
    pub(crate) fn score(&self, name: &str) -> f64 {
        let store = self.store();
        let chosen = store.selection.as_ref().and_then(|own| own.chosen);
        let only = || {
            let mut models = store.models.iter();
            models.position(|model| model.role == ModelRole::Candidate)
        };
        let model = chosen.or_else(|| only().map(|at| at as u32));
        let found = score_of(store, model.expect("a model"), name);
        found.unwrap_or_else(|why| panic!("{name}: {why}"))
    }

    /// The answer to a question, as the languages ask it.
    pub(crate) fn ask(&self, select: Value, what: Value) -> Result<Answer, String> {
        let question = serde_json::from_value(json!({"select": select, "ask": what}));
        ask(&self.0.results(), &question.expect("a question"))
    }
}

/// A line for each fit, model, output and partition that has predictions. `fold` is the name of a
/// fold, `refit`, or `average` and `weighted_average` for the mean predictions of the folds;
/// `folds` puts the predictions of all the folds together, on `cv` and `validation`.
///
/// `sample_ids`, `places` (in the dataset), `measured`, `predicted` and `probabilities` have one
/// item for each row: a number, or a list when the output has several targets. Classes are names.
/// `measured` is null for a hidden value.
pub(crate) fn lines(store: &RunStore) -> Vec<Value> {
    let mut found = Vec::new();
    for one in &store.evaluations {
        found.extend(line(
            store,
            (one.model, one.output),
            one.partition,
            Some(one.predictor),
        ));
    }
    let mut wanted = Vec::new();
    for one in &store.evaluations {
        let own = (one.model, one.output);
        let joined = match one.partition {
            Partition::Cv | Partition::Validation => vec![None],
            Partition::Test => {
                vec![Some(Predictor::Average), Some(Predictor::WeightedAverage)]
            }
            _ => Vec::new(),
        };
        for predictor in joined {
            let key = (own, one.partition, predictor);
            if matches!(one.predictor, Predictor::Fold(_)) && !wanted.contains(&key) {
                wanted.push(key);
            }
        }
    }
    for (own, partition, predictor) in wanted {
        found.extend(line(store, own, partition, predictor));
    }
    found
}

fn line(
    store: &RunStore,
    (model, output): (u32, u32),
    partition: Partition,
    predictor: Option<Predictor>,
) -> Option<Value> {
    let wanted = Wanted {
        model,
        output,
        partition,
        predictor,
        scans: Scans::Apart,
    };
    let rows = store.rows(&wanted).ok()?;
    let of = &store.models[model as usize];
    let targets = &of.outputs[output as usize].targets;
    let classes = store.run.task == Task::Classification;
    let cell = |column: usize, value: f64| {
        let target = &store.samples.targets[targets[column] as usize];
        let names = target
            .classes
            .as_ref()
            .filter(|_| classes && !value.is_nan());
        let name = names.and_then(|names| names.get(value as usize));
        name.map_or_else(|| json!(value), |name| json!(name))
    };
    let one = |cells: Vec<Value>| match <[Value; 1]>::try_from(cells) {
        Ok([only]) => only,
        Err(cells) => cells.into(),
    };
    let width = targets.len();
    let measured = rows.measured.iter().enumerate().map(|(at, row)| {
        let seen = |column| {
            rows.mask
                .as_ref()
                .is_none_or(|mask| mask[at * width + column])
        };
        let cells = row.iter().enumerate();
        let cells = cells.map(|(column, value)| match seen(column) {
            true => cell(column, *value),
            false => Value::Null,
        });
        one(cells.collect())
    });
    let predicted = rows.predicted.iter().map(|row| {
        let cells = row.iter().enumerate();
        one(cells.map(|(column, value)| cell(column, *value)).collect())
    });
    let probabilities = rows.probabilities.as_ref().map(|soft| {
        let classes = soft.classes.iter().map(|class| cell(0, f64::from(*class)));
        let values = soft.values.iter().map(|row| json!(row));
        json!({"classes": Vec::from_iter(classes), "values": Vec::from_iter(values)})
    });
    Some(json!({
        "model": of.id, "name": of.name, "node": of.node, "variant": of.variant,
        "branch": of.branch, "group": of.group, "partition": partition.to_string(),
        "fold": predictor.map_or("folds", |own| store.predictor_name(own)),
        "sample_ids": rows.names, "places": rows.places,
        "measured": Vec::from_iter(measured), "predicted": Vec::from_iter(predicted),
        "probabilities": probabilities,
    }))
}

/// A score of a model of the run by its name, such as `cv.rmse`, or why it has none.
pub(crate) fn score_of(store: &RunStore, model: u32, name: &str) -> Result<f64, String> {
    let name = name.parse::<ScoreName>()?;
    let wanted = Wanted {
        model,
        partition: name.partition,
        ..Wanted::default()
    };
    let score = store.score(&wanted, name.basis, &name.metric, None, None);
    score.value.map_err(|why| why.0)
}

/// Numbers of a list, for a comparison.
pub(crate) fn numbers(value: &Value) -> Vec<f64> {
    serde_json::from_value(value.clone()).unwrap_or_else(|_| panic!("no numbers: {value}"))
}

/// [`crate::pipeline_workflow::run`] of the request that `record` writes, with an answer that the
/// tests read.
pub(crate) fn run(
    record: &Value,
    source: &str,
    library: &Path,
    run_id: &str,
) -> Result<Run, RunError> {
    let request = Request::of_json(written(record.clone()))?;
    crate::pipeline_workflow::run(&request, source, library, run_id).map(Run)
}

/// The score of the predictions of one of [`lines`], or why it has none.
pub(crate) fn line_score(store: &RunStore, line: &Value, metric: &str) -> Result<f64, String> {
    let models = &store.models;
    let model = models.iter().position(|model| line["model"] == *model.id);
    let fold = line["fold"].as_str().filter(|fold| *fold != "folds");
    let wanted = Wanted {
        model: model.expect("a model of the run") as u32,
        partition: line["partition"].as_str().expect("a partition").parse()?,
        predictor: fold.map(|fold| store.predictor(fold)).transpose()?,
        ..Wanted::default()
    };
    let score = store.score(&wanted, Basis::Pooled, &metric.into(), None, None);
    score.value.map_err(|why| why.0)
}
