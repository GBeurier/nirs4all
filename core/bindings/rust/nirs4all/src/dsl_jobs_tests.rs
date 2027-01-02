//! `n_jobs`, `checkpoint` and the watcher of a run: they change no number.
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::runs::{watch, RunEvent, RunWatcher};
use dag_ml_results::store::{Partition, RunStore};

const ATTEMPT: &str = "an earlier attempt computed";

/// What a run computed, its models and its results, without its dates and the time that it took.
/// The notice of a run that goes on from its file is its only difference.
fn computed(run: &Run) -> (Value, Vec<RunStore>) {
    fn timeless(value: &mut Value) {
        match value {
            Value::Object(fields) => {
                let times = ["_ns", "_ms", "_at"];
                fields.retain(|name, _| !times.iter().any(|end| name.ends_with(end)));
                fields.values_mut().for_each(timeless);
            }
            Value::Array(items) => {
                items.retain(|item| !item.as_str().is_some_and(|text| text.contains(ATTEMPT)));
                items.iter_mut().for_each(timeless);
            }
            _ => {}
        }
    }
    let models = run.0.runs.iter().flat_map(|run| &run.models);
    let models = models.map(|model| {
        let package = model.package().ok().map(|package| &**package);
        json!([*model.config, model.outcome.as_deref(), package])
    });
    let mut models = models.collect::<Value>();
    timeless(&mut models);
    let stores = run.0.stores.iter().map(|store| {
        let mut store = RunStore::clone(store);
        (store.run.started, store.run.completed) = (None, None);
        store.run.timings = Default::default();
        store.run.notices.retain(|text| !text.contains(ATTEMPT));
        store.run.extra.values_mut().for_each(timeless);
        store.fits.iter_mut().for_each(|fit| fit.seconds = None);
        for search in &mut store.searches {
            search.optimizer.values_mut().for_each(timeless);
            search.trials.iter_mut().for_each(|one| one.seconds = None);
        }
        store
    });
    (models, stores.collect())
}

/// Run with the hosts of `toy`; `stop_at` stops the run after this number of tasks. The
/// answer has the number of tasks.
fn watched(toy: &Arc<Toy>, record: &Value, stop_at: usize) -> Watched {
    watched_run(toy, stop_at, "jobs", record)
}

type Watched = (Result<Run, crate::runs::RunError>, usize);

fn watched_run(toy: &Arc<Toy>, stop_at: usize, run_id: &str, record: &Value) -> Watched {
    let told = Arc::new(AtomicUsize::new(0));
    let (count, asked) = (Arc::clone(&told), Arc::clone(&told));
    let caller = std::thread::current().id();
    let watcher = RunWatcher {
        on_task: Arc::new(move |event: &RunEvent<'_>| {
            assert_eq!(std::thread::current().id(), caller);
            assert!(event.task.folds_done <= event.task.folds_total);
            count.fetch_add(1, Ordering::SeqCst);
        }),
        on_trial: Arc::new(|_| ()),
        stop: Arc::new(move || asked.load(Ordering::SeqCst) >= stop_at),
    };
    let run = || {
        watch(watcher, || {
            crate::test_results::run(record, "spectra", &library(), run_id)
        })
    };
    let answer = with_toys(&[toy], run);
    let workers = std::mem::take(&mut *toy.workers.lock().unwrap());
    for worker in workers {
        assert!(worker.models.lock().unwrap().is_empty());
    }
    (answer, told.load(Ordering::SeqCst))
}

fn record(dsl: &Value, data: &Value, extra: Value) -> Value {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let mut record = json!({"dataset": data, "pipeline": recipe, "keep_predictions": "all"});
    let fields = extra.as_object().unwrap().clone();
    record.as_object_mut().unwrap().extend(fields);
    record
}

/// Native, host and mixed recipes, with and without a random operator.
fn recipes() -> Vec<(&'static str, Value)> {
    let noise = "n4m:augmentation.noise.gaussian_noise";
    let copies =
        |class: &str| json!({"sample_augmentation": {"transformers": [class], "count": 2}});
    let alphas = json!({"class": RIDGE, "params": {"alpha": {"_or_": [0.1, 1.0, 10.0]}}});
    vec![
        ("native", json!([SCALE, alphas])),
        ("native random", json!([copies(noise), alphas])),
        (
            "host",
            json!([CENTER, {"_or_": [{"class": LINE}, {"class": "toy:lib.Noise"}]}]),
        ),
        (
            "mixed",
            json!([{"_or_": [SNV, CENTER]}, {"_or_": [ridge(), {"class": LINE}]}]),
        ),
        (
            "mixed random",
            json!([copies("toy:lib.Shift"), {"_or_": [ridge(), {"class": "toy:lib.Noise"}]}]),
        ),
        (
            "warm start",
            json!([CENTER, {"_grid_": {"slope": [0.1, 1.0]}, "model": LINE,
                "refit_params": {"slope": 3.0, "warm_start": true, "warm_start_fold": "fold1"}}]),
        ),
        (
            "stack",
            json!([
                {"branch": [[ridge()], [{"class": "toy:lib.Noise"}]]}, {"merge": "predictions"}, ridge(),
            ]),
        ),
        (
            "search",
            json!([CENTER, {"model": RIDGE, "finetune_params": {
            "n_trials": 3, "seed": 5, "model_params": {"alpha": [0.1, 1.0, 10.0]}}}]),
        ),
    ]
}

#[test]
fn the_workers_change_no_number() {
    let data = data();
    for (name, dsl) in recipes() {
        let plain = with_toys(&[&toy("toy")], || {
            crate::test_results::run(
                &record(&dsl, &data, json!({})),
                "spectra",
                &library(),
                "jobs",
            )
        });
        let plain = plain.unwrap_or_else(|error| panic!("{name}: {error}"));
        for jobs in [1, 4] {
            let toy = toy("toy");
            let record = record(&dsl, &data, json!({"n_jobs": jobs}));
            let (run, tasks) = watched(&toy, &record, usize::MAX);
            let run = run.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(computed(&run), computed(&plain), "{name}, {jobs} workers");
            assert!(tasks > 0);
        }
    }
}

/// A run that stops after any part of its tasks gives no result, and the next call with its
/// file gives the result of a run without a stop.
#[test]
fn a_stopped_run_goes_on_from_its_file() {
    let data = data();
    let folder = tempfile::tempdir().unwrap();
    for (name, dsl) in recipes() {
        let (plain, tasks) = watched(&toy("toy"), &record(&dsl, &data, json!({})), usize::MAX);
        let plain = plain.unwrap();
        for (jobs, stop_at) in [(1, 1), (1, tasks / 2), (3, tasks / 2), (1, tasks - 1)] {
            let file = folder.path().join(format!("{name}-{jobs}-{stop_at}.jsonl"));
            let record = record(&dsl, &data, json!({"checkpoint": file, "n_jobs": jobs}));
            let stopped = watched_run(&toy("toy"), stop_at, "before", &record)
                .0
                .unwrap_err();
            assert!(stopped.stopped, "{name}: {stopped}");
            assert!(
                stopped.message.contains(file.to_str().unwrap()),
                "{stopped}"
            );
            let toy = toy("toy");
            let (run, _) = watched(&toy, &record, usize::MAX);
            let run = run.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                computed(&run),
                computed(&plain),
                "{name}, stopped at {stop_at}"
            );
        }
    }
}

/// The finished folds are not computed again.
#[test]
fn a_finished_run_only_refits_from_its_file() {
    let (data, folder) = (data(), tempfile::tempdir().unwrap());
    let file = folder.path().join("run.jsonl");
    let dsl = json!([CENTER, {"class": LINE}]);
    let record = record(&dsl, &data, json!({"checkpoint": file}));
    let fits = |toy: &Arc<Toy>| {
        let run = watched(toy, &record, usize::MAX).0.unwrap();
        let notices = run.store().run.notices.join("\n");
        let taken = format!("{ATTEMPT} 3 folds of this run, read from the checkpoint");
        let told = notices.contains(&taken);
        (calls(toy, "fit").len(), told)
    };
    assert_eq!(fits(&toy("toy")), (8, false));
    assert_eq!(fits(&toy("toy")), (2, true));
}

#[test]
fn a_file_of_another_run_is_refused() {
    let (data, folder) = (data(), tempfile::tempdir().unwrap());
    let file = folder.path().join("run.jsonl");
    let dsl = |alpha: f64, seed: u64| {
        json!({"id": "one", "root_seed": seed, "pipeline": [
            CENTER, {"class": RIDGE, "params": {"alpha": alpha}}]})
    };
    let attempt = |dsl: Value, data: &Value, toy: &Arc<Toy>| {
        let record = record(&dsl, data, json!({"checkpoint": file}));
        watched(toy, &record, usize::MAX).0
    };
    attempt(dsl(1.0, 7), &data, &toy("toy")).unwrap();
    let mut other = data.clone();
    other["dataset"]["y"]["values"][0] = json!(1234.5);
    let newer = Arc::new(Toy {
        version: "1.5.0",
        ..Arc::into_inner(toy("toy")).unwrap()
    });
    let changed = Arc::new(Toy {
        code: "b2",
        ..Arc::into_inner(toy("toy")).unwrap()
    });
    for (dsl, data, toy, reason) in [
        (dsl(2.0, 7), &data, toy("toy"), "another recipe"),
        (dsl(1.0, 8), &data, toy("toy"), "random state 7, not 8"),
        (dsl(1.0, 7), &other, toy("toy"), "other data"),
        (dsl(1.0, 7), &data, newer, "`toy-lib` 1.4.0, not 1.5.0"),
        (dsl(1.0, 7), &data, changed, "a1, not b2"),
    ] {
        let error = attempt(dsl, data, &toy).unwrap_err();
        assert!(error.message.contains(reason), "{reason}: {error}");
        assert!(calls(&toy, "fit").is_empty());
    }
    // A refusal keeps the file.
    attempt(dsl(1.0, 7), &data, &toy("toy")).unwrap();
}

/// Each pair of a call with several has its own part of the file.
#[test]
fn several_runs_share_one_file() {
    let (data, folder) = (data(), tempfile::tempdir().unwrap());
    let file = folder.path().join("runs.jsonl");
    let recipe = |dsl: Value| json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let pipelines = json!([
        recipe(json!([CENTER, ridge()])),
        recipe(json!([{"class": LINE}]))
    ]);
    let runs = json!({"datasets": [{"dataset": data}], "pipelines": pipelines});
    let (plain, tasks) = watched(&toy("toy"), &runs, usize::MAX);
    let mut kept = runs.clone();
    kept["checkpoint"] = json!(file);
    kept["n_jobs"] = json!(2);
    // In the second recipe.
    let stopped = watched(&toy("toy"), &kept, tasks - 2).0.unwrap_err();
    assert!(
        stopped.stopped && stopped.message.contains("pipelines[1]"),
        "{stopped}"
    );
    let run = watched(&toy("toy"), &kept, usize::MAX).0.unwrap();
    assert_eq!(computed(&run), computed(&plain.unwrap()));

    let mut inside = runs.clone();
    inside["datasets"][0]["n_jobs"] = json!(2);
    let error = watched(&toy("toy"), &inside, usize::MAX).0.unwrap_err();
    assert!(error.message.contains("beside `datasets`"), "{error}");
}

/// The warnings, the received seeds and the lost test rows of the folds in the file.
#[test]
fn the_facts_beside_the_scores_come_from_the_file_too() {
    let folder = tempfile::tempdir().unwrap();
    let mut data = crate::run_store::tests::data();
    for row in 0..12 {
        for cell in 0..7 {
            let cell = &mut data["dataset"]["sources"][0]["array"]["values"][row][cell];
            *cell = json!(cell.as_f64().unwrap().abs() + 1.0);
        }
    }
    data["dataset"]["sources"][0]["array"]["values"][5][0] = json!(-1.0);
    let dsl = json!(["toy:lib.Root", {"_or_": [ridge(), {"class": "toy:lib.Noise"}]}]);
    let (plain, tasks) = watched(&toy("toy"), &record(&dsl, &data, json!({})), usize::MAX);
    let plain = plain.unwrap();
    let store = plain.store();
    let tested = store.evaluations.iter();
    let tested = tested.filter(|one| one.partition == Partition::Test);
    let lost = tested.map(|one| Vec::from_iter(one.unpredicted.iter().map(|(row, _)| *row)));
    let lost = lost.collect::<Vec<_>>();
    assert!(
        !lost.is_empty() && lost.iter().all(|rows| *rows == [5]),
        "{lost:?}"
    );
    let fits = store.run.random_state["fits"].as_array();
    assert!(!fits.unwrap().is_empty());
    for stop_at in [tasks / 2, tasks - 1] {
        let file = folder.path().join(format!("{stop_at}.jsonl"));
        let record = record(&dsl, &data, json!({"checkpoint": file, "n_jobs": 3}));
        let stopped = watched(&toy("toy"), &record, stop_at).0.unwrap_err();
        assert!(stopped.stopped, "{stopped}");
        let run = watched(&toy("toy"), &record, usize::MAX).0.unwrap();
        assert_eq!(computed(&run), computed(&plain), "stopped at {stop_at}");
    }
}

#[test]
fn a_wrong_number_of_workers_is_refused() {
    let dsl = json!([ridge()]);
    for jobs in [json!(0), json!(-2), json!("all"), json!(1.5)] {
        let record = record(&dsl, &data(), json!({"n_jobs": jobs}));
        let error = watched(&toy("toy"), &record, usize::MAX).0.unwrap_err();
        assert!(
            error.message.contains("-1 for one per processor"),
            "{error}"
        );
    }
    let record = record(&dsl, &data(), json!({"n_jobs": -1}));
    watched(&toy("toy"), &record, usize::MAX).0.unwrap();
}

/// The trials of `tuning` have their own file.
#[test]
fn a_stopped_search_goes_on_from_its_two_files() {
    let (data, folder) = (data(), tempfile::tempdir().unwrap());
    let recipe = json!({
        "schema": "dag-ml.pipeline-dsl.v1", "dsl": [CENTER, ridge()],
        "tuning": {"n_trials": 4, "seed": 3, "space": {"model.alpha": [0.1, 1.0, 5.0, 10.0]}},
    });
    let mut asked = json!({"dataset": data, "pipeline": recipe});
    let (plain, tasks) = watched(&toy("toy"), &asked, usize::MAX);
    let plain = plain.unwrap();
    asked["n_jobs"] = json!(2);
    asked["checkpoint"] = json!(folder.path().join("folds.jsonl"));
    let error = watched(&toy("toy"), &asked, usize::MAX).0.unwrap_err();
    assert!(
        error.message.contains("give `search_checkpoint`"),
        "{error}"
    );
    asked["search_checkpoint"] = json!(folder.path().join("trials.json"));
    for stop_at in [tasks / 2, tasks / 3] {
        let stopped = watched(&toy("toy"), &asked, stop_at).0.unwrap_err();
        assert!(stopped.stopped, "{stopped}");
    }
    let run = watched(&toy("toy"), &asked, usize::MAX).0.unwrap();
    assert_eq!(oof(&run), oof(&plain));
    assert!(!run.store().scores.is_empty());
    assert_eq!(run.store().scores, plain.store().scores);
}
