//! `tuning` in a DSL recipe. Each trial is compared with a plain run of the same
//! pipeline with fixed parameters, which knows nothing of the search.
use super::*;
use std::sync::{Arc, Mutex};

const LDA: &str = "n4m:models.classification.pls_lda";
const LOGISTIC: &str = "n4m:models.classification.pls_logistic";

fn space(alpha: Value, components: Value) -> Value {
    json!({"model.alpha": alpha, "model.n_components": components})
}

fn tuned(dsl: &Value, tuning: &Value, data: &Value, extra: &Value) -> Result<Value, String> {
    let mut pipeline = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl, "tuning": tuning});
    pipeline["tuning"]["engine"] = json!("n4m");
    let mut record = json!({"dataset": data, "pipeline": pipeline});
    for (key, value) in extra.as_object().unwrap() {
        record[key] = value.clone();
    }
    Ok(crate::pipeline_workflow::run(
        &record,
        "spectra",
        &library(),
        "search-test",
    )?)
}

/// A scaler or none, then a ridge or a PLS.
fn models() -> Value {
    json!([
        {"_or_": [null, {"class": SCALE}]},
        {"model": {"_or_": [{"class": RIDGE, "params": {"scale_x": false}}, {"class": PLS}]}},
    ])
}

fn trials(record: &Value) -> &Vec<Value> {
    record["training_outcome"]["variant_records"]
        .as_array()
        .unwrap()
}

fn summary(record: &Value) -> &Value {
    &record["training_outcome"]["diagnostics"]["tuning"]
}

/// The class and the value of the searched parameters of the model of a trial.
fn model_of(trial: &Value) -> (&str, Value) {
    let model = trial["choices"].as_array().unwrap().last().unwrap();
    let mut params = model["params"].clone();
    params
        .as_object_mut()
        .unwrap()
        .retain(|name, _| ["alpha", "n_components"].contains(&name.as_str()));
    (model["operator"].as_str().unwrap(), params)
}

/// The score of rows (truth, prediction).
type Score = fn(&[(f64, f64)]) -> f64;

/// The mean over the folds of `score`, from the out-of-fold rows of one run.
fn fold_mean(record: &Value, data: &Value, score: Score) -> f64 {
    let rows = oof(record).swap_remove(0);
    let ids = data["dataset"]["sample_ids"].as_array().unwrap();
    let truth = &data["dataset"]["y"]["values"];
    let folds = folds(record).into_values().map(|held| {
        let of = |id: &String| ids.iter().position(|one| one == id).unwrap();
        let held = held.iter();
        let held = held.map(|id| (truth[of(id)].as_f64().unwrap(), rows[id][0]));
        score(&held.collect::<Vec<_>>())
    });
    let folds = folds.collect::<Vec<_>>();
    folds.iter().sum::<f64>() / folds.len() as f64
}

/// The held-out rows of each fold of a run.
fn folds(record: &Value) -> BTreeMap<String, Vec<String>> {
    let set = &record["training_outcome"]["effective_plan"]["fold_set"]["folds"];
    let folds = set.as_array().unwrap().iter().map(|fold| {
        (
            fold["fold_id"].as_str().unwrap().to_string(),
            serde_json::from_value(fold["validation_sample_ids"].clone()).unwrap(),
        )
    });
    folds.collect()
}

fn rmse(rows: &[(f64, f64)]) -> f64 {
    let squares = rows.iter().map(|(truth, value)| (truth - value).powi(2));
    (squares.sum::<f64>() / rows.len() as f64).sqrt()
}

fn balanced_accuracy(rows: &[(f64, f64)]) -> f64 {
    let mut classes = BTreeMap::<i64, (f64, f64)>::new();
    for (truth, label) in rows {
        let class = classes.entry(*truth as i64).or_default();
        class.0 += f64::from(truth == label);
        class.1 += 1.0;
    }
    classes
        .values()
        .map(|(right, all)| right / all)
        .sum::<f64>()
        / classes.len() as f64
}

/// `fixed` writes the pipeline of one trial by hand. Every trial must have the
/// score of that pipeline alone, and the winner its predictions.
fn check(record: &Value, data: &Value, maximize: bool, fixed: &dyn Fn(&Value) -> Value) {
    let score: Score = if maximize { balanced_accuracy } else { rmse };
    let mut runs = BTreeMap::<String, Value>::new();
    let mut best: Option<(usize, f64, String)> = None;
    for (index, trial) in trials(record).iter().enumerate() {
        let pipeline = fixed(trial).to_string();
        let alone = runs
            .entry(pipeline.clone())
            .or_insert_with(|| run(fixed(trial), data).unwrap());
        let expected = fold_mean(alone, data, score);
        assert_eq!(trial["status"], "scored");
        let found = trial["score"].as_f64().unwrap();
        assert!(
            (found - expected).abs() < 1e-12,
            "{index}: {found} {expected}"
        );
        let better = |other: f64| {
            if maximize {
                found > other
            } else {
                found < other
            }
        };
        if best.as_ref().is_none_or(|(_, other, _)| better(*other)) {
            best = Some((index, found, pipeline));
        }
    }
    let (index, value, pipeline) = best.unwrap();
    let alone = &runs[&pipeline];
    assert_eq!(summary(record)["best_trial"], json!(index));
    assert_eq!(summary(record)["best_value"], json!(value));
    assert_eq!(predict(record), predict(alone));
    assert_eq!(oof(record), oof(alone));
}

#[test]
fn whole_numbers_in_a_search_have_one_fingerprint() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let run = |alpha: Value| {
        let tuning = json!({"sampler": "grid",
            "space": space(json!([0.125, alpha]), json!({"type": "int", "low": 1, "high": 2}))});
        tuned(&models(), &tuning, &data(), &json!({})).unwrap()
    };
    let (a, b) = (run(json!(8)), run(json!(8.0)));
    for field in [
        "training_request_fingerprint",
        "effective_plan_fingerprint",
        "selected_variant_fingerprint",
    ] {
        assert_eq!(
            a["training_outcome"][field], b["training_outcome"][field],
            "{field}"
        );
    }
}

#[test]
fn a_search_over_structures_equals_each_pipeline_alone() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let tuning = json!({"sampler": "random", "seed": 3, "n_trials": 16,
        "space": space(json!([0.125, 8]), json!({"type": "int", "low": 1, "high": 2}))});
    let record = tuned(&models(), &tuning, &data, &json!({})).unwrap();
    let seen = std::cell::RefCell::new(BTreeSet::new());
    check(&record, &data, false, &|trial| {
        let (class, mut params) = model_of(trial);
        // Core writes the searched parameters only, each in its Methods type.
        assert_eq!(params.as_object().unwrap().len(), 1);
        if class == RIDGE {
            assert!(params["alpha"].is_f64(), "{params}");
            params["scale_x"] = json!(false);
        } else {
            assert!(params["n_components"].is_i64(), "{params}");
        }
        let scaled = trial["choices"].as_array().unwrap().len() == 2;
        seen.borrow_mut().insert((class.to_string(), scaled));
        let model = json!({"model": {"class": class, "params": params}});
        if scaled {
            json!([{"class": SCALE}, model])
        } else {
            json!([model])
        }
    });
    assert_eq!(seen.borrow().len(), 4);

    // The seed gives the trials again.
    let again = tuned(&models(), &tuning, &data, &json!({})).unwrap();
    let outcome = |record: &Value| record["training_outcome"]["outcome_fingerprint"].clone();
    assert_eq!(outcome(&again), outcome(&record));
}

#[test]
fn a_grid_tunes_the_named_branches_and_the_last_model_together() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = |name, alpha| json!({"name": name, "model": {"class": RIDGE, "params": {"scale_x": false, "alpha": alpha}}});
    let stack = |a, last| {
        json!([
            {"branch": {
                "near": [{"class": SCALE}, ridge("a", a)],
                "far": [{"name": "scatter", "class": SNV}, ridge("b", 1.)]
            }},
            {"merge": "predictions"}, ridge("last", last)
        ])
    };
    let search = json!({"sampler": "grid", "metric": "rmse", "space": {
        "a.alpha": [0.1, 30.0], "b.alpha": [1.0], "last.alpha": [0.5, 20.0]
    }});
    let mut data = data();
    let ids = ["fold0", "fold1", "fold2"];
    data["fold_ids"] = json!(ids.repeat(4));
    let record = tuned(&stack(1., 1.), &search, &data, &json!({})).unwrap();
    // With Case and Stack from conformance/tools/derive_stack_scenarios.py on data():
    // stack = Stack([make_pipeline(StandardScaler(), Ridge(a)), make_pipeline(Snv(), Ridge(1))], Ridge(last))
    // mean([root_mean_squared_error(y[v], case.output(stack, t, x[v], case.halves)) for t,v in case.declared()])
    let expected = [
        (0.1, 0.5, 0.32162131182002873),
        (0.1, 20., 0.6099405805685981),
        (30., 0.5, 0.5680425199477696),
        (30., 20., 0.9818389801152364),
    ];
    assert_eq!(trials(&record).len(), expected.len());
    assert_eq!(folds(&record).len(), 3);
    for (a, last, score) in expected {
        let trial = trials(&record)
            .iter()
            .find(|t| t["params"]["a.alpha"] == a && t["params"]["last.alpha"] == last)
            .unwrap();
        assert_eq!(trial["params"]["b.alpha"], 1.0);
        let found = trial["score"].as_f64().unwrap();
        assert!(
            (found - score).abs() < 1e-10,
            "{a}, {last}: {found} vs {score}"
        );

        let plain = run(stack(a, last), &data).unwrap();
        let rows = plain["results"]["predictions"].as_array().unwrap();
        let errors = ids.map(|fold| {
            let held = rows.iter().filter(|r| {
                r["model_name"] == "last" && r["partition"] == "val" && r["fold_id"] == fold
            });
            let scores = held
                .map(|r| r["val_score"].as_f64().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(
                scores.len(),
                1,
                "{fold}: {:?}",
                rows.iter()
                    .map(|r| (&r["model_name"], &r["fold_id"], &r["partition"]))
                    .collect::<Vec<_>>()
            );
            scores[0]
        });
        assert!((found - errors.iter().sum::<f64>() / 3.).abs() < 1e-12);
    }
}

/// A step that is written once runs on each view, and each view takes the value of the trial.
#[test]
fn a_searched_value_reaches_each_copy_of_a_named_step() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let smooth = |window| {
        json!({"name": "smooth", "class": SAVGOL,
            "params": {"window_length": window, "polyorder": 1, "deriv": 0}})
    };
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
    let views =
        json!({"feature_augmentation": [{"class": SNV}, {"class": SCALE}], "action": "add"});
    let recipe = |window| json!([views, smooth(window), ridge]);
    let search =
        json!({"sampler": "grid", "metric": "rmse", "space": {"smooth.window_length": [3, 5]}});
    let data = data();
    let record = tuned(&recipe(3), &search, &data, &json!({})).unwrap();
    assert_eq!(trials(&record).len(), 2);
    let mut scores = Vec::new();
    for trial in trials(&record) {
        let window = trial["params"]["smooth.window_length"].clone();
        let plain = run(recipe(window.as_i64().unwrap()), &data).unwrap();
        let score = trial["score"].as_f64().unwrap();
        assert!((score - fold_mean(&plain, &data, rmse)).abs() < 1e-12);
        scores.push((score, plain));
    }
    assert!((scores[0].0 - scores[1].0).abs() > 1e-6);
    // The final fit has the value of the winner in each copy too.
    let (_, best) = scores.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    assert_eq!(oof(&record), oof(best));
    let twice = json!([smooth(3), smooth(5), ridge]);
    let error = tuned(&twice, &search, &data, &json!({})).unwrap_err();
    assert!(
        error.contains("two steps have the name in `smooth.window_length`"),
        "{error}"
    );
}

/// The search has the graph of the recipe, not the request itself: steps whose
/// rows depend on the fold must see the rows of the plain run.
#[test]
fn a_search_keeps_the_rows_of_an_augmentation_a_tag_and_a_branch() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let tuning = json!({"n_trials": 5, "space": {"model.alpha": {"type": "float", "low": 0.01, "high": 10, "log": true}}});
    let noise = |params: Value| {
        json!({"id": "c", "steps": [
            {"kind": "augmentation", "id": "noise", "operator": "n4m:augmentation.noise.gaussian_noise",
             "params": {"sigma": 0.05, "seed": 42},
             "shape": {"augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"}}},
            {"kind": "model", "id": "ridge", "operator": RIDGE, "params": params},
        ]})
    };
    let branch = |params: Value| {
        json!([
            {"branch": {"raw": [{"class": SCALE}], "scatter": [{"class": SNV}, {"class": SCALE}]}},
            {"merge": "features"},
            {"model": {"class": RIDGE, "params": params}},
        ])
    };
    let routed = |params: Value| {
        let mut steps = by_filter(leverage(), json!([{"class": SNV}]), json!([{"class": MSC}]));
        steps[2]["model"]["params"] = params;
        steps
    };
    // Each group of the metadata column has its own chain.
    let sites = |params: Value| {
        json!([
            {"branch": {"by_metadata": "site", "steps": [{"class": SCALE}]}},
            {"merge": "features"},
            {"model": {"class": RIDGE, "params": params}},
        ])
    };
    data["dataset"]["metadata"] =
        json!({"site": (0..12).map(|i| ["A", "B"][i % 2]).collect::<Vec<_>>()});
    // Without centring, the scale of the target changes the model.
    let on_target = |mut params: Value| {
        for name in ["center_x", "scale_x", "center_y"] {
            params[name] = json!(false);
        }
        json!([
            {"y_processing": {"class": SCALE}},
            {"model": {"class": RIDGE, "params": params}},
        ])
    };
    let recipes: [&dyn Fn(Value) -> Value; 5] = [&noise, &branch, &routed, &sites, &on_target];
    for recipe in recipes {
        let record = tuned(&recipe(json!({})), &tuning, &data, &json!({})).unwrap();
        check(&record, &data, false, &|trial| recipe(model_of(trial).1));
    }
}

#[test]
fn a_classifier_search_equals_each_classifier_alone() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    data["dataset"]["task_type"] = json!("classification");
    data["dataset"]["target_names"] = json!(["class"]);
    data["dataset"]["y"] =
        json!({"dtype": "int64", "shape": [12], "values": [0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0]});
    data["fold_ids"] = json!((0..12).map(|i| format!("f{}", i / 4)).collect::<Vec<_>>());
    let dsl = json!([
        {"_or_": [null, {"class": SNV}]},
        {"model": {"_or_": [{"class": LDA}, {"class": LOGISTIC}]}},
    ]);
    let tuning =
        json!({"sampler": "random", "n_trials": 10, "space": {"model.n_components": [1, 2, 3]}});
    let record = tuned(&dsl, &tuning, &data, &json!({})).unwrap();
    assert_eq!(summary(&record)["metric"], "balanced_accuracy");
    check(&record, &data, true, &|trial| {
        let (class, params) = model_of(trial);
        let model = json!({"model": {"class": class, "params": params}});
        match trial["choices"].as_array().unwrap().len() {
            2 => json!([{"class": SNV}, model]),
            _ => json!([model]),
        }
    });
    let scores = trials(&record)
        .iter()
        .map(|trial| trial["score"].to_string());
    assert!(scores.collect::<BTreeSet<_>>().len() > 1);
}

/// The standard deviation of the errors, which no run stores without being asked.
fn sep(rows: &[(f64, f64)]) -> f64 {
    let count = rows.len() as f64;
    let errors = rows.iter().map(|(truth, value)| value - truth);
    let mean = errors.clone().sum::<f64>() / count;
    let squares = errors.map(|error| (error - mean).powi(2));
    (squares.sum::<f64>() / count).sqrt()
}

#[test]
fn a_search_ranks_by_any_metric_of_the_catalogue() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let dsl = json!([{"class": SCALE}, {"model": {"class": RIDGE}}]);
    let tuning = json!({"sampler": "grid", "metric": "sep", "n_trials": 3,
        "space": {"model.alpha": [0.1, 10.0, 1000.0]}});
    let record = tuned(&dsl, &tuning, &data, &json!({})).unwrap();
    assert_eq!(summary(&record)["metric"], "sep");
    let scores = trials(&record)
        .iter()
        .map(|trial| trial["score"].as_f64().unwrap());
    let least = scores.fold(f64::INFINITY, f64::min);
    assert_eq!(summary(&record)["best_value"], json!(least));
    assert!((fold_mean(&record, &data, sep) - least).abs() < 1e-12);

    let search = json!({"n_trials": 3, "sampler": "grid", "metric": "sep",
        "model_params": {"alpha": [0.1, 10.0, 1000.0]}});
    let record = finetuned(dsl, search, &data).unwrap();
    let told = &record["results"]["manifest"]["run"]["searches"];
    let mut told = told.as_array().unwrap().iter();
    assert!(told.all(|one| one["metric"] == "sep" && one["score"].is_number()));
}

#[test]
fn a_failed_trial_is_named_and_never_wins() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let search = |low: u32| {
        let range = json!({"type": "int", "low": low, "high": 9});
        let tuning =
            json!({"sampler": "random", "n_trials": 12, "space": {"model.n_components": range}});
        tuned(
            &json!([{"model": {"class": PLS}}]),
            &tuning,
            &data,
            &json!({}),
        )
    };
    let record = search(5).unwrap();
    let count = |status: &str| {
        let trials = trials(&record).iter();
        trials.filter(|trial| trial["status"] == status).count()
    };
    let failed = count("failed");
    assert!(failed > 0 && count("scored") == 12 - failed);
    for trial in trials(&record) {
        // Seven bands: eight components cannot be fitted.
        let possible = model_of(trial).1["n_components"].as_i64().unwrap() < 8;
        assert_eq!(trial["status"] == "scored", possible);
        assert_eq!(trial["score"].is_number(), possible);
    }
    let warning = &warnings(&record)[0];
    assert!(
        warning.starts_with(&format!("{failed} of 12 trials failed")),
        "{warning}"
    );
    assert_eq!(summary(&record)["n_failed"], json!(failed));
    let error = search(8).unwrap_err();
    assert!(
        error.contains("trial 0") && error.contains("got "),
        "{error}"
    );
}

/// The folds are the resource of Hyperband: more trials change none of the first ones.
#[test]
fn hyperband_stops_a_trial_by_its_folds_whatever_the_number_of_trials() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let search = |count: u32| {
        let alpha = json!({"type": "float", "low": 0.001, "high": 1e4, "log": true});
        let tuning = json!({"sampler": "random", "pruner": "hyperband", "seed": 3,
            "n_trials": count, "space": {"model.alpha": alpha}});
        let steps = json!([{"model": {"class": RIDGE}}]);
        let record = tuned(&steps, &tuning, &data, &json!({})).unwrap();
        let trials = trials(&record).iter().map(|trial| trial["status"].clone());
        trials.collect::<Vec<_>>()
    };
    let (few, many) = (search(12), search(40));
    assert_eq!(few[..], many[..12]);
    assert!(few.contains(&json!("pruned")) && few.contains(&json!("scored")));
}

#[test]
fn test_rows_change_no_trial() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut rows = data();
    for i in [4, 9] {
        rows["dataset"]["partitions"]["values"][i] = json!("test");
        rows["fold_ids"][i] = Value::Null;
    }
    let tuning = json!({"n_trials": 12, "pruner": "median",
        "space": space(json!([0.125, 8]), json!([1, 2, 3]))});
    let first = tuned(&models(), &tuning, &rows, &json!({})).unwrap();
    rows["dataset"]["sources"][0]["array"]["values"][4] =
        json!([1e6, -1e6, 3.0, 9.0, 1e5, 2.0, 0.0]);
    rows["dataset"]["y"]["values"][9] = json!(-1e7);
    let second = tuned(&models(), &tuning, &rows, &json!({})).unwrap();
    let told = |record: &Value| {
        let trials = trials(record).iter();
        trials
            .map(|trial| {
                (
                    trial["choices"].clone(),
                    trial["status"].clone(),
                    trial["score"].clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(told(&first), told(&second));
    assert_eq!(summary(&first), summary(&second));
    assert_eq!(predict(&first), predict(&second));
}

#[test]
fn a_retrain_searches_again_on_its_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let tuning = json!({"sampler": "random", "seed": 5, "n_trials": 10,
        "space": space(json!([0.125, 8]), json!([1, 2, 3]))});
    let record = tuned(&models(), &tuning, &data, &json!({})).unwrap();
    let mut rows = data.clone();
    for i in 0..12 {
        let row = values(&data, i);
        rows["dataset"]["y"]["values"][i] = json!(row[1] * row[3] - 3.0 * row[5]);
    }
    let retrained = crate::pipeline_workflow::run(
        &json!({"dataset": rows, "pipeline": record["config"]["pipeline"]}),
        "spectra",
        &library(),
        "search-retrain",
    )
    .unwrap();
    let fresh = tuned(&models(), &tuning, &rows, &json!({})).unwrap();
    assert_eq!(summary(&retrained), summary(&fresh));
    assert_ne!(
        summary(&retrained)["best_value"],
        summary(&record)["best_value"]
    );
    assert_eq!(predict(&retrained), predict(&fresh));

    let mut forged = record;
    forged["config"]["pipeline"]["tuning"]["seed"] = json!(6);
    assert!(validate_pipeline(&forged).unwrap_err().contains("signed"));
}

#[test]
fn one_fold_that_chose_the_winner_gives_no_independent_score() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = no_labels(data());
    let holdout = |record: &Value| record["training_outcome"]["holdout"].clone();
    let split = json!({"class": "n4m:splitters.kennard_stone", "test_size": 0.25});
    let split = json!({"id": "split:rows", "params": split, "refit_scope": "holdout_train"});
    let dsl = json!({"split_invocation": split, "pipeline": [{"model": {"class": RIDGE}}]});
    let tuning = json!({"n_trials": 3, "space": {"model.alpha": [0.125, 8]}});
    let record = tuned(&dsl, &tuning, &data, &json!({})).unwrap();
    let plain = run(dsl, &data).unwrap();
    assert_eq!(holdout(&record)["independent_test"], false);
    assert_eq!(holdout(&plain)["independent_test"], true);
}

#[test]
fn a_space_that_the_models_cannot_take_is_refused() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    for (space, words) in [
        (json!({"model.n_components": [1.5]}), "has the type `int`"),
        (
            json!({"model.n_components": {"type": "float", "low": 1, "high": 3}}),
            "has the type `int`",
        ),
        (json!({"model.solver": [1]}), "has the type `enum`"),
        (json!({"model.native_target_index": [0]}), "written by Core"),
        (
            json!({"model.gamma": [1]}),
            "no model of the recipe has this parameter",
        ),
        (
            json!({"scale.ddof": [0, 1]}),
            "no step of the recipe has this name",
        ),
    ] {
        let tuning = json!({"n_trials": 2, "space": space});
        let error = tuned(&models(), &tuning, &data, &json!({})).unwrap_err();
        assert!(error.contains(words), "expected `{words}` in: {error}");
    }
}

/// The recipe with this search in its last step, the model.
fn finetuned(mut dsl: Value, search: Value, data: &Value) -> Result<Value, String> {
    let model = dsl.as_array_mut().unwrap().last_mut().unwrap();
    model["finetune_params"] = search;
    run(dsl, data)
}

fn searches(record: &Value) -> &Vec<Value> {
    record["training_outcome"]["fold_searches"]
        .as_array()
        .unwrap()
}

/// `data` where the rows `held` left the training rows.
fn without(data: &Value, held: &[String]) -> Value {
    let mut data = data.clone();
    for i in 0..12 {
        let id = data["dataset"]["sample_ids"][i].as_str().unwrap();
        if held.iter().any(|one| one == id) {
            data["dataset"]["partitions"]["values"][i] = json!("test");
            data["fold_ids"][i] = Value::Null;
        }
    }
    data
}

/// Each search against the Methods optimiser called here, whose trials are plain
/// runs on data where the rows outside the scope are not training rows. The first
/// fold and the final model are compared.
#[test]
fn each_fold_searches_as_the_methods_optimiser_on_its_own_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let splitter =
        json!({"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}}});
    // More trials than the start of TPE, so that a score changes the next draw.
    for (split, n_trials) in [(None, 13), (Some(splitter), 4)] {
        let mut data = data();
        // Without this part, the smallest alpha wins everywhere.
        for i in 0..12 {
            let y = &mut data["dataset"]["y"]["values"][i];
            *y = json!(y.as_f64().unwrap() + [-0.5, 0.5, 0.0, 0.5][i % 4]);
        }
        if split.is_some() {
            data["fold_ids"] = json!(vec![Value::Null; 12]);
        }
        let fixed = |alpha: Option<f64>| {
            let mut params = json!({"scale_x": false});
            if let Some(alpha) = alpha {
                params["alpha"] = json!(alpha);
            }
            let steps = [
                json!({"class": SCALE}),
                json!({"model": {"class": RIDGE, "params": params}}),
            ];
            Value::from_iter(split.iter().cloned().chain(steps))
        };
        let search = json!({"engine": "n4m", "seed": 7, "n_trials": n_trials,
            "model_params": {"alpha": {"type": "float", "low": 0.001, "high": 10, "log": true}}});
        let record = finetuned(fixed(None), search.clone(), &data).unwrap();
        let outer = folds(&record);
        let scopes = outer.iter().map(|(fold, held)| (json!(fold), held.clone()));
        let scopes = scopes
            .chain([(Value::Null, Vec::new())])
            .collect::<Vec<_>>();
        assert_eq!(searches(&record).len(), scopes.len());

        let mut space = n4m::SearchSpace::new().unwrap();
        space
            .add_float("model.alpha", 0.001, 10.0, 0.0, true)
            .unwrap();
        let winners = searches(&record)
            .iter()
            .map(|one| one["params"].to_string());
        assert!(winners.collect::<BTreeSet<_>>().len() > 1);
        for (found, (fold, held)) in searches(&record).iter().zip(scopes).step_by(3) {
            let rows = without(&data, &held);
            let options = n4m::OptimizerOptions {
                sampler: n4m::Sampler::Tpe,
                seed: 7,
                ..Default::default()
            };
            let context = n4m::Context::new().unwrap();
            let optimizer = n4m::Optimizer::new(&context, &space, &options).unwrap();
            let mut best = (f64::INFINITY, 0.0);
            for trial in found["trials"].as_array().unwrap() {
                let asked = optimizer.ask().unwrap();
                let (id, alpha) = (asked.id().unwrap(), asked.float("model.alpha").unwrap());
                assert_eq!(model_of(trial).1, json!({"alpha": alpha}));
                let score = fold_mean(&run(fixed(Some(alpha)), &rows).unwrap(), &rows, rmse);
                assert!((trial["score"].as_f64().unwrap() - score).abs() < 1e-12);
                optimizer.tell(id, score).unwrap();
                if score < best.0 {
                    best = (score, alpha);
                }
            }
            assert_eq!(found["trials"].as_array().unwrap().len(), n_trials);
            assert_eq!(found["fold_id"], fold);
            assert_eq!(found["params"], json!({"alpha": best.1}));

            // The fold and the final model are those of a plain run with the winner.
            let alone = run(fixed(Some(best.1)), &data).unwrap();
            if fold.is_null() {
                assert_eq!(predict(&record), predict(&alone));
            }
            for id in held {
                assert_eq!(oof(&record)[0][&id], oof(&alone)[0][&id]);
            }
        }

        let again = finetuned(fixed(None), search, &data).unwrap();
        let outcome = |record: &Value| record["training_outcome"]["outcome_fingerprint"].clone();
        assert_eq!(outcome(&again), outcome(&record));
    }
}

/// Each fit of a searched model against a plain run whose training rows are those of this fit.
/// The searches of its final model use the folds of the recipe on these rows.
#[test]
fn a_model_below_other_models_searches_on_the_rows_of_each_fit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let splitter =
        json!({"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}}});
    let mut data = data();
    for i in 0..12 {
        let y = &mut data["dataset"]["y"]["values"][i];
        *y = json!(y.as_f64().unwrap() + [-0.5, 0.5, 0.0, 0.5][i % 4]);
    }
    data["dataset"]["metadata"] =
        json!({"site": (0..12).map(|i| ["A", "B"][i / 6]).collect::<Vec<_>>()});
    let declared = data.clone();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let scale = json!({"class": SCALE});
    let alphas = [0.01, 0.3, 3.0, 30.0];
    let model = json!({"model": {"class": RIDGE, "params": {"scale_x": false}},
        "finetune_params": {"engine": "n4m", "n_trials": 4, "sampler": "grid",
            "model_params": {"alpha": alphas}}});
    let pls = json!({"model": {"class": PLS, "params": {"n_components": 2}}});
    let last = json!({"model": {"class": RIDGE, "params": {"alpha": 0.1}}});
    let alone = json!([splitter, scale, model]);
    // The parameters, and the scores of the trials.
    let found = |search: &Value| {
        let trials = search["trials"].as_array().unwrap().iter();
        let scores = trials.map(|trial| trial["score"].as_f64().unwrap());
        (search["params"].clone(), scores.collect::<Vec<_>>())
    };
    // Each value of the grid without a search, on data where only the rows of a fit train.
    let on = |held: &[String]| {
        let rows = without(&data, held);
        let scores = alphas.map(|alpha| {
            let mut fixed = model.clone();
            fixed.as_object_mut().unwrap().remove("finetune_params");
            fixed["model"]["params"]["alpha"] = json!(alpha);
            let record = run(json!([splitter, scale, fixed]), &rows).unwrap();
            fold_mean(&record, &rows, rmse)
        });
        let best = scores.iter().copied().fold(f64::INFINITY, f64::min);
        let winner = scores.iter().position(|score| *score == best).unwrap();
        (json!({"alpha": alphas[winner]}), scores.to_vec())
    };

    let branch = json!({"branch": [[scale, model], [pls]]});
    let stack = json!([splitter, branch, {"merge": "predictions"}, last]);
    let stack = run(stack, &data).unwrap();
    let set = &stack["training_outcome"]["effective_plan"]["fold_set"]["folds"];
    let mut scopes = Vec::new();
    let mut inside = Vec::new();
    for fold in set.as_array().unwrap() {
        let [train, held] = ["train_sample_ids", "validation_sample_ids"]
            .map(|key| serde_json::from_value::<Vec<String>>(fold[key].clone()).unwrap());
        scopes.push(held.clone());
        // Two inner folds alternate over the training rows, in the order of their names.
        let sorted = Vec::from_iter(BTreeSet::from_iter(train));
        for start in [0, 1] {
            let half = sorted.iter().skip(start).step_by(2).cloned();
            inside.push(held.iter().cloned().chain(half).collect::<Vec<_>>());
        }
    }
    scopes.extend(inside);
    scopes.push(Vec::new());
    assert_eq!(searches(&stack).len(), scopes.len());
    let mut winners = BTreeSet::new();
    for (search, held) in searches(&stack).iter().zip(&scopes) {
        winners.insert(search["params"].to_string());
        let (found, expected) = (found(search), on(held));
        assert_eq!(found.0, expected.0, "{}", search["fold_id"]);
        for (found, expected) in found.1.iter().zip(&expected.1) {
            assert!((found - expected).abs() < 1e-12, "{found} {expected}");
        }
    }
    assert!(winners.len() > 1);
    let last = &stack["training_outcome"]["effective_plan"]["node_plans"];
    let last = last
        .as_object()
        .unwrap()
        .values()
        .filter(|node| node["params"].get("scale_x").is_some());
    let chosen = &searches(&stack).last().unwrap()["params"]["alpha"];
    assert!(last
        .into_iter()
        .any(|node| &node["params"]["alpha"] == chosen));
    predict(&stack);

    // The mean has the searches of the model alone, and the mean of the two models.
    let mean = run(json!([splitter, branch, {"merge": "mean"}]), &data).unwrap();
    let single = run(alone.clone(), &data).unwrap();
    let other = run(json!([splitter, pls]), &data).unwrap();
    let of = |record: &Value| searches(record).iter().map(found).collect::<Vec<_>>();
    assert_eq!(of(&mean), of(&single));
    let [mean, single, other] = [mean, single, other].map(|record| stack::held_out(&record));
    for (id, value) in &mean {
        assert!((value - (single[id] + other[id]) / 2.0).abs() < 1e-9);
    }

    // One model for each site: its searches see the rows of the site.
    let sites = json!([{"branch": {"by_metadata": "site", "steps": [model]}}, {"merge": "concat"}]);
    let sites = run(sites, &declared).unwrap();
    let names = &declared["dataset"]["sample_ids"].as_array().unwrap()[..];
    let mut expected = Vec::new();
    for other in [6..12, 0..6] {
        let other = names[other]
            .iter()
            .map(|id| id.as_str().unwrap().to_string());
        let record = run(
            json!([model]),
            &without(&declared, &other.collect::<Vec<_>>()),
        )
        .unwrap();
        expected.extend(of(&record));
    }
    assert_eq!(of(&sites).len(), expected.len());
    for one in of(&sites) {
        assert!(expected.contains(&one), "{one:?}");
    }
}

/// The final model of a stack chooses its parameters in each fold. Each trial fits the complete
/// stack on the training rows of this fold only: its score is that of a run without a search
/// where the other rows train nothing.
#[test]
fn the_final_model_of_a_stack_searches_on_the_rows_of_each_fold() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let splitter =
        json!({"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}}});
    let mut data = data();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    for i in 0..12 {
        let y = &mut data["dataset"]["y"]["values"][i];
        *y = json!(y.as_f64().unwrap() + [-0.5, 0.5, 0.0, 0.5][i % 4]);
    }
    let ridge = |alpha: f64| json!({"model": {"class": RIDGE, "params": {"alpha": alpha}}});
    let alphas = [0.001, 1.0, 10.0];
    let scale = json!({"class": SCALE});
    let branch = json!({"branch": [[ridge(0.1)], [scale, ridge(3.0)]]});
    let merge = json!({"merge": "predictions"});
    // The final model just after the merge, and after a step that reads the predictions.
    for before in [vec![], vec![scale.clone()]] {
        let recipe = |last: Value| {
            let steps = [splitter.clone(), branch.clone(), merge.clone()];
            Value::from_iter(steps.into_iter().chain(before.clone()).chain([last]))
        };
        let search = json!({"sampler": "grid", "model_params": {"alpha": alphas}});
        let record = finetuned(recipe(json!({"model": {"class": RIDGE}})), search, &data).unwrap();
        let mut scopes = folds(&record).into_values().collect::<Vec<_>>();
        scopes.push(Vec::new());
        assert_eq!(searches(&record).len(), scopes.len());
        // The first fold and the final model.
        for (search, held) in searches(&record).iter().zip(&scopes).step_by(3) {
            let rows = without(&data, held);
            let scores = alphas.map(|alpha| {
                let record = run(recipe(ridge(alpha)), &rows).unwrap();
                let (known, truth) = (stack::held_out(&record), stack::truth(&rows));
                let folds = folds(&record).into_values().map(|held| {
                    let pairs = held.iter().map(|id| (truth[id], known[id]));
                    rmse(&pairs.collect::<Vec<_>>())
                });
                folds.sum::<f64>() / 3.0
            });
            let trials = search["trials"].as_array().unwrap();
            for (trial, score) in trials.iter().zip(scores) {
                assert!((trial["score"].as_f64().unwrap() - score).abs() < 1e-10);
            }
            let best = scores.iter().copied().fold(f64::INFINITY, f64::min);
            let best = alphas[scores.iter().position(|score| *score == best).unwrap()];
            assert_eq!(search["params"], json!({"alpha": best}));
            // The fold and the final model are those of the stack with the winner.
            let alone = run(recipe(ridge(best)), &data).unwrap();
            for id in held {
                let [found, expected] = [&record, &alone].map(|record| stack::held_out(record)[id]);
                assert_eq!(found, expected);
            }
            if held.is_empty() {
                assert_eq!(predict(&record), predict(&alone));
            }
        }
    }
}

/// Neither the held-out rows of a fold nor the test rows are in its search.
#[test]
fn rows_outside_a_fold_change_none_of_its_trials() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut rows = data();
    rows["dataset"]["partitions"]["values"][4] = json!("test");
    rows["fold_ids"][4] = Value::Null;
    let recipe = json!([{"class": SCALE}, {"model": {"class": PLS}}]);
    let search = json!({"engine": "n4m", "sampler": "random", "n_trials": 6,
        "model_params": {"n_components": [1, 2, 3]}});
    let first = finetuned(recipe.clone(), search.clone(), &rows).unwrap();
    for i in [0, 3, 4, 6, 9] {
        rows["dataset"]["sources"][0]["array"]["values"][i] =
            json!([1e6 * i as f64, -1e6, 3.0, 9.0, 1e5, 2.0, 0.0]);
        rows["dataset"]["y"]["values"][i] = json!(-1e7 * i as f64);
    }
    let second = finetuned(recipe, search, &rows).unwrap();
    let told = |record: &Value, index: usize| {
        let mut search = searches(record)[index].clone();
        for trial in search["trials"].as_array_mut().unwrap() {
            trial.as_object_mut().unwrap().remove("elapsed_ns");
        }
        search
    };
    // The rows of the first fold are 0, 3, 6 and 9.
    let first_fold = folds(&first).into_iter().next().unwrap();
    assert_eq!(told(&first, 0)["fold_id"], first_fold.0);
    assert!(first_fold.1.contains(&"s03".to_string()));
    assert_eq!(told(&first, 0), told(&second, 0));
    for other in 1..4 {
        assert_ne!(told(&first, other), told(&second, other));
    }
}

#[test]
fn a_search_in_each_fold_that_the_model_cannot_take_is_refused() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    for (search, words) in [
        (
            json!({"engine": "optuna", "model_params": {"n_components": [1]}}),
            "`engine: optuna` needs the Python SDK; write `engine: n4m`",
        ),
        (
            json!({"engine": "n4m", "model_params": {"n_components": [1.5]}}),
            "`n_components` has the type `int`, and the search has 1.5",
        ),
        (
            json!({"engine": "n4m", "model_params": {"solver": [1]}}),
            "`solver` has the type `enum`, and the search has 1",
        ),
        (
            json!({"engine": "n4m", "model_params": {"native_target_index": [0]}}),
            "written by Core",
        ),
    ] {
        let error = finetuned(json!([{"model": {"class": PLS}}]), search, &data).unwrap_err();
        assert!(error.contains(words), "expected `{words}` in: {error}");
    }
}

/// The values of scikit-learn alone, for every number of components in every scope.
/// One choice on the outer folds would give 0.171402247403.
#[test]
fn a_complete_search_in_each_fold_gives_the_values_of_scikit_learn() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let path = "../../../conformance/scenarios/data/native_spectra_40x28.json";
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    let data: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let recipe = json!([{"class": SNV}, {"model": {"class": PLS,
        "params": {"solver": "nipals", "scale_x": true, "scale_y": true}}}]);
    let search = json!({"engine": "n4m", "sampler": "sobol", "n_trials": 14,
        "model_params": {"n_components": {"type": "int", "low": 1, "high": 7}}});
    let record = finetuned(recipe, search, &data).unwrap();
    let winners = searches(&record).iter().map(|one| {
        let tried = one["trials"].as_array().unwrap().iter();
        let tried = tried.map(|trial| model_of(trial).1["n_components"].as_i64());
        assert_eq!(tried.collect::<BTreeSet<_>>().len(), 7);
        one["params"]["n_components"].as_i64().unwrap()
    });
    assert_eq!(winners.collect::<Vec<_>>(), [2, 3, 4, 3]);

    let ids = data["dataset"]["sample_ids"].as_array().unwrap();
    let rows = oof(&record).swap_remove(0);
    let rows = rows.iter().map(|(id, value)| {
        let row = ids.iter().position(|one| one == id).unwrap();
        let truth = data["dataset"]["y"]["values"][row].as_f64();
        (truth.unwrap(), value[0])
    });
    let outer = rmse(&rows.collect::<Vec<_>>());
    assert!((outer - 0.192315887879).abs() < 1e-11, "{outer}");
}

/// A trial with these numbers, in the order of the optimiser.
fn ridge_space() -> n4m::SearchSpace {
    let mut space = n4m::SearchSpace::new().unwrap();
    space
        .add_float("model.alpha", 0.001, 10.0, 0.0, true)
        .unwrap();
    space
        .add_categorical(
            "model.scale_x",
            &[
                n4m::Category::Str("true".into()),
                n4m::Category::Str("false".into()),
            ],
        )
        .unwrap();
    space
}

/// A fold and the final model can choose different values of the condition, so they do not
/// have the same parameters.
#[test]
fn the_winner_of_a_scope_can_lack_a_conditional_parameter() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let recipe = json!([{"model": {"class": RIDGE}}]);
    let mut differ = false;
    for seed in 0..6 {
        let search = json!({"seed": seed, "n_trials": 6, "sampler": "random", "model_params": {
            "alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
            "scale_x": {"values": [true, false], "when": {"alpha": [0.01, 1.0]}},
        }});
        let record = finetuned(recipe.clone(), search, &data()).unwrap();
        let has = searches(&record).iter().map(|search| {
            let params = &search["params"];
            let active = [json!(0.01), json!(1.0)].contains(&params["alpha"]);
            assert_eq!(params.get("scale_x").is_some(), active, "{params}");
            active
        });
        differ |= has.collect::<std::collections::BTreeSet<_>>().len() == 2;
    }
    assert!(differ, "every scope chose the same condition");
}

/// The first trial has the forced values, and each phase starts a sampler with its own
/// seed that knows the trials before.
#[test]
fn a_search_without_an_engine_uses_the_methods_optimiser_in_its_phases() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let recipe = json!([{"model": {"class": RIDGE}}]);
    let search = json!({"seed": 5, "force_params": {"alpha": 2.0, "scale_x": false},
        "phases": [{"n_trials": 3, "sampler": "random"}, {"n_trials": 12, "sampler": "tpe"}],
        "model_params": {"alpha": ["float_log", 0.001, 10], "scale_x": [true, false]}});
    let record = finetuned(recipe.clone(), search.clone(), &data()).unwrap();
    let search_of = |record: &Value, index: usize| {
        let mut one = record["results"]["manifest"]["run"]["searches"][index].clone();
        for trial in one["trials"].as_array_mut().unwrap() {
            trial.as_object_mut().unwrap().remove("elapsed_ns");
        }
        one
    };
    // Each row of the results has the parameters that its own search chose.
    let query = json!({"name": "query"});
    let rows = crate::results_read::read_results(&record["results"], &query).unwrap();
    for (row, search) in [
        ("fold0", 0),
        ("fold1", 1),
        ("final", searches(&record).len() - 1),
    ] {
        let mut rows = rows.iter().filter(|one| one["fold_id"] == row);
        let search = &searches(&record)[search];
        assert!(
            rows.all(|one| one["best_params"] == search["params"]),
            "{row}: {search}"
        );
    }
    let found = search_of(&record, 0);
    for (key, value) in [
        ("engine", json!("n4m")),
        ("sampler", json!("random")),
        ("seed", json!(5)),
        ("metric", json!("rmse")),
        ("direction", json!("minimize")),
    ] {
        assert_eq!(found[key], value);
    }
    let trials = found["trials"].as_array().unwrap();
    assert_eq!(trials.len(), 15);
    let best = trials.iter().map(|trial| trial["score"].as_f64().unwrap());
    assert_eq!(found["score"], json!(best.fold(f64::INFINITY, f64::min)));

    let context = n4m::Context::new().unwrap();
    let mut told = Vec::new();
    for (phase, (sampler, count)) in [(n4m::Sampler::Random, 3), (n4m::Sampler::Tpe, 12)]
        .into_iter()
        .enumerate()
    {
        let options = n4m::OptimizerOptions {
            sampler,
            seed: 5 + phase as u64,
            ..Default::default()
        };
        let optimizer = n4m::Optimizer::new(&context, &ridge_space(), &options).unwrap();
        let known: Vec<([f64; 2], Option<f64>)> = match phase {
            0 => vec![([2.0, 1.0], None)],
            _ => told.clone(),
        };
        for ([alpha, scale], score) in known {
            optimizer
                .enqueue(&[("model.alpha", alpha), ("model.scale_x", scale)])
                .unwrap();
            if let Some(score) = score {
                let id = optimizer.ask().unwrap().id().unwrap();
                optimizer.tell(id, score).unwrap();
            }
        }
        for _ in 0..count {
            let trial = &trials[told.len()];
            let asked = optimizer.ask().unwrap();
            let alpha = asked.float("model.alpha").unwrap();
            let scale = asked.category("model.scale_x").unwrap().0;
            assert_eq!(
                trial["params"],
                json!({"alpha": alpha, "scale_x": scale == 0})
            );
            let score = trial["score"].as_f64().unwrap();
            optimizer.tell(asked.id().unwrap(), score).unwrap();
            told.push(([alpha, f64::from(scale)], Some(score)));
        }
    }

    // The same seed gives the same proposals and the same model.
    let again = finetuned(recipe.clone(), search.clone(), &data()).unwrap();
    for index in 0..4 {
        assert_eq!(search_of(&again, index), search_of(&record, index));
    }
    assert_eq!(predict(&again), predict(&record));
    let mut other = search;
    other["seed"] = json!(6);
    let other = finetuned(recipe, other, &data()).unwrap();
    assert_ne!(search_of(&other, 0)["trials"], found["trials"]);
}

/// A parameter that depends on another one, and the parameter of a named step.
#[test]
fn a_search_continues_the_trials_of_its_checkpoint() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let file = json!({"search_checkpoint": folder.path().join("search.json")});
    let data = data();
    let search = |count: usize, extra: &Value| {
        let tuning = json!({"n_trials": count, "sampler": "tpe", "pruner": "median", "seed": 3,
            "space": {"model.alpha": {"type": "float", "low": 0.001, "high": 100, "log": true},
                "model.n_components": [1, 2, 3]}});
        tuned(&models(), &tuning, &data, extra)
    };
    let known = |record: &Value| {
        let trials = trials(record).iter();
        let trials = trials.map(|one| json!([one["params"], one["status"], one["score"]]));
        (trials.collect::<Vec<_>>(), summary(record).clone())
    };
    let whole = search(24, &json!({})).unwrap();
    search(13, &file).unwrap();
    let resumed = search(24, &file).unwrap();
    assert_eq!(known(&resumed), known(&whole));
    assert_eq!(oof(&resumed), oof(&whole));
    // The finished trials have no fit in the second run, so no time.
    let timed = trials(&resumed)
        .iter()
        .map(|one| one["elapsed_ns"].is_number());
    assert_eq!(timed.filter(|timed| *timed).count(), 11);

    let error = search(12, &file).unwrap_err();
    assert!(error.contains("smaller than checkpoint"), "{error}");
    let mut plain = json!({"dataset": data, "pipeline": {"schema": "dag-ml.pipeline-dsl.v1",
        "dsl": [{"model": {"class": RIDGE}}]}});
    plain["search_checkpoint"] = file["search_checkpoint"].clone();
    let error =
        crate::pipeline_workflow::run(&plain, "spectra", &library(), "search-test").unwrap_err();
    assert!(error.message.contains("this recipe has none"), "{error}");
}

/// The caller stops a search after two trials, and the same file continues it.
#[test]
fn the_caller_receives_each_trial_and_can_stop_the_search() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let file = json!({"search_checkpoint": folder.path().join("search.json")});
    let data = data();
    let tuning = json!({"n_trials": 5, "sampler": "random", "seed": 3,
        "space": {"model.alpha": {"type": "float", "low": 0.1, "high": 10}}});
    let followed = |stop_at: usize| {
        let told = Arc::new(Mutex::new(Vec::new()));
        let (seen, asked) = (Arc::clone(&told), Arc::clone(&told));
        let watcher = crate::runs::RunWatcher {
            on_task: Arc::new(|_| ()),
            on_trial: Arc::new(move |found| seen.lock().unwrap().push(found.trials.len())),
            stop: Arc::new(move || asked.lock().unwrap().last() == Some(&stop_at)),
        };
        let search = || Ok(tuned(&models(), &tuning, &data, &file)?);
        let done = crate::runs::watch(watcher, search);
        let told = told.lock().unwrap().clone();
        (done, told)
    };
    let (stopped, told) = followed(2);
    let error = stopped.unwrap_err();
    assert!(error.stopped, "{error}");
    let text = "the search is cancelled between trials, after 2 of them";
    assert!(error.message.contains(text), "{error}");
    assert_eq!(told, [1, 2]);
    let (resumed, told) = followed(usize::MAX);
    assert_eq!(told, [3, 4, 5]);
    let whole = tuned(&models(), &tuning, &data, &json!({})).unwrap();
    assert_eq!(oof(&resumed.unwrap()), oof(&whole));
}

/// Each search of `finetune_params` has a file in `storage`, which another run continues.
#[test]
fn the_searches_of_the_folds_continue_their_trials() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let data = data();
    let named = |data: &Value, n_trials: u32, study: Option<(Option<&str>, bool)>| {
        let mut search = json!({"n_trials": n_trials, "sampler": "tpe", "seed": 3,
            "model_params": {"alpha": {"type": "float", "low": 0.001, "high": 100, "log": true}}});
        if let Some((name, resume)) = study {
            search["storage"] = json!(folder.path());
            search["study_name"] = json!(name);
            search["resume"] = json!(resume);
        }
        let steps =
            json!([{"class": SCALE}, {"model": {"class": RIDGE}, "finetune_params": search}]);
        let written = crate::written_recipe::read(&steps, &json!({})).unwrap();
        let mut fields = data.as_object().unwrap().clone();
        fields = serde_json::Map::from_iter([("dataset".to_owned(), Value::Object(fields))]);
        crate::written_recipe::place(written, &mut fields).unwrap();
        crate::pipeline_workflow::run(&fields.into(), "spectra", &library(), "search-test")
    };
    let search = |data: &Value, n_trials: u32, resume: Option<bool>| {
        named(data, n_trials, resume.map(|resume| (Some("ridge"), resume)))
    };
    let known = |record: &Value| {
        let searches = searches(record).iter().map(|one| {
            let trials = one["trials"].as_array().unwrap().iter();
            let trials = trials.map(|trial| json!([trial["params"], trial["score"]]));
            json!([one["fold_id"], one["params"], trials.collect::<Value>()])
        });
        searches.collect::<Vec<_>>()
    };
    let timed = |record: &Value| {
        let trials = searches(record).iter();
        let trials = trials.flat_map(|one| one["trials"].as_array().unwrap());
        trials.filter(|one| one["elapsed_ns"].is_number()).count()
    };
    let whole = search(&data, 14, None).unwrap();
    search(&data, 11, Some(false)).unwrap();
    assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 4);
    let resumed = search(&data, 14, Some(true)).unwrap();
    assert_eq!(known(&resumed), known(&whole));
    assert_eq!(oof(&resumed), oof(&whole));
    // Three new trials in each of the four searches.
    assert_eq!(timed(&resumed), 12);
    // The trials belong to their data, and a study without a name starts again.
    let mut other = data.clone();
    other["dataset"]["y"]["values"][0] = json!(99.0);
    assert!(search(&other, 14, Some(true)).is_err());
    for data in [&data, &other] {
        assert_eq!(timed(&named(data, 14, Some((None, false))).unwrap()), 56);
    }
}

/// The trials of a named study are only continued, and a name without a study is told.
#[test]
fn a_named_study_is_never_replaced_and_a_missing_one_is_told() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let files = || {
        let entries = std::fs::read_dir(folder.path()).unwrap();
        let entries = entries.map(|entry| entry.unwrap().path());
        let read = entries.map(|path| (path.clone(), std::fs::read(path).unwrap()));
        read.collect::<BTreeMap<_, _>>()
    };
    let search = |tuning: bool, study: &str, resume: bool| {
        let space = json!({"alpha": [0.125, 800.0]});
        let kept = json!({"storage": folder.path(), "study_name": study, "resume": resume});
        let mut finetune = json!({"sampler": "grid", "model_params": space});
        let mut options = json!({});
        if tuning {
            options["tuning"] = json!({"sampler": "grid", "space": space});
        }
        let searched = if tuning {
            &mut options["tuning"]
        } else {
            &mut finetune
        };
        let own = kept.as_object().unwrap().clone();
        searched.as_object_mut().unwrap().extend(own);
        let mut model = json!({"model": {"class": RIDGE}});
        if !tuning {
            model["finetune_params"] = finetune;
        }
        let written = crate::written_recipe::read(&json!([model]), &options).unwrap();
        let mut fields = serde_json::Map::from_iter([("dataset".to_owned(), data())]);
        crate::written_recipe::place(written, &mut fields).unwrap();
        crate::pipeline_workflow::run(&fields.into(), "spectra", &library(), "search-test")
    };
    let told = |record: &Value| {
        let notices = record["results"]["manifest"]["run"]["notices"].to_string();
        notices.contains(": a new search starts")
    };
    for (tuning, name) in [(true, "tuned"), (false, "finetuned")] {
        assert!(!told(&search(tuning, name, false).unwrap()));
        let before = files();
        let error = search(tuning, name, false).unwrap_err().to_string();
        assert!(
            error.contains(&format!("the study `{name}` exists in")),
            "{error}"
        );
        assert_eq!(files(), before);
        assert!(!told(&search(tuning, name, true).unwrap()));
        assert!(told(
            &search(tuning, &format!("{name}.other"), true).unwrap()
        ));
    }
}

/// A recipe that writes a default runs as the one that leaves it out, so it is the same study.
#[test]
fn a_written_default_continues_the_same_study() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    for tuning in [false, true] {
        let folder = tempfile::tempdir().unwrap();
        let search = |params: Value, own: Value, trial: Value, resume: bool| {
            let mut search = json!({"sampler": "tpe", "seed": 3, "n_trials": 4 + 2 * u8::from(resume),
                "storage": folder.path(), "study_name": "ridge", "resume": resume});
            let mut model =
                json!({"model": {"class": RIDGE, "params": params}, "train_params": own});
            let space = json!({"alpha": {"type": "float", "low": 0.001, "high": 100, "log": true}});
            let mut options = json!({});
            if tuning {
                search["space"] = space;
                options["tuning"] = search;
            } else {
                search["model_params"] = space;
                search["train_params"] = trial;
                model["finetune_params"] = search;
            }
            let written = crate::written_recipe::read(&json!([model]), &options).unwrap();
            let mut fields = serde_json::Map::from_iter([("dataset".to_owned(), data())]);
            crate::written_recipe::place(written, &mut fields).unwrap();
            crate::pipeline_workflow::run(&fields.into(), "spectra", &library(), "search-test")
        };
        let (none, same, other) = (
            || json!({}),
            || json!({"center_x": true}),
            || json!({"center_x": false}),
        );
        search(none(), none(), none(), false).unwrap();
        let mut ways = vec![
            (none(), none(), none()),
            (same(), none(), none()),
            (none(), same(), none()),
        ];
        let mut changed = vec![(other(), none(), none()), (none(), other(), none())];
        if !tuning {
            ways.extend([(none(), none(), same()), (same(), none(), same())]);
            changed.extend([(none(), none(), other()), (other(), none(), same())]);
        }
        let mut found = Vec::new();
        for (params, own, trial) in ways {
            let told = format!("{tuning} {params} {own} {trial}");
            let record = search(params, own, trial, true);
            found.push(oof(
                &record.unwrap_or_else(|error| panic!("{told}: {error}"))
            ));
        }
        assert!(found.iter().all(|one| *one == found[0]));
        for (params, own, trial) in changed {
            let told = format!("{tuning} {params} {own} {trial}");
            let error = search(params, own, trial, true).expect_err(&told);
            assert!(
                error.to_string().contains("belong to another search"),
                "{told}: {error}"
            );
        }
    }
}

/// Python's Path.as_uri() puts a slash before the drive letter on Windows.
#[test]
fn a_study_uses_the_local_folder_named_by_a_file_uri() {
    let root = tempfile::tempdir().unwrap();
    let folder = root.path().join("my trials");
    let path = folder.display().to_string().replace(' ', "%20");
    let storage = if cfg!(windows) {
        format!("file:///{}", path.replace('\\', "/"))
    } else {
        format!("file://{path}")
    };
    let (study, _) = dsl_search::KeptStudy::open(&json!({"storage": storage})).unwrap();
    assert_eq!(study.trials_file().unwrap(), folder.join("study.json"));
    assert!(folder.is_dir());
}

/// The names of the recipe are those of the results, and a study is a file of a folder.
#[test]
fn a_study_keeps_the_names_of_the_user_and_its_file() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let place = folder.path().join("my trials");
    let steps =
        json!([{"name": "scaler", "class": SCALE}, {"name": "ridge", "model": {"class": RIDGE}}]);
    let data = data();
    let search = |name: &str, count: usize, study: Value| {
        let tuning = json!({"n_trials": count, "seed": 3, "space": {
            name: {"type": "float", "low": 0.001, "high": 100, "log": true}}});
        tuned(&steps, &tuning, &data, &json!({"search_checkpoint": study}))
    };
    let study = |resume: bool, storage: String| json!({"storage": storage, "study_name": "ridge", "resume": resume});
    let path = place.display().to_string();
    let first = search("ridge__alpha", 4, study(false, path.clone())).unwrap();
    assert!(place.join("ridge.json").is_file());
    let found = &first["results"]["manifest"]["run"]["searches"][0];
    let names = |params: &Value| Vec::from_iter(params.as_object().unwrap().keys().cloned());
    assert_eq!(names(&found["params"]), ["ridge__alpha"]);
    for trial in found["trials"].as_array().unwrap() {
        assert_eq!(names(&trial["params"]), ["ridge__alpha"]);
    }
    // Another spelling of the same parameter is the same search.
    let timed = |record: &Value| {
        let trials = trials(record).iter();
        trials.filter(|one| one["elapsed_ns"].is_number()).count()
    };
    let address = format!("file://{}", path.replace(' ', "%20"));
    let resumed = search("model.alpha", 6, study(true, address)).unwrap();
    assert_eq!(timed(&resumed), 2);
    let anew = search("alpha", 6, json!({"storage": path})).unwrap();
    assert_eq!(timed(&anew), 6);
    assert_eq!(
        summary(&anew)["best_value"],
        summary(&resumed)["best_value"]
    );

    for (study, message) in [
        (
            study(false, "sqlite:///trials.db".into()),
            "the path of a folder",
        ),
        (
            json!({"storage": path, "study_name": "a/b"}),
            "the name of a file",
        ),
        (json!({"resume": true}), "missing field `storage`"),
        (
            json!({"storage": path, "study_name": "ridge", "resume": "yes"}),
            "expected a boolean",
        ),
    ] {
        let error = search("alpha", 2, study).unwrap_err();
        assert!(error.contains(message), "{error}");
    }
}

/// The rows that score the trials are no training rows of the final model.
#[test]
fn score_rows_choose_the_parameters_of_a_model_that_never_sees_them() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = no_labels(data());
    let steps = |alpha: f64| json!([{"class": SCALE}, {"model": {"class": RIDGE, "params": {"alpha": alpha}}}]);
    let ids = data["dataset"]["sample_ids"].as_array().unwrap();
    let (scored, train) = ids.split_at(4);
    let tuning = json!({"sampler": "grid", "space": {"alpha": [0.125, 800.0]},
        "score_sample_ids": scored});
    let record = tuned(&steps(1.0), &tuning, &data, &json!({})).unwrap();
    let fold = json!({"folds": [{"fold_id": "score", "train_sample_ids": train,
        "validation_sample_ids": scored}], "refit_scope": "holdout_train"});
    let fixed = [0.125, 800.0].map(|alpha| run_with(steps(alpha), &data, fold.clone()).unwrap());
    let scores = fixed.each_ref().map(|one| fold_mean(one, &data, rmse));
    for (trial, score) in trials(&record).iter().zip(scores) {
        assert!((trial["score"].as_f64().unwrap() - score).abs() < 1e-12);
    }
    let best = usize::from(scores[1] < scores[0]);
    assert_eq!(predict(&record), predict(&fixed[best]));
    let notices = record["results"]["manifest"]["run"]["notices"].to_string();
    assert!(notices.contains("4 rows scored the trials"), "{notices}");

    // The same rows in two datasets, and the test rows in a third one.
    let part = |rows: std::ops::Range<usize>| {
        let mut part = data.clone();
        let of = &data["dataset"];
        let cut = |values: &Value| json!(values.as_array().unwrap()[rows.clone()]);
        let array = |all: &Value| {
            let mut array = all.clone();
            array["values"] = cut(&all["values"]);
            array["shape"][0] = json!(rows.len());
            array
        };
        for key in ["origin_ids", "fold_ids"] {
            part[key] = cut(&data[key]);
        }
        let own = &mut part["dataset"];
        for key in ["y", "partitions", "groups", "target_mask"] {
            if of[key].is_object() {
                own[key] = array(&of[key]);
            }
        }
        own["partitions"]["values"] = json!(vec!["train"; rows.len()]);
        own["sample_ids"] = cut(&of["sample_ids"]);
        own["sources"][0]["sample_ids"] = own["sample_ids"].clone();
        own["sources"][0]["array"] = array(&of["sources"][0]["array"]);
        part
    };
    let parts = of_test(&data);
    let tuning = json!({"sampler": "grid", "space": {"alpha": [0.125, 800.0]}});
    let more = json!({"score_data": part(0..4), "test_data": part(parts..ids.len())});
    let apart = tuned(&steps(1.0), &tuning, &part(4..parts), &more).unwrap();
    assert_eq!(predict(&apart), predict(&record));
    let error = run_with(steps(1.0), &part(4..parts), more).unwrap_err();
    assert!(
        error.contains("`score_data` scores the trials of `tuning`"),
        "{error}"
    );
}

/// Each trial has a temporary calibrator, and its rows are in no fit and in no score.
#[test]
fn the_width_of_the_intervals_chooses_the_parameters() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = no_labels(data());
    let steps = |alpha: f64| json!([{"class": SCALE}, {"model": {"class": RIDGE, "params": {"alpha": alpha}}}]);
    let ids = data["dataset"]["sample_ids"].as_array().unwrap();
    let ids = &ids[..of_test(&data)];
    let (held, train) = ids.split_at(7);
    let (scored, calibration) = held.split_at(3);
    let alphas = [0.125, 800.0];
    let fold = |rows: &[Value]| {
        json!({"folds": [{"fold_id": "score", "train_sample_ids": train,
            "validation_sample_ids": rows}], "refit_scope": "holdout_train"})
    };
    let fixed = alphas.map(|alpha| run_with(steps(alpha), &data, fold(held)).unwrap());
    // The half width: the residual of rank ceil((4 + 1) * 0.6) = 3 of the calibration rows.
    let truth = &data["dataset"]["y"]["values"];
    let measured = fixed.each_ref().map(|record| {
        let rows = oof(record).swap_remove(0);
        let residual = |place: usize| {
            let id = held[place].as_str().unwrap();
            (truth[place].as_f64().unwrap() - rows[id][0]).abs()
        };
        let mut order = Vec::from_iter((3..7).map(residual));
        order.sort_by(f64::total_cmp);
        let radius = order[2];
        let covered = (0..3).filter(|place| residual(*place) <= radius).count();
        [2.0 * radius, covered as f64 / 3.0]
    });
    let search = |metric: &str, data: &Value, extra: &Value, listed: bool| {
        let mut tuning = json!({"sampler": "grid", "space": {"alpha": alphas},
            "metric": metric, "coverage": 0.6});
        if listed {
            tuning["score_sample_ids"] = json!(scored);
            tuning["calibration_sample_ids"] = json!(calibration);
        }
        tuned(&steps(1.0), &tuning, data, extra)
    };
    for (place, metric) in ["conformal_mean_width", "conformal_observed_coverage"]
        .into_iter()
        .enumerate()
    {
        let record = search(metric, &data, &json!({}), true).unwrap();
        for (trial, expected) in trials(&record).iter().zip(&measured) {
            assert!((trial["score"].as_f64().unwrap() - expected[place]).abs() < 1e-12);
        }
        let direction = if place == 0 { "minimize" } else { "maximize" };
        assert_eq!(summary(&record)["direction"], direction);
        assert_eq!(summary(&record)["coverage"], 0.6);
    }
    let record = search("conformal_mean_width", &data, &json!({}), true).unwrap();
    let best = usize::from(measured[1][0] < measured[0][0]);
    // The final model is that of a run which has never seen the calibration rows.
    let plain = run_with(steps(alphas[best]), &data, fold(scored)).unwrap();
    assert_eq!(predict(&record), predict(&plain));
    assert_eq!(oof(&record), oof(&plain));
    let notices = record["results"]["manifest"]["run"]["notices"].to_string();
    assert!(
        notices.contains("4 rows calibrated the intervals"),
        "{notices}"
    );
    let warnings = record["results"]["manifest"]["run"]["warnings"].to_string();
    assert!(
        warnings.contains("the 3 score rows do not take part in the choice"),
        "{warnings}"
    );
    let mut others = data.clone();
    others["numbered_rows"] = json!(true);
    others["dataset"]["sources"][0]["array"]["values"][0][0] = json!(0.5);
    let error = run_with(steps(1.0), &data, json!({"calibration_data": others})).unwrap_err();
    assert!(error.contains("`calibration_data` calibrates"), "{error}");
}

/// Scans of one sample, and samples of one group, give one score to the search as to a
/// calibration of its final model, which knows that these rows chose its parameters.
#[test]
fn the_intervals_of_a_search_have_one_score_for_each_unit() {
    use crate::pipeline_uncertainty::calibrate;
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = json!([{"class": SCALE}, {"model": {"class": RIDGE, "params": {"alpha": 1.0}}}]);
    let calibrates = |i: usize| (4..8).contains(&(i % 12));
    let leaf = |i: usize| format!("leaf{}", i % 12);
    let plot = |i: usize| format!("plot{}", i % 12 / 2);
    for (scans, grouped, units) in [(3, false, 4), (1, true, 2), (3, true, 2)] {
        let mut data = super::repetitions::scanned(scans);
        let rows = 12 * scans;
        data["fold_ids"] = json!(vec![Value::Null; rows]);
        let column =
            |name: &dyn Fn(usize) -> String| json!((0..rows).map(name).collect::<Vec<_>>());
        if scans > 1 {
            data["origin_ids"] = column(&leaf);
        }
        let raw = &mut data["dataset"];
        raw["partitions"]["values"] = column(&|_| "train".into());
        raw["metadata"]["plot"] = column(&plot);
        if grouped {
            raw["groups"] = json!({"dtype": "<U6", "shape": [rows], "values": column(&plot)});
        }
        let ids = raw["sample_ids"].as_array().unwrap().clone();
        let listed = |kept: &dyn Fn(usize) -> bool| {
            json!((0..rows)
                .filter(|i| kept(*i))
                .map(|i| &ids[i])
                .collect::<Vec<_>>())
        };
        let tuning = json!({"sampler": "grid", "space": {"alpha": [0.125, 800.0]}, "coverage": 0.6,
            "metric": "conformal_mean_width", "calibration_sample_ids": listed(&calibrates)});
        let record = tuned(&steps, &tuning, &data, &json!({})).unwrap();
        let width = summary(&record)["best_value"].as_f64().unwrap();

        // The final model never saw these rows, so its calibration on them has the same width.
        let mut request = json!({"model": record, "dataset": data, "selector": {"partition": "test"}, "options":
            {"coverages": [0.6], "multi_target_policy": "marginal", "small_sample_policy": "error"}});
        request["dataset"]["dataset"]["partitions"]["values"] =
            column(&|i| if calibrates(i) { "test" } else { "train" }.into());
        if grouped {
            request["options"]["unit"] = json!("plot");
        }
        let budget = crate::n4a::N4aMemoryBudget::host_allocator();
        let made = calibrate(&request.to_string(), None, None, &library(), "c", budget);
        let made = made.unwrap();
        let scores = made["calibrators"][0]["[]"]["scores"].as_array().unwrap();
        assert_eq!(scores.len(), units);
        let mut scores = Vec::from_iter(scores.iter().map(|score| score.as_f64().unwrap()));
        scores.sort_by(f64::total_cmp);
        let rank = ((units + 1) as f64 * 0.6).ceil() as usize;
        let expected = 2.0 * scores[rank - 1];
        assert!(
            (width - expected).abs() < 1e-12,
            "{scans} scans, {units} units: {width} {expected}"
        );
        assert_eq!(made["guarantee"], "invalidated");
        assert!(made["warnings"]
            .to_string()
            .contains("used to train or select this model"));
        let notices = record["results"]["manifest"]["run"]["notices"].to_string();
        let told = format!(
            "{} rows calibrated the intervals of each trial and chose the parameters",
            4 * scans
        );
        assert!(notices.contains(&told), "{notices}");
        assert!(
            notices.contains("cannot calibrate its intervals"),
            "{notices}"
        );
    }
}

/// The place of the first test row.
fn of_test(data: &Value) -> usize {
    let parts = data["dataset"]["partitions"]["values"].as_array().unwrap();
    parts
        .iter()
        .position(|part| part == "test")
        .unwrap_or(parts.len())
}

#[test]
fn a_conditional_parameter_is_in_the_trials_that_use_it() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let recipe = json!([
        {"name": "scaler", "class": SCALE, "params": {"with_std": true}},
        {"model": {"class": RIDGE, "params": {"scale_x": true}}},
    ]);
    let tuning = json!({"n_trials": 12, "sampler": "random", "space": {
        "scaler.with_std": [true, false],
        "model.alpha": {"type": "float", "low": 0.1, "high": 1.0, "when": {"scaler.with_std": false}},
    }});
    let data = data();
    let record = tuned(&recipe, &tuning, &data, &json!({})).unwrap();
    let mut seen = BTreeSet::new();
    for trial in trials(&record) {
        let params = &trial["params"];
        let std = params["scaler.with_std"].as_bool().unwrap();
        assert_eq!(params.get("model.alpha").is_none(), std);
        seen.insert(std);
        let mut fixed = recipe.clone();
        fixed[0]["params"]["with_std"] = json!(std);
        if let Some(alpha) = params.get("model.alpha") {
            fixed[1]["model"]["params"]["alpha"] = alpha.clone();
        }
        let score = fold_mean(&run(fixed, &data).unwrap(), &data, rmse);
        assert!((trial["score"].as_f64().unwrap() - score).abs() < 1e-12);
    }
    assert_eq!(seen.len(), 2);
}
