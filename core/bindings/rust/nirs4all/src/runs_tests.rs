use super::*;
use crate::results_read::read_results;
use crate::run_result::tests::{data, SCALE};

fn recipe(id: &str, model: &str) -> Value {
    let dsl = json!({"id": id, "pipeline": [{"class": SCALE}, {"model": {"class": model}}]});
    json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl})
}

fn run(record: Value) -> Result<Value, RunError> {
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    crate::pipeline_workflow::run(&record, "spectra", library.as_ref(), "run:many")
}

#[test]
fn each_recipe_runs_on_each_dataset_and_one_ranking_holds_them_all() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut other = data();
    other["dataset"]["name"] = json!("other");
    let target = other["dataset"]["y"]["values"].as_array_mut().unwrap();
    target.reverse();
    let datasets = json!([{"dataset": data()}, {"dataset": other}]);
    let ridge = recipe("ridge", "n4m:models.regularized.ridge");
    let pls = recipe("pls", "n4m:models.pls.pls_regression");
    let record = run(json!({"datasets": datasets, "pipelines": [ridge, pls]})).unwrap();
    assert_eq!(record["schema"], RUNS_SCHEMA);
    let runs = record["runs"].as_array().unwrap();
    let results: Vec<_> = runs.iter().map(|run| run["results"].clone()).collect();
    let named = |i: usize| {
        let run = &results[i]["manifest"]["run"];
        (run["dataset"].as_str().unwrap(), &run["pipeline"])
    };
    assert_eq!(named(1).1, "pls");
    assert_eq!((named(2).0, named(2).1), ("other", &json!("ridge")));
    // Each pair gives the numbers that it gives alone.
    let alone = run(json!({"dataset": other, "pipeline": pls})).unwrap();
    assert_eq!(
        alone["results"]["score_set"]["reports"],
        results[3]["score_set"]["reports"]
    );
    let top = |request: Value| read_results(&json!(results), &request).unwrap();
    let ranked = top(json!({"name": "top"}));
    let scores = ranked.iter().map(|row| row["rank_score"].as_f64().unwrap());
    let scores = scores.collect::<Vec<_>>();
    assert_eq!(scores.len(), 4);
    assert!(scores.is_sorted());
    let mut separate = Vec::new();
    for one in &results {
        let best = read_results(one, &json!({"name": "top"})).unwrap();
        separate.push(best[0]["rank_score"].as_f64().unwrap());
    }
    separate.sort_by(f64::total_cmp);
    assert_eq!(scores, separate);
    let each = top(json!({"name": "top", "n": 1, "group_by": ["dataset"]}));
    assert_eq!(each.len(), 2);
    let ids: std::collections::BTreeSet<_> =
        ranked.iter().map(|row| row["run_id"].as_str()).collect();
    assert_eq!(ids.len(), 4);
    let chosen = top(json!({"name": "best"}));
    assert_eq!(chosen[0]["cv"]["rank_score"], json!(scores[0]));
    assert_eq!(chosen[0]["final"]["run_id"], ranked[0]["run_id"]);
    assert_eq!(chosen[0]["final"]["partition"], "test");
    let one = top(json!({"name": "best", "filters": {"dataset": "other"}}));
    assert_eq!(one[0]["final"]["dataset"], "other");
    let report = top(json!({"name": "report"}));
    let best = |rows: &[Value]| (rows[0]["run_id"].clone(), rows[0]["pipeline"].clone());
    assert_eq!((report.len(), best(&report)), (4, best(&ranked)));
}

/// Lists that share out the steps of one recipe are not recipes that a run can compare.
#[test]
fn a_recipe_without_a_model_does_not_run_beside_one_that_has_a_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (scale, model) = (
        json!([{"class": SCALE}]),
        json!(["n4m:models.regularized.ridge"]),
    );
    let of = |lists: Value| run(json!({"datasets": [{"dataset": data()}], "pipeline": lists}));
    for (lists, own) in [
        (
            json!([scale, model]),
            "This one has a model, and a recipe before it has none",
        ),
        (
            json!([model, scale]),
            "This one has no model, and a recipe before it has one",
        ),
    ] {
        let error = of(lists).unwrap_err();
        assert!(error.unsupported && error.message.contains(own), "{error}");
        assert!(error.message.contains("pipelines[1]"), "{error}");
        assert!(
            error.message.contains("`[scaler, splitter, model]`"),
            "{error}"
        );
    }
    let runs = of(json!([scale, scale])).unwrap();
    assert_eq!(runs["runs"].as_array().unwrap().len(), 2);
}

#[test]
fn datasets_of_one_name_have_two_names_in_the_results() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let ridge = recipe("ridge", "n4m:models.regularized.ridge");
    let datasets = json!([{"dataset": data()}, {"dataset": data()}, {"dataset": data()}]);
    let record = json!({"datasets": datasets, "pipelines": [ridge], "workspace": folder.path()});
    let record = run(record).unwrap();
    let own = data()["dataset"]["name"].as_str().unwrap().to_string();
    let runs = record["runs"].as_array().unwrap().iter();
    let names = runs.map(|run| {
        run["results"]["manifest"]["run"]["dataset"]
            .as_str()
            .unwrap()
    });
    let expected = [own.clone(), format!("{own}_2"), format!("{own}_3")];
    assert_eq!(names.collect::<Vec<_>>(), expected);
}

#[test]
fn runs_with_different_metrics_need_a_metric_or_a_dataset() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = recipe("ridge", "n4m:models.regularized.ridge");
    let mut by_mae = ridge.clone();
    by_mae["selection"] = json!({"metric": "mae"});
    let record = json!({"datasets": [{"dataset": data()}], "pipelines": [ridge, by_mae]});
    let record = run(record).unwrap();
    let results = record["runs"].as_array().unwrap().iter();
    let results: Value = results.map(|run| run["results"].clone()).collect();
    let error = read_results(&results, &json!({"name": "top"})).unwrap_err();
    assert!(error.contains("different metrics (mae, rmse)"), "{error}");
    let request = json!({"name": "top", "metric": "rmse"});
    assert_eq!(read_results(&results, &request).unwrap().len(), 2);
}

/// An accuracy for two classes and one for three have no common winner. Each run has its own.
#[test]
fn recipes_that_cut_the_target_into_other_classes_have_no_common_best_one() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let cut = |id: &str, bins: usize| {
        let class = "n4m:preprocessing.resampling.kbins_discretizer";
        let bins = json!({"class": class, "params": {"n_bins": bins, "strategy": "quantile"}});
        let model = json!({"class": "n4m:models.classification.pls_lda"});
        let steps = json!([{"y_processing": bins}, {"model": model}]);
        json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"id": id, "pipeline": steps}})
    };
    let results = |pipelines: Value| {
        let record = json!({"datasets": [{"dataset": data()}], "pipelines": pipelines});
        let record = run(record).unwrap();
        let runs = record["runs"].as_array().unwrap().iter();
        runs.map(|run| run["results"].clone())
            .collect::<Vec<Value>>()
    };
    let best = |results: &Value| read_results(results, &json!({"name": "best"}));
    let mixed = results(json!([cut("two", 2), cut("three", 3)]));
    let error = best(&json!(mixed)).unwrap_err();
    assert!(
        error.contains("`two` (pls_lda) and `three` (pls_lda) cut the target"),
        "{error}"
    );
    let notes = read_results(&json!(mixed), &json!({"name": "notes"})).unwrap();
    assert!(notes[0]["notices"].to_string().contains("other classes"));
    let ranked = read_results(&json!(mixed), &json!({"name": "top"})).unwrap();
    assert_eq!(ranked.len(), 2);
    for one in &mixed {
        assert!(best(one).unwrap()[0]["cv"]["rank_score"].is_number());
    }
    best(&json!(results(json!([cut("a", 2), cut("b", 2)])))).unwrap();
}

/// A run stores the scores of a few metrics, and a reader has all of them. Any of them selects.
#[test]
fn every_metric_ranks_and_selects() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let models = json!([{"class": SCALE}, {"model": {"class": "n4m:models.regularized.ridge",
        "params": {"alpha": {"_or_": [0.1, 1000.0]}}}}]);
    let mut recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": models});
    let ran = |recipe: &Value| run(json!({"dataset": data(), "pipeline": recipe}));
    let plain = ran(&recipe).unwrap()["results"].clone();
    let top = |results: &Value, metric: &str| {
        read_results(
            results,
            &json!({"name": "top", "metric": metric, "arrays": true}),
        )
    };
    let stored = plain["predictions"][0]["scores"].as_object().unwrap();
    assert!(stored.values().all(|scores| scores["sep"].is_null()));
    let by_sep = top(&plain, "sep").unwrap();
    let cells = |row: &Value, name: &str| -> Vec<f64> {
        serde_json::from_value(row[name].clone()).unwrap()
    };
    for row in &by_sep {
        let errors = cells(row, "y_pred").into_iter().zip(cells(row, "y_true"));
        let errors = errors.map(|(p, t)| p - t).collect::<Vec<_>>();
        let mean = errors.iter().sum::<f64>() / errors.len() as f64;
        let sep = errors
            .iter()
            .map(|error| (error - mean).powi(2))
            .sum::<f64>();
        let sep = (sep / errors.len() as f64).sqrt();
        assert!((row["rank_score"].as_f64().unwrap() - sep).abs() < 1e-12);
        assert!((row["scores"]["val"]["bias"].as_f64().unwrap() - mean).abs() < 1e-12);
    }
    let error = top(&plain, "roc_auc").unwrap_err();
    assert!(error.contains("no row has the metric `roc_auc`"), "{error}");
    for (metric, shown) in [
        ("rpd", "rpd"),
        ("sep", "sep"),
        ("median_absolute_error", "median_ae"),
    ] {
        recipe["selection"] = json!({"metric": metric});
        let results = ran(&recipe).unwrap()["results"].clone();
        let run = &results["manifest"];
        assert_eq!(run["run"]["metric"], shown);
        let ranked = top(&plain, metric).unwrap();
        assert_eq!(run["selected_variant_id"], ranked[0]["variant_id"]);
        // The run stores the score that selected, for the test rows too.
        let last = json!({"name": "best"});
        let last = &read_results(&results, &last).unwrap()[0]["final"];
        let scores = &results["predictions"].as_array().unwrap().iter();
        let mut scores = scores.clone().filter(|row| row["fold_id"] == "final");
        assert!(
            scores.all(|row| row["scores"][row["partition"].as_str().unwrap()][shown].is_number())
        );
        assert_eq!(last["val_score"], ranked[0]["rank_score"]);
    }
    for (metric, expected) in [
        ("bias", "`bias` has no best direction"),
        ("precision", "is not supported for RegressionPoint"),
        ("rsme", "unknown metric `rsme`; the metrics are mse, rmse"),
    ] {
        recipe["selection"] = json!({"metric": metric});
        let error = ran(&recipe).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
}

/// The distributions of a classifier give `roc_auc` and `log_loss`.
#[test]
fn the_metrics_of_probabilities_rank_and_select() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let y: Vec<f64> = serde_json::from_value(data["dataset"]["y"]["values"].clone()).unwrap();
    let labels = y
        .iter()
        .map(|value| if *value > 1.0 { "wet" } else { "dry" });
    data["dataset"]["y"]["values"] = labels.collect();
    data["dataset"]["y"]["dtype"] = json!("<U3");
    data["dataset"]["task_type"] = json!("classification");
    let logistic = |components: Value| {
        json!([{"class": SCALE}, {"model": {"class": "n4m:models.classification.pls_logistic",
            "params": {"n_components": components}}}])
    };
    let mut recipe =
        json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": logistic(json!({"_or_": [1, 2]}))});
    recipe["selection"] = json!({"metric": "log_loss"});
    let record = run(json!({"dataset": data, "pipeline": recipe})).unwrap();
    let results = &record["results"];
    let best = read_results(results, &json!({"name": "top", "arrays": true})).unwrap();
    assert_eq!(best[0]["rank_metric"], "log_loss");
    assert_eq!(
        results["manifest"]["selected_variant_id"],
        best[0]["variant_id"]
    );
    assert!(best[0]["rank_score"].as_f64() <= best[1]["rank_score"].as_f64());
    let names = best[0]["class_names"].as_array().unwrap();
    let proba: Vec<f64> = serde_json::from_value(best[0]["y_proba"].clone()).unwrap();
    let truth: Vec<f64> = serde_json::from_value(best[0]["y_true"].clone()).unwrap();
    assert_eq!(names.len(), 2);
    let loss = truth
        .iter()
        .zip(proba.chunks(2))
        .map(|(class, row)| -row[*class as usize].ln());
    let loss = loss.sum::<f64>() / truth.len() as f64;
    assert!((best[0]["rank_score"].as_f64().unwrap() - loss).abs() < 1e-12);
    let by_auc = json!({"name": "top", "metric": "roc_auc"});
    assert_eq!(read_results(results, &by_auc).unwrap().len(), 2);
}

#[test]
fn a_recipe_without_folds_says_which_folds_core_made() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = recipe("ridge", "n4m:models.regularized.ridge");
    let record = run(json!({"dataset": data(), "pipeline": ridge})).unwrap();
    let folds = json!({"name": "top", "scope": "folds", "n": null});
    let folds = read_results(&record["results"], &folds).unwrap();
    let mut folds: Vec<_> = folds.iter().map(|row| row["fold_id"].clone()).collect();
    folds.sort_by_key(Value::to_string);
    assert_eq!(folds, ["fold0", "fold1"]);
    let notices = &record["results"]["manifest"]["run"]["notices"];
    assert_eq!(notices.as_array().unwrap().len(), 2, "{notices}");
    assert!(notices[1].as_str().unwrap().contains("no splitter"));
}

#[test]
fn a_recipe_that_fails_in_cross_validation_leaves_the_others() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = recipe("ridge", "n4m:models.regularized.ridge");
    let mut large = recipe("large", "n4m:models.pls.pls_regression");
    large["dsl"]["pipeline"][1]["model"]["params"] = json!({"n_components": 50});
    let datasets = json!([{"dataset": data()}, {"dataset": data()}]);
    let record = json!({"datasets": datasets, "pipelines": [large, ridge]});
    let record = run(record).unwrap();
    let runs = record["runs"].as_array().unwrap();
    let ids = runs.iter().map(|run| &run["results"]["manifest"]["run_id"]);
    assert_eq!(ids.collect::<Vec<_>>(), ["run:many.2", "run:many.4"]);
    let failed = record["failed"].as_array().unwrap();
    let places = failed
        .iter()
        .map(|pair| (&pair["dataset"], &pair["pipeline"]));
    let expected = [(&json!(0), &json!(0)), (&json!(1), &json!(0))];
    assert_eq!(places.collect::<Vec<_>>(), expected);
    let message = failed[0]["message"].as_str().unwrap();
    assert!(
        message.starts_with("pipelines[0] on datasets[0]: "),
        "{message}"
    );
    assert!(message.contains("pls_regression"), "{message}");
    let warning = record["warnings"][0].as_str().unwrap();
    let start =
        "2 of 4 recipes failed and are not in the comparison: pipelines[0] on datasets[0] (";
    assert!(warning.starts_with(start), "{warning}");
    assert!(
        warning.contains(failed[0]["error"].as_str().unwrap()),
        "{warning}"
    );

    // The first error is the one of the call when nothing worked.
    let record = json!({"datasets": [{"dataset": data()}], "pipelines": [large]});
    assert_eq!(run(record).unwrap_err().message, message);
}

#[test]
fn an_error_says_whether_the_recipe_is_wrong_or_not_supported_yet() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = recipe("ridge", "n4m:models.regularized.ridge");
    let mut wrong = ridge.clone();
    wrong["dsl"]["pipeline"][1]["model"]["params"] = json!({"alfa": 1.0});
    let unknown = recipe("unknown", "n4m:models.no_such_model");
    // More variants than a run can hold.
    let mut large = ridge.clone();
    large["dsl"]["pipeline"][1]["model"]["params"] = json!({"alpha": {"_range_": [1, 20_000]}});
    for (recipe, unsupported) in [(large, true), (wrong, false), (unknown, false)] {
        let error = run(json!({"dataset": data(), "pipeline": recipe})).unwrap_err();
        assert_eq!(error.unsupported, unsupported, "{error}");
        // The kind stays when the recipe is one of several.
        let several = json!({"datasets": [{"dataset": data()}], "pipelines": [ridge, recipe]});
        let error = run(several).unwrap_err();
        assert_eq!(error.unsupported, unsupported, "{error}");
        let place = "pipelines[1] on datasets[0]: ";
        assert!(error.message.starts_with(place), "{error}");
    }
    for (record, expected) in [
        (json!({"datasets": [], "pipelines": [ridge]}), "`datasets`"),
        (json!({"pipelines": [ridge]}), "`datasets`"),
        (
            json!({"datasets": [{"dataset": data(), "pipeline": ridge}], "pipelines": [ridge]}),
            "in `pipelines`",
        ),
        (
            json!({"datasets": [{"dataset": data()}], "pipelines": [ridge], "folds": []}),
            "an item of `datasets`",
        ),
    ] {
        let error = run(record).unwrap_err();
        assert!(error.message.contains(expected), "{error}");
        assert!(!error.unsupported);
    }
}

#[test]
fn each_recipe_gets_the_budget_of_the_call() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = |id| recipe(id, "n4m:models.regularized.ridge");
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("first.json");
    std::fs::write(&file, ridge("a").to_string()).unwrap();
    let alone = run(json!({"datasets": [{"dataset": data()}], "pipeline": file})).unwrap();
    assert_eq!(alone["results"]["manifest"]["run"]["pipeline"], "a");
    let request = json!({
        "datasets": [{"dataset": data()}], "pipeline": [file, ridge("b")],
        "tuning": {"n_trials": 2, "seed": 3, "space": {"model.alpha": [0.125, 8.0]}}
    });
    let answer = run(request).unwrap();
    let runs = answer["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 2);
    for (run, name) in runs.iter().zip(["a", "b"]) {
        let facts = &run["results"]["manifest"]["run"];
        assert_eq!(facts["pipeline"], name);
        assert_eq!(facts["searches"][0]["trials"].as_array().unwrap().len(), 2);
    }
}

#[test]
fn an_empty_pipeline_names_the_missing_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let valid = json!([{"model":{"class":"n4m:models.regularized.ridge"}}]);
    for request in [
        json!({"dataset":data(),"pipeline":[]}),
        json!({"dataset":data(),"pipeline":{"pipeline":[]}}),
        json!({"datasets":[{"dataset":data()}],"pipelines":[[],valid]}),
    ] {
        let error = run(request).unwrap_err().to_string();
        assert!(
            error.contains("the pipeline is empty: write at least a model step"),
            "{error}"
        );
    }
}
