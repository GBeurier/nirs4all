use super::*;
use crate::native_workspace::runs::tests::cells;
use crate::run_store::tests::{data, SCALE};
use crate::test_results::{numbers, score_of, Run};

fn recipe(id: &str, model: &str) -> Value {
    let dsl = json!({"id": id, "pipeline": [{"class": SCALE}, {"model": {"class": model}}]});
    json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl})
}

fn run(record: Value) -> Result<Run, RunError> {
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    crate::test_results::run(&record, "spectra", library.as_ref(), "run:many")
}

/// The models of a run in the order of this score, or of the one that chose them.
fn sorted(by: Option<&str>) -> Value {
    json!([{"op": "sort", "by": by}])
}

fn table(columns: &[&str]) -> Value {
    json!({"what": "table", "columns": columns})
}

/// The position of the model that the run of one recipe chose.
fn chosen(run: &Run) -> u32 {
    run.store().selection.as_ref().unwrap().chosen.unwrap()
}

#[test]
fn each_recipe_runs_on_each_dataset_which_has_its_own_ranking() {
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
    assert_eq!(record.0.runs.len(), 4);
    let stores = &record.0.stores;
    let named = stores.iter().map(|store| {
        let run = &store.run;
        (run.dataset.as_str(), run.name.as_str())
    });
    let own = data()["dataset"]["name"].as_str().unwrap().to_owned();
    let own = own.as_str();
    assert_eq!(
        named.collect::<Vec<_>>(),
        [
            (own, "ridge"),
            (own, "pls"),
            ("other", "ridge"),
            ("other", "pls")
        ]
    );
    // Each pair gives the numbers that it gives alone.
    let alone = run(json!({"dataset": other, "pipeline": pls})).unwrap();
    assert_eq!(alone.store().scores, stores[3].scores);
    // Each dataset has its own ranking.
    let ranked = record
        .ask(sorted(None), table(&["id", "dataset", "cv.rmse"]))
        .unwrap();
    assert_eq!(cells(&ranked, "dataset"), [own, own, "other", "other"]);
    let scores = numbers(&cells(&ranked, "cv.rmse").into());
    for (pair, stores) in scores.chunks(2).zip(stores.chunks(2)) {
        let mut separate = [0, 1].map(|at| score_of(&stores[at], 0, "cv.rmse").unwrap());
        separate.sort_by(f64::total_cmp);
        assert_eq!(pair, separate);
    }
    let ids = cells(&ranked, "id");
    let each = json!([{"op": "top", "n": 1, "each": "dataset"}]);
    let each = record.ask(each, table(&["id"])).unwrap();
    assert_eq!(cells(&each, "id"), [ids[0].clone(), ids[2].clone()]);
    // Errors of two datasets have no common winner.
    let error = record.ask(json!([]), json!({"what": "best"})).unwrap_err();
    assert!(error.contains("each=\"dataset\""), "{error}");
    let one = json!([{"op": "filter", "where": {"dataset": "other"}}, {"op": "top", "n": 1}]);
    let one = record.ask(one, json!({"what": "models"})).unwrap();
    let one = &one.record["models"][0];
    assert_eq!((&one["id"], &one["dataset"]), (&ids[2], &json!("other")));
    assert!(one["scores"]["cv.rmse"].is_number());
    let report = record.ask(json!([]), json!({"what": "report"})).unwrap();
    assert_eq!(cells(&report, "id"), ids);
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
    assert_eq!(runs.0.runs.len(), 2);
    for (run, store) in runs.0.runs.iter().zip(&runs.0.stores) {
        assert!(run.models.is_empty() && run.rows.is_some());
        assert!(store.models.is_empty() && store.failures.is_empty());
    }
    // Each recipe has its line, with no model.
    let lines = runs.ask(json!([]), json!({"what": "runs"})).unwrap();
    assert_eq!(cells(&lines, "n_models"), [0, 0]);
    let one = run(json!({"dataset": data(), "pipeline": scale})).unwrap();
    let line = one.ask(json!([]), json!({"what": "runs"})).unwrap();
    assert_eq!(cells(&line, "n_models"), [0]);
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
    let names = record.0.stores.iter().map(|store| &store.run.dataset);
    let expected = [own.clone(), format!("{own}_2"), format!("{own}_3")];
    assert!(names.eq(&expected));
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
    let models = table(&["name"]);
    let error = record.ask(sorted(None), models.clone()).unwrap_err();
    assert!(error.contains("`cv.rmse` and `cv.mae`"), "{error}");
    let ranked = record.ask(sorted(Some("rmse")), models).unwrap();
    assert_eq!(ranked.tables[0].rows, 2);
}

/// The accuracy for other classes answers another question. Each run has its own best model.
#[test]
fn recipes_that_cut_the_target_into_other_classes_have_no_common_best_one() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let cut = |id: &str, step: Value| {
        let model = json!({"class": "n4m:models.classification.pls_lda"});
        let steps = json!([{"y_processing": step}, {"model": model}]);
        json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"id": id, "pipeline": steps}})
    };
    let bins = |bins: usize| {
        json!({"class": "n4m:preprocessing.resampling.kbins_discretizer",
            "params": {"n_bins": bins, "strategy": "quantile"}})
    };
    // Both give two classes, with the numbers 0 and 1.
    let at = |point: f64| {
        json!({"class": "n4m:preprocessing.resampling.range_discretizer",
            "params": {"edges": [point]}})
    };
    let both = |one: Value, other: Value| {
        let pipelines = json!([cut("one", one), cut("other", other)]);
        run(json!({"datasets": [{"dataset": data()}], "pipelines": pipelines})).unwrap()
    };
    let best = json!({"what": "best"});
    for (one, other) in [(bins(2), bins(3)), (at(1.0), at(2.5))] {
        let mixed = both(one, other);
        let error = mixed
            .ask(sorted(None), json!({"what": "table"}))
            .unwrap_err();
        assert!(error.contains("do not compare"), "{error}");
        assert!(mixed.ask(json!([]), best.clone()).is_err());
        for store in &mixed.0.stores {
            let own = crate::ask::Results::of_call(vec![store.clone()]);
            let question = json!({"select": [], "ask": best}).to_string();
            let own = crate::ask::ask_json(&own, &question).unwrap().record;
            let score = &store.selection.as_ref().unwrap().score;
            assert!(own["models"][0]["scores"][score].is_number());
        }
    }
    both(bins(2), bins(2)).ask(json!([]), best).unwrap();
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
    let plain = ran(&recipe).unwrap();
    let by_sep = plain.ask(sorted(Some("cv.sep")), table(&["id", "cv.sep", "cv.bias"]));
    let by_sep = by_sep.unwrap();
    let (seps, biases) = (cells(&by_sep, "cv.sep"), cells(&by_sep, "cv.bias"));
    assert_eq!(seps.len(), 2);
    assert!(seps[0].as_f64() <= seps[1].as_f64());
    for (at, model) in cells(&by_sep, "id").iter().enumerate() {
        let line = plain.line(json!({"model": model, "fold": "folds"}));
        let errors = numbers(&line["predicted"]).into_iter();
        let errors = errors.zip(numbers(&line["measured"])).map(|(p, t)| p - t);
        let errors = errors.collect::<Vec<_>>();
        let mean = errors.iter().sum::<f64>() / errors.len() as f64;
        let squares = errors.iter().map(|error| (error - mean).powi(2));
        let sep = (squares.sum::<f64>() / errors.len() as f64).sqrt();
        assert!((seps[at].as_f64().unwrap() - sep).abs() < 1e-12);
        assert!((biases[at].as_f64().unwrap() - mean).abs() < 1e-12);
    }
    let error = plain.ask(sorted(Some("roc_auc")), table(&["id"]));
    let error = error.unwrap_err();
    assert!(error.contains("`cv.roc_auc`"), "{error}");
    for (metric, shown) in [
        ("rpd", "rpd"),
        ("sep", "sep"),
        ("median_absolute_error", "median_ae"),
    ] {
        recipe["selection"] = json!({"metric": metric});
        let run = ran(&recipe).unwrap();
        let store = run.store();
        let score = format!("cv.{shown}");
        assert_eq!(store.selection.as_ref().unwrap().score, score);
        let best = plain.ask(sorted(Some(metric)), table(&["variant", &score]));
        let best = best.unwrap();
        let model = &store.models[chosen(&run) as usize];
        assert_eq!(cells(&best, "variant")[0], *model.variant);
        assert_eq!(cells(&best, &score)[0], run.score(&score));
        assert!(run.score(&format!("test.{shown}")).is_finite());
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
    let store = record.store();
    assert_eq!(store.selection.as_ref().unwrap().score, "cv.log_loss");
    let best = record.ask(sorted(None), table(&["id", "cv.log_loss"]));
    let best = best.unwrap();
    let ids = cells(&best, "id");
    assert_eq!(ids[0], *store.models[chosen(&record) as usize].id);
    let losses = numbers(&cells(&best, "cv.log_loss").into());
    assert!(losses[0] <= losses[1]);
    let line = record.line(json!({"model": ids[0], "fold": "folds"}));
    let names = line["probabilities"]["classes"].as_array().unwrap();
    assert_eq!(names.len(), 2);
    let rows = line["probabilities"]["values"].as_array().unwrap();
    let measured = line["measured"].as_array().unwrap();
    let loss = measured.iter().zip(rows).map(|(class, row)| {
        let at = names.iter().position(|name| name == class).unwrap();
        -row[at].as_f64().unwrap().ln()
    });
    let loss = loss.sum::<f64>() / measured.len() as f64;
    assert!((losses[0] - loss).abs() < 1e-12);
    let by_auc = record.ask(sorted(Some("roc_auc")), table(&["id"]));
    assert_eq!(by_auc.unwrap().tables[0].rows, 2);
}

#[test]
fn a_recipe_without_folds_says_which_folds_core_made() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = recipe("ridge", "n4m:models.regularized.ridge");
    let record = run(json!({"dataset": data(), "pipeline": ridge})).unwrap();
    let store = record.store();
    let folds = store.folds.iter().map(|fold| fold.name.as_str());
    assert_eq!(folds.collect::<Vec<_>>(), ["fold0", "fold1"]);
    let notices = &store.run.notices;
    assert_eq!(notices.len(), 2, "{notices:?}");
    assert!(notices[1].contains("no splitter"));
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
    let worked = |works: bool| {
        let runs = record.0.runs.iter().zip(&record.0.stores);
        let runs = runs.filter(move |(run, _)| run.models.is_empty() != works);
        runs.map(|(_, store)| store.run.id.as_str())
            .collect::<Vec<_>>()
    };
    assert_eq!(worked(true), ["run:many.2", "run:many.4"]);
    assert_eq!(worked(false), ["run:many.1", "run:many.3"]);
    let failed = &record.0.failed;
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
    // The results say so too, after they were saved and read again.
    let results = crate::open_results::OpenResults::of_run(record.0.clone());
    let place = tempfile::tempdir().unwrap();
    let saved = place.path().join("results");
    results.save(&saved).unwrap();
    let read = crate::open_results::OpenResults::open(&saved).unwrap();
    for results in [
        &results,
        &read,
        &crate::open_results::OpenResults::join(&[&read]),
    ] {
        let ask = |what: &str| {
            let question = json!({"ask": {"what": what}});
            results
                .ask(&serde_json::from_value(question).unwrap())
                .unwrap()
        };
        let told = ask("facts").record["warnings"].clone();
        assert!(told
            .as_array()
            .unwrap()
            .contains(&json!(record.0.warnings[0])));
        assert_eq!(ask("failures").tables[0].rows, 2);
    }
    let warning = &record.0.warnings[0];
    let start =
        "2 of 4 recipes failed and are not in the comparison: pipelines[0] on datasets[0] (";
    assert!(warning.starts_with(start), "{warning}");
    assert!(
        warning.contains(failed[0]["error"].as_str().unwrap()),
        "{warning}"
    );

    // The results tell the failures, also after their folder is opened again.
    let folder = tempfile::tempdir().unwrap();
    let place = folder.path().join("results");
    crate::run_folder::save(&record.0, &place).unwrap();
    let asked = json!({"select": [], "ask": {"what": "failures"}});
    for results in [record.0.results(), crate::run_folder::open(&place).unwrap()] {
        let answer = crate::ask::ask_json(&results, &asked.to_string()).unwrap();
        assert_eq!(cells(&answer, "run"), ["run:many.1", "run:many.3"]);
        assert_eq!(cells(&answer, "stage"), ["recipe", "recipe"]);
        assert_eq!(cells(&answer, "message")[0], message);
        assert_eq!(results.stores[0].run.warnings, [message]);
        assert_eq!(results.stores[0].run.name, "large");
        assert!(results.stores[1].run.warnings.is_empty());
    }

    // The first error is the one of the call when nothing worked.
    let record = json!({"datasets": [{"dataset": data()}], "pipelines": [large]});
    assert_eq!(run(record).unwrap_err().message, message);
}

/// What to keep of each run is beside `datasets`, as the options of a run are.
#[test]
fn a_call_says_once_what_each_run_keeps() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = recipe("ridge", "n4m:models.regularized.ridge");
    let pls = recipe("pls", "n4m:models.pls.pls_regression");
    let mut asked = json!({"datasets": [{"dataset": data()}], "pipelines": [ridge, pls],
        "keep_predictions": "all", "keep_models": "all"});
    let record = run(asked.clone()).unwrap();
    for (one, store) in record.0.runs.iter().zip(&record.0.stores) {
        let train = |line: &Value| line["partition"] == "train" && line["fold"] == "fold0";
        assert!(crate::test_results::lines(store).iter().any(train));
        let bundle = &one.models[0].package().unwrap().execution_bundle;
        let mut artifacts = bundle.refit_artifacts.iter();
        assert!(artifacts.any(|artifact| artifact.fold_id.is_some()));
    }
    asked["datasets"][0]["keep_models"] = json!("refit");
    let error = run(asked).unwrap_err();
    let expected = "datasets[0]: keep_models were given twice";
    assert!(error.message.contains(expected), "{error}");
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
    assert_eq!(alone.store().run.name, "a");
    let request = json!({
        "datasets": [{"dataset": data()}], "pipeline": [file, ridge("b")],
        "tuning": {"n_trials": 2, "seed": 3, "space": {"model.alpha": [0.125, 8.0]}}
    });
    let answer = run(request).unwrap();
    let stores = &answer.0.stores;
    assert_eq!(stores.len(), 2);
    for (store, name) in stores.iter().zip(["a", "b"]) {
        assert_eq!(store.run.name, name);
        assert_eq!(store.searches[0].trials.len(), 2);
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
