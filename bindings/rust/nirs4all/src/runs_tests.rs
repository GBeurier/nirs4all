use super::*;
use crate::pipeline_workflow::run_pipeline;
use crate::results_read::read_results;
use crate::run_result::tests::{data, SCALE};

fn recipe(id: &str, model: &str) -> Value {
    let dsl = json!({"id": id, "pipeline": [{"class": SCALE}, {"model": {"class": model}}]});
    json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl})
}

fn run(record: Value) -> Result<Value, RunError> {
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    run_pipeline(&record, "spectra", library.as_ref(), "run:many")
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
    let mut two_splits = ridge.clone();
    let split = json!({"split": "n4m:splitters.kennard_stone"});
    two_splits["dsl"]["pipeline"] = json!([split, split, ridge["dsl"]["pipeline"][1]]);
    for (recipe, unsupported) in [(two_splits, true), (wrong, false), (unknown, false)] {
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
