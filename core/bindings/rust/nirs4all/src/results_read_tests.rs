//! Numbers by hand: every score is computed again here from the rows beside it.
use super::*;
use crate::run_result::tests::{data, numbers, ridges, rmse, run, stored, SCALE, TEST};

fn ask(results: &Value, request: Value) -> Result<Vec<Value>, String> {
    read_results(results, &request)
}

fn rows(results: &Value, filters: Value) -> Vec<Value> {
    ask(
        results,
        json!({"name": "query", "filters": filters, "arrays": true}),
    )
    .unwrap()
}

#[test]
fn a_ranking_reads_the_validation_rows_unless_the_test_is_named() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let results = run(ridges(), &data())["results"].clone();
    let selected = &results["manifest"]["selected_variant_id"];
    let top = |request: Value| {
        let mut request = request;
        request["name"] = json!("top");
        ask(&results, request)
    };
    let best = top(json!({})).unwrap();
    assert_eq!(best.len(), 2);
    assert!(best[0]["refit_context"].is_null());
    assert_eq!(&best[0]["variant_id"], selected);
    assert!(best[0]["rank_score"].as_f64() < best[1]["rank_score"].as_f64());
    assert!(best
        .iter()
        .all(|row| row["fold_id"] == "avg" && row["rank_partition"] == "val"));
    let ridge = &results["manifest"]["run"]["models"][best[0]["model_id"].as_str().unwrap()];
    assert!(ridge["params"].is_object() && best[0]["params"] == ridge["params"]);
    // R2 goes the other way, and an alias names the same metric.
    let by_r2 = top(json!({"metric": "r2_score", "n": 1})).unwrap();
    assert_eq!((by_r2.len(), &by_r2[0]["variant_id"]), (1, selected));
    let reversed = top(json!({"ascending": false, "n": 1})).unwrap();
    assert_ne!(&reversed[0]["variant_id"], selected);
    // Other rows: the folds of both variants, or the one refitted model.
    assert_eq!(top(json!({"scope": "folds"})).unwrap().len(), 6);
    let grouped = top(json!({"scope": "folds", "group_by": ["fold_id"], "n": 1})).unwrap();
    let folds = grouped.iter().map(|row| row["fold_id"].as_str().unwrap());
    assert_eq!(
        folds.collect::<BTreeSet<_>>(),
        BTreeSet::from(["f0", "f1", "f2"])
    );
    // The rows of a partition are those that give its scores.
    for scope in ["cv", "folds"] {
        for partition in ["train", "test"] {
            let request = json!({"scope": scope, "partition": partition, "arrays": true});
            let rows = top(request).unwrap();
            assert_eq!(rows.len(), if scope == "cv" { 2 } else { 6 });
            for row in rows {
                assert_eq!(row["partition"], partition);
                let score = row["rank_score"].as_f64().unwrap();
                assert!((score - rmse(&row)).abs() < 1e-12, "{score}");
            }
        }
    }
    for partition in ["train", "test"] {
        let request = json!({"scope": "refit", "partition": partition, "arrays": true});
        let refit = top(request).unwrap();
        assert_eq!(
            (refit.len(), &refit[0]["partition"]),
            (1, &json!(partition))
        );
        let score = refit[0]["rank_score"].as_f64().unwrap();
        assert!((score - rmse(&refit[0])).abs() < 1e-12, "{score}");
    }
    for (request, expected) in [
        (json!({"metric": "accuracy"}), "no row has the metric"),
        (json!({"metric": "bias"}), "has no direction"),
        (json!({"group_by": ["colour"]}), "no field `colour`"),
        (json!({"score": 1}), "unknown field"),
    ] {
        let error = top(request).unwrap_err();
        assert!(error.contains(expected), "{error}");
    }

    // Extreme test targets change the test scores, not the order.
    let mut other = data();
    for row in TEST {
        other["dataset"]["y"]["values"][row] = json!(1e6);
    }
    let other = run(ridges(), &other)["results"].clone();
    let order = |results: &Value, partition: &str| {
        let request = json!({"name": "top", "partition": partition});
        let rows = ask(results, request).unwrap();
        rows.iter()
            .map(|row| (row["variant_id"].clone(), row["rank_score"].clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(order(&results, "val"), order(&other, "val"));
    assert_ne!(order(&results, "test"), order(&other, "test"));
}

/// The average row over the folds of one model, without arrays.
/// The PCA gives three columns to the PLS, and the ridge reads the seven of the dataset.
#[test]
fn a_row_has_the_number_of_columns_that_its_model_reads() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let pca = json!({"class": "n4m:preprocessing.feature_selection.flexible_pca", "params": {"n_components": 3}});
    let pls =
        json!({"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 2}}});
    let ridge = json!({"model": {"class": "n4m:models.regularized.ridge"}});
    let results = run(json!([{"branch": [[pca, pls], [ridge]]}]), &data())["results"].clone();
    let found = rows(&results, json!({}));
    let found = found.iter().map(|row| {
        let model = row["model_name"].as_str().unwrap().to_owned();
        (model, row["n_features"].as_u64())
    });
    let expected = [("pls_regression", 3), ("ridge", 7)];
    let expected = expected.map(|(name, columns)| (name.to_owned(), Some(columns)));
    assert_eq!(found.collect::<BTreeSet<_>>(), BTreeSet::from(expected));
}

fn average_row(model: &str, score: Option<f64>) -> Value {
    json!({
        "dataset": "d", "config_name": model, "variant_id": model, "model_name": model,
        "partition": "val", "fold_id": "avg", "refit_context": "", "sample_ids": null,
        "y_true_shape": [2, 1], "y_pred_shape": [2, 1], "y_proba_shape": [],
        "arrays_present": true, "scored_rows": "the same two", "val_score": score, "test_score": null, "train_score": null,
        "scores": {"val": score.map_or(json!({}), |score| json!({"rmse": score}))},
        "metric": "rmse", "task_type": "regression", "target_width": 1, "target_names": ["y"]
    })
}

#[test]
fn two_runs_with_the_same_two_models_keep_all_four_keys() {
    let run = |id| {
        json!({
            "manifest": {"run_id": id, "run": {"metric":"rmse"}}, "score_set": {},
            "predictions": [average_row("ridge",Some(0.5)), average_row("pls",Some(0.25))]
        })
    };
    let models = ask(&json!([run("a"), run("b")]), json!({"name":"models"})).unwrap();
    let keys = models.iter().map(|row| row["model_key"].as_str().unwrap());
    assert_eq!(keys.collect::<BTreeSet<_>>().len(), 4);
}

#[test]
fn a_model_without_a_score_has_no_rank_and_equal_scores_keep_their_order() {
    let models = [
        ("a", None),
        ("b", Some(0.5)),
        ("c", Some(0.25)),
        ("d", Some(0.5)),
    ];
    let predictions = models.map(|(model, score)| average_row(model, score));
    let results = json!({
        "manifest": {"run": {"metric": "rmse"}}, "score_set": {}, "predictions": predictions,
    });
    let best = ask(&results, json!({"name": "top"})).unwrap();
    let order = best.iter().map(|row| row["model_name"].as_str().unwrap());
    assert_eq!(order.collect::<Vec<_>>(), ["c", "b", "d"]);
    let rows = ask(
        &results,
        json!({"name": "query", "filters": {"model_name": "b"}}),
    )
    .unwrap();
    assert_eq!((rows.len(), &rows[0]["y_pred_shape"]), (1, &json!([2, 1])));
}

/// The error of a recipe on 12 held-out rows says nothing beside a cross-validation error.
#[test]
fn the_recipes_with_folds_rank_before_a_score_of_held_out_rows() {
    let result = |recipe: &str, held_out: bool, score: f64| {
        let run = json!({"metric": "rmse", "pipeline": recipe, "held_out": held_out});
        json!({"manifest": {"run": run}, "score_set": {}, "predictions": [average_row("Ridge", Some(score))]})
    };
    let both = json!([
        result("held", true, 0.3),
        result("folds", false, 1.9),
        result("folds2", false, 1.8)
    ]);
    let ranked = ask(&both, json!({"name": "top"})).unwrap();
    let scores = ranked.iter().map(|row| row["rank_score"].as_f64().unwrap());
    assert_eq!(scores.collect::<Vec<_>>(), [1.8, 1.9, 0.3]);
    let notice = ranked[0]["rank_notice"].as_str().unwrap();
    assert!(
        notice.contains("`folds2` (Ridge), `folds` (Ridge) were scored by cross-validation"),
        "{notice}"
    );
    assert!(notice.contains("`held` (Ridge) on the rows of the partition `val`"));
    // Two scores of the same held-out rows compare.
    let alike = json!([result("a", true, 0.3), result("b", true, 0.2)]);
    let ranked = ask(&alike, json!({"name": "top"})).unwrap();
    assert_eq!(ranked[0]["rank_score"], 0.2);
    assert!(ranked[0].get("rank_notice").is_none());
}

/// A run whose model has these errors on the first samples, with its final model.
fn run_with_errors(recipe: &str, missing: usize, errors: &[f64]) -> Value {
    let ids = (0..errors.len()).map(|row| format!("s{row}"));
    let squares = errors.iter().map(|error| error * error).sum::<f64>();
    let mut row = average_row(recipe, Some((squares / errors.len() as f64).sqrt()));
    row["sample_ids"] = ids.collect();
    row["scored_rows"].take();
    row["score_links"] = json!({"val": {"purpose": "measurement", "report": {
        "producer_node": recipe, "producer_port": "oof", "partition": "validation",
        "fold_id": "avg", "variant_id": recipe, "level": "sample",
    }}});
    row["sample_indices"] = (0..errors.len()).collect();
    row["y_true"] = json!(vec![0.0; errors.len()]);
    row["y_pred"] = json!(errors);
    for shape in ["y_true_shape", "y_pred_shape"] {
        row[shape] = json!([errors.len(), 1]);
    }
    let mut last = average_row(recipe, row["val_score"].as_f64());
    last["fold_id"] = json!("final");
    last["partition"] = json!("test");
    last["score_links"] = row["score_links"].clone();
    let mut run = json!({"metric": "rmse", "pipeline": recipe});
    if missing > 0 {
        run["unpredicted_rows"] = json!(missing);
    }
    let manifest = json!({"score_links": "dag-ml.native-score-links.v1", "run": run});
    json!({"manifest": manifest, "score_set": {}, "predictions": [row, last]})
}

/// The two last rows are hard, and the models of the groups do not predict them. On the six
/// others the plain model has an error of 0.1, and the models of the groups 0.2.
#[test]
fn runs_are_ranked_on_the_rows_that_all_of_them_predict() {
    let groups = run_with_errors("groups", 2, &[0.2; 6]);
    let plain = run_with_errors("plain", 0, &[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 4.0, 4.0]);
    let names = |rows: &[Value]| {
        let names = rows.iter().map(|row| row["model_name"].as_str().unwrap());
        names.map(String::from).collect::<Vec<_>>()
    };
    let expected = ((6.0 * 0.01 + 2.0 * 16.0) / 8.0_f64).sqrt();
    for both in [json!([groups, plain]), json!([plain, groups])] {
        let ranked = ask(&both, json!({"name": "top"})).unwrap();
        assert_eq!(names(&ranked), ["plain", "groups"]);
        // Each score counts all the rows of its recipe.
        assert!((ranked[0]["rank_score"].as_f64().unwrap() - expected).abs() < 1e-12);
        assert_eq!(ranked[1]["rank_score"].as_f64().unwrap(), 0.2);
        // These ones gave the order.
        for (row, common) in ranked.iter().zip([0.1, 0.2]) {
            assert!((row["rank_score_common"].as_f64().unwrap() - common).abs() < 1e-12);
        }
        let notice = ranked[0]["rank_notice"].as_str().unwrap();
        assert!(
            notice.contains("the 6 rows that all of them predict"),
            "{notice}"
        );
        assert!(ranked[0].get("rank_warning").is_none());
        // The final models have the same order.
        let last = ask(&both, json!({"name": "top", "scope": "refit"})).unwrap();
        assert_eq!(names(&last), ["plain", "groups"]);
        let notes = ask(&both, json!({"name": "notes"})).unwrap();
        assert_eq!(notes[0], json!({"warnings": [], "notices": [notice]}));
    }
    // Alone, or beside a run that misses the same rows, nothing changes.
    let alike = json!([groups, run_with_errors("others", 2, &[0.1; 6])]);
    let ranked = ask(&alike, json!({"name": "top"})).unwrap();
    assert_eq!(names(&ranked), ["others", "groups"]);
    assert!(ranked[0].get("rank_notice").is_none());
    assert!(ranked[0].get("rank_score_common").is_none());
    let mut bare = json!([groups, plain]);
    bare[0]["predictions"][0]["arrays_present"] = json!(false);
    let refused = ask(&bare, json!({"name": "top"})).unwrap_err();
    assert!(
        refused.contains("read the results with their arrays"),
        "{refused}"
    );
}

/// These runs as a workspace gives them without arrays.
fn bare(runs: &Value) -> Value {
    let bare = |run: &Value| {
        let rows = results_view(run).unwrap().predictions.into_iter();
        let rows = rows.map(|row| without_arrays(row).unwrap());
        let mut run = run.clone();
        run["predictions"] = rows.collect();
        run
    };
    runs.as_array().unwrap().iter().map(bare).collect()
}

/// The names of the models in the order of a reader, with the notice of its first line.
type Order = (Vec<String>, Option<String>);

fn orders(runs: &Value) -> Vec<Result<Order, String>> {
    let summary = json!({"name": "summary", "by": ["model_name"], "scope": "cv"});
    let workspace_best = json!({"name": "top", "group_by": ["dataset"], "n": 10});
    let requests = [
        json!({"name": "top"}),
        workspace_best,
        json!({"name": "report"}),
        summary,
    ];
    let orders = requests.into_iter().map(|request| {
        let rows = ask(runs, request)?;
        let names = rows
            .iter()
            .map(|row| row["model_name"].as_str().unwrap().to_string());
        Ok((
            names.collect(),
            rows[0]["rank_notice"].as_str().map(String::from),
        ))
    });
    orders.collect()
}

/// `a` misses the row 0 and `b` the row 5: each one has five rows. `b` has the smaller error on its
/// own rows, and `a` on the four that both predict.
#[test]
fn every_reader_gives_one_order_with_and_without_arrays() {
    let run = |recipe: &str, first: usize, errors: &[f64]| {
        let mut run = run_with_errors(recipe, 0, errors);
        let ids = (first..first + errors.len()).map(|row| format!("s{row}"));
        run["predictions"][0]["sample_ids"] = ids.collect();
        // The report reads the scores of the folds alone.
        run["predictions"].as_array_mut().unwrap().truncate(1);
        run
    };
    let mut held = run("held", 6, &[0.3; 3]);
    held["manifest"]["run"]["held_out"] = json!(true);
    let folds = run("folds", 0, &[0.7; 6]);
    let mut oats = run("oats", 0, &[0.01; 6]);
    oats["predictions"][0]["dataset"] = json!("oats");
    let cases = [
        (
            [
                run("a", 1, &[0.6, 0.6, 0.6, 0.6, 1.0]),
                run("b", 0, &[0.0, 0.7, 0.7, 0.7, 0.7]),
            ],
            Some("the 4 rows that all of them predict"),
        ),
        (
            [folds.clone(), held],
            Some("The recipes with folds rank first"),
        ),
        (
            [oats, folds.clone()],
            Some("mixes 2 datasets, whose errors (rmse) are not comparable"),
        ),
        ([run("four", 0, &[0.5; 6]), folds], None),
    ];
    for ([first, second], said) in cases {
        let names = [&first, &second].map(|run| run["predictions"][0]["model_name"].clone());
        for runs in [json!([first, second]), json!([second, first])] {
            let common_rows = said.is_some_and(|said| said.contains("4 rows"));
            for (runs, arrays) in [(runs.clone(), true), (bare(&runs), false)] {
                let pair = names.clone().map(|name| json!({"model_name": name}));
                let pair = ask(&runs, json!({"name": "compare", "rows": pair}));
                if !arrays {
                    let refused = pair.unwrap_err();
                    assert!(
                        refused.contains("read the results with their arrays"),
                        "{refused}"
                    );
                }
                let best = ask(&runs, json!({"name": "best"}));
                if common_rows && !arrays {
                    let refused = orders(&runs).into_iter().map(Result::unwrap_err);
                    for error in refused.chain([best.unwrap_err()]) {
                        assert!(
                            error.contains("read the results with their arrays"),
                            "{error}"
                        );
                    }
                    continue;
                }
                let best = &best.unwrap()[0]["cv"];
                assert_eq!(best["model_name"], names[0]);
                // A host gives its shape to each array that is there.
                assert_eq!(best.get("y_pred").is_some(), arrays);
                for (reader, order) in orders(&runs).into_iter().enumerate() {
                    let (order, notice) = order.unwrap();
                    // The command ranks inside each dataset.
                    let said = said.filter(|said| reader != 1 || !said.contains("datasets"));
                    assert_eq!(json!(order), json!(names));
                    match said {
                        Some(said) => assert!(notice.unwrap().contains(said)),
                        None => assert_eq!(notice, None),
                    }
                }
            }
        }
    }
    // Equal scores keep the order of the runs.
    let equal = json!([run("b", 0, &[0.5; 6]), run("a", 0, &[0.5; 6])]);
    for order in orders(&equal) {
        assert_eq!(order.unwrap().0, ["b", "a"]);
    }
}

/// A model with one run of each kind ranks by its folds, as its best row in `top` does.
#[test]
fn a_summary_does_not_mix_the_scores_of_folds_and_of_held_out_rows() {
    let run = |recipe: &str, held_out: bool, error: f64| {
        let mut run = run_with_errors(recipe, 0, &[error; 4]);
        run["manifest"]["run"]["held_out"] = json!(held_out);
        run
    };
    let runs = json!([
        run("a", false, 0.5),
        run("a", true, 0.9),
        run("b", false, 0.6)
    ]);
    let lines = ask(
        &runs,
        json!({"name": "summary", "by": ["model_name"], "scope": "cv"}),
    );
    let lines = lines.unwrap();
    assert_eq!(
        (&lines[0]["model_name"], &lines[0]["count"]),
        (&json!("a"), &json!(2))
    );
}

/// The same errors for two targets, where some true values are missing. By hand on the six common
/// rows: `fat` counts the rows 0 to 3 and `dry` the rows 2 to 5.
#[test]
fn each_target_is_ranked_on_its_known_values_among_the_common_rows() {
    let run = |recipe: &str, missing: usize, score: f64, fat: &[f64], dry: &[f64]| {
        let mut run = run_with_errors(recipe, missing, fat);
        let row = &mut run["predictions"][0];
        row["val_score"] = json!(score);
        row["scores"]["val"]["rmse"] = json!(score);
        let cells = fat.iter().zip(dry).flat_map(|(fat, dry)| [*fat, *dry]);
        row["y_pred"] = cells.collect();
        row["y_true"] = json!(vec![0.0; 2 * fat.len()]);
        let known = (0..fat.len()).flat_map(|row| [!(4..6).contains(&row), row > 1]);
        row["y_true_mask"] = known.collect();
        for shape in ["y_true_shape", "y_pred_shape"] {
            row[shape] = json!([fat.len(), 2]);
        }
        for row in run["predictions"].as_array_mut().unwrap() {
            row["target_width"] = json!(2);
            row["target_names"] = json!(["fat", "dry"]);
        }
        run
    };
    // The scores that the runs stored count all the rows. The cells of 50 have no true value. Without them, `groups` has 0.2 and 0.3, and `plain` 0.1
    // and 0.2, but the two last rows are hard for it.
    let groups = run(
        "groups",
        2,
        0.25,
        &[0.2, 0.2, 0.2, 0.2, 0.0, 0.0],
        &[0.0, 0.0, 0.3, 0.3, 0.3, 0.3],
    );
    let plain = run(
        "plain",
        0,
        2.3,
        &[0.1, 0.1, 0.1, 0.1, 50.0, 50.0, 4.0, 4.0],
        &[50.0, 50.0, 0.2, 0.2, 0.2, 0.2, 4.0, 4.0],
    );
    for both in [json!([groups, plain]), json!([plain, groups])] {
        let ranked = ask(&both, json!({"name": "top"})).unwrap();
        let names = ranked.iter().map(|row| row["model_name"].as_str().unwrap());
        assert_eq!(names.collect::<Vec<_>>(), ["plain", "groups"]);
        let notice = ranked[0]["rank_notice"].as_str().unwrap();
        assert!(notice.contains("the 6 rows that all of them predict"));
        assert!(
            notice.contains("Rows without a value of a target do not count for this target"),
            "{notice}"
        );
    }
    let views = [&groups, &plain].map(|run| results_view(run).unwrap());
    let rows = views.each_ref().map(|view| (view, &view.predictions[0]));
    let compared = Compared::of(&rows, "val", true).unwrap();
    for (place, expected) in [(0, 0.25), (1, 0.15)] {
        let score = compared
            .score(place, rows[place].1, "rmse")
            .unwrap()
            .unwrap();
        assert!((score - expected).abs() < 1e-12, "{score}");
    }
}

/// The row 5 has no true value for `b` alone, so `b` has no prediction for it. On all its rows `a` has the larger error, and
/// on the five common ones the smaller one.
#[test]
fn a_row_that_one_run_alone_predicts_does_not_choose_the_best_model() {
    let a = run_with_errors("a", 0, &[0.1, 0.1, 0.1, 0.1, 0.1, 4.0]);
    let b = run_with_errors("b", 0, &[0.2; 5]);
    // The same rows, where `b` keeps the row without its true value.
    let mut masked = run_with_errors("b", 0, &[0.2, 0.2, 0.2, 0.2, 0.2, 0.0]);
    masked["predictions"][0]["y_true_mask"] = json!([true, true, true, true, true, false]);
    masked["predictions"][0]["scores"]["val"]["rmse"] = json!(0.2);
    for other in [b, masked] {
        let both = json!([other, a]);
        let best = ask(&both, json!({"name": "best"})).unwrap();
        for answer in ["cv", "final"] {
            assert_eq!(best[0][answer]["model_name"], "a", "{answer}");
        }
        let summary = json!({"name": "summary", "by": ["model_name"], "scope": "cv"});
        for request in [json!({"name": "top"}), summary] {
            let rows = ask(&both, request).unwrap();
            assert_eq!(rows[0]["model_name"], "a");
            for (row, common) in rows.iter().zip([0.1, 0.2]) {
                assert!((row["rank_score_common"].as_f64().unwrap() - common).abs() < 1e-12);
                let notice = row["rank_notice"].as_str().unwrap();
                assert!(
                    notice.contains("the 5 rows that all of them predict"),
                    "{notice}"
                );
            }
        }
        let pair = json!([{"model_name": "a"}, {"model_name": "b"}]);
        let pair = ask(&both, json!({"name": "compare", "rows": pair})).unwrap();
        assert_eq!(
            (&pair[0]["better"], &pair[0]["n_rows"]),
            (&json!("first"), &json!(5))
        );
    }
}

/// The final models have other test rows: a value that changed, one that is missing, or a class
/// that only the test has. The validation rows, which rank, are the same.
#[test]
fn the_target_is_compared_on_the_partition_that_ranks() {
    let run = |recipe: &str, error: f64, truth: [f64; 2], mask: [bool; 2]| {
        let mut run = run_with_errors(recipe, 0, &[error; 3]);
        let last = &mut run["predictions"][1];
        last["score_links"] = json!({"test": {"purpose": "measurement", "report": {
            "producer_node": recipe, "producer_port": "oof", "partition": "test",
            "fold_id": "final", "variant_id": recipe, "level": "sample",
        }}});
        last["scores"]["test"] = json!({"rmse": 1.0});
        (last["sample_ids"], last["sample_indices"]) = (json!(["t0", "t1"]), json!([3, 4]));
        (last["y_true"], last["y_pred"]) = (json!(truth), json!([0.0, 0.0]));
        last["y_true_mask"] = json!(mask);
        run
    };
    let known = run("a", 0.1, [1.0, 1.0], [true; 2]);
    let test = json!({"name": "top", "scope": "refit", "partition": "test"});
    for (other, notice) in [
        (run("b", 0.2, [101.0, 1.0], [true; 2]), "other true values"),
        (
            run("b", 0.2, [0.0, 1.0], [false, true]),
            "the 1 rows that all",
        ),
    ] {
        let both = json!([other, known]);
        assert_eq!(said_of(&both), [None, None, None, None]);
        let best = ask(&both, json!({"name": "best"})).unwrap();
        assert_eq!(best[0]["final"]["model_name"], "a");
        // A ranking by the test scores reads these targets.
        let tested = ask(&both, test.clone()).unwrap();
        let said = tested[0]["rank_notice"].as_str().unwrap();
        assert!(said.contains(notice), "{said}");
    }
    let classes = |recipe: &str, held_out: Value| {
        let mut run = run_with_errors(recipe, 0, &[0.0; 3]);
        run["manifest"]["classification_axes"] = json!([{"schema_version": 1,
            "producer_node": recipe, "producer_port": "oof", "variant_id": recipe,
            "label_type": "str", "label_names": ["dry", "wet"], "held_out_label_names": held_out}]);
        for row in run["predictions"].as_array_mut().unwrap() {
            row["task_type"] = json!("classification");
            row["scores"]["val"] = json!({"accuracy": 1.0});
        }
        run["manifest"]["run"]["metric"] = json!("accuracy");
        run
    };
    let both = json!([classes("a", json!(["cold"])), classes("b", json!([]))]);
    assert_eq!(said_of(&both), [None, None, None, None]);
}

/// A target and its reading as float32 are one target. Nothing else is: two targets that their
/// users gave in float64 compare digit by digit, also when float32 has every value of one of them.
#[test]
fn a_target_read_as_float32_is_the_same_target() {
    let run = |recipe: &str, (truth, dtype): ([f64; 3], &str)| {
        let mut run = run_with_errors(recipe, 0, &[0.1; 3]);
        run["predictions"][0]["y_true"] = json!(truth);
        run["manifest"]["run"]["target_dtype"] = json!(dtype);
        run
    };
    let wide = [-1.879_324_93, 0.1, 2.0];
    let narrow = wide.map(|value| f64::from(value as f32));
    let near = [-1.879_324_93, 0.100_000_000_1, 2.0];
    let far = [narrow[0], narrow[1], 2.000_001];
    let large = |first: f64| ([first, 1e8, 0.0], "float64");
    let (wide, narrow) = ((wide, "float64"), (narrow, "float32"));
    for (left, right, same) in [
        (wide, narrow, true),
        (narrow, wide, true),
        (wide, (near, "float64"), false),
        (wide, (narrow.0, "float64"), false),
        (narrow, (far, "float64"), false),
        (large(99_999_992.0), large(99_999_995.0), false),
    ] {
        for said in said_of(&json!([run("a", left), run("b", right)])) {
            let other = said.is_some_and(|said| said.contains("other true values"));
            assert_eq!(other, !same, "{left:?} {right:?}");
        }
    }
}

/// Two targets that differ do not compare, wherever a run that agrees with both of them stands.
#[test]
fn the_order_of_the_runs_does_not_say_whether_they_compare() {
    let run = |recipe: &str, truth: f64| {
        let mut run = run_with_errors(recipe, 0, &[0.1; 3]);
        run["predictions"][0]["y_true"] = json!([truth, 0.0, 1.0]);
        run
    };
    let mut copy = run("copy", f64::from(0.1_f32));
    copy["manifest"]["run"]["target_dtype"] = json!("float32");
    let doubles = [run("a", 0.1), run("b", 0.1 + 1e-10), copy];
    let classed = |recipe: &str, names: Value| {
        let mut run = run_with_errors(recipe, 0, &[0.0; 3]);
        run["manifest"]["run"]["target_class_names"] = names;
        run
    };
    let classes = [
        classed("a", json!(["dry", "wet"])),
        classed("b", json!(["no", "yes"])),
        classed("numbers", Value::Null),
    ];
    for (runs, reason) in [(doubles, "other true values"), (classes, "other classes")] {
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let runs = json!(order.map(|at| &runs[at]));
            let refused = ask(&runs, json!({"name": "best"})).unwrap_err();
            assert!(refused.contains(reason), "{order:?} {refused}");
        }
    }
}

/// Which of the two values counts would choose the winner.
#[test]
fn a_record_with_a_key_twice_or_with_wrong_lengths_is_refused() {
    let runs = json!([
        run_with_errors("a", 0, &[1.0; 3]),
        run_with_errors("b", 0, &[2.0; 3])
    ]);
    let read = |text: &str| ResultsReader::from_json(text).map(|_| ()).unwrap_err();
    let text = runs.to_string();
    ResultsReader::from_json(&text).unwrap();
    for (once, twice, key) in [
        ("\"rmse\":1.0", "\"rmse\":1.0,\"rmse\":99.0", "rmse"),
        (
            "\"pipeline\":\"a\"",
            "\"pipeline\":\"a\",\"pipeline\":\"b\"",
            "pipeline",
        ),
    ] {
        assert!(text.contains(once), "{text}");
        let error = read(&text.replacen(once, twice, 1));
        assert!(error.contains(&format!("duplicate key `{key}`")), "{error}");
    }
    for (name, value) in [
        ("y_true_mask", json!([])),
        ("y_true_mask", json!([true])),
        ("y_true", json!([0.0])),
        ("y_pred", json!([0.0, 0.0])),
        ("sample_ids", json!(["s0"])),
    ] {
        let mut runs = runs.clone();
        runs[1]["predictions"][0][name] = value;
        let refused = [
            read(&runs.to_string()),
            ask(&runs, json!({"name": "top"})).unwrap_err(),
        ];
        for error in refused {
            assert!(
                error.contains("a row of `b` has") && error.contains(name),
                "{error}"
            );
        }
    }
}

/// Three rows of eight are fewer than half: this run leaves, and the two others keep six rows.
#[test]
fn a_run_with_too_few_common_rows_is_not_ranked() {
    let few = run_with_errors("few", 5, &[0.0; 3]);
    let groups = run_with_errors("groups", 2, &[0.2; 6]);
    let plain = run_with_errors("plain", 0, &[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 4.0, 4.0]);
    let all = json!([few, groups, plain]);
    let ranked = ask(&all, json!({"name": "top"})).unwrap();
    let names = ranked.iter().map(|row| row["model_name"].as_str().unwrap());
    assert_eq!(names.collect::<Vec<_>>(), ["plain", "groups"]);
    let warning = ranked[0]["rank_warning"].as_str().unwrap();
    assert!(
        warning.starts_with("Not ranked: `few` (few) has no prediction for 5 rows"),
        "{warning}"
    );
    let notice = ranked[0]["rank_notice"].as_str().unwrap();
    assert!(notice.contains("the 6 rows"), "{notice}");
    let best = ask(&all, json!({"name": "best"})).unwrap();
    assert_eq!(best[0]["cv"]["model_name"], "plain");
    assert_eq!(best[0]["final"]["model_name"], "plain");
}

/// Inside a run, the training said which variants it did not rank.
#[test]
fn a_variant_that_its_run_did_not_rank_stays_out_of_the_table() {
    let mut run = run_with_errors("groups", 0, &[0.2; 3]);
    let mut plain = run_with_errors("plain", 0, &[1.9; 8]);
    let rows = plain["predictions"].as_array_mut().unwrap().drain(..);
    run["predictions"].as_array_mut().unwrap().extend(rows);
    run["score_set"] = json!({"failed_variants": [{"variant_id": "groups"}]});
    let ranked = ask(&run, json!({"name": "top"})).unwrap();
    assert_eq!(ranked.len(), 1);
    assert_eq!(ranked[0]["variant_id"], "plain");
}

/// An error of one dataset says nothing of the error of another one, whose target has its
/// own unit.
#[test]
fn a_ranking_over_several_datasets_says_that_their_errors_differ() {
    let results = |rows: &[(&str, &str, f64)]| {
        let row = |(dataset, model, score): &(&str, &str, f64)| {
            let mut row = average_row(model, Some(*score));
            row["dataset"] = json!(dataset);
            row
        };
        let rows = rows.iter().map(row).collect::<Vec<_>>();
        json!({"manifest": {"run": {"metric": "rmse"}}, "score_set": {}, "predictions": rows})
    };
    let two = results(&[("corn", "a", 0.5), ("corn", "b", 0.25), ("wheat", "a", 9.0)]);
    let ranked = ask(&two, json!({"name": "top"})).unwrap();
    assert!(ranked.iter().all(|row| {
        let notice = row["rank_notice"].as_str().unwrap();
        notice.contains("mixes 2 datasets, whose errors (rmse) are not comparable")
    }));
    // Inside each dataset the order means something.
    let inside = json!({"name": "top", "n": 1, "group_by": ["dataset"]});
    let inside = ask(&two, inside).unwrap();
    let names = inside
        .iter()
        .map(|row| (&row["dataset"], &row["model_name"]));
    let expected = [("corn", "b"), ("wheat", "a")].map(|(d, m)| (json!(d), json!(m)));
    assert!(names.eq(expected.iter().map(|(d, m)| (d, m))));
    let one = json!({"name": "top", "filters": {"dataset": "corn"}});
    for rows in [inside, ask(&two, one).unwrap()] {
        assert!(rows.iter().all(|row| row.get("rank_notice").is_none()));
    }
}

/// Two runs on datasets that share the name "corn", with the sample names of their rows.
#[test]
fn a_ranking_of_two_datasets_with_one_name_says_so() {
    let run = |recipe, first: f64| {
        let mut run = run_with_errors(recipe, 0, &[0.1, 0.2]);
        run["predictions"][0]["y_true"] = json!([first, 0.0]);
        results_view(&run).unwrap()
    };
    let ranking = serde_json::from_value::<Ranking>(json!({})).unwrap();
    let notice = |second: f64| {
        let ranked = top(&[run("a", 0.0), run("b", second)], &ranking).unwrap();
        assert_eq!(ranked.len(), 2);
        ranked[1].get("rank_notice").map(Value::to_string)
    };
    assert_eq!(notice(0.0), None);
    assert_eq!(notice(-0.0), None);
    let notice = notice(40.0).unwrap();
    assert!(
        notice.contains("give each dataset its own name"),
        "{notice}"
    );
}

/// What `best`, `top`, `compare` and `summary` say of two runs: the refusals of the first and of
/// the third one, and the notices of the others.
fn said_of(runs: &Value) -> [Option<String>; 4] {
    let notice = |request: Value| {
        let rows = ask(runs, request).unwrap();
        assert_eq!(rows.len(), 2);
        rows[0]["rank_notice"].as_str().map(String::from)
    };
    let pair = json!([{"model_name": "a"}, {"model_name": "b"}]);
    [
        ask(runs, json!({"name": "best"})).err(),
        notice(json!({"name": "top"})),
        ask(runs, json!({"name": "compare", "rows": pair})).err(),
        notice(json!({"name": "summary", "by": ["model_name"], "scope": "cv"})),
    ]
}

/// The rows of the two models of a run in two blocks, of which only the second has other values.
#[test]
fn every_block_of_a_run_is_compared_in_any_order() {
    let runs = |other: f64, turned: bool, known: bool| {
        let run = |recipe: &str, first: f64| {
            let mut run = run_with_errors(recipe, 0, &[0.1, 0.2]);
            let mut block = run["predictions"][0].clone();
            block["fold_id"] = json!("macro");
            block["sample_ids"] = json!(["big0", "big1"]);
            block["y_true"] = json!([first, 0.0]);
            block["y_true_mask"] = json!([known, true]);
            let rows = run["predictions"].as_array_mut().unwrap();
            rows.insert(usize::from(!turned), block);
            run
        };
        json!([run("a", 0.0), run("b", other)])
    };
    let top = |runs: &Value| ask(runs, json!({"name": "top"})).unwrap();
    for turned in [false, true] {
        let said = top(&runs(10.0, turned, true));
        assert_eq!(said.len(), 4);
        let notice = said[0]["rank_notice"].as_str().unwrap();
        assert!(notice.contains("other true values"), "{notice}");
        // The target has no value there.
        let said = top(&runs(10.0, turned, false));
        assert!(said[0].get("rank_notice").is_none());
    }
}

#[test]
fn one_rule_says_whether_two_runs_compare() {
    // A run with these class numbers, the names of its classes and the points of its cut.
    let run = |recipe: &str, numbers: [f64; 3], names: Value, points: Value| {
        let mut run = run_with_errors(recipe, 0, &[0.0; 3]);
        run["manifest"]["run"]["cut_points"] = points;
        run["manifest"]["run"]["metric"] = json!("accuracy");
        let node = json!({"schema_version": 1, "producer_node": recipe, "producer_port": "oof",
            "variant_id": recipe, "label_type": "str", "label_names": names});
        run["manifest"]["classification_axes"] = json!([node]);
        for row in run["predictions"].as_array_mut().unwrap() {
            row["task_type"] = json!("classification");
            row["metric"] = json!("accuracy");
            row["val_score"] = json!(0.5);
            row["scores"]["val"] = json!({"accuracy": 0.5});
        }
        run["predictions"][0]["y_true"] = json!(numbers);
        run["predictions"][0]["y_pred"] = json!([0.0, 0.0, 0.0]);
        run
    };
    let two = json!(["dry", "wet"]);
    let one = run("a", [0.0, 1.0, 1.0], two.clone(), Value::Null);
    let cut = run("a", [0.0, 1.0, 1.0], two.clone(), json!([[0.1]]));
    let same = |other: Value| said_of(&json!([one, other]));
    for (said, expected) in [
        (
            same(run("b", [0.0, 1.0, 1.0], two.clone(), Value::Null)),
            None,
        ),
        // The other run gives its classes other numbers.
        (
            same(run(
                "b",
                [1.0, 0.0, 0.0],
                json!(["wet", "dry"]),
                Value::Null,
            )),
            None,
        ),
        (
            same(run("b", [0.0, 1.0, 0.0], two.clone(), Value::Null)),
            Some("have other true values for the same samples of `d`"),
        ),
        (
            same(run("b", [0.0, 1.0, 1.0], json!(["no", "yes"]), Value::Null)),
            Some("have other classes of `d`, [\"dry\",\"wet\"] and [\"no\",\"yes\"]"),
        ),
        (
            same(run("b", [0.0, 1.0, 1.0], two.clone(), json!([[0.1]]))),
            Some("one of them cuts it into classes, and the other one reads it as the dataset"),
        ),
        (
            said_of(&json!([
                cut,
                run("b", [0.0, 1.0, 1.0], two.clone(), json!([[0.5]]))
            ])),
            Some("`a` (a) and `b` (b) cut the target of `d` into other classes"),
        ),
    ] {
        for said in said {
            match expected {
                None => assert_eq!(said, None),
                Some(expected) => assert!(said.as_ref().unwrap().contains(expected), "{said:?}"),
            }
        }
    }
}

/// Another run has its own metric, and the filters leave it out.
#[test]
fn a_summary_reads_the_metric_of_the_rows_that_it_keeps() {
    let mut other = run_with_errors("b", 0, &[0.3; 4]);
    other["manifest"]["run"]["metric"] = json!("mae");
    let both = json!([run_with_errors("a", 0, &[0.2; 4]), other]);
    let summary = |filters: Value| {
        ask(
            &both,
            json!({"name": "summary", "scope": "cv", "filters": filters}),
        )
    };
    let lines = summary(json!({"model_name": "a"})).unwrap();
    assert!((lines[0]["scores"]["rmse"]["mean"].as_f64().unwrap() - 0.2).abs() < 1e-12);
    assert!(summary(json!({"model_name": "c"})).unwrap().is_empty());
    let error = summary(json!({})).unwrap_err();
    assert!(error.contains("different metrics (mae, rmse)"), "{error}");
}

/// A model with the errors 9 and 1 on its two outputs, beside one with the error 2 on fewer rows.
#[test]
fn each_output_of_a_model_has_its_own_place() {
    let mut two = run_with_errors("two", 0, &[1.0; 3]);
    let mut large = run_with_errors("two", 0, &[9.0; 3])["predictions"].take();
    let large = large.as_array_mut().unwrap();
    for row in large.iter_mut() {
        row["score_links"]["val"]["report"]["producer_port"] = json!("large");
    }
    let small = two["predictions"].take();
    let small = small.as_array().unwrap();
    let other = run_with_errors("other", 1, &[2.0; 2]);
    for rows in [[&small[..], &large[..]], [&large[..], &small[..]]] {
        two["predictions"] = json!(rows.concat());
        let both = json!([two, other]);
        for scope in ["cv", "refit"] {
            let ranked = ask(&both, json!({"name": "top", "scope": scope})).unwrap();
            let common = ranked.iter().map(|row| {
                let score = row["rank_score_common"].as_f64();
                (row["output"].as_str().unwrap(), score.unwrap())
            });
            let expected = [("oof", 1.0), ("oof", 2.0), ("large", 9.0)];
            assert_eq!(common.collect::<Vec<_>>(), expected);
        }
        let models = ask(&two, json!({"name": "models"})).unwrap();
        assert_eq!(models[0]["final_entry"]["output"], "oof");
    }
}

/// Without the names of the samples, nobody knows which rows two runs share.
#[test]
fn two_runs_without_the_names_of_their_samples_do_not_rank() {
    let run = |model, rows: usize| {
        let mut row = average_row(model, Some(0.5));
        row["scored_rows"].take();
        row["y_pred_shape"] = json!([rows, 1]);
        row["y_true_shape"] = json!([rows, 1]);
        row["sample_indices"] = json!((0..rows).collect::<Vec<_>>());
        row["y_pred"] = json!(vec![0.0; rows]);
        row["y_true"] = json!(vec![0.0; rows]);
        let results = json!({
            "manifest": {"run": {"metric": "rmse"}}, "score_set": {}, "predictions": [row],
        });
        results_view(&results).unwrap()
    };
    let ranking = serde_json::from_value::<Ranking>(json!({})).unwrap();
    let ranked = |runs: &[NativeResultsView]| top(runs, &ranking);
    for other in [2, 6] {
        let refused = ranked(&[run("a", 6), run("b", other)]).unwrap_err();
        assert!(
            refused.contains("nothing says that the recipes"),
            "{refused}"
        );
    }
    assert_eq!(ranked(&[run("a", 6)]).unwrap().len(), 1);
}

#[test]
fn the_models_and_the_checks_of_a_result() {
    let empty =
        json!({"manifest": {"run": {"metric": "rmse"}}, "score_set": {}, "predictions": []});
    let check = |results: &Value| ask(results, json!({"name": "validate"})).unwrap().remove(0);
    assert_eq!(
        check(&empty),
        json!({"valid": false, "issues": ["no predictions"], "nan_count": 0, "total_count": 0})
    );
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut results = run(ridges(), &data())["results"].clone();
    let count = results["predictions"].as_array().unwrap().len();
    assert_eq!(
        check(&results),
        json!({"valid": true, "issues": [], "nan_count": 0, "total_count": count})
    );
    // Both ridges have one name, and the refitted one is the best of them.
    let models = ask(&results, json!({"name": "models"})).unwrap();
    let best = ask(&results, json!({"name": "best"})).unwrap().remove(0);
    let ridge = &models[0];
    assert_eq!(models.len(), 1);
    assert_eq!(
        (&ridge["cv_entry"], &ridge["final_entry"]),
        (&best["cv"], &best["final"])
    );
    assert_eq!(ridge["cv_score"], best["cv"]["val_score"]);
    assert_eq!(ridge["final_score"], best["final"]["test_score"]);
    results["predictions"][1]["scores"]["val"] = json!({"rmse": null});
    let broken = check(&results);
    assert_eq!(
        (&broken["valid"], &broken["nan_count"]),
        (&json!(false), &json!(1))
    );
    let issue = format!("1 of {count} predictions have a score that is not a number");
    assert_eq!(broken["issues"], json!([issue]));
}

/// Two classes in training and a third one in the test rows only.
/// The true and the predicted value of each sample of a row.
fn cells(row: &Value) -> BTreeMap<String, (f64, f64)> {
    let ids = row["sample_ids"].as_array().unwrap().iter();
    let ids = ids.map(|id| id.as_str().unwrap().to_string());
    let cells = numbers(&row["y_true"])
        .into_iter()
        .zip(numbers(&row["y_pred"]));
    ids.zip(cells).collect()
}

#[test]
fn two_rows_compare_on_the_samples_that_both_predict() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let results = run(ridges(), &data())["results"].clone();
    let averages = rows(&results, json!({"partition": "val", "fold_id": "avg"}));
    let name = |row: &Value| json!({"variant_id": row["variant_id"]});
    let compared = |results: &Value, rows: Value, more: Value| {
        let mut request = json!({"name": "compare", "rows": rows});
        for (key, value) in more.as_object().unwrap() {
            request[key] = value.clone();
        }
        ask(results, request)
    };
    let both = json!([name(&averages[0]), name(&averages[1])]);
    // The same samples: the scores of the two rows.
    let whole = compared(&results, both.clone(), json!({})).unwrap();
    assert_eq!(whole.len(), 1);
    let error = rmse;
    for (side, row) in [("first", &averages[0]), ("second", &averages[1])] {
        let score = whole[0][format!("{side}_score")].as_f64().unwrap();
        assert!((score - error(row)).abs() < 1e-12);
        assert_eq!(whole[0][side]["variant_id"], row["variant_id"]);
    }
    let better = if error(&averages[0]) < error(&averages[1]) {
        "first"
    } else {
        "second"
    };
    assert_eq!(whole[0]["better"], better);

    // Two rows of one group, and a third one that repeats the second, are one sample.
    let places = averages[0]["sample_indices"].as_array().unwrap();
    assert_eq!(whole[0]["n_units"], places.len());
    let mut linked = results.clone();
    let samples = &mut linked["manifest"]["run"]["samples"];
    for (name, rows) in [("group", [0, 1]), ("repetition", [1, 2])] {
        samples[name] = json!(vec![Value::Null; 12]);
        for row in rows {
            samples[name][places[row].as_u64().unwrap() as usize] = json!("leaf");
        }
    }
    let linked = compared(&linked, both.clone(), json!({})).unwrap();
    assert_eq!(linked[0]["n_units"], places.len() - 2);
    assert_eq!(linked[0]["n_rows"], places.len());

    // One row has the samples of a fold only: the other one is scored on these samples.
    let fold = rows(&results, json!({"partition": "val", "fold_id": "f0"}));
    let mut held = name(&fold[0]);
    held["fold_id"] = json!("f0");
    let other = averages
        .iter()
        .find(|row| row["variant_id"] != fold[0]["variant_id"]);
    let other = other.unwrap();
    let part = compared(
        &results,
        json!([held, name(other)]),
        json!({"metric": "mae"}),
    )
    .unwrap();
    let own = cells(&fold[0]);
    let mean = |row: &Value| {
        let cells = cells(row).into_iter();
        let cells = cells.filter(|(id, _)| own.contains_key(id));
        let errors = cells.map(|(_, (truth, made))| (truth - made).abs());
        errors.sum::<f64>() / own.len() as f64
    };
    assert_eq!(part[0]["n_rows"], own.len());
    let difference = part[0]["difference"].as_f64().unwrap();
    assert!((difference - (mean(&fold[0]) - mean(other))).abs() < 1e-12);

    let test = json!({"partition": "test"});
    for (rows, more, expected) in [
        (json!([{}, {}]), json!({}), "to name one"),
        (json!([{}]), json!({}), "two rows or more"),
        (
            both.clone(),
            json!({"metric": "bias"}),
            "no metric with a best direction",
        ),
        (
            json!([{"model_name": "other"}, {}]),
            json!({}),
            "no row has model_name=\"other\"",
        ),
        (both, test, "no row has"),
    ] {
        let error = compared(&results, rows, more).unwrap_err();
        assert!(error.contains(expected), "{error}");
    }

    // The table of the groups: the mean and the population spread over the folds.
    let request = json!({"name": "summary", "by": ["variant_id"], "metrics": ["rmse", "r2"]});
    let table = ask(&results, request).unwrap();
    assert_eq!(table.len(), 2);
    let selected = &results["manifest"]["selected_variant_id"];
    assert_eq!(
        (&table[0]["variant_id"], &table[0]["rank"]),
        (selected, &json!(1))
    );
    for line in &table {
        let folds = ["f0", "f1", "f2"].map(|fold| {
            let filters =
                json!({"variant_id": line["variant_id"], "partition": "val", "fold_id": fold});
            error(&rows(&results, filters)[0])
        });
        let mean = folds.iter().sum::<f64>() / 3.0;
        let sd = folds.iter().map(|one| (one - mean).powi(2)).sum::<f64>();
        let sd = (sd / 3.0).sqrt();
        let shown = &line["scores"]["rmse"];
        assert_eq!((&line["count"], &shown["count"]), (&json!(3), &json!(3)));
        assert!((shown["mean"].as_f64().unwrap() - mean).abs() < 1e-12);
        assert!((shown["sd"].as_f64().unwrap() - sd).abs() < 1e-12);
        assert_eq!(shown["max"].as_f64(), folds.into_iter().reduce(f64::max));
        assert!(line["scores"]["r2"]["mean"].is_number());
    }
}

#[test]
fn a_weighted_average_has_the_weight_of_each_fold() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let results = stored(&run(ridges(), &data())["results"]);
    let averages = rows(&results, json!({"partition": "val", "fold_id": "avg"}));
    assert_eq!(averages.len(), 2);
    for average in averages {
        weights_of(&results, json!({"variant_id":average["variant_id"]}));
    }

    let ridge = json!({"model":{"class":"n4m:models.regularized.ridge","params":{"alpha":1.0,"scale_x":false}}});
    let steps =
        json!([{"branch":{"raw":[SCALE,ridge],"flat":["n4m:preprocessing.scatter.snv",ridge]}}]);
    let results = run(steps, &data());
    weights_of(&results["results"], json!({"branch_name":"raw"}));
}

/// Each variant or branch has its own weights.
fn weights_of(results: &Value, selection: Value) {
    let row = |partition: &str, fold: &str| {
        let mut filters = selection.clone();
        filters["partition"] = json!(partition);
        filters["fold_id"] = json!(fold);
        rows(results, filters).remove(0)
    };
    let folds = ["f0", "f1", "f2"];
    // The inverse of the validation errors, which sum to 1.
    let inverse = folds.map(|fold| 1.0 / rmse(&row("val", fold)));
    let total = inverse.iter().sum::<f64>();
    for partition in ["test", "train"] {
        let average = row(partition, "w_avg");
        for (fold, inverse) in folds.iter().zip(inverse) {
            let weight = average["weights"][fold].as_f64().unwrap();
            assert!((weight - inverse / total).abs() < 1e-12);
        }
    }
    let average = row("test", "w_avg");
    let weights = average["weights"].as_object().unwrap();
    let sum = weights.values().map(|w| w.as_f64().unwrap()).sum::<f64>();
    assert!((sum - 1.0).abs() < 1e-12);
    let single = folds.map(|fold| numbers(&row("test", fold)["y_pred"]));
    for (at, value) in numbers(&average["y_pred"]).iter().enumerate() {
        let own = single.iter().zip(inverse);
        let own = own.map(|(row, inverse)| row[at] * inverse / total);
        assert!((value - own.sum::<f64>()).abs() < 1e-12);
        let own = single.iter().zip(folds);
        let own = own.map(|(row, fold)| row[at] * weights[fold].as_f64().unwrap());
        assert!((value - own.sum::<f64>()).abs() < 1e-12);
    }
    // One model holds each validation row out, so that average has no weights.
    for (partition, fold) in [("val", "w_avg"), ("test", "avg"), ("test", "f0")] {
        assert!(row(partition, fold)["weights"].is_null());
    }
}

fn classes(labels: [Value; 3]) -> Value {
    let mut data = data();
    let y = numbers(&data["dataset"]["y"]["values"]);
    let middle = 1.0;
    let label = |(row, y): (usize, &f64)| match row {
        11 => labels[2].clone(),
        _ => labels[usize::from(*y > middle)].clone(),
    };
    let values = y.iter().enumerate().map(label).collect::<Vec<_>>();
    let text = labels[0].is_string();
    data["dataset"]["y"]["dtype"] = json!(if text { "<U9" } else { "int64" });
    data["dataset"]["y"]["values"] = json!(values);
    data["dataset"]["task_type"] = json!("classification");
    data
}

#[test]
fn a_classifier_shows_its_classes_and_probabilities() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = json!([{"class": SCALE}, {"model":
        {"class": "n4m:models.classification.pls_logistic", "params": {"n_components": 1}}}]);
    for (labels, values, names) in [
        (
            [json!(3), json!(7), json!(9)],
            [3.0, 7.0, 9.0],
            ["3", "7", "9"],
        ),
        (
            [json!("dry"), json!("wet"), json!("frozen")],
            [0.0, 1.0, 2.0],
            ["dry", "wet", "frozen"],
        ),
    ] {
        let results = stored(&run(model.clone(), &classes(labels))["results"]);
        let count = |task: &str| rows(&results, json!({"task_type": task})).len();
        assert_eq!(count("multiclass"), rows(&results, json!({})).len());
        assert_eq!(count("binary"), 0);
        for row in rows(&results, json!({})) {
            let partition = row["partition"].as_str().unwrap();
            let (truth, predicted) = (numbers(&row["y_true"]), numbers(&row["y_pred"]));
            let right = truth.iter().zip(&predicted).filter(|(t, p)| t == p).count();
            let accuracy = right as f64 / truth.len() as f64;
            assert!(
                (row["scores"][partition]["accuracy"].as_f64().unwrap() - accuracy).abs() < 1e-12
            );
            assert!(truth.iter().all(|label| values.contains(label)));
            // The model knows the two trained classes; the third is in a test row.
            assert_eq!(truth.contains(&values[2]), partition == "test");
            assert_eq!(row["class_names"], json!(names));
            assert_eq!(row["y_proba_shape"], json!([truth.len(), 2]));
            for (row, label) in numbers(&row["y_proba"]).chunks(2).zip(&predicted) {
                assert!((row[0] + row[1] - 1.0).abs() < 1e-9);
                assert_eq!(*label, values[usize::from(row[1] > row[0])]);
            }
        }
    }
}

#[test]
fn a_filter_by_task_reads_the_number_of_classes() {
    let results = |task: &str, names: Value| {
        let mut row = average_row("a", Some(0.5));
        row["task_type"] = json!(task);
        json!({"manifest": {"run": {"metric": "rmse", "target_class_names": names}},
            "score_set": {}, "predictions": [row]})
    };
    let two = results("classification", json!([["a", "b"], ["c", "d"]]));
    let three = results("classification", json!([["a", "b"], ["c", "d", "e"]]));
    let numbers = results("regression", Value::Null);
    for (wanted, expected) in [
        ("reg", [false, false, true]),
        ("Regression", [false, false, true]),
        ("clf", [true, true, false]),
        ("CLASSIFICATION", [true, true, false]),
        ("binary", [true, false, false]),
        ("multiclass_classification", [false, true, false]),
        ("clustering", [false; 3]),
    ] {
        let found = [&two, &three, &numbers]
            .map(|results| !rows(results, json!({"task_type": wanted})).is_empty());
        assert_eq!(found, expected, "{wanted}");
    }
}

#[test]
fn the_report_names_its_scores_for_two_audiences() {
    let title = |naming, metric, field: &str| names(naming, metric)[field].clone();
    for (naming, metric, cv, test) in [
        (Naming::Nirs, "rmse", "RMSECV", "RMSEP"),
        (Naming::Nirs, "r2", "CV_R2", "Test_R2"),
        (
            Naming::Nirs,
            "balanced_accuracy",
            "CV_BalAcc",
            "Test_BalAcc",
        ),
        (Naming::Nirs, "log_loss", "CV_LogLoss", "Test_LogLoss"),
        (Naming::Ml, "rmse", "CV_Score", "Test_Score"),
        (Naming::Ml, "balanced_accuracy", "CV_Score", "Test_Score"),
    ] {
        assert_eq!(title(naming, metric, "cv_score"), cv);
        assert_eq!(title(naming, metric, "test_score"), test);
    }
    for (naming, mean, average, weighted) in [
        (Naming::Nirs, "MF_Val", "Ens_Test", "W_Ens_Test"),
        (Naming::Ml, "MF_CV", "Ens_Test_Score", "W_Ens_Test_Score"),
    ] {
        assert_eq!(title(naming, "rmse", "cv_fold_mean"), mean);
        assert_eq!(title(naming, "rmse", "test_average"), average);
        assert_eq!(title(naming, "rmse", "test_weighted_average"), weighted);
    }
}

/// A scored row of one output of the model `variant`, with one line of `errors` for each sample.
fn output_row(variant: &str, port: &str, fold: &str, score: f64, errors: &[[f64; 2]]) -> Value {
    let mut row = average_row(variant, None);
    let (role, partition) = match errors {
        [] => ("test", "test"),
        _ => ("val", "validation"),
    };
    (row["partition"], row["fold_id"]) = (json!(role), json!(fold));
    row["score_links"] = json!({role: {"purpose": "measurement", "report": {
        "producer_node": "model", "producer_port": port, "partition": partition,
        "fold_id": fold, "variant_id": variant, "level": "sample",
    }}});
    row[format!("{role}_score")] = json!(score);
    row["scores"] = json!({role: {"rmse": score}});
    row["sample_ids"] = (0..errors.len()).map(|at| format!("s{at}")).collect();
    row["sample_indices"] = (0..errors.len()).collect();
    row["y_true"] = json!(vec![0.0; 2 * errors.len()]);
    row["y_pred"] = json!(errors.concat());
    row["y_true_shape"] = json!([errors.len(), 2]);
    row["y_pred_shape"] = json!([errors.len(), 2]);
    (row["target_width"], row["target_names"]) = (json!(2), json!(["fat", "dry"]));
    row
}

fn report_of(rows: impl Iterator<Item = Value>) -> Vec<Value> {
    let results = json!({
        "manifest": {"score_links": "dag-ml.native-score-links.v1", "run": {"metric": "rmse"}},
        "score_set": {}, "predictions": rows.collect::<Vec<_>>(),
    });
    ask(&results, json!({"name": "report"})).unwrap()
}

/// `a` has the errors 1 and 5 on its two targets, and `b` has 3.2 on both.
#[test]
fn the_rmsecv_of_several_targets_counts_all_their_values_and_does_not_rank() {
    let rows = [
        output_row("b", "oof", "avg", 3.2, &[[3.2, 3.2], [3.2, 3.2]]),
        output_row("a", "oof", "avg", 3.0, &[[1.0, 5.0], [1.0, 5.0]]),
    ];
    let forward = report_of(rows.iter().cloned());
    assert_eq!(forward, report_of(rows.iter().rev().cloned()));
    // The mean of the errors of the targets ranks, as in `top`.
    let scores = forward
        .iter()
        .map(|row| (&row["variant_id"], row["cv_score"].as_f64().unwrap()));
    let [(first, rmsecv), (_, other)] = scores.collect::<Vec<_>>()[..] else {
        panic!("one line for each model")
    };
    assert_eq!(first, "a");
    assert!((rmsecv - 13.0_f64.sqrt()).abs() < 1e-12, "{rmsecv}");
    assert!((other - 3.2).abs() < 1e-12, "{other}");
}

#[test]
fn each_output_of_a_model_keeps_its_scores_in_any_order_of_the_rows() {
    let output = |port, cv, test| {
        let averages = [("avg", test), ("w_avg", test + 0.25)];
        let tests = averages.map(|(fold, score)| output_row("v", port, fold, score, &[]));
        let errors = [[cv, cv]];
        [
            vec![output_row("v", port, "avg", cv, &errors)],
            tests.into(),
        ]
        .concat()
    };
    let mut rows = [output("oof", 0.5, 1.0), output("second", 0.75, 2.0)].concat();
    // Another score for the same average of the second output.
    rows.push(output_row("v", "second", "w_avg", 9.0, &[]));
    let forward = report_of(rows.iter().cloned());
    assert_eq!(forward, report_of(rows.iter().rev().cloned()));
    let scores = forward.iter().map(|row| {
        ["cv_score", "test_average", "test_weighted_average"].map(|name| row[name].as_f64())
    });
    assert_eq!(
        scores.collect::<Vec<_>>(),
        [
            [Some(0.5), Some(1.0), Some(1.25)],
            [Some(0.75), Some(2.0), None]
        ]
    );
}

#[test]
fn the_report_table_has_the_statistics_of_the_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let y = numbers(&data["dataset"]["y"]["values"]);
    let results = run(ridges(), &data)["results"].clone();
    let table = ask(&results, json!({"name": "report"})).unwrap();
    assert_eq!(table.len(), 2);
    let best = &table[0];
    assert_eq!(best["names"]["test_score"], "RMSEP");
    assert_eq!(
        (&best["refit"], &table[1]["refit"]),
        (&json!(true), &json!(false))
    );
    assert_eq!(
        (&best["feature_count"], &table[1]["test_score"]),
        (&json!(7), &Value::Null)
    );
    let selected = json!(best["variant_id"]);
    let score = |fold: &str, partition: &str| {
        let filters = json!({"variant_id": selected, "fold_id": fold, "partition": partition});
        rmse(&rows(&results, filters)[0])
    };
    let mean = (score("f0", "val") + score("f1", "val") + score("f2", "val")) / 3.0;
    for (field, expected) in [
        ("cv_score", score("avg", "val")),
        ("cv_fold_mean", mean),
        ("test_score", score("final", "test")),
        ("test_average", score("avg", "test")),
        ("test_weighted_average", score("w_avg", "test")),
    ] {
        assert!(
            (best[field].as_f64().unwrap() - expected).abs() < 1e-12,
            "{field}"
        );
    }
    let partitions = best["partitions"].as_array().unwrap();
    assert_eq!(partitions.len(), 3);
    let test = partitions
        .iter()
        .find(|row| row["partition"] == "test")
        .unwrap();
    let [low, middle, high] = {
        let mut values = TEST.map(|row| y[row]);
        values.sort_by(f64::total_cmp);
        values
    };
    let mean = (low + middle + high) / 3.0;
    let sd =
        (((low - mean).powi(2) + (middle - mean).powi(2) + (high - mean).powi(2)) / 3.0).sqrt();
    for (field, expected) in [
        ("sample_count", 3.0),
        ("mean", mean),
        ("median", middle),
        ("min", low),
        ("max", high),
        ("sd", sd),
        ("cv", sd / mean),
    ] {
        let value = test["statistics"][field].as_f64().unwrap();
        assert!((value - expected).abs() < 1e-12, "{field}");
    }
}

/// One row with a score of validation, and two targets for each of its 16 samples.
#[test]
fn a_summary_leaves_out_a_model_without_rows_in_the_partition() {
    let mut row = average_row("a", Some(0.5));
    row["fold_id"] = "fold0".into();
    let results = |row: &Value| json!({"manifest": {"run": {"metric": "rmse"}}, "score_set": {}, "predictions": [row]});
    let count = |partition: &str| {
        let request = json!({"name": "summary", "by": ["model_name"], "partition": partition});
        let lines = ask(&results(&row), request).unwrap();
        let counts = lines.iter().map(|line| line["count"].as_u64().unwrap());
        counts.collect::<Vec<_>>()
    };
    assert_eq!((count("val"), count("test")), (vec![1], vec![]));
}

#[test]
fn a_saved_run_is_listed_queried_and_removed() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let record = run(ridges(), &data());
    let folder = tempfile::tempdir().unwrap();
    let artifact = folder.path().join("experiment");
    crate::results::save_run(&record, &artifact).unwrap();
    let root = folder.path().join("workspace");
    let call = |operation: Value| {
        let request = json!({"schema": "nirs4all.native-workspace.v1", "operation": operation});
        crate::native_workspace::execute(&root, &request.to_string(), None)
            .map(|receipt| receipt["result"].clone())
            .map_err(|error| error.to_string())
    };
    let run_id = "run:result-test";
    let created = json!({"schema": "nirs4all.native-workspace.v1",
        "operation": {"name": "create", "project_id": "runs"}});
    let created = crate::native_workspace::execute(&root, &created.to_string(), None).unwrap();
    call(json!({"name": "import_experiment", "artifact": artifact})).unwrap();
    assert_eq!(
        call(json!({"name": "list"})).unwrap()["runs"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    // A view without arrays ranks as the run does.
    let view = call(json!({"name": "query", "run_id": run_id, "arrays": false})).unwrap();
    let top = |results: &Value| ask(results, json!({"name": "top"})).unwrap();
    let ranked = |results: &Value| {
        let place = |row: &Value| (row["variant_id"].clone(), row["rank_score"].clone());
        top(results).iter().map(place).collect::<Vec<_>>()
    };
    assert_eq!(ranked(&view), ranked(&record["results"]));
    let page = call(
        json!({"name": "query_predictions", "run_ids": [run_id], "limit": 9,
        "filters": {"partition": "test", "fold_id": "final"}}),
    )
    .unwrap();
    let block = &page["rows"][0]["prediction"];
    assert_eq!(page["rows"].as_array().unwrap().len(), 1);
    assert_eq!(
        block["y_pred"],
        rows(
            &record["results"],
            json!({"partition": "test", "fold_id": "final"})
        )[0]["y_pred"]
    );
    let workspace = &created["workspace_id"];
    let revision = created["revision"].as_i64().unwrap() + 1;
    let remove = json!({"schema": "nirs4all.native-workspace.v1", "expected_revision": revision,
        "operation": {"name": "remove_run", "run_id": run_id, "workspace_id": workspace}});
    crate::native_workspace::execute(&root, &remove.to_string(), None).unwrap();
    assert!(call(json!({"name": "list"})).unwrap()["runs"]
        .as_array()
        .unwrap()
        .is_empty());
}

/// The sums of the squares and the means of the folds choose two models here. The expected
/// numbers are those of `Ridge` and `KFold(3)` of scikit-learn on the same rows.
#[test]
fn the_folds_of_two_runs_are_summed_up_apart_and_do_not_choose_the_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let targets = [
        6.5, -11.5, -13.5, -3.5, -10.5, -5.5, 3.5, 10.5, 2.5, 3.5, 11.5, 7.5,
    ];
    let experiment = |first: f64, run_id: &str| {
        let mut data = crate::test_fixture::dense_training_record();
        let x = (0..12)
            .map(|row| [f64::from(row) - 6.0])
            .collect::<Vec<_>>();
        data["dataset"]["sources"][0]["array"] =
            json!({"dtype": "float64", "shape": [12, 1], "values": x});
        let mut y = targets;
        y[0] = first;
        data["dataset"]["y"]["values"] = json!(y);
        // `KFold(3)`: each third of the rows is held out once.
        let held = |fold: usize| move |row: &usize| row / 4 == fold;
        let rows = |fold, own: bool| {
            (0..12)
                .filter(move |row| held(fold)(row) == own)
                .collect::<Vec<_>>()
        };
        let folds =
            [0, 1, 2].map(|fold| json!({"train": rows(fold, false), "val": rows(fold, true)}));
        let model = |alpha: f64| json!([{"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": alpha, "scale_x": false}}}]);
        let steps = json!([{"split": {"folds": folds}}, {"branch": {"light": model(0.2), "strong": model(45.0)}}]);
        let record = json!({"dataset": data, "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps}});
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        crate::pipeline_workflow::run(&record, "spectra", library.as_ref(), run_id).unwrap()
            ["results"]
            .take()
    };
    let named = |rows: &[Value], field: &str| -> Vec<String> {
        rows.iter()
            .map(|row| row[field].as_str().unwrap().to_owned())
            .collect()
    };
    let close =
        |found: f64, expected: f64| assert!((found - expected).abs() < 1e-9, "{found} {expected}");
    let results = stored(&experiment(6.5, "run:first"));
    let pooled = ask(&results, json!({"name": "top"})).unwrap();
    assert_eq!(named(&pooled, "branch_name"), ["strong", "light"]);
    for (row, expected) in pooled.iter().zip([7.299506695997571, 7.687155396793591]) {
        close(row["rank_score"].as_f64().unwrap(), expected);
    }
    let folds = ask(&results, json!({"name": "summary"})).unwrap();
    assert_eq!(named(&folds, "branch_name"), ["light", "strong"]);
    for (row, expected) in folds.iter().zip([6.870668263731427, 7.214545991818306]) {
        close(row["scores"]["rmse"]["mean"].as_f64().unwrap(), expected);
    }
    // The second run has the same names, and another target in its first row.
    let both = json!([results, stored(&experiment(11.5, "run:second"))]);
    let folds = ask(
        &both,
        json!({"name": "summary", "by": ["run_id", "branch_name"]}),
    )
    .unwrap();
    let expected = [
        ("run:first", "light", 6.870668263731427),
        ("run:first", "strong", 7.214545991818306),
        ("run:second", "strong", 8.138903375437696),
        ("run:second", "light", 8.15840185018352),
    ];
    assert_eq!(folds.len(), 4);
    for (row, (run, branch, mean)) in folds.iter().zip(expected) {
        assert_eq!(
            (&row["run_id"], &row["branch_name"], &row["count"]),
            (&json!(run), &json!(branch), &json!(3))
        );
        close(row["scores"]["rmse"]["mean"].as_f64().unwrap(), mean);
    }
}

#[test]
fn no_results_have_no_best_rows() {
    assert_eq!(
        ask(&json!([]), json!({"name": "top", "n": 5})).unwrap(),
        Vec::<Value>::new()
    );
}

#[test]
fn scoring_requires_the_same_target_columns_across_runs() {
    // Identical errors of 2 on protein. A perfect second column halves the mean RMSE.
    let mut one = run_with_errors("a", 0, &[2.; 2]);
    one["predictions"][0]["target_names"] = json!(["protein"]);
    for names in [json!(["moisture"]), json!(["protein", "moisture"])] {
        let mut other = run_with_errors("b", 0, &[2.; 2]);
        let row = &mut other["predictions"][0];
        row["target_names"] = names.clone();
        if names.as_array().unwrap().len() == 2 {
            row["target_width"] = json!(2);
            row["y_true"] = json!([0., 0., 0., 0.]);
            row["y_pred"] = json!([2., 0., 2., 0.]);
            row["y_true_shape"] = json!([2, 2]);
            row["y_pred_shape"] = json!([2, 2]);
            row["val_score"] = json!(1.);
            row["scores"]["val"]["rmse"] = json!(1.);
        }
        let both = json!([one, other]);
        for message in said_of(&both) {
            assert!(
                message
                    .as_deref()
                    .is_some_and(|s| s.contains("target columns")),
                "{message:?}"
            );
        }
        let chosen = ask(&both, json!({"name":"best","filters":{"model_name":"a"}})).unwrap();
        assert_eq!(chosen[0]["cv"]["model_name"], "a");
    }
}

#[test]
fn ranking_by_repetition_joins_the_scans() {
    let mut run = run_with_errors("ridge", 0, &[1., 6., 2., 4., 9., 5.]);
    run["predictions"].as_array_mut().unwrap().truncate(1);
    run["predictions"][0]["y_proba"] = json!([]);
    run["predictions"][0]["weights"] = json!([]);
    let leaves = json!(["a", "a", "a", "b", "b", "b"]);
    run["manifest"]["run"]["samples"] = json!({"metadata":{"leaf": leaves}, "repetition":leaves});
    // The scans of each leaf have a different mean and median.
    for by in [json!(true), json!("leaf")] {
        for (method, expected) in [("mean", [3., 6.]), ("median", [2., 5.])] {
            let request = json!({"name":"top", "by_repetition":by, "repetition_method":method, "arrays":true});
            let rows = ask(&run, request).unwrap();
            assert_eq!(numbers(&rows[0]["y_pred"]), expected);
            assert_eq!(rows[0]["rank_score"], rmse(&rows[0]));
        }
    }
    let best = ask(&run, json!({"name":"best","by_repetition":true})).unwrap();
    assert_eq!(numbers(&best[0]["cv"]["y_pred"]), [3., 6.]);
    let query = ask(&run, json!({"name":"query","by_repetition":"leaf"})).unwrap();
    assert_eq!(query[1]["fold_id"], "avg_agg");
    let chart = json!({"chart":"observed_predicted","result":run,
        "options":{"by_repetition":"leaf","repetition_method":"median","scope":"average"}});
    let chart = crate::charts::describe(&serde_json::from_value(chart).unwrap()).unwrap();
    assert!(chart.title.ends_with(", scans joined by leaf"));
    let points = &chart.panels[0].series[0];
    assert_eq!(points.names, ["a", "b"]);
    assert_eq!(serde_json::to_value(points).unwrap()["y"], json!([2., 5.]));

    for chart in ["targets", "folds", "spectra", "pipeline_diagram"] {
        let request = json!({"chart":chart, "result":run, "options":{"by_repetition":true}});
        let request = serde_json::from_value(request).unwrap();
        let error = crate::charts::describe(&request).unwrap_err();
        assert!(error.contains(&format!("`{chart}` shows no predictions")));
    }

    // Two of the three scans vote for class 1 on a and for class 0 on b.
    run["manifest"]["run"]["metric"] = json!("accuracy");
    let row = &mut run["predictions"][0];
    row["task_type"] = json!("classification");
    row["metric"] = json!("accuracy");
    row["scores"]["val"] = json!({"accuracy":0.5});
    row["y_pred"] = json!([0., 1., 1., 0., 1., 0.]);
    let request =
        json!({"name":"top","by_repetition":true,"repetition_method":"vote","arrays":true});
    let votes = ask(&run, request).unwrap();
    assert_eq!(numbers(&votes[0]["y_pred"]), [1., 0.]);
    assert_eq!(votes[0]["rank_score"], 0.5);
}

#[test]
fn repetition_options_need_a_column_or_true() {
    for mut options in [
        json!({"repetition_method":"median"}),
        json!({"by_repetition":false, "repetition_exclude_outliers":false}),
    ] {
        let chart = json!({"chart":"observed_predicted","options":options});
        let error = crate::charts::describe(&serde_json::from_value(chart).unwrap()).unwrap_err();
        assert!(error.contains("`by_repetition`"), "{error}");
        for name in ["top", "query", "best", "compare"] {
            options["name"] = json!(name);
            if name == "compare" {
                options["rows"] = json!([]);
            }
            assert_eq!(ask(&json!({}), options.clone()).unwrap_err(), error);
        }
    }
    for name in ["top", "query", "best", "compare"] {
        let mut request = json!({"name":name,"aggregate":{}});
        if name == "compare" {
            request["rows"] = json!([]);
        }
        let error = ask(&json!({}), request).unwrap_err();
        assert!(
            error.contains("unknown field `aggregate`"),
            "{name}: {error}"
        );
    }
    let chart = json!({"chart":"observed_predicted","options":{"by_sample":{}}});
    assert!(crate::charts::ChartRequest::deserialize(chart).is_err());
}
