//! The final models that a recipe asks for with `refit`.
use super::*;
use crate::run_result::tests::{data, numbers, ridges, rmse, stored};

fn run(dsl: Value, refit: Value) -> Result<Value, String> {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl, "refit": refit});
    let record = json!({"dataset": data(), "pipeline": recipe});
    let run = crate::pipeline_workflow::run(&record, "spectra", &library(), "run:refit-test");
    run.map_err(String::from)
}

fn saved(record: &Value) -> crate::results::ExperimentResults {
    let folder = tempfile::tempdir().unwrap();
    crate::results::save_run(record, folder.path().join("experiment")).unwrap()
}

fn finals(record: &Value) -> Vec<Value> {
    let rows = record["results"]["predictions"].as_array().unwrap().iter();
    rows.filter(|row| row["fold_id"] == "final")
        .cloned()
        .collect()
}

#[test]
fn a_run_without_refit_has_its_scores_and_no_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (with, without) = (
        run(ridges(), json!(true)).unwrap(),
        run(ridges(), json!(false)).unwrap(),
    );
    let folds = |record: &Value| {
        let rows = record["results"]["predictions"].as_array().unwrap().iter();
        let rows = rows.filter(|row| row["fold_id"] != "final");
        rows.map(|row| {
            let mut row = row.clone();
            row.as_object_mut().unwrap().remove("score_links");
            row
        })
        .collect::<Vec<_>>()
    };
    assert!(finals(&without).is_empty() && !finals(&with).is_empty());
    assert_eq!(folds(&without), folds(&with));
    assert_eq!(without["package"], Value::Null);
    assert_eq!(without["results"]["manifest"]["run"]["refits"], json!([]));
    stored(&without["results"]);
    assert!(saved(&without).model_archive.is_none() && saved(&with).model_archive.is_some());
    let question = json!({"model": without, "sample_ids": ["q"], "x": [vec![0.5; 7]]});
    let refusal = crate::pipeline_workflow::predict(&question, &library(), "none").unwrap_err();
    assert!(refusal.contains("no fitted model") && refusal.contains("`refit: true`"));
}

#[test]
fn a_ranked_refit_gives_each_of_the_best_pipelines_as_a_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let dsl = |alpha: Value| json!([{"class": SCALE}, {"model": {"class": RIDGE, "params": {"alpha": alpha}}}]);
    let alphas = [0.1, 100.0, 3.0];
    let record = run(dsl(json!({"_or_": alphas})), json!({"top_k": 2})).unwrap();
    // Each pipeline alone gives its CV score and its final model.
    let mut alone = alphas.map(|alpha| {
        let one = run(dsl(json!(alpha)), json!(true)).unwrap();
        let score = finals(&one)[0]["val_score"].as_f64().unwrap();
        (score, one)
    });
    alone.sort_by(|a, b| a.0.total_cmp(&b.0));
    let models = [&record, &record["other_refits"][0]];
    assert_eq!(record["other_refits"].as_array().unwrap().len(), 1);
    let rows = finals(&record);
    let refits = &record["results"]["manifest"]["run"]["refits"];
    assert_eq!(refits.as_array().unwrap().len(), 2);
    for (rank, model) in models.into_iter().enumerate() {
        let (score, one) = &alone[rank];
        assert_eq!(predict(model), predict(one), "rank {}", rank + 1);
        let own = rows.iter().filter(|row| row["variant_id"] == refits[rank]);
        let own = own.collect::<Vec<_>>();
        assert_eq!(
            own.len(),
            2,
            "one row for the training rows and one for the test rows"
        );
        for (row, expected) in own.iter().zip(finals(one)) {
            assert_eq!(row["partition"], expected["partition"]);
            assert_eq!(numbers(&row["y_pred"]), numbers(&expected["y_pred"]));
            assert_eq!(row["val_score"], json!(score));
            let own_score = &row[format!("{}_score", row["partition"].as_str().unwrap())];
            assert!((own_score.as_f64().unwrap() - rmse(row)).abs() < 1e-12);
        }
    }
    // The mean of the fold models on the test rows names its pipeline, also one without a refit.
    let averages = record["results"]["predictions"].as_array().unwrap().iter();
    let averages = averages.filter(|row| row["fold_id"] == "avg" && row["partition"] == "test");
    let averages = Vec::from_iter(averages.map(|row| &row["variant_id"]));
    assert_eq!(averages.len(), alphas.len());
    let refits = refits.as_array().unwrap();
    assert!(refits.iter().all(|refit| averages.contains(&refit)));
    let named = crate::results(&record["results"], &json!({"name": "query"})).unwrap();
    assert!(named.iter().all(|row| row["branch_name"].is_null()));
    stored(&record["results"]);
    assert_eq!(
        saved(&record).winner_variant_id,
        refits[0].as_str().unwrap()
    );
}

/// The search of each final model takes the one fold of the recipe, whatever its rank.
#[test]
fn a_ranked_refit_keeps_the_final_search_of_the_winner() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let search = json!({"engine": "n4m", "sampler": "grid", "approach": "single", "seed": 3,
        "model_params": {"alpha": [0.01, 1.0, 100.0]}});
    let dsl = json!([{"_or_": [{"class": SNV}, {"class": SCALE}]},
        {"model": {"class": RIDGE}, "finetune_params": search}]);
    let last = |refit: Value| {
        let record = run(dsl.clone(), refit).unwrap();
        let outcome = &record["training_outcome"];
        let searches = outcome["fold_searches"].as_array().unwrap();
        let last = searches.last().unwrap();
        assert_eq!(last["fold_id"], Value::Null);
        let last = [last["params"].clone(), last["score"].clone()];
        (
            outcome["selected_variant_id"].clone(),
            last,
            predict(&record),
        )
    };
    assert_eq!(last(json!({"top_k": 2})), last(json!(true)));
}

#[test]
fn a_ranked_refit_needs_several_pipelines_of_a_sweep() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let record = run(ridges(), json!({"top_k": 5})).unwrap();
    assert_eq!(record["other_refits"].as_array().unwrap().len(), 1);
    let warnings = record["results"]["manifest"]["run"]["warnings"].to_string();
    assert!(warnings.contains("the 5 best pipelines, but the cross-validation ranks 2"));
    let refusal = run(ridges(), json!({"ranking": "rmsecv"})).unwrap_err();
    assert!(
        refusal.contains("`selection` chooses its metric"),
        "{refusal}"
    );
}

/// Models one after the other are two models of the user: each has its final model. The variants
/// of one model give the best of them only.
#[test]
fn each_model_of_the_recipe_has_a_final_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = |class: &str, params: Value| json!({"model": {"class": class, "params": params}});
    let sweep = model(RIDGE, json!({"alpha": {"_or_": [0.1, 100.0, 3.0]}}));
    let pls = model(PLS, json!({"n_components": 2}));
    let record = run(json!([{"class": SCALE}, sweep, pls]), json!(true)).unwrap();
    let rows = finals(&record);
    let names = rows.iter().map(|row| row["model_name"].as_str().unwrap());
    assert_eq!(
        names.collect::<BTreeSet<_>>(),
        BTreeSet::from(["pls_regression", "ridge"])
    );
    assert_eq!(record["other_refits"].as_array().unwrap().len(), 1);
    // The final PLS is the one of its recipe alone.
    let alone = run(json!([{"class": SCALE}, pls]), json!(true)).unwrap();
    let train = |rows: &[Value]| {
        let mut found = rows
            .iter()
            .filter(|row| row["model_name"] == "pls_regression" && row["partition"] == "train");
        found.next().unwrap()["y_pred"].clone()
    };
    assert_eq!(train(&rows), train(&finals(&alone)));
}

#[test]
fn experiment_members_and_identity_are_checked_before_publication() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    use crate::results::{open_experiment_results, save_experiment_results, save_run};
    use std::fs;
    let root = tempfile::tempdir().unwrap();
    let record = run(ridges(), json!(false)).unwrap();
    let experiment = save_run(&record, root.path().join("saved")).unwrap();
    let native = experiment.path.join("results");
    let target = root.path().join("rejected");
    for ids in [
        ("wrong", experiment.winner_variant_id.as_str()),
        (experiment.run_id.as_str(), "wrong"),
    ] {
        assert!(save_experiment_results(&native, &target, None, Some(ids)).is_err());
        assert!(!target.exists());
    }
    assert_eq!(experiment.summary()["validation_level"], "native_results");
    assert!(experiment
        .scores(None, None)
        .unwrap()
        .iter()
        .any(|r| r["is_winner"] == true));
    let path = native.join("manifest.json");
    for field in ["run_id", "selected_variant_id"] {
        let mut manifest = experiment.native.manifest.clone();
        manifest.as_object_mut().unwrap().remove(field);
        fs::write(&path, manifest.to_string()).unwrap();
        assert!(save_experiment_results(&native, &target, None, None).is_err());
        assert!(!target.exists());
    }
    #[cfg(unix)]
    {
        let file = root.path().join("manifest.json");
        fs::write(&file, experiment.native.manifest.to_string()).unwrap();
        fs::rename(&path, root.path().join("original.json")).unwrap();
        std::os::unix::fs::symlink(file, path).unwrap();
        assert!(open_experiment_results(&experiment.path)
            .err()
            .unwrap()
            .contains("regular file"));
    }
}
