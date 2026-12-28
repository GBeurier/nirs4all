use super::*;
use crate::run_result::tests::{data, SCALE};

const RIDGE: &str = "n4m:models.regularized.ridge";

fn run(record: Value) -> Value {
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    crate::pipeline_workflow::run(&record, "spectra", library.as_ref(), "run:read").unwrap()
}

/// The names of the classes, or their numbers.
#[test]
fn a_run_gives_the_classes_of_its_final_model() {
    let read =
        |answer: &Value| results(json!({"model":answer, "request":{"name":"classes"}})).unwrap();
    let model = |labels: Value, values: Value| {
        json!({"package": {"output_bindings": [{"class_labels": labels}],
            "template": {"campaign": {"metadata": {"class_values": values}}}}})
    };
    let named = model(json!([["Lot é", "b"]]), json!([[0.0, 1.0]]));
    assert_eq!(read(&named), json!(["Lot é", "b"]));
    assert_eq!(read(&json!({"runs": [named]})), json!(["Lot é", "b"]));
    let numbered = model(json!([[]]), json!([[1.0, 2.5, 4.0]]));
    assert_eq!(read(&numbered), json!([1, 2.5, 4]));
    assert_eq!(read(&model(json!([[]]), Value::Null)), json!([]));
    assert_eq!(read(&json!({"package": null})), json!([]));
    let two = model(json!([["a", "b"], []]), json!([[0.0, 1.0], [3.0, 5.0]]));
    assert_eq!(read(&two), json!([["a", "b"], [3, 5]]));
}

/// The rows of a run say its folds. A file with these folds gives the same run.
#[test]
fn a_fold_file_made_from_the_rows_of_a_run_gives_the_same_run() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let fit = |split: Value| {
        let model = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [split, model]});
        run(json!({"dataset": data, "pipeline": recipe, "random_state": 3}))
    };
    let first = fit(json!({"split": "kfold", "n_splits": 3, "shuffle": true}));
    let rows = first["results"]["predictions"].as_array().unwrap();
    let folds = (0..3).map(|fold| {
        let of = |part: &str| {
            let fold = format!("fold{fold}");
            let mut rows = rows.iter();
            let row = rows.find(|row| row["partition"] == part && row["fold_id"] == fold);
            row.unwrap()["sample_indices"].clone()
        };
        json!({"train": of("train"), "val": of("val")})
    });
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("folds.json");
    std::fs::write(&file, Value::from_iter(folds).to_string()).unwrap();
    let again = fit(json!({"split": file}));
    let read = |run: &Value| {
        let rows = run["results"]["predictions"].as_array().unwrap().iter();
        let read = rows.map(|row| {
            json!([
                row["partition"],
                row["fold_id"],
                row["sample_indices"],
                row["y_pred"],
                row["val_score"]
            ])
        });
        Vec::from_iter(read)
    };
    assert_eq!(read(&again), read(&first));
}

#[test]
fn a_row_names_its_final_model_and_the_notes_name_the_failed_recipe() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = |alpha: f64| json!({"model": {"class": RIDGE, "params": {"alpha": alpha}}});
    let search = json!({
        "schema": "dag-ml.pipeline-dsl.v1", "refit": {"top_k": 2},
        "dsl": {"id": "ridge", "pipeline": [{"class": SCALE}, {"_or_": [ridge(0.1), ridge(9.0)]}]},
    });
    let large = json!({"class": "n4m:models.pls.pls_regression", "params": {"n_components": 40}});
    let large = json!({
        "schema": "dag-ml.pipeline-dsl.v1", "dsl": {"id": "large", "pipeline": [{"model": large}]},
    });
    let runs = run(json!({"datasets": [{"dataset": data()}], "pipelines": [search, large]}));
    let rows = read_run(&runs, &json!({"name": "top"})).unwrap();
    assert_eq!(rows.len(), 2);
    let variant = |model: &Value| model["training_outcome"]["selected_variant_id"].clone();
    for row in &rows {
        let model = final_model(&runs, Some(row)).unwrap();
        assert_eq!(variant(&model), row["variant_id"]);
        assert!(model.get("other_refits").is_none());
    }
    // No model of a fold is kept: the final one, of all the rows, does not answer for it.
    let folds = read_run(&runs, &json!({"name": "top", "scope": "folds"})).unwrap();
    let refused = final_model(&runs, Some(&folds[0])).unwrap_err();
    let fold = folds[0]["fold_id"].as_str().unwrap();
    assert!(
        refused.contains(&format!("the model of the fold `{fold}` alone")),
        "{refused}"
    );
    let best = final_model(&runs, None).unwrap();
    assert_eq!(best, runs["runs"][0]);
    assert_eq!(variant(&best), rows[0]["variant_id"]);
    let named = json!({"run_id": best["results"]["manifest"]["run_id"]});
    assert_eq!(final_model(&runs, Some(&named)).unwrap(), best);
    let mut other = rows[0].clone();
    other["variant_id"] = json!("variant:absent");
    let refused = final_model(&runs, Some(&other)).unwrap_err();
    assert!(
        refused.contains("has no final model of its own"),
        "{refused}"
    );

    let notes = read_run(&runs, &json!({"name": "notes"})).unwrap();
    assert_eq!(notes[0]["failed"][0]["pipeline"], 1);
    assert_eq!(notes[0]["warnings"][0], runs["warnings"][0]);
    let seed = "no random state";
    let notices = notes[0]["notices"].as_array().unwrap();
    assert!(
        notices
            .iter()
            .any(|text| text.as_str().unwrap().contains(seed)),
        "{notices:?}"
    );
}

#[test]
fn explicit_row_needs_no_ranking_between_different_targets() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    use crate::run_result::tests::{ridges, run_as};
    let mut first = run_as("run:first", ridges(), &data());
    first["results"]["manifest"]["run"]["searches"] =
        json!([{"fold_id":"f0"},{"params":{"alpha":1}}]);
    let row = read_run(&first, &json!({"name":"best","with_scope":true}))
        .unwrap()
        .remove(0);
    assert_eq!(row["scope"], "final");
    let mut other = data();
    other["dataset"]["y"]["values"][0] = json!(1000.);
    let second = run_as("run:second", ridges(), &other);
    let all = json!({"runs":[first,second]});
    assert!(final_model(&all, None).is_err());
    let selected = final_model(&all, Some(&row["final"])).unwrap();
    assert_eq!(selected["results"]["manifest"]["run_id"], "run:first");
    let groups = read_run(&all, &json!({"name":"by_dataset"})).unwrap();
    let datasets = read_run(&all, &json!({"name":"unique","field":"dataset"})).unwrap();
    assert_eq!(groups[0][datasets[0].as_str().unwrap()], json!([0, 1]));
    let searches = read_run(&all, &json!({"name":"searches","final_of":"run:first"})).unwrap();
    assert_eq!(
        searches,
        [json!({"params":{"alpha":1},"run_id":"run:first"})]
    );
}

#[test]
fn results_options_and_shape_depend_on_the_question() {
    let request = json!({"by":"rmse", "metrics":"r2", "group_by":"model_name"});
    let rows = answer(request, |q| {
        assert_eq!(*q, json!({"name":"top", "arrays":true, "by":["rmse"], "metrics":["r2"], "group_by":["model_name"]}));
        Ok(vec![json!({"rank":1})])
    }).unwrap();
    assert_eq!(rows, json!([{"rank":1}]));
    for name in ["best", "notes", "validate"] {
        let row = answer(json!({"name":name}), |_| Ok(vec![json!({"one":true})])).unwrap();
        assert_eq!(row, json!({"one":true}));
    }
}
