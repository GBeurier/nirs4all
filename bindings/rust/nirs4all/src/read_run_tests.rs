use super::*;
use crate::pipeline_workflow::run_pipeline;
use crate::run_result::tests::{data, SCALE};

const RIDGE: &str = "n4m:models.regularized.ridge";

fn run(record: Value) -> Value {
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    run_pipeline(&record, "spectra", library.as_ref(), "run:read").unwrap()
}

/// The names of the classes, or their numbers.
#[test]
fn a_run_gives_the_classes_of_its_final_model() {
    let read = |answer: &Value| {
        let rows = read_run(answer, &json!({"name": "classes"})).unwrap();
        rows[0]["classes"].clone()
    };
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
