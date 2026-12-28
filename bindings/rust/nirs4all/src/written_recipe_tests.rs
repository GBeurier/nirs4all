use serde_json::{json, Value};

use super::{read, steps, WrittenRecipe};

const RIDGE: &str = "n4m:models.regularized.ridge";

fn record(recipe: Value, options: Value) -> Value {
    read(&recipe, &options).unwrap().record
}

fn refused(recipe: Value, options: Value) -> String {
    read(&recipe, &options).unwrap_err()
}

#[test]
fn the_outside_of_a_recipe_goes_to_its_place() {
    let list = json!(["snv", {"model": {"class": RIDGE}}]);
    let alone = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"pipeline": list}});
    assert_eq!(record(list.clone(), Value::Null), alone);
    let gaps = json!({"steps": [null, list[0], {"_comment": "a remark"}, list[1]], "_comment": "a remark", "description": "a remark"});
    assert_eq!(
        record(gaps, json!({"name": "", "refit": true, "tuning": null})),
        alone
    );
    let whole = json!({
        "pipeline": list, "name": "corn", "random_state": 7, "refit": {"top_k": 2}, "metadata": {"by": "me"},
        "selection": {"metric": "r2"}, "tuning": {"space": {}}, "generation": {"seed": 3},
    });
    let read = json!({
        "schema": "dag-ml.pipeline-dsl.v1",
        "dsl": {"id": "corn", "root_seed": 7, "metadata": {"by": "me"}, "pipeline": list},
        "refit": {"top_k": 2}, "selection": {"metric": "r2"}, "tuning": {"space": {}}, "generation": {"seed": 3},
    });
    assert_eq!(record(whole.clone(), Value::Null), read);
    // The options of a run say the same, or say what the recipe does not.
    let options = json!({"name": "corn", "random_state": 7, "refit": {"top_k": 2}, "selection": {"metric": "r2"}, "tuning": {"space": {}}});
    assert_eq!(record(whole, options.clone()), read);
    let beside = record(
        json!({"pipeline": list, "metadata": {"by": "me"}, "generation": {"seed": 3}}),
        options,
    );
    assert_eq!(beside, read);
    // One step is a recipe.
    let step = json!({"class": RIDGE});
    assert_eq!(
        record(step.clone(), Value::Null)["dsl"],
        json!({"pipeline": [step]})
    );
}

#[test]
fn a_complete_record_stays_as_it_is_and_takes_options() {
    let list = json!([{"model": {"class": RIDGE}}]);
    let complete = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": list, "refit": false});
    assert_eq!(record(complete.clone(), Value::Null), complete);
    assert_eq!(
        record(json!({"dsl": list, "refit": false}), Value::Null),
        complete
    );
    let named = record(complete, json!({"name": "corn", "random_state": 7}));
    assert_eq!(
        named["dsl"],
        json!({"pipeline": list, "id": "corn", "root_seed": 7})
    );
    let native = json!({"steps": [], "candidates": [{}]});
    assert_eq!(record(native.clone(), json!({"refit": true})), native);
    assert!(refused(native, json!({"refit": false}))
        .contains("`refit` is for a recipe that is a list of steps"));
}

#[test]
fn an_option_of_the_run_replaces_the_one_of_the_recipe() {
    let recipe = json!({"pipeline": [], "name": "corn", "random_state": 7, "refit": false, "selection": {"metric": "r2"}, "tuning": {"n_trials": 3}});
    for (name, place, other) in [
        ("name", "/dsl/id", json!("wheat")),
        ("random_state", "/dsl/root_seed", json!(8)),
        ("refit", "/refit", json!({"top_k": 2})),
        ("selection", "/selection", json!({"metric": "mae"})),
        ("tuning", "/tuning/n_trials", json!({"n_trials": 4})),
    ] {
        let replaced = record(recipe.clone(), json!({name: other}));
        let given = other.get("n_trials").unwrap_or(&other);
        assert_eq!(replaced.pointer(place), Some(given));
    }
    assert_eq!(record(recipe.clone(), json!({"refit": []}))["refit"], false);
    let refitted = record(recipe.clone(), json!({"refit": true}));
    assert_eq!(refitted.get("refit"), None);
    // `tuning` keeps the options that the run does not give.
    let stored = json!({"tuning": {"storage": "trials"}});
    let WrittenRecipe {
        record: kept,
        study,
    } = read(&recipe, &stored).unwrap();
    assert_eq!(kept["tuning"], recipe["tuning"]);
    assert_eq!(study.unwrap(), stored["tuning"]);
    // One recipe does not say two things.
    let seeds = json!({"pipeline": [], "random_state": 7, "root_seed": 8});
    let twice = refused(seeds, Value::Null);
    assert_eq!(
        twice,
        "`random_state` is given twice, as 8 and as 7: write it once"
    );
    let both = refused(json!({"pipeline": [], "steps": []}), Value::Null);
    assert!(both.contains("not both"), "{both}");
    for wrong in [
        json!("ridge"),
        json!({"refit": false}),
        json!({"pipeline": "ridge"}),
    ] {
        assert!(refused(wrong, Value::Null).starts_with("a recipe is a list of steps"));
    }
}

#[test]
fn the_file_of_the_trials_leaves_the_search() {
    let tuning = json!({"n_trials": 3, "storage": "trials", "study_name": "one", "resume": true});
    let WrittenRecipe { record, study } = read(&json!([]), &json!({"tuning": tuning})).unwrap();
    assert_eq!(record["tuning"], json!({"n_trials": 3}));
    assert_eq!(
        study.unwrap(),
        json!({"storage": "trials", "study_name": "one", "resume": true})
    );
    for (name, value) in [("resume", json!(true)), ("study_name", json!("one"))] {
        let error = refused(json!([]), json!({"tuning": {name: value}}));
        assert_eq!(
            error,
            format!("`{name}` of `tuning` needs `storage`, the folder that keeps the trials")
        );
    }
    assert!(read(&json!([]), &json!({"tuning": {"resume": false}}))
        .unwrap()
        .study
        .is_none());
}

#[test]
fn a_command_reads_the_steps_of_every_form() {
    let list = json!(["snv"]);
    for recipe in [
        list.clone(),
        json!({"steps": list}),
        json!({"pipeline": list, "refit": false}),
        json!({"dsl": list}),
        json!({"dsl": {"pipeline": list}}),
    ] {
        assert_eq!(steps(&recipe).unwrap(), list);
    }
}

#[test]
fn a_search_has_one_trial_at_a_time() {
    let steps = json!([{"model":{"class":RIDGE}}]);
    let tuning = |jobs| json!({"tuning":{"n_jobs": jobs,"space":{"model.alpha":[1.]}}});
    let one = record(steps.clone(), tuning(json!(1)));
    assert_eq!(one["tuning"], json!({"space":{"model.alpha":[1.]}}));
    let scenario: Value = serde_yaml::from_str(include_str!(
        "../../../../conformance/scenarios/native.tune.jobs_refused.yaml"
    ))
    .unwrap();
    let message = scenario["expect"]["outcome"]["refused"].as_str().unwrap();
    assert!(refused(steps, tuning(json!(true))).contains(message));
    assert!(refused(scenario["recipe"].clone(), Value::Null).contains(message));
}
