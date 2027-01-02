//! The number of columns after each step, before any fit. The reference is a run: the shapes of
//! its final fit and the text of the error of Methods.
use super::super::pipeline_columns;
use super::*;

const PCA: &str = "n4m:preprocessing.feature_selection.flexible_pca";

fn asked(dsl: Value, given: Value) -> Result<Value, String> {
    let mut record = json!({"pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl}});
    let fields = given.as_object().unwrap().clone();
    record.as_object_mut().unwrap().extend(fields);
    let asked = crate::test_fixture::request(record);
    Ok(pipeline_columns(&asked, "", &library())?)
}

/// `step: reads > gives` of each row, with its place.
fn rows(answer: &Value) -> Vec<String> {
    let count = |count: &Value| match count["form"].as_str().unwrap() {
        "exact" => count["columns"].to_string(),
        "at_most" => format!("<={}", count["columns"]),
        _ => "?".into(),
    };
    let row = |row: &Value| {
        let (reads, gives) = (count(&row["reads"]), count(&row["gives"]));
        let mut line = format!("{}: {reads} > {gives}", row["step"]);
        if let Some(variants) = row.get("variants").filter(|v| !v.is_null()) {
            line += &format!(" in {variants}");
        }
        if let Some(sources) = row["sources"].as_array().filter(|names| !names.is_empty()) {
            line += &format!(" of {}", sources[0].as_str().unwrap());
        }
        line
    };
    let steps = answer["steps"].as_array().unwrap();
    steps.iter().map(row).collect()
}

fn pls(components: u32) -> Value {
    json!({"model": {"class": PLS, "params": {"n_components": components}}})
}

#[test]
fn each_step_gives_the_columns_that_a_run_gives() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let pca = json!({"class": PCA, "params": {"n_components": 3}});
    let dsl = json!([{"class": SCALE}, {"class": SNV}, pca, pls(2)]);
    let answer = asked(dsl.clone(), json!({"dataset": data()})).unwrap();
    let lines = rows(&answer);
    assert_eq!(answer["refusal"], Value::Null);
    // A PCA leaves out the components without variance, so 3 is the largest number.
    assert_eq!(
        lines,
        ["1: 7 > 7", "2: 7 > 7", "3: 7 > <=3", "4: <=3 > 1"],
        "{answer}"
    );
    let run = run(dsl.clone(), &data()).unwrap();
    let shapes = &run.store().run.extra["shapes"];
    let given = shapes.as_object().unwrap().values();
    let mut given = given.map(|shape| shape[1].as_u64()).collect::<Vec<_>>();
    given.sort();
    assert_eq!(given, [Some(3), Some(7), Some(7)], "{shapes}");
    // The numbers of columns alone give the same answer, without the number of targets.
    let alone = rows(&asked(dsl, json!({"columns": 7})).unwrap());
    assert_eq!(alone, ["1: 7 > 7", "2: 7 > 7", "3: 7 > <=3", "4: <=3 > ?"]);
}

#[test]
fn a_recipe_that_no_fit_can_do_is_refused_before_the_first_one() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = json!([{"class": SNV}, pls(50)]);
    let error = run(steps.clone(), &data()).unwrap_err();
    let expected = "no pipeline of the recipe can be fitted: the step `models.pls.pls_regression` receives 7 columns, and n_components upper bound is 7; got 50";
    assert!(error.contains(expected), "{error}");
    let answer = asked(steps, json!({"columns": 7})).unwrap();
    assert_eq!(answer["refusal"], json!(expected));
    let steps = answer["steps"].as_array().unwrap();
    let last = steps.last().unwrap();
    assert_eq!(
        last["refusal"],
        json!("n_components upper bound is 7; got 50")
    );

    // One pipeline of two can be fitted, and "at most" refuses nothing.
    let one_of_two =
        json!([{"_or_": [{"class": PCA, "params": {"n_components": 2}}, {"class": SNV}]}, pls(5)]);
    let answer = asked(one_of_two, json!({"columns": 7})).unwrap();
    assert_eq!(answer["refusal"], Value::Null, "{answer}");
}

#[test]
fn the_pipelines_of_a_choice_have_their_own_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let choice = json!([
        {"_or_": [{"class": SNV}, {"class": PCA, "params": {"n_components": 2}}]},
        {"model": {"class": RIDGE}},
    ]);
    let lines = rows(&asked(choice, json!({"columns": 20})).unwrap());
    let expected = [
        "1: 20 > 20 in [0]",
        "1: 20 > <=2 in [1]",
        "2: 20 > ",
        "2: <=2 > ",
    ];
    assert_eq!(lines.len(), expected.len(), "{lines:?}");
    for (line, expected) in lines.iter().zip(expected) {
        assert!(line.starts_with(expected), "{lines:?}");
    }
}

#[test]
fn the_steps_of_a_source_receive_its_columns() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps =
        json!({"nir": [{"class": SNV}], "raman": [{"class": PCA, "params": {"n_components": 4}}]});
    let recipe = json!([
        {"branch": {"by_source": true, "steps": steps}},
        {"merge": "features"},
        {"class": SCALE},
        {"model": {"class": RIDGE}},
    ]);
    let answer = asked(recipe, json!({"columns": {"nir": 20, "raman": 30}})).unwrap();
    let lines = rows(&answer);
    assert!(lines.contains(&"1: 20 > 20 of nir".into()), "{answer:#}");
    assert!(lines.contains(&"1: 30 > <=4 of raman".into()), "{answer:#}");
    // The merge joins them.
    let joined = "2: <=24 > <=24 of nir".to_string();
    assert!(lines.contains(&joined), "{answer:#}");
    let after = lines.iter().any(|line| line.starts_with("3: <=24 > <=24"));
    assert!(after, "{answer:#}");
}

#[test]
fn a_searched_parameter_gives_no_number() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let search =
        json!({"engine": "n4m", "n_trials": 2, "model_params": {"n_components": ["int", 1, 3]}});
    let model = json!([{"model": {"class": PLS, "params": {"n_components": 50}}, "finetune_params": search}]);
    let answer = asked(model, json!({"dataset": data()})).unwrap();
    assert_eq!(answer["refusal"], Value::Null, "{answer:#}");
}

#[test]
fn the_columns_are_numbers_or_a_dataset() {
    let refused = |given: Value| asked(json!([pls(2)]), given).unwrap_err();
    let error = refused(json!({"columns": 7, "dataset": data()}));
    assert!(error.contains("not both"), "{error}");
    for wrong in [json!(0), json!("7"), json!({}), json!({"nir": 2.5})] {
        let error = refused(json!({ "columns": wrong }));
        assert!(
            error.contains("`columns` is a number of columns"),
            "{error}"
        );
    }
}

#[test]
fn numbers_of_columns_say_nothing_of_the_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = json!({"model": {"class": RIDGE}});
    // Two targets give four columns, so three components can be right.
    let stack = json!([{"branch": [[ridge], [ridge]]}, {"merge": "predictions"}, pls(3)]);
    let answer = asked(stack, json!({"columns": 8})).unwrap();
    assert_eq!(answer["refusal"], Value::Null, "{answer:#}");
    assert_eq!(rows(&answer).last().unwrap(), "3: ? > ?");
    // Folds of rows that nobody gave, and a target that nobody named.
    let folds = json!({"split": {"folds": [{"train": [0, 1, 30], "val": [31, 32]}]}});
    let named = json!({"model": {"class": PLS, "params":
        {"n_components": 2, "fit_inputs": {"y": {"target": "protein"}}}}});
    // No table of this width can be made.
    let answer = asked(
        json!([folds, {"class": SNV}, named]),
        json!({"columns": 1u64 << 50}),
    );
    let lines = rows(&answer.unwrap());
    let wide = 1u64 << 50;
    assert_eq!(
        lines,
        [format!("2: {wide} > {wide}"), format!("3: {wide} > ?")]
    );
}

#[test]
fn a_step_after_new_views_has_its_own_columns() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let derive = json!({"class": "n4m:preprocessing.derivatives.derivate", "params": {"order": 1}});
    let dsl = json!([{"feature_augmentation": [{"class": SNV}]}, derive, pls(2)]);
    let expected = [
        "1: 7 > 7",
        "2: 7 > 6",
        "2: 7 > 6",
        "2: 12 > 12",
        "3: 12 > 1",
    ];
    let mut lines = rows(&asked(dsl, json!({"dataset": data()})).unwrap());
    lines.sort();
    let mut expected = expected.map(String::from);
    expected.sort();
    assert_eq!(lines, expected);
}

/// A `concat_transform` in `feature_augmentation` is one view: the next step learns from all its
/// columns together. In another `concat_transform`, its columns stand in their place.
#[test]
fn a_concat_transform_is_one_view_or_columns_of_another() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let pca = json!({"class": PCA, "params": {"n_components": 2}});
    let (snv, scale) = (json!({"class": SNV}), json!({"class": SCALE}));
    let block = json!({"concat_transform": {"operations": [pca, [scale, snv]], "name": "block"}});
    let merge = json!({"merge": "features"});
    for (short, long) in [
        // SNV reads a whole row of the view.
        (
            json!([{"feature_augmentation": [scale, block]}, snv, pls(2)]),
            json!([{"branch": [[snv], [scale, snv], [block, snv]]}, merge, pls(2)]),
        ),
        (
            json!([{"feature_augmentation": [block], "action": "replace"}, snv, pls(2)]),
            json!([block, snv, pls(2)]),
        ),
        (
            json!([{"concat_transform": [snv, block, null]}, pls(2)]),
            json!([{"concat_transform": [snv, pca, [scale, snv], null]}, pls(2)]),
        ),
    ] {
        let [short, long] = [short, long].map(|dsl| run(dsl, &data()).unwrap());
        let [short, long] = [oof(&short), oof(&long)].map(|mut variants| variants.remove(0));
        assert!(short.keys().eq(long.keys()));
        for (left, right) in short.values().flatten().zip(long.values().flatten()) {
            assert!((left - right).abs() < 1e-9, "{left} {right}");
        }
    }
}
