//! Branches by a metadata column: the chain of a row is the one of its group.
use super::*;

/// The rows do not show the groups in the order of the names.
const SITES: [&str; 12] = [
    "Lot é", "B", "A 1", "B", "A 1", "Lot é", "A 1", "Lot é", "B", "B", "Lot é", "A 1",
];

fn sites(values: [&str; 12]) -> Value {
    let mut data = data();
    data["dataset"]["metadata"] = json!({"site": values, "unread": vec![Value::Null; 12]});
    data
}

fn ridge() -> Value {
    json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}})
}

fn by_site(steps: Value) -> Value {
    json!([{"branch": {"by_metadata": "site", "steps": steps}}, {"merge": "features"}, ridge()])
}

/// Predict the rows `rows` of `data` as new rows, with their metadata.
fn ask(record: &Value, data: &Value, rows: &[usize], metadata: Value) -> Result<Value, String> {
    let names = rows.iter().map(|i| format!("q{i}")).collect::<Vec<_>>();
    let x = rows.iter().map(|i| values(data, *i)).collect::<Vec<_>>();
    let mut request = json!({"model": record, "sample_ids": names, "x": x});
    if !metadata.is_null() {
        request["metadata"] = metadata;
    }
    let replay = predict_pipeline(&request, &library(), "dsl-replay")?;
    Ok(replay["outputs"][0]["predictions"][0]["values"].clone())
}

fn labels(rows: &[usize]) -> Value {
    json!({"site": rows.iter().map(|i| SITES[*i]).collect::<Vec<_>>()})
}

fn everything() -> Vec<usize> {
    (0..12).collect()
}

fn close(left: &Value, right: &Value) {
    let [left, right] =
        [left, right].map(|v| serde_json::from_value::<Vec<Vec<f64>>>(v.clone()).unwrap());
    assert_eq!(left.len(), right.len());
    for (a, b) in left.iter().flatten().zip(right.iter().flatten()) {
        assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{a} != {b}");
    }
}

/// A step that learns nothing gives the plain pipeline when every row comes back
/// once and in its place, in each fold, in the refit and for new rows.
#[test]
fn every_row_goes_to_its_group_and_comes_back_in_its_place() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = sites(SITES);
    let snv = json!([{"class": SNV}]);
    let plain = run(json!([{"class": SNV}, ridge()]), &data).unwrap();
    let named = json!({"Lot é": snv, "B": snv, "A 1": snv});
    for steps in [snv.clone(), named] {
        let record = run(by_site(steps), &data).unwrap();
        assert_eq!(oof(&record), oof(&plain));
        assert_eq!(
            ask(&record, &data, &everything(), labels(&everything())).unwrap(),
            ask(&plain, &data, &everything(), Value::Null).unwrap()
        );
        assert_eq!(warnings(&record), Vec::<String>::new());
    }
    // A step before the branch, and one group for the whole data.
    let before = json!([{"class": SAVGOL}, {"class": SCALE}, ridge()]);
    let before = run(before, &data).unwrap();
    let mut steps = by_site(json!([{"class": SCALE}]));
    steps
        .as_array_mut()
        .unwrap()
        .insert(0, json!({"class": SAVGOL}));
    let one = run(steps, &sites(["A"; 12])).unwrap();
    assert_eq!(oof(&one), oof(&before));
}

/// The chain of a group learns from the rows of the group: the model is the one
/// of a table that is scaled by hand, group by group.
#[test]
fn each_chain_learns_from_the_rows_of_its_group() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = sites(SITES);
    let record = run(by_site(json!([{"class": SCALE}])), &data).unwrap();
    let mut scaled = data.clone();
    for site in ["A 1", "B", "Lot é"] {
        let rows = everything().into_iter().filter(|i| SITES[*i] == site);
        let rows = rows.collect::<Vec<_>>();
        let x = rows.iter().map(|i| values(&data, *i)).collect::<Vec<_>>();
        for column in 0..7 {
            let mean = x.iter().map(|row| row[column]).sum::<f64>() / x.len() as f64;
            let spread = x
                .iter()
                .map(|row| (row[column] - mean).powi(2))
                .sum::<f64>();
            let spread = (spread / x.len() as f64).sqrt();
            for (i, row) in rows.iter().zip(&x) {
                scaled["dataset"]["sources"][0]["array"]["values"][*i][column] =
                    json!((row[column] - mean) / spread);
            }
        }
    }
    let by_hand = run(json!([ridge()]), &scaled).unwrap();
    let rows = everything();
    close(
        &ask(&record, &data, &rows, labels(&rows)).unwrap(),
        &ask(&by_hand, &scaled, &rows, Value::Null).unwrap(),
    );

    // The labels decide: with two of them exchanged, the predictions change.
    let mut exchanged = SITES;
    exchanged.swap(0, 1);
    let other = run(by_site(json!([{"class": SCALE}])), &sites(exchanged)).unwrap();
    assert_ne!(oof(&other), oof(&record));

    // New rows depend neither on their order nor on the rows beside them.
    let together = ask(&record, &data, &rows, labels(&rows)).unwrap();
    for i in rows {
        let mut metadata = labels(&[i]);
        metadata["other"] = json!([null]);
        assert_eq!(ask(&record, &data, &[i], metadata).unwrap()[0], together[i]);
    }

    let retrained = json!({"dataset": data, "pipeline": record["config"]["pipeline"]});
    let retrained = run_pipeline(&retrained, "spectra", &library(), "dsl-retrain").unwrap();
    assert_eq!(oof(&retrained), oof(&record));
}

/// The rows of `C` are the validation rows of one fold. There, its chain learns
/// from all training rows, as the pipeline without a branch.
#[test]
fn a_group_without_training_rows_in_a_fold_learns_from_all_of_them_and_says_so() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut groups = ["A"; 12];
    for i in [2, 5, 8, 11] {
        groups[i] = "C";
    }
    let data = sites(groups);
    let plain = run(json!([{"class": SCALE}, ridge()]), &data).unwrap();
    let record = run(by_site(json!([{"class": SCALE}])), &data).unwrap();
    for i in [2, 5, 8, 11] {
        assert_eq!(oof(&record)[0][&row(i)], oof(&plain)[0][&row(i)]);
    }
    let [warning] = warnings(&record).try_into().unwrap();
    assert!(
        warning.starts_with("The steps of branch `site__C` learn from the training rows with the `site` `C`. 1 fit(s) have none: fold:declared:2 (8 rows)."),
        "{warning}"
    );
}

/// A linear recipe and a recipe with a branch compete on the same rows, and a
/// residual model reads the joined rows.
#[test]
fn a_branch_competes_with_a_linear_recipe_and_feeds_a_residual_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = sites(SITES);
    let branch = by_site(json!([{"class": SCALE}]));
    let alone = run(branch.clone(), &data).unwrap();
    let linear = run(json!([{"class": SCALE}, ridge()]), &data).unwrap();
    let steps = json!([branch[0], branch[1]]);
    let both = json!([{"_or_": [steps, {"class": SCALE}]}, ridge()]);
    let both = run(both, &data).unwrap();
    assert_eq!(oof(&both), [oof(&alone).remove(0), oof(&linear).remove(0)]);

    let model = json!({"class": PLS, "params": {"n_components": 1}});
    let model = json!({"residual": {"base": model, "learner": {"class": RIDGE}}});
    let snv = json!([{"class": SNV}]);
    let joined = by_site(snv.clone());
    let branched = run(json!([joined[0], joined[1], model]), &data).unwrap();
    let plain = run(json!([snv[0], model]), &data).unwrap();
    assert_eq!(oof(&branched), oof(&plain));
}

#[test]
fn a_row_without_a_group_is_refused_in_training_and_in_prediction() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = by_site(json!([{"class": SCALE}]));
    let mut data = sites(SITES);
    let record = run(steps.clone(), &data).unwrap();
    let text = |error: String, text: &str| assert!(error.contains(text), "{error}");
    let rows = [0, 1, 2];
    for (metadata, expected) in [
        (Value::Null, "a branch by metadata `site` needs this metadata column"),
        (json!({"batch": ["a", "b", "c"]}), "a branch by metadata `site` needs this metadata column"),
        (json!({"site": ["B", null, null]}), "has no group for 2 row(s): `q1` without a value, `q2` without a value. "),
        (json!({"site": ["C", "B", "D"]}), "has no group for 2 row(s): `q0` of `C`, `q2` of `D`. The groups of the training rows are {\"A 1\", \"B\", \"Lot é\"}"),
        (json!({"site": ["B", "B"]}), "one value for each of the 3 samples"),
        (json!({"site": [1, 2, 3]}), "accepts text or null"),
    ] {
        text(ask(&record, &data, &rows, metadata).unwrap_err(), expected);
    }

    data["dataset"]["metadata"]["site"][3] = Value::Null;
    text(
        run(steps.clone(), &data).unwrap_err(),
        "`site`: 1 row(s) have no value",
    );
    let without = super::data();
    text(
        run(steps, &without).unwrap_err(),
        "no metadata column `site`",
    );
    let pca = json!([{"class": "n4m:preprocessing.feature_selection.flexible_pca", "params": {"n_components": 2}}]);
    let snv = json!([{"class": SNV}]);
    text(
        run(by_site(json!({"A 1": snv, "B": pca, "Lot é": snv})), &sites(SITES)).unwrap_err(),
        "a branch by metadata `site` cannot put the rows together: the group `A 1` gives 7 columns, the group `B` 2",
    );
}
