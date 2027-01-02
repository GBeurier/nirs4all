//! Branches by a metadata column: the chain of a row is the one of its group.
use super::*;

/// The rows do not show the groups in the order of the names.
pub(super) const SITES: [&str; 12] = [
    "Lot é", "B", "A 1", "B", "A 1", "Lot é", "A 1", "Lot é", "B", "B", "Lot é", "A 1",
];

pub(super) fn sites(values: [&str; 12]) -> Value {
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
pub(super) fn ask(
    record: &Value,
    data: &Value,
    rows: &[usize],
    metadata: Value,
) -> Result<Value, String> {
    let names = rows.iter().map(|i| format!("q{i}")).collect::<Vec<_>>();
    let x = rows.iter().map(|i| values(data, *i)).collect::<Vec<_>>();
    let mut request = json!({"model": record, "sample_ids": names, "x": x});
    if !metadata.is_null() {
        request["metadata"] = metadata;
    }
    let replay = crate::pipeline_workflow::predict(&request, &library(), "dsl-replay")?;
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
    let retrained =
        crate::pipeline_workflow::run(&retrained, "spectra", &library(), "dsl-retrain").unwrap();
    assert_eq!(oof(&retrained), oof(&record));
}

/// Each group chooses for itself. The choices of the groups are the ones of complete branches
/// that name every group.
#[test]
fn each_group_has_its_own_choice() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = sites(SITES);
    let (scale, snv) = (json!([{"class": SCALE}]), json!([{"class": SNV}]));
    let choice = json!([{"_or_": [{"class": SCALE}, {"class": SNV}]}]);
    let record = run(by_site(choice), &data).unwrap();
    let all = oof(&record);
    assert_eq!(all.len(), 8);
    let mut alone = Vec::new();
    for (index, chosen) in all.iter().enumerate() {
        let own = |at: usize| if index >> at & 1 == 0 { &scale } else { &snv };
        let named = json!({"A 1": own(2), "B": own(1), "Lot é": own(0)});
        let one = run(by_site(named), &data).unwrap();
        assert_eq!(*chosen, oof(&one)[0], "{index}");
        alone.push(one);
    }
    let best = record["training_outcome"]["selected_variant_id"].as_str();
    let variants = record["training_outcome"]["effective_plan"]["variants"].as_array();
    let mut variants = variants.unwrap().iter();
    let best = variants.position(|variant| variant["variant_id"].as_str() == best);
    let rows = everything();
    let ask = |record: &Value| ask(record, &data, &rows, labels(&rows)).unwrap();
    assert_eq!(ask(&record), ask(&alone[best.unwrap()]));
}

/// The test rows take the chain of their group too.
#[test]
fn a_test_row_goes_to_its_group() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = sites(SITES);
    let parts = (0..12).map(|i| if i % 5 == 0 { "test" } else { "train" });
    data["dataset"]["partitions"] =
        json!({"dtype": "<U5", "shape": [12], "values": parts.collect::<Vec<_>>()});
    for i in [0, 5, 10] {
        data["fold_ids"][i] = Value::Null;
    }
    let snv = json!({"class": SNV});
    let record = run(by_site(json!([snv])), &data).unwrap();
    let plain = run(json!([snv, ridge()]), &data).unwrap();
    let test = |record: &Value| {
        let rows = record["results"]["predictions"].as_array().unwrap().iter();
        let rows = rows.filter(|row| row["partition"] == "test");
        rows.map(|row| row["y_pred"].clone()).collect::<Vec<_>>()
    };
    assert_eq!(test(&record), test(&plain));
    assert!(!test(&record).is_empty());
    // No chain learned from the group of this test row: the scores have the other rows.
    let id = data["dataset"]["sample_ids"][5].clone();
    data["dataset"]["metadata"]["site"][5] = json!("C");
    let record = run(by_site(json!([snv])), &data).unwrap();
    let told = warnings(&record).join(" ");
    let expected = format!(
        "1 of 3 test rows have no prediction and are left out of the test scores: {} (of the `site` `C`, which no training row has)",
        id.as_str().unwrap()
    );
    assert!(told.contains(&expected), "{told}");
    let left = &record["results"]["manifest"]["run"]["test_rows_without_prediction"];
    let reason = "of the `site` `C`, which no training row has";
    assert_eq!(*left, json!([{"sample_id": id, "reason": reason}]));
}

/// The rows without a value, and those of a group without a branch, take no part in the
/// run, as rows of another partition.
#[test]
fn the_training_rows_without_a_branch_are_left_out_and_counted() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = sites(SITES);
    let mut fewer = data.clone();
    let parts = (0..12).map(|i| {
        if [0, 8].contains(&i) {
            "predict"
        } else {
            "train"
        }
    });
    fewer["dataset"]["partitions"] =
        json!({"dtype": "<U7", "shape": [12], "values": parts.collect::<Vec<_>>()});
    for i in [0, 8] {
        fewer["fold_ids"][i] = Value::Null;
    }
    let every = json!([{"class": SCALE}]);
    let expected = run(by_site(every.clone()), &fewer).unwrap();
    let rows = everything();
    let asked = |record: &Value| ask(record, &data, &rows, labels(&rows)).unwrap();
    let named = json!({"A 1": every, "B": every, "Lot é": every});
    for (cell, steps, why) in [
        (Value::Null, every.clone(), "2 without a `site`"),
        (
            json!("C"),
            named,
            "2 of the `site` `C`, which has no branch",
        ),
    ] {
        let mut some = data.clone();
        for i in [0, 8] {
            some["dataset"]["metadata"]["site"][i] = cell.clone();
        }
        let record = run(by_site(steps), &some).unwrap();
        assert_eq!(oof(&record), oof(&expected));
        close(&asked(&record), &asked(&expected));
        let told = warnings(&record).join(" ");
        let text = "2 of 12 training rows take no part in the run";
        assert!(told.contains(&format!("{text}: {why}")), "{told}");
    }
}

/// `values` joins the values of the column in groups, as a column with the joined groups does,
/// and `min_samples` leaves out the rows of a smaller group.
#[test]
fn the_values_of_a_column_are_joined_and_a_small_group_takes_no_part() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = sites(SITES);
    let every = json!([{"class": SCALE}]);
    let train = |options: Value| {
        let mut branch = json!({"by_metadata": "site", "steps": every});
        for (key, value) in options.as_object().unwrap() {
            branch[key] = value.clone();
        }
        run(
            json!([{"branch": branch, "name": "sites"}, {"merge": "features"}, ridge()]),
            &data,
        )
    };
    let joined = SITES.map(|site| if site == "Lot é" { "south" } else { "north" });
    let expected = run(by_site(every.clone()), &sites(joined)).unwrap();
    let values = json!({"north": ["A 1", "B"], "south": "Lot é"});
    let record = train(json!({"values": values})).unwrap();
    assert_eq!(oof(&record), oof(&expected));
    let rows = everything();
    let cells = json!({"site": joined});
    close(
        &ask(&record, &data, &rows, labels(&rows)).unwrap(),
        &ask(&expected, &data, &rows, cells).unwrap(),
    );
    let one = train(json!({"values": {"north": ["A 1", "B"]}})).unwrap();
    let large = train(json!({"values": values, "min_samples": 5})).unwrap();
    assert_eq!(oof(&large), oof(&one));
    let told = warnings(&large).join(" ");
    let text =
        "4 of the `site` `Lot é`, whose group has 4 training rows, and `min_samples` asks for 5";
    assert!(told.contains(text), "{told}");
    let refused = train(json!({"min_samples": 5})).unwrap_err();
    assert!(refused.contains("`min_samples` asks for 5"), "{refused}");
}

/// A column of whole numbers holds floats when one of its cells is empty. The groups are the same.
#[test]
fn a_group_is_the_same_as_a_number_and_as_text() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let numbers = SITES.map(|site| {
        1 + ["A 1", "B", "Lot é"]
            .iter()
            .position(|name| *name == site)
            .unwrap()
    });
    let steps = by_site(json!([{"class": SCALE}]));
    let trained = |cell: &dyn Fn(usize) -> Value| {
        let mut data = data();
        let cells = numbers.map(cell);
        data["dataset"]["metadata"] = json!({"site": cells});
        run(steps.clone(), &data).unwrap()
    };
    let rows = everything();
    let texts = trained(&|site| json!(site.to_string()));
    let expected = ask(
        &texts,
        &data(),
        &rows,
        json!({"site": numbers.map(|site| site.to_string())}),
    )
    .unwrap();
    for record in [
        trained(&|site| json!(site as f64)),
        trained(&|site| json!(site)),
    ] {
        assert_eq!(oof(&record), oof(&texts));
        for cells in [json!(numbers), json!(numbers.map(|site| site as f64))] {
            assert_eq!(
                ask(&record, &data(), &rows, json!({"site": cells})).unwrap(),
                expected
            );
        }
    }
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
fn a_row_of_an_unknown_group_is_refused_in_prediction() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = by_site(json!([{"class": SCALE}]));
    let data = sites(SITES);
    let record = run(steps.clone(), &data).unwrap();
    let text = |error: String, text: &str| assert!(error.contains(text), "{error}");
    let rows = [0, 1, 2];
    for (metadata, expected) in [
        (Value::Null, "a branch by metadata `site` needs this metadata column"),
        (json!({"batch": ["a", "b", "c"]}), "a branch by metadata `site` needs this metadata column"),
        (json!({"site": ["B", null, null]}), "has no group for 2 row(s): `q1` without a value, `q2` without a value. "),
        (json!({"site": ["C", "B", "D"]}), "has no group for 2 row(s): `q0` of `C`, `q2` of `D`. The groups of the training rows are `A 1`, `B`, `Lot é`"),
        (json!({"site": ["B", "B"]}), "one value for each of the 3 samples"),
        (json!({"site": [1, 2.0, true]}), "has no group for 3 row(s): `q0` of `1`, `q1` of `2`, `q2` of `true`. "),
    ] {
        text(ask(&record, &data, &rows, metadata).unwrap_err(), expected);
    }

    let mut other = data.clone();
    let named = json!({"farm": SITES, "batch": vec![1; 12]});
    other["dataset"]["metadata"] = named;
    text(
        run(steps.clone(), &other).unwrap_err(),
        "no metadata column `site`; they have `batch`, `farm`",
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

/// One model for each group: the steps and a ridge in the list, and nothing after
/// the merge.
fn group_models(steps: &[Value]) -> Value {
    let steps = [steps, &[ridge()]].concat();
    json!([{"branch": {"by_metadata": "site", "steps": steps}}, {"merge": "concat"}])
}

/// Each of the three folds holds rows of two groups only out.
fn group(row: usize) -> &'static str {
    ["B", "A 1", "Lot é", "Lot é", "B", "A 1"][row % 6]
}

fn grouped() -> Value {
    let mut data = residual::full_table();
    let sites = residual::everything().into_iter().map(group);
    data["dataset"]["metadata"] = json!({"site": sites.collect::<Vec<_>>()});
    data
}

/// The out-of-fold rows of the join; each model has its own block beside it.
fn joined_oof(record: &Value) -> BTreeMap<String, f64> {
    let outcome = &record["training_outcome"];
    let output = &outcome["outputs"][0]["binding"]["node_id"];
    let mut blocks = outcome["oof_averages"].as_array().unwrap().iter();
    let block = blocks.find(|block| block["predictions"]["producer_node"] == *output);
    let block = &block.unwrap()["predictions"];
    let ids = block["unit_ids"].as_array().unwrap().iter();
    let ids = ids.map(|unit| unit["id"].as_str().unwrap().to_string());
    let values: Vec<Vec<f64>> = serde_json::from_value(block["values"].clone()).unwrap();
    ids.zip(values.into_iter().map(|row| row[0])).collect()
}

/// The final predictions of the stored model for `rows`, each with its group.
fn ask_groups(record: &Value, rows: &[usize]) -> BTreeMap<usize, f64> {
    let stored = crate::native_pipeline_contract::read_pipeline(&record.to_string()).unwrap();
    let names = rows.iter().map(|row| format!("q{row}")).collect::<Vec<_>>();
    let x = rows.iter().map(|row| residual::spectrum(*row));
    let request = json!({"model": stored, "sample_ids": names, "x": x.collect::<Vec<_>>(),
        "metadata": {"site": rows.iter().map(|row| group(*row)).collect::<Vec<_>>()}});
    let replay = crate::pipeline_workflow::predict(&request, &library(), "groups-replay").unwrap();
    let blocks = replay["outputs"][0]["predictions"].as_array().unwrap();
    assert_eq!(blocks.len(), 1);
    // Like one model, the join answers in the order of the request.
    assert_eq!(blocks[0]["sample_ids"], request["sample_ids"]);
    let ids = blocks[0]["sample_ids"].as_array().unwrap().iter();
    let values: Vec<Vec<f64>> = serde_json::from_value(blocks[0]["values"].clone()).unwrap();
    let row = |id: &Value| id.as_str().unwrap()[1..].parse::<usize>().unwrap();
    let asked = ids.map(row).zip(values.into_iter().map(|row| row[0]));
    let asked = asked.collect::<BTreeMap<_, _>>();
    assert_eq!(asked.len(), rows.len());
    asked
}

/// The recipe gives, for the rows of a group, what the same steps give when they are
/// trained on a table with the rows of this group alone.
#[test]
fn one_model_for_each_group_is_the_model_of_the_rows_of_the_group() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = grouped();
    let new = [103, 100, 105, 101, 104, 102];
    for (before, steps) in [
        (vec![], vec![]),
        (vec![], vec![json!({"class": SCALE}), json!({"class": SNV})]),
        (vec![json!({"class": SNV})], vec![json!({"class": SCALE})]),
    ] {
        let mut dsl = before.clone();
        dsl.extend(group_models(&steps).as_array().unwrap().clone());
        let record = run(json!(dsl), &data).unwrap();
        let oof = joined_oof(&record);
        assert_eq!(oof.len(), residual::ROWS);
        let asked = ask_groups(&record, &new);
        for site in ["A 1", "B", "Lot é"] {
            let rows = residual::everything().into_iter();
            let rows = rows.filter(|row| group(*row) == site).collect::<Vec<_>>();
            let y = rows.iter().copied().map(residual::target);
            let folds = rows.iter().map(|row| format!("f{}", row % 3)).collect();
            let alone = residual::table(&rows, &y.collect::<Vec<_>>(), Some(folds));
            let model = [before.clone(), steps.clone(), vec![ridge()]].concat();
            let alone = run(json!(model), &alone).unwrap();
            for (id, value) in super::oof(&alone).remove(0) {
                assert!((oof[&id] - value[0]).abs() < 1e-9, "{site} {id}");
            }
            let own = new.iter().copied().filter(|row| group(*row) == site);
            let own = own.collect::<Vec<_>>();
            for (row, value) in residual::predict_rows(&alone, &own) {
                assert!((asked[&row] - value).abs() < 1e-9, "{site} {row}");
            }
        }
        // The rows of the result name the group as the data do.
        let rows = |request| crate::results(&record["results"], &request).unwrap();
        for site in ["A 1", "B", "Lot é"] {
            let filters = json!({"branch_name": site, "fold_id": "avg"});
            let found = rows(json!({"name": "query", "filters": filters}));
            assert!(
                found.len() == 2 && found[0]["branch_name"] == site,
                "{site}"
            );
        }
        // One model alone answers when the new rows have one group.
        for row in &new[..3] {
            assert_eq!(ask_groups(&record, &[*row])[row], asked[row]);
        }
        let request = json!({"dataset": data, "pipeline": record["config"]["pipeline"]});
        let retrained =
            crate::pipeline_workflow::run(&request, "spectra", &library(), "groups-retrain")
                .unwrap();
        assert_eq!(joined_oof(&retrained), oof);
        assert_eq!(warnings(&record), Vec::<String>::new());

        // The score is the one of the joined rows.
        let y = &data["dataset"]["y"]["values"];
        let ids = data["dataset"]["sample_ids"].as_array().unwrap().iter();
        let gaps = ids.zip(y.as_array().unwrap());
        let gaps = gaps.map(|(id, y)| (oof[id.as_str().unwrap()] - y.as_f64().unwrap()).powi(2));
        let rmse = (gaps.sum::<f64>() / residual::ROWS as f64).sqrt();
        let reports = record["training_outcome"]["score_set"]["reports"].as_array();
        let average = reports.unwrap().iter().find(|report| {
            report["producer_node"]
                .as_str()
                .unwrap()
                .starts_with("merge:")
                && report["partition"] == "validation"
                && report["fold_id"] == "avg"
        });
        let score = average.unwrap()["metrics"]["rmse"].as_f64().unwrap();
        assert!((score - rmse).abs() < 1e-9, "{score} {rmse}");
    }
}

/// The same steps with the target `y`, trained on the rows of one group alone.
fn alone(steps: &[Value], site: &str, y: &dyn Fn(usize) -> f64) -> Value {
    let rows = residual::everything().into_iter();
    let rows = rows.filter(|row| group(*row) == site).collect::<Vec<_>>();
    let y = rows.iter().map(|row| y(*row)).collect::<Vec<_>>();
    let folds = rows.iter().map(|row| format!("f{}", row % 3)).collect();
    run(json!(steps), &residual::table(&rows, &y, Some(folds))).unwrap()
}

/// The out-of-fold rows of the join of each pipeline of a run.
fn joined_oofs(record: &Value) -> Vec<BTreeMap<String, f64>> {
    let outcome = &record["training_outcome"];
    let others = outcome["variant_oof_averages"].as_array();
    let variants = outcome["effective_plan"]["variants"].as_array().unwrap();
    let of = |variant: &Value| {
        let mut others = others.into_iter().flatten();
        let other = others.find(|other| other["variant_id"] == variant["variant_id"]);
        let blocks = other.map_or(&outcome["oof_averages"], |other| &other["oof_averages"]);
        let mut blocks = blocks.as_array().unwrap().iter();
        let joins = |block: &&Value| {
            let node = block["predictions"]["producer_node"].as_str().unwrap();
            node.contains("merge") && block["predictions"]["fold_id"] == "avg"
        };
        let block = &blocks.find(joins).unwrap()["predictions"];
        let ids = block["unit_ids"].as_array().unwrap().iter();
        let ids = ids.map(|unit| unit["id"].as_str().unwrap().to_string());
        let values: Vec<Vec<f64>> = serde_json::from_value(block["values"].clone()).unwrap();
        ids.zip(values.into_iter().map(|row| row[0])).collect()
    };
    variants.iter().map(of).collect()
}

/// A row that `exclude` removes trains neither the model of its group nor another one, a copy
/// is a row of the group of its original, and a step learns from the rows of its group: each
/// list gives what it gives on a table with the rows of the group alone.
#[test]
fn every_step_of_a_list_reads_the_rows_of_its_group() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    // Without an intercept, the origin of the target matters to this model.
    let bare = json!({"model": {"class": RIDGE, "params":
        {"alpha": 0.3, "center_x": false, "scale_x": false, "center_y": false}}});
    let (snv, scale) = (json!({"class": SNV}), json!({"class": SCALE}));
    let exclude = json!({"exclude": {"class": "n4m:filters.y_outlier",
        "params": {"method": "zscore", "threshold": 1.25}}});
    let copies = json!({"sample_augmentation": {"transformers":
        ["n4m:augmentation.noise.gaussian_noise"], "count": 2, "random_state": 3}});
    let features = json!({"merge": "features"});
    // The groups have other levels of the target.
    let level = |row: usize| match group(row) {
        "A 1" => residual::target(row),
        "B" => 40.0 + 3.0 * residual::target(row),
        _ => -25.0 + residual::target(row),
    };
    let mut data = grouped();
    let y = residual::everything().into_iter().map(level);
    data["dataset"]["y"]["values"] = json!(y.collect::<Vec<_>>());
    let new = (100..106).collect::<Vec<_>>();
    let mut plain = None;
    for steps in [
        vec![scale.clone(), bare.clone()],
        vec![exclude.clone(), scale.clone(), bare.clone()],
        vec![copies.clone(), scale.clone(), bare.clone()],
        vec![exclude.clone(), copies.clone(), scale.clone(), bare.clone()],
        vec![scale.clone(), copies.clone(), exclude.clone(), bare.clone()],
        vec![json!({"y_processing": scale}), scale.clone(), bare.clone()],
        vec![
            exclude.clone(),
            json!({"y_processing": scale}),
            copies.clone(),
            bare.clone(),
        ],
        vec![
            json!({"branch": [[snv], [scale]]}),
            features.clone(),
            bare.clone(),
        ],
        vec![
            exclude.clone(),
            json!({"branch": [[snv], []]}),
            features.clone(),
            bare.clone(),
        ],
        // The first step of a list reads the dataset itself.
        vec![
            json!({"branch": [[], [scale]]}),
            features.clone(),
            bare.clone(),
        ],
        vec![json!({"feature_augmentation": [snv, scale]}), bare.clone()],
        vec![json!({"concat_transform": [snv, scale]}), bare.clone()],
    ] {
        let dsl = json!([{"branch": {"by_metadata": "site", "steps": steps}}]);
        let record = run(dsl, &data).unwrap_or_else(|error| panic!("{steps:?}: {error}"));
        let oof = joined_oof(&record);
        assert_eq!(oof.len(), residual::ROWS);
        let asked = ask_groups(&record, &new);
        for site in ["A 1", "B", "Lot é"] {
            let alone = alone(&steps, site, &level);
            for (id, value) in super::oof(&alone).remove(0) {
                let gap = (oof[&id] - value[0]).abs();
                assert!(gap < 1e-8, "{steps:?}: {site} {id}: {gap}");
            }
            let own = new.iter().copied().filter(|row| group(*row) == site);
            for (row, value) in residual::predict_rows(&alone, &own.collect::<Vec<_>>()) {
                let gap = (asked[&row] - value).abs();
                assert!(gap < 1e-8, "{steps:?}: {site} {row}: {gap}");
            }
        }
        // The first list is the one that the other ones change.
        let plain = plain.get_or_insert_with(|| oof.clone());
        assert!(
            steps.len() == 2 && steps[0] == scale || *plain != oof,
            "{steps:?}"
        );
    }
}

/// A list with two models gives two pipelines, each with one model for each group.
#[test]
fn a_list_with_two_models_is_two_pipelines() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (ridge, scale) = (ridge(), json!({"class": SCALE}));
    let exclude = json!({"exclude": {"class": "n4m:filters.y_outlier",
        "params": {"method": "zscore", "threshold": 1.25}}});
    let branch = |steps: &[Value]| json!({"branch": {"by_metadata": "site", "steps": steps}});
    let (first, second) = (
        vec![ridge.clone()],
        vec![exclude.clone(), scale.clone(), ridge.clone()],
    );
    let data = grouped();
    for dsl in [
        json!([branch(&[
            ridge.clone(),
            exclude.clone(),
            scale.clone(),
            ridge.clone()
        ])]),
        // The steps after the branch run in each group.
        json!([branch(std::slice::from_ref(&ridge)), exclude, scale, ridge]),
    ] {
        let record = run(dsl, &data).unwrap();
        let [one, two] = joined_oofs(&record).try_into().unwrap();
        for (oof, steps) in [(one, &first), (two, &second)] {
            assert_eq!(oof.len(), residual::ROWS);
            for site in ["A 1", "B", "Lot é"] {
                for (id, value) in super::oof(&alone(steps, site, &residual::target)).remove(0) {
                    assert!((oof[&id] - value[0]).abs() < 1e-8, "{site} {id}");
                }
            }
        }
    }
}

#[test]
fn group_models_keep_the_rows_of_their_site_without_a_merge() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = grouped();
    data["fold_ids"] = json!(vec![Value::Null; residual::ROWS]);
    let split =
        json!({"split": "shuffle_split", "n_splits": 2, "random_state": 42, "test_size": 0.3});
    let record = run(
        json!([split, {"branch": {"by_metadata": "site", "steps": [ridge()]}}]),
        &data,
    )
    .unwrap();
    let rows = crate::results(
        &record["results"],
        &json!({"name": "query", "arrays": true}),
    )
    .unwrap();
    let mut groups = BTreeSet::new();
    for row in rows.iter().filter(|row| {
        row["partition"] == "val" && row["fold_id"].as_str().unwrap().starts_with("fold")
    }) {
        if let Some(site) = row["branch_name"].as_str() {
            groups.insert(site);
            let samples = row["sample_indices"].as_array().unwrap();
            assert!(!samples.is_empty());
            for sample in samples {
                assert_eq!(site, group(sample.as_u64().unwrap() as usize));
            }
        }
    }
    assert_eq!(groups, BTreeSet::from(["A 1", "B", "Lot é"]));
}

/// A step on the target comes before the branch, so it learns from the training rows of
/// every group.
#[test]
fn the_models_of_the_groups_share_the_scale_of_the_target() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    // Without an intercept, the origin of the target matters to this model.
    let model = json!({"model": {"class": RIDGE, "params":
        {"alpha": 0.3, "center_x": false, "scale_x": false, "center_y": false}}});
    let mut data = grouped();
    let far = |row: usize| 50.0 + 4.0 * residual::target(row);
    let y = residual::everything().into_iter().map(far);
    let y = y.collect::<Vec<_>>();
    data["dataset"]["y"]["values"] = json!(y);
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let spread = y.iter().map(|y| (y - mean).powi(2)).sum::<f64>();
    let deviation = (spread / y.len() as f64).sqrt();
    let record = run(
        json!([{"y_processing": {"class": SCALE}},
            {"branch": {"by_metadata": "site", "steps": [model]}}, {"merge": "concat"}]),
        &data,
    )
    .unwrap();
    let mut rows = record["results"]["predictions"].as_array().unwrap().iter();
    assert!(rows.any(|row| row["model_name"] == "ridge by site"));
    let new = (100..106).collect::<Vec<_>>();
    let asked = ask_groups(&record, &new);
    for site in ["A 1", "B", "Lot é"] {
        let rows = residual::everything().into_iter();
        let rows = rows.filter(|row| group(*row) == site).collect::<Vec<_>>();
        let scaled = rows.iter().map(|row| (far(*row) - mean) / deviation);
        let alone = residual::table(&rows, &scaled.collect::<Vec<_>>(), None);
        let alone = run(json!([model]), &alone).unwrap();
        let own = new.iter().copied().filter(|row| group(*row) == site);
        for (row, value) in residual::predict_rows(&alone, &own.collect::<Vec<_>>()) {
            let value = value * deviation + mean;
            assert!((asked[&row] - value).abs() < 1e-8, "{site} {row}");
        }
    }
}

/// The third fold validates all the rows of `C`, so no fold has a model for them. The final
/// model of `C` learns from its four rows, and the score reads the eight others.
#[test]
fn a_group_that_no_fold_can_predict_has_a_final_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut absent = ["A"; 12];
    for i in [2, 5, 8, 11] {
        absent[i] = "C";
    }
    let record = run(group_models(&[json!({"class": SCALE})]), &sites(absent)).unwrap();
    let told = warnings(&record);
    let told = told
        .iter()
        .find(|text| text.contains("cannot be predicted"));
    assert!(told.unwrap().starts_with(
        "4 training rows cannot be predicted in cross-validation, of the `site` `C`: "
    ));
    assert_eq!(record["results"]["manifest"]["run"]["unpredicted_rows"], 4);
    let rows = record["results"]["predictions"].as_array().unwrap();
    let of = |partition: &str, fold: &str, branch: Value| {
        let mut found = rows.iter().filter(|row| {
            row["partition"] == partition
                && row["fold_id"] == fold
                && record["results"]["manifest"]["run"]["models"][row["score_links"]
                    [if partition == "val" { "val" } else { "train" }]["report"]["producer_node"]
                    .as_str()
                    .unwrap()]["branch"]
                    == branch
        });
        found
            .next()
            .map(|row| row["sample_indices"].as_array().unwrap().len())
    };
    assert_eq!(of("val", "avg", Value::Null), Some(8));
    assert_eq!(of("val", "avg", json!("C")), None);
    assert_eq!(of("train", "final", json!("C")), Some(4));
}

/// Neither a filter nor a new row can ask a model of another group.
#[test]
fn a_group_without_its_own_model_is_refused() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let text = |error: String, text: &str| assert!(error.contains(text), "{error}");
    let models = group_models(&[json!({"class": SCALE})]);
    let mut classes = sites(SITES);
    classes["dataset"]["y"] =
        json!({"dtype": "int64", "shape": [12], "values": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]});
    classes["dataset"]["task_type"] = json!("classification");
    text(
        run(models.clone(), &classes).unwrap_err(),
        "learns numbers, and the dataset declares a classification",
    );

    // The filter removes both rows of `B` where they are in training.
    let mut sites = ["A"; 12];
    sites[0] = "B";
    sites[1] = "B";
    let mut data = super::metadata::sites(sites);
    data["dataset"]["y"]["values"][0] = json!(1e3);
    data["dataset"]["y"]["values"][1] = json!(-1e3);
    let filter = json!({"exclude": {"class": "n4m:filters.y_outlier",
        "params": {"method": "zscore", "threshold": 2.0}}});
    text(
        run(json!([filter, models[0], models[1]]), &data).unwrap_err(),
        "`B` keeps no training row in",
    );

    let record = run(models, &super::metadata::sites(SITES)).unwrap();
    let data = super::data();
    for (metadata, expected) in [
        (
            Value::Null,
            "a branch by metadata `site` needs this metadata column",
        ),
        (
            json!({"site": ["C", "B"]}),
            "has no group for 1 row(s): `q0` of `C`",
        ),
    ] {
        text(
            ask(&record, &data, &[0, 1], metadata).unwrap_err(),
            expected,
        );
    }
}

/// One opening of the model answers each batch as a call of its own does, whatever the groups
/// and the order of the rows of the batch before.
#[test]
fn an_opened_model_forgets_the_rows_of_the_batch_before() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = sites(SITES);
    let record = run(by_site(json!([{"class": SCALE}])), &data).unwrap();
    let mut opened = FittedPipeline::open(&record, &library(), "dsl-replay").unwrap();
    let batch = |rows: &[usize], x: Vec<Vec<f64>>| {
        let names = rows.iter().map(|i| format!("q{i}")).collect::<Vec<_>>();
        let batch = json!({"model": record, "sample_ids": names, "x": x, "metadata": labels(rows)});
        read_rows(&batch, "batch", &[], None).unwrap()
    };
    let spectra = |rows: &[usize]| rows.iter().map(|i| values(&data, *i)).collect::<Vec<_>>();
    for rows in [vec![0, 1, 2, 3], vec![3, 2], vec![5], everything()] {
        let answer = opened
            .answer(batch(&rows, spectra(&rows)), "dsl-replay")
            .unwrap();
        let alone = ask(&record, &data, &rows, labels(&rows)).unwrap();
        assert_eq!(answer["outputs"][0]["predictions"][0]["values"], alone);
        // The signed record holds the same answer.
        let signed = opened
            .replay(batch(&rows, spectra(&rows)), "dsl-replay")
            .unwrap();
        assert_eq!(json!(signed.outputs), answer["outputs"]);
        assert_eq!(json!(signed.lineage), answer["lineage"]);
        // A batch that is refused leaves the model as it was.
        assert!(opened
            .answer(batch(&[0], vec![vec![1.0]]), "dsl-replay")
            .is_err());
    }
}
