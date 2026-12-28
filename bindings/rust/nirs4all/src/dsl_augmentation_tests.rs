//! `sample_augmentation`: copies of the training rows, by one augmenter or by several.
//! The scores of shared scenarios come from an independent reference
//! (`conformance/tools/derive_augmentation_scenarios.py`). These tests check the rows.
use super::*;

const NOISE: &str = "n4m:augmentation.noise.gaussian_noise";
const GAIN: &str = "n4m:augmentation.noise.multiplicative_noise";
const MIXUP: &str = "n4m:augmentation.mixup.mixup";

fn ridge() -> Value {
    json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}})
}

/// Two augmenters with `options`.
fn copies(options: Value) -> Value {
    let mut step = json!({"transformers": [NOISE, GAIN]});
    for (key, value) in options.as_object().unwrap() {
        step[key] = value.clone();
    }
    json!({"sample_augmentation": step})
}

/// Rows 0 to 6 and 7 to 11 have two classes; rows 0 to 7 and 8 to 11 have two sites.
fn classes() -> Value {
    let mut data = data();
    data["dataset"]["task_type"] = json!("classification");
    data["dataset"]["target_names"] = json!(["class"]);
    data["dataset"]["y"] = json!({"dtype": "int64", "shape": [12],
        "values": (0..12).map(|i| i32::from(i > 6)).collect::<Vec<_>>()});
    data["dataset"]["metadata"] = json!({"site": (0..12).map(|i| ["Sète", "Le Mans"][usize::from(i > 7)]).collect::<Vec<_>>()});
    data
}

fn lda() -> Value {
    json!({"model": {"class": "n4m:models.classification.pls_lda", "params": {"n_components": 2}}})
}

type Copies = BTreeMap<String, Vec<Vec<String>>>;

/// The originals that each step copies, by held-out fold or `refit`, and the number of
/// rows of each model fit.
fn made(record: &Value) -> (Copies, BTreeMap<String, f64>) {
    let (mut steps, mut models) = (Copies::new(), BTreeMap::new());
    for node in record["training_outcome"]["lineage"].as_array().unwrap() {
        let fold = node["fold_id"].as_str().unwrap_or("refit");
        if let Some(rows) = node["metrics"]["native_fit_rows"].as_f64() {
            models.insert(fold.to_string(), rows);
        }
        if let Some(origins) = node["fit_observation"].get("origins") {
            let origins = serde_json::from_value::<Vec<String>>(origins.clone()).unwrap();
            assert_eq!(node["fit_observation"]["generated_count"], origins.len());
            steps.entry(fold.to_string()).or_default().push(origins);
        }
    }
    (steps, models)
}

/// The training rows of each fold and of the refit, from the effective plan.
fn training(record: &Value) -> BTreeMap<String, BTreeSet<String>> {
    let plan = &record["training_outcome"]["effective_plan"];
    let folds = plan["fold_set"]["folds"].as_array().unwrap().iter();
    let mut rows = folds
        .map(|fold| {
            let rows = serde_json::from_value(fold["train_sample_ids"].clone()).unwrap();
            (fold["fold_id"].as_str().unwrap().to_string(), rows)
        })
        .collect::<BTreeMap<_, BTreeSet<_>>>();
    let every = rows.values().flatten().cloned().collect();
    rows.insert("refit".into(), every);
    rows
}

fn close(left: &Value, right: &Value) {
    let [left, right] =
        [left, right].map(|v| serde_json::from_value::<Vec<Vec<f64>>>(v.clone()).unwrap());
    assert_eq!(left.len(), right.len());
    for (a, b) in left.iter().flatten().zip(right.iter().flatten()) {
        assert!((a - b).abs() < 1e-10 * (1.0 + b.abs()), "{a} != {b}");
    }
}

fn close_oof(left: &Value, right: &Value) {
    let (left, right) = (oof(left), oof(right));
    assert_eq!(left.len(), right.len());
    for (left, right) in left.iter().zip(&right) {
        assert!(left.keys().eq(right.keys()));
        for (id, values) in left {
            close(&json!([values]), &json!([right[id]]));
        }
    }
}

/// The intervals come from the training rows of each fit, and all of them reach one size.
/// The target 3 is on the first cut of the final model, and belongs to the interval below.
#[test]
fn a_numeric_target_is_balanced_by_intervals() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let targets = [0.0, 0.2, 0.3, 0.9, 1.1, 1.4, 1.5, 2.0, 3.0, 5.0, 5.0, 9.0];
    let mut data = data();
    let shape = data["dataset"]["y"]["shape"].as_array().unwrap().len();
    data["dataset"]["y"]["values"] = targets
        .iter()
        .map(|y| if shape == 1 { json!(y) } else { json!([y]) })
        .collect();
    let ids = serde_json::from_value::<Vec<String>>(data["dataset"]["sample_ids"].clone());
    let ids = ids.unwrap();
    // Upper edges of the intervals but the last one, and the interval of a value.
    let edges = |own: &[f64], quantile: bool| {
        let mut own = own.to_vec();
        own.sort_by(f64::total_cmp);
        let at = |part: f64| {
            let place = part * (own.len() - 1) as f64;
            let low = own[place.floor() as usize];
            let high = own[place.ceil() as usize];
            low + (high - low) * place.fract()
        };
        let wide = |part: f64| own[0] + (own[own.len() - 1] - own[0]) * part;
        [1.0 / 3.0, 2.0 / 3.0].map(|part| if quantile { at(part) } else { wide(part) })
    };
    for (strategy, balancing) in [
        ("equal_width", "sample"),
        ("equal_width", "value"),
        ("quantile", "sample"),
    ] {
        let options = json!({"balance": "y", "target_size": 9, "bins": 3,
            "binning_strategy": strategy, "bin_balancing": balancing});
        let record = run(json!([copies(options), ridge()]), &data).unwrap();
        let (steps, _) = made(&record);
        for (fold, rows) in training(&record) {
            let row = |id: &String| ids.iter().position(|one| one == id).unwrap();
            let own = rows.iter().map(|id| targets[row(id)]).collect::<Vec<_>>();
            let edges = edges(&own, strategy == "quantile");
            let interval = |y: f64| edges.iter().filter(|edge| **edge < y).count();
            let mut sizes = BTreeMap::<usize, usize>::new();
            let mut shares = BTreeMap::<(usize, String), usize>::new();
            for id in &rows {
                let y = targets[row(id)];
                *sizes.entry(interval(y)).or_default() += 1;
                let name = if balancing == "value" {
                    y.to_string()
                } else {
                    id.clone()
                };
                shares.entry((interval(y), name)).or_default();
            }
            for id in &steps[&fold][0] {
                assert!(rows.contains(id), "{fold}: {id}");
                let y = targets[row(id)];
                *sizes.get_mut(&interval(y)).unwrap() += 1;
                let name = if balancing == "value" {
                    y.to_string()
                } else {
                    id.clone()
                };
                *shares.get_mut(&(interval(y), name)).unwrap() += 1;
            }
            assert!(
                sizes.values().all(|size| *size == 9),
                "{fold} {strategy}: {sizes:?}"
            );
            for interval in sizes.keys() {
                let own = shares.iter().filter(|((own, _), _)| own == interval);
                let own = own.map(|(_, copies)| *copies).collect::<Vec<_>>();
                assert!(own.iter().max().unwrap() - own.iter().min().unwrap() <= 1);
            }
        }
    }
}

/// With declared folds, groups, units and test rows, each fit copies its own rows only.
#[test]
fn no_copy_comes_from_a_row_outside_the_fit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    // Rows 0 and 3 are in one fold.
    let pairs = |prefix: &str| -> Vec<String> {
        let name = |i| format!("{prefix}{}", if i == 3 { 0 } else { i });
        (0..12).map(name).collect()
    };
    let mut groups = data();
    groups["dataset"]["groups"] = json!({"dtype": "<U3", "shape": [12], "values": pairs("g")});
    let mut units = data();
    units["dataset"]["independent_unit_ids"] = json!(pairs("u"));
    units["dataset"]["repetition_ids"] = (0..12).map(|i| format!("r{i}")).collect();
    let mut tested = data();
    for row in [4, 9] {
        tested["dataset"]["partitions"]["values"][row] = json!("test");
        tested["fold_ids"][row] = Value::Null;
    }
    let dsl = json!([{"class": SNV}, copies(json!({"count": 3, "selection": "all"})), ridge()]);
    for (data, test) in [(data(), 0), (groups, 0), (units, 0), (tested.clone(), 2)] {
        // The Ridge takes no weights: with units, `aggregate` lets it learn from every row.
        let units = data["dataset"]["independent_unit_ids"].is_array();
        let extra = units.then(|| json!({"aggregate": {}}));
        let record = run_with(dsl.clone(), &data, extra.unwrap_or(json!({}))).unwrap();
        let (steps, models) = made(&record);
        let training = training(&record);
        assert_eq!(training["refit"].len(), 12 - test);
        assert_eq!(steps.len(), 4);
        for (fold, rows) in &training {
            let mut expected = [rows, rows, rows]
                .into_iter()
                .flatten()
                .cloned()
                .collect::<Vec<_>>();
            let mut origins = steps[fold][0].clone();
            expected.sort();
            origins.sort();
            assert_eq!(origins, expected, "{fold}");
            assert_eq!(models[fold], 4.0 * rows.len() as f64, "{fold}");
        }
        let mut train_scores = 0;
        for report in record["training_outcome"]["score_set"]["reports"]
            .as_array()
            .unwrap()
        {
            let rows = report["fold_id"]
                .as_str()
                .and_then(|fold| training.get(fold));
            if let ("train", Some(rows)) = (report["partition"].as_str().unwrap(), rows) {
                assert_eq!(report["row_count"], rows.len());
                train_scores += 1;
            }
        }
        assert_eq!(train_scores, 3);
        // The scores read real rows only, each one once.
        for scored in oof(&record) {
            assert!(scored.keys().eq(&training["refit"]));
        }
        assert!(!record["training_outcome"]["oof_averages"]
            .to_string()
            .contains("aug:"));
        assert!(!record["training_outcome"]["score_set"]
            .to_string()
            .contains("aug:"));
    }
    // A test row changes no copy.
    let first = run(dsl.clone(), &tested).unwrap();
    tested["dataset"]["sources"][0]["array"]["values"][4] =
        json!([1e6, -1e6, 3.0, 9.0, 1e5, 2.0, 0.0]);
    let second = run(dsl, &tested).unwrap();
    assert_eq!(oof(&first), oof(&second));
    assert_eq!(predict(&first), predict(&second));
}

#[test]
fn the_order_of_the_rows_changes_no_copy_and_no_score() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let order = [7, 2, 11, 0, 5, 9, 1, 10, 3, 8, 6, 4];
    let moved = |mut data: Value| {
        let moved = |values: &mut Value| {
            let old = values.clone();
            for (to, from) in order.iter().enumerate() {
                values[to] = old[*from].clone();
            }
        };
        moved(&mut data["origin_ids"]);
        moved(&mut data["fold_ids"]);
        let set = &mut data["dataset"];
        for key in ["y", "partitions"] {
            moved(&mut set[key]["values"]);
        }
        moved(&mut set["sample_ids"]);
        moved(&mut set["sources"][0]["sample_ids"]);
        moved(&mut set["sources"][0]["array"]["values"]);
        if set["metadata"]["site"].is_array() {
            moved(&mut set["metadata"]["site"]);
        }
        data
    };
    let random = json!([copies(json!({"count": 2})), {"class": SCALE}, copies(json!({})), ridge()]);
    let site = json!({"balance": "site", "target_size": 9});
    let balanced = json!([copies(json!({"balance": "y"})), copies(site), lda()]);
    for (dsl, data) in [(random, data()), (balanced, classes())] {
        let first = run(dsl.clone(), &data).unwrap();
        let second = run(dsl, &moved(data)).unwrap();
        let sorted = |record: &Value| {
            let mut steps = made(record).0;
            steps.values_mut().flatten().for_each(|rows| rows.sort());
            // The folds keep their rows; their numbers follow the order of the data.
            let training = training(record);
            let steps = steps
                .into_iter()
                .map(|(fold, rows)| (training[&fold].clone(), rows));
            steps.collect::<BTreeMap<_, _>>()
        };
        assert_eq!(sorted(&first), sorted(&second));
        close_oof(&first, &second);
        close(&predict(&first), &predict(&second));
    }
}

fn gaussian_copy() -> Value {
    json!({"sample_augmentation": {
        "transformers": [{"class": NOISE, "params": {"sigma": 0.01}}],
        "selection": "all", "count": 1, "random_state": 42
    }})
}

#[test]
fn consecutive_copies_leave_one_score_for_the_original_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let record = run(
        json!([gaussian_copy(), gaussian_copy(), {"split": "kfold", "n_splits": 3, "shuffle": true},
        {"model": {"class": PLS, "params": {"n_components": 3}}}]),
        &no_labels(data()),
    )
    .unwrap();
    let reports = record["training_outcome"]["score_set"]["reports"]
        .as_array()
        .unwrap();
    let mut scores = reports
        .iter()
        .filter(|row| row["partition"] == "validation" && row["fold_id"] == "avg");
    let score = scores.next().unwrap();
    assert!(scores.next().is_none());
    assert!(score["metrics"]["rmse"].as_f64().unwrap().is_finite());
    // Each of the twelve original spectra is held out once. Neither copy is scored.
    assert_eq!(score["row_count"], 12);
}

#[test]
fn copies_keep_each_group_on_one_side_of_the_split() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = repetitions::scanned(2);
    data["fold_ids"] = json!(vec![Value::Null; 24]);
    let leaves = &data["dataset"]["metadata"]["leaf"];
    data["dataset"]["groups"] = json!({"dtype": "<U3", "shape": [24], "values": leaves});
    for exclude in [false, true] {
        let mut steps = vec![];
        if exclude {
            steps.push(json!({"exclude": [{"class": "n4m:filters.y_outlier", "params": {"method": "iqr", "threshold": 1.0}}]}));
        }
        steps.extend([
            gaussian_copy(),
            json!({"split": "kfold", "shuffle": true, "n_splits": 3}),
            ridge(),
        ]);
        let record = run_with(
            json!(steps),
            &data,
            json!({"aggregate": {"column": "leaf"}}),
        )
        .unwrap();
        assert!(average(&record).1.is_finite());
        let rows = record["results"]["predictions"].as_array().unwrap();
        for fold in ["fold0_agg", "fold1_agg", "fold2_agg"] {
            let ids = |part: &str| {
                let mut matches = rows
                    .iter()
                    .filter(|r| r["fold_id"] == fold && r["partition"] == part);
                let row = matches.next().unwrap();
                assert!(matches.next().is_none());
                row["sample_ids"].as_array().unwrap()
            };
            let (train, val) = (ids("train"), ids("val"));
            assert!(!val.is_empty() && val.iter().all(|id| !train.contains(id)));
            assert_eq!(val.len(), 4);
        }
    }
}

#[test]
fn a_filter_after_the_copies_scores_only_kept_originals_on_train() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = no_labels(data());
    // In each 8-row training set the upper quartile is at most 31.75.
    // With one IQR on each side only 100 and 101 are outside the fences.
    let y = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100, 101];
    data["dataset"]["y"]["values"] = json!(y);
    let exclude = json!({"exclude": [{"class": "n4m:filters.y_outlier", "params": {"method": "iqr", "threshold": 1.0}}]});
    let split = json!({"split": "kfold", "n_splits": 3, "shuffle": true, "random_state": 42});
    let model = json!({"model": {"class": PLS, "params": {"n_components": 3}}});
    let record = run(json!([gaussian_copy(), exclude, split, model]), &data).unwrap();
    let rows = record["results"]["predictions"].as_array().unwrap();
    // Validation rows of sklearn KFold(3, shuffle=True, random_state=42).split(y).
    let folds = [[0, 8, 9, 10], [1, 2, 5, 11], [3, 4, 6, 7]];
    for (fold, held) in folds.into_iter().enumerate() {
        for part in ["train", "val"] {
            let row = rows
                .iter()
                .find(|r| r["fold_id"] == format!("fold{fold}") && r["partition"] == part)
                .unwrap();
            let expected = y
                .into_iter()
                .enumerate()
                .filter(|(i, v)| {
                    if part == "train" {
                        !held.contains(i) && *v < 100
                    } else {
                        held.contains(i)
                    }
                })
                .map(|(_, v)| v as f64)
                .collect::<Vec<_>>();
            let mut found = serde_json::from_value::<Vec<f64>>(row["y_true"].clone()).unwrap();
            found.sort_by(f64::total_cmp);
            assert_eq!(found, expected);
            assert_eq!(row["y_pred"].as_array().unwrap().len(), expected.len());
        }
    }
}

/// Without the place of the augmenter or of the step in the seed, both comparisons hold.
#[test]
fn two_augmenters_or_two_steps_without_a_seed_make_different_copies() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let far = |left: Value, right: Value| {
        let [left, right] = [left, right].map(|dsl| {
            let values = predict(&run(dsl, &data).unwrap());
            serde_json::from_value::<Vec<Vec<f64>>>(values).unwrap()
        });
        let mut pairs = left.iter().flatten().zip(right.iter().flatten());
        assert!(pairs.any(|(a, b)| (a - b).abs() > 1e-7));
    };
    let one = |id: &str| json!({"sample_augmentation": {"transformers": [id]}});
    let twice = |ids: Value| json!({"sample_augmentation": {"transformers": ids, "count": 2, "selection": "all"}});
    far(
        json!([twice(json!([NOISE, NOISE])), ridge()]),
        json!([twice(json!([NOISE])), ridge()]),
    );
    far(
        json!([one(NOISE), one(GAIN), ridge()]),
        json!([one(GAIN), one(NOISE), ridge()]),
    );
}

/// Methods has no `variation_scope` for a drift, and has one for a noise.
#[test]
fn the_scope_of_a_step_is_the_one_of_every_augmenter() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let values = |augmenter: &Value, options: Value| {
        let mut step = json!({"transformers": [augmenter], "count": 2});
        let options = options.as_object().unwrap().clone();
        step.as_object_mut().unwrap().extend(options);
        run(json!([{"sample_augmentation": step}, ridge()]), &data).map(|record| predict(&record))
    };
    let drift = json!("n4m:augmentation.drift.linear_drift");
    let noise = json!({"class": NOISE, "params": {"sigma": 0.2}});
    for augmenter in [&drift, &noise] {
        let own = values(augmenter, json!({})).unwrap();
        let sample = values(augmenter, json!({"variation_scope": "sample"})).unwrap();
        let batch = values(augmenter, json!({"variation_scope": "batch"})).unwrap();
        assert_eq!(own, sample);
        assert_ne!(own, batch);
    }
    let written =
        |scope: &str| json!({"class": NOISE, "params": {"sigma": 0.2, "variation_scope": scope}});
    let batch = json!({"variation_scope": "batch"});
    assert_eq!(
        values(&written("batch"), json!({})).unwrap(),
        values(&noise, batch.clone()).unwrap()
    );
    assert_eq!(
        values(&written("sample"), batch).unwrap(),
        values(&noise, json!({})).unwrap()
    );
    let error = values(&json!(MIXUP), json!({"variation_scope": "sample"})).unwrap_err();
    assert!(
        error.contains("leave `variation_scope: sample` out"),
        "{error}"
    );
}

/// The second step reads the originals as the steps between them left them.
#[test]
fn a_second_step_copies_the_originals_only() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let second = json!({"balance": "site", "target_size": 20});
    let mut sites = data.clone();
    sites["dataset"]["metadata"] = json!({"site": vec!["A"; 12]});
    for (last, added) in [(json!({"count": 2}), 24), (second, 8)] {
        let dsl = json!([copies(json!({"count": 3})), {"class": SCALE}, copies(last), ridge()]);
        let record = run(dsl, &sites).unwrap();
        let (steps, models) = made(&record);
        let refit = &steps["refit"];
        assert_eq!((refit[0].len(), refit[1].len()), (36, added));
        assert_eq!(models["refit"], (12 + 36 + added) as f64);
        for (fold, rows) in training(&record) {
            assert!(steps[&fold]
                .iter()
                .flatten()
                .all(|origin| rows.contains(origin)));
        }
        predict(&record);
    }
    // The registry form follows the same rule, with one copy for each original.
    let policy = json!({"sample_scope": "train_only", "feature_scope": "none"});
    let noise = |id: &str, seed: u64| json!({"method_id": id, "role": "augmenter", "params": {"seed": seed}, "augmentation_policy": policy});
    let steps = json!([
        noise("augmentation.noise.gaussian_noise", 1),
        noise("augmentation.noise.multiplicative_noise", 2),
        {"method_id": "models.regularized.ridge", "role": "regressor"},
    ]);
    let record = run_steps(steps, json!([{}]), &data);
    assert_eq!(made(&record).1["refit"], 36.0);
}

/// Classes 7 and 5, sites 8 and 4: each fit counts its own rows.
#[test]
fn a_balance_counts_the_rows_of_each_fit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = classes();
    let ids = (0..12).map(row).collect::<Vec<_>>();
    let place = |id: &String| ids.iter().position(|other| other == id).unwrap();
    for (column, limit) in [("y", 6), ("site", 7)] {
        let record = run(json!([copies(json!({"balance": column})), lda()]), &data).unwrap();
        let (steps, models) = made(&record);
        for (fold, rows) in training(&record) {
            let large = rows.iter().filter(|id| place(id) <= limit).count();
            let small = rows.len() - large;
            let origins = steps.get(&fold).map_or(&[][..], |steps| &steps[0]);
            assert_eq!(origins.len(), large.abs_diff(small), "{column} {fold}");
            let copied = |id: &String| rows.contains(id) && (place(id) > limit) == (small < large);
            assert!(origins.iter().all(copied));
            assert_eq!(models[&fold], (2 * large.max(small)) as f64);
        }
        // New rows need no value in the column.
        predict(&record);
    }
    // One size for every group, without any copy in the refit.
    let small = json!({"balance": "site", "target_size": 2});
    let record = run(json!([copies(small), lda()]), &data).unwrap();
    let (steps, models) = made(&record);
    assert!(!steps.contains_key("refit"));
    assert_eq!(models["refit"], 12.0);
}

/// The recipe of the record trains again: same copies, same model.
#[test]
fn a_record_is_loaded_and_trained_again_with_the_same_copies() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let all = copies(json!({"count": 3, "selection": "all", "random_state": 42}));
    let dsl = json!([{"class": SNV}, all, {"class": SCALE}, copies(json!({"count": 2})), ridge()]);
    let first = run(dsl, &data).unwrap();
    let again = json!({"dataset": data, "pipeline": first["config"]["pipeline"]});
    let second = crate::pipeline_workflow::run(&again, "spectra", &library(), "again").unwrap();
    assert_eq!(predict(&first), predict(&second));
    assert_eq!(made(&first), made(&second));
    // Other targets change the model, not the copies.
    data["dataset"]["y"]["values"][0] = json!(3.0);
    let again = json!({"dataset": data, "pipeline": first["config"]["pipeline"]});
    let third = crate::pipeline_workflow::run(&again, "spectra", &library(), "again").unwrap();
    assert_ne!(predict(&first), predict(&third));
    assert_eq!(made(&first), made(&third));
}

/// Each pipeline of a generator or of a search has the numbers that it has alone.
#[test]
fn a_choice_gives_each_pipeline_its_own_copies() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let last = copies(json!({}));
    let steps = [copies(json!({"count": 1})), copies(json!({"count": 2}))];
    let either = json!({"_or_": [steps[0], steps[1], null]});
    let record = run(json!([either, last, ridge()]), &data).unwrap();
    let alone = [
        json!([steps[0], last, ridge()]),
        json!([steps[1], last, ridge()]),
        json!([last, ridge()]),
    ];
    let alone = alone.map(|dsl| oof(&run(dsl, &data).unwrap()).remove(0));
    assert_eq!(oof(&record), alone);

    let model = json!({"class": RIDGE});
    let space =
        json!({"engine": "n4m", "n_trials": 3, "model_params": {"alpha": [0.1, 1.0, 10.0]}});
    let searched = json!([last, {"model": model, "finetune_params": space}]);
    let record = run(searched, &data).unwrap();
    let alpha = record["training_outcome"].to_string();
    assert!(alpha.contains("alpha"));
    predict(&record);
}

/// Mixup draws the partner of a copy among the originals of the fit.
#[test]
fn mixed_copies_keep_two_parents_of_the_fit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let step =
        |count: usize| json!({"sample_augmentation": {"transformers": [MIXUP], "count": count}});
    let record = run(json!([step(1), step(2), ridge()]), &data()).unwrap();
    let training = training(&record);
    let mut seen = 0;
    for node in record["training_outcome"]["lineage"].as_array().unwrap() {
        let observation = &node["fit_observation"];
        if let Some(mixing) = observation["mixing"].as_array() {
            let rows = &training[node["fold_id"].as_str().unwrap_or("refit")];
            let origins = observation["origins"].as_array().unwrap();
            assert_eq!(mixing.len(), origins.len());
            let partners = mixing.iter().map(|row| &row["partner"]);
            for parent in partners.chain(origins) {
                assert!(rows.contains(parent.as_str().unwrap()));
            }
            seen += 1;
        }
    }
    assert_eq!(seen, 8);
}

/// Every branch has the same copies. The same columns twice, with twice the penalty, are the
/// model of the columns alone.
#[test]
fn copies_go_through_branches_that_are_joined() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let ridge = |alpha: f64| json!({"model": {"class": RIDGE, "params": {"alpha": alpha, "scale_x": false}}});
    let scale = json!({"class": SCALE});
    let step = copies(json!({"count": 2}));
    let twice = json!([step, {"branch": [[scale], [scale]]}, {"merge": "features"}, ridge(1.0)]);
    let twice = run(twice, &data).unwrap();
    let once = run(json!([step, scale, ridge(0.5)]), &data).unwrap();
    close_oof(&twice, &once);
    close(&predict(&twice), &predict(&once));
    assert_eq!(made(&twice).1, made(&once).1);
}

/// A copy follows the row that it comes from. Copies equal to their rows change nothing when the
/// penalty grows as the number of the rows does.
#[test]
fn copies_follow_their_rows_through_a_filter_and_a_branch() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = super::metadata::sites(super::metadata::SITES);
    data["dataset"]["y"]["values"][3] = json!(1e3);
    let same = json!({"sample_augmentation": {"class": "n4m:augmentation.noise.gaussian_noise",
        "params": {"sigma": 0.0}}});
    let ridge = |alpha: f64| json!({"model": {"class": RIDGE, "params": {"alpha": alpha, "scale_x": false}}});
    let exclude = json!({"exclude": {"class": "n4m:filters.y_outlier",
        "params": {"method": "zscore", "threshold": 2.0}}});
    let centre = json!({"class": SCALE, "params": {"with_std": false}});
    let by_filter = super::by_filter(
        json!({"class": "n4m:filters.high_leverage", "params": {"threshold_multiplier": 1.5}}),
        json!([centre]),
        json!([{"class": SNV}]),
    );
    let (branch, merge) = (&by_filter[0], &by_filter[1]);
    let by_site = |alpha: f64| json!({"by_metadata": "site", "steps": [ridge(alpha)]});
    for (copied, plain) in [
        (
            json!([same, exclude, ridge(2.0)]),
            json!([exclude, ridge(1.0)]),
        ),
        (
            json!([same, centre, exclude, same, ridge(3.0)]),
            json!([centre, exclude, ridge(1.0)]),
        ),
        (
            json!([same, exclude, {"branch": by_site(2.0)}, {"merge": "concat"}]),
            json!([exclude, {"branch": by_site(1.0)}, {"merge": "concat"}]),
        ),
        (
            json!([same, branch, merge, ridge(2.0)]),
            json!([branch, merge, ridge(1.0)]),
        ),
    ] {
        let copied = run(copied, &data).unwrap();
        let plain = run(plain, &data).unwrap();
        close_oof(&copied, &plain);
        let sites = json!({"site": super::metadata::SITES[..3]});
        let ask = |record| super::metadata::ask(record, &data, &[0, 1, 2], sites.clone()).unwrap();
        close(&ask(&copied), &ask(&plain));
    }
}

#[test]
fn a_step_that_is_odd_warns_and_one_that_is_impossible_is_refused() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let text = "sample_augmentation, step 1: ";
    for (options, effect) in [
        (json!({"selection": "all"}), "`selection: all` with `count: 1` uses 1 of 2 augmenters; use `count: 2` to use each one"),
        (json!({"count": 0}), "`count: 0` adds no row"),
        (json!({"max_factor": 2}), "`max_factor` has no effect without `balance`"),
        (json!({"balance": "site", "count": 3}), "`count: 3` has no effect with `balance`"),
        (json!({"balance": "site", "bins": 3}), "the intervals of the target have no effect with `balance: site`"),
        (json!({"bins": 3}), "the intervals of the target have no effect without `balance: y`"),
    ] {
        let mut data = classes();
        data["dataset"]["task_type"] = json!("regression");
        let record = run(json!([copies(options), ridge()]), &data).unwrap();
        assert_eq!(warnings(&record), [format!("{text}{effect}")]);
    }
    let plain = run(json!([ridge()]), &data).unwrap();
    let none = run(json!([copies(json!({"count": 0})), ridge()]), &data).unwrap();
    assert_eq!((oof(&none), predict(&none)), (oof(&plain), predict(&plain)));

    let with_mixup = json!({"sample_augmentation": {"transformers": [NOISE, MIXUP]}});
    let balanced_mixup =
        json!({"sample_augmentation": {"transformers": [MIXUP], "balance": "site"}});
    let mixup = json!({"sample_augmentation": {"transformers": [MIXUP]}});
    let mixes = "`augmentation.mixup.mixup` mixes the targets of two rows; use it alone in its step and without `balance`";
    let through = "a mix of two rows follows neither of them in `exclude` or in a branch by filter, tag or metadata; write the augmentation after them";
    let by_site = json!({"by_metadata": "site", "steps": [{"class": SCALE}]});
    let mut incomplete = classes();
    incomplete["dataset"]["metadata"]["site"][5] = Value::Null;
    let site = json!([copies(json!({"balance": "site"})), lda()]);
    for (dsl, data, detail) in [
        (json!([with_mixup, ridge()]), &data, mixes),
        (json!([balanced_mixup, lda()]), &classes(), mixes),
        (
            json!([copies(json!({"balance": "site"})), ridge()]),
            &data,
            "`balance: site` needs this metadata column, with one value for each row",
        ),
        (
            site,
            &incomplete,
            "`balance: site` needs this metadata column, with one value for each row",
        ),
        (
            json!([mixup, {"branch": by_site}, {"merge": "concat"}, ridge()]),
            &super::metadata::sites(super::metadata::SITES),
            through,
        ),
        (
            json!([mixup, {"exclude": "n4m:filters.y_outlier"}, ridge()]),
            &data,
            through,
        ),
    ] {
        assert_eq!(run(dsl, data).unwrap_err(), format!("{text}{detail}"));
    }
    // Inside a branch, the plan refuses it.
    let one = json!([{"branch": [[copies(json!({})), {"class": SNV}], [{"class": SCALE}]]}, {"merge": "features"}, ridge()]);
    let error = run(one, &data).unwrap_err();
    assert!(
        error.contains("write the augmentation after the merge"),
        "{error}"
    );
    // An operator that Methods does not have is named by its place.
    let unknown = json!([{"sample_augmentation": {"transformers": [NOISE, "n4m:none"]}}, ridge()]);
    let error = run(unknown, &data).unwrap_err();
    assert!(error.contains("transformers[1]: "), "{error}");
}

/// The drift of one nm is 0.002. The expected values are those of scikit-learn: `Ridge(alpha=1)`
/// on the rows and their copies `x + 0.1 + 0.002 * (nm - mean(nm))`.
#[test]
fn an_augmenter_reads_the_wavelengths_in_nm_when_the_spectra_have_them() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let nm = [1100.0, 1110.0, 1130.0, 1160.0, 1200.0, 1250.0, 1310.0];
    let falling = nm.iter().rev().copied().collect::<Vec<f64>>();
    let wavenumbers = falling.iter().map(|nm| 1e7 / nm).collect::<Vec<_>>();
    let drift = json!({"class": "n4m:augmentation.drift.linear_drift", "params":
        {"slope_min": 0.002, "slope_max": 0.002, "offset_min": 0.1, "offset_max": 0.1}});
    let recipe = json!([{"sample_augmentation": {"transformers": [drift]}},
        {"model": {"class": RIDGE, "params": {"alpha": 1.0, "scale_x": false}}}]);
    let of_falling = [1.0266724190424728, -1.299321851930317, -0.27253329868476894];
    for (axis, expected) in [
        (
            None,
            [
                1.1482882643941448,
                -1.8786002077112405,
                -0.13611998956057902,
            ],
        ),
        (
            Some(("nm", nm.to_vec())),
            [1.1412614423268435, -2.1198107239156387, -0.0107362680269103],
        ),
        (Some(("nm", falling)), of_falling),
        (Some(("cm-1", wavenumbers)), of_falling),
    ] {
        let mut data = data();
        if let Some((unit, positions)) = &axis {
            let source = &mut data["dataset"]["sources"][0];
            source["axis_units"] = json!({"wavelength": unit});
            source["axis_coordinates"] = json!({"wavelength": positions});
        }
        let found = predict(&run(recipe.clone(), &data).unwrap());
        let expected = json!(expected.map(|value| [value]));
        close(&found, &expected);
    }
}

/// The copies of a spectrum whose columns are in another order are the same copies.
#[test]
fn the_order_of_the_wavelengths_changes_no_copy() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let nm = [1100.0, 1110.0, 1130.0, 1160.0, 1200.0, 1250.0, 1310.0];
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 1.0, "scale_x": false}}});
    let rising = [0, 1, 2, 3, 4, 5, 6];
    let of = |order: [usize; 7], recipe: Value| {
        let mut data = data();
        let source = &mut data["dataset"]["sources"][0];
        for row in source["array"]["values"].as_array_mut().unwrap() {
            *row = order.map(|column| row[column].clone()).to_vec().into();
        }
        source["representation_id"] = json!("tabular_numeric");
        source["axes"] = json!(["sample", "feature"]);
        source["axis_units"] = json!({"feature": "nm"});
        source["axis_coordinates"] = json!({"feature": order.map(|column| nm[column])});
        oof(&run(recipe, &data).unwrap())
    };
    let plain = of(rising, json!([ridge]));
    for (id, params) in [
        (
            "wavelength.wavelength_shift",
            json!({"shift_lo": 4.0, "shift_hi": 9.0}),
        ),
        (
            "wavelength.wavelength_stretch",
            json!({"stretch_lo": 1.01, "stretch_hi": 1.05}),
        ),
        ("wavelength.local_warp", json!({"max_shift": 9.0})),
        ("scattering.instrument_broaden", json!({"fwhm": 30.0})),
    ] {
        let class = format!("n4m:augmentation.{id}");
        let step = json!({"sample_augmentation": {
            "transformers": [{"class": class, "params": params}], "random_state": 5}});
        let recipe = json!([step, ridge]);
        let expected = of(rising, recipe.clone());
        for order in [[6, 5, 4, 3, 2, 1, 0], [3, 0, 6, 1, 5, 2, 4]] {
            for (left, right) in of(order, recipe.clone()).iter().zip(&expected) {
                for (row, value) in right {
                    assert!((left[row][0] - value[0]).abs() < 1e-9, "{id} {row}");
                }
            }
        }
        assert_ne!(expected, plain, "{id}");
    }
}

/// The copy of a row by a transformer is the transformed row.
#[test]
fn a_transformer_makes_copies() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let step =
        json!({"sample_augmentation": {"transformers": [SNV], "count": 1, "selection": "all"}});
    let record = run(json!([step, ridge()]), &data).unwrap();
    let (copied, models) = made(&record);
    for (fold, rows) in training(&record) {
        let origins = copied[&fold].iter().flatten().cloned();
        assert_eq!(origins.collect::<BTreeSet<_>>(), rows);
        assert_eq!(models[&fold], 2.0 * rows.len() as f64);
    }
    assert_ne!(oof(&record), oof(&run(json!([ridge()]), &data).unwrap()));
}

/// Any transformer that can learn from the target alone gives no target: it can balance, and
/// stand beside another augmenter. The numbers are those of its rows, as scikit-learn has them.
#[test]
fn a_transformer_that_reads_the_target_makes_copies_that_balance() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let learned = "n4m:aom_pop.aom_preprocessing";
    for transformers in [json!([learned]), json!([SNV]), json!([learned, SNV])] {
        let step = json!({"sample_augmentation": {"transformers": transformers, "balance": "y"}});
        let record = run(json!([step, lda()]), &classes()).unwrap();
        let (steps, models) = made(&record);
        // Seven rows of a class and five of the other: two copies in the refit.
        assert_eq!((steps["refit"][0].len(), models["refit"]), (2, 14.0));
    }
}

#[test]
fn environmental_copies_leave_the_test_rows_intact() {
    use crate::run_result::tests::{data, TEST};
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let source = &mut data["dataset"]["sources"][0];
    source["axis_units"] = json!({"wavelength": "nm"});
    source["axis_coordinates"] = json!({"wavelength": [1100, 1300, 1450, 1550, 1800, 1940, 2100]});
    let copy = |class: &str, params: Value| {
        json!({"sample_augmentation": {
        "transformers": [{"class": class, "params": params}], "count": 1}})
    };
    let temperature = "n4m:augmentation.environmental.temperature";
    let moisture = "n4m:augmentation.environmental.moisture";
    let size = "n4m:augmentation.scattering.particle_size";
    let emsc = "n4m:augmentation.scattering.emsc_distort";
    let warm = copy(
        temperature,
        json!({"use_temp_range": true, "temp_low": -5, "temp_high": 10, "seed": 42}),
    );
    for mut steps in [
        vec![warm.clone()],
        vec![copy(
            moisture,
            json!({"use_aw_range": true, "aw_low": -0.2, "aw_high": 0.2, "seed": 42}),
        )],
        vec![copy(
            size,
            json!({"use_size_range": true, "size_range_low_um": 20, "size_range_high_um": 100, "seed": 42}),
        )],
        vec![copy(emsc, json!({"polynomial_order": 2, "seed": 42}))],
        vec![
            copy(temperature, json!({"temperature_delta": 5.0, "seed": 42})),
            copy(moisture, json!({"water_activity_delta": 0.1, "seed": 43})),
            copy(size, json!({"mean_size_um": 40.0, "seed": 44})),
        ],
        vec![
            warm,
            copy(emsc, json!({"mult_low": 0.9, "mult_high": 1.1, "seed": 43})),
            json!({"class": SNV}),
        ],
    ] {
        steps.push(
            json!({"split": "shuffle_split", "n_splits": 2, "test_size": 0.25, "random_state": 42}),
        );
        steps.push(json!({"model": {"class": PLS, "params": {"n_components": 5}}}));
        let record = run(json!(steps), &data).unwrap();
        let rows = record["results"]["predictions"].as_array().unwrap();
        let row = rows
            .iter()
            .find(|r| r["partition"] == "test" && r["fold_id"] == "final")
            .unwrap();
        assert_eq!(row["sample_indices"], json!(TEST));
        assert_eq!(row["sample_ids"], json!(["s2", "s5", "s11"]));
        assert_eq!(
            row["y_true"],
            json!(TEST.map(|i| &data["dataset"]["y"]["values"][i]))
        );
        let predicted = row["y_pred"].as_array().unwrap();
        assert_eq!(predicted.len(), TEST.len());
        assert!(predicted.iter().all(|v| v.as_f64().unwrap().is_finite()));
    }
}

#[test]
fn copies_before_a_fold_file_keep_the_test_rows_in_both_folds_and_their_averages() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = no_labels(data());
    for row in [10, 11] {
        data["dataset"]["partitions"]["values"][row] = json!("test");
    }
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("folds.json");
    let folds = json!([{"train": [5, 6, 7, 8, 9], "val": [0, 1, 2, 3, 4]},
                       {"train": [0, 1, 2, 3, 4], "val": [5, 6, 7, 8, 9]}]);
    std::fs::write(&path, folds.to_string()).unwrap();
    let pipeline = json!({"schema": "dag-ml.pipeline-dsl.v1", "refit": false,
        "dsl": [gaussian_copy(), {"split": path}, ridge()]});
    let record = run_with(Value::Null, &data, json!({"pipeline": pipeline})).unwrap();
    assert!(average(&record).1.is_finite());
    let rows = record["results"]["predictions"].as_array().unwrap();
    for fold in ["fold0", "fold1", "avg", "w_avg"] {
        let row = rows
            .iter()
            .find(|r| r["partition"] == "test" && r["fold_id"] == fold)
            .unwrap();
        assert!(row["test_score"].as_f64().unwrap().is_finite());
        assert_eq!(row["sample_indices"], json!([10, 11]));
    }
}
