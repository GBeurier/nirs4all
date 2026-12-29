//! `rep_to_sources` and `rep_to_pp`: the training on scans is the training on a dataset where
//! the scans of a sample are the sources of its row.
use super::*;

/// The spectra of `data` measured `scans` times. Row `12 r + i` is the scan `r` of the row `i`,
/// and the column `leaf` names it.
pub(super) fn scanned(scans: usize) -> Value {
    let mut data = data();
    let rows = (0..12 * scans).map(|at| (at / 12, at % 12));
    let ids = rows.clone().map(|(scan, i)| format!("{}#{scan}", row(i)));
    let ids = json!(ids.collect::<Vec<_>>());
    let x = rows.clone().map(|(scan, i)| {
        let bend = |(j, v)| v * (1.0 + 0.1 * scan as f64) + (scan * (i + 2 * j)) as f64 * 0.01;
        values(&data, i)
            .into_iter()
            .enumerate()
            .map(bend)
            .collect::<Vec<f64>>()
    });
    let x = json!(x.collect::<Vec<_>>());
    let again = |cells: &Value| -> Value { rows.clone().map(|(_, i)| cells[i].clone()).collect() };
    let leaves = again(&data["dataset"]["sample_ids"]);
    let (y, parts) = (
        again(&data["dataset"]["y"]["values"]),
        again(&data["dataset"]["partitions"]["values"]),
    );
    data["fold_ids"] = again(&data["fold_ids"]);
    data["origin_ids"] = ids.clone();
    let raw = &mut data["dataset"];
    raw["sample_ids"] = ids.clone();
    raw["metadata"] = json!({"leaf": leaves});
    for (key, values) in [("y", y), ("partitions", parts)] {
        raw[key]["shape"][0] = json!(12 * scans);
        raw[key]["values"] = values;
    }
    let source = &mut raw["sources"][0];
    source["sample_ids"] = ids;
    source["array"]["shape"][0] = json!(12 * scans);
    source["array"]["values"] = x;
    data
}

/// Let IO derive the origins and the default aggregation from the repetition column alone.
pub(super) fn declared_scans() -> Value {
    let data = &scanned(2)["dataset"];
    let rows = json!({"repetition": "leaf", "metadata": data["metadata"], "targets": [data["y"]["values"]],
        "task_type": "regression"});
    crate::dataset_read::read_dataset(json!({
        "rows": rows, "matrices": [data["sources"][0]["array"]["values"]]
    }))
    .unwrap()
    .0
}

/// The same data with one row for each sample and one source for each scan.
fn by_hand(scans: usize) -> Value {
    let (data, mut hand) = (scanned(scans), data());
    let sources = (0..scans).map(|scan| {
        let mut source = hand["dataset"]["sources"][0].clone();
        source["name"] = json!(format!("rep_{scan}"));
        source["array"]["values"] = (0..12)
            .map(|i| json!(values(&data, 12 * scan + i)))
            .collect();
        source
    });
    hand["dataset"]["sources"] = sources.collect();
    hand
}

fn fit(dsl: Value, data: &Value) -> Result<Value, String> {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let record = json!({"dataset": data, "pipeline": recipe});
    let run = crate::pipeline_workflow::run(&record, "", &library(), "repetition-test");
    run.map_err(String::from)
}

fn ask(record: &Value, data: &Value) -> Result<Value, String> {
    let stored = crate::native_pipeline_contract::parse_native_pipeline_record(&record.to_string());
    let request = json!({"model": stored?, "dataset": data});
    crate::pipeline_workflow::predict(&request, &library(), "repetition-replay")
}

fn ridge() -> Value {
    json!({"model": {"class": RIDGE, "params": {"alpha": 0.5, "scale_x": false}}})
}

#[test]
fn the_scans_of_a_sample_give_one_row() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (data, hand) = (scanned(3), by_hand(3));
    let snv = json!({"class": SNV});
    for steps in [json!([]), json!([snv])] {
        let steps = steps.as_array().unwrap();
        let recipe = |first: Option<Value>| {
            let steps = first.iter().chain(steps).cloned();
            Value::from_iter(steps.chain([ridge()]))
        };
        let expected = fit(recipe(None), &hand).unwrap();
        for step in ["rep_to_sources", "rep_to_pp"] {
            let record = fit(recipe(Some(json!({step: "leaf"}))), &data).unwrap();
            assert_eq!(oof(&record), oof(&expected), "{step}");
            assert_eq!(oof(&record)[0].len(), 12);
            assert_eq!(warnings(&record), Vec::<String>::new());
            // New scans in another order.
            let mut new = data.clone();
            let turn = |cells: &mut Value| cells.as_array_mut().unwrap().rotate_left(5);
            turn(&mut new["origin_ids"]);
            turn(&mut new["fold_ids"]);
            for at in [
                "/sample_ids",
                "/metadata/leaf",
                "/y/values",
                "/partitions/values",
                "/sources/0/sample_ids",
                "/sources/0/array/values",
            ] {
                turn(new["dataset"].pointer_mut(at).unwrap());
            }
            let answer = |replay: Value| {
                let block = &replay["outputs"][0]["predictions"][0];
                let ids =
                    serde_json::from_value::<Vec<String>>(block["sample_ids"].clone()).unwrap();
                let values =
                    serde_json::from_value::<Vec<[f64; 1]>>(block["values"].clone()).unwrap();
                ids.into_iter().zip(values).collect::<BTreeMap<_, _>>()
            };
            // The rotation changes which scan is the first one, for the first five samples.
            let kept = answer(ask(&record, &data).unwrap());
            assert_eq!(kept, answer(ask(&expected, &hand).unwrap()));
            let turned = answer(ask(&record, &new).unwrap());
            assert_eq!(turned.len(), 12);
            for i in 5..12 {
                assert_eq!(turned[&row(i)], kept[&row(i)]);
            }
            let again = json!({"dataset": data, "pipeline": record["config"]["pipeline"]});
            let source_id = record["config"]["source_id"].as_str().unwrap();
            let again =
                crate::pipeline_workflow::run(&again, source_id, &library(), "repetition-again")
                    .unwrap();
            assert_eq!(oof(&again), oof(&record));
        }
    }
    // One scan for each sample.
    let one = fit(
        json!([{"rep_to_sources": "leaf"}, snv, ridge()]),
        &scanned(1),
    )
    .unwrap();
    assert_eq!(
        oof(&one),
        oof(&fit(json!([snv, ridge()]), &super::data()).unwrap())
    );
    assert!(ask(&one, &scanned(1)).is_ok());
}

#[test]
fn the_model_keeps_its_number_of_scans() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = scanned(3);
    let options = json!({"column": "leaf", "on_unequal": "truncate", "expected_reps": 2});
    let record = fit(json!([{"rep_to_sources": options}, ridge()]), &data).unwrap();
    assert_eq!(
        oof(&record),
        oof(&fit(json!([ridge()]), &by_hand(2)).unwrap())
    );
    let [warning] = warnings(&record).try_into().unwrap();
    assert!(
        warning.contains("`truncate` reads the first 2 repetitions; 12 sample(s) have more"),
        "{warning}"
    );
    assert_eq!(record["config"]["repetitions"], json!(2));
    let replay = ask(&record, &data).unwrap();
    assert!(replay
        .to_string()
        .contains("`truncate` reads the first 2 repetitions"));
    let error = ask(&record, &scanned(1)).unwrap_err();
    assert!(
        error.contains("has 1 repetition(s); the model needs 2"),
        "{error}"
    );
    let request = json!({"model": record, "sample_ids": ["q"], "x": [[1, 2, 3, 4, 5, 6, 7]]});
    let error =
        crate::pipeline_workflow::predict(&request, &library(), "repetition-replay").unwrap_err();
    assert!(
        error.contains("reads 2 repetition(s) of each sample; give `dataset`"),
        "{error}"
    );
    let mut other = record.clone();
    other["config"]["repetitions"] = json!(3);
    let error = ask(&other, &data).unwrap_err();
    assert!(error.contains("differ from the signed ones"), "{error}");

    let error = fit(
        json!([{"class": SNV}, {"rep_to_pp": "leaf"}, ridge()]),
        &data,
    )
    .unwrap_err();
    assert!(error.contains("must be the first step"), "{error}");
}

/// The second half of the rows joins the three scans of each leaf by their median. The leaves of
/// `short` have two.
fn check_scores_by_leaf(rows: &[Value], short: &[&str]) {
    let numbers = |cells: &Value| serde_json::from_value::<Vec<f64>>(cells.clone()).unwrap();
    let (own, joined) = rows.split_at(rows.len() / 2);
    for (row, by_sample) in own.iter().zip(joined) {
        let fold = format!("{}_agg", row["fold_id"].as_str().unwrap());
        assert_eq!(by_sample["fold_id"], json!(fold));
        let (y, predicted) = (numbers(&row["y_true"]), numbers(&row["y_pred"]));
        let mut leaves = BTreeMap::<&str, Vec<f64>>::new();
        let mut known = BTreeMap::new();
        for (i, id) in row["sample_ids"].as_array().unwrap().iter().enumerate() {
            let leaf = id.as_str().unwrap().split('#').next().unwrap();
            leaves.entry(leaf).or_default().push(predicted[i]);
            known.insert(leaf, y[i]);
        }
        let mut squares = 0.0;
        let ids = by_sample["sample_ids"].as_array().unwrap();
        for (i, id) in ids.iter().enumerate() {
            let id = id.as_str().unwrap();
            let scans = leaves.get_mut(id).unwrap();
            scans.sort_by(f64::total_cmp);
            let median = match short.contains(&id) {
                true => (scans[0] + scans[1]) / 2.0,
                false => scans[1],
            };
            assert_eq!(scans.len(), 3 - usize::from(short.contains(&id)));
            assert!((numbers(&by_sample["y_pred"])[i] - median).abs() < 1e-12);
            squares += (median - known[id]).powi(2);
        }
        assert_eq!(ids.len(), leaves.len());
        let rmse = (squares / leaves.len() as f64).sqrt();
        let partition = by_sample["partition"].as_str().unwrap();
        let score = by_sample["scores"][partition]["rmse"].as_f64().unwrap();
        assert!((score - rmse).abs() < 1e-12, "{score} {rmse}");
    }
}

/// `aggregate` joins the pairs of leaves, and a question about the repetitions joins the leaves.
#[test]
fn the_declared_repetitions_stay_beside_another_aggregate() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = scanned(3);
    let pairs = (0..36).map(|at| format!("p{}", at % 12 / 2));
    data["dataset"]["metadata"]["pair"] = pairs.collect();
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"class": SNV}, ridge()]});
    let mut record = json!({"dataset": data, "pipeline": recipe, "aggregate": {"column": "pair"}});
    for (repetition, joined) in [(json!("leaf"), "leaf"), (Value::Null, "pair")] {
        record["repetition"] = repetition;
        let run = crate::pipeline_workflow::run(&record, "", &library(), "two-columns").unwrap();
        for (by, column) in [(json!(true), joined), (json!("pair"), "pair")] {
            let top = json!({"name": "top", "by_repetition": by});
            let top = crate::results(&run["results"], &top).unwrap();
            assert_eq!(top[0]["aggregation"]["by"], column);
        }
    }
    // Without stored scores by sample, the declared column still joins the scans.
    record.as_object_mut().unwrap().remove("aggregate");
    let top = json!({"name": "top", "by_repetition": true});
    let run = |record: &Value| {
        crate::pipeline_workflow::run(record, "", &library(), "no-aggregate").unwrap()
    };
    assert!(crate::results(&run(&record)["results"], &top).is_err());
    record["repetition"] = json!("leaf");
    let top = crate::results(&run(&record)["results"], &top).unwrap();
    assert_eq!(top[0]["aggregation"]["by"], "leaf");
    assert_eq!(top[0]["aggregation"]["method"], "mean");
}

/// The scans stay rows, and `aggregate` gives the scores of the samples beside theirs.
#[test]
fn the_scores_by_sample_stand_beside_those_by_row() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = scanned(3);
    // The scans of the last two leaves are test rows.
    for at in (0..36).filter(|at| at % 12 >= 10) {
        data["dataset"]["partitions"]["values"][at] = json!("test");
        data["fold_ids"][at] = Value::Null;
    }
    let recipe = json!([{"class": SNV}, ridge()]);
    let run = |aggregate: Value, data: &Value| {
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": recipe});
        let record = json!({"dataset": data, "pipeline": recipe, "aggregate": aggregate});
        crate::pipeline_workflow::run(&record, "", &library(), "aggregate-test")
    };
    let record = run(json!({"column": "leaf", "method": "median"}), &data).unwrap();
    let plain = fit(recipe.clone(), &data).unwrap();
    assert_eq!(oof(&record), oof(&plain));
    let results = &record["results"];
    let rows = results["predictions"].as_array().unwrap();
    let own = plain["results"]["predictions"].as_array().unwrap();
    assert_eq!(&rows[..own.len()], &own[..]);
    check_scores_by_leaf(rows, &[]);
    // A scan without a target value takes no part in the run: its leaf has the two others.
    let mut partial = data.clone();
    partial["dataset"]["y"]["values"][0] = Value::Null;
    partial["dataset"]["target_mask"] = json!({"dtype": "bool", "shape": [36], "values": (0..36).map(|row| row != 0).collect::<Vec<_>>()});
    let partial = run(json!({"column": "leaf", "method": "median"}), &partial).unwrap();
    let told = &partial["training_outcome"]["warnings"];
    assert!(told.to_string().contains("1 without a target"), "{told}");
    let rows = partial["results"]["predictions"].as_array().unwrap();
    let first = data["dataset"]["metadata"]["leaf"][0].as_str().unwrap();
    check_scores_by_leaf(rows, &[first]);
    // The scans of a leaf on both sides of a split make its score too good.
    let told = |data: &Value| {
        let record = run(json!({"column": "leaf"}), data).unwrap();
        let warnings = record["training_outcome"]["warnings"].as_array().unwrap();
        let mut told = warnings.iter().filter_map(Value::as_str);
        told.find(|text| text.contains("units of `leaf`"))
            .map(String::from)
    };
    assert_eq!(told(&data), None);
    let mut divided = data.clone();
    divided["fold_ids"][0] = data["fold_ids"][1].clone();
    divided["fold_ids"][1] = data["fold_ids"][0].clone();
    let text = told(&divided).unwrap();
    assert!(
        text.starts_with("2 of 10 units") && text.contains("validation rows"),
        "{text}"
    );
    let mut divided = data.clone();
    divided["dataset"]["partitions"]["values"][10] = json!("train");
    divided["fold_ids"][10] = data["fold_ids"][0].clone();
    let text = told(&divided).unwrap();
    assert!(
        text.starts_with("1 of 2 units") && text.contains("test rows"),
        "{text}"
    );
    let best = |request: Value| crate::results(results, &request).unwrap();
    let top = best(json!({"name": "top"}));
    assert_eq!((top.len(), &top[0]["fold_id"]), (1, &json!("avg")));
    let top = best(json!({"name": "top", "aggregated": true, "scope": "refit"}));
    assert_eq!((top.len(), &top[0]["fold_id"]), (1, &json!("final_agg")));
    assert_eq!(best(json!({"name": "report"})).len(), 1);

    // A run without `aggregate` gives the same rows when a question asks for them.
    let finished = |request: Value| crate::results(&plain["results"], &request);
    let by = json!({"column": "leaf", "method": "median"});
    let all = json!({"name": "query", "arrays": true, "by_repetition": "leaf", "repetition_method": "median"});
    let nameless = |mut rows: Vec<Value>| {
        rows.iter_mut().for_each(|row| row["run_id"] = Value::Null);
        rows
    };
    let expected = nameless(best(json!({"name": "query", "arrays": true})));
    assert!(nameless(finished(all).unwrap()) == expected);
    let asked = finished(json!({"name": "top", "by_repetition": "leaf", "repetition_method": "median", "scope": "refit"})).unwrap();
    assert_eq!(asked[0]["fold_id"], "final_agg");
    // A fold has the same name with and without the join.
    let fold = json!({"name": "top", "by_repetition": "leaf", "scope": "folds", "filters": {"fold_id": "fold0"}});
    assert_eq!(finished(fold).unwrap()[0]["fold_id"], "fold0_agg");
    let error =
        finished(json!({"name":"top","scope":"refit","by_repetition":"nothing"})).unwrap_err();
    assert!(error.contains("nothing"), "{error}");
    let error = finished(json!({"name": "top", "by_repetition": "tree"})).unwrap_err();
    assert!(
        error.contains("no `tree`. Its metadata columns: leaf"),
        "{error}"
    );
    let chart = json!({"chart": "observed_predicted", "result": plain,
        "options": {"by_repetition": "leaf", "repetition_method": "median", "partition": "val", "scope": "average"}});
    let chart = crate::charts::describe(&serde_json::from_value(chart).unwrap()).unwrap();
    let points = serde_json::to_value(chart).unwrap()["panels"][0]["series"].clone();
    let points = points
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["kind"] == "points");
    assert_eq!(points.unwrap()["x"].as_array().unwrap().len(), 10);

    // Two rows without a name are two samples, and the others keep theirs.
    let mut missing = data.clone();
    let mut named = data.clone();
    for row in [0, 35] {
        missing["dataset"]["metadata"]["leaf"][row] = Value::Null;
        named["dataset"]["metadata"]["leaf"][row] = json!(format!("alone {row}"));
    }
    let [missing, named] = [&missing, &named].map(|data| run(by.clone(), data).unwrap());
    let scores = |record: &Value| {
        let rows = record["results"]["predictions"].as_array().unwrap().iter();
        let rows = rows.filter(|row| row["fold_id"].as_str().unwrap().ends_with("_agg"));
        rows.map(|row| row["scores"].clone()).collect::<Vec<_>>()
    };
    assert!(!scores(&missing).is_empty());
    assert_eq!(scores(&missing), scores(&named));
    let told = missing["results"]["manifest"]["run"]["warnings"].to_string();
    assert!(
        told.contains("2 of 36 rows have no value in `leaf`"),
        "{told}"
    );

    let refused = |aggregate: Value, text: &str| {
        let mut data = data.clone();
        data["dataset"]["metadata"]["note"] = json!(vec![Value::Null; 36]);
        let error = run(aggregate, &data).unwrap_err();
        assert!(error.to_string().contains(text), "{error}");
    };
    refused(
        json!({"column": "tree"}),
        "the dataset has no `tree`. Its metadata columns: leaf, note",
    );
    refused(
        json!({"column": "note"}),
        "36 row(s) have no value in `note`",
    );
    refused(json!({}), "the dataset has no `independent_unit_ids`");
    refused(json!({"method": "max"}), "unknown variant `max`");
}

#[test]
fn classes_have_no_median_across_scans() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = scanned(4);
    let classes = (0..48).map(|i| i % 12 / 4).collect::<Vec<_>>();
    data["dataset"]["task_type"] = json!("classification");
    data["dataset"]["y"] = json!({"dtype":"int64","shape":[48],"values":classes});
    let model =
        json!({"model":{"class":"n4m:models.classification.pls_lda","params":{"n_components":2}}});
    let error = run_with(
        json!([model]),
        &data,
        json!({"aggregate":{"column":"leaf","method":"median"}}),
    )
    .unwrap_err();
    assert!(
        error.contains("classes have no median; write the method `vote` or `mean`"),
        "{error}"
    );
}

#[test]
fn a_calibration_has_one_score_for_each_sample() {
    use crate::pipeline_uncertainty::calibrate;
    let dsl = json!([{"rep_to_sources": "leaf"}, {"model": {"class": RIDGE}}]);
    let model = fit(dsl, &scanned(2)).unwrap();
    let mut new = scanned(2);
    for leaf in new["dataset"]["metadata"]["leaf"].as_array_mut().unwrap() {
        *leaf = json!(format!("new {}", leaf.as_str().unwrap()));
    }
    let ids = (0..24).map(|at| format!("n{at}")).collect::<Vec<_>>();
    new["origin_ids"] = json!(ids);
    new["dataset"]["sample_ids"] = json!(ids);
    new["dataset"]["sources"][0]["sample_ids"] = json!(ids);
    let ask = |dataset: &Value, more: &str, value: Value| {
        let request = json!({"model": model, "dataset": dataset, more: value}).to_string();
        let budget = crate::n4a::N4aMemoryBudget::host_allocator();
        calibrate(&request, None, None, &library(), "calibration", budget)
    };
    let options = json!({"coverages": [0.5], "multi_target_policy": "marginal", "small_sample_policy": "error"});
    let calibration = ask(&new, "options", options.clone()).unwrap();
    assert_eq!(
        calibration["guarantee"], "active",
        "{}",
        calibration["warnings"]
    );
    assert_eq!(
        calibration["calibrators"][0]["[]"]["scores"]
            .as_array()
            .unwrap()
            .len(),
        12
    );
    let answer = ask(&scanned(2), "calibration", calibration).unwrap();
    assert_eq!(answer["results"][0]["n_units"], 12);
    // The rows of a file have the name of their target, and those of an array have none.
    let mut named = scanned(2);
    named["dataset"]["target_names"] = json!(["protein"]);
    let recipe = json!([{"rep_to_sources": "leaf"}, {"model": {"class": RIDGE}}]);
    let named = fit(recipe, &named).unwrap();
    let request = json!({"model": named, "dataset": new, "options": options}).to_string();
    let budget = crate::n4a::N4aMemoryBudget::host_allocator();
    let other = calibrate(&request, None, None, &library(), "calibration", budget);
    let other = other.unwrap();
    assert_eq!(other["guarantee"], "active", "{}", other["warnings"]);
    let again = crate::pipeline_workflow::retrain(
        json!({"model": &named, "dataset": &new}),
        &library(),
        "other-name",
    );
    again.unwrap();
    // The leaves that trained the model are known by their name.
    let same = ask(&scanned(2), "options", options).unwrap();
    assert_eq!(same["guarantee"], "invalidated");
}

/// SNV removes an offset and a scale from each scan, before and after a new fit.
#[test]
fn a_scenario_changes_each_scan() {
    use crate::pipeline_robustness::robustness;
    let dsl = json!([{"rep_to_sources": "leaf"}, {"class": SNV}, ridge()]);
    let model = fit(dsl, &scanned(2)).unwrap();
    let scenarios = json!([{"kind": "spectral_offset", "severity": 0.5},
        {"kind": "spectral_scale", "severity": 0.5}, {"kind": "spectral_shift", "severity": 1.0}]);
    for mode in ["clean_frozen", "structural_refit"] {
        let mut request =
            json!({"model": model, "dataset": scanned(2), "mode": mode, "scenarios": scenarios});
        if mode == "structural_refit" {
            request["training"] = scanned(2);
        }
        let budget = crate::n4a::N4aMemoryBudget::host_allocator();
        let report = robustness(&request.to_string(), None, &library(), "scans", budget).unwrap();
        let rmse = |case: &Value| case["metrics"][0]["metrics"]["rmse"].as_f64().unwrap();
        let clean = &report["reference"];
        assert_eq!(clean["n_samples"], 12, "a leaf is one row");
        assert_eq!(clean["trained_samples"], 12);
        let moved = |at: usize| (rmse(&report["scenarios"][at]) - rmse(clean)).abs();
        assert!(moved(0) < 1e-9 && moved(1) < 1e-9, "{mode}: {report}");
        assert!(moved(2) > 1e-6, "{mode}: {report}");
    }
}

/// Rows without the name of their sample can be scans of one sample: a splitter keeps them
/// together, and the groups of the dataset decide when it has some.
#[test]
fn the_rows_without_a_sample_name_stay_in_one_part_of_each_fold() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let unnamed = [0, 4, 9];
    let name = |i: usize| (!unnamed.contains(&i)).then(|| format!("leaf{}", i / 2));
    data["dataset"]["metadata"] = json!({"leaf": (0..12).map(name).collect::<Vec<_>>()});
    let origin = |i: usize| name(i).unwrap_or_else(|| format!("{} alone", row(i)));
    data["origin_ids"] = json!((0..12).map(origin).collect::<Vec<_>>());
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let split = json!({"split": {"class": "n4m:splitters.spxy_g_fold", "params": {"n_splits": 3, "fit_inputs": {"groups": {"relations": true}}}}});
    let fit = |data: &Value| {
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [split, ridge()]});
        let record = json!({"dataset": data, "pipeline": recipe, "repetition": "leaf"});
        crate::pipeline_workflow::run(&record, "", &library(), "unnamed-test").unwrap()
    };
    let told = |record: &Value| {
        let mut all = warnings(record).into_iter();
        all.find(|text| text.contains("have no label in 'leaf'"))
            .unwrap()
    };
    let record = fit(&data);
    assert!(
        told(&record).starts_with("3 of 12 training rows") && told(&record).contains("one block")
    );
    let of = |record: &Value, i: usize| {
        oof(record)
            .iter()
            .position(|fold| fold.contains_key(&row(i)))
    };
    assert_eq!(of(&record, 0), of(&record, 4));
    assert_eq!(of(&record, 0), of(&record, 9));
    let groups = (0..12).map(|i| format!("g{}", i / 2)).collect::<Vec<_>>();
    data["dataset"]["groups"] = json!({"dtype": "<U2", "shape": [12], "values": groups});
    assert!(told(&fit(&data)).contains("the groups of the dataset decide"));
}

#[test]
fn retraining_keeps_the_scores_by_sample() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut request = json!({"dataset": scanned(3), "repetition": "leaf",
        "aggregate": {"column":"leaf", "method":"median"},
        "pipeline":{"schema":"dag-ml.pipeline-dsl.v1", "dsl":[ridge()]}});
    let run = crate::pipeline_workflow::run(&request, "", &library(), "by-leaf").unwrap();
    request.as_object_mut().unwrap().remove("pipeline");
    request["model"] = run.clone();
    let again = crate::pipeline_workflow::retrain(request, &library(), "by-leaf").unwrap();
    let rows = &again["results"]["predictions"];
    check_scores_by_leaf(rows.as_array().unwrap(), &[]);
    assert_eq!(rows, &run["results"]["predictions"]);
}

#[test]
fn audit_selects_measured_rows_by_metadata_and_name() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = scanned(3);
    let ids = &data["dataset"]["sample_ids"];
    let request =
        json!({"datasets":[data], "selectors":[{"leaf":row(0), "sample":[ids[0],ids[1],ids[12]]}]});
    let answer =
        crate::pipeline_robustness::change_spectra(&request.to_string(), &library()).unwrap();
    assert_eq!(
        answer["datasets"][0]["sample_ids"],
        json!([ids[0], ids[12]])
    );
}
