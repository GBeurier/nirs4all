//! `rep_to_sources` and `rep_to_pp`: the training on scans is the training on a dataset where
//! the scans of a sample are the sources of its row.
use super::*;
use crate::test_fixture::request;
use crate::test_results::numbers;
use crate::trained::Trained;
use dag_ml_results::read::{JoinBy, Joining, Scans, Wanted};
use dag_ml_results::store::{Basis, RunStore, ScanMethod, Unit};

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
    .item()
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

fn fit(dsl: Value, data: &Value) -> Result<Run, String> {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let record = json!({"dataset": data, "pipeline": recipe});
    let run = crate::test_results::run(&record, "", &library(), "repetition-test");
    run.map_err(String::from)
}

fn ask(model: &Trained, data: &Value) -> Result<Value, String> {
    let asked = request(json!({ "dataset": data }));
    crate::pipeline_workflow::predict(model, &asked, &library(), "repetition-replay")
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
            let again = json!({"dataset": data, "pipeline": record.config["pipeline"]});
            let source_id = record.config["source_id"].as_str().unwrap();
            let again = crate::test_results::run(&again, source_id, &library(), "repetition-again")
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
    assert_eq!(record.config["repetitions"], json!(2));
    let replay = ask(&record, &data).unwrap();
    assert!(replay
        .to_string()
        .contains("`truncate` reads the first 2 repetitions"));
    let error = ask(&record, &scanned(1)).unwrap_err();
    assert!(
        error.contains("has 1 repetition(s); the model needs 2"),
        "{error}"
    );
    let asked = request(json!({"sample_ids": ["q"], "x": [[1, 2, 3, 4, 5, 6, 7]]}));
    let error = crate::pipeline_workflow::predict(&record, &asked, &library(), "repetition-replay");
    let error = error.unwrap_err();
    assert!(
        error.contains("reads 2 repetition(s) of each sample; give `dataset`"),
        "{error}"
    );
    let mut other = Value::clone(&record.config);
    other["repetitions"] = json!(3);
    let package = record.package().unwrap();
    let error = crate::native_pipeline_contract::validate_package(&other, package).unwrap_err();
    assert!(error.contains("differ from the signed ones"), "{error}");

    let error = fit(
        json!([{"class": SNV}, {"rep_to_pp": "leaf"}, ridge()]),
        &data,
    )
    .unwrap_err();
    assert!(error.contains("must be the first step"), "{error}");
}

/// The median prediction of the scans of each leaf of a line, its measured value and the number of
/// its scans.
fn medians(line: &Value) -> BTreeMap<String, (f64, f64, usize)> {
    let [measured, predicted] = ["measured", "predicted"].map(|name| numbers(&line[name]));
    let mut leaves = BTreeMap::<&str, (Vec<f64>, f64)>::new();
    for (at, id) in line["sample_ids"].as_array().unwrap().iter().enumerate() {
        let leaf = id.as_str().unwrap().split('#').next().unwrap();
        let own = leaves.entry(leaf).or_insert((Vec::new(), measured[at]));
        own.0.push(predicted[at]);
    }
    let leaves = leaves.into_iter().map(|(leaf, (mut scans, y))| {
        scans.sort_by(f64::total_cmp);
        let count = scans.len();
        let median = (scans[(count - 1) / 2] + scans[count / 2]) / 2.0;
        (leaf.to_string(), (median, y, count))
    });
    leaves.collect()
}

/// The predictions of a line with the scans of each sample as one row.
fn by_sample(store: &RunStore, line: &Value) -> Wanted {
    let fold = line["fold"].as_str().filter(|fold| *fold != "folds");
    Wanted {
        partition: line["partition"].as_str().unwrap().parse().unwrap(),
        predictor: fold.map(|fold| store.predictor(fold).unwrap()),
        scans: store.scans(Unit::Sample),
        ..Wanted::default()
    }
}

/// Each fit joins the three scans of a leaf by their median, then the folds are averaged. The
/// leaves of `short` have two scans.
fn check_scores_by_leaf(run: &Run, short: &[&str]) {
    let store = run.store();
    for line in run.lines(json!({})) {
        let fold = line["fold"].as_str().unwrap();
        let folds: Vec<(f64, Value)> = match fold {
            "average" | "weighted_average" => {
                let folds = store.fits.iter().filter_map(|fit| {
                    let name = &store.folds[fit.fold? as usize].name;
                    let own = run.line(json!({"partition": line["partition"], "fold": name}));
                    let weight = match fold {
                        "average" => 1.0,
                        _ => fit.weight_test.unwrap(),
                    };
                    Some((weight, own))
                });
                folds.collect()
            }
            _ => vec![(1.0, line.clone())],
        };
        let total = folds.iter().map(|(weight, _)| weight).sum::<f64>();
        let mut expected = BTreeMap::<String, (f64, f64)>::new();
        for (weight, own) in &folds {
            for (leaf, (median, y, count)) in medians(own) {
                assert_eq!(count, 3 - usize::from(short.contains(&leaf.as_str())));
                expected.entry(leaf).or_insert((0.0, y)).0 += weight / total * median;
            }
        }
        let wanted = by_sample(store, &line);
        let rows = store.rows(&wanted).unwrap();
        assert_eq!(rows.names.len(), expected.len());
        let mut squares = 0.0;
        for (leaf, predicted) in rows.names.iter().zip(rows.predicted.iter()) {
            let (own, y) = expected[leaf];
            assert!((predicted[0] - own).abs() < 1e-12);
            squares += (own - y).powi(2);
        }
        let rmse = (squares / expected.len() as f64).sqrt();
        let score = store.score(&wanted, Basis::Pooled, &"rmse".into(), None, None);
        let score = score.value.unwrap();
        assert!((score - rmse).abs() < 1e-12, "{score} {rmse}");
    }
}

/// `aggregate` says which scans are one sample. A question can name the column of the repetitions.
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
    let run =
        |record: &Value| crate::test_results::run(record, "", &library(), "two-columns").unwrap();
    // The final model predicts the 36 training rows.
    let joined = |run: &Run, options: Value| {
        let mut join = json!({"op": "average_scans"});
        join.as_object_mut()
            .unwrap()
            .extend(options.as_object().unwrap().clone());
        let asked = json!({"what": "predictions", "partition": "train"});
        let found = run.ask(json!([join]), asked)?;
        let mut columns = found.tables[0].columns.iter();
        let predicted = columns.find(|(name, _)| name == "predicted").unwrap();
        Ok::<_, String>((found.tables[0].rows, predicted.1.clone()))
    };
    for repetition in [json!("leaf"), Value::Null] {
        record["repetition"] = repetition;
        let run = run(&record);
        for (options, samples) in [
            (json!({}), 6),
            (json!({"by": "pair"}), 6),
            (json!({"by": "leaf"}), 12),
        ] {
            assert_eq!(joined(&run, options).unwrap().0, samples);
        }
    }
    // Without `aggregate`, the column of the repetitions joins the scans by their mean.
    record.as_object_mut().unwrap().remove("aggregate");
    let error = joined(&run(&record), json!({})).unwrap_err();
    assert!(error.contains("name their column with `by`"), "{error}");
    record["repetition"] = json!("leaf");
    let run = run(&record);
    let found = joined(&run, json!({})).unwrap();
    assert_eq!(found.0, 12);
    let mean = joined(&run, json!({"by": "leaf", "method": "mean"})).unwrap();
    assert_eq!(found, mean);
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
        crate::test_results::run(&record, "", &library(), "aggregate-test")
    };
    let record = run(json!({"column": "leaf", "method": "median"}), &data).unwrap();
    let plain = fit(recipe.clone(), &data).unwrap();
    assert_eq!(oof(&record), oof(&plain));
    let scans = |run: &Run| {
        let lines = run.lines(json!({})).into_iter();
        let fields = ["partition", "fold", "sample_ids", "measured", "predicted"];
        let lines = lines.map(|line| fields.map(|name| line[name].clone()));
        lines.collect::<Vec<_>>()
    };
    assert!(!scans(&record).is_empty());
    assert_eq!(scans(&record), scans(&plain));
    check_scores_by_leaf(&record, &[]);
    // A scan without a target value takes no part in the run: its leaf has the two others.
    let mut partial = data.clone();
    partial["dataset"]["y"]["values"][0] = Value::Null;
    partial["dataset"]["target_mask"] = json!({"dtype": "bool", "shape": [36], "values": (0..36).map(|row| row != 0).collect::<Vec<_>>()});
    let partial = run(json!({"column": "leaf", "method": "median"}), &partial).unwrap();
    let told = warnings(&partial).join("\n");
    assert!(told.contains("1 without a target"), "{told}");
    let first = data["dataset"]["metadata"]["leaf"][0].as_str().unwrap();
    check_scores_by_leaf(&partial, &[first]);
    // The scans of a leaf on both sides of a split make its score too good.
    let told = |data: &Value| {
        let record = run(json!({"column": "leaf"}), data).unwrap();
        let mut told = warnings(&record).into_iter();
        told.find(|text| text.contains("units of `leaf`"))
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
    // A run without `aggregate` gives the same rows when a question asks for them.
    for line in plain.lines(json!({})) {
        let declared = by_sample(record.store(), &line);
        let asked = Wanted {
            scans: Scans::Joined(Joining {
                by: JoinBy::Metadata(vec!["leaf".into()]),
                method: ScanMethod::Median,
                ..Joining::default()
            }),
            ..declared.clone()
        };
        let expected = record.store().rows(&declared).unwrap();
        assert_eq!(plain.store().rows(&asked).unwrap(), expected);
    }
    let join = json!([{"op": "average_scans", "by": "tree"}]);
    let error = plain.ask(join, json!({"what": "best"})).unwrap_err();
    assert!(
        error.contains("`tree`. Its metadata columns: leaf"),
        "{error}"
    );

    // Two rows without a name are two samples, and the others keep theirs.
    let mut missing = data.clone();
    let mut named = data.clone();
    for row in [0, 35] {
        missing["dataset"]["metadata"]["leaf"][row] = Value::Null;
        named["dataset"]["metadata"]["leaf"][row] = json!(format!("alone {row}"));
    }
    let [missing, named] = [&missing, &named]
        .map(|data| run(json!({"column": "leaf", "method": "median"}), data).unwrap());
    for line in missing.lines(json!({})) {
        let [alone, expected] = [&missing, &named].map(|run| {
            let (store, metric) = (run.store(), "rmse".into());
            let wanted = by_sample(store, &line);
            let score = store.score(&wanted, Basis::Pooled, &metric, None, None);
            (store.rows(&wanted).unwrap().predicted, score.value.unwrap())
        });
        assert_eq!(alone, expected);
    }
    let told = missing.store().run.warnings.join("\n");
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
    refused(
        json!({"method": "max"}),
        "aggregate.method: 'max' is not valid; expected one of 'mean', 'median', 'vote'",
    );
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
    use crate::pipeline_uncertainty::{calibrate, ModelAt};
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
        let asked = request(json!({"dataset": dataset, more: value}));
        let budget = crate::n4a::N4aMemoryBudget::host_allocator();
        calibrate(
            ModelAt::from(&*model),
            &asked,
            None,
            &library(),
            "calibration",
            budget,
        )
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
    let asked = request(json!({"dataset": new, "options": options}));
    let budget = crate::n4a::N4aMemoryBudget::host_allocator();
    let other = calibrate(
        ModelAt::from(&*named),
        &asked,
        None,
        &library(),
        "calibration",
        budget,
    );
    let other = other.unwrap();
    assert_eq!(other["guarantee"], "active", "{}", other["warnings"]);
    let again = crate::pipeline_workflow::retrain(
        &named,
        request(json!({ "dataset": new })),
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
    use crate::pipeline_uncertainty::ModelAt;
    let dsl = json!([{"rep_to_sources": "leaf"}, {"class": SNV}, ridge()]);
    let model = fit(dsl, &scanned(2)).unwrap();
    let scenarios = json!([{"kind": "spectral_offset", "severity": 0.5},
        {"kind": "spectral_scale", "severity": 0.5}, {"kind": "spectral_shift", "severity": 1.0}]);
    for mode in ["clean_frozen", "structural_refit"] {
        let mut asked = json!({"dataset": scanned(2), "mode": mode, "scenarios": scenarios});
        if mode == "structural_refit" {
            asked["training"] = scanned(2);
        }
        let asked = request(asked);
        let budget = crate::n4a::N4aMemoryBudget::host_allocator();
        let report =
            robustness(ModelAt::from(&*model), &asked, &library(), "scans", budget).unwrap();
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
        crate::test_results::run(&record, "", &library(), "unnamed-test").unwrap()
    };
    let told = |record: &Trained| {
        let mut all = warnings(record).into_iter();
        all.find(|text| text.contains("have no label in 'leaf'"))
            .unwrap()
    };
    let record = fit(&data);
    assert!(
        told(&record).starts_with("3 of 12 training rows") && told(&record).contains("one block")
    );
    let of = |record: &Trained, i: usize| {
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
    let mut given = json!({"dataset": scanned(3), "repetition": "leaf",
        "aggregate": {"column":"leaf", "method":"median"},
        "pipeline":{"schema":"dag-ml.pipeline-dsl.v1", "dsl":[ridge()]}});
    let run = crate::test_results::run(&given, "", &library(), "by-leaf").unwrap();
    given.as_object_mut().unwrap().remove("pipeline");
    let again = crate::pipeline_workflow::retrain(&run, request(given), &library(), "by-leaf");
    let again = Run(again.unwrap());
    check_scores_by_leaf(&again, &[]);
    assert_eq!(again.lines(json!({})), run.lines(json!({})));
}

#[test]
fn audit_selects_measured_rows_by_metadata_and_name() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = scanned(3);
    let ids = &data["dataset"]["sample_ids"];
    let asked =
        json!({"datasets":[data], "selectors":[{"leaf":row(0), "sample":[ids[0],ids[1],ids[12]]}]});
    let answer = crate::pipeline_robustness::change_spectra(&request(asked), &library()).unwrap();
    assert_eq!(
        answer["datasets"][0]["sample_ids"],
        json!([ids[0], ids[12]])
    );
}
