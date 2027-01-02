//! Datasets that keep rows for the validation or declare folds, and which rows then validate.
use super::*;
use crate::charts::ChartRequest;
use crate::pipeline_workflow::trained_on;
use crate::test_fixture::dataset as typed;
use dag_ml_results::store::{Column, RowRole};

const TRAIN: [usize; 8] = [0, 2, 3, 5, 6, 8, 9, 11];
const HELD: [usize; 2] = [1, 7];
const TEST: [usize; 2] = [4, 10];
const HELD_ROWS: &str = "The 2 rows that the dataset keeps for the validation (partition `val`) are not used: the splitter of the recipe decides.";

/// The rows of the fixture in this order, each with its partition, without folds.
fn dataset(rows: &[(usize, &str)]) -> Value {
    let mut data = data();
    let pick =
        |cells: &Value| -> Value { rows.iter().map(|(row, _)| cells[*row].clone()).collect() };
    for key in ["origin_ids", "fold_ids"] {
        data[key] = pick(&data[key]);
    }
    data["fold_ids"] = rows.iter().map(|_| Value::Null).collect();
    let raw = &mut data["dataset"];
    raw["sample_ids"] = pick(&raw["sample_ids"]);
    raw["y"]["values"] = pick(&raw["y"]["values"]);
    raw["y"]["shape"] = json!([rows.len()]);
    let parts = rows.iter().map(|(_, part)| *part).collect::<Vec<_>>();
    raw["partitions"] = json!({"dtype": "<U7", "shape": [rows.len()], "values": parts});
    let source = &mut raw["sources"][0];
    source["sample_ids"] = pick(&source["sample_ids"]);
    source["array"]["values"] = pick(&source["array"]["values"]);
    source["array"]["shape"] = json!([rows.len(), 7]);
    data
}

/// The rows in the order of the fixture. The held rows and the test rows have these partitions.
fn mixed(held: Option<&str>, test: Option<&str>) -> Value {
    let part = |row| match row {
        row if HELD.contains(&row) => held,
        row if TEST.contains(&row) => test,
        _ => Some("train"),
    };
    let rows = (0..12).filter_map(|row| Some((row, part(row)?)));
    dataset(&rows.collect::<Vec<_>>())
}

/// Three folds of the training rows, in the record of the dataset.
fn with_folds(mut data: Value) -> Value {
    for (fold, row) in TRAIN.iter().enumerate() {
        let ids = data["dataset"]["sample_ids"].as_array().unwrap();
        let place = ids.iter().position(|id| *id == json!(name(*row)));
        data["fold_ids"][place.unwrap()] = json!(format!("f{}", fold % 3));
    }
    data
}

fn name(row: usize) -> String {
    data()["dataset"]["sample_ids"][row]
        .as_str()
        .unwrap()
        .into()
}

fn names(rows: &[usize]) -> BTreeSet<String> {
    rows.iter().map(|row| name(*row)).collect()
}

fn ridge() -> Value {
    json!({"model": {"class": RIDGE, "params": {"alpha": {"_or_": [0.25, 4.0]}}}})
}

fn split_ridge() -> Value {
    let split = json!({"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}});
    json!([{"class": SCALE}, {"split": split}, ridge()])
}

/// The samples that the final model learned from.
fn learned(model: &Trained) -> BTreeSet<String> {
    let entries = outcome(model).training_influence.entries.iter();
    let refits = entries.filter(|entry| entry.scope_id.starts_with("refit"));
    let names = refits.flat_map(|entry| &entry.physical_sample_ids);
    names.map(ToString::to_string).collect()
}

/// The chart that a request of the user asks for.
fn chart(asked: Value, run: Option<&Run>) -> crate::charts::Chart {
    let asked = ChartRequest::read(&request(asked)).unwrap();
    crate::charts::describe(&asked, run.map(|run| run.0.results()).as_ref()).unwrap()
}

/// The same folds, numbers and models.
fn same(left: &Run, right: &Run) {
    assert_eq!(oof(left), oof(right));
    assert_eq!(selected(left), selected(right));
    assert_eq!(predict(left), predict(right));
    assert_eq!(learned(left), learned(right));
    assert!(!left.store().scores.is_empty());
    assert_eq!(left.store().scores, right.store().scores);
}

#[test]
fn a_splitter_wins_over_the_folds_and_the_validation_rows_of_the_dataset() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let folds = "The 3 folds of the dataset are not used: the splitter of the recipe decides.";
    // With test rows, the validation rows take no part.
    let given = with_folds(mixed(Some("val"), Some("test")));
    let found = run(split_ridge(), &given).unwrap();
    let plain = run(split_ridge(), &mixed(None, Some("test"))).unwrap();
    same(&found, &plain);
    assert_eq!(warnings(&plain), Vec::<String>::new());
    assert_eq!(
        BTreeSet::from_iter(warnings(&found)),
        [HELD_ROWS, folds].map(String::from).into()
    );
    assert_eq!(learned(&found), names(&TRAIN));
    // The results number the rows of the dataset, with those that the run leaves out.
    let mut labelled = given;
    labelled["dataset"]["metadata"] = json!({"place": (0..12).collect::<Vec<_>>()});
    let all = json!({"keep_predictions": "all"});
    let numbered = run_with(split_ridge(), &labelled, all).unwrap();
    for line in numbered.lines(json!({})) {
        let rows: Vec<usize> = serde_json::from_value(line["places"].clone()).unwrap();
        let named = rows.iter().map(|row| json!(name(*row)));
        assert_eq!(line["sample_ids"], named.collect::<Value>());
        assert_eq!(line["partition"] == "test", rows == TEST);
    }
    let samples = &numbered.store().samples;
    let read = |row: usize| (!HELD.contains(&row)).then_some(row as i64);
    let places = Column::Integer((0..12).map(read).collect());
    assert_eq!(samples.metadata, [("place".to_string(), places)]);
    for (row, role) in samples.role.iter().enumerate() {
        assert_eq!(*role == RowRole::Unused, HELD.contains(&row), "{row}");
    }
    // Without test rows, they are the test rows.
    let found = run(split_ridge(), &with_folds(mixed(Some("val"), None))).unwrap();
    let plain = run(split_ridge(), &mixed(Some("test"), None)).unwrap();
    same(&found, &plain);
    let tested = "The 2 rows that the dataset keeps for the validation (partition `val`) are the test rows of the run: the splitter of the recipe makes the validation, and the dataset has no test rows.";
    assert_eq!(warnings(&found), [tested, folds]);
    let asked = json!({"chart": "folds", "dataset": mixed(Some("val"), None)});
    let drawn = chart(asked, Some(&found));
    assert!(json!(drawn).to_string().contains("Test (2)"));
    // The folds of a request say the same as those of the record.
    let listed = json!({"folds": [
        {"fold_id": "a", "train_sample_ids": [name(0), name(2)], "validation_sample_ids": [name(3)]},
    ], "refit_scope": "holdout_train"});
    let clean = mixed(None, Some("test"));
    let found = run_with(split_ridge(), &clean, listed).unwrap();
    same(&found, &run(split_ridge(), &clean).unwrap());
    assert_eq!(
        warnings(&found),
        ["The 1 folds of the dataset are not used: the splitter of the recipe decides."]
    );
}

#[test]
fn the_validation_rows_are_one_holdout_that_the_final_model_does_not_learn() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = json!([{"class": SCALE}, ridge()]);
    let held = names(&HELD);
    // The rows of a fold keep the order of the dataset.
    let [trained, scored] =
        [&TRAIN[..], &HELD[..]].map(|rows| Vec::from_iter(rows.iter().map(|row| name(*row))));
    let holdout = json!({
        "folds": [{"fold_id": "fold0", "train_sample_ids": trained, "validation_sample_ids": scored}],
        "refit_scope": "holdout_train",
    });
    let plain = mixed(Some("train"), Some("test"));
    let plain = run_with(steps.clone(), &plain, holdout).unwrap();
    let found = run(steps.clone(), &mixed(Some("val"), Some("test"))).unwrap();
    same(&found, &plain);
    assert_eq!(warnings(&found), Vec::<String>::new());
    assert_eq!(learned(&found), names(&TRAIN));
    for scored in oof(&found) {
        assert_eq!(BTreeSet::from_iter(scored.into_keys()), held);
    }
    // They win over the folds.
    let both = with_folds(mixed(Some("val"), Some("test")));
    let both = run(steps, &both).unwrap();
    same(&both, &found);
    assert_eq!(
        warnings(&both),
        ["The 3 folds of the dataset are not used: the partition `val` of the dataset decides."]
    );
}

/// The held-out samples stay out of the training when their scans become one row.
#[test]
fn a_holdout_keeps_the_scans_of_a_sample_together() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut scans = super::repetitions::scanned(2);
    scans["fold_ids"] = json!(vec![Value::Null; 24]);
    for row in (0..24).filter(|row| HELD.contains(&(row % 12))) {
        scans["dataset"]["partitions"]["values"][row] = json!("val");
    }
    let rest = Vec::from_iter((0..12).filter(|row| !HELD.contains(row)));
    for step in ["rep_to_sources", "rep_to_pp"] {
        let dsl = json!([{step: "leaf"}, ridge()]);
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
        let record = json!({"dataset": scans, "pipeline": recipe});
        let found = crate::test_results::run(&record, "", &library(), "scans-held").unwrap();
        for rows in oof(&found) {
            assert_eq!(BTreeSet::from_iter(rows.into_keys()), names(&HELD));
        }
        assert_eq!(learned(&found), names(&rest), "{step}");
    }
}

/// A new training validates with the folds of its own dataset.
#[test]
fn a_new_training_reads_the_folds_of_its_dataset() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = json!([{"class": SCALE}, ridge()]);
    let first = run(steps.clone(), &with_folds(mixed(None, Some("test")))).unwrap();
    let data = mixed(None, Some("test"));
    let side = |rows: &[usize]| Vec::from_iter(rows.iter().map(|row| name(*row)));
    let (left, right) = TRAIN.split_at(4);
    let folds = json!([
        {"fold_id": "a", "train_sample_ids": side(left), "validation_sample_ids": side(right)},
        {"fold_id": "b", "train_sample_ids": side(right), "validation_sample_ids": side(left)},
    ]);
    let asked = json!({"dataset": data, "folds": folds});
    let again = crate::pipeline_workflow::retrain(
        &first,
        crate::test_fixture::request(asked),
        &library(),
        "folds-again",
    );
    let expected = run_with(steps, &data, json!({"folds": folds})).unwrap();
    same(&Run(again.unwrap()), &expected);
    assert_ne!(oof(&expected), oof(&first));
}

#[test]
fn a_transfer_does_not_learn_from_the_validation_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    use crate::n4a_owner_native::{predict_model, retrain_model, ModelSource, RetrainMode};
    let made = run(json!([{"class": SCALE}, ridge()]), &data()).unwrap();
    let transfer = |data: Value| {
        let mode = RetrainMode::Transfer { new_model: None };
        let (model, data) = (ModelSource::Run(&made), typed(&data));
        let made = retrain_model(model, &data, mode, None, &library(), "run:transfer").unwrap();
        (made.warnings.clone(), made.file().unwrap())
    };
    let predicted = |model: &crate::n4a::OwnedN4a| {
        let rows = typed(&dataset(&[(0, "predict"), (5, "predict")]));
        let answer = predict_model(model, &rows, "predict", &library(), "run:predict");
        let answer = answer.unwrap().answer_json().unwrap();
        answer["outputs"][0]["predictions"][0]["values"].clone()
    };
    let (warnings, found) = transfer(mixed(Some("val"), Some("test")));
    let known =
        "the model learns from 8 of 10 training rows, as the final model of a run with these folds";
    assert!(warnings.contains(&known.to_string()));
    let (_, plain) = transfer(mixed(None, Some("test")));
    assert_eq!(predicted(&found), predicted(&plain));
    let (_, all) = transfer(mixed(Some("train"), Some("test")));
    assert_ne!(predicted(&found), predicted(&all));
}

/// Only some of the recipes of a run have a splitter.
#[test]
fn each_recipe_of_a_run_reads_the_validation_of_the_dataset_apart() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = mixed(Some("val"), Some("test"));
    let recipes = [split_ridge(), json!([{"class": SCALE}, ridge()])];
    let recipe = |dsl: &Value| json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let request = json!({
        "datasets": [{"dataset": data}],
        "pipelines": recipes.iter().map(recipe).collect::<Vec<_>>(),
    });
    let together = crate::test_results::run(&request, "spectra", &library(), "dsl-test").unwrap();
    let crate::run_output::RunOutput { runs, stores, .. } = &together.0;
    assert_eq!((runs.len(), stores.len()), (2, 2));
    for ((one, store), dsl) in runs.iter().zip(stores).zip(recipes) {
        let found = Run(crate::run_output::RunOutput {
            runs: vec![one.clone()],
            stores: vec![store.clone()],
            ..Default::default()
        });
        let alone = run(dsl, &data).unwrap();
        same(&found, &alone);
        assert_eq!(warnings(&found), warnings(&alone));
    }
}

#[test]
fn a_model_and_its_file_know_the_dataset_that_trained_them() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    // The recipe leaves rows out; the user gives the dataset as it was.
    let data = with_folds(mixed(Some("val"), Some("test")));
    let mut other = data.clone();
    other["dataset"]["y"]["values"][0] = json!(0.5);
    for dsl in [split_ridge(), json!([ridge()])] {
        let made = run(dsl, &data).unwrap();
        let archive = crate::n4a_owner_native::recipe_archive(&made, Default::default()).unwrap();
        let read = crate::n4a_owner_native::recipe_record(&archive).unwrap();
        for (given, expected) in [(&data, true), (&other, false)] {
            let given = typed(given);
            assert_eq!(trained_on(&made, &given), Ok(expected));
            // The file of a model alone names no dataset, and its run knows it.
            let refused = trained_on(&read, &given).unwrap_err();
            assert!(refused.contains("`identity`"), "{refused}");
        }
    }
}

/// Names that mean the same sample in every dataset.
fn named(mut data: Value) -> Value {
    let rows = data["dataset"]["sample_ids"].as_array().unwrap().len();
    let ids = Value::from_iter((0..rows).map(|row| json!(format!("leaf {row}"))));
    data["origin_ids"] = ids.clone();
    data["dataset"]["sample_ids"] = ids.clone();
    data["dataset"]["sources"][0]["sample_ids"] = ids;
    data
}

/// The validation rows of one candidate chose nothing, and can calibrate its intervals.
#[test]
fn the_rows_that_validate_one_candidate_are_new_to_its_model() {
    use crate::conformal_rows::{calibrate_container, ConformalOptions, ConformalRows};
    use crate::n4a::N4aMemoryBudget;
    use crate::pipeline_uncertainty::ModelAt;
    if !crate::methods::test_runtime::available() {
        return;
    }
    let one = json!([{"model": {"class": RIDGE, "params": {"alpha": 0.25}}}]);
    let data = named(mixed(Some("val"), None));
    let held = HELD.map(|row| {
        let kept = (0..row).filter(|row| !TEST.contains(row)).count();
        format!("leaf {kept}")
    });
    let options = json!({"coverages": [0.5], "multi_target_policy": "marginal", "small_sample_policy": "error"});
    let budget = N4aMemoryBudget::host_allocator;
    for (steps, overlap) in [(one, "none"), (json!([ridge()]), "2 of 2")] {
        let model = run(steps, &data).unwrap();
        let archive = crate::n4a_owner_native::recipe_archive(&model, Default::default()).unwrap();
        let asked = json!({"dataset": data, "selector": {"partition": "val"}, "options": options});
        let made = crate::pipeline_uncertainty::calibrate(
            ModelAt::from(&*model),
            &request(asked),
            None,
            &library(),
            "calibration",
            budget(),
        );
        let told = made.unwrap()["training_overlap"].to_string();
        assert!(told.contains(overlap), "{told}");
        // The file of the model does not name the samples of its training.
        let rows = ConformalRows {
            sample_ids: held.to_vec(),
            predictions: vec![vec![0.0]; 2],
            truth: Some(vec![nirs4all_io_core::dataset::Column::of_numbers(vec![
                1.0;
                2
            ])]),
            ..Default::default()
        };
        let options: ConformalOptions = serde_json::from_value(options.clone()).unwrap();
        let (made, _, file) = calibrate_container(&archive, &rows, &options).unwrap();
        assert_eq!(made.training_overlap, "not checked");
        // The caller knows the samples of its calibration, and the file does not name them.
        assert_eq!(made.sample_ids, held);
        let file = String::from_utf8(file).unwrap();
        assert!(!file.contains(&held[0]), "{file}");
    }
}

/// The same rows, that nobody named.
fn unnamed(mut data: Value) -> Value {
    data["numbered_rows"] = json!(true);
    data
}

/// The scans of a leaf have its name and none of their own. The model keeps this name, and new rows
/// with other names need no unit.
#[test]
fn the_samples_of_scans_are_compared_with_those_of_the_training() {
    use crate::conformal_rows::{ConformalRows, PredictionCalibration};
    use crate::pipeline_uncertainty::{calibrate, ModelAt};
    if !crate::methods::test_runtime::available() {
        return;
    }
    let scans = |first: usize| {
        let mut data = unnamed(no_labels(data()));
        let leaves = (0..12).map(|row| format!("leaf {}", first + row / 2));
        let leaves = json!(leaves.collect::<Vec<_>>());
        data["origin_ids"] = leaves.clone();
        data["dataset"]["metadata"] = json!({"leaf": leaves});
        data["dataset"]["y"]["values"][0] = json!(first as f64 + 0.5);
        data
    };
    let model = crate::test_results::run(
        &json!({"dataset": scans(0), "pipeline": [ridge()], "repetition": "leaf"}),
        "spectra",
        &library(),
        "scans",
    )
    .unwrap();
    let budget = crate::n4a::N4aMemoryBudget::host_allocator();
    let calibrated = |first: usize| {
        let asked = request(json!({"dataset": scans(first), "repetition": "leaf",
            "options": {"coverages": [0.5]}}));
        let model = ModelAt::from(&*model);
        calibrate(model, &asked, None, &library(), "scans", budget).unwrap()
    };
    let overlap = |first| {
        let made = calibrated(first);
        (made["guarantee"].clone(), made["training_overlap"].clone())
    };
    assert_eq!(overlap(100), (json!("active"), json!("none")));
    let (guarantee, told) = overlap(4);
    assert_eq!(guarantee, "invalidated");
    assert!(told.as_str().unwrap().starts_with("2 of 6"), "{told}");
    let made = PredictionCalibration::from_value(calibrated(100)).unwrap();
    let apply = |name: &str| {
        let rows = json!({"sample_ids": [name], "predictions": [[1.0]]});
        made.apply(&serde_json::from_value::<ConformalRows>(rows).unwrap())
    };
    assert!(apply("new leaf").is_ok());
    let refused = apply("leaf 101").unwrap_err();
    assert!(refused.contains("were used to calibrate"), "{refused}");
}

/// Rows that nobody named have numbers, as `s03`, that another dataset has too. The same text is one
/// sample everywhere when the user wrote it.
#[test]
fn the_numbers_of_rows_without_names_are_compared_in_one_dataset() {
    use crate::conformal_rows::{calibrate_container, ConformalRequest, PredictionCalibration};
    use crate::n4a_owner_native::predict_rows;
    use crate::pipeline_robustness::robustness;
    use crate::pipeline_uncertainty::{calibrate, Model, ModelAt, ModelCalibration};
    if !crate::methods::test_runtime::available() {
        return;
    }
    let budget = crate::n4a::N4aMemoryBudget::host_allocator;
    let mut other = data();
    other["dataset"]["y"]["values"][0] = json!(0.5);
    let numbers = run(json!([ridge()]), &unnamed(data())).unwrap();
    let written = run(json!([ridge()]), &data()).unwrap();
    let names = run(json!([ridge()]), &named(data())).unwrap();
    let part =
        json!({"selector": {"sample": data()["dataset"]["sample_ids"].as_array().unwrap()[..3]}});
    let same = json!({});
    for (model, rows, more, overlap, trained) in [
        (&numbers, unnamed(data()), &same, "12 of 12", json!(12)),
        (
            &numbers,
            unnamed(other.clone()),
            &same,
            "not checked",
            Value::Null,
        ),
        (&numbers, unnamed(data()), &part, "3 of 3", json!(3)),
        (
            &numbers,
            unnamed(other.clone()),
            &part,
            "not checked",
            Value::Null,
        ),
        (&numbers, other.clone(), &same, "not checked", Value::Null),
        (&written, other.clone(), &same, "12 of 12", json!(12)),
        (&written, other.clone(), &part, "3 of 3", json!(3)),
        (
            &written,
            unnamed(other.clone()),
            &same,
            "not checked",
            Value::Null,
        ),
        (
            &numbers,
            named(other.clone()),
            &same,
            "not checked",
            Value::Null,
        ),
        (&names, named(other.clone()), &same, "12 of 12", json!(12)),
        (&names, other.clone(), &same, "none", json!(0)),
    ] {
        let asked_rows = rows.clone();
        let mut asked = json!({"dataset": rows});
        for (key, value) in more.as_object().unwrap() {
            asked[key] = value.clone();
        }
        let mut audit = asked.clone();
        asked["options"] = json!({"coverages": [0.5], "multi_target_policy": "marginal", "small_sample_policy": "error"});
        let asked = request(asked);
        let at = ModelAt::from(&**model);
        let made = calibrate(at, &asked, None, &library(), "calibration", budget());
        let told = made.unwrap()["training_overlap"].to_string();
        assert!(told.contains(overlap), "{told}");
        let read = ModelCalibration::read(&asked).unwrap();
        let mut opened = Model::run(Trained::clone(model), &library(), "file").unwrap();
        let (seen, options) = read.calibrate(&mut opened, "file").unwrap();
        let archive = crate::n4a_owner_native::recipe_archive(model, Default::default()).unwrap();
        let (made, ..) = calibrate_container(&archive, &seen, &options).unwrap();
        assert!(
            made.training_overlap.contains(overlap),
            "{}",
            made.training_overlap
        );
        // The numbers of a calibration are those of its dataset, and a name is one sample in all.
        let stored = PredictionCalibration::from_value(json!(made)).unwrap();
        let mut apply = |rows: &Value| {
            let asked = request(json!({"dataset": rows, "calibration": null}));
            let asked = ModelCalibration::read(&asked).unwrap();
            asked.apply(&mut opened, &stored, "apply")
        };
        let mut third = asked_rows.clone();
        third["dataset"]["y"]["values"][0] = json!(0.25);
        assert!(apply(&asked_rows)
            .unwrap_err()
            .contains("were used to calibrate"));
        assert_eq!(apply(&third).is_err(), third.get("numbered_rows").is_none());
        // The answer of a prediction tells its rows apart too, of the run and of its file.
        for rows in [&asked_rows, &third, &unnamed(third.clone())] {
            let new = request(json!({"dataset": rows}));
            let of_file = predict_rows(&archive, &new, &library(), "run:file").unwrap();
            let of_run = crate::pipeline_workflow::predict(model, &new, &library(), "run").unwrap();
            for answer in [of_file, of_run] {
                let block = &answer["outputs"][0]["predictions"][0];
                let predicted = json!({"sample_ids": block["sample_ids"], "predictions": block["values"],
                    "row_identity": answer["row_identity"]});
                let asked = json!({"rows": predicted, "calibration": made}).to_string();
                let reused = ConformalRequest::read("apply_calibration", &asked)
                    .unwrap()
                    .answer()
                    .is_err();
                assert_eq!(reused, apply(rows).is_err());
            }
        }
        audit["scenarios"] = json!([{"kind": "spectral_offset", "severity": 0.1}]);
        let refit = {
            let mut refit = audit.clone();
            refit["mode"] = json!("structural_refit");
            refit["training"] = refit["dataset"].clone();
            refit
        };
        // A refit learns the rows that it reads.
        let every = json!(if more == &part { 3 } else { 12 });
        for (asked, after) in [(audit, &trained), (refit, &every)] {
            let (at, asked) = (ModelAt::from(&**model), request(asked));
            let report = robustness(at, &asked, &library(), "report", budget()).unwrap();
            assert_eq!(report["reference"]["trained_samples"], trained);
            assert_eq!(report["scenarios"][0]["trained_samples"], *after);
        }
    }
    // A list of samples says nothing of rows that have no name. An empty one says that none trained.
    for (ids, overlap) in [(json!(["another"]), "not checked"), (json!([]), "none")] {
        let options =
            json!({"coverages": [0.5], "multi_target_policy": "marginal", "training_ids": ids});
        let asked = request(json!({"dataset": unnamed(other.clone()), "options": options}));
        let at = ModelAt::from(&*numbers);
        let made = calibrate(at, &asked, None, &library(), "calibration", budget()).unwrap();
        assert_eq!(made["training_overlap"], overlap);
    }
}

/// A source can have series of different lengths and fewer samples than the dataset.
#[test]
fn the_rows_left_out_leave_every_field_of_the_dataset() {
    use crate::pipeline_workflow::dsl_rows::{read_validation, tests as made};
    use dag_ml_core::Matrix;
    use dag_ml_data_crate::NONE;
    use nirs4all_io_core::dataset::{self as io, Axis, Places, Representation, Source, Values};

    let column = |cells: &[&str]| io::Column::Text(made::codes(cells));
    let mut data = made::rows(&["a", "b", "c", "d"], &["train", "val", "test", "val"]);
    data.target = made::target(vec![io::Column::of_numbers(vec![1.0, 2.0, 3.0, 4.0])]);
    let site = column(&["A", "B", "C", "D"]);
    data.metadata.insert("site".into(), site);
    let table = Matrix::new(vec![5.0, 6.0, 7.0, 8.0], 2).unwrap();
    let table = Source {
        places: Places::At([NONE, 1, 0, NONE].into()),
        ..Source::new(
            "table",
            Representation::NumericTable,
            Values::Numbers(table.into()),
            [Axis::new("feature", 2)],
        )
    };
    let points = Matrix::new(vec![1.0, 2.0, 3.0, 4.0, 5.0], 5).unwrap();
    let series = io::Series {
        points: points.into(),
        offsets: [0, 2, 3, 5].into(),
        times: Some(vec![0.0, 1.0, 0.0, 0.0, 1.0].into()),
    };
    let series = Source {
        places: Places::At([0, 1, NONE, 2].into()),
        ..Source::new(
            "series",
            Representation::Series,
            Values::Series(series),
            [Axis::new("time", 0), Axis::new("variable", 1)],
        )
    };
    data.sources = vec![table, series];
    let data = data.check().unwrap();

    let needs = DslHostNeeds {
        splits: true,
        ..DslHostNeeds::default()
    };
    let mut warnings = Vec::new();
    let found = read_validation(&needs, &data, &mut None, &mut None, &mut warnings).unwrap();
    let names = found.rows.names.iter().map(|name| name.as_str());
    assert_eq!(names.collect::<Vec<_>>(), ["a", "c"]);
    assert_eq!(
        [found.rows.partition(0), found.rows.partition(1)],
        ["train", "test"]
    );
    let target = &found.target.as_ref().unwrap().columns[0];
    assert_eq!(*target, io::Column::of_numbers(vec![1.0, 3.0]));
    assert_eq!(found.metadata["site"], column(&["A", "C"]));
    let [table, series] = &found.sources[..] else {
        panic!("two sources");
    };
    assert_eq!(table.absent_rows(), [0]);
    assert_eq!(
        table.matrix(&[0, 1]).unwrap().values(),
        [0.0, 0.0, 5.0, 6.0]
    );
    assert_eq!(series.absent_rows(), [1]);
    let series = series.series().unwrap();
    assert_eq!(series.offsets, [0, 2, 2]);
    assert_eq!(series.values.values(), [1.0, 2.0]);
    assert_eq!(series.times.unwrap().to_vec(), [0.0, 1.0]);
    assert_eq!(warnings, [HELD_ROWS]);
}

/// The first splitter reads the scaled spectra, and the second one the rows that it leaves.
#[test]
fn the_first_of_two_splitters_chooses_the_test_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let first = json!({"split": {"class": "n4m:splitters.kennard_stone",
        "params": {"test_size": 0.25}}});
    let with_first = |place: usize| {
        let mut steps = split_ridge();
        steps.as_array_mut().unwrap().insert(place, first.clone());
        steps
    };
    let every = (0..12).map(|row| (row, "train")).collect::<Vec<_>>();
    // One large column decides, unless the scaler comes first.
    let dataset = |rows: &[(usize, &str)]| {
        let mut data = dataset(rows);
        let x = data["dataset"]["sources"][0]["array"]["values"].as_array_mut();
        for row in x.unwrap() {
            row[0] = json!(100.0 * row[0].as_f64().unwrap());
        }
        data
    };
    let mut chosen = Vec::new();
    for (place, before) in [(1, json!([{"class": SCALE}])), (0, json!([]))] {
        let mut alone = before;
        alone.as_array_mut().unwrap().push(first.clone());
        alone.as_array_mut().unwrap().push(ridge());
        let held = oof(&run(alone, &dataset(&every)).unwrap()).remove(0);
        let held = held.into_keys().collect::<BTreeSet<_>>();
        assert_eq!(held.len(), 3);
        let rows = every
            .iter()
            .map(|(row, _)| match held.contains(&name(*row)) {
                true => (*row, "test"),
                false => (*row, "train"),
            });
        let expected = dataset(&rows.collect::<Vec<_>>());
        let preview = json!({"chart":"folds", "dataset":dataset(&every), "options":{"pipeline":with_first(place)}});
        let chart = chart(preview, None);
        let found = run(with_first(place), &dataset(&every)).unwrap();
        assert_eq!(chart.folds, shown_folds(&found));
        let test = chart.panels[0].series.last().unwrap();
        assert_eq!(test.names.iter().cloned().collect::<BTreeSet<_>>(), held);
        same(&found, &run(split_ridge(), &expected).unwrap());
        assert!(learned(&found).is_disjoint(&held));
        assert!(oof(&found)
            .iter()
            .all(|rows| rows.keys().all(|id| !held.contains(id))));
        let told = found.store().run.notices.join("\n");
        assert!(
            told.contains("3 of the 12 training rows are the test rows"),
            "{told}"
        );
        // The file keeps the whole recipe.
        let dsl = &found.config["pipeline"]["dsl"];
        assert_eq!(dsl.as_array().unwrap().len(), 4, "{dsl}");
        chosen.push(held);
    }
    assert_ne!(chosen[0], chosen[1]);

    // A dataset with test rows needs no other ones.
    let given = mixed(None, Some("test"));
    let found = run(with_first(1), &given).unwrap();
    same(&found, &run(split_ridge(), &given).unwrap());
    assert!(warnings(&found)[0].contains("the dataset has its own"));

    let folds = json!({"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}}});
    for (dsl, reason) in [
        (json!([folds, first, ridge()]), "this one makes 3 folds"),
        (
            json!([first, ridge(), folds, ridge()]),
            "write both before the models",
        ),
        (json!([first, first, folds, ridge()]), "no third one"),
    ] {
        let error = run(dsl, &dataset(&every)).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}

/// The rows are the test rows of one model, and choose between two.
#[test]
fn the_only_fold_of_a_file_measures_one_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let one = json!({"model": {"class": RIDGE, "params": {"alpha": 0.25}}});
    let split = json!({"split": {"folds": [{"train": [0, 1, 2, 3, 4, 5, 6], "val": [8, 9, 10]}]}});
    let every = (0..12).map(|row| (row, "train")).collect::<Vec<_>>();
    let parts = (0..11).filter(|row| *row != 7);
    let parts = parts.map(|row| (row, if row < 7 { "train" } else { "test" }));
    let expected = dataset(&parts.collect::<Vec<_>>());
    let found = run(json!([split, one]), &dataset(&every)).unwrap();
    same(&found, &run(json!([one]), &expected).unwrap());
    assert_eq!(learned(&found), names(&[0, 1, 2, 3, 4, 5, 6]));

    // Without a final model, they validate the only fit.
    let kept = json!({"pipeline": {
        "schema": "dag-ml.pipeline-dsl.v1", "dsl": [split, one], "refit": false,
    }});
    let kept = run_with(Value::Null, &dataset(&every), kept).unwrap();
    let choice = run(json!([split, ridge()]), &dataset(&every)).unwrap();
    for rows in [oof(&kept), oof(&choice)].concat() {
        assert_eq!(BTreeSet::from_iter(rows.into_keys()), names(&[8, 9, 10]));
    }
}

/// The results count the rows of the dataset, and rows without a group stay together.
#[test]
fn the_results_number_the_rows_and_empty_groups_make_a_block() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = mixed(None, Some("test"));
    let count = TRAIN.len() + TEST.len();
    let mut groups = vec![json!(""); count];
    for (row, group) in groups.iter_mut().enumerate().skip(2) {
        *group = json!(format!("g{}", row / 2));
    }
    data["dataset"]["groups"] = json!({"dtype": "<U2", "shape": [count], "values": groups});
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": split_ridge()});
    let record = json!({"dataset": data, "pipeline": recipe});
    let found = crate::test_results::run(&record, "", &library(), "numbered-test").unwrap();
    let told = warnings(&found);
    let told = told
        .iter()
        .filter(|text| text.contains("have no label in 'groups'"));
    assert_eq!(told.count(), 1);
    let names = data["dataset"]["sample_ids"].as_array().unwrap();
    let lines = found.lines(json!({}));
    assert!(!lines.is_empty());
    for line in lines {
        let rows: Vec<usize> = serde_json::from_value(line["places"].clone()).unwrap();
        let named = rows.iter().map(|row| names[*row].clone());
        assert_eq!(line["sample_ids"], named.collect::<Value>());
    }
}

#[test]
fn names_given_after_a_matrix_prediction_are_names() {
    use crate::conformal_rows::{ConformalRequest, RowIdentity};
    let names = json!(["predict:1", "predict:2", "predict:3"]);
    let mut rows = json!({"sample_ids": names, "predictions": [[1.], [2.], [3.]], "truth": [[1.], [2.], [3.]]});
    let request = json!({"rows": rows, "options": {"coverages": [0.5]}});
    let calibration = ConformalRequest::read("calibrate_predictions", &request.to_string())
        .unwrap()
        .answer()
        .unwrap();
    rows["row_identity"] = json!(RowIdentity::of_new_rows(&crate::test_fixture::request(
        json!({"x": [[0], [0], [0]]})
    )));
    let mut request = json!({"rows": rows, "calibration": calibration});
    ConformalRequest::read("apply_calibration", &request.to_string())
        .unwrap()
        .answer()
        .unwrap();
    request["given_ids"] = names;
    let error = ConformalRequest::read("apply_calibration", &request.to_string())
        .unwrap()
        .answer()
        .unwrap_err();
    assert!(
        error.contains("3 samples or units were used to calibrate"),
        "{error}"
    );
    request["given_ids"] = json!(["a", "b", "c"]);
    let answer = ConformalRequest::read("apply_calibration", &request.to_string())
        .unwrap()
        .answer()
        .unwrap();
    assert_eq!(answer["sample_ids"], request["given_ids"]);
    assert_eq!(answer["row_identity"]["numbered_rows"], json!([]));
    request["rows"]["row_identity"] = answer["row_identity"].clone();
    assert!(
        ConformalRequest::read("apply_calibration", &request.to_string())
            .unwrap()
            .answer()
            .unwrap_err()
            .contains("sample_ids must match")
    );
}

#[test]
fn calibrated_intervals_keep_the_prediction_columns() {
    use crate::conformal_rows::ConformalRequest;
    let request = json!({
        "rows": {"sample_ids": ["c", "d"], "predictions": [[1.], [2.]], "truth": [[2.], [3.]],
            "groups": {"site": ["north", "south"]}},
        "options": {"coverages": [0.5, 0.9], "small_sample_policy": "unbounded"}
    });
    let calibration = ConformalRequest::read("calibrate_predictions", &request.to_string())
        .unwrap()
        .answer()
        .unwrap();
    let mut request = json!({"view": "intervals", "calibration": calibration, "given_ids": ["a", "b"],
        "rows": {"predictions": [[2.], [4.]], "groups": {"site": ["south", "north"]}}});
    let found = ConformalRequest::read("apply_calibration", &request.to_string())
        .unwrap()
        .answer()
        .unwrap();
    assert_eq!(found["sample_ids"], json!(["a", "b"]));
    assert_eq!(found["intervals"][0]["lower"], json!([1., 3.]));
    assert_eq!(found["intervals"][1]["lower"][0], "-Infinity");
    assert_eq!(found["intervals"][1]["upper"][1], "Infinity");
    request["view"] = json!("metrics");
    request["rows"]["sample_ids"] = request["given_ids"].take();
    request["rows"]["truth"] = json!([[2.], [10.]]);
    request["rows"].as_object_mut().unwrap().remove("groups");
    request["calibration_columns"] = found["calibration_columns"].clone();
    let metrics = ConformalRequest::read("apply_calibration", &request.to_string())
        .unwrap()
        .answer()
        .unwrap();
    assert_eq!(metrics["results"][0]["unit_coverage"], 0.5);
    assert_eq!(metrics["results"][1]["unit_coverage"], 1.0);
    assert!(metrics["results"][0].get("cells").is_none());
}

/// The folds of a run under the names of its results.
pub(super) fn shown_folds(model: &Trained) -> Value {
    let folds = outcome(model).effective_plan.fold_set.as_ref();
    let mut folds = json!(folds.unwrap().folds);
    for (at, fold) in folds.as_array_mut().unwrap().iter_mut().enumerate() {
        fold["fold_id"] = json!(format!("fold{at}"));
    }
    folds
}

#[test]
fn fold_chart_previews_the_split_on_scaled_spectra() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = with_folds(mixed(Some("val"), Some("test")));
    let known = (0..12).map(|row| row != TEST[0]).collect::<Vec<_>>();
    data["dataset"]["target_mask"] = json!({"dtype":"bool","shape":[12],"values":known});
    data["dataset"]["y"]["values"][TEST[0]] = Value::Null;
    let asked = json!({"chart": "folds", "dataset": data, "options": {"pipeline": split_ridge()}});
    let _runtime = crate::methods::configure_methods_runtime_for_source(&library()).unwrap();
    let chart = crate::charts::chart_json(&request(asked), "description").unwrap();
    let chart: Value = serde_json::from_slice(&chart).unwrap();
    let trained = run(split_ridge(), &data).unwrap();
    assert_eq!(chart["folds"], shown_folds(&trained));
    assert_eq!(chart["panels"][0]["x"]["categories"][6], "Test (2)");
}

/// The rows after the last step of a recipe without a model.
fn last_block(run: &TrainedRun) -> &Value {
    run.rows.as_ref().unwrap()
}

#[test]
fn transformations_show_held_rows_and_bands_after_fitting_on_train() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = mixed(Some("val"), Some("test"));
    let bands = json!([1100., 1200., 1300., 1400., 1500., 1600., 1700.]);
    let source = &mut data["dataset"]["sources"][0];
    source["axis_coordinates"]["wavelength"] = bands.clone();
    source["axis_units"]["wavelength"] = json!("nm");
    let steps = json!([{"class": SCALE}, "chart_2d"]);
    let made = run_with(steps, &data, json!({"charts": true})).unwrap();
    let only = &made.0.runs[0];
    let notices = &made.store().run.notices;
    assert_eq!(only.charts[0]["keyword"], "chart_2d", "{notices:?}");
    assert!(only.models.is_empty() && made.store().models.is_empty());
    let block = last_block(only);
    assert_eq!(block["sample_ids"].as_array().unwrap().len(), TRAIN.len());
    let held = &block["held_out"];
    let ids: BTreeSet<String> = serde_json::from_value(held["sample_ids"].clone()).unwrap();
    assert_eq!(ids, names(&[1, 4, 7, 10]));
    let values = &data["dataset"]["sources"][0]["array"]["values"];
    let x = |row: usize| values[row][0].as_f64().unwrap();
    let mean = TRAIN.map(x).iter().sum::<f64>() / TRAIN.len() as f64;
    let variance = TRAIN.map(|i| (x(i) - mean).powi(2)).iter().sum::<f64>() / TRAIN.len() as f64;
    for (i, id) in held["sample_ids"].as_array().unwrap().iter().enumerate() {
        let row = (0..12).find(|row| *id == name(*row)).unwrap();
        let value = held["values"][i][0].as_f64().unwrap();
        assert!((value - (x(row) - mean) / variance.sqrt()).abs() < 1e-10);
    }
    assert_eq!(block["coordinates"], bands);
    assert_eq!(block["unit"], "nm");
    data["dataset"]["y"] = Value::Null;
    data["dataset"]["partitions"]["values"][1] = json!("predict");
    let other = run(json!([{"class": SCALE}]), &data).unwrap();
    assert_eq!(last_block(&other.0.runs[0]), block);
}

#[test]
fn fold_chart_previews_repeated_and_grouped_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let item = super::repetitions::declared_scans();
    let split = json!({"split":"kfold", "n_splits":3, "shuffle":true, "n_repeats":2});
    let pipeline = json!([split, {"model":{"class":RIDGE}}]);
    let mut preview = item.clone();
    preview["chart"] = json!("folds");
    preview["options"] = json!({"pipeline": pipeline, "random_state": 7});
    let chart = chart(preview, None);
    let mut request = item;
    request["pipeline"] = pipeline;
    request["random_state"] = json!(7);
    let trained = crate::test_results::run(&request, "", &library(), "compare").unwrap();
    assert_eq!(chart.folds, shown_folds(&trained));
    assert_eq!(chart.folds.as_array().unwrap().len(), 6);
}

#[test]
fn fold_chart_previews_fixed_native_steps() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = mixed(None, Some("test"));
    let pipeline = json!([{"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}}},
                          {"model": {"class": RIDGE}}]);
    let preview = json!({"chart":"folds", "dataset":data, "options":{"pipeline":pipeline}});
    let chart = chart(preview, None);
    let trained = run(pipeline, &data).unwrap();
    assert_eq!(chart.folds, shown_folds(&trained));
}

/// A classifier without probabilities names the classes that it learned.
#[test]
fn the_classes_of_an_answer_come_from_the_training_without_probabilities() {
    let replay = json!({"outputs": []});
    let names = |numbers| crate::pipeline_workflow::class_names(&replay, &[], &[vec![]], numbers);
    let learned = json!([[0.0, 1.0, 2.5]]);
    assert_eq!(
        names(Some(&learned)).unwrap()["class_labels"],
        json!([0, 1, 2.5])
    );
    assert!(names(None).unwrap().is_empty());
}
