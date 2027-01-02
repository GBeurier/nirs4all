//! What a file holds, part by part, and that a default file says nothing of its samples.
use dag_ml_results::store::{Column, FitState, Fold, Kept, Labels, ModelRole};

use super::*;
use crate::native_workspace::runs::tests as runs;
use crate::open_model::{OpenModel, Retrained};
use crate::open_results::OpenResults;
use crate::run_output::RunOutput;
use crate::test_fixture::{dataset as typed, request};

const SCALE: &str = "n4m:preprocessing.scaling.standard_scale";
const SNV: &str = "n4m:preprocessing.scatter.snv";
const PLS: &str = "n4m:models.pls.pls_regression";
const LDA: &str = "n4m:models.classification.pls_lda";

fn chosen(contents: Value) -> Contents {
    Contents::try_from(contents.clone()).unwrap_or_else(|error| panic!("{contents}: {error}"))
}

fn opened(bytes: Vec<u8>) -> OwnedN4a {
    open_owned_n4a_bytes(bytes.into(), N4aMemoryBudget::default()).unwrap()
}

/// Where `bytes` has one of the texts or of the numbers, as a text or as the eight bytes of a
/// `float64`. Nothing is compressed in a `.n4a`.
fn found(bytes: &[u8], texts: &[String], numbers: &[f64]) -> Vec<String> {
    let has = |wanted: &[u8]| bytes.windows(wanted.len()).any(|window| window == wanted);
    let texts = texts.iter().filter(|text| has(text.as_bytes())).cloned();
    let numbers = numbers
        .iter()
        .filter(|number| has(&number.to_le_bytes()) || has(json!(number).to_string().as_bytes()));
    texts.chain(numbers.map(f64::to_string)).collect()
}

/// A run whose samples have names of their own, in the recipe and in the folds too.
fn results_of_leaves() -> RunStore {
    let mut run = runs::store("run:one", "corn", 3, &[0.1, 0.5]);
    run.samples.names = (0..4).map(|row| format!("leaf-{row}")).collect();
    run.samples.group = Some(Labels {
        values: ["parcel-a", "parcel-b"].map(String::from).into(),
        codes: vec![0, 0, 1, 1].into(),
    });
    let grower = Column::Text(Labels {
        values: ["grower-x", "grower-y"].map(String::from).into(),
        codes: vec![0, 1, 0, 1].into(),
    });
    run.samples.metadata = vec![("grower".into(), grower)];
    run.folds = vec![Fold {
        name: "leaf-3".into(),
        learned: vec![0, 1, 2].into(),
        predicted: vec![3].into(),
        ..Fold::default()
    }];
    run.run.recipe = json!({"dsl": [{"exclude": ["leaf-2"]}]});
    run.run.warnings = vec!["leaf-1 is far from the others".into()];
    run.models[0].params = BTreeMap::from([("without".into(), json!(["leaf-0", 3]))]);
    run
}

fn of_leaves(contents: Value, extras: Extras) -> Result<Arc<OwnedN4a>, String> {
    let model = opened(runs::archive("a fitted model"));
    let made = archive(&model, "run-one-0", &chosen(contents), &extras);
    made.map(Arc::new)
}

fn with_results(contents: Value) -> Result<Arc<OwnedN4a>, String> {
    let run = results_of_leaves();
    let extras = Extras {
        store: Some(&run),
        ..Extras::default()
    };
    of_leaves(contents, extras)
}

#[test]
fn results_without_their_samples_name_none_of_them() {
    let texts = ["leaf-", "parcel-", "grower"].map(String::from);
    let file = with_results(json!("model")).unwrap();
    assert_eq!(found(file.archive_bytes(), &texts, &[]), [""; 0]);
    let run = results(&file).unwrap().unwrap();
    assert_eq!(run.folds[0].name, "fold0");
    assert_eq!(run.models[0].params["without"], json!([null, 3]));
    assert!(!run.scores.is_empty() && run.selection.is_some());

    // The user who asks for the names gets the run as it is.
    let file = with_results(json!("results")).unwrap();
    let run = results(&file).unwrap().unwrap();
    assert_eq!(run.samples.names, results_of_leaves().samples.names);
    assert_eq!(run.folds[0].name, "leaf-3");
    assert_eq!(run.run.recipe, results_of_leaves().run.recipe);
}

/// The model of `results_of_leaves` with two folds. The first one predicted a row, and the other
/// failed with a message that names a batch of the laboratory.
fn results_with_a_failed_fold() -> RunStore {
    let mut run = results_of_leaves();
    let fold = |name: &str, learned: [u32; 2], predicted: [u32; 2]| Fold {
        name: name.into(),
        learned: learned.to_vec().into(),
        predicted: predicted.to_vec().into(),
        ..Fold::default()
    };
    run.folds = vec![
        fold("LOT-42", [0, 1], [2, 3]),
        fold("LOT-43", [2, 3], [0, 1]),
    ];
    let fit = run.fits[0].clone();
    let of_fold = |fold, state| dag_ml_results::store::Fit {
        fold: Some(fold),
        state,
        ..fit.clone()
    };
    run.fits.retain(|fit| fit.fold.is_none());
    run.fits.extend([
        of_fold(0, FitState::Completed),
        of_fold(1, FitState::Failed("LOT-43/leaf-1 measures 12.875".into())),
    ]);
    run.evaluations.retain(|one| one.partition != Partition::Cv);
    let one = dag_ml_results::store::Evaluation {
        predictor: dag_ml_results::store::Predictor::Fold(0),
        partition: Partition::Cv,
        rows: vec![2, 3].into(),
        predicted: Kept::Here(Arc::new(dag_ml_results::store::Predicted {
            values: dag_ml_core::Matrix::new(vec![1.0, 2.0], 2).unwrap(),
            ..Default::default()
        })),
        ..run.evaluations[0].clone()
    };
    run.evaluations.insert(0, one);
    run.scores.clear();
    run.seal();
    run
}

#[test]
fn the_reason_of_a_missing_score_names_no_fold_and_repeats_no_message() {
    let run = results_with_a_failed_fold();
    let reasons = |run: &RunStore| -> Vec<String> {
        let scores = run.scores.iter();
        let found = scores.filter_map(|score| score.value.as_ref().err());
        found.map(|reason| reason.0.clone()).collect()
    };
    let told = reasons(&run);
    assert!(
        told.iter()
            .any(|text| text == "the fold `LOT-43` failed: LOT-43/leaf-1 measures 12.875"),
        "{told:?}"
    );
    let model = opened(runs::archive("a fitted model"));
    let extras = Extras {
        store: Some(&run),
        ..Extras::default()
    };
    let file = archive(&model, "run-one-0", &chosen(json!("model")), &extras);
    let file = Arc::new(file.unwrap());
    let texts = ["LOT-", "leaf-", "12.875"].map(String::from);
    assert_eq!(found(file.archive_bytes(), &texts, &[]), [""; 0]);
    let told = reasons(&results(&file).unwrap().unwrap());
    let hidden = "the fold `fold1` failed: this text was left out of the file";
    assert!(told.iter().any(|text| text.starts_with(hidden)), "{told:?}");
}

/// Two samples of two scans. The first model is wrong by -1 and +1 on the scans of each sample,
/// and the others by their error on every scan. `joined` says that the run scores the samples.
fn results_of_scans(joined: bool, errors: &[f64]) -> RunStore {
    let mut run = runs::store("run:one", "corn", 3, errors);
    run.samples.sample = Some(Labels {
        values: ["leaf-a", "leaf-b"].map(String::from).into(),
        codes: vec![0, 0, 1, 1].into(),
    });
    run.run.joins_scans = joined.then(|| dag_ml_results::store::ScanRule {
        by: "leaf".into(),
        ..Default::default()
    });
    let measured = run.samples.measured.to_rows().concat();
    let predicted = measured.iter().zip([-1.0, 1.0, -1.0, 1.0]);
    let predicted = predicted.map(|(value, error)| value + error).collect();
    run.evaluations[0].predicted = Kept::Here(Arc::new(dag_ml_results::store::Predicted {
        values: dag_ml_core::Matrix::new(predicted, 4).unwrap(),
        ..Default::default()
    }));
    if let Some(other) = run.evaluations.get_mut(1) {
        // The second model predicts the scans of the first sample alone.
        other.rows = vec![0, 1].into();
        let values = measured[..2].iter().map(|value| value + errors[1]);
        other.predicted = Kept::Here(Arc::new(dag_ml_results::store::Predicted {
            values: dag_ml_core::Matrix::new(values.collect(), 2).unwrap(),
            ..Default::default()
        }));
    }
    run.seal();
    run
}

#[test]
fn a_file_without_its_samples_gives_its_stored_scores_and_refuses_the_others() {
    let model = opened(runs::archive("a fitted model"));
    let file = |joined, errors: &[f64], contents| {
        let run = results_of_scans(joined, errors);
        let extras = Extras {
            store: Some(&run),
            ..Extras::default()
        };
        let file = archive(&model, "run-one-0", &chosen(contents), &extras).unwrap();
        let store = results(&Arc::new(file)).unwrap().unwrap();
        crate::ask::Results {
            stores: vec![Arc::new(store)],
            ..Default::default()
        }
    };
    let asked = |results: &crate::ask::Results, unit: Option<&str>, what: Value| {
        let mut select = vec![];
        if let Some(unit) = unit {
            select.push(json!({"op": "score_on", "unit": unit}));
        }
        let question = json!({"select": select, "ask": what}).to_string();
        let answer = crate::ask::ask_json(results, &question)?;
        Ok::<_, String>(format!("{} {:?}", json!(answer.record), answer.tables))
    };
    let score = json!({"what": "score", "score": "test.rmse"});

    // By sample the two errors of the first model cancel: 0. By scan its error is 1.
    let whole = file(true, &[0.0], json!("results"));
    let alone = file(true, &[0.0], json!("model"));
    for results in [&whole, &alone] {
        for (unit, expected) in [(None, 0.0), (Some("sample"), 0.0), (Some("scan"), 1.0)] {
            let found = asked(results, unit, score.clone()).unwrap();
            assert!(found.contains(&format!("{expected:?}")), "{found}");
        }
        let all = asked(results, None, json!({"what": "scores"})).unwrap();
        assert!(
            all.contains("\"rmse\"") && all.contains("\"sample\""),
            "{all}"
        );
    }
    // A run that scores the scans has no score by sample: the file cannot make it.
    let scans = file(false, &[0.0], json!("model"));
    let found = asked(&scans, None, score.clone()).unwrap();
    assert!(found.contains("\"value\":1.0"), "{found}");
    let refused = asked(&scans, Some("sample"), score).unwrap();
    assert!(
        refused.contains("\"value\":null") && refused.contains("with the part `samples`"),
        "{refused}"
    );

    // On the 2 scans that both models predict their errors are 1 and 0.5. A file without the rows
    // has the same two scores, and cannot say that they are on other rows than their number.
    for (contents, told) in [
        ("results", "come from the 2 scans that all of them predict"),
        ("model", "the file does not say which ones"),
    ] {
        let results = file(true, &[0.0, 0.5], json!(contents));
        let question = json!({
            "select": [{"op": "top", "n": 2, "by": "test.rmse"}],
            "ask": {"what": "table"},
        });
        let answer = crate::ask::ask_json(&results, &question.to_string()).unwrap();
        let table = format!("{:?}", answer.tables);
        assert!(table.contains("Number([0.5, 1.0])"), "{table}");
        assert!(table.contains(told), "{table}");
    }
}

#[test]
fn each_part_of_the_results_comes_alone() {
    let all = [
        ("samples", Part::Samples),
        ("measured", Part::Measured),
        ("predictions", Part::Predictions),
        ("folds", Part::Folds),
    ];
    for (name, part) in all {
        let file = with_results(json!(["model", name])).unwrap();
        let run = results(&file).unwrap().unwrap();
        for (_, other) in all {
            assert_eq!(run.left_out(other), other.name() != part.name(), "{name}");
        }
        need(&file, name).unwrap();
        // Nobody asked for the scores and the choice of the model.
        assert!(run.scores.is_empty() && run.selection.is_none(), "{name}");
        let refused = need(&file, "scores").unwrap_err();
        assert!(
            refused.contains("does not hold the part `scores`"),
            "{refused}"
        );
    }
    for (name, scores, selection) in [("scores", true, false), ("selection", false, true)] {
        let file = with_results(json!(["model", name])).unwrap();
        let run = results(&file).unwrap().unwrap();
        assert_eq!(!run.scores.is_empty(), scores);
        assert_eq!(run.selection.is_some(), selection);
    }
}

#[test]
fn a_part_can_be_cut_in_pieces() {
    let file = with_results(json!({"model": true, "samples": ["name"]})).unwrap();
    let run = results(&file).unwrap().unwrap();
    assert_eq!(run.samples.names, results_of_leaves().samples.names);
    let texts = ["parcel-", "grower-"].map(String::from);
    assert_eq!(found(file.archive_bytes(), &texts, &[]), [""; 0]);
    assert_eq!(parts(&file).unwrap()["samples"], json!(["name"]));

    for (pieces, kept) in [(json!(["test"]), 2), (json!(["cv", "refit"]), 0)] {
        let file = with_results(json!({"model": true, "predictions": pieces})).unwrap();
        let run = results(&file).unwrap().unwrap();
        let read = run.evaluations.iter().filter(|one| match one.predicted {
            Kept::InFile(number) => run.source.as_ref().unwrap().read(number).is_ok(),
            _ => false,
        });
        assert_eq!(read.count(), kept, "{pieces}");
    }
    let refused = with_results(json!({"model": true, "samples": ["colour"]})).unwrap_err();
    assert!(
        refused.contains("colour") && refused.contains("grower"),
        "{refused}"
    );
}

#[test]
fn an_unknown_part_or_option_is_refused_with_the_known_ones() {
    for (contents, expected) in [
        (json!("everything"), "`model`, `results` or `all`"),
        (json!(["model", "spectra"]), "measured"),
        (
            json!({"model": true, "predictions": ["holdout"]}),
            "`validation`",
        ),
        (json!({"model": true, "scores": ["rmse"]}), "has no options"),
        (
            json!({"model": true, "charts": true, "data": 3}),
            "list of files",
        ),
        (json!(["charts"]), "needs the part `model`"),
        (json!(["scores", "refits"]), "add the part `model`"),
        (json!(3), "a list of parts"),
    ] {
        let refused = Contents::try_from(contents.clone()).unwrap_err();
        assert!(refused.contains(expected), "{contents}: {refused}");
    }
}

#[test]
fn a_part_that_the_source_does_not_have_says_how_to_get_it() {
    for (part, expected) in [
        ("calibration", "`calibrate`"),
        ("refits", "top_k"),
        ("searches", "searched no parameter"),
        ("data", "give the files of the dataset"),
        ("explanations", "give the files"),
        ("robustness", "give the files"),
        ("charts", "give the files"),
        ("files", "give the files"),
    ] {
        let refused = with_results(json!(["model", part])).unwrap_err();
        assert!(refused.contains(expected), "{part}: {refused}");
    }
    // A file alone has no results to give.
    let refused = of_leaves(json!("results"), Extras::default()).unwrap_err();
    assert!(refused.contains("folder of the run"), "{refused}");
    // A preset takes what there is.
    let file = of_leaves(json!("all"), Extras::default()).unwrap();
    let names = parts(&file).unwrap();
    assert_eq!(Vec::from_iter(names.keys()), ["model", "recipe"]);
}

#[test]
fn the_files_of_the_user_and_the_other_models_stay_in_the_next_file() {
    let given = |part: &str| Given {
        part: part.into(),
        name: format!("{part}.txt"),
        bytes: format!("the {part} of the user").into_bytes(),
    };
    let extras = Extras {
        store: None,
        refits: vec![("run-one-1".into(), runs::archive("another model"))],
        files: OF_USER.map(given).into(),
    };
    let first = of_leaves(json!("all"), extras).unwrap();
    let next = archive(
        &first,
        "run-one-0",
        &chosen(json!("all")),
        &Extras::default(),
    );
    let next = next.unwrap();
    for file in [&*first, &next] {
        let names = parts(file).unwrap();
        for part in OF_USER {
            let path = format!("{part}/{part}.txt");
            let bytes = file.member(&path).unwrap().bytes;
            assert_eq!(bytes, given(part).bytes);
            assert_eq!(names[part], json!([format!("{part}.txt")]));
        }
        assert_eq!(names["refits"], json!(["run-one-1.n4a"]));
        assert_eq!(
            refit(file, "run-one-1").unwrap(),
            runs::archive("another model")
        );
    }
    let alone = archive(&next, "run-one-0", &Contents::default(), &Extras::default()).unwrap();
    assert!(OF_USER.iter().all(|part| need(&alone, part).is_err()));
}

#[test]
fn a_file_can_hold_results_without_their_model() {
    let file = with_results(json!(["scores"])).unwrap();
    assert!(file.member("note.txt").is_none());
    let refused = need(&file, "model").unwrap_err();
    assert!(refused.contains("results alone"), "{refused}");
    let bytes = file.archive_bytes().to_vec();
    let opened = OpenResults::of_file(bytes, "scores.n4a").unwrap();
    assert!(!opened.results().stores[0].scores.is_empty());
    let refused = opened.model(None).err().unwrap();
    assert!(refused.contains("the part `model`"), "{refused}");
}

/// Twelve rows, whose names, groups, folds and metadata are found nowhere by chance. The site
/// chooses the model of a new row, so a file with a model for each site names the sites.
fn field() -> Value {
    let mut data = crate::test_fixture::dense_training_record();
    let each = |name: &str, count: usize| {
        let values = (0..12).map(|row| format!("{name}-{}", row % count));
        json!(values.collect::<Vec<_>>())
    };
    let names = each("leaf", 12);
    data["origin_ids"] = names.clone();
    data["fold_ids"] = each("valley", 3);
    let dataset = &mut data["dataset"];
    dataset["sample_ids"] = names.clone();
    dataset["sources"][0]["sample_ids"] = names;
    dataset["groups"] = json!({"dtype": "<U8", "shape": [12], "values": each("parcel", 3)});
    dataset["metadata"] = json!({"grower": each("grower", 4), "site": each("site", 2)});
    data
}

/// The texts and the numbers of [`field`] that a default file must not hold.
fn secrets(data: &Value, classes: bool) -> (Vec<String>, Vec<f64>) {
    let texts = ["leaf-", "valley-", "parcel-", "grower-"].map(String::from);
    let x = &data["dataset"]["sources"][0]["array"]["values"];
    let x: Vec<Vec<f64>> = serde_json::from_value(x.clone()).unwrap();
    let mut numbers = x.concat();
    if !classes {
        let y = data["dataset"]["y"]["values"].clone();
        numbers.extend(serde_json::from_value::<Vec<f64>>(y).unwrap());
    }
    (texts.into(), numbers)
}

fn library() -> PathBuf {
    std::env::var("NIRS4ALL_METHODS_LIB").unwrap().into()
}

fn trained(steps: Value, data: &Value, refit: Value) -> RunOutput {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps, "refit": refit});
    let record = json!({"dataset": data, "pipeline": recipe});
    let run = crate::test_results::run(&record, "spectra", &library(), "run:field");
    run.unwrap_or_else(|error| panic!("{steps}: {error}")).0
}

fn pls(components: Value) -> Value {
    json!({"model": {"class": PLS, "params": {"n_components": components}}})
}

/// What the model predicts for new rows.
fn predicted(model: &OpenModel) -> Value {
    let row = |row: usize| (0..7).map(move |band| ((row * 7 + band) as f64 * 0.37).cos());
    let x = (0..4).map(|at| row(at).collect::<Vec<_>>());
    let rows = json!({"x": x.collect::<Vec<_>>(), "sample_ids": ["new-0", "new-1", "new-2", "new-3"],
        "metadata": {"site": ["site-0", "site-1", "site-0", "site-1"]}});
    let answer = model.predict(request(rows), &library(), "run:new");
    let values = answer.unwrap()["outputs"][0]["predictions"][0]["values"].take();
    assert_eq!(values.as_array().unwrap().len(), 4);
    values
}

#[test]
fn a_default_file_predicts_as_the_run_and_says_nothing_of_its_samples() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = pls(json!(2));
    let mut classes = field();
    let labels = (0..12).map(|row| ["hard", "soft"][row % 2]);
    classes["dataset"]["y"] =
        json!({"dtype": "<U4", "shape": [12], "values": labels.collect::<Vec<_>>()});
    classes["dataset"]["task_type"] = json!("classification");
    let lda = json!({"model": {"class": LDA, "params": {"n_components": 2}}});
    let stack =
        json!([{"branch": [[SNV, model], [SCALE, model]]}, {"merge": "predictions"}, model]);
    let by_site = json!({"branch": {"by_metadata": "site", "steps": [model]}});
    for (steps, data) in [
        (json!([SCALE, model]), field()),
        (json!([SCALE, lda]), classes),
        (stack, field()),
        (json!([by_site, {"merge": "concat"}]), field()),
    ] {
        let folder = tempfile::tempdir().unwrap();
        let run = folder.path().join("run");
        let output = trained(steps.clone(), &data, json!(true));
        crate::run_folder::save(&output, &run).unwrap();
        let in_memory = OpenResults::of_run(output);
        let in_memory = in_memory.model(None).unwrap();
        let expected = predicted(&in_memory);

        let of_folder = OpenModel::open(&run, None).unwrap();
        for (number, source) in [in_memory, of_folder].iter().enumerate() {
            let path = folder.path().join(format!("{number}.n4a"));
            let receipt = source.export(&path, &Contents::default()).unwrap();
            // The branches of a site need its name.
            let told = receipt["warnings"].as_array().unwrap();
            let sites = steps.to_string().contains("by_metadata");
            let of_sites = |text: &Value| text.to_string().contains("the metadata `site`");
            assert_eq!(told.len(), usize::from(sites), "{told:?}");
            assert!(told.iter().all(of_sites), "{told:?}");
            let (texts, numbers) = secrets(&data, data["dataset"]["task_type"].is_string());
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(found(&bytes, &texts, &numbers), [""; 0], "{steps}");
            let file = OpenModel::open(&path, None).unwrap();
            assert_eq!(predicted(&file), expected, "{steps}");
            // The file still says how good the model is.
            let results = OpenResults::open(&path).unwrap();
            assert!(!results.results().stores[0].scores.is_empty(), "{steps}");
        }
    }
}

#[test]
fn a_calibrated_file_names_neither_its_samples_nor_those_of_the_calibration() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = field();
    let folder = tempfile::tempdir().unwrap();
    let run = folder.path().join("run");
    let output = trained(json!([SCALE, pls(json!(2))]), &data, json!(true));
    crate::run_folder::save(&output, &run).unwrap();
    let file = folder.path().join("model.n4a");
    let model = OpenModel::open(&run, None).unwrap();
    model.export(&file, &Contents::default()).unwrap();

    let names = (0..12)
        .map(|row| format!("bench-{row}"))
        .collect::<Vec<_>>();
    let mut other = data.clone();
    other["origin_ids"] = json!(names);
    other["dataset"]["sample_ids"] = json!(names);
    other["dataset"]["sources"][0]["sample_ids"] = json!(names);
    let calibrated = |rows: &Value, source: &Path, target: &Path| {
        let rows = request(json!({"dataset": rows, "options": {"coverages": [0.5]}}));
        let place = ModelPlace {
            path: source,
            id: None,
        };
        crate::pipeline_uncertainty::calibrate(
            Some(place).into(),
            &rows,
            Some(target),
            &library(),
            "run:bench",
            N4aMemoryBudget::default(),
        )
        .unwrap()
    };
    let target = folder.path().join("calibrated.n4a");
    let made = calibrated(&other, &file, &target);
    // The file does not name the samples of the training, so nobody can look for them.
    assert_eq!(made["training_overlap"], "not checked");
    let (mut texts, numbers) = secrets(&data, false);
    texts.push("bench-".into());
    let bytes = std::fs::read(&target).unwrap();
    assert_eq!(found(&bytes, &texts, &numbers), [""; 0]);
    need(&opened(bytes), "calibration").unwrap();
    let again = folder.path().join("again.n4a");
    let calibrated_model = OpenModel::open(&target, None).unwrap();
    calibrated_model
        .export(&again, &chosen(json!(["model", "calibration"])))
        .unwrap();
    need(&opened(std::fs::read(&again).unwrap()), "calibration").unwrap();

    // The folder of the run names them.
    let made = calibrated(&other, &run, &folder.path().join("new.n4a"));
    assert_eq!(made["training_overlap"], "none");
    let made = calibrated(&data, &run, &folder.path().join("same.n4a"));
    assert!(made["training_overlap"]
        .as_str()
        .unwrap()
        .starts_with("12 of 12"));
}

#[test]
fn a_default_file_trains_again_in_both_modes() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = field();
    let output = trained(json!([SCALE, pls(json!(2))]), &data, json!(true));
    let first = OpenResults::of_run(output);
    let first = first.model(None).unwrap();
    let file = first.archive(&Contents::default(), Vec::new()).unwrap();
    let file = OpenModel::of_bytes(file.archive_bytes().to_vec(), None, "model.n4a").unwrap();
    for mode in ["full", "model", "transfer"] {
        let rows = request(json!({"dataset": data, "mode": mode}));
        let made = file.retrain(rows, &library(), "run:again").unwrap();
        let model = match made {
            Retrained::Run(results) => {
                assert_ne!(mode, "transfer");
                results.model(None).unwrap()
            }
            Retrained::Model(model, _) => {
                assert_eq!(mode, "transfer");
                model
            }
        };
        // The same rows give the same model.
        let values = |model| serde_json::from_value::<Vec<Vec<f64>>>(predicted(model)).unwrap();
        for (new, old) in values(&model).concat().iter().zip(values(&first).concat()) {
            assert!((new - old).abs() < 1e-9, "{mode}: {new} {old}");
        }
        let made = model.archive(&Contents::default(), Vec::new()).unwrap();
        let (texts, numbers) = secrets(&data, false);
        assert_eq!(
            found(made.archive_bytes(), &texts, &numbers),
            [""; 0],
            "{mode}"
        );
    }
}

#[test]
fn a_file_holds_the_other_models_of_the_run_and_the_bases_of_its_stack() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let export = |steps: Value, refit: Value, contents: Value| {
        let results = OpenResults::of_run(trained(steps, &field(), refit));
        let path = folder.path().join("model.n4a");
        let model = results.model(None).unwrap();
        model.export(&path, &chosen(contents)).unwrap();
        (results, OpenResults::open(&path).unwrap())
    };
    let steps = json!([SCALE, pls(json!({"_or_": [1, 2]}))]);
    let (run, file) = export(steps, json!({"top_k": 2}), json!(["model", "refits"]));
    let models = &run.results().stores[0].models;
    assert_eq!(models.len(), 2);
    for model in models {
        let (own, read) = (run.model(Some(&model.id)), file.model(Some(&model.id)));
        assert_eq!(predicted(&own.unwrap()), predicted(&read.unwrap()));
    }
    let refused = file.model(Some("another")).err().unwrap();
    assert!(
        refused.contains("no model with the id `another`"),
        "{refused}"
    );

    let model = pls(json!(2));
    let stack =
        json!([{"branch": [[SNV, model], [SCALE, model]]}, {"merge": "predictions"}, model]);
    let (run, file) = export(stack, json!(true), json!("model"));
    let models = run.results().stores[0].models.iter();
    let bases = models.filter(|model| model.role == ModelRole::Input);
    for base in bases {
        let (own, read) = (run.model(Some(&base.id)), file.model(Some(&base.id)));
        assert_eq!(predicted(&own.unwrap()), predicted(&read.unwrap()));
    }
}

#[test]
fn an_export_warns_of_a_model_made_of_training_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let kernel = json!({"model": {"class": "n4m:models.pls.kernel"}, "allow_training_rows_in_artifact": true});
    let output = trained(json!([kernel]), &field(), json!(true));
    let model = OpenResults::of_run(output);
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("kernel.n4a");
    let receipt = model.model(None).unwrap();
    let receipt = receipt.export(&path, &Contents::default()).unwrap();
    let told = receipt["warnings"][0].as_str().unwrap();
    assert!(
        told.contains("models.pls.kernel") && told.contains("training rows"),
        "{told}"
    );

    // The other models that the file holds say it too.
    let either = json!([{"_or_": [pls(json!(2)), kernel]}]);
    let results = OpenResults::of_run(trained(either, &field(), json!({"top_k": 2})));
    let models = &results.results().stores[0].models;
    let linear = models.iter().find(|model| {
        model
            .operator
            .as_deref()
            .is_some_and(|name| name.ends_with("pls_regression"))
    });
    let linear = results.model(Some(&linear.unwrap().id)).unwrap();
    for (contents, count) in [(json!("model"), 0), (json!(["model", "refits"]), 1)] {
        let receipt = linear.export(&path, &chosen(contents)).unwrap();
        assert_eq!(
            receipt["warnings"].as_array().unwrap().len(),
            count,
            "{receipt}"
        );
    }

    // A filter of the training rows leaves nothing in the fitted model.
    let lof = json!({"class": "n4m:filters.x_outlier", "params": {"method": "lof", "lof_n_neighbors": 3}});
    let output = trained(
        json!([{"exclude": lof}, pls(json!(2))]),
        &field(),
        json!(true),
    );
    let model = OpenResults::of_run(output);
    let receipt = model
        .model(None)
        .unwrap()
        .export(&path, &Contents::default());
    assert_eq!(receipt.unwrap()["warnings"], json!([]));
}

/// Every digest of the JSON members of a file, with its place.
fn digests(file: &OwnedN4a) -> BTreeMap<String, String> {
    fn walk(path: String, value: &Value, seen: &mut BTreeMap<String, String>) {
        match value {
            Value::String(text) => {
                let hex = text.rsplit([':', '.']).next().unwrap_or_default();
                if hex.len() >= 16 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                    seen.insert(path, text.clone());
                }
            }
            Value::Array(items) => (0..)
                .zip(items)
                .for_each(|(at, item): (usize, _)| walk(format!("{path}[{at}]"), item, seen)),
            Value::Object(fields) => fields
                .iter()
                .for_each(|(name, item)| walk(format!("{path}.{name}"), item, seen)),
            _ => {}
        }
    }
    let mut seen = BTreeMap::new();
    for member in &file.manifest().members {
        if let Ok(value) = serde_json::from_slice(file.member(&member.path).unwrap().bytes) {
            walk(member.path.clone(), &value, &mut seen);
        }
    }
    seen
}

/// Who has the dataset except one measured value must not find it by trying each value.
#[test]
fn no_digest_of_a_default_file_is_one_of_the_data() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = field();
    let mut other = data.clone();
    other["dataset"]["y"]["values"][0] = json!(0.25);
    let [one, other] = [&data, &other].map(|data| {
        let output = trained(json!([SCALE, pls(json!(2))]), data, json!(true));
        let model = OpenResults::of_run(output);
        let model = model.model(None).unwrap();
        digests(&model.archive(&Contents::default(), Vec::new()).unwrap())
    });
    // The fitted numbers are others, and the two trainings are two runs.
    let of_model = [
        "artifact.content_fingerprint",
        "artifact_sha256",
        "descriptor_fingerprint",
        "package_fingerprint",
        "execution_bundle_fingerprint",
        "outcome_fingerprint",
        "training_request_fingerprint",
    ];
    // Those of the files of results that the archive itself holds.
    let of_results = "results/run.json.files.";
    let changed = one.iter().filter(|(path, text)| {
        let known = of_model.iter().any(|name| path.ends_with(name));
        other.get(*path) != Some(*text) && !known && !path.starts_with(of_results)
    });
    assert_eq!(changed.collect::<Vec<_>>(), []);
    assert!(one.len() > 20, "{}", one.len());
}

#[test]
fn the_digest_of_the_dataset_leaves_when_the_user_asks() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = field();
    let mut other = data.clone();
    other["dataset"]["y"]["values"][3] = json!(0.25);
    let [same, other] = [&data, &other].map(typed);
    let digest = same.identity();
    let digest = [digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()];
    let output = trained(json!([SCALE, pls(json!(2))]), &data, json!(true));
    let folder = tempfile::tempdir().unwrap();
    let run = folder.path().join("run");
    crate::run_folder::save(&output, &run).unwrap();
    let in_memory = OpenResults::of_run(output);
    let in_memory = in_memory.model(None).unwrap();
    let of_folder = OpenModel::open(&run, None).unwrap();
    for (source, name) in [(&in_memory, "memory"), (&of_folder, "folder")] {
        assert_eq!(source.trained_on(&same), Ok(true), "{name}");
        assert_eq!(source.trained_on(&other), Ok(false), "{name}");
        for (contents, there) in [
            (json!("model"), false),
            (json!(["model", "scores", "samples"]), false),
            (json!(["model", "identity"]), true),
            (json!("results"), true),
            (json!("all"), true),
        ] {
            let file = source
                .archive(&chosen(contents.clone()), Vec::new())
                .unwrap();
            let held = found(file.archive_bytes(), &digest, &[]);
            assert_eq!(!held.is_empty(), there, "{name} {contents}");
            assert_eq!(parts(&file).unwrap().contains_key("identity"), there);
            let model = OpenResults::of_file(file.archive_bytes().to_vec(), "m.n4a");
            let model = model.unwrap().model(None).unwrap();
            match there {
                true => {
                    assert_eq!(model.trained_on(&same), Ok(true));
                    assert_eq!(model.trained_on(&other), Ok(false));
                }
                false => {
                    let refused = model.trained_on(&same).unwrap_err();
                    assert!(refused.contains("`identity` in `contents`"), "{refused}");
                }
            }
        }
    }
}
