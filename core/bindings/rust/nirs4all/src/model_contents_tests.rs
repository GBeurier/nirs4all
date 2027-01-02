//! What a file holds, part by part, and that a default file says nothing of its samples.
use dag_ml_core::StatesBeside;
use dag_ml_results::store::{Column, Fold, Kept, Labels, ModelRole};

use super::*;
use crate::native_workspace::runs::tests as runs;
use crate::open_model::{OpenModel, Retrained};
use crate::open_results::OpenResults;
use crate::run_output::RunOutput;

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
    let request = json!({"x": x.collect::<Vec<_>>(), "sample_ids": ["new-0", "new-1", "new-2", "new-3"],
        "metadata": {"site": ["site-0", "site-1", "site-0", "site-1"]}});
    let answer = model.predict(request, None, &library(), "run:new");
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
        let in_memory = OpenResults::of_run(output, StatesBeside::new());
        let in_memory = in_memory.model(None).unwrap();
        let expected = predicted(&in_memory);

        let of_folder = OpenModel::open(&run, None).unwrap();
        for (number, source) in [in_memory, of_folder].iter().enumerate() {
            let path = folder.path().join(format!("{number}.n4a"));
            let receipt = source.export(&path, &Contents::default()).unwrap();
            assert_eq!(receipt["warnings"], json!([]), "{steps}");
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
        let request = json!({"dataset": rows, "options": {"coverages": [0.5]}}).to_string();
        let place = ModelPlace {
            path: source,
            id: None,
        };
        crate::pipeline_uncertainty::calibrate(
            &request,
            Some(place),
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
    let first = OpenResults::of_run(output, StatesBeside::new());
    let first = first.model(None).unwrap();
    let file = first.archive(&Contents::default(), Vec::new()).unwrap();
    let file = OpenModel::of_bytes(file.archive_bytes().to_vec(), None, "model.n4a").unwrap();
    for mode in ["full", "transfer"] {
        let request = json!({"dataset": data, "mode": mode});
        let made = file.retrain(request, &library(), "run:again").unwrap();
        let model = match made {
            Retrained::Run(results) => {
                assert_eq!(mode, "full");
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
        let results = OpenResults::of_run(trained(steps, &field(), refit), StatesBeside::new());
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
    let model = OpenResults::of_run(output, StatesBeside::new());
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("kernel.n4a");
    let receipt = model.model(None).unwrap();
    let receipt = receipt.export(&path, &Contents::default()).unwrap();
    let told = receipt["warnings"][0].as_str().unwrap();
    assert!(
        told.contains("models.pls.kernel") && told.contains("training rows"),
        "{told}"
    );
}
