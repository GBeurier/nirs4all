//! Sources that measured a sample another number of times. IO joins their scans: a run, a
//! prediction and a new training then see the rows that IO makes. The expected values come from the
//! ridge regressions of this file, on the scans themselves.
use super::super::transform;
use crate::n4a::OwnedN4a;
use crate::n4a_owner_native::{
    predict_rows, recipe_archive, retrain_model, transform_rows, ModelSource, RetrainMode,
};
use crate::n4a_physical::N4aMemoryBudget;
use crate::pipeline_uncertainty::calibrate;
use crate::test_fixture::{dataset, request};
use crate::test_results::Run;
use nirs4all_io_core::dataset::Dataset;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

fn library() -> std::path::PathBuf {
    std::env::var("NIRS4ALL_METHODS_LIB").unwrap().into()
}

const ALPHA: f64 = 0.5;

/// The scans of a sample: two of `a`, and three of `b`.
fn scans_of(sample: usize) -> [Vec<Vec<f64>>; 2] {
    let level = (sample * 7 % 10) as f64;
    [(2, 0.7), (3, 1.9)].map(|(count, shift): (usize, f64)| {
        let scan = |scan: usize| {
            vec![
                level + 0.3 * (scan as f64 + shift).sin(),
                (level * shift).cos() + 0.1 * scan as f64,
            ]
        };
        (0..count).map(scan).collect()
    })
}

fn target(sample: usize) -> f64 {
    1.5 * (sample * 7 % 10) as f64 + (sample as f64).cos()
}

/// Samples under the names `names`: those of `test` for the test, the others in four folds.
fn rows_of(samples: &[usize], names: &[&str], test: &[usize], how: Value) -> Value {
    let count = samples.len();
    let tables = ["a", "b"].iter().enumerate().map(|(place, source)| {
        let own = samples.iter().zip(names);
        let scans = own.flat_map(|(sample, name)| {
            let scans = scans_of(*sample)[place].clone();
            scans.into_iter().map(move |scan| (*name, scan))
        });
        let (ids, values) = scans.unzip::<&str, _, Vec<_>, Vec<_>>();
        json!({
            "name": source, "representation_id": "tabular_numeric", "axes": ["sample", "feature"],
            "axis_units": {}, "axis_coordinates": {}, "feature_names": null, "sample_ids": ids,
            "array": {"dtype": "float64", "shape": [ids.len(), 2], "values": values}
        })
    });
    let tables = tables.collect::<Vec<_>>();
    let tested = |sample: &&usize| test.contains(*sample);
    let folds = samples
        .iter()
        .map(|sample| (!tested(&sample)).then(|| format!("f{}", sample % 4)));
    let parts = samples
        .iter()
        .map(|sample| if tested(&sample) { "test" } else { "train" });
    let y = samples.iter().map(|sample| target(*sample));
    json!({
        "schema": "nirs4all.dataset.v1", "schema_version": 1,
        "origin_ids": names, "fold_ids": folds.collect::<Vec<_>>(),
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "scans",
            "sample_ids": names, "groups": null, "repetitions": how, "sources": tables,
            "y": {"dtype": "float64", "shape": [count], "values": y.collect::<Vec<_>>()},
            "partitions": {"dtype": "<U5", "shape": [count], "values": parts.collect::<Vec<_>>()}
        }
    })
}

const NAMES: [&str; 10] = ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"];

/// Ten samples, the last two for the test.
fn data(how: Value) -> Value {
    rows_of(&Vec::from_iter(0..10), &NAMES, &[8, 9], how)
}

fn ridge() -> Value {
    json!({"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": ALPHA, "scale_x": false}}})
}

/// One ridge for each source, and one on their predictions.
fn stack() -> Value {
    json!([
        {"branch": {"by_source": true, "missing_source_policy": "zero_with_indicator", "steps": [ridge()]}},
        {"merge": "predictions"},
        ridge(),
    ])
}

/// The numbers of a row, and its target.
type Row = (Vec<f64>, f64);

/// A ridge regression with an intercept on `(x, y)`: the normal equations of the centred rows,
/// solved by elimination. The ridge of Methods takes no weights, and each sample has here the same
/// number of rows, which count one each.
fn line(rows: &[Row]) -> impl Fn(&[f64]) -> f64 {
    let width = rows[0].0.len();
    let mean =
        |cells: &dyn Fn(&Row) -> f64| rows.iter().map(cells).sum::<f64>() / rows.len() as f64;
    let centre = (0..width).map(|at| mean(&|row| row.0[at]));
    let centre = centre.collect::<Vec<_>>();
    let level = mean(&|row| row.1);
    let mut system = vec![vec![0.0; width + 1]; width];
    for (x, y) in rows {
        for (i, line) in system.iter_mut().enumerate() {
            let own = x[i] - centre[i];
            for (j, cell) in line.iter_mut().enumerate() {
                *cell += own
                    * if j < width {
                        x[j] - centre[j]
                    } else {
                        y - level
                    };
            }
        }
    }
    for (i, line) in system.iter_mut().enumerate() {
        line[i] += ALPHA;
    }
    for i in 0..width {
        let pivot = system[i].clone();
        for (_, line) in system.iter_mut().enumerate().filter(|(j, _)| *j != i) {
            let factor = line[i] / pivot[i];
            line.iter_mut()
                .zip(&pivot)
                .for_each(|(cell, own)| *cell -= factor * own);
        }
    }
    let slopes = (0..width).map(|i| system[i][width] / system[i][i]);
    let slopes = slopes.collect::<Vec<_>>();
    move |x| {
        let cells = x.iter().zip(&centre).zip(&slopes);
        level
            + cells
                .map(|((x, centre), slope)| (x - centre) * slope)
                .sum::<f64>()
    }
}

type OfSample = Box<dyn Fn(usize) -> Vec<f64>>;

/// The predictions for the rows of a sample, by one model on the rows that `join` makes.
fn one_model(join: &'static str, train: &[usize]) -> OfSample {
    let cells = move |sample: usize| -> Vec<Vec<f64>> {
        let [a, b] = scans_of(sample);
        let of_columns = |scans: &[Vec<f64>], of: fn(Vec<f64>) -> f64| {
            let cell = |at: usize| of(scans.iter().map(|scan| scan[at]).collect());
            vec![cell(0), cell(1)]
        };
        let median = |mut cells: Vec<f64>| {
            cells.sort_by(f64::total_cmp);
            (cells[(cells.len() - 1) / 2] + cells[cells.len() / 2]) / 2.0
        };
        let mean = |cells: Vec<f64>| cells.iter().sum::<f64>() / cells.len() as f64;
        match join {
            "mean" => vec![[of_columns(&a, mean), of_columns(&b, mean)].concat()],
            "median" => vec![[of_columns(&a, median), of_columns(&b, median)].concat()],
            "columns" => vec![[a, b].concat().concat()],
            _ => a
                .iter()
                .flat_map(|a| b.iter().map(|b| [a.clone(), b.clone()].concat()))
                .collect(),
        }
    };
    let rows = train.iter().flat_map(|sample| {
        let own = cells(*sample).into_iter();
        own.map(|x| (x, target(*sample)))
    });
    let model = line(&rows.collect::<Vec<_>>());
    Box::new(move |sample| cells(sample).iter().map(|x| model(x)).collect())
}

/// The mean prediction of the scans of a sample by the model of each source.
fn first_models(train: &[usize]) -> impl Fn(usize) -> [f64; 2] {
    let models = [0, 1].map(|source: usize| {
        let rows = train.iter().flat_map(|sample| {
            let own = scans_of(*sample)[source].clone().into_iter();
            own.map(|x| (x, target(*sample)))
        });
        line(&rows.collect::<Vec<_>>())
    });
    move |sample| {
        let scans = scans_of(sample);
        [0, 1].map(|source| {
            let of_scans = scans[source].iter().map(|x| models[source](x));
            of_scans.sum::<f64>() / scans[source].len() as f64
        })
    }
}

/// The stack over `join: rows`: every row of a sample gets one prediction.
fn stacked(train: &[usize]) -> OfSample {
    let rows = train.iter().flat_map(|sample| {
        let others = train.iter().filter(|other| *other % 4 != sample % 4);
        let held_out = first_models(&others.copied().collect::<Vec<_>>());
        vec![(held_out(*sample).to_vec(), target(*sample)); 5]
    });
    let last = line(&rows.collect::<Vec<_>>());
    let first = first_models(train);
    Box::new(move |sample| vec![last(&first(sample)); 5])
}

fn fit(dsl: &Value, data: &Value) -> Result<Run, String> {
    let pipeline = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let record = json!({"dataset": data, "pipeline": pipeline});
    Ok(crate::test_results::run(&record, "", &library(), "scans")?)
}

/// The held-out rows of the best model, and its test rows after the refit.
fn best(run: &Run) -> [Value; 2] {
    let store = run.store();
    let chosen = store.selection.as_ref().unwrap().chosen.unwrap();
    let model = &store.models[chosen as usize].id;
    [("cv", "folds"), ("test", "refit")].map(|(partition, fold)| {
        run.line(json!({"model": model, "partition": partition, "fold": fold}))
    })
}

/// The predictions of `rows`, in the answer of a model.
fn block(answer: &Value) -> &Value {
    &answer["outputs"][0]["predictions"][0]
}

/// Compare the predictions of the rows `ids`, whose names begin with that of their sample.
#[track_caller]
fn close(ids: &Value, values: &Value, samples: &BTreeMap<&str, usize>, expected: &OfSample) {
    let ids = ids.as_array().unwrap();
    let mut rows = BTreeMap::<&str, usize>::new();
    for (id, value) in ids.iter().zip(values.as_array().unwrap()) {
        let name = id.as_str().unwrap().split(':').next().unwrap();
        let place = rows.entry(name).or_default();
        let own = expected(samples[name])[*place];
        let value = value.get(0).unwrap_or(value).as_f64().unwrap();
        assert!((value - own).abs() < 1e-9, "{id}: {value}, expected {own}");
        *place += 1;
    }
    for (name, sample) in samples {
        let count = expected(*sample).len();
        assert_eq!(rows.get(name), Some(&count), "the rows of {name}");
    }
}

fn ask(model: &Value, rows: &Value) -> Result<Value, String> {
    let asked = request(json!({"model": model, "dataset": rows}));
    crate::pipeline_workflow::predict(&asked, &library(), "scans-replay")
}

fn sealed(run: &Value) -> OwnedN4a {
    recipe_archive(run, N4aMemoryBudget::default()).unwrap()
}

fn of_file(archive: &OwnedN4a, rows: &Value) -> Result<Value, String> {
    let answer = predict_rows(
        archive,
        &request(json!({"dataset": rows})),
        &library(),
        "run:scans-file",
    );
    answer.map_err(|error| error.to_string())
}

/// A run, its predictions and those of its file have the values of the scans.
#[test]
fn every_way_runs_as_the_rows_that_io_joins() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let train = Vec::from_iter(0..8);
    for (join, recipe, rows) in [
        ("mean", json!([ridge()]), 8),
        ("median", json!([ridge()]), 8),
        ("columns", json!([ridge()]), 8),
        ("combinations", json!([ridge()]), 48),
        ("rows", stack(), 40),
    ] {
        let expected = match join {
            "rows" => stacked(&train),
            _ => one_model(join, &train),
        };
        let scans = data(json!({"join": join}));
        let run = fit(&recipe, &scans).unwrap_or_else(|error| panic!("{join}: {error}"));
        let shown = best(&run);
        let held_out = shown[0]["sample_ids"].as_array().unwrap();
        assert_eq!(held_out.len(), rows, "{join}");
        // IO joined these scans when it read them.
        let joined = dataset(&scans).record();
        let by_hand = best(&fit(&recipe, &joined).unwrap());
        for (shown, by_hand) in shown.iter().zip(&by_hand) {
            assert_eq!(shown["predicted"], by_hand["predicted"], "{join}");
        }
        let tested = BTreeMap::from([("S8", 8), ("S9", 9)]);
        let last = &shown[1];
        close(&last["sample_ids"], &last["predicted"], &tested, &expected);

        // The rows of the run, then new ones with names of the training.
        let every = NAMES.into_iter().zip(0..).collect::<BTreeMap<_, _>>();
        let new = BTreeMap::from([("S1", 8), ("S0", 9)]);
        let new_rows = rows_of(&[8, 9], &["S1", "S0"], &[], json!({"join": join}));
        let archive = sealed(&run);
        for (rows, names) in [(&scans, &every), (&joined, &every), (&new_rows, &new)] {
            for answer in [ask(&run, rows), of_file(&archive, rows)] {
                let answer = answer.unwrap_or_else(|error| panic!("{join}: {error}"));
                let given = block(&answer);
                close(&given["sample_ids"], &given["values"], names, &expected);
            }
        }
    }
}

/// A model that a stack over `join: rows` made predicts later as the run does, whatever asks it.
#[test]
fn a_stack_over_the_rows_of_scans_predicts_new_samples_as_the_run() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let how = json!({"join": "rows"});
    let run = fit(&stack(), &data(how.clone())).unwrap();
    let archive = sealed(&run);
    let new = rows_of(&[8, 9], &["N0", "N1"], &[], how.clone());
    let named = BTreeMap::from([("N0", 8), ("N1", 9)]);

    // A new training, of the run and of its file.
    let train = Vec::from_iter(2..10);
    let other = rows_of(&Vec::from_iter(0..10), &NAMES, &[0, 1], how.clone());
    let kept = rows_of(&[0, 1], &["N0", "N1"], &[], how.clone());
    let kept_names = BTreeMap::from([("N0", 0), ("N1", 1)]);
    let expected = stacked(&train);
    let again = super::super::retrain(
        request(json!({"model": &run, "dataset": &other})),
        &library(),
        "scans-again",
    );
    let bytes = serde_json::to_vec(&other).unwrap();
    let made = retrain_model(
        ModelSource::Archive(&archive),
        &bytes,
        RetrainMode::Full,
        None,
        &library(),
        "run:scans-again",
    );
    for answer in [
        ask(&again.unwrap().record, &kept),
        of_file(&made.unwrap().file().unwrap(), &kept),
    ] {
        let answer = answer.unwrap();
        let given = block(&answer);
        close(
            &given["sample_ids"],
            &given["values"],
            &kept_names,
            &expected,
        );
    }
    let transfer = RetrainMode::Transfer { new_model: None };
    let source = ModelSource::Archive(&archive);
    let refused = retrain_model(
        source,
        &bytes,
        transfer,
        None,
        &library(),
        "run:scans-transfer",
    );
    let refused = refused.err().unwrap().to_string();
    assert!(refused.contains("use mode full"), "{refused}");

    // What the final model reads: the mean of each source, and that it is there.
    let first = first_models(&Vec::from_iter(0..8));
    let asked = request(json!({"model": run, "dataset": new}));
    let shown = [
        transform(&asked, &library(), "scans-steps").unwrap(),
        transform_rows(
            &archive,
            request(json!({"dataset": new})),
            &library(),
            "run:scans-steps",
        )
        .unwrap(),
    ];
    for answer in shown {
        let tables = answer["tables"].as_array().unwrap();
        let read = |table: &&Value| table["values"][0].as_array().unwrap().len() == 4;
        let last = tables.iter().find(read).unwrap();
        let rows = last["values"].as_array().unwrap();
        assert_eq!(rows.len(), 10);
        for (id, row) in last["sample_ids"].as_array().unwrap().iter().zip(rows) {
            let own = first(named[id.as_str().unwrap().split(':').next().unwrap()]);
            for (cell, own) in row
                .as_array()
                .unwrap()
                .iter()
                .zip([own[0], 1.0, own[1], 1.0])
            {
                assert!((cell.as_f64().unwrap() - own).abs() < 1e-9, "{id}: {row}");
            }
        }
    }

    // A sample that `b` did not measure is named, and not the scans of the others.
    assert!(!run["training_outcome"]["warnings"]
        .to_string()
        .contains("has no row"));
    let mut without = new.clone();
    let scans = &mut without["dataset"]["sources"][1];
    scans["sample_ids"] = json!(["N0", "N0", "N0"]);
    let kept = scans["array"]["values"].as_array().unwrap()[..3].to_vec();
    scans["array"]["values"] = json!(kept);
    scans["array"]["shape"] = json!([3, 2]);
    for answer in [ask(&run, &without), of_file(&archive, &without)] {
        let warnings = answer.unwrap()["warnings"].clone();
        let told = warnings.as_array().unwrap().iter();
        let told = Vec::from_iter(told.filter(|text| text.to_string().contains("has no row")));
        assert_eq!(told.len(), 1, "{warnings}");
        let told = told[0].as_str().unwrap();
        assert!(
            told.starts_with(r#"the source "b" has no row for 1 of 2 samples (N1): "#),
            "{told}"
        );
        assert!(
            told.contains("Every training sample had this source"),
            "{told}"
        );
    }

    // The intervals stand around the prediction of the sample.
    let expected = stacked(&Vec::from_iter(0..8));
    let options = json!({"coverages": [0.5]});
    let call = |request: Value| {
        let budget = N4aMemoryBudget::default();
        calibrate(
            &request.to_string(),
            None,
            None,
            &library(),
            "scans-intervals",
            budget,
        )
    };
    let tested = rows_of(&[8, 9], &["S8", "S9"], &[], how.clone());
    let calibration = call(json!({"model": run, "dataset": tested, "options": options})).unwrap();
    let applied = call(json!({"model": run, "dataset": new, "calibration": calibration})).unwrap();
    let errors = [8, 9].map(|sample| (target(sample) - expected(sample)[0]).abs());
    let width = 2.0 * errors[0].max(errors[1]);
    let cells = applied["results"][0]["cells"].as_array().unwrap();
    assert_eq!(cells.len(), 10);
    for (id, cell) in applied["sample_ids"].as_array().unwrap().iter().zip(cells) {
        let own = expected(named[id.as_str().unwrap().split(':').next().unwrap()])[0];
        let [low, high] = ["lower", "upper"].map(|side| cell[0][side].as_f64().unwrap());
        assert!(((low + high) / 2.0 - own).abs() < 1e-9, "{id}: {cell}");
        assert!((high - low - width).abs() < 1e-9, "{id}: {cell}");
    }

    // One row changed alone is not what the final model reads.
    let refused =
        crate::pipeline_workflow::explain(&asked, &library(), "scans-explain").unwrap_err();
    assert!(refused.contains("explain a base model"), "{refused}");
}

/// Nothing says which of these rows are one sample.
#[test]
fn a_stack_over_the_rows_of_scans_refuses_rows_without_a_unit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let run = fit(&stack(), &data(json!({"join": "rows"}))).unwrap();
    let new = rows_of(&[8, 9], &["N0", "N1"], &[], json!({"join": "rows"}));
    let mut new = dataset(&new).record();
    let fields = new["dataset"].as_object_mut().unwrap();
    fields.retain(|name, _| !["independent_unit_ids", "repetition_ids"].contains(&name.as_str()));
    let archive = sealed(&run);
    for answer in [ask(&run, &new), of_file(&archive, &new)] {
        let refused = answer.unwrap_err();
        let text = "10 of 10 rows name no unit, as `N0:a_1`: give their `independent_unit_ids`";
        assert!(refused.contains(text), "{refused}");
    }

    // The model of one source reads one row alone, and needs no unit.
    let mut alone = rows_of(&[8, 9], &["N0", "N1"], &[], Value::Null);
    let fields = alone["dataset"].as_object_mut().unwrap();
    fields.remove("repetitions");
    for (place, source) in fields["sources"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        source["sample_ids"] = json!(["N0", "N1"]);
        let first = [8, 9].map(|sample| scans_of(sample)[place][0].clone());
        source["array"] = json!({"dtype": "float64", "shape": [2, 2], "values": first});
    }
    let nodes = run["package"]["effective_plan"]["node_plans"].as_object();
    let node = nodes
        .unwrap()
        .keys()
        .find(|node| node.ends_with("__a") && node.starts_with("model:"));
    let model = crate::run_output::with_output(&run, node.unwrap()).unwrap();
    let rows = (0..8).flat_map(|sample| {
        let [scans, _] = scans_of(sample);
        scans.into_iter().map(move |x| (x, target(sample)))
    });
    let own = line(&rows.collect::<Vec<_>>());
    let expected = Box::new(move |sample: usize| vec![own(&scans_of(sample)[0][0])]) as OfSample;
    let names = BTreeMap::from([("N0", 8), ("N1", 9)]);
    for answer in [ask(&model, &alone), of_file(&sealed(&model), &alone)] {
        let answer = answer.unwrap();
        let given = block(&answer);
        close(&given["sample_ids"], &given["values"], &names, &expected);
    }
    let asked = request(json!({"model": model, "dataset": alone}));
    crate::pipeline_workflow::explain(&asked, &library(), "scans-explain").unwrap();
    let refused = ask(&run, &alone).unwrap_err();
    assert!(refused.contains("2 of 2 rows name no unit"), "{refused}");
}

/// The final model of the stack reads one prediction of each source for each sample.
#[test]
fn the_rows_of_a_sample_get_one_prediction_below_and_above_the_stack() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let run = fit(&stack(), &data(json!({"join": "rows"}))).unwrap();
    for shown in best(&run) {
        let ids = shown["sample_ids"].as_array().unwrap();
        let mut samples = BTreeMap::<&str, BTreeSet<String>>::new();
        for (id, value) in ids.iter().zip(shown["predicted"].as_array().unwrap()) {
            let sample = id.as_str().unwrap().split(':').next().unwrap();
            samples.entry(sample).or_default().insert(value.to_string());
        }
        assert!(samples.len() > 1);
        assert!(
            samples.values().all(|values| values.len() == 1),
            "{samples:?}"
        );
    }
}

#[test]
fn a_draw_is_told_with_its_seed() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let how = json!({"join": "combinations", "limit": 4, "seed": 7});
    let run = fit(&json!([ridge()]), &data(how)).unwrap();
    let warnings = run["training_outcome"]["warnings"].to_string();
    assert!(warnings.contains("The seed is 7"), "{warnings}");
    let [held_out, _] = best(&run);
    assert_eq!(held_out["sample_ids"].as_array().unwrap().len(), 32);
}

/// Rows are known by their dataset and their place in it, whatever names they have. A number that a new row has as its name moves, wherever the request names its row.
#[test]
fn rows_beside_the_dataset_are_never_its_own() {
    let numbers = ["s0", "s1", "s2", "s3"];
    let of = |samples: &[usize], names: &[&str]| {
        let mut record = rows_of(samples, names, &[], Value::Null);
        let values = samples.iter().map(|sample| [target(*sample), 1.0]);
        let source = &mut record["dataset"]["sources"][0];
        source["sample_ids"] = json!(names);
        source["array"]["shape"][0] = json!(names.len());
        source["array"]["values"] = values.collect();
        record["dataset"]["sources"] = json!([source]);
        let fields = record["dataset"].as_object_mut().unwrap();
        fields.remove("repetitions");
        record
    };
    let unnamed = |mut record: Value| {
        record["numbered_rows"] = json!(true);
        record
    };
    let data = unnamed(of(&[0, 1, 2, 3], &numbers));
    let other = unnamed(of(&[4, 5, 6, 7], &numbers));
    // Rows of `data` with names of their own, and rows of `other` without names.
    let part = |samples: &[usize], names: &[&str]| {
        let part = of(samples, names);
        let own = samples.iter().map(|sample| format!("s{}", sample % 4));
        let whole = if samples[0] < 4 { &data } else { &other };
        let parent = dataset(whole).parent_of_rows(&own.collect::<Vec<_>>());
        let part = Dataset {
            parent: Some(parent),
            ..Dataset::clone(&dataset(&part))
        };
        part.check().unwrap().record()
    };
    let others = |samples: &[usize]| {
        let names = samples.iter().map(|sample| numbers[sample % 4]);
        unnamed(part(samples, &names.collect::<Vec<_>>()))
    };
    let ask = |mut fields: Value| {
        fields["pipeline"] = json!({"tuning": {}});
        fields["dataset"] = data.clone();
        let mut asked = request(fields);
        let data = asked.dataset("dataset").unwrap().clone();
        let joined = super::join(&data, &mut asked, &mut Vec::new())?;
        Ok::<_, String>((joined.0, asked.fields))
    };
    for (fields, named) in [
        (
            json!({"score_data": data}),
            "`score`: 4 of its rows are also in `dataset`",
        ),
        (
            json!({"score_data": other, "calibration_data": other}),
            "`calibration`: 4 of its rows are also in `score_data`",
        ),
        (
            json!({"score_data": other, "calibration_data": data}),
            "`calibration`: 4 of its rows are also in `dataset`",
        ),
        (
            json!({"score_data": part(&[0, 2], &["lot0", "lot2"])}),
            "`score`: 2 of its rows are also in `dataset`",
        ),
        (
            json!({"test_data": others(&[4, 5, 6]), "calibration_data": others(&[6, 7])}),
            "`test`: 1 of its rows are also in `calibration_data`",
        ),
    ] {
        assert_eq!(ask(fields).unwrap_err(), named);
    }
    // Other places of one dataset are other rows, and so is a batch with the same spectra and new targets.
    let mut again = data.clone();
    again["dataset"]["y"]["values"][0] = json!(-1.0);
    let fields = json!({"score_data": others(&[4, 5]), "calibration_data": others(&[6, 7]), "test_data": again});
    let (joined, _) = ask(fields).unwrap();
    assert_eq!(joined.len(), 12);
    let fields = json!({"test_data": of(&[4, 5], &["s1", "new"]),
        "folds": [{"fold_id": "a", "train_sample_ids": ["s0", "s1"], "validation_sample_ids": ["s2", "s3"]}],
        "operands": {"metadata": {"site": {"s0": "s1", "s1": "y"}}, "feature_ids": ["s1"]}});
    let (joined, fields) = ask(fields).unwrap();
    let ids = ["s0", "dataset:s1", "s2", "s3", "s1", "new"];
    let names = joined.rows.names.iter().map(|name| name.as_str());
    assert_eq!(names.collect::<Vec<_>>(), ids);
    // The folds have their rows by place, so a new name changes nothing.
    assert_eq!(*joined.listed_folds[0].train, [0, 1]);
    let operands =
        json!({"metadata": {"site": {"s0": "s1", "dataset:s1": "y"}}, "feature_ids": ["s1"]});
    assert_eq!(fields["operands"], operands);
}
