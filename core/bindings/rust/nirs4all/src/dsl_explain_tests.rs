//! Explanations of the fitted recipes. Methods checks its explainers; here a line whose
//! slope is known, or two explainers that must agree, check what they are asked.
use super::*;
use crate::test_fixture::request;
use crate::trained::Trained;

const RIDGE_STEP: &str =
    r#"{"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": 0.5}}}"#;

fn step(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

fn explain(model: &Trained, data: &Value, options: Value) -> Result<Value, String> {
    let asked = request(json!({"dataset": data, "options": options}));
    crate::pipeline_workflow::explain(model, &asked, &library(), "explain")
}

/// For the options that are refused before the model is read.
fn no_model() -> Trained {
    Trained {
        config: Default::default(),
        outcome: None,
        fitted: None,
        dataset_id: None,
    }
}

type Table = Vec<Vec<f64>>;

fn read<T: serde::de::DeserializeOwned>(value: &Value) -> T {
    serde_json::from_value(value.clone()).unwrap()
}

/// The attributions of one output, `[row][group]`, after the check of their sum.
fn attributions(answer: &Value, output: usize) -> Table {
    let all: Vec<Table> = read(&answer["attributions"]);
    let (expected, prediction): (Table, Table) =
        (read(&answer["expected_value"]), read(&answer["prediction"]));
    let rows = all.iter().zip(expected.iter().zip(&prediction));
    rows.map(|(groups, (expected, prediction))| {
        let own = groups.iter().map(|group| group[output]).collect::<Vec<_>>();
        let sum = own.iter().sum::<f64>() + expected[output];
        assert!(
            (sum - prediction[output]).abs() < 1e-8,
            "{sum} {}",
            prediction[output]
        );
        own
    })
    .collect()
}

fn same(left: &Table, right: &Table, tolerance: f64) {
    assert_eq!(left.len(), right.len());
    for (left, right) in left.iter().zip(right) {
        assert_eq!(left.len(), right.len());
        for (a, b) in left.iter().zip(right) {
            assert!((a - b).abs() < tolerance, "{a} {b}");
        }
    }
}

fn rows(data: &Value) -> Table {
    read(&data["dataset"]["sources"][0]["array"]["values"])
}

/// `lib.Line` reads the first column only: its value is the slope times the distance to the
/// mean of the background, and the other columns have nothing. Without a penalty, the local
/// line of LIME is this line too.
#[test]
fn a_host_line_gives_its_slope() {
    let (data, toy) = (data(), toy("toy"));
    let record = hosted(&toy, json!([LINE]), &data, json!({})).unwrap();
    let x = rows(&data);
    for (method, kind) in [
        ("auto", "permutation_shap"),
        ("exact", "exact_shap"),
        ("kernel", "kernel_shap"),
        ("lime", "lime"),
        ("occlusion", "occlusion"),
    ] {
        let mut options =
            json!({"method": method, "background_indices": [2, 5, 7], "sample_indices": [9, 0]});
        if method == "lime" {
            options["lime_ridge"] = json!(0.0);
        }
        let answer = with_toys(&[&toy], || explain(&record, &data, options)).unwrap();
        assert_eq!(
            (&answer["kind"], &answer["rows"]["sample_indices"]),
            (&json!(kind), &json!([9, 0]))
        );
        assert_eq!(answer["additive"], kind.ends_with("shap"));
        assert_eq!(
            answer["rows"]["sample_ids"][1],
            data["dataset"]["sample_ids"][0]
        );
        assert_eq!(answer["feature_names"][3], "f3");
        let prediction: Table = read(&answer["prediction"]);
        let slope = (prediction[0][0] - prediction[1][0]) / (x[9][0] - x[0][0]);
        let center = (x[2][0] + x[5][0] + x[7][0]) / 3.0;
        let expected = [9, 0].map(|row| {
            let mut own = vec![0.0; 7];
            own[0] = slope * (x[row][0] - center);
            own
        });
        same(&attributions(&answer, 0), &expected.to_vec(), 1e-10);
    }
    let refused = with_toys(&[&toy], || {
        explain(&record, &data, json!({"method": "linear"}))
    });
    let refused = refused.unwrap_err();
    assert!(
        refused.contains("toy:lib.Line") && refused.contains("permutation"),
        "{refused}"
    );
}

/// Masks of one row share its slope and offset, even in a single prediction call.
#[test]
fn a_host_gets_the_masks_of_a_labelled_row_in_batches() {
    let (mut data, toy) = (data(), toy("toy"));
    let groups = (1..=12).map(|i| i.to_string()).collect::<Vec<_>>();
    data["dataset"]["groups"] = json!({"dtype": "<U2", "shape": [12], "values": groups});
    data["dataset"]["metadata"] =
        json!({"offset": (10..22).map(|i| i.to_string()).collect::<Vec<_>>()});
    let model = hosted(&toy, json!(["lib.Labelled"]), &data, json!({})).unwrap();
    let x = rows(&data);
    let center = (x[2][0] + x[5][0]) / 2.;
    for numbered in [false, true] {
        data["numbered_rows"] = json!(numbered);
        toy.calls.lock().unwrap().clear();
        let options = json!({"method": "permutation", "n_permutations": 4,
            "background_indices": [2, 5], "sample_indices": [9, 0]});
        let answer = with_toys(&[&toy], || explain(&model, &data, options)).unwrap();
        let values = attributions(&answer, 0);
        let expected: Table = read(&answer["expected_value"]);
        // s00 in group 10, s03 in group 1.
        for (i, row, slope) in [(0, 9, 10.), (1, 0, 4.)] {
            assert!((expected[i][0] - (slope * center + 10. + row as f64)).abs() < 1e-10);
            assert!((values[i][0] - slope * (x[row][0] - center)).abs() < 1e-10);
        }
        let predictions = calls(&toy, "predict");
        // One call on the original rows, then one per explained row.
        assert_eq!(predictions.len(), 3);
        for call in predictions {
            assert_eq!(call["rows"]["numbered_rows"] == true, numbered);
        }
    }
}

/// The coefficients of affine steps, also on the target, agree with the permutations.
#[test]
fn an_affine_pipeline_is_explained_by_its_coefficients() {
    let data = data();
    let scale = json!({"class": SCALE});
    let both = json!({"branch": [[scale], [{"class": SAVGOL, "params": {"window_length": 5, "polyorder": 2}}]]});
    for steps in [
        json!([scale, step(RIDGE_STEP)]),
        json!([{"y_processing": scale}, {"model": {"class": PLS, "params": {"n_components": 2}}}]),
        json!([both, {"merge": "features"}, step(RIDGE_STEP)]),
    ] {
        let record = run(steps, &data).unwrap();
        let line = explain(&record, &data, json!({})).unwrap();
        assert_eq!(
            (&line["kind"], &line["exactness"]),
            (&json!("linear_shap"), &json!("exact"))
        );
        assert_eq!(line["groups"].as_array().unwrap().len(), 7);
        let drawn = explain(&record, &data, json!({"method": "permutation"})).unwrap();
        same(&attributions(&line, 0), &attributions(&drawn, 0), 1e-7);
        same(
            &read(&line["expected_value"]),
            &read(&drawn["expected_value"]),
            1e-7,
        );
        // A group has the sum of its columns.
        let grouped = explain(&record, &data, json!({"group_ranges": [[1, 4]]})).unwrap();
        let sources = grouped["groups"]
            .as_array()
            .unwrap()
            .iter()
            .map(|group| group["source"].as_str().unwrap());
        assert_eq!(
            sources.collect::<Vec<_>>(),
            ["remainder", "ranges", "remainder", "remainder", "remainder"]
        );
        let summed = attributions(&line, 0);
        let summed = summed
            .iter()
            .map(|row| vec![row[0], row[1..4].iter().sum(), row[4], row[5], row[6]]);
        same(&attributions(&grouped, 0), &summed.collect(), 1e-8);
    }
}

#[test]
fn a_pipeline_that_is_not_affine_says_which_step() {
    let data = data();
    let record = run(json!([{"class": SNV}, step(RIDGE_STEP)]), &data).unwrap();
    let ask = |method: &str| {
        let mut options = json!({"method": method, "sample_indices": [1, 8], "n_background": 4});
        if method == "auto" {
            options["n_permutations"] = json!(60);
        }
        explain(&record, &data, options)
    };
    let (exact, drawn) = (ask("exact").unwrap(), ask("auto").unwrap());
    let kind = (&drawn["kind"], &drawn["exactness"]);
    assert_eq!(kind, (&json!("permutation_shap"), &json!("sampled")));
    let values = attributions(&exact, 0);
    let largest = values
        .concat()
        .into_iter()
        .map(f64::abs)
        .fold(0.0, f64::max);
    same(&values, &attributions(&drawn, 0), 0.1 * largest);
    assert_eq!(drawn, ask("auto").unwrap());
    let refused = ask("linear").unwrap_err();
    assert!(refused.contains("scatter.snv"), "{refused}");
}

/// The values of `exact`, from the definition of Shapley: each prediction is one of the stored
/// recipe, SNV included, for a raw spectrum with the hidden columns of a background row.
#[test]
fn the_values_explain_the_raw_spectra_through_the_complete_recipe() {
    let data = data();
    let record = run(json!([{"class": SNV}, step(RIDGE_STEP)]), &data).unwrap();
    let (x, background, explained) = (rows(&data), [2_usize, 5, 7], [9_usize, 0]);
    let options =
        json!({"method": "exact", "background_indices": background, "sample_indices": explained});
    let values = attributions(&explain(&record, &data, options).unwrap(), 0);
    let hybrids = explained.iter().flat_map(|row| {
        let of_mask = |mask: usize| background.map(|base| (mask, base));
        let x = &x;
        (0..1_usize << 7)
            .flat_map(of_mask)
            .map(move |(mask, base)| {
                let cell =
                    |column: usize| x[if mask >> column & 1 == 1 { *row } else { base }][column];
                (0..7).map(cell).collect::<Vec<_>>()
            })
    });
    let hybrids: Table = hybrids.collect();
    let ids = (0..hybrids.len()).map(|at| format!("h{at:04}"));
    let known = crate::pipeline_workflow::predict(
        &record,
        &request(json!({"x": hybrids, "sample_ids": ids.collect::<Vec<_>>()})),
        &library(),
        "hybrids",
    );
    let known: Table = read(&known.unwrap()["outputs"][0]["predictions"][0]["values"]);
    let factorial = |count: u32| (1..=count).product::<u32>() as f64;
    let expected = (0..2).map(|row| {
        let value = |mask: usize| {
            let first = (row * 128 + mask) * 3;
            known[first..first + 3]
                .iter()
                .map(|own| own[0])
                .sum::<f64>()
                / 3.0
        };
        let shapley = |column: usize| {
            let without = (0..128).filter(|mask| mask >> column & 1 == 0);
            let share = without.map(|mask: usize| {
                let size = mask.count_ones();
                let weight = factorial(size) * factorial(6 - size) / factorial(7);
                weight * (value(mask | 1 << column) - value(mask))
            });
            share.sum::<f64>()
        };
        (0..7).map(shapley).collect::<Vec<_>>()
    });
    same(&values, &expected.collect(), 1e-9);
}

/// A derivative answers far from every row for a spectrum with a step, and a notice says so.
#[test]
fn spectra_that_look_like_no_row_are_named() {
    let mut data = data();
    for (row, cells) in rows(&data).iter().enumerate() {
        let level = 3.0 * row as f64;
        let cells = cells.iter().map(|cell| cell / 100.0 + level);
        data["dataset"]["sources"][0]["array"]["values"][row] = json!(cells.collect::<Vec<_>>());
    }
    let derivative =
        json!({"class": SAVGOL, "params": {"window_length": 5, "polyorder": 2, "deriv": 1}});
    let far = |steps: Value| {
        let record = run(steps, &data).unwrap();
        let answer = explain(&record, &data, json!({"method": "permutation"})).unwrap();
        attributions(&answer, 0);
        let warnings: Vec<String> = read(&answer["warnings"]);
        warnings
            .iter()
            .any(|one| one.contains("none of your rows") && one.contains("`baseline`"))
    };
    let small =
        step(r#"{"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": 1e-6}}}"#);
    assert!(far(json!([derivative, small])));
    assert!(!far(json!([step(RIDGE_STEP)])));
}

/// The probabilities are explained, one output for each class, under the names of the classes.
#[test]
fn a_classifier_explains_its_probabilities() {
    let (mut data, toy) = (data(), toy("toy"));
    data["dataset"]["task_type"] = json!("classification");
    data["dataset"]["y"] = json!({"dtype": "<U5", "shape": [12],
        "values": (0..12).map(|row| if row < 6 { "wheat" } else { "maize" }).collect::<Vec<_>>()});
    let record = hosted(&toy, json!(["lib.Nearest"]), &data, json!({})).unwrap();
    let options = json!({"method": "exact", "output": "wheat"});
    let answer = with_toys(&[&toy], || explain(&record, &data, options)).unwrap();
    let refused =
        with_toys(&[&toy], || explain(&record, &data, json!({"method":"vip"}))).unwrap_err();
    assert!(refused.contains("classifier"), "{refused}");
    assert_eq!(answer["output_labels"], json!(["maize", "wheat"]));
    assert_eq!(
        answer["output"],
        json!({"index": 1, "label": "wheat", "space": "class_probability"})
    );
    let (maize, wheat) = (attributions(&answer, 0), attributions(&answer, 1));
    let opposite = maize
        .iter()
        .map(|row| row.iter().map(|value| -value).collect());
    same(&wheat, &opposite.collect(), 1e-12);
    let refused = with_toys(&[&toy], || {
        explain(&record, &data, json!({"output": "barley"}))
    });
    assert!(refused.unwrap_err().contains("wheat"));
}

/// A changed row keeps the group of the row that it comes from.
#[test]
fn a_branch_by_metadata_explains_each_row_in_its_group() {
    let mut data = data();
    let site = (0..12).map(|row| ["A", "B"][row % 2]).collect::<Vec<_>>();
    data["dataset"]["metadata"] = json!({"site": site, "unread": (0..12).collect::<Vec<_>>()});
    let by_site = json!({"branch": {"by_metadata": "site", "steps": {"A": [{"class": SNV}], "B": [{"class": SCALE}]}}});
    let record = run(
        json!([by_site, {"merge": "features"}, step(RIDGE_STEP)]),
        &data,
    )
    .unwrap();
    let answer = explain(&record, &data, json!({"method": "exact"})).unwrap();
    attributions(&answer, 0);
    let replay = crate::pipeline_workflow::predict(
        &record,
        &request(json!({"dataset": data})),
        &library(),
        "replay",
    )
    .unwrap();
    let block = &replay["outputs"][0]["predictions"][0];
    let ids: Vec<String> = read(&block["sample_ids"]);
    let known = ids
        .iter()
        .zip(read::<Table>(&block["values"]))
        .collect::<BTreeMap<_, _>>();
    let prediction: Table = read(&answer["prediction"]);
    for (id, value) in read::<Vec<String>>(&answer["rows"]["sample_ids"])
        .iter()
        .zip(prediction)
    {
        assert!((known[id][0] - value[0]).abs() < 1e-10);
    }
}

#[test]
fn a_wrong_option_says_what_to_change() {
    let data = data();
    let record = run(json!([step(RIDGE_STEP)]), &data).unwrap();
    for (options, words) in [
        (json!({"explainer": "tree"}), "explainer"),
        (json!({"method": "tree"}), "permutation"),
        (json!({"sample_indices": [12]}), "12 rows"),
        (json!({"background_indices": []}), "background_indices"),
        (
            json!({"group_width": 2, "group_ranges": [[0, 2]]}),
            "not both",
        ),
        (json!({"group_ranges": [[0, 3], [2, 5]]}), "shares columns"),
        (json!({"group_ranges": [[5, 9]]}), "7 columns"),
        (json!({"feature_names": ["a"]}), "1 names for 7"),
        (json!({"output": 1}), "no output 1"),
        (
            json!({"method": "linear", "baseline": "interpolate"}),
            "interpolate",
        ),
        (json!({"n_background": 0}), "n_background"),
        (json!({"group_width": 0}), "starts at 1"),
        (json!({"group_ranges": []}), "is empty"),
        (json!({"random_state": 1_u64 << 53}), "2^53"),
        (
            json!({"method": "kernel", "n_permutations": 4}),
            "n_coalitions",
        ),
        (
            json!({"method": "permutation", "n_coalitions": 50}),
            "n_permutations",
        ),
        (json!({"n_coalitions": 50}), "`kernel` and `lime`"),
    ] {
        let error = explain(&record, &data, options.clone()).unwrap_err();
        assert!(error.contains(words), "{options}: {error}");
    }
}

/// The summary is about the chosen target. One permutation gives no error, which is null.
#[test]
fn the_summary_follows_the_output() {
    let mut data = data();
    let y = rows(&data).into_iter().map(|row| [row[0], row[1] - row[2]]);
    data["dataset"]["y"] =
        json!({"dtype": "float64", "shape": [12, 2], "values": y.collect::<Vec<_>>()});
    data["dataset"]["target_names"] = json!(["a", "b"]);
    let record = run(
        json!([{"model": {"class": PLS, "params": {"n_components": 2}}}]),
        &data,
    )
    .unwrap();
    let options = |output: Value| {
        json!({"method": "permutation", "n_permutations": 1, "output": output,
            "sample_indices": [1, 4, 9], "background_indices": [0, 2, 3]})
    };
    let answer = explain(&record, &data, options(json!(1))).unwrap();
    let mean = |of: fn(f64) -> f64, output: usize| {
        let values = attributions(&answer, output);
        let one = |group| values.iter().map(|row| of(row[group])).sum::<f64>() / 3.0;
        vec![(0..7).map(one).collect::<Vec<_>>()]
    };
    let signed = vec![read(&answer["summary"]["mean_signed"])];
    same(&signed, &mean(|value| value, 1), 1e-12);
    assert!((signed[0][0] - mean(|value| value, 0)[0][0]).abs() > 1e-3);
    let absolute = vec![read(&answer["summary"]["mean_abs"])];
    same(&absolute, &mean(f64::abs, 1), 1e-12);
    let none = vec![vec![vec![Value::Null; 2]; 7]; 3];
    assert_eq!(answer["std_error"], json!(none));
    let named = explain(&record, &data, options(json!("b"))).unwrap();
    assert_eq!(named["summary"], answer["summary"]);
    for method in ["coefficients", "selectivity_ratio", "vip"] {
        let profile = |output: Value| {
            explain(&record, &data, json!({"method":method, "output":output})).unwrap()
        };
        let second = profile(json!("b"));
        assert_eq!(second["output"]["index"], 1);
        assert_eq!(second["values"], profile(json!(1))["values"]);
        assert_eq!(
            second["values"] == profile(json!("a"))["values"],
            method == "vip"
        );
    }
}

/// The command reads the model of a `.n4a` file.
#[test]
fn the_command_explains_an_archive() {
    let data = data();
    let record = run(json!([step(RIDGE_STEP)]), &data).unwrap();
    let folder = tempfile::tempdir().unwrap();
    let path = |name: &str| folder.path().join(name);
    let sealed = crate::n4a_owner_native::recipe_archive(&record, Default::default()).unwrap();
    std::fs::write(path("model.n4a"), sealed.archive_bytes()).unwrap();
    let request = json!({"dataset": data, "options": {"group_width": 3}});
    let request = crate::test_fixture::written(request);
    std::fs::write(path("input.json"), request.to_string()).unwrap();
    let mut command: Vec<std::ffi::OsString> = vec!["explain".into()];
    for (name, value) in [
        ("--input", path("input.json")),
        ("--archive", path("model.n4a")),
        ("--output", path("output.json")),
        ("--methods-library", library()),
        ("--run-id", "explain".into()),
    ] {
        command.extend([name.into(), value.into()]);
    }
    crate::archive_command::execute_archive_command(command.clone()).unwrap();
    let answer: Value =
        serde_json::from_slice(&std::fs::read(path("output.json")).unwrap()).unwrap();
    assert_eq!(
        answer,
        explain(&record, &data, json!({"group_width": 3})).unwrap()
    );
    let groups = answer["groups"].as_array().unwrap();
    assert_eq!(groups.len(), 3);
    assert_eq!(groups[2]["label"], "f6");

    std::fs::write(path("model.n4a"), b"PK").unwrap();
    let error = crate::archive_command::execute_archive_command(command)
        .unwrap_err()
        .to_string();
    assert!(error.contains("is not a model file of nirs4all"), "{error}");
}

/// Columns without a name have the one of their position on the axis.
#[test]
fn a_group_is_named_by_its_wavelengths() {
    let mut data = data();
    data["dataset"]["sources"][0]["feature_names"] = Value::Null;
    let record = run(json!([step(RIDGE_STEP)]), &data).unwrap();
    let source = &mut data["dataset"]["sources"][0];
    let axis = source["axes"][1].as_str().unwrap().to_owned();
    source["axis_units"] = json!({&axis: "nm"});
    source["axis_coordinates"] =
        json!({&axis: [1100.0, 1102.5, 1105.0, 1107.5, 1110.0, 1112.5, 1115.0]});
    let answer = explain(&record, &data, json!({"group_width": 4})).unwrap();
    let labels = answer["groups"].as_array().unwrap().iter();
    let labels = Vec::from_iter(labels.map(|group| &group["label"]));
    assert_eq!(labels, ["1100–1107.5", "1110–1115"]);
    assert_eq!(answer["axis"]["kind"], "wavelength");
    data["dataset"]["sources"][0]["axis_units"] = json!({});
    let answer = explain(&record, &data, json!({})).unwrap();
    assert_eq!(answer["axis"]["kind"], "feature_index");
}

#[test]
fn the_answer_names_the_model_and_ranks_the_columns() {
    let data = data();
    let mut ridge = step(RIDGE_STEP);
    ridge["name"] = json!("moisture");
    let model = run(json!([ridge]), &data).unwrap();
    let answer = explain(&model, &data, json!({"sample_indices":[2,1]})).unwrap();
    assert_eq!(answer["model_name"], "moisture");
    let summary = &answer["summary"];
    let importance: Vec<f64> = read(&summary["mean_abs"]);
    let order: Vec<usize> = read(&summary["order"]);
    assert_eq!(order.len(), importance.len());
    assert!(order
        .windows(2)
        .all(|pair| importance[pair[0]] >= importance[pair[1]]));
    let shares: Vec<f64> = read(&summary["shares"]);
    assert!((shares.iter().sum::<f64>() - 1.).abs() < 1e-12);
    assert_eq!(summary["base_value"], answer["expected_value"][0][0]);
    let predicted = crate::pipeline_workflow::predict(
        &model,
        &request(json!({"dataset":data})),
        &library(),
        "predict",
    )
    .unwrap();
    assert_eq!(predicted["model_name"], "moisture");
}

#[test]
fn a_package_uses_the_same_row_checks() {
    let data = data();
    let model = run(json!([step(RIDGE_STEP)]), &data).unwrap();
    for engine in ["shap", "lime"] {
        let options = json!({"engine":engine, "sample_indices":[1,1]});
        let refusal = explain(&model, &data, options).unwrap_err();
        assert!(refusal.contains("each row once"), "{refusal}");
    }
}

#[test]
fn explanation_figures_are_checked_before_opening_the_model() {
    for (options, reason) in [
        (
            json!({"method":"occlusion","visualizations":["waterfall"]}),
            "do not add up",
        ),
        (
            json!({"engine":"lime","visualizations":["force"]}),
            "do not add up",
        ),
        (
            json!({"method":"lime","visualizations":["spectral","force"]}),
            "do not add up",
        ),
        (json!({"visualizations":["pie"]}), "spectral"),
        (json!({"engine":"captum"}), "no engine `captum`"),
        (
            json!({"visualizations":["beeswarm"], "bin_aggregation":"median"}),
            "bin_aggregation is 'median'. Use one of sum, mean, sum_abs, mean_abs",
        ),
        (json!({"visualizations":["summary"]}), "Python package"),
        (json!({"visualizations":["force"]}), "Python package"),
        (
            json!({"visualizations":["waterfall"],"bin_size":{"waterfall":20},"bin_stride":{"waterfall":10}}),
            "disjoint",
        ),
        (
            json!({"visualizations":["waterfall"],"bin_aggregation":{"waterfall":"mean"}}),
            "disjoint",
        ),
    ] {
        let error = explain(&no_model(), &Value::Null, options).unwrap_err();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn explanation_figures_share_layout_except_for_waterfall_bins() {
    let data = data();
    let model = run(json!([step(RIDGE_STEP)]), &data).unwrap();
    let mut options = json!({
        "method":"linear", "visualizations":["spectral","waterfall"], "bin_size":2,
        "bin_stride":1, "bin_aggregation":"mean", "max_display":{"waterfall":2}
    });
    let answer = explain(&model, &data, options.clone()).unwrap();
    let figures = &answer["visualizations"];
    assert_eq!(
        figures["spectral"]["panels"][1]["series"][0]["height"]
            .as_array()
            .unwrap()
            .len(),
        6
    );
    let heights = &figures["waterfall"]["panels"][0]["series"][0]["height"];
    assert_eq!(heights.as_array().unwrap().len(), 2);
    assert!(answer.get("input_rows").is_none());
    options["bin_size"] = json!({"waterfall":2, "spectral":2});
    options["bin_stride"] = json!({"waterfall":2, "spectral":1});
    options["bin_aggregation"] = json!({"waterfall":"sum", "spectral":"mean"});
    options["include_rows"] = json!(true);
    let explicit = explain(&model, &data, options.clone()).unwrap();
    assert_eq!(explicit["visualizations"], *figures);
    options
        .as_object_mut()
        .unwrap()
        .retain(|key, _| key.starts_with("bin_") || key == "max_display");
    let asked = request(json!({"chart":"waterfall","options":options,"result":explicit}));
    let description = crate::charts::chart_json(&asked, "description").unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&description).unwrap(),
        figures["waterfall"]
    );
}

#[test]
fn fitted_importance_has_one_value_per_band_and_no_row_effects() {
    let data = data();
    let model = run(
        json!([{"class": SCALE}, {"model": {"class": PLS, "params": {"n_components": 2}}}]),
        &data,
    )
    .unwrap();
    let query = json!({"x":&rows(&data)[..2], "options":{"method":"vip"}, "sample_ids":["a","a"]});
    let error = crate::pipeline_workflow::explain(&model, &request(query), &library(), "ids");
    let error = error.unwrap_err();
    assert!(error.contains("unique"), "{error}");
    for method in ["vip", "selectivity_ratio", "coefficients"] {
        let answer = explain(&model, &data, json!({"method": method})).unwrap();
        assert_eq!(answer["kind"], method);
        assert_eq!(answer["values"].as_array().unwrap().len(), 7);
        assert!(answer.get("attributions").is_none());
    }
}

#[test]
fn fitted_importance_keeps_measured_and_model_columns_apart() {
    let data = data();
    let pca = json!({"class":"n4m:preprocessing.feature_selection.flexible_pca", "params":{"n_components":2}});
    let model = run(json!([pca, step(RIDGE_STEP)]), &data).unwrap();
    let sr = explain(
        &model,
        &data,
        json!({"method":"selectivity_ratio","visualizations":["spectral"]}),
    )
    .unwrap();
    assert_eq!(sr["axis"]["kind"], "model_feature");
    assert_eq!(sr["feature_names"], json!(["x0", "x1"]));
    assert_eq!(
        sr["visualizations"]["spectral"]["panels"][0]["x"]["label"],
        "Model feature"
    );
    let values = check_slopes(&model, &data);
    let grouped = explain(
        &model,
        &data,
        json!({"method":"coefficients","group_ranges":[[0,2]]}),
    )
    .unwrap();
    assert!(
        (grouped["values"][0].as_f64().unwrap() - (values[0].abs() + values[1].abs()) / 2.).abs()
            < 1e-12
    );
    let model = run(json!([{"class":SNV}, step(RIDGE_STEP)]), &data).unwrap();
    let coef = explain(
        &model,
        &data,
        json!({"method":"coefficients","sample_indices":[2,1]}),
    )
    .unwrap();
    assert_eq!(coef["settings"]["standardized"], true);
    assert_eq!(coef["rows"]["sample_ids"], json!(["s01", "s08"]));
    assert_eq!(coef["feature_names"][0], "f0");
    assert!(explain(&model, &data, json!({"method":"vip"}))
        .unwrap_err()
        .contains("vip"));
}

#[test]
fn fitted_importance_refuses_row_figures_and_stacks() {
    for name in ["waterfall", "beeswarm", "summary", "force"] {
        let options = json!({"method":"vip","visualizations":[name]});
        assert!(explain(&no_model(), &Value::Null, options)
            .unwrap_err()
            .contains("per sample"));
    }
    let data = data();
    let ridge = step(RIDGE_STEP);
    let steps =
        json!([{"branch":{"a":[ridge],"b":[{"class":SCALE},ridge]}},{"merge":"predictions"},ridge]);
    let model = run(steps, &data).unwrap();
    assert!(explain(&model, &data, json!({"method":"coefficients"}))
        .unwrap_err()
        .contains("stack"));
}

#[test]
fn fitted_importance_preserves_an_infinite_ratio() {
    let model = run(json!([step(RIDGE_STEP)]), &data()).unwrap();
    let x = json!([[1, 0, 0, 0, 0, 0, 0], [-1, 0, 0, 0, 0, 0, 0]]);
    let asked = json!({"x":x, "options":{"method":"selectivity_ratio","group_width":2}});
    let answer = crate::pipeline_workflow::explain(&model, &request(asked), &library(), "explain");
    let answer = answer.unwrap();
    assert_eq!(answer["values"], json!(["Infinity", 0., 0., 0.]));
    assert_eq!(answer["settings"]["non_finite_values"], 1);
    assert_eq!(answer["summary"]["order"][0], 0);
}

/// A matrix of a host, in a frame, gives the explanation of the same rows in JSON.
#[test]
fn a_matrix_is_explained_as_its_rows_in_json() {
    use dag_ml_data_crate::frame::{Array, Frame, Order};
    let data = data();
    let model = run(json!([{"class": SCALE}, step(RIDGE_STEP)]), &data).unwrap();
    let x = &rows(&data)[..3];
    let options = json!({"method": "coefficients"});
    let ask = |asked: &crate::request::Request| {
        crate::pipeline_workflow::explain(&model, asked, &library(), "explain").unwrap()
    };
    let in_json = request(json!({"x": x, "options": options}));
    let array = Array {
        name: "x".into(),
        shape: vec![3, 7],
        order: Order::Row,
        numbers: Some(x.concat().into()),
    };
    let frame = Frame {
        arrays: vec![array],
        ..Frame::default()
    };
    let fields = json!({"x": {"frame": 0}, "options": options});
    let in_a_frame = crate::request::Request::of_frames(fields, vec![(frame, vec![])]);
    assert_eq!(ask(&in_a_frame.unwrap().0), ask(&in_json));
}

fn check_slopes(model: &Trained, data: &Value) -> Vec<f64> {
    let coef = explain(model, data, json!({"method":"coefficients"})).unwrap();
    assert_eq!(coef["attribution_space"], "raw_input");
    let values: Vec<f64> = read(&coef["values"]);
    assert_eq!(values.len(), 7);
    let intercept = coef["settings"]["intercept"].as_f64().unwrap();
    let line = explain(model, data, json!({"method":"linear"})).unwrap();
    for (x, y) in rows(data).iter().zip(read::<Table>(&line["prediction"])) {
        let predicted = intercept + x.iter().zip(&values).map(|(x, b)| x * b).sum::<f64>();
        assert!((y[0] - predicted).abs() < 1e-8);
    }
    values
}

/// For independent signs a and b, X = (a, -a, b, -b) and y = 100 + 40a - 20b.
/// One PLS component splits each slope equally between a band and its opposite.
/// SNV leaves every row alone.
fn paired_bands() -> (Value, Value) {
    let mut data = data();
    let x = [
        [1, -1, 1, -1],
        [1, -1, -1, 1],
        [-1, 1, 1, -1],
        [-1, 1, -1, 1],
    ]
    .repeat(3);
    let source = &mut data["dataset"]["sources"][0];
    source["array"]["values"] = json!(x);
    source["array"]["shape"] = json!([12, 4]);
    source["feature_names"] = Value::Null;
    data["dataset"]["y"]["values"] = json!([120, 160, 40, 80].repeat(3));
    let pls =
        json!({"model":{"class":PLS,"params":{"n_components":1,"scale_x":false,"scale_y":false}}});
    (data, pls)
}

fn check_profile(answer: &Value, expected: [f64; 4]) {
    let values: [f64; 4] = read(&answer["values"]);
    for (a, b) in values.into_iter().zip(expected) {
        assert!((a - b).abs() < 1e-9, "{a} {b}");
    }
}

#[test]
fn fitted_importance_uses_the_original_target_unit() {
    let (mut data, pls) = paired_bands();
    let y: Vec<f64> = read(&data["dataset"]["y"]["values"]);
    let y = y.iter().map(|&v| [v / 10., v]).collect::<Vec<_>>();
    data["dataset"]["y"] = json!({"dtype":"float64","shape":[12,2],"values":y});
    data["dataset"]["target_names"] = json!(["small", "large"]);
    // The second step moves the intercept away from zero.
    let unit = json!({"class":"n4m:preprocessing.scaling.normalize","params":{"feature_min":0.0}});
    let model = run(json!([{"y_processing":[{"class":SCALE},unit]},pls]), &data).unwrap();
    let options = json!({"method":"coefficients","output":"large"});
    let answer = explain(&model, &data, options).unwrap();
    assert_eq!(answer["attribution_space"], "raw_input");
    assert!((answer["settings"]["intercept"].as_f64().unwrap() - 100.).abs() < 1e-9);
    check_profile(&answer, [20., -20., -10., 10.]);
}

#[test]
fn fitted_importance_keeps_the_scale_after_snv() {
    let (data, pls) = paired_bands();
    let scale = json!({"y_processing":{"class":SCALE}});
    let snv = json!({"class":SNV});
    for steps in [json!([snv, pls]), json!([snv, scale, pls])] {
        let model = run(steps, &data).unwrap();
        let profile = |method: &str| {
            let answer = explain(&model, &data, json!({"method":method})).unwrap();
            assert_eq!(answer["output"]["space"], "target");
            answer
        };
        // The sample variance of each sign is 12/11.
        let sd = (12.0_f64 / 11.).sqrt();
        // VIP is twice the absolute unit weight (2,-2,-1,1)/sqrt(10).
        // The score 2a - b explains 4/5 of a and 1/5 of b.
        let low = 2.0 / 10f64.sqrt();
        check_profile(&profile("vip"), [2. * low, 2. * low, low, low]);
        check_profile(&profile("selectivity_ratio"), [4., 4., 0.25, 0.25]);
        check_profile(
            &profile("coefficients"),
            [20., -20., -10., 10.].map(|v| v * sd),
        );
    }
}

#[test]
fn fitted_importance_names_a_log_target() {
    let (mut data, pls) = paired_bands();
    let toy = toy("toy");
    // log(y) = 2 + 2a - b.
    let y = [3., 5., -1., 1.].map(f64::exp);
    data["dataset"]["y"]["values"] = json!(y.repeat(3));
    let answer = with_toys(&[&toy], || {
        let model = run(json!([{"y_processing":"lib.Log"},pls]), &data).unwrap();
        explain(&model, &data, json!({"method":"coefficients"})).unwrap()
    });
    assert_eq!(answer["output"]["space"], "transformed_target");
    assert!((answer["settings"]["intercept"].as_f64().unwrap() - 2.).abs() < 1e-9);
    assert!(answer["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap().contains("transformed target")));
    check_profile(&answer, [1., -1., -0.5, 0.5]);
}
