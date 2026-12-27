//! The chart steps of a recipe: each one shows the rows that its next step receives in the
//! final fit, and changes nothing. The expected numbers are computed here from the dataset.
use super::*;
use crate::charts::{Chart, Color, Marks};

const NOISE: &str = "n4m:augmentation.noise.multiplicative_noise";
const Y_OUTLIER: &str = "n4m:filters.y_outlier";

fn drawn(steps: Value, data: &Value) -> Value {
    let record = json!({
        "dataset": data, "charts": true,
        "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps},
    });
    let sources = data["dataset"]["sources"].as_array().unwrap().len();
    let source = if sources == 1 { "spectra" } else { "" };
    run_pipeline(&record, source, &library(), "dsl-test").unwrap()
}

fn charts(run: &Value) -> Vec<Chart> {
    let charts = run["charts"].as_array().expect("the charts of the run");
    let read = |chart: &Value| serde_json::from_value(chart["description"].clone()).unwrap();
    charts.iter().map(read).collect()
}

fn notices(run: &Value) -> String {
    run["results"]["manifest"]["run"]["notices"].to_string()
}

/// The lines of a panel with this colour, or of every colour, by sample.
fn lines(chart: &Chart, panel: usize, color: Option<&str>) -> BTreeMap<String, Vec<f64>> {
    let mut found = BTreeMap::new();
    for series in &chart.panels[panel].series {
        let own = matches!(&series.color, Color::Category(name) if Some(name.as_str()) == color);
        if let (Marks::Lines { y, .. }, true) = (&series.marks, own || color.is_none()) {
            for (name, line) in series.names.iter().zip(y) {
                let line = line.iter().map(|cell| cell.unwrap()).collect();
                assert!(
                    found.insert(name.clone(), line).is_none(),
                    "{name} comes twice"
                );
            }
        }
    }
    found
}

fn heights(chart: &Chart, at: usize) -> usize {
    let bars = chart.panels[0]
        .series
        .iter()
        .filter_map(|series| match &series.marks {
            Marks::Bars { x, .. } => Some(x.iter().filter(|x| **x == at as f64).count()),
            _ => None,
        });
    bars.sum()
}

fn ids(data: &Value) -> Vec<String> {
    serde_json::from_value(data["dataset"]["sample_ids"].clone()).unwrap()
}

fn rows(data: &Value, source: usize) -> Vec<Vec<f64>> {
    let values = &data["dataset"]["sources"][source]["array"]["values"];
    serde_json::from_value(values.clone()).unwrap()
}

fn spread(values: &[f64]) -> (f64, f64) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let squares = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>();
    (mean, (squares / values.len() as f64).sqrt())
}

fn snv(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let line = |row: &Vec<f64>| {
        let (mean, spread) = spread(row);
        row.iter().map(|value| (value - mean) / spread).collect()
    };
    rows.iter().map(line).collect()
}

/// Every column scaled by the rows for which `trains` is true.
fn scale(rows: &[Vec<f64>], trains: &[bool]) -> Vec<Vec<f64>> {
    let mut scaled = rows.to_vec();
    for column in 0..rows[0].len() {
        let own = rows.iter().zip(trains).filter(|(_, trains)| **trains);
        let (mean, spread) = spread(&own.map(|(row, _)| row[column]).collect::<Vec<_>>());
        for row in &mut scaled {
            row[column] = (row[column] - mean) / spread;
        }
    }
    scaled
}

fn check(found: &BTreeMap<String, Vec<f64>>, ids: &[String], expected: &[Vec<f64>]) {
    assert_eq!(found.len(), ids.len());
    for (id, line) in ids.iter().zip(expected) {
        for (a, b) in found[id].iter().zip(line) {
            assert!((a - b).abs() < 1e-9, "{id}: {a} is not {b}");
        }
        assert_eq!(found[id].len(), line.len());
    }
}

fn model() -> Value {
    json!({"model": {"class": RIDGE}})
}

/// The training did the same with and without the charts.
fn same_training(drawn: &Value, plain: &Value) {
    assert_eq!(drawn["config"], plain["config"]);
    assert_eq!(oof(drawn), oof(plain));
    let (a, b) = (&drawn["training_outcome"], &plain["training_outcome"]);
    for key in ["score_set", "outcome_fingerprint", "lineage"] {
        assert_eq!(a[key], b[key], "{key}");
    }
    assert_eq!(
        drawn["results"]["predictions"],
        plain["results"]["predictions"]
    );
    assert_eq!(predict(drawn), predict(plain));
}

#[test]
fn a_chart_shows_the_rows_of_the_step_before_it_in_the_final_fit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let mut trains = [true; 12];
    for row in [4, 9] {
        data["dataset"]["partitions"]["values"][row] = json!("test");
        data["fold_ids"][row] = Value::Null;
        trains[row] = false;
    }
    let steps = json!([
        "chart_2d",
        SNV,
        "chart_2d",
        SCALE,
        "chart_2d",
        model(),
        "chart_3d"
    ]);
    let run_drawn = drawn(steps, &data);
    let plain = run(json!([SNV, SCALE, model()]), &data).unwrap();
    same_training(&run_drawn, &plain);
    assert!(plain["charts"].is_null());
    let (charts, ids, raw) = (charts(&run_drawn), ids(&data), rows(&data, 0));
    assert_eq!(charts.len(), 4);
    let (after_snv, scaled) = (snv(&raw), scale(&snv(&raw), &trains));
    for (chart, expected) in charts.iter().zip([&raw, &after_snv, &scaled, &scaled]) {
        assert_eq!(chart.panels.len(), 1);
        assert_eq!(chart.panels[0].title, "spectra (12 samples × 7 features)");
        check(&lines(chart, 0, None), &ids, expected);
    }
    // The model file and the results have no spectra of a chart.
    assert!(run_drawn["results"]["manifest"].to_string().len() < 40_000);
}

#[test]
fn a_chart_after_a_choice_shows_the_winner() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let raw = rows(&data, 0);
    let mut winners = BTreeSet::new();
    for choices in [[Value::Null, json!(SNV)], [json!(SNV), Value::Null]] {
        let choice = json!({"_or_": choices.clone()});
        let run_drawn = drawn(json!([choice, "chart_2d", model()]), &data);
        let plain = run(json!([choice, model()]), &data).unwrap();
        same_training(&run_drawn, &plain);
        let won = selected(&run_drawn);
        winners.insert(won);
        let expected = match choices[won].is_null() {
            true => raw.clone(),
            false => snv(&raw),
        };
        check(
            &lines(&charts(&run_drawn)[0], 0, None),
            &ids(&data),
            &expected,
        );
    }
    assert_eq!(winners.len(), 2, "each place in the choice won once");
}

#[test]
fn each_source_and_each_branch_has_its_panel() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let two = super::sources::two();
    let run_drawn = drawn(json!([SNV, "chart_2d", model()]), &two);
    let chart = &charts(&run_drawn)[0];
    let titles = chart.panels.iter().map(|panel| panel.title.as_str());
    let expected = [
        "swir (12 samples × 3 features)",
        "nir (12 samples × 4 features)",
    ];
    assert_eq!(titles.collect::<Vec<_>>(), expected);
    for source in 0..2 {
        let own = &two["dataset"]["sources"][source]["sample_ids"];
        let own: Vec<String> = serde_json::from_value(own.clone()).unwrap();
        check(&lines(chart, source, None), &own, &snv(&rows(&two, source)));
    }
    let branch = json!({"branch": {"flat": [SNV], "wide": [SCALE]}});
    let steps = json!([branch, "chart_2d", {"merge": "features"}, "chart_2d", model()]);
    let run_drawn = drawn(steps, &data());
    let charts = charts(&run_drawn);
    let (raw, ids) = (rows(&data(), 0), ids(&data()));
    assert_eq!(charts[0].panels.len(), 2);
    assert!(charts[0].panels[0].title.starts_with("flat"));
    check(&lines(&charts[0], 0, None), &ids, &snv(&raw));
    check(&lines(&charts[0], 1, None), &ids, &scale(&raw, &[true; 12]));
    let joined = snv(&raw).into_iter().zip(scale(&raw, &[true; 12]));
    let joined = joined.map(|(a, b)| [a, b].concat()).collect::<Vec<_>>();
    let found = charts[1].panels.iter().enumerate();
    let mut whole: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (panel, _) in found {
        for (id, line) in lines(&charts[1], panel, None) {
            whole.entry(id).or_default().extend(line);
        }
    }
    check(&whole, &ids, &joined);
}

/// `data` with one target that is far from the others.
fn with_outlier() -> (Value, String) {
    let mut data = data();
    data["dataset"]["y"]["values"][5] = json!(1000.0);
    let id = ids(&data)[5].clone();
    (data, id)
}

#[test]
fn the_removed_rows_and_the_copies_are_known() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (data, outlier) = with_outlier();
    let exclude = json!({"exclude": {"class": Y_OUTLIER}});
    let copies = json!({"sample_augmentation": {"transformers": [NOISE], "count": 2}});
    let steps = json!([
        "fold_chart", exclude, "chart_2d", {"chart_2d": {"include_excluded": true}},
        {"chart_2d": {"highlight_excluded": true}}, "exclusion_chart", copies, "augment_chart",
        "augment_details_chart", "fold_chart", "y_chart", SNV, "augment_chart",
        "spectral_distribution", model()
    ]);
    let run_drawn = drawn(steps, &data);
    let plain = run(json!([exclude, copies, SNV, model()]), &data).unwrap();
    same_training(&run_drawn, &plain);
    let (charts, raw, ids) = (charts(&run_drawn), rows(&data, 0), ids(&data));
    assert_eq!(charts.len(), 11, "{}", notices(&run_drawn));
    // Without the removed row, with it, and with it in a colour of its own.
    let kept = lines(&charts[1], 0, None);
    assert_eq!(kept.len(), 11);
    assert!(!kept.contains_key(&outlier));
    check(&lines(&charts[2], 0, None), &ids, &raw);
    let red = lines(&charts[3], 0, Some("excluded"));
    check(&red, std::slice::from_ref(&outlier), &raw[5..6]);
    let points = charts[4].panels[0]
        .series
        .iter()
        .map(|series| match &series.marks {
            Marks::Points { x, .. } => (x.len(), series.names.clone()),
            _ => panic!("points"),
        });
    let points = points.collect::<Vec<_>>();
    assert_eq!((points[0].0, &points[1].1), (11, &vec![outlier.clone()]));
    assert!(charts[4].panels[0]
        .title
        .starts_with("1 of 12 rows removed"));
    // Two copies of each of the 11 rows that stay.
    for chart in [&charts[5], &charts[9]] {
        assert!(chart.panels[0].title.contains("(11 originals, 22 copies)"));
        assert_eq!(lines(chart, 0, Some("original")).len(), 11);
        assert_eq!(lines(chart, 0, Some("copy")).len(), 22);
    }
    let originals = lines(&charts[9], 0, Some("original"));
    for (id, line) in ids.iter().zip(snv(&raw)).filter(|(id, _)| **id != outlier) {
        check(
            &BTreeMap::from([(id.clone(), originals[id].clone())]),
            std::slice::from_ref(id),
            &[line],
        );
    }
    let details = charts[6].panels.iter().map(|panel| panel.title.as_str());
    let expected = [
        "spectra originals (11 samples)",
        "spectra multiplicative_noise (22 copies)",
    ];
    assert_eq!(details.collect::<Vec<_>>(), expected);
    // Each fold trains on 8 rows. The first chart stands before both steps. The outlier is in
    // the training rows of two folds, and in the validation rows of the third one.
    let bars = |chart: &Chart| (0..6).map(|at| heights(chart, at)).collect::<Vec<_>>();
    assert_eq!(bars(&charts[0]), [8, 4, 8, 4, 8, 4]);
    let mut trained = bars(&charts[7]);
    assert_eq!(
        trained.iter().skip(1).step_by(2).collect::<Vec<_>>(),
        [&4, &4, &4]
    );
    trained = trained.into_iter().step_by(2).collect();
    trained.sort();
    assert_eq!(trained, [21, 21, 24]);
}

#[test]
fn a_run_says_which_chart_it_does_not_draw() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let recipe = |refit: bool, steps: Value| {
        let record = json!({
            "dataset": data, "charts": true,
            "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps, "refit": refit},
        });
        run_pipeline(&record, "", &library(), "dsl-test").unwrap()
    };
    let made = recipe(false, json!(["chart_2d", SNV, "chart_2d", model()]));
    assert_eq!(charts(&made).len(), 1);
    assert!(
        notices(&made).contains("`refit: false`"),
        "{}",
        notices(&made)
    );
    let made = recipe(true, json!([SNV, "augment_chart", model()]));
    assert_eq!(charts(&made).len(), 0);
    assert!(notices(&made).contains("no step before it makes copies"));
}

#[test]
fn a_metadata_column_gives_the_colours_of_the_folds() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let sites = (0..12).map(|i| ["A", "B", "C"][i % 3]);
    data["dataset"]["metadata"] = json!({"site": sites.collect::<Vec<_>>()});
    let made = drawn(json!([SNV, "fold_site", model()]), &data);
    let names = charts(&made)[0]
        .legend
        .iter()
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    assert_eq!(names, ["B", "C", "A"]);
}

#[test]
fn a_run_records_the_shape_of_each_step() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let branch = json!({"branch": {"flat": [SNV], "wide": [SCALE]}});
    let steps = json!([branch, {"merge": "features"}, model()]);
    let made = run(steps, &data()).unwrap();
    let shapes = &made["results"]["manifest"]["run"]["shapes"];
    let expected = json!({
        "transform:compat.0": [12, 7], "transform:compat.1": [12, 7], "merge:compat.2": [12, 14],
    });
    assert_eq!(shapes, &expected);
}

fn described(name: &str, result: &Value, dataset: Option<&Value>, options: Value) -> Chart {
    let request = json!({"chart": name, "result": result, "dataset": dataset, "options": options});
    crate::charts::describe(&serde_json::from_value(request).unwrap()).unwrap()
}

#[test]
fn a_run_gives_its_diagram_its_branches_and_its_removed_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (data, outlier) = with_outlier();
    let exclude = json!({"exclude": {"class": Y_OUTLIER}});
    let branch = json!({"branch": {"flat": [SNV, model()], "wide": [SCALE, model()]}});
    let made = run(
        json!([exclude, branch, {"merge": "predictions"}, model()]),
        &data,
    )
    .unwrap();

    let shown = described("exclusion_chart", &made, Some(&data), json!({}));
    let title = &shown.panels[0].title;
    assert!(title.starts_with("1 of 12 rows removed"), "{title}");
    assert_eq!(shown.panels[0].series[1].names, [outlier]);

    let shown = described("pipeline_diagram", &made, None, json!({}));
    let series = &shown.panels[0].series[0];
    let (Marks::Boxes { texts, links, .. }, Color::Categories(kinds)) =
        (&series.marks, &series.color)
    else {
        panic!("boxes")
    };
    let count = |kind: &str| kinds.iter().filter(|own| *own == kind).count();
    let counts = ["data", "exclusion", "preprocessing", "model"].map(count);
    assert_eq!(counts, [1, 1, 2, 3], "{texts:?}");
    let at = |start: &str| {
        texts
            .iter()
            .position(|lines| lines[0].starts_with(start))
            .unwrap()
    };
    let (flat, last) = (at("flat: snv"), texts.len() - 1);
    assert_eq!(texts[flat][1], "11 rows × 7 columns");
    assert!(links.contains(&[at("y_outlier"), flat]), "{links:?}");
    let own = made["results"]["predictions"].as_array().unwrap();
    let node = &series.names[last];
    let test = own.iter().find(|row| {
        row["partition"] == "test" && row["model_id"] == **node && row["fold_id"] == "final"
    });
    if let Some(test) = test {
        let score = format!("{:.4} [test]", test["test_score"].as_f64().unwrap());
        assert!(texts[last].last().unwrap().contains(&score), "{texts:?}");
    }

    let options = json!({"partition": "val", "scope": "cv"});
    let shown = described("branch_summary", &made, None, options);
    assert_eq!(
        shown.panels[0].y.categories.as_ref().unwrap(),
        &["flat", "wide"]
    );
    let Marks::Cells { texts } = &shown.panels[0].series[0].marks else {
        panic!("a table")
    };
    assert_eq!(
        [&texts[0][0], &texts[1][0]],
        ["3", "3"],
        "one score for each fold"
    );
    let Color::Values(values) = &shown.panels[0].series[0].color else {
        panic!("coloured by score")
    };
    let folds = own.iter().filter(|row| {
        row["partition"] == "val"
            && ["fold0", "fold1", "fold2"]
                .map(Value::from)
                .contains(&row["fold_id"])
    });
    let scores = folds
        .map(|row| row["val_score"].as_f64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(scores.len(), 9, "two branches and the model after them");
    for branch in values.chunks(5) {
        let [mean, low, high] = [1, 3, 4].map(|column| branch[column].unwrap());
        assert!(scores.contains(&low) && scores.contains(&high));
        let middle = 3.0 * mean - low - high;
        assert!(
            scores.iter().any(|score| (score - middle).abs() < 1e-9),
            "{middle}"
        );
    }
}

/// The run ranks its models by RMSE, and the diagram shows R² when it is asked.
#[test]
fn a_diagram_shows_the_groups_of_a_split_and_the_metric_of_the_call() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let sites = (0..12).map(|i| ["A", "B"][i % 2]);
    data["dataset"]["metadata"] = json!({"site": sites.collect::<Vec<_>>()});
    for row in 8..12 {
        data["dataset"]["partitions"]["values"][row] = json!("test");
        data["fold_ids"][row] = Value::Null;
    }
    let steps = json!({"A": [SNV, SCALE], "B": [SCALE]});
    let by_site = json!({"branch": {"by_metadata": "site", "steps": steps}});
    let made = run(json!([by_site, {"merge": "features"}, model()]), &data).unwrap();
    let shown = described("pipeline_diagram", &made, None, json!({"metric": "r2"}));
    let Marks::Boxes { texts, links, .. } = &shown.panels[0].series[0].marks else {
        panic!("boxes")
    };
    let names = texts.iter().skip(1).map(|lines| lines[0].as_str());
    let names = names.collect::<Vec<_>>();
    let at = |start: &str| {
        1 + names
            .iter()
            .position(|name| name.starts_with(start))
            .unwrap()
    };
    assert_eq!(
        names.len(),
        5,
        "three steps, the join and the model: {names:?}"
    );
    let (join, last) = (at("join"), texts.len() - 1);
    let (snv, first, alone) = (at("site A: snv"), 1 + at("site A: snv"), at("site B: "));
    assert!(names[first - 1].starts_with("site A: "), "{names:?}");
    let mut links = links.clone();
    links.sort_unstable();
    let mut expected = vec![
        [0, snv],
        [0, alone],
        [snv, first],
        [first, join],
        [alone, join],
        [join, last],
    ];
    expected.sort_unstable();
    assert_eq!(links, expected);

    let rows = made["results"]["predictions"].as_array().unwrap();
    let r2 = |partition: &str, fold: &str| {
        let of = |row: &&Value| row["partition"] == partition && row["fold_id"] == fold;
        let row = rows.iter().find(of).unwrap();
        let [truth, predicted] = ["y_true", "y_pred"]
            .map(|name| serde_json::from_value::<Vec<f64>>(row[name].clone()).unwrap());
        let mean = truth.iter().sum::<f64>() / truth.len() as f64;
        let total = truth.iter().map(|y| (y - mean).powi(2)).sum::<f64>();
        let pairs = truth.iter().zip(&predicted);
        1.0 - pairs.map(|(y, p)| (y - p).powi(2)).sum::<f64>() / total
    };
    let expected = format!(
        "r2 {:.4} [val], {:.4} [test]",
        r2("val", "avg"),
        r2("test", "final")
    );
    assert_eq!(texts[last].last().unwrap(), &expected);
}

/// A target chart after a scaler has the targets that the model learns, also for the test rows.
#[test]
fn a_target_chart_shows_the_targets_after_the_steps_before_it() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let y = Vec::from_iter((0..12).map(|row| 0.123 + 3.0 * row as f64));
    data["dataset"]["y"]["values"] = json!(y);
    for row in [2, 7] {
        data["dataset"]["partitions"]["values"][row] = json!("test");
        data["fold_ids"][row] = Value::Null;
    }
    let steps = json!(["y_chart", {"y_processing": {"class": SCALE}}, "y_chart", model()]);
    let run_drawn = drawn(steps, &data);
    let plain = json!([{"y_processing": {"class": SCALE}}, model()]);
    same_training(&run_drawn, &run(plain, &data).unwrap());
    let trained = Vec::from_iter(
        (0..12)
            .filter(|row| ![2, 7].contains(row))
            .map(|row| y[row]),
    );
    let (mean, spread) = spread(&trained);
    let scaled = Vec::from_iter(y.iter().map(|value| (value - mean) / spread));
    for (chart, expected) in charts(&run_drawn).iter().zip([&y, &scaled]) {
        let names = chart.panels[0].x.categories.as_ref().unwrap();
        let found = names.iter().map(|name| name.parse::<f64>().unwrap());
        let found = found.collect::<Vec<_>>();
        assert_eq!(found.len(), 12);
        for (found, expected) in found.iter().zip(expected) {
            assert!((found - expected).abs() < 1e-12, "{found} {expected}");
        }
    }
}

/// The rows that validate have their own panel, apart from the test rows.
#[test]
fn a_distribution_has_the_folds_of_the_run_and_a_chart_the_copies_before_it() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    data["dataset"]["partitions"]["values"][11] = json!("test");
    let split = json!({"class": "n4m:splitters.kennard_stone", "params": {"test_size": 0.25}});
    let steps = json!([{"split": split}, "spectral_distribution", model()]);
    let run_drawn = drawn(steps, &data);
    let folds = &run_drawn["training_outcome"]["effective_plan"]["fold_set"]["folds"];
    let validation: Vec<String> =
        serde_json::from_value(folds[0]["validation_sample_ids"].clone()).unwrap();
    let chart = &charts(&run_drawn)[0];
    let titles = chart.panels.iter().map(|panel| panel.title.as_str());
    let count = validation.len();
    let own = format!("spectra, fold 1 ({} train, {count} validation)", 11 - count);
    let expected = [own.as_str(), "spectra, test rows (11 train, 1 test)"];
    assert_eq!(titles.collect::<Vec<_>>(), expected);
    let (ids, raw) = (ids(&data), rows(&data, 0));
    let own = ids
        .iter()
        .zip(&raw)
        .filter(|(id, _)| validation.contains(id));
    let first = own.map(|(_, row)| row[0]).collect::<Vec<_>>();
    let series = &chart.panels[0].series;
    let mean = series.iter().filter_map(|series| match &series.marks {
        Marks::Lines { y, .. } => y[0][0],
        _ => None,
    });
    let mean = mean.collect::<Vec<_>>();
    assert!((mean[1] - spread(&first).0).abs() < 1e-12, "{mean:?}");

    // Between two augmentations, the copies of the first one only.
    let copies = json!({"sample_augmentation": {"transformers": [NOISE], "count": 1}});
    let steps = json!([
        copies,
        "augment_chart",
        SCALE,
        "augment_chart",
        copies,
        "augment_chart",
        model()
    ]);
    let run_drawn = drawn(steps, &data);
    let charts = charts(&run_drawn);
    let copied = |chart: &Chart| lines(chart, 0, Some("copy")).len();
    assert_eq!(charts.iter().map(copied).collect::<Vec<_>>(), [11, 11, 22]);
    let before = lines(&charts[0], 0, None);
    let (names, before): (Vec<_>, Vec<_>) = before.into_iter().unzip();
    let trains = vec![true; names.len()];
    check(
        &lines(&charts[1], 0, None),
        &names,
        &scale(&before, &trains),
    );
}
