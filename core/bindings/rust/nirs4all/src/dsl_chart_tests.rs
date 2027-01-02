//! The chart steps of a recipe: each one shows the rows that its next step receives in the
//! final fit, and changes nothing. The expected numbers are computed here from the dataset.
use super::*;
use crate::charts::{Chart, ChartRequest, Color, Marks};
use crate::test_fixture::request;
use crate::test_results::{line_score, numbers};

const NOISE: &str = "n4m:augmentation.noise.multiplicative_noise";
const Y_OUTLIER: &str = "n4m:filters.y_outlier";

fn drawn(steps: Value, data: &Value) -> Run {
    let record = json!({
        "dataset": data, "charts": true,
        "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps},
    });
    let sources = data["dataset"]["sources"].as_array().unwrap().len();
    let source = if sources == 1 { "spectra" } else { "" };
    crate::test_results::run(&record, source, &library(), "dsl-test").unwrap()
}

fn charts(run: &Run) -> Vec<Chart> {
    let read = |chart: &Value| serde_json::from_value(chart["description"].clone()).unwrap();
    run.0.runs[0].charts.iter().map(read).collect()
}

fn notices(run: &Run) -> String {
    run.store().run.notices.join("\n")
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
fn same_training(drawn: &Run, plain: &Run) {
    assert_eq!(drawn.config, plain.config);
    assert_eq!(oof(drawn), oof(plain));
    let (a, b) = (
        drawn.outcome.as_ref().unwrap(),
        plain.outcome.as_ref().unwrap(),
    );
    assert_eq!(json!(a.score_set), json!(b.score_set));
    assert_eq!(a.outcome_fingerprint, b.outcome_fingerprint);
    assert_eq!(a.lineage, b.lineage);
    assert_eq!(drawn.lines(json!({})), plain.lines(json!({})));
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
    assert!(plain.0.runs[0].charts.is_empty());
    let (charts, ids, raw) = (charts(&run_drawn), ids(&data), rows(&data, 0));
    assert_eq!(charts.len(), 4);
    let (after_snv, scaled) = (snv(&raw), scale(&snv(&raw), &trains));
    let steps = [
        "",
        " after snv",
        " after snv>standard_scale",
        " after snv>standard_scale",
    ];
    let expected = [&raw, &after_snv, &scaled, &scaled].into_iter().zip(steps);
    for (chart, (expected, steps)) in charts.iter().zip(expected) {
        assert_eq!(chart.panels.len(), 1);
        let title = format!("spectra{steps} (12 samples × 7 features)");
        assert_eq!(chart.panels[0].title, title);
        check(&lines(chart, 0, None), &ids, expected);
    }
    // The results name the charts, without their spectra.
    let mut extra = run_drawn.store().run.extra.clone();
    let spectra = json!({"keyword": "chart_2d", "chart": "spectra", "column": null});
    let last = json!({"keyword": "chart_3d", "chart": "spectra", "column": null});
    assert_eq!(
        extra.remove("charts").unwrap(),
        json!([spectra, spectra, spectra, last])
    );
    assert_eq!(extra, plain.store().run.extra);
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
        "swir after snv (12 samples × 3 features)",
        "nir after snv (12 samples × 4 features)",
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
        crate::test_results::run(&record, "", &library(), "dsl-test").unwrap()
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
    let shapes = &made.store().run.extra["shapes"];
    let expected = json!({
        "transform:compat.0": [12, 7], "transform:compat.1": [12, 7], "merge:compat.2": [12, 14],
    });
    assert_eq!(shapes, &expected);
}

/// A chart of the results of a run.
fn described(name: &str, run: &Run, options: Value) -> Chart {
    let asked = json!({"what": "chart", "name": name, "options": options});
    serde_json::from_value(run.ask(json!([]), asked).unwrap().record).unwrap()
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

    let asked = request(json!({"chart": "exclusion_chart", "dataset": data}));
    let alone = crate::charts::chart_json(&asked, "description").unwrap_err();
    assert!(alone.contains("the result of a run beside"), "{alone}");
    let asked = ChartRequest::read(&asked).unwrap();
    let shown = crate::charts::describe(&asked, Some(&made.0.results())).unwrap();
    let title = &shown.panels[0].title;
    assert!(title.starts_with("1 of 12 rows removed"), "{title}");
    assert_eq!(shown.panels[0].series[1].names, [outlier]);
    // A program that holds no results names their folder.
    let folder = tempfile::tempdir().unwrap();
    let folder = folder.path().join("run");
    crate::run_folder::save(&made.0, &folder).unwrap();
    let asked = json!({"chart": "exclusion_chart", "dataset": data, "results": folder});
    let stored = crate::charts::chart_json(&request(asked), "description").unwrap();
    assert_eq!(serde_json::from_slice::<Chart>(&stored).unwrap(), shown);

    let shown = described("pipeline_diagram", &made, json!({}));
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
    let score = format!("rmse {:.4} [cv]", made.score("cv.rmse"));
    assert_eq!(texts[last].last(), Some(&score));

    let shown = described("branch_summary", &made, json!({"folds": true}));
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
    for (branch, values) in ["flat", "wide"].into_iter().zip(values.chunks(5)) {
        let scores = ["fold0", "fold1", "fold2"].map(|fold| {
            let line = made.line(json!({"branch": [branch], "partition": "cv", "fold": fold}));
            line_score(made.store(), &line, "rmse").unwrap()
        });
        let [mean, low, high] = [1, 3, 4].map(|column| values[column].unwrap());
        assert!((mean - scores.iter().sum::<f64>() / 3.0).abs() < 1e-12);
        assert_eq!(low, scores.into_iter().fold(f64::INFINITY, f64::min));
        assert_eq!(high, scores.into_iter().fold(0.0, f64::max));
    }
}

#[test]
fn a_diagram_shows_the_groups_of_a_split_and_the_scores_of_the_model() {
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
    let shown = described("pipeline_diagram", &made, json!({}));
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

    let rmse = |partition: &str, fold: &str| {
        let line = made.line(json!({"partition": partition, "fold": fold}));
        let [truth, predicted] = ["measured", "predicted"].map(|name| numbers(&line[name]));
        let pairs = truth.iter().zip(&predicted);
        (pairs.map(|(y, p)| (y - p).powi(2)).sum::<f64>() / truth.len() as f64).sqrt()
    };
    let expected = format!(
        "rmse {:.4} [cv], {:.4} [test]",
        rmse("cv", "folds"),
        rmse("test", "refit")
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
    let outcome = json!(run_drawn.outcome.as_deref());
    let folds = &outcome["effective_plan"]["fold_set"]["folds"];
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

    // The copies are no measured spectra: the numbers are those of the 11 training rows.
    let copies = json!({"sample_augmentation": {"transformers": [NOISE], "count": 1}});
    let run_drawn = drawn(json!([copies, "spectral_distribution", model()]), &data);
    let chart = &charts(&run_drawn)[0];
    let last = chart.panels.last().unwrap();
    assert_eq!(last.title, "spectra, test rows (11 train, 1 test)");
    let mean = last.series.iter().find_map(|series| match &series.marks {
        Marks::Lines { y, .. } => Some(y[0].clone()),
        _ => None,
    });
    for (column, mean) in mean.unwrap().into_iter().enumerate() {
        let cells = raw[..11].iter().map(|row| row[column]).collect::<Vec<_>>();
        assert!((mean.unwrap() - spread(&cells).0).abs() < 1e-12);
    }

    // Between two augmentations, the copies of the first one only.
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

/// The folds start at the splitter. Before it, there are training rows and test rows.
#[test]
fn a_chart_before_the_splitter_has_no_fold() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    for row in 9..12 {
        data["dataset"]["partitions"]["values"][row] = json!("test");
    }
    let split = json!({"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}}});
    let steps = json!([
        "fold_chart",
        "spectral_distribution",
        split,
        "fold_chart",
        "spectral_distribution",
        model()
    ]);
    let run_drawn = drawn(steps, &data);
    let charts = charts(&run_drawn);
    let bars = |chart: &Chart| {
        let names = chart.panels[0].x.categories.clone().unwrap();
        let bars = 0..names.len();
        names
            .into_iter()
            .zip(bars.map(|at| heights(chart, at)))
            .map(|(name, count)| {
                assert!(name.ends_with(&format!("({count})")), "{name}: {count}");
                name
            })
            .collect::<Vec<_>>()
    };
    let titles = |chart: &Chart| {
        let titles = chart.panels.iter().map(|panel| panel.title.clone());
        titles.collect::<Vec<_>>()
    };
    assert_eq!(bars(&charts[0]), ["Train (9)", "Test (3)"]);
    assert_eq!(titles(&charts[1]), ["spectra (9 train, 3 test)"]);
    let folds = ["T0 (6)", "V0 (3)", "T1 (6)", "V1 (3)", "T2 (6)", "V2 (3)"];
    assert_eq!(bars(&charts[2]), [&folds[..], &["Test (3)"]].concat());
    let fold = |at: usize| format!("spectra, fold {at} (6 train, 3 validation)");
    let last = "spectra, test rows (9 train, 3 test)".to_string();
    assert_eq!(titles(&charts[3]), [fold(1), fold(2), fold(3), last]);
}

/// Each `exclude` adds its rows to those of the filters before it.
#[test]
fn a_chart_shows_the_rows_removed_up_to_its_place() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let mut y = Vec::from_iter((0..12).map(f64::from));
    (y[5], y[8]) = (1000.0, 40.0);
    data["dataset"]["y"]["values"] = json!(y);
    let exclude = |threshold: f64| json!({"exclude": {"class": Y_OUTLIER, "params": {"method": "iqr", "threshold": threshold}}});
    let highlight = json!({"y_chart": {"highlight_excluded": true}});
    let steps = json!([
        exclude(10.0), "exclusion_chart", highlight, exclude(1.5), "exclusion_chart", highlight,
        {"y_chart": {"include_excluded": true}}, "y_chart", model()
    ]);
    let run_drawn = drawn(steps, &data);
    let plain = run(json!([exclude(10.0), exclude(1.5), model()]), &data).unwrap();
    same_training(&run_drawn, &plain);
    let (charts, ids) = (charts(&run_drawn), ids(&data));
    let removed = |chart: &Chart| match &chart.panels[0].series[1] {
        series if matches!(series.marks, Marks::Points { .. }) => {
            let mut names = series.names.clone();
            names.sort();
            names
        }
        _ => panic!("points"),
    };
    let named = |rows: &[usize]| {
        let mut names = Vec::from_iter(rows.iter().map(|row| ids[*row].clone()));
        names.sort();
        names
    };
    assert_eq!(removed(&charts[0]), named(&[5]));
    assert_eq!(removed(&charts[2]), named(&[5, 8]));
    // The targets of each colour, by the bars that are not empty.
    let shown = |chart: &Chart, color: &str| {
        let panel = &chart.panels[0];
        let levels = panel.x.categories.as_ref().unwrap();
        let own = panel
            .series
            .iter()
            .filter(|series| matches!(&series.color, Color::Category(name) if name == color));
        let mut found = Vec::new();
        for series in own {
            let Marks::Bars { height, .. } = &series.marks else {
                panic!("bars")
            };
            let counted = levels.iter().zip(height).filter(|(_, count)| **count > 0.0);
            found.extend(counted.map(|(level, _)| level.parse::<f64>().unwrap()));
        }
        found
    };
    let aberrant = |chart: usize, color: &str| {
        let shown = shown(&charts[chart], color).into_iter();
        Vec::from_iter(shown.filter(|value| [40.0, 1000.0].contains(value)))
    };
    for (chart, excluded, train) in [
        (1, vec![1000.0], vec![40.0]),
        (3, vec![40.0, 1000.0], vec![]),
        (4, vec![], vec![40.0, 1000.0]),
        (5, vec![], vec![]),
    ] {
        assert_eq!(aberrant(chart, "excluded"), excluded, "{chart}");
        assert_eq!(aberrant(chart, "train"), train, "{chart}");
    }
}

/// The points of a chart: their colour, their names, and whether they are crosses.
fn points(chart: &Chart, panel: usize) -> Vec<(Color, Vec<String>, bool)> {
    let series = chart.panels[panel].series.iter();
    let points = series.map(|series| {
        let Marks::Points { crossed, .. } = series.marks else {
            panic!("points")
        };
        let mut names = series.names.clone();
        names.sort();
        (series.color.clone(), names, crossed)
    });
    points.collect()
}

#[test]
fn the_chart_of_the_removed_rows_has_its_options() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let parts = Vec::from_iter((0..12).map(|row| if row < 9 { "train" } else { "test" }));
    data["dataset"]["partitions"]["values"] = json!(parts);
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let mut y = Vec::from_iter((0..12).map(f64::from));
    y[5] = 1000.0;
    data["dataset"]["y"]["values"] = json!(y);
    let ids = ids(&data);
    let named = |rows: &[usize]| {
        let mut names = Vec::from_iter(rows.iter().map(|row| ids[*row].clone()));
        names.sort();
        names
    };
    let chart = |options: Value| json!({"exclusion_chart": options});
    let steps = json!([
        {"split": "kfold", "n_splits": 3}, {"exclude": {"class": Y_OUTLIER}},
        chart(json!({"color_by": "y", "title": "Out", "show_legend": false})),
        chart(json!({"color_by": "reason", "partition": "all"})),
        chart(json!({"n_components": 3})),
        model()
    ]);
    let run = drawn(steps, &data);
    let charts = charts(&run);
    assert_eq!(charts.len(), 3, "{}", notices(&run));
    let (kept, removed) = (named(&[0, 1, 2, 3, 4, 6, 7, 8]), named(&[5]));

    let by_target = &charts[0];
    assert_eq!(
        (by_target.title.as_str(), by_target.hide_legend),
        ("Out", true)
    );
    let title = &by_target.panels[0].title;
    assert_eq!(title, "1 of 9 rows removed (11.1 %), shown as crosses");
    assert!(by_target.panels[0].color_scale.is_some());
    let shown = points(by_target, 0);
    assert_eq!((&shown[0].1, shown[0].2), (&kept, false));
    assert_eq!(
        shown[1],
        (Color::Values(vec![Some(1000.0)]), removed.clone(), true)
    );

    let category = |name: &str| Color::Category(name.into());
    let expected = [
        (category("included"), kept.clone(), false),
        (category("y_outlier"), removed.clone(), false),
        (category("test"), named(&[9, 10, 11]), false),
    ];
    assert_eq!(points(&charts[1], 0), expected);
    let title = &charts[1].panels[0].title;
    assert_eq!(title, "1 of 9 rows removed (11.1 %), 3 test rows");
    assert!(!charts[1].hide_legend);

    let axes = charts[2].panels.iter().map(|panel| {
        let label = |axis: &crate::charts::Axis| axis.label[..3].to_owned();
        [label(&panel.x), label(&panel.y)]
    });
    let planes = [["PC1", "PC2"], ["PC1", "PC3"], ["PC2", "PC3"]];
    assert_eq!(Vec::from_iter(axes), planes);
    for panel in 0..3 {
        let shown = points(&charts[2], panel);
        assert_eq!(shown[0], (category("included"), kept.clone(), false));
        assert_eq!(shown[1], (category("excluded"), removed.clone(), false));
    }
}

/// The chart shows the same rows each time, at equal distances, and says how many there are.
#[test]
fn the_charts_of_the_copies_have_their_options() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let options = json!({"max_samples": 5, "alpha_original": 0.9, "alpha_augmented": 0.25});
    let steps = json!([
        {"sample_augmentation": {"transformers": [NOISE], "count": 2}},
        {"augment_chart": options}, {"augment_details_chart": options}, model()
    ]);
    let charts = charts(&drawn(steps.clone(), &data()));
    assert_eq!(charts, self::charts(&drawn(steps, &data())));
    let titles = charts.iter().flat_map(|chart| &chart.panels);
    let titles = titles.map(|panel| panel.title.as_str());
    assert_eq!(
        Vec::from_iter(titles),
        [
            "spectra (5 of 12 originals shown, 5 of 24 copies shown)",
            "spectra originals (5 of 12 samples shown)",
            "spectra multiplicative_noise (5 of 24 copies shown)",
        ]
    );
    let shown = charts[0].panels[0].series.iter().map(|series| {
        let Marks::Lines { y, opacity, .. } = &series.marks else {
            panic!("lines")
        };
        (y.len(), *opacity)
    });
    assert_eq!(Vec::from_iter(shown), [(5, Some(0.9)), (5, Some(0.25))]);
}

/// The copies of each operator have their own panel, beside the rows that they come from.
#[test]
fn the_details_of_an_augmentation_keep_each_operator_apart() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let offset = "n4m:augmentation.drift.linear_drift";
    let steps = json!([
        {"sample_augmentation": {"transformers": [NOISE, offset], "count": 2, "selection": "all"}},
        "augment_details_chart", model()
    ]);
    let run_drawn = drawn(steps, &data);
    let chart = &charts(&run_drawn)[0];
    let titles = Vec::from_iter(chart.panels.iter().map(|panel| panel.title.as_str()));
    assert_eq!(
        titles,
        [
            "spectra originals (12 samples)",
            "spectra linear_drift (12 copies)",
            "spectra multiplicative_noise (12 copies)"
        ]
    );
    let (ids, rows) = (ids(&data), rows(&data, 0));
    check(&lines(chart, 0, None), &ids, &rows);
    // A drift adds a straight line to the spectrum of its sample, and noise does not.
    let straight = |copy: &Vec<f64>| {
        let bent = |row: &Vec<f64>| {
            let added = Vec::from_iter(copy.iter().zip(row).map(|(a, b)| a - b));
            let mut bends = added.windows(3).map(|w| (w[0] - 2.0 * w[1] + w[2]).abs());
            bends.any(|bend| bend > 1e-9)
        };
        rows.iter().filter(|row| !bent(row)).count()
    };
    // Each panel has the originals behind the copies.
    let lines = |panel| {
        let mut lines = lines(chart, panel, None);
        lines.retain(|name, _| !ids.contains(name));
        Vec::from_iter(lines.values().map(straight))
    };
    assert_eq!(lines(1), [1; 12]);
    assert_eq!(lines(2), [0; 12]);
}

/// A scaler keeps the wavelengths. The columns of a PCA are components, also when their number
/// is the one of the wavelengths.
#[test]
fn a_chart_after_a_pca_has_no_wavelength() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let nm = Vec::from_iter((0..7).map(|at| 1100.0 + 200.0 * f64::from(at)));
    let source = &mut data["dataset"]["sources"][0];
    let axis = source["axes"][1].as_str().unwrap().to_owned();
    source["feature_names"] = Value::Null;
    source["axis_coordinates"] = json!({&axis: nm});
    source["axis_units"] = json!({axis: "nm"});
    let pca = json!({"class": "n4m:preprocessing.feature_selection.flexible_pca", "params": {"n_components": 7}});
    let steps = json!([{"class": SCALE}, "chart_2d", pca, "chart_2d", model()]);
    let run_drawn = drawn(steps, &data);
    let charts = charts(&run_drawn);
    let axis = |chart: &Chart| {
        let panel = &chart.panels[0];
        let Marks::Lines { x, .. } = &panel.series[0].marks else {
            panic!("lines")
        };
        (x.clone(), panel.x.unit.clone())
    };
    assert_eq!(axis(&charts[0]), (nm, Some("nm".into())));
    let places = Vec::from_iter((0..7).map(f64::from));
    assert_eq!(axis(&charts[1]), (places, None));
}

/// A unit says nothing about columns such as `fat` and `ash`.
#[test]
fn names_that_are_no_bands_are_drawn_by_their_places() {
    let mut data = crate::test_fixture::dense_training_record();
    let source = &mut data["dataset"]["sources"][0];
    source["feature_names"] = json!(["a", "b", "c", "d", "e", "f", "g"]);
    source["axis_units"] = json!({"wavelength": "nm"});
    let drawn = |data: &Value| {
        let asked = request(json!({"chart": "spectra", "dataset": data}));
        let chart = crate::charts::describe(&ChartRequest::read(&asked).unwrap(), None).unwrap();
        let Marks::Lines { x, .. } = &chart.panels[0].series[0].marks else {
            panic!("no lines");
        };
        (x.clone(), chart.panels[0].x.unit.clone())
    };
    assert_eq!(drawn(&data), ((0..7).map(f64::from).collect(), None));
    let bands = [1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0];
    data["dataset"]["sources"][0]["axis_coordinates"] = json!({"wavelength": bands});
    assert_eq!(drawn(&data), (bands.to_vec(), Some("nm".into())));
}
