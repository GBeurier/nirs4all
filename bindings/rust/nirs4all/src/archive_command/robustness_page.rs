//! A robustness report as a table: one row for each scenario, slice, target and coverage.
use serde_json::{Map, Value};

type Row = Map<String, Value>;

/// The metrics of a page. The rows have all of them.
const SHOWN: [&str; 9] = [
    "rmse",
    "mae",
    "bias",
    "max_error",
    "r2",
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
    "matthews_corrcoef",
];

/// The rows of a report. A row without intervals has no column of them.
pub(super) fn rows(report: &Value) -> Result<Vec<Value>, String> {
    let cases = report["scenarios"].as_array();
    let cases = cases.filter(|_| report["reference"]["metrics"].is_array());
    let cases =
        cases.ok_or("this is no robustness report: it needs `reference` and `scenarios`")?;
    let mut rows = Vec::new();
    for case in std::iter::once(&report["reference"]).chain(cases) {
        let scenario = case["scenario"]["id"].as_str().unwrap_or("unchanged");
        let slices = case["slices"].as_array().into_iter().flatten();
        for part in std::iter::once(case).chain(slices) {
            // The rows of a whole scenario have no value in the columns of the slices.
            let slices = report["slice_by"].as_array().into_iter().flatten();
            let slices = slices.filter_map(|name| Some((name.as_str()?.to_owned(), Value::Null)));
            let mut row = Row::from_iter([("scenario".to_owned(), scenario.into())]);
            row.extend(slices);
            row.extend(part["slice"].as_object().cloned().unwrap_or_default());
            add(part, &row, &mut rows);
        }
    }
    Ok(rows)
}

fn add(part: &Value, start: &Row, rows: &mut Vec<Value>) {
    let targets = part["metrics"].as_array().map_or(&[][..], Vec::as_slice);
    let levels = part["conformal"]["results"].as_array();
    for (index, target) in targets.iter().enumerate() {
        let mut row = start.clone();
        row.insert("target".into(), target["target"].clone());
        row.insert("n_samples".into(), target["n_samples"].clone());
        row.extend(target["metrics"].as_object().cloned().unwrap_or_default());
        let Some(levels) = levels.filter(|levels| !levels.is_empty()) else {
            rows.push(row.into());
            continue;
        };
        for level in levels {
            // The intervals of one target belong to its row, those of all targets to each row.
            let columns = level["columns"].as_array().map_or(0, Vec::len);
            if columns == 1 && targets.len() > 1 && level["columns"][0] != index {
                continue;
            }
            let mut row = row.clone();
            row.insert("coverage".into(), level["coverage"].clone());
            row.insert("observed_coverage".into(), level["unit_coverage"].clone());
            let width = &level["row_metrics"]["mean_width"];
            row.insert("mean_width".into(), width.clone());
            row.insert("guarantee".into(), part["conformal"]["guarantee"].clone());
            rows.push(row.into());
        }
    }
}

/// The columns of a page, in the order of the first row, and whether they hold numbers.
fn columns<'a>(report: &Value, rows: &'a [Value]) -> Vec<(&'a str, bool)> {
    let metrics = &report["reference"]["metrics"][0]["metrics"];
    let mut columns: Vec<(&str, bool)> = Vec::new();
    for (name, value) in rows.iter().filter_map(Value::as_object).flatten() {
        if metrics.get(name).is_some() && !SHOWN.contains(&name.as_str()) {
            continue;
        }
        match columns.iter_mut().find(|(known, _)| known == name) {
            Some((_, number)) => *number |= value.is_number(),
            None => columns.push((name, value.is_number())),
        }
    }
    columns
}

fn cell(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        Value::Number(number) if number.is_f64() => {
            let rounded = format!("{:.3e}", number.as_f64().unwrap_or(f64::NAN));
            rounded
                .parse::<f64>()
                .map_or(rounded, |number| number.to_string())
        }
        other => other.to_string(),
    }
}

/// What a reader must know before the numbers.
fn facts(report: &Value) -> Vec<String> {
    let mut facts = match report["mode"].as_str() {
        Some("clean_frozen") => vec!["Nothing was fitted again for the changed spectra.".into()],
        Some("matched_recalibration") => {
            vec!["The intervals were calibrated again on rows with the same change.".into()]
        }
        Some("structural_refit") => {
            vec!["The recipe was fitted again on training rows with the same change.".into()]
        }
        _ => Vec::new(),
    };
    match report["reference"]["trained_samples"].as_u64() {
        Some(0) => {}
        Some(count) => facts.push(format!("{count} of these samples also trained the model.")),
        None => facts.push("It was not checked whether these samples trained the model.".into()),
    }
    facts.push("`--format json` gives the other metrics.".into());
    facts
}

pub(super) fn markdown(report: &Value, rows: &[Value]) -> String {
    let columns = columns(report, rows);
    let line = |cells: Vec<String>| format!("| {} |\n", cells.join(" | "));
    let plain = |text: String| text.replace('|', "\\|").replace('\n', " ");
    let mut page = format!("# Robustness report\n\n{}\n\n", facts(report).join(" "));
    page += &line(
        columns
            .iter()
            .map(|(name, _)| plain((*name).into()))
            .collect(),
    );
    let rule = |number: &bool| if *number { "---:" } else { "---" }.to_owned();
    page += &line(columns.iter().map(|(_, number)| rule(number)).collect());
    for row in rows {
        let cells = columns.iter().map(|(name, _)| plain(cell(&row[*name])));
        page += &line(cells.collect());
    }
    page
}

pub(super) fn html(report: &Value, rows: &[Value]) -> String {
    let columns = columns(report, rows);
    let plain = |text: &str| {
        let text = text.replace('&', "&amp;").replace('<', "&lt;");
        text.replace('>', "&gt;").replace('"', "&quot;")
    };
    let class = |number: &bool| if *number { " class=\"number\"" } else { "" };
    let row = |tag: &str, cell: &dyn Fn(&str) -> String| {
        let cells = columns.iter().map(|(name, number)| {
            format!("<{tag}{}>{}</{tag}>", class(number), plain(&cell(name)))
        });
        format!("<tr>{}</tr>\n", cells.collect::<String>())
    };
    let head = row("th", &|name| name.to_owned());
    let body = rows
        .iter()
        .map(|values| row("td", &|name| cell(&values[name])));
    format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <title>Robustness report</title>\n<style>\n\
         body {{ font-family: system-ui, sans-serif; margin: 2rem; }}\n\
         table {{ border-collapse: collapse; }}\n\
         th, td {{ border: 1px solid #d0d7de; padding: 0.3rem 0.6rem; text-align: left; }}\n\
         th {{ background: #f6f8fa; }}\n.number {{ text-align: right; }}\n\
         </style>\n</head>\n<body>\n<h1>Robustness report</h1>\n<p>{}</p>\n\
         <table>\n<thead>\n{head}</thead>\n<tbody>\n{}</tbody>\n</table>\n</body>\n</html>\n",
        plain(&facts(report).join(" ")),
        body.collect::<String>(),
    )
}
