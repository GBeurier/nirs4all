//! Tables and reports as files that people read: Markdown, LaTeX and HTML. The files for
//! programs (CSV, Parquet, JSON) come from `dag-ml-results`.
use std::borrow::Cow;
use std::fmt::Write;

use dag_ml_results::store::{Column, Labels};
use dag_ml_results::table::{Answer, Table};
use serde_json::json;

use super::question::{Ask, Question, Save, TableOf};
use super::{ask, Results};

/// Decimals of a number in a table for people.
const DIGITS: u32 = 4;

/// Write the answer to another question, with the same selection, as one file.
pub fn save(results: &Results, question: &Question, asked: &Save) -> Result<Answer, String> {
    let content = asked.content.as_deref().cloned();
    let content = content.unwrap_or_else(|| Ask::Table(TableOf::default()));
    let format = asked.format.as_str();
    let read = |what: Ask| {
        let select = question.select.clone();
        ask(
            results,
            &Question {
                select,
                predictions: question.predictions.clone(),
                ask: what,
            },
        )
    };
    match &content {
        Ask::Save(_) => return Err("`content` is the question to write, such as `table`".into()),
        Ask::Chart { name, options, .. } => {
            return read(Ask::Chart {
                name: name.clone(),
                options: options.clone(),
                format: Some(format.into()),
            })
        }
        _ => {}
    }
    let (caption, label) = (asked.caption.as_deref(), asked.label.as_deref());
    let digits = asked.digits.unwrap_or(DIGITS) as usize;
    let for_people = matches!(format, "md" | "tex" | "html");
    for (name, given, allowed) in [
        ("digits", asked.digits.is_some(), for_people),
        ("caption", caption.is_some(), for_people),
        ("label", label.is_some(), format == "tex"),
    ] {
        if given && !allowed {
            let formats = if name == "label" {
                "tex"
            } else {
                "md, tex and html"
            };
            return Err(format!(
                "`{name}` is for {formats}: a {format} file holds the numbers as they are"
            ));
        }
    }
    let answer = read(content.clone())?;
    let table = answer.tables.first();
    let table = table.ok_or("this question has no table to write. Save a table, a report, a summary, a comparison or predictions")?;
    let bytes = match format {
        "csv" => table.to_csv(),
        "parquet" => table.to_parquet().map_err(|error| error.0)?,
        "json" => table.to_json(),
        "md" => markdown(table, caption, digits).into_bytes(),
        "tex" => latex(table, caption, label, digits).into_bytes(),
        "html" if matches!(content, Ask::Report { .. }) => {
            let text = read(Ask::Text)?.text.unwrap_or_default();
            let chart = |name: &str| {
                let drawn = read(Ask::Chart {
                    name: name.into(),
                    options: Default::default(),
                    format: Some("svg".into()),
                })?;
                let file = drawn.files.into_iter().next();
                let (_, svg) = file.ok_or("no picture")?;
                String::from_utf8(svg).map_err(|error| error.to_string())
            };
            let title = caption.unwrap_or("Report of the results");
            report_page(title, &text, table, digits, &chart).into_bytes()
        }
        "html" => page(caption.unwrap_or(&table.name), &html_table(table, digits)).into_bytes(),
        other => {
            return Err(format!(
                "unknown format `{other}`: use csv, parquet, json, md, tex or html"
            ))
        }
    };
    Ok(Answer {
        record: json!({"format": format}),
        files: vec![(format!("{}.{format}", table.name), bytes)],
        ..Answer::default()
    })
}

/// The cells of a column as text. Whole numbers have no decimals, and a small number that the
/// decimals would show as zero keeps its first digits.
pub(super) fn cells(column: &Column, digits: usize) -> Vec<String> {
    let flag = |value: &Option<bool>| value.map_or("", |value| if value { "yes" } else { "no" });
    match column {
        Column::Number(values) => {
            let whole = |value: &f64| !value.is_finite() || value.fract() == 0.0;
            let whole = values.iter().all(whole);
            let cell = |value: &f64| number(*value, if whole { 0 } else { digits });
            values.iter().map(cell).collect()
        }
        Column::Integer(values) => {
            let cell = |value: &Option<i64>| value.map_or(String::new(), |value| value.to_string());
            values.iter().map(cell).collect()
        }
        Column::Bool(values) => values.iter().map(|value| flag(value).into()).collect(),
        Column::Text(Labels { values, codes }) => {
            let cell = |code: &u32| values.get(*code as usize).cloned().unwrap_or_default();
            codes.iter().map(cell).collect()
        }
    }
}

fn number(value: f64, digits: usize) -> String {
    let size = value.abs();
    if value.is_nan() {
        String::new()
    } else if value.is_infinite() {
        if value > 0.0 { "inf" } else { "-inf" }.into()
    } else if size >= 1e9 || (size > 0.0 && size < 0.5 * 10f64.powi(-(digits as i32))) {
        format!("{value:.*e}", digits.max(2) - 1)
    } else {
        // Without the sign of a zero.
        format!("{:.digits$}", value + 0.0)
    }
}

/// Every column with its name, its cells, and whether numbers align them on the right.
fn columns(table: &Table, digits: usize) -> Vec<(&str, Vec<String>, bool)> {
    let columns = table.columns.iter().map(|(name, column)| {
        let right = matches!(column, Column::Number(_) | Column::Integer(_));
        (name.as_str(), cells(column, digits), right)
    });
    columns.collect()
}

pub(super) fn markdown(table: &Table, caption: Option<&str>, digits: usize) -> String {
    let columns = columns(table, digits);
    let escape = |text: &str| {
        let text = text.replace('\\', "\\\\").replace('|', "\\|");
        text.replace(['\n', '\r'], " ")
    };
    // The columns also align for a reader of the file itself.
    let shown: Vec<(Vec<String>, bool)> = columns
        .iter()
        .map(|(name, cells, right)| {
            let cells = std::iter::once(*name).chain(cells.iter().map(String::as_str));
            (cells.map(escape).collect(), *right)
        })
        .collect();
    let wide = |cells: &[String]| cells.iter().map(|cell| cell.chars().count()).max();
    let widths = shown
        .iter()
        .map(|(cells, _)| wide(cells).unwrap_or(0).max(4));
    let widths = Vec::from_iter(widths);
    let mut out = caption.map_or(String::new(), |caption| format!("**{caption}**\n\n"));
    for row in 0..=table.rows {
        for ((cells, right), &width) in shown.iter().zip(&widths) {
            let cell = &cells[row];
            let _ = match right {
                true => write!(out, "| {cell:>width$} "),
                false => write!(out, "| {cell:<width$} "),
            };
        }
        out.push_str("|\n");
        if row == 0 {
            for ((_, right), width) in shown.iter().zip(&widths) {
                let rule = "-".repeat(width - 1);
                let _ = match right {
                    true => write!(out, "| {rule}: "),
                    false => write!(out, "| :{rule} "),
                };
            }
            out.push_str("|\n");
        }
    }
    if !table.notes.is_empty() {
        out.push('\n');
    }
    for note in &table.notes {
        let _ = writeln!(out, "- {}", note.replace('\n', " "));
    }
    out
}

fn escape_latex(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for letter in text.chars() {
        match letter {
            '\\' => out.push_str("\\textbackslash{}"),
            '~' => out.push_str("\\textasciitilde{}"),
            '^' => out.push_str("\\textasciicircum{}"),
            '<' => out.push_str("\\textless{}"),
            '>' => out.push_str("\\textgreater{}"),
            '|' => out.push_str("\\textbar{}"),
            '&' | '%' | '$' | '#' | '_' | '{' | '}' => out.extend(['\\', letter]),
            '\n' | '\r' => out.push(' '),
            _ => out.push(letter),
        }
    }
    out
}

pub(super) fn latex(
    table: &Table,
    caption: Option<&str>,
    label: Option<&str>,
    digits: usize,
) -> String {
    let columns = columns(table, digits);
    let mut out =
        String::from("% Needs \\usepackage{booktabs}\n\\begin{table}[htbp]\n\\centering\n");
    if let Some(caption) = caption {
        let _ = writeln!(out, "\\caption{{{}}}", escape_latex(caption));
    }
    if let Some(label) = label {
        let _ = writeln!(out, "\\label{{{label}}}");
    }
    let sides = columns
        .iter()
        .map(|column| if column.2 { 'r' } else { 'l' });
    let _ = writeln!(out, "\\begin{{tabular}}{{{}}}", sides.collect::<String>());
    let names = columns.iter().map(|column| escape_latex(column.0));
    let names = names.collect::<Vec<_>>().join(" & ");
    let _ = writeln!(out, "\\toprule\n{names} \\\\\n\\midrule");
    for row in 0..table.rows {
        let cells = columns.iter().map(|(_, cells, right)| {
            let cell = &cells[row];
            match cell.strip_prefix('-').filter(|_| *right) {
                Some(size) => format!("$-${size}"),
                None => escape_latex(cell),
            }
        });
        let line = cells.collect::<Vec<_>>().join(" & ");
        // After the end of a line, LaTeX reads `[` and `*` as options of this end.
        let guard = if line.starts_with(['[', '*']) {
            "{}"
        } else {
            ""
        };
        let _ = writeln!(out, "{guard}{line} \\\\");
    }
    out.push_str("\\bottomrule\n\\end{tabular}\n");
    if !table.notes.is_empty() {
        let notes = table.notes.iter().map(|note| escape_latex(note));
        let notes = notes.collect::<Vec<_>>().join("\\\\\n{}");
        let _ = writeln!(
            out,
            "\\par\\smallskip\n\\begin{{minipage}}{{\\linewidth}}\\footnotesize\n{notes}\n\\end{{minipage}}"
        );
    }
    out.push_str("\\end{table}\n");
    out
}

fn escape_html(text: &str) -> Cow<'_, str> {
    if !text.contains(['&', '<', '>', '"']) {
        return text.into();
    }
    let text = text.replace('&', "&amp;").replace('<', "&lt;");
    text.replace('>', "&gt;").replace('"', "&quot;").into()
}

fn html_table(table: &Table, digits: usize) -> String {
    let columns = columns(table, digits);
    let mut out = String::from("<div class=\"wide\"><table>\n<thead><tr>");
    let side = |right: bool| if right { " class=\"number\"" } else { "" };
    for (name, _, right) in &columns {
        let _ = write!(out, "<th{}>{}</th>", side(*right), escape_html(name));
    }
    out.push_str("</tr></thead>\n<tbody>\n");
    for row in 0..table.rows {
        out.push_str("<tr>");
        for (_, cells, right) in &columns {
            let _ = write!(out, "<td{}>{}</td>", side(*right), escape_html(&cells[row]));
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</tbody>\n</table></div>\n");
    if !table.notes.is_empty() {
        out.push_str("<ul class=\"notes\">\n");
        for note in &table.notes {
            let _ = writeln!(out, "<li>{}</li>", escape_html(note));
        }
        out.push_str("</ul>\n");
    }
    out
}

/// A page that needs no other file.
fn page(title: &str, body: &str) -> String {
    let title = escape_html(title);
    format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>{title}</title>\n<style>\n{STYLE}</style>\n</head>\n<body>\n<h1>{title}</h1>\n\
         {body}</body>\n</html>\n"
    )
}

const STYLE: &str = "\
body { font: 15px/1.5 system-ui, sans-serif; color: #111827; max-width: 1100px; margin: 2rem auto; padding: 0 1rem; }
h1 { font-size: 1.5rem; }
h2 { font-size: 1.15rem; margin-top: 2rem; }
.wide { overflow-x: auto; }
table { border-collapse: collapse; border-top: 2px solid #111827; border-bottom: 2px solid #111827; }
th, td { padding: 0.3rem 0.8rem; text-align: left; white-space: nowrap; }
thead th { border-bottom: 1px solid #111827; }
tbody tr:nth-child(even) { background: #f3f4f6; }
.number { text-align: right; font-variant-numeric: tabular-nums; }
.notes { color: #4b5563; font-size: 0.9rem; }
pre { background: #f3f4f6; padding: 1rem; overflow-x: auto; }
svg { max-width: 100%; height: auto; }
";

/// The text of the results, the table of the models and the charts that these results have.
fn report_page(
    title: &str,
    text: &str,
    table: &Table,
    digits: usize,
    chart: &dyn Fn(&str) -> Result<String, String>,
) -> String {
    let mut body = format!("<pre>{}</pre>\n<h2>Models</h2>\n", escape_html(text));
    body += &html_table(table, digits);
    // A regression has no confusion matrix and classes have no residuals: each run shows its own.
    for name in ["score_bars", "top_models", "confusion_matrix"] {
        if let Ok(svg) = chart(name) {
            let start = svg.find("<svg").unwrap_or(0);
            let _ = writeln!(body, "<figure>{}</figure>", &svg[start..]);
        }
    }
    page(title, &body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Table {
        let names = ["SNV | PLS_1", "[raw] > 50 %"].map(String::from);
        Table {
            name: "models".into(),
            columns: vec![
                (
                    "name".into(),
                    Column::Text(Labels {
                        values: names.into(),
                        codes: [0, 1].into(),
                    }),
                ),
                ("cv.rmse".into(), Column::Number([0.123456, -1.5].into())),
                ("rank".into(), Column::Integer([Some(1), None].into())),
                ("refitted".into(), Column::Bool([Some(true), None].into())),
            ],
            rows: 2,
            notes: vec!["12 rows & 1 left out".into()],
        }
    }

    #[test]
    fn numbers_keep_their_meaning() {
        let shown = |values: &[f64]| cells(&Column::Number(values.into()), 3);
        assert_eq!(shown(&[1.0, 12.0, f64::NAN]), ["1", "12", ""]);
        assert_eq!(shown(&[0.1234, 2.0, -0.0]), ["0.123", "2.000", "0.000"]);
        // Three decimals would show zero.
        assert_eq!(shown(&[0.00001234, 0.5]), ["1.23e-5", "0.500"]);
        assert_eq!(shown(&[f64::INFINITY, 0.25]), ["inf", "0.250"]);
    }

    #[test]
    fn markdown_aligns_the_numbers_and_escapes_the_bars() {
        let expected = "\
**Two models**

| name         | cv.rmse | rank | refitted |
| :----------- | ------: | ---: | :------- |
| SNV \\| PLS_1 |    0.12 |    1 | yes      |
| [raw] > 50 % |   -1.50 |      |          |

- 12 rows & 1 left out
";
        assert_eq!(markdown(&table(), Some("Two models"), 2), expected);
    }

    #[test]
    fn latex_is_escaped() {
        let written = latex(&table(), Some("R&D"), Some("tab:models"), 2);
        for part in [
            "\\caption{R\\&D}\n\\label{tab:models}\n\\begin{tabular}{lrrl}\n\\toprule\n",
            "name & cv.rmse & rank & refitted \\\\\n\\midrule\n",
            "SNV \\textbar{} PLS\\_1 & 0.12 & 1 & yes \\\\\n",
            "{}[raw] \\textgreater{} 50 \\% & $-$1.50 &  &  \\\\\n\\bottomrule\n",
            "12 rows \\& 1 left out",
        ] {
            assert!(written.contains(part), "{part}\nis not in\n{written}");
        }
    }

    #[test]
    fn a_page_stands_alone_and_leaves_out_the_charts_that_do_not_apply() {
        let chart = |name: &str| match name {
            "confusion_matrix" => Err("no class".into()),
            name => Ok(format!("<?xml version=\"1.0\"?><svg id=\"{name}\"></svg>")),
        };
        let written = report_page("A <run>", "best: PLS", &table(), 2, &chart);
        for part in [
            "<!DOCTYPE html>",
            "<title>A &lt;run&gt;</title>",
            "<pre>best: PLS</pre>",
            "<td class=\"number\">0.12</td>",
            "<td>[raw] &gt; 50 %</td>",
            "<li>12 rows &amp; 1 left out</li>",
            "<figure><svg id=\"top_models\"></svg></figure>",
        ] {
            assert!(written.contains(part), "{part}\nis not in\n{written}");
        }
        assert!(!written.contains("<?xml") && !written.contains("confusion"));
    }
}
