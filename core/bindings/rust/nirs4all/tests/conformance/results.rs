//! What the public calls on results give, as the JSON tables of an observation.

use dag_ml_results::store::{Column, Labels};
use dag_ml_results::table::{Answer, Table};
use nirs4all::ask::ask_json;
use nirs4all::open_results::OpenResults;
use serde_json::{json, Map, Value};

use crate::support::Result;

const PARTITIONS: [&str; 4] = ["cv", "validation", "test", "train"];

/// The answer of `ask` on the models that `select` keeps.
pub fn ask(results: &OpenResults, select: &Value, ask: Value) -> Result<Answer> {
    let question = json!({"select": select, "ask": ask});
    Ok(ask_json(results.results(), &question.to_string())?)
}

/// One score of the best model.
pub fn score(results: &OpenResults, name: &str) -> Result<Value> {
    let mut answer = ask(results, &json!([]), json!({"what": "score", "score": name}))?;
    Ok(answer.record["value"].take())
}

/// A list for each column of a table.
pub fn columns(table: &Table) -> Value {
    let cells = |column: &Column| -> Value {
        let cell = |row: usize| match column {
            Column::Number(cells) => json!(cells[row]),
            Column::Integer(cells) => json!(cells[row]),
            Column::Bool(cells) => json!(cells[row]),
            Column::Text(cells) => json!(cells.values.get(cells.codes[row] as usize)),
        };
        (0..table.rows).map(cell).collect()
    };
    let columns = table.columns.iter();
    let columns = columns.map(|(name, column)| (name.clone(), cells(column)));
    Value::Object(columns.collect())
}

/// A column of the numbers or of the texts of a list.
fn column(values: &Value) -> Column {
    let values = values.as_array().map_or(&[][..], Vec::as_slice);
    if !values.iter().any(Value::is_string) {
        let numbers = values.iter().map(|one| one.as_f64().unwrap_or(f64::NAN));
        return Column::Number(numbers.collect());
    }
    let mut names = Vec::<String>::new();
    let codes = values.iter().map(|one| {
        let Some(name) = one.as_str() else {
            return Labels::NONE;
        };
        let at = names.iter().position(|own| own == name);
        at.unwrap_or_else(|| {
            names.push(name.into());
            names.len() - 1
        }) as u32
    });
    let codes = codes.collect::<Vec<_>>().into();
    Column::Text(Labels {
        values: names.into(),
        codes,
    })
}

/// The table of these columns, as a user gives it to the functions that read predictions.
pub fn table(columns: &[(&str, &Value)], said: Value) -> Answer {
    let given = columns.iter().filter(|(_, values)| !values.is_null());
    let given = given.map(|(name, values)| ((*name).to_owned(), column(values)));
    let columns = given.collect::<Vec<_>>();
    let rows = match columns.first() {
        Some((_, Column::Number(cells))) => cells.len(),
        Some((_, Column::Text(cells))) => cells.codes.len(),
        _ => 0,
    };
    let table = Table {
        columns,
        rows,
        ..Table::default()
    };
    Answer {
        record: said,
        tables: if rows == 0 { Vec::new() } else { vec![table] },
        ..Answer::default()
    }
}

/// One class list, or one for each target. None for a regression.
fn classes(targets: &Value) -> Value {
    let targets = targets.as_array().into_iter().flatten();
    let mut found = targets
        .map(|target| target["classes"].clone())
        .collect::<Vec<_>>();
    match found.len() {
        _ if found.iter().all(Value::is_null) => Value::Null,
        1 => found.remove(0),
        _ => found.into(),
    }
}

/// The table of predictions with their classes.
pub fn predicted(results: &OpenResults, select: &Value, rows: &Value) -> Result<Value> {
    let mut question = json!({"what": "predictions"});
    for (name, value) in rows.as_object().into_iter().flatten() {
        question[name] = value.clone();
    }
    let answer = ask(results, select, question)?;
    Ok(json!({"table": columns(&answer.tables[0]), "classes": classes(&answer.record["targets"])}))
}

/// The rows after the steps of each recipe without a model. Null when every recipe has one.
fn transformed(results: &OpenResults) -> Value {
    let rows =
        |block: &Value| json!({"sample_ids": block["sample_ids"], "values": block["values"]});
    let tables = results.rows().into_iter().map(|block| {
        let mut own = rows(block);
        if !block["held_out"].is_null() {
            own["held_out"] = rows(&block["held_out"]);
        }
        own
    });
    let tables = tables.collect::<Vec<_>>();
    match tables.is_empty() {
        true => Value::Null,
        false => tables.into(),
    }
}

/// The fixed list of answers of some results. `wanted` names the columns of the table of models.
pub fn answers(results: &OpenResults, wanted: &Value) -> Result<Value> {
    let (all, sorted) = (json!([]), json!([{"op": "sort"}]));
    let scans = json!([{"op": "score_on", "unit": "scan"}]);
    let asked = [
        ("runs", &all, json!({"what": "runs"})),
        ("models", &all, json!({"what": "table", "columns": wanted})),
        (
            "ranking",
            &sorted,
            json!({"what": "table", "columns": ["id", "rank"]}),
        ),
        (
            "scores",
            &all,
            json!({"what": "scores", "each": ["target", "fold"]}),
        ),
        ("folds", &all, json!({"what": "folds"})),
        (
            "predictions",
            &scans,
            json!({"what": "predictions", "partition": PARTITIONS}),
        ),
        (
            "average",
            &scans,
            json!({"what": "predictions", "partition": ["cv", "validation", "test", "train"], "predictor": "average"}),
        ),
        ("fold_samples", &all, json!({"what": "fold_samples"})),
        ("searches", &all, json!({"what": "searches"})),
        ("failures", &all, json!({"what": "failures"})),
        ("provenance", &all, json!({"what": "provenance"})),
    ];
    let mut found = Map::new();
    for (name, select, question) in asked {
        // A question without an answer is null: the verifier knows which ones it needs.
        let answer = ask(results, select, question).ok();
        let table = answer.and_then(|answer| answer.tables.first().map(columns));
        found.insert(name.into(), table.unwrap_or_default());
    }
    let models = ask(results, &all, json!({"what": "models"}));
    let models = models.map_or(Value::Null, |mut answer| answer.record["models"].take());
    let facts = models.as_array().into_iter().flatten().map(|model| {
        json!({
            "id": model["id"], "steps": model["steps"], "params": model["params"],
            "targets": model["targets"], "classes": classes(&model["targets"]),
        })
    });
    found.insert("facts".into(), facts.collect());
    found.insert("transformed".into(), transformed(results));
    let mut facts = ask(results, &all, json!({"what": "facts"}))?;
    found.insert("warnings".into(), facts.record["warnings"].take());
    Ok(Value::Object(found))
}
