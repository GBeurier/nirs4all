//! The datasets of the scenarios, as a program that uses the crate makes them.

use std::borrow::Cow;
use std::path::Path;

use nirs4all::dag_ml_data::frame::{Array, Frame, Order};
use nirs4all::dataset_read::{dataset_of_frame, read_dataset, read_request, Files};
use nirs4all::io::core::dataset::{CheckedDataset, Message};
use nirs4all::request::Request;
use serde_json::{json, Map, Value};

use crate::command_on_bytes;
use crate::support::{typed, Result};

/// The file of a frame that has the rows and their marks.
const VIEW: &str = "view";

/// A record and its table `x`, a list of rows. A missing number is NaN.
fn frame(record: Value, x: &Value) -> Result<Frame<'static>> {
    let rows: Vec<Vec<Option<f64>>> = typed(x)?;
    let shape = vec![rows.len(), rows.first().map_or(0, Vec::len)];
    let cells = rows.concat().into_iter();
    let cells = cells.map(|cell| cell.unwrap_or(f64::NAN)).collect();
    let array = Array {
        name: "x".into(),
        shape,
        order: Order::Row,
        numbers: Some(Cow::Owned(cells)),
    };
    Ok(Frame {
        record: Cow::Owned(record),
        arrays: vec![array],
        ..Frame::default()
    })
}

/// The dataset of a table `x`. `rows` has what the user declares of its rows.
pub fn declared(rows: Value, x: &Value) -> Result<CheckedDataset> {
    let given = (frame(json!({ "rows": rows }), x)?, Vec::new());
    Ok(dataset_of_frame(given)?.dataset.check()?)
}

/// The dataset of a file, or of several.
pub fn read_file(input: &Value) -> Result<CheckedDataset> {
    Ok(read_dataset(json!({ "input": input }))?.0)
}

/// A call with these fields on `dataset`.
pub fn on(dataset: &CheckedDataset, mut fields: Value) -> Result<Request> {
    fields["dataset"] = json!({"frame": 0});
    Ok(Request::new(fields, vec![dataset.clone()])?)
}

/// A list of columns as a list of rows, or the reverse.
pub fn transposed(lists: &Value) -> Result<Value> {
    let lists: Vec<Vec<Value>> = typed(lists)?;
    let count = lists.first().map_or(0, Vec::len);
    let line = |at: usize| lists.iter().map(|list| list[at].clone()).collect::<Value>();
    Ok((0..count).map(line).collect())
}

/// The rows that the commands edit. The program keeps the table beside them.
pub struct Edited {
    view: Vec<u8>,
    x: Vec<Value>,
}

impl Edited {
    /// `record` has the `rows` that the user declares and, when the table has names, its `sources`.
    pub fn new(record: Value, x: &Value) -> Result<Self> {
        let given = (frame(record, x)?, Vec::new());
        let read = read_request(json!({"editable": true}), Files::default(), Some(given))?;
        let rows = read.view.ok_or("only the rows of a table can change")?;
        Ok(Self {
            view: rows.view.write(),
            x: typed(x)?,
        })
    }

    fn frame(&self, options: Value) -> Result<Frame<'_>> {
        let mut frame = frame(json!({ "options": options }), &json!(self.x))?;
        frame.files.push((VIEW.into(), Cow::Borrowed(&self.view)));
        Ok(frame)
    }

    /// The frame that a public command gives for these rows.
    pub fn call(&self, name: &str, options: Value) -> Result<Vec<u8>> {
        command_on_bytes(name, &self.frame(options)?.write(), &json!({}))
    }

    /// Change the rows. `more` has the table of the new ones.
    pub fn change(&mut self, name: &str, options: Value, more: Option<&Vec<Value>>) -> Result<()> {
        let answer = self.call(name, options)?;
        let files = Frame::read(&answer)?.files.into_iter();
        let mut views = files.filter(|(name, _)| name == VIEW);
        let (_, view) = views.next().ok_or("a change gives the new rows")?;
        self.view = view.into_owned();
        self.x.extend(more.into_iter().flatten().cloned());
        Ok(())
    }

    pub fn dataset(&self) -> Result<CheckedDataset> {
        let given = (self.frame(json!({}))?, Vec::new());
        Ok(dataset_of_frame(given)?.dataset.check()?)
    }
}

/// The options of a command, from the arguments of the public function with the same name.
pub fn options(name: &str, args: &Value) -> Result<Value> {
    let mut options = args.as_object().cloned().unwrap_or_default();
    let mut take = |name: &str| options.remove(name).unwrap_or_default();
    Ok(match name {
        "add_samples" | "augment_samples" => {
            let (x, indexes) = (take("X"), take("indexes"));
            let rows: Vec<Vec<Value>> = typed(&x)?;
            options.extend(indexes.as_object().into_iter().flatten().map(own));
            options.insert("shapes".into(), json!([[rows.len(), rows[0].len()]]));
            options.into()
        }
        "add_targets" => json!({"target.0": take("values")}),
        "add_metadata" => columns_of(&take("metadata")),
        "declare" => take("settings"),
        "set_folds" => folds(&take("folds")),
        "set_tag" => {
            let names = take("sample_ids");
            options.insert("sample".into(), names);
            options.into()
        }
        _ => options.into(),
    })
}

fn own((name, value): (&String, &Value)) -> (String, Value) {
    (name.clone(), value.clone())
}

/// The metadata columns of a user, as the options of `add_metadata`.
pub fn columns_of(metadata: &Value) -> Value {
    let columns = metadata.as_object().into_iter().flatten();
    let columns = columns.map(|(name, cells)| (format!("metadata.{name}"), cells.clone()));
    Value::Object(columns.collect())
}

/// The folds of a user, as the options of `set_folds`.
fn folds(list: &Value) -> Value {
    let list = list.as_array().into_iter().flatten();
    let names = list.clone().map(|fold| fold["fold_id"].clone());
    let mut options = json!({"folds": names.collect::<Value>()});
    for (number, fold) in list.enumerate() {
        options[format!("fold.{number}.train")] = fold["train_sample_ids"].clone();
        options[format!("fold.{number}.validation")] = fold["validation_sample_ids"].clone();
    }
    options
}

/// The lists of an answer, by their names.
fn lists(answer: &Message) -> Map<String, Value> {
    // A list with cells of several kinds is in the record.
    let listed = answer.record.as_object().into_iter().flatten();
    let listed = listed.filter(|(_, value)| value.is_array()).map(own);
    let columns = answer.columns.iter();
    let columns = columns.map(|(name, column)| {
        let cells = column.cells().map(|cell| cell.json());
        (name.clone(), cells.collect())
    });
    listed.chain(columns).collect()
}

/// The JSON value of the frame that the command `name` gives.
pub fn value(name: &str, answer: &[u8]) -> Result<Value> {
    if let Some(x) = Frame::read(answer)?.arrays.first() {
        let cells = x.numbers.as_deref().ok_or("the array has no numbers")?;
        let rows = cells.chunks(x.shape[1]).map(|row| json!(row));
        return Ok(rows.collect());
    }
    let answer = Message::read_from(answer)?;
    let mut lists = lists(&answer);
    let numbered = |lists: &Map<String, Value>, prefix: &str| {
        let list = |number: usize| lists.get(&format!("{prefix}{number}")).cloned();
        transposed(&(0..).map_while(list).collect())
    };
    Ok(match name {
        "rows" => lists.into(),
        "get_tag" => lists["values"].take(),
        "bands" => lists["bands"].take(),
        "y" => numbered(&lists, "target.")?,
        "metadata" => {
            let columns = lists.iter().filter_map(|(name, cells)| {
                let name = name.strip_prefix("metadata.")?;
                Some((name.to_owned(), cells.clone()))
            });
            Value::Object(columns.collect())
        }
        "metadata_numeric" => {
            let mut how = answer.record["how"].clone();
            if let Some(classes) = lists.remove("classes") {
                how["classes"] = classes;
            }
            let values = match lists.remove("values") {
                Some(values) => values,
                None => numbered(&lists, "values.")?,
            };
            json!({"values": values, "how": how})
        }
        _ => answer.record,
    })
}

/// The description of the chart of the folds. `request` names the chart and its dataset.
pub fn folds_chart(request: &Request, library: &Path) -> Result<Value> {
    nirs4all::methods::configure_methods_runtime_for_source(library)?;
    let chart = nirs4all::charts::chart_json(request, "description")?;
    Ok(serde_json::from_slice(&chart)?)
}
