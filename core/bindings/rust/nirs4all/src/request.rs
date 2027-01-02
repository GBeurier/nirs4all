//! What a language asks: fields, and the datasets that they name. A field has a dataset by its
//! number, `{"frame": 0}`, so no text holds a number of the user.
use std::sync::Arc;

use nirs4all_io_core::dataset::{Built, CheckedDataset, Dataset};
use serde_json::{json, Map, Value};

/// The member of a field that is the number of a dataset.
const FRAME: &str = "frame";

/// The datasets of a request. A clone shares them.
#[derive(Clone, Debug, Default)]
pub struct Datasets(Arc<[Given]>);

#[derive(Clone, Debug)]
struct Given {
    dataset: CheckedDataset,
    /// What IO told when it read the written form, such as the seed of drawn scans. A language that
    /// makes its dataset before the call tells this by itself.
    told: Vec<String>,
}

impl From<CheckedDataset> for Given {
    fn from(dataset: CheckedDataset) -> Self {
        Self {
            dataset,
            told: Vec::new(),
        }
    }
}

impl Datasets {
    fn at(&self, field: &Value) -> Option<&Given> {
        self.0.get(field[FRAME].as_u64()? as usize)
    }

    /// The dataset that `field` names.
    ///
    /// # Errors
    /// When it names none.
    pub(crate) fn of(&self, field: &Value) -> Result<&CheckedDataset, String> {
        let found = self.at(field).map(|given| &given.dataset);
        found.ok_or_else(|| "give a dataset, as `nirs4all.dataset(...)` makes it".into())
    }

    /// The dataset that `field` names, or none for a field that is absent or null.
    pub(crate) fn given(&self, field: &Value) -> Result<Option<&CheckedDataset>, String> {
        (!field.is_null()).then(|| self.of(field)).transpose()
    }

    /// What IO told when it read the dataset that `field` names.
    pub(crate) fn told(&self, field: &Value) -> &[String] {
        self.at(field).map_or(&[], |given| &given.told)
    }
}

/// The fields of a call with its datasets.
#[derive(Clone, Debug, Default)]
pub struct Request {
    pub fields: Value,
    pub datasets: Datasets,
}

impl Request {
    /// `datasets` are those that `fields` names by their numbers. A dataset in its written form can
    /// also be in `fields`.
    ///
    /// # Errors
    /// When a written dataset is wrong.
    pub fn new(mut fields: Value, datasets: Vec<CheckedDataset>) -> Result<Self, String> {
        let mut all = datasets.into_iter().map(Given::from).collect();
        read_written(&mut fields, &mut all)?;
        Ok(Self {
            fields,
            datasets: Datasets(all.into()),
        })
    }

    /// The fields of a JSON text, whose datasets are in their written form.
    ///
    /// # Errors
    /// Those of [`Self::new`].
    pub fn of_json(fields: Value) -> Result<Self, String> {
        Self::new(fields, Vec::new())
    }

    /// Another call on `dataset`, in the field `dataset`.
    pub(crate) fn on(mut fields: Map<String, Value>, dataset: &CheckedDataset) -> Self {
        fields.insert("dataset".into(), json!({FRAME: 0}));
        Self {
            fields: fields.into(),
            datasets: Datasets(Arc::new([dataset.clone().into()])),
        }
    }

    /// The dataset of the field `name`.
    ///
    /// # Errors
    /// When the field names none.
    pub(crate) fn dataset(&self, name: &str) -> Result<&CheckedDataset, String> {
        self.datasets.of(&self.fields[name])
    }
}

/// Put a number in place of each written dataset, and take with it what lies beside it for a run.
fn read_written(value: &mut Value, all: &mut Vec<Given>) -> Result<(), String> {
    match value {
        Value::Array(items) => items
            .iter_mut()
            .try_for_each(|item| read_written(item, all)),
        Value::Object(fields) => {
            if fields.get("dataset").is_some_and(is_written) {
                if fields.get("folds") == Some(&json!([])) {
                    return Err("`folds` lists no folds".into());
                }
                let item = Value::Object(std::mem::take(fields));
                all.push(checked(Dataset::from_item(&item)?)?);
                let Value::Object(own) = item else {
                    unreachable!("made of fields");
                };
                *fields = own;
                // The dataset has them now.
                for taken in ["folds", "repetition", "aggregate", "signals"] {
                    fields.remove(taken);
                }
                if let Some(operands) = fields.get_mut("operands").and_then(Value::as_object_mut) {
                    operands.remove("domains");
                }
                fields.insert("dataset".into(), json!({FRAME: all.len() - 1}));
            }
            fields.values_mut().try_for_each(|field| {
                if is_written(field) {
                    all.push(checked(Dataset::from_record(field)?)?);
                    *field = json!({FRAME: all.len() - 1});
                    return Ok(());
                }
                read_written(field, all)
            })
        }
        _ => Ok(()),
    }
}

fn checked(built: Built) -> Result<Given, String> {
    Ok(Given {
        dataset: built.dataset.check()?,
        told: built.warnings,
    })
}

fn is_written(value: &Value) -> bool {
    let schema = value["schema"].as_str().unwrap_or_default();
    schema.starts_with("nirs4all.dataset.") && value["dataset"].is_object()
}
