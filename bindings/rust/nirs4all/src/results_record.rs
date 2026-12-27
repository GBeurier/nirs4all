//! Read the record of a run. A key that comes twice and arrays of other lengths are refused here,
//! once, so that the reader of the rows needs no check of its own.
use std::fmt;

use dag_ml_results::{NativePredictionRow, NativeResultsView};
use serde::de::{Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use serde_json::{json, Map, Value};

/// The `results` of a run record, or the view of a stored experiment. A view that was
/// read without arrays has rows without them.
#[derive(Deserialize)]
pub(super) struct View {
    #[serde(default)]
    predictions: Option<Vec<ViewRow>>,
    #[serde(default)]
    manifest: Strict,
    #[serde(default)]
    score_set: Strict,
}

impl From<View> for NativeResultsView {
    fn from(view: View) -> Self {
        let rows = view.predictions.into_iter().flatten();
        Self {
            predictions: rows.map(|row| row.0).collect(),
            manifest: view.manifest.0,
            score_set: view.score_set.0,
        }
    }
}

/// Only one row at a time is a tree of values, which takes many times the memory of the row.
struct ViewRow(NativePredictionRow);

impl<'de> Deserialize<'de> for ViewRow {
    fn deserialize<D: Deserializer<'de>>(source: D) -> Result<Self, D::Error> {
        let mut row = Strict::deserialize(source)?.0;
        for name in ["sample_indices", "y_true", "y_pred", "y_proba", "weights"] {
            if row[name].is_null() {
                row[name] = json!([]);
            }
        }
        let row = serde_json::from_value(row).map_err(Error::custom)?;
        check_lengths(&row).map_err(Error::custom)?;
        Ok(Self(row))
    }
}

/// Each array of a row is absent, or has a value for each cell or each sample.
fn check_lengths(row: &NativePredictionRow) -> Result<(), String> {
    let (samples, cells) = (row.sample_indices.len(), row.y_pred.len());
    let width = row.target_width.max(1) as usize;
    let given = |length: usize| (length > 0).then_some(length);
    let ids = row.sample_ids.as_ref().map_or(0, Vec::len);
    let mask = row.y_true_mask.as_ref().map(Vec::len);
    for (name, length, wanted) in [
        ("y_pred", given(cells), samples * width),
        ("y_true", given(row.y_true.len()), cells),
        ("y_true_mask", mask, row.y_true.len()),
        ("sample_ids", given(ids), samples),
    ] {
        if let Some(length) = length.filter(|length| *length != wanted) {
            return Err(format!(
                "a row of `{}` has {length} values in `{name}`, and needs {wanted}",
                row.model_name
            ));
        }
    }
    Ok(())
}

/// A JSON value whose objects have each key once. `Value` keeps the last one without a word.
#[derive(Default)]
struct Strict(Value);

impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(source: D) -> Result<Self, D::Error> {
        source.deserialize_any(StrictVisitor).map(Self)
    }
}

struct StrictVisitor;

impl<'de> Visitor<'de> for StrictVisitor {
    type Value = Value;

    fn expecting(&self, text: &mut fmt::Formatter<'_>) -> fmt::Result {
        text.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_i64<E>(self, value: i64) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_u64<E>(self, value: u64) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_f64<E>(self, value: f64) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_str<E>(self, value: &str) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_string<E>(self, value: String) -> Result<Value, E> {
        Ok(value.into())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(Strict(value)) = items.next_element()? {
            values.push(value);
        }
        Ok(values.into())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut fields: A) -> Result<Value, A::Error> {
        let mut object = Map::new();
        while let Some((key, Strict(value))) = fields.next_entry::<String, _>()? {
            if object.contains_key(&key) {
                return Err(A::Error::custom(format!("duplicate key `{key}`")));
            }
            object.insert(key, value);
        }
        Ok(object.into())
    }
}
