//! The task of a dataset that declares none. DAG-ML asks the models of the recipe, IO reads
//! what the values look like, and this module writes the target that the task learns: the
//! measured values for a regression, the classes for a classification.
use super::*;
use crate::methods_contracts::{N4mManifest, N4mRole};
use dag_ml_core::{DslTrainingRecipe, RecipeTask, TargetReading, TrainingTask};
use nirs4all_io_core::infer::detect_target_task;
use serde_json::json;
use std::collections::BTreeSet;

/// The number of a cell, NaN when it is not one, and its text.
type TargetCell = (f64, Option<String>);

/// Whether the dataset has targets and does not say what they are.
pub(crate) fn is_undeclared(record: &Value) -> bool {
    let data = &record["dataset"];
    data["task_type"].is_null() && !data["y"].is_null()
}

/// The target of a record: its cells by column, as numbers and as text. A cell without a
/// value is `(NaN, None)`.
struct Target {
    names: Vec<String>,
    columns: Vec<Vec<TargetCell>>,
    vector: bool,
    /// The rows that a model learns from.
    training: Vec<bool>,
    ids: Vec<String>,
}

impl Target {
    fn read(record: &Value) -> Result<Self, String> {
        let data = &record["dataset"];
        let rows = data["y"]["values"].as_array();
        let rows = rows.ok_or("the targets of the dataset have no values")?;
        let mask = data["target_mask"]["values"].as_array();
        let row = |(at, row): (usize, &Value)| match row {
            Value::Array(cells) => {
                let cell = |(column, value)| cell(value, mask.map(|mask| &mask[at][column]));
                cells.iter().enumerate().map(cell).collect()
            }
            value => vec![cell(value, mask.map(|mask| &mask[at]))],
        };
        let vector = !rows.iter().any(Value::is_array);
        let rows = Vec::from_iter(rows.iter().enumerate().map(row));
        let width = rows.first().map_or(0, Vec::len);
        if rows.iter().any(|row: &Vec<_>| row.len() != width) {
            return Err("the rows of the target have different numbers of columns".into());
        }
        let column = |at: usize| rows.iter().map(|row| row[at].clone()).collect();
        let names = data["target_names"].as_array().into_iter().flatten();
        let names = Vec::from_iter(names.map(|name| name.as_str().unwrap_or_default().into()));
        let partitions = match &data["partitions"] {
            Value::Array(values) => values.as_slice(),
            array => array["values"].as_array().map_or(&[][..], Vec::as_slice),
        };
        let ids = data["sample_ids"].as_array().into_iter().flatten();
        let training = |row| partitions.get(row).is_none_or(|part| part == "train");
        Ok(Self {
            names: match names.len() == width {
                true => names,
                false => (0..width).map(|at| format!("y{at}")).collect(),
            },
            columns: (0..width).map(column).collect(),
            vector,
            training: (0..rows.len()).map(training).collect(),
            ids: Vec::from_iter(ids.map(|id| id.as_str().unwrap_or_default().into())),
        })
    }

    fn reading(&self) -> TargetReading {
        let tasks = self.columns.iter().map(|column| detect_target_task(column));
        let tasks = Vec::from_iter(tasks.map(|(task, _)| task));
        let classes = !tasks.is_empty() && !tasks.contains(&"regression");
        TargetReading {
            task: match classes {
                true => TrainingTask::Classification,
                false => TrainingTask::Regression,
            },
            two_classes: tasks == ["binary"],
        }
    }

    /// The measured values. A column of names has the numbers of its names, in their order.
    fn numbers(&mut self, warnings: &mut Vec<String>) -> Result<(), String> {
        for (name, column) in self.names.iter().zip(&mut self.columns) {
            let texts = column.iter().filter(|(number, _)| number.is_nan());
            let texts = Vec::from_iter(texts.filter_map(|(_, text)| text.as_deref()));
            let Some(first) = texts.first() else { continue };
            if texts.len() < column.iter().filter(|cell| is_observed(cell)).count() {
                let at = |(number, text): &TargetCell| number.is_nan() && text.is_some();
                let at = column.iter().position(at).and_then(|row| self.ids.get(row));
                let sample = at.map_or(String::new(), |id| format!(" of the sample `{id}`"));
                warnings.push(format!(
                    "the target `{name}` has {} cells that are no number, the first one is `{first}`{sample}: they count as missing",
                    texts.len()
                ));
                continue;
            }
            let joined = |text: &&str| {
                let digits = text.chars().filter(|c| !matches!(c, ' ' | ','));
                digits.collect::<String>().parse::<f64>().is_ok()
            };
            if texts.iter().all(joined) {
                return Err(format!(
                    "the values of the target `{name}` are numbers with a comma or a space, such as '{first}', and would be read as class names. Write a decimal point and no thousands separator, as in 1234.5"
                ));
            }
            // The names of the training rows come first, as IO numbers the classes.
            let known = column.iter().zip(&self.training);
            let known = known.filter_map(|((_, text), train)| text.clone().filter(|_| *train));
            let known = BTreeSet::from_iter(known);
            let every = BTreeSet::from_iter(column.iter().filter_map(|(_, text)| text.clone()));
            let labels = Vec::from_iter(known.iter().chain(every.difference(&known)).cloned());
            let shown = labels
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            let more = if labels.len() > 3 { ", ..." } else { "" };
            warnings.push(format!(
                "the target `{name}` has class names ({shown}{more}) and the model is a regressor. It learns the numbers of the names, 0, 1, 2..., as quantities, and the scores are errors on these numbers. For a classification, use a classifier: for PLS-DA, PLSDA of n4m.roles"
            ));
            for (number, text) in column.iter_mut() {
                let at = labels.iter().position(|label| Some(label) == text.as_ref());
                *number = at.map_or(f64::NAN, |at| at as f64);
            }
        }
        Ok(())
    }

    fn write(&self, record: &mut Value, dtype: &str, value: impl Fn(&TargetCell) -> Value) {
        let table = |value: &dyn Fn(&TargetCell) -> Value| match self.vector {
            true => self.columns[0].iter().map(value).collect::<Value>(),
            false => {
                let rows = 0..self.training.len();
                let row = |at: usize| self.columns.iter().map(|one| value(&one[at])).collect();
                rows.map(row).collect::<Vec<Value>>().into()
            }
        };
        let data = &mut record["dataset"];
        let shape = data["y"]["shape"].clone();
        data["y"] = json!({"dtype": dtype, "shape": shape, "values": table(&value)});
        let observed = |cell: &TargetCell| json!(!value(cell).is_null() && is_observed(cell));
        let missing = self
            .columns
            .iter()
            .flatten()
            .any(|cell| observed(cell) != true);
        if missing {
            data["target_mask"] =
                json!({"dtype": "bool", "shape": shape, "values": table(&observed)});
        }
    }
}

fn is_observed((number, text): &TargetCell) -> bool {
    !number.is_nan() || text.is_some()
}

fn cell(value: &Value, observed: Option<&Value>) -> TargetCell {
    if observed == Some(&json!(false)) {
        return (f64::NAN, None);
    }
    match value {
        Value::Number(number) => (number.as_f64().unwrap_or(f64::NAN), None),
        Value::String(text) => match text.trim() {
            "" => (f64::NAN, None),
            trimmed => match trimmed.parse::<f64>().ok().filter(|n| n.is_finite()) {
                Some(number) => (number, Some(text.clone())),
                None => (f64::NAN, Some(text.clone())),
            },
        },
        _ => (f64::NAN, None),
    }
}

/// Write the task of the recipe in the dataset, with the target that it learns. `cut` says
/// that a step of the recipe cuts the measured values into classes.
pub(super) fn decide(
    record: &mut Value,
    recipe: &DslTrainingRecipe,
    manifest: &N4mManifest,
    controllers: &[ControllerManifest],
    cut: bool,
    warnings: &mut Vec<String>,
    notices: &mut Vec<String>,
) -> Result<RecipeTask, crate::runs::RunError> {
    let task_of = |reference: &str| {
        let id = reference.strip_prefix("n4m:").unwrap_or(reference);
        let method = manifest.methods.iter().find(|m| m.method_id == id)?;
        let learns = |role| method.roles.contains(&role);
        match (learns(N4mRole::Regressor), learns(N4mRole::Classifier)) {
            (true, false) => Some(TrainingTask::Regression),
            (false, true) => Some(TrainingTask::Classification),
            _ => None,
        }
    };
    let target = Target::read(record)?;
    let reading = target.reading();
    let chosen = match cut {
        true => RecipeTask {
            task: TrainingTask::Regression,
            nearest_class: false,
        },
        false => recipe.task(controllers, &task_of, reading)?,
    };
    let mut cells = target.columns.iter().flatten();
    let numbers = cells.all(|(_, text)| text.is_none());
    let learns_numbers = chosen.task == TrainingTask::Regression && numbers;
    if !cut
        && reading.task == TrainingTask::Classification
        && (learns_numbers || chosen.nearest_class)
    {
        let models = recipe.model_references(controllers)?;
        let models = models.iter();
        let models = models.filter(|model| task_of(model) == Some(TrainingTask::Regression));
        let models =
            models.map(|model| format!("`{}`", model.rsplit(['.', ':']).next().unwrap_or(model)));
        let models = models.collect::<BTreeSet<_>>();
        if !models.is_empty() {
            let models = Vec::from_iter(models).join(", ");
            notices.push(match chosen.nearest_class {
                true => format!("{models}: a regressor among classifiers. It learns the numbers 0 and 1 of the two classes, and its prediction is the class of the nearest number. Its scores are those of a classification, and it has no probabilities"),
                false => format!("{models}: a regressor, and the target has a few whole numbers that can be classes. It learns them as quantities, and the scores are errors on these numbers. For a classification, use a classifier: for PLS-DA, PLSDA of n4m.roles"),
            });
        }
    }
    write_task(record, chosen.task, warnings)?;
    Ok(chosen)
}

/// Write `task` in a dataset that declares none, with the target that this task learns.
pub(crate) fn write_task(
    record: &mut Value,
    task: TrainingTask,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let mut target = Target::read(record)?;
    let reading = target.reading();
    if task == TrainingTask::Regression {
        target.numbers(warnings)?;
        target.write(record, "float64", |(number, _)| json!(number));
        record["dataset"]["task_type"] = "regression".into();
        return Ok(());
    }
    let cells = || target.columns.iter().flatten();
    if cells().any(|(_, text)| text.is_some()) {
        let name = |(number, text): &TargetCell| match text {
            Some(text) => json!(text),
            None if number.is_nan() => Value::Null,
            None => json!(number.to_string()),
        };
        target.write(record, "object", name);
    } else if cells().all(|(number, _)| number.is_nan() || number.fract() == 0.0) {
        target.write(record, "int64", |(number, _)| match number.is_nan() {
            true => json!(0),
            false => json!(*number as i64),
        });
    } else if reading.task == TrainingTask::Classification {
        target.write(record, "object", |(number, _)| match number.is_nan() {
            true => Value::Null,
            false => json!(number.to_string()),
        });
    } else {
        return Err("the model is a classifier, and the target has measured values, not classes. Cut the target at points that you write: {\"y_processing\": {\"class\": \"n4m:preprocessing.resampling.range_discretizer\", \"params\": {\"edges\": [10, 12]}}}, or use a regressor".into());
    }
    record["dataset"]["task_type"] = "classification".into();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(y: Value, dtype: &str) -> Value {
        let rows = y.as_array().unwrap();
        let shape = match rows[0].as_array() {
            Some(cells) => json!([rows.len(), cells.len()]),
            None => json!([rows.len()]),
        };
        let mut train = vec!["train"; rows.len()];
        *train.last_mut().unwrap() = "test";
        json!({"dataset": {
            "y": {"dtype": dtype, "shape": shape, "values": y},
            "partitions": {"dtype": "<U5", "shape": [train.len()], "values": train},
        }})
    }

    fn learned(y: Value, dtype: &str, model: &str) -> (Value, Vec<String>) {
        let (data, warnings, _) = told(y, dtype, json!(model));
        (data, warnings)
    }

    fn told(y: Value, dtype: &str, model: Value) -> (Value, Vec<String>, Vec<String>) {
        let (mut record, mut warnings) = (record(y, dtype), Vec::new());
        let mut notices = Vec::new();
        let manifest = json!({"abi": "2.32", "methods": [
            {"method_id": "models.a", "roles": ["regressor"], "node_kinds": ["model"]},
            {"method_id": "models.b", "roles": ["classifier"], "node_kinds": ["model"]},
        ]});
        let manifest = N4mManifest::from_json(&manifest.to_string()).unwrap();
        let recipe = json!({
            "schema": "dag-ml.pipeline-dsl.v1", "dsl": {"pipeline": [{"model": model}]}
        });
        let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
        let told = (&mut warnings, &mut notices);
        decide(&mut record, &recipe, &manifest, &[], false, told.0, told.1).unwrap();
        (record["dataset"].take(), warnings, notices)
    }

    #[test]
    fn a_regressor_on_the_numbers_of_classes_says_what_its_scores_are() {
        let notices = |y: Value, model: Value| told(y, "float64", model).2;
        let classes = json!([0, 1, 0, 1]);
        let [alone] = notices(classes.clone(), json!("n4m:models.a"))
            .try_into()
            .unwrap();
        assert!(alone.starts_with("`a`: a regressor") && alone.contains("errors on these numbers"));
        let both = json!({"_or_": ["n4m:models.a", "n4m:models.b"]});
        let [among] = notices(classes.clone(), both).try_into().unwrap();
        assert!(among.contains("the class of the nearest number"), "{among}");
        assert!(notices(classes, json!("n4m:models.b")).is_empty());
        assert!(notices(json!([0.5, 1.25, 3.5, 2.75]), json!("n4m:models.a")).is_empty());
    }

    #[test]
    fn a_regressor_learns_the_measured_values_and_a_classifier_the_classes() {
        let y = json!([28.0, 29.0, 28.0, 31.0]);
        let (data, _) = learned(y.clone(), "float64", "n4m:models.a");
        assert_eq!(data["task_type"], "regression");
        assert_eq!(data["y"]["values"], y);
        let (data, _) = learned(y, "float64", "n4m:models.b");
        assert_eq!(data["task_type"], "classification");
        assert_eq!(data["y"]["dtype"], "int64");
        assert_eq!(data["y"]["values"], json!([28, 29, 28, 31]));
    }

    #[test]
    fn a_regressor_learns_numbers_beside_the_numbers_of_names() {
        // `a` is only in the test row, so it comes after the names of the training rows.
        let y = json!([["28.5", "low"], ["29", "high"], ["n/a", "low"], ["31", "a"]]);
        let (data, warnings) = learned(y, "object", "n4m:models.a");
        let expected = json!([[28.5, 1.0], [29.0, 0.0], [null, 1.0], [31.0, 2.0]]);
        assert_eq!(data["y"]["values"], expected);
        let mask = json!([[true, true], [true, true], [false, true], [true, true]]);
        assert_eq!(data["target_mask"]["values"], mask);
        assert!(warnings[0].contains("the first one is `n/a`"));
        assert!(warnings[1].contains("class names (high, low, a)"));
    }

    #[test]
    fn a_number_with_a_comma_is_not_a_class() {
        let mut target = Target::read(&record(json!(["1,5", "2,5"]), "<U3")).unwrap();
        let refused = target.numbers(&mut Vec::new()).unwrap_err();
        assert!(refused.contains("such as '1,5'"), "{refused}");
    }
}
