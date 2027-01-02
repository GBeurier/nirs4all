//! The commands on a fitted model: its predictions, the rows after its steps, its explanation.
//! The model is a `.n4a` file, or one of a folder of results.
use super::*;
use crate::open_model::OpenModel;
use crate::run_folder::ModelPlace;

/// The model of the options `archive` and `model`.
pub(super) fn open(values: &BTreeMap<String, OsString>) -> Result<OpenModel> {
    let Some(path) = values.get("archive") else {
        return Err("give the model as --archive, a `.n4a` file or a folder of results".into());
    };
    Ok(OpenModel::open(Path::new(path), model_id(values)?)?)
}

/// The file or the folder of the model, with its id in a folder.
pub(super) fn place(values: &BTreeMap<String, OsString>) -> Result<Option<ModelPlace<'_>>> {
    let id = model_id(values)?;
    let path = values.get("archive").map(Path::new);
    Ok(path.map(|path| ModelPlace { path, id }))
}

/// The id of a model in a folder of results.
pub(super) fn model_id(values: &BTreeMap<String, OsString>) -> Result<Option<&str>> {
    let given = values.contains_key("model");
    given.then(|| text_option(values, "model")).transpose()
}

/// The options of a command of this file.
pub(super) fn options(command: &str) -> Option<&'static [&'static str]> {
    Some(match command {
        "load_model" => &["archive", "model", "output"],
        "predict" => &[
            "input",
            "archive",
            "model",
            "output",
            "destination",
            "methods-library",
            "run-id",
        ],
        "transform" | "explain" => &[
            "input",
            "archive",
            "model",
            "output",
            "methods-library",
            "run-id",
        ],
        "trained_on" => &["input", "archive", "model", "output"],
        _ => return None,
    })
}

pub(super) fn execute(command: &str, values: &BTreeMap<String, OsString>) -> Result<()> {
    if command == "load_model" {
        return emit_json(values, &open(values)?.facts());
    }
    let input = read_json_transport(Path::new(required(values, "input")?))?;
    let mut input: Value = serde_json::from_str(&input)?;
    if input.get("model").is_some() {
        return Err("give the model as --archive, a `.n4a` file or a folder of results".into());
    }
    let model = open(values)?;
    if command == "trained_on" {
        let trained = model.trained_on(&input["dataset"])?;
        return emit_json(values, &json!({"trained_on": trained}));
    }
    // The model of another program needs no library of Methods.
    let (library, run_id) = match model.kind() {
        "onnx" => (Path::new(""), ""),
        _ => (
            Path::new(required(values, "methods-library")?),
            text_option(values, "run-id")?,
        ),
    };
    if command != "explain" {
        super::read_named_dataset(&mut input, true)?;
    }
    if command == "predict" && values.contains_key("destination") {
        return super::results::put(values, &model.predictions(input, None, library, run_id)?);
    }
    let answer = match command {
        "predict" => model.predict(input, None, library, run_id)?,
        "transform" => model.transform(input, None, library, run_id)?,
        _ => model.explain(input, library, run_id)?,
    };
    emit_json(values, &answer)
}
