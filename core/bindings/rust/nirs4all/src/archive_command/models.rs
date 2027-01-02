//! The commands on a fitted model: its predictions, the rows after its steps, its explanation.
//! The model is a `.n4a` file, or one of a folder of results or of a workspace.
use super::*;
use crate::native_workspace::{is_workspace, Pins};
use crate::open_model::OpenModel;
use crate::open_results::OpenResults;
use crate::pipeline_uncertainty::ModelAt;
use crate::run_folder::ModelPlace;

const NO_MODEL: &str = "give the model as --archive, a `.n4a` file or a folder of results";

/// The model of the options `archive` and `model`: a file, or one of a folder of results or of a
/// workspace, in the state that the user saw. Without an id, it is the one that `best` predicts with.
pub(super) fn open(values: &BTreeMap<String, OsString>) -> Result<OpenModel> {
    let path = Path::new(values.get("archive").ok_or(NO_MODEL)?);
    let id = model_id(values)?;
    let pins = pins(values)?;
    if is_workspace(path) {
        return Ok(OpenResults::of_workspace(path, &pins, &Value::Null)?.model(id)?);
    }
    Ok(OpenModel::open(path, id)?)
}

/// The same model for a calibration or an audit. Without `archive`, the host has it.
pub(super) fn place(values: &BTreeMap<String, OsString>) -> Result<ModelAt<'_>> {
    let path = values.get("archive").map(Path::new);
    if path.is_some_and(is_workspace) {
        return Ok(open(values)?.at(true)?);
    }
    let id = model_id(values)?;
    Ok(path.map(|path| ModelPlace { path, id }).into())
}

/// The state of a workspace that the user saw: the options `at-revision` and `workspace-id`.
fn pins(values: &BTreeMap<String, OsString>) -> Result<Pins> {
    let given = |name| {
        let given = values.contains_key(name);
        given.then(|| text_option(values, name)).transpose()
    };
    let revision = given("at-revision")?.map(|text| {
        let revision = text.parse::<i64>();
        revision.map_err(|_| format!("--at-revision is a whole number, and not `{text}`"))
    });
    Ok(Pins {
        at_revision: revision.transpose()?,
        expected_workspace_id: given("workspace-id")?.map(str::to_owned),
        ..Pins::default()
    })
}

/// The id of a model in a folder of results or in a workspace.
pub(super) fn model_id(values: &BTreeMap<String, OsString>) -> Result<Option<&str>> {
    let given = values.contains_key("model");
    given.then(|| text_option(values, "model")).transpose()
}

/// The options of a command of this file.
pub(super) fn options(command: &str) -> Option<&'static [&'static str]> {
    Some(match command {
        "load_model" => &["archive", "model", "output"],
        "export_model" => &["archive", "model", "fold", "destination", "output"],
        "predict" => &[
            "input",
            "data",
            "archive",
            "model",
            "output",
            "destination",
            "methods-library",
            "run-id",
        ],
        "transform" | "explain" => &[
            "input",
            "data",
            "archive",
            "model",
            "output",
            "methods-library",
            "run-id",
        ],
        "trained_on" => &["input", "data", "archive", "model", "output"],
        _ => return None,
    })
}

/// Write the fitted model without the other steps, as the host of its operator stored it. `--fold`
/// names the model of one fold.
fn export_model(values: &BTreeMap<String, OsString>) -> Result<()> {
    let fold = values.get("fold").map(|_| text_option(values, "fold"));
    let state = open(values)?.fitted_model(fold.transpose()?)?;
    let target = new_destination(Path::new(required(values, "destination")?))?;
    write_new(&target, &state)?;
    emit_json(values, &json!({"path": target}))
}

pub(super) fn execute(command: &str, values: &Values) -> Result<()> {
    match command {
        "load_model" => return emit_json(values, &open(values)?.facts()),
        "export_model" => return export_model(values),
        _ => {}
    }
    let request = request(command, values)?;
    if request.fields.get("model").is_some() {
        return Err(NO_MODEL.into());
    }
    let model = open(values)?;
    if command == "trained_on" {
        let trained = model.trained_on(request.dataset("dataset")?)?;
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
    if command == "predict" && values.contains_key("destination") {
        let predictions = model.predictions(request, library, run_id)?;
        return super::results::put(values, &predictions);
    }
    let answer = match command {
        "predict" => model.predict(request, library, run_id)?,
        "transform" => model.transform(request, library, run_id)?,
        _ => model.explain(request, library, run_id)?,
    };
    emit_json(values, &answer)
}
