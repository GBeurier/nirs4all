//! The commands on a model outside its run: the final model of a row, the `.n4a` file of a run
//! or of one fit, its predictions, the rows after its steps, and its
//! training on new rows.
use super::*;
use crate::n4a_owner_native::{
    is_external_model, predict_external, predict_request, retrain_request, transform_rows,
    ModelFile,
};
use crate::pipeline_workflow::transform;
use crate::read_run::final_model;

/// Open a model by content. For training_columns the path can also name a dataset.
pub(crate) fn load(path: &Path, allow_dataset: bool) -> Result<Option<Value>> {
    if path.is_dir() {
        if allow_dataset && !path.join("experiment.json").is_file() {
            return Ok(None);
        }
        let experiment = crate::results::open_experiment_results(path)?;
        let saved = experiment
            .model_archive
            .ok_or("this experiment has no model. Run the recipe with `refit: true`")?;
        let file = open_n4a_file(&saved, N4aMemoryBudget::host_allocator())?;
        let mut run = crate::n4a_owner_native::recipe_record(&file)?;
        run["results"] = serde_json::to_value(experiment.native)?;
        return Ok(Some(run));
    }
    let reader = crate::methods::file_host::reader(&path.to_string_lossy());
    if let Some((language, _)) = reader.and_then(|reader| reader.split_once(':')) {
        let name = match language {
            "python" => "Python",
            "r" => "R",
            _ => "",
        };
        if !name.is_empty() && !allow_dataset {
            return Err(format!("{}: {name} predicts with this file alone. Every language can write its path as a step of a recipe, when it finds the program of {name}", path.display()).into());
        }
    }
    let mut bytes = std::io::BufReader::new(File::open(path)?).bytes();
    match bytes
        .find(|byte| !matches!(byte, Ok(b' ' | b'\t' | b'\r' | b'\n')))
        .transpose()?
    {
        Some(b'{') => {
            let model: Value = serde_json::from_slice(&std::fs::read(path)?)?;
            if allow_dataset
                && !model["schema"]
                    .as_str()
                    .is_some_and(|s| s.starts_with("nirs4all.native-"))
            {
                return Ok(None);
            }
            return record(model).map(Some);
        }
        Some(b'P') if bytes.next().transpose()? == Some(b'K') => (),
        _ if allow_dataset => return Ok(None),
        Some(first) if is_external_model(&[first]) => {
            // It opens, so that a prediction can use it.
            crate::methods::file_host::ModelBytes::open(std::fs::read(path)?)?;
            return Ok(Some(json!({"kind": "fit"})));
        }
        _ => (),
    }
    let file = open_n4a_file(path, N4aMemoryBudget::host_allocator())?;
    Ok(Some(ModelFile::load(&file, path.display())?))
}

pub(super) fn record(model: Value) -> Result<Value> {
    crate::pipeline_workflow::validate_pipeline(&model)?;
    Ok(model)
}

/// The options of a command of this file.
pub(super) fn options(command: &str) -> Option<&'static [&'static str]> {
    Some(match command {
        "model" => &["input", "output"],
        "transform" => &["input", "archive", "output", "methods-library", "run-id"],
        "model-file" => &["archive", "output"],
        "predict" => &[
            "source-id",
            "input",
            "archive",
            "output",
            "methods-library",
            "run-id",
        ],
        _ => return None,
    })
}

pub(super) fn execute(command: &str, values: &BTreeMap<String, OsString>) -> Result<()> {
    let budget = N4aMemoryBudget::host_allocator();
    if command == "model-file" {
        let path = Path::new(required(values, "archive")?);
        let file = open_n4a_file(path, budget)?;
        let kind = ModelFile::kind(file.manifest(), path.display())?;
        return emit_json(values, &json!({"kind": kind}));
    }
    let input = read_json_transport(Path::new(required(values, "input")?))?;
    let mut input: Value = serde_json::from_str(&input)?;
    crate::n4a_owner_native::model_fields(command, &input)?;
    if command == "model" {
        let row = input.get("row").filter(|row| !row.is_null());
        return emit_json(values, &final_model(&input["model"], row)?);
    }
    let library = Path::new(required(values, "methods-library")?);
    let run_id = text_option(values, "run-id")?;
    let archive = values.get("archive").map(Path::new);
    let external = |path: &&Path| {
        let mut first = [0];
        let read = File::open(path).and_then(|mut file| file.read_exact(&mut first));
        read.is_ok() && is_external_model(&first)
    };
    if let Some(path) = archive.filter(external) {
        if command != "predict" {
            return Err(
                "an `.onnx` model has no steps of nirs4all: use it as a step of a recipe".into(),
            );
        }
        super::read_named_dataset(&mut input, true)?;
        return emit_json(values, &predict_external(std::fs::read(path)?, &input)?);
    }
    let archive = archive.map(|path| open_n4a_file(path, budget)?.into_owned(budget));
    let archive = archive.transpose()?;
    if command == "predict" {
        super::read_named_dataset(&mut input, true)?;
        return emit_json(
            values,
            &predict_request(archive.as_ref(), input, library, run_id)?,
        );
    }
    let answer = match (archive, input.get("model")) {
        (Some(archive), None) => transform_rows(&archive, input, library, run_id)?,
        (None, Some(_)) => {
            crate::read_run::select_run(&mut input["model"])?;
            transform(&input, library, run_id)?
        }
        _ => return Err("give the model as --archive or in the input, and not both".into()),
    };
    emit_json(values, &answer)
}

pub(super) fn fit(values: &BTreeMap<String, OsString>, input: Value) -> Result<()> {
    crate::n4a_owner_native::model_fields("retrain", &input)?;
    let path = Path::new(required(values, "destination")?);
    let library = Path::new(required(values, "methods-library")?);
    let run_id = text_option(values, "run-id")?;
    let budget = N4aMemoryBudget::host_allocator();
    let archive = values
        .get("archive")
        .map(|path| open_n4a_file(Path::new(path), budget)?.into_owned(budget))
        .transpose()?;
    let made = retrain_request(archive.as_ref(), &input, library, run_id)?;
    crate::results::publish_archive(&made.container, path)?;
    for warning in &made.warnings {
        eprintln!("{warning}");
    }
    emit_json(values, &json!({"path": path, "warnings": made.warnings}))
}
