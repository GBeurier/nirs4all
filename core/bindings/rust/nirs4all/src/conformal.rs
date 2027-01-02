//! Thin public calibration over DAG-ML's authenticated replay and kernels.

use std::path::Path;

use serde_json::{json, Value};

pub(crate) use crate::conformal_rows::CALIBRATION_MEMBER;
use crate::conformal_rows::{calibrate_container, ConformalRequest};
pub use crate::conformal_rows::{
    calibrate_predictions, conformal_request, ConformalOptions, ConformalRows,
    PredictionCalibration,
};
use crate::model_contents::open_place;
use crate::n4a::{N4aMemoryBudget, OwnedN4a};
use crate::n4a_file::{
    open_n4a_file, write_n4a_file, N4aStreamBase, N4aStreamInput, N4aStreamRequest,
};
use crate::pipeline_uncertainty::TrainedOn;
use crate::run_folder::ModelPlace;

/// Calibrate the model of a `.n4a` from its predictions, and write a new file that holds
/// both. The samples that trained the model are added to those of `options`, when the results
/// of its run are in the file or in the folder of the file.
pub fn calibrate_n4a_predictions(
    source: &Path,
    rows: &ConformalRows,
    mut options: ConformalOptions,
    destination: &Path,
    budget: N4aMemoryBudget,
) -> Result<PredictionCalibration, String> {
    let place = ModelPlace {
        path: source,
        id: None,
    };
    let (file, run) = open_place(place, budget)?;
    if let Some(trained) = run.as_ref().and_then(TrainedOn::of_run) {
        // The rows say nothing of the dataset of a training that is not theirs.
        trained.tell(&mut options, rows, None, false);
    }
    write_calibrated(&file, rows, &options, destination, budget)
}

/// Write the file of a model with its calibration on these rows.
pub(crate) fn write_calibrated(
    file: &OwnedN4a,
    rows: &ConformalRows,
    options: &ConformalOptions,
    destination: &Path,
    budget: N4aMemoryBudget,
) -> Result<PredictionCalibration, String> {
    let (calibration, manifest, bytes) = calibrate_container(file, rows, options)?;
    let member = N4aStreamInput {
        path: CALIBRATION_MEMBER,
        source: &bytes,
    };
    let request = N4aStreamRequest {
        manifest,
        members: vec![member],
        base: Some(N4aStreamBase::Owned(file)),
    };
    write_n4a_file(destination, request, budget).map_err(|e| e.to_string())?;
    Ok(calibration)
}

/// Read the calibration of a `.n4a`, for the models that it was made with.
pub fn load_n4a_calibration(
    path: &Path,
    budget: N4aMemoryBudget,
) -> Result<PredictionCalibration, String> {
    let file = open_n4a_file(path, budget).map_err(|e| e.to_string())?;
    PredictionCalibration::of_file(&file)
}

pub(crate) fn on_archive(
    mut request: ConformalRequest,
    archive: &Path,
    destination: Option<&Path>,
    budget: N4aMemoryBudget,
) -> Result<Value, String> {
    let rows = &request.rows;
    match (
        request.options.take(),
        request.calibration.take(),
        destination,
    ) {
        (Some(options), None, Some(destination)) => {
            calibrate_n4a_predictions(archive, rows, options, destination, budget)
                .map(|calibration| json!(calibration))
        }
        (None, None, None) => request.apply(load_n4a_calibration(archive, budget)?),
        _ => Err("with an archive, give options and a destination, or rows alone".into()),
    }
}
