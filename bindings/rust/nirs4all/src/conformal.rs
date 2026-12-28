//! Thin public calibration over DAG-ML's authenticated replay and kernels.

use std::path::Path;

use serde_json::{json, Value};

pub(crate) use crate::conformal_rows::CALIBRATION_MEMBER;
use crate::conformal_rows::{calibrate_container, ConformalRequest};
pub use crate::conformal_rows::{
    calibrate_predictions, conformal_request, ConformalOptions, ConformalRows,
    PredictionCalibration,
};
use crate::n4a::N4aMemoryBudget;
use crate::n4a_file::{
    open_n4a_file, write_n4a_file, N4aStreamBase, N4aStreamInput, N4aStreamRequest,
};

/// Calibrate the model of a `.n4a` from its predictions, and write a new file that holds
/// both. The training samples and groups that a native model records are added to the ones
/// of `options`.
pub fn calibrate_n4a_predictions(
    source: &Path,
    rows: &ConformalRows,
    options: ConformalOptions,
    destination: &Path,
    budget: N4aMemoryBudget,
) -> Result<PredictionCalibration, String> {
    let file = open_n4a_file(source, budget).map_err(|e| e.to_string())?;
    let (calibration, manifest, bytes) = calibrate_container(&file, rows, options, budget)?;
    let member = N4aStreamInput {
        path: CALIBRATION_MEMBER,
        source: &bytes,
    };
    let request = N4aStreamRequest {
        manifest,
        members: vec![member],
        base: Some(N4aStreamBase::File(&file)),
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

/// [`conformal_request`] with a `.n4a`: `options` calibrate its model and write both to
/// `destination`, and rows alone receive the calibration that `archive` holds.
pub fn conformal_archive_request(
    request: &str,
    archive: &Path,
    destination: Option<&Path>,
    budget: N4aMemoryBudget,
) -> Result<Value, String> {
    on_archive(
        serde_json::from_str(request).map_err(|e| e.to_string())?,
        archive,
        destination,
        budget,
    )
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
