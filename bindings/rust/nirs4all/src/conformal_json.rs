//! Host-neutral bridges to DAG-ML conformal contracts and kernels.
use dag_ml_core::{
    build_conformal_presentation_v1, regression_conformal_metrics, ConformalCalibration,
    ConformalCalibrationTruth, ConformalIntervalBlock, TrainingReplayOutcome,
    TrainingReplayRequest,
};
use serde_json::json;

pub fn calibrated_prediction_json(
    package: &str,
    request: &str,
    replay: &str,
) -> Result<String, String> {
    let package = crate::methods_contracts::read_methods_predictor_package(package)
        .map_err(|e| e.to_string())?;
    let request = TrainingReplayRequest::from_json(request).map_err(|e| e.to_string())?;
    let replay = TrainingReplayOutcome::from_json(replay).map_err(|e| e.to_string())?;
    for output in &replay.outputs {
        for point in &output.predictions {
            dag_ml_core::public_robustness::validate_independent_uncertainty_ids(
                &package,
                &point.sample_ids,
            )
            .map_err(|e| e.to_string())?;
        }
    }
    let presentation =
        build_conformal_presentation_v1(&package, &request, &replay).map_err(|e| e.to_string())?;
    let [interval] = replay.conformal_intervals.as_slice() else {
        return Err("one calibrated interval block required".into());
    };
    let calibration = package
        .conformal_calibration
        .as_ref()
        .ok_or("native package has no calibration")?;
    // The presentation admitted exactly one point block for this binding.
    let point = replay
        .outputs
        .iter()
        .find(|output| output.binding.binding_id == calibration.binding_id)
        .and_then(|output| output.predictions.first())
        .ok_or("one calibrated point block required")?;
    let mut result =
        crate::methods_robustness::calibrated_points(&package, calibration, point, interval);
    result["replay_outcome_fingerprint"] = json!(replay.outcome_fingerprint);
    result["presentation"] = json!(presentation);
    serde_json::to_string(&result).map_err(|e| e.to_string())
}

/// Diagnostics require keyed truth matching the exact native interval rows.
pub fn conformal_metrics_json(
    calibration: &str,
    intervals: &str,
    truth: &str,
) -> Result<String, String> {
    // A browser can pass the untouched package bytes, preserving TCV1's
    // integer/float distinctions that JSON.stringify cannot retain.
    let raw: serde_json::Value = serde_json::from_str(calibration).map_err(|e| e.to_string())?;
    let calibration = if raw.get("package_fingerprint").is_some() {
        crate::methods_contracts::read_methods_predictor_package(calibration)
            .map_err(|e| e.to_string())?
            .conformal_calibration
            .ok_or("native package has no calibration")?
    } else {
        ConformalCalibration::from_json(calibration).map_err(|e| e.to_string())?
    };
    let intervals: ConformalIntervalBlock =
        serde_json::from_str(intervals).map_err(|e| e.to_string())?;
    let truth: ConformalCalibrationTruth =
        serde_json::from_str(truth).map_err(|e| e.to_string())?;
    intervals.validate().map_err(|e| e.to_string())?;
    if truth.sample_ids != intervals.sample_ids
        || intervals.calibration_fingerprint != calibration.calibration_fingerprint
    {
        return Err("truth identities or calibration fingerprint differ from intervals".into());
    }
    let metrics = intervals
        .intervals
        .iter()
        .map(|interval| {
            regression_conformal_metrics(&truth.values, interval, calibration.multi_target_policy)
                .map(|values| json!({"coverage": interval.coverage, "metrics": values.iter().map(|m| json!({
                    "target_index": m.target_index,
                    "measurement_status": format!("{:?}", m.measurement_status).to_lowercase(),
                    "empirical_coverage": m.empirical_coverage, "coverage_gap": m.coverage_gap,
                    "mean_width": m.mean_width, "median_width": m.median_width, "interval_score": m.interval_score,
                })).collect::<Vec<_>>()}))
                .map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    serde_json::to_string(&json!({"schema": "nirs4all.conformal.metrics.v1", "sample_ids": truth.sample_ids, "coverages": metrics}))
        .map_err(|e| e.to_string())
}
