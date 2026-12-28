function calibration = load_workspace_calibrated_result(workspace_path, conformal_id)
%LOAD_WORKSPACE_CALIBRATED_RESULT Read a calibration that save_workspace_calibrated_result kept, in any language.
calibration = nirs4all.internal.loadRecord(workspace_path, 'conformal', conformal_id);
end
