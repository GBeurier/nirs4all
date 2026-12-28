function id = save_workspace_calibrated_result(workspace_path, calibration, varargin)
%SAVE_WORKSPACE_CALIBRATED_RESULT Keep a calibration in a workspace, for every language.
%   Options: name, metadata (a struct) and conformal_id, the name of the record. Without it, ID is a new one.
id = nirs4all.internal.saveRecord(workspace_path, 'conformal', calibration, varargin{:});
end
