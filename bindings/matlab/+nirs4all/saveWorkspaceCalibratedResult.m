function id = saveWorkspaceCalibratedResult(workspacePath, calibration, varargin)
%SAVEWORKSPACECALIBRATEDRESULT Keep a calibration in a workspace, for every language.
%   Options: name, metadata (a struct) and id, the name of the record. Without it, ID is a new one.
id = nirs4all.internal.saveRecord(workspacePath, 'nirs4all.python.conformal-result.v1', calibration, varargin{:});
end
