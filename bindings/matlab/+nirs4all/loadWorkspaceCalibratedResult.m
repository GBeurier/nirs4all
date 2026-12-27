function calibration = loadWorkspaceCalibratedResult(workspacePath, conformalId)
%LOADWORKSPACECALIBRATEDRESULT Read a calibration that saveWorkspaceCalibratedResult kept, in any language.
calibration = nirs4all.internal.loadRecord(workspacePath, 'nirs4all.python.conformal-result.v1', conformalId);
end
