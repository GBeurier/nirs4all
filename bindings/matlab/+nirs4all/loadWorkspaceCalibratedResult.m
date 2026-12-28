function calibration = loadWorkspaceCalibratedResult(workspacePath, conformalId)
%LOADWORKSPACECALIBRATEDRESULT Read a calibration that saveWorkspaceCalibratedResult kept, in any language.
calibration = nirs4all.internal.loadRecord(workspacePath, 'conformal', conformalId);
end
