function report = loadWorkspaceRobustnessReport(workspacePath, robustnessId)
%LOADWORKSPACEROBUSTNESSREPORT Read a robustness report that saveWorkspaceRobustnessReport kept, in any language.
report = nirs4all.internal.loadRecord(workspacePath, 'nirs4all.python.robustness-result.v1', robustnessId);
end
