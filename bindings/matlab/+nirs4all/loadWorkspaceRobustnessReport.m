function report = loadWorkspaceRobustnessReport(workspacePath, robustnessId)
%LOADWORKSPACEROBUSTNESSREPORT Read a robustness report that saveWorkspaceRobustnessReport kept, in any language.
report = nirs4all.internal.loadRecord(workspacePath, 'robustness', robustnessId);
end
