function id = saveWorkspaceRobustnessReport(workspacePath, report, varargin)
%SAVEWORKSPACEROBUSTNESSREPORT Keep a robustness report in a workspace, for every language.
%   Options: name, metadata (a struct) and id, the name of the record. Without it, ID is a new one.
id = nirs4all.internal.saveRecord(workspacePath, 'nirs4all.python.robustness-result.v1', report, varargin{:});
end
