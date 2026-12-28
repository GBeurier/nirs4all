function id = save_workspace_robustness_report(workspace_path, report, varargin)
%SAVE_WORKSPACE_ROBUSTNESS_REPORT Keep a robustness report in a workspace, for every language.
%   Options: name, metadata (a struct) and robustness_id, the name of the record. Without it, ID is a new one.
id = nirs4all.internal.saveRecord(workspace_path, 'robustness', report, varargin{:});
end
