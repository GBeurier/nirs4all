function result = loadRecord(path, profile, id)
%LOADRECORD Read a result of saveRecord, of any language.
pins = '';
if isstruct(path), pins = jsonencode(struct('expected_workspace_id', path.workspace_id, 'opened_revision', path.revision)); path = path.path; end
if strcmp(profile, 'conformal'), command = 'load_workspace_calibrated_result'; else, command = 'load_workspace_robustness_report'; end
options = struct('workspace', path, 'record_id', id);
result = nirs4all.internal.call(command, options, pins);
end
