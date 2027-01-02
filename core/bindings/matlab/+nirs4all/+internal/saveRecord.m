function id = saveRecord(path, profile, result, varargin)
%SAVERECORD Keep a result in a workspace, with the profile that every language reads.
key = [profile '_id'];
o = nirs4all.internal.options(struct('name', '', key, '', 'metadata', []), varargin);
pins = '';
opened = []; if isa(path, 'nirs4all.internal.Workspace'), opened = path; [path, pins] = opened.seen(); end
if strcmp(profile, 'conformal'), command = 'save_workspace_calibrated_result'; else, command = 'save_workspace_robustness_report'; end
options = struct('workspace', path);
payload = nirs4all.internal.object('workspace', pins, 'record_id', nirs4all.internal.optional(o.(key)), 'name', jsonencode(o.name), ...
    'metadata', nirs4all.internal.optional(o.metadata), 'result', nirs4all.internal.untouched(result));
saved = nirs4all.internal.call(command, options, payload);
id = saved.record_id; if ~isempty(opened), opened.moved(saved.revision); end
end
