function id = saveRecord(path, profile, result, varargin)
%SAVERECORD Keep a result in a workspace, with the profile that every language reads.
o = nirs4all.internal.options(struct('name', '', 'id', '', 'metadata', []), varargin);
if isstruct(path), path = path.path; end
options = struct('workspace', path, 'profile', profile);
payload = nirs4all.internal.object('record_id', nirs4all.internal.optional(o.id), 'name', jsonencode(o.name), ...
    'metadata', nirs4all.internal.optional(o.metadata), 'result', nirs4all.internal.untouched(result));
saved = nirs4all.internal.call('workspace-save-result', options, payload);
id = saved.record_id;
end
