function result = loadRecord(path, profile, id)
%LOADRECORD Read a result of saveRecord, of any language.
if isstruct(path), path = path.path; end
options = struct('workspace', path, 'profile', profile, 'record_id', id);
result = nirs4all.internal.call('workspace-load-result', options);
end
