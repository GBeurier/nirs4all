function id = saveRecord(path, profile, result, varargin)
%SAVERECORD Keep a result in a workspace, with the profile that every language reads.
o = nirs4all.internal.options(struct('name', '', 'id', '', 'metadata', []), varargin);
if isstruct(path), path = path.path; end
if exist(fullfile(path, 'catalog.sqlite'), 'file') ~= 2, nirs4all.createWorkspace(path); end
id = o.id; if isempty(id), id = ['r-' nirs4all.internal.sha256([tempname() sprintf('%.17g', now())])]; end
extra = '{}'; if ~isempty(o.metadata), extra = nirs4all.internal.toJSON(o.metadata); end
payload = nirs4all.internal.object('name', ['"' strrep(strrep(o.name, '\', '\\'), '"', '\"') '"'], 'metadata', extra, 'result', nirs4all.internal.untouched(result));
nirs4all.workspace(path, 'append_record', 'profile', profile, 'recordId', id, 'payloadJson', payload, 'fingerprint', nirs4all.internal.sha256(payload));
end
