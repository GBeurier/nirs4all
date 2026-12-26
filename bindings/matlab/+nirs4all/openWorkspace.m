function made = openWorkspace(path)
%OPENWORKSPACE Check a workspace and all its files. nirs4all.results, nirs4all.model and nirs4all.workspace read it.
path = nirs4all.internal.fullPath(path);
[view, text] = nirs4all.workspace(path, 'list', 'verifyObjects', true, 'readOnly', true);
if isfield(view, 'unsupported') && ~isempty(view.unsupported)
    warning('nirs4all:Core', 'The workspace holds entries of another version of nirs4all that cannot be read: %s', jsonencode(view.unsupported));
end
answer = nirs4all.internal.fromJSON(text);
made = struct('kind', 'workspace', 'path', path, 'workspace_id', answer.workspace_id, 'revision', answer.revision);
end
