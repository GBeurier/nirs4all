function made = open_workspace(path)
%OPEN_WORKSPACE Check a workspace and all its files. The Workspace that it returns finds its runs and keeps new ones.
%
%   Example:
%     workspace = nirs4all.open_workspace('project');
%     workspace.results('dataset', 'corn').best
path = nirs4all.internal.fullPath(path);
[view, text] = nirs4all.workspace(path, 'list', 'verify_objects', true, 'read_only', true);
if isfield(view, 'unsupported') && ~isempty(view.unsupported)
    warning('nirs4all:Core', 'The workspace holds entries of another version of nirs4all that cannot be read: %s', jsonencode(view.unsupported));
end
answer = nirs4all.internal.fromJSON(text);
made = nirs4all.internal.Workspace(path, answer.workspace_id, answer.revision);
end
