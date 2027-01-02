function made = create_workspace(path, name)
%CREATE_WORKSPACE A new Workspace in the folder PATH.
if nargin < 2, name = 'workspace'; end
nirs4all.workspace(path, 'create', 'project_id', name); made = nirs4all.open_workspace(path);
end
