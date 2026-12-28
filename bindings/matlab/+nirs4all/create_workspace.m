function made = create_workspace(path, project_id)
%CREATE_WORKSPACE A new workspace in the folder PATH, with a name for the project.
if nargin < 2, project_id = 'workspace'; end
nirs4all.workspace(path, 'create', 'project_id', project_id); made = nirs4all.open_workspace(path);
end
